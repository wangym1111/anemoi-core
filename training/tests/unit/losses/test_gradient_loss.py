# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math
from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf

import anemoi.training.config
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import GradientLoss
from anemoi.training.losses import MSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.schemas.training import CombinedLossSchema
from anemoi.training.utils.enums import TensorDim


def _field(rows: list[list[float]]) -> torch.Tensor:
    """Return a ``(y, x)`` field in the ``(batch, time, ensemble, grid, variable)`` layout."""
    return torch.tensor(rows, dtype=torch.float64).reshape(1, 1, 1, -1, 1)


@pytest.mark.parametrize(("p", "expected"), [(1, 25.0), (2, 119.0)])
def test_gradient_loss_matches_hand_computed_value(p: int, expected: float) -> None:
    """x-differences are 3, -2, 4, 0 and y-differences are 4, 5, 7."""
    error = _field([[0.0, 3.0, 1.0], [4.0, 8.0, 8.0]])

    loss = GradientLoss(x_dim=3, y_dim=2, p=p)

    torch.testing.assert_close(loss(error, torch.zeros_like(error)), torch.tensor(expected, dtype=torch.float64))


def test_gradient_loss_defaults_to_squared_error() -> None:
    assert GradientLoss(x_dim=3, y_dim=2).p == 2


def test_gradient_loss_ignores_constant_offset() -> None:
    target = torch.randn(2, 1, 1, 12, 3, dtype=torch.float64)

    out = GradientLoss(x_dim=4, y_dim=3)(target + 5.0, target)

    torch.testing.assert_close(out, torch.zeros_like(out))


def test_gradient_loss_compares_direction_of_gradients() -> None:
    """A mirrored field has gradients of the right size but the wrong sign."""
    target = _field([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])

    assert GradientLoss(x_dim=3, y_dim=2)(-target, target) > 0


@pytest.mark.parametrize("wavelength", [2, 6, 12])
@pytest.mark.parametrize("along_x", [True, False])
def test_gradient_loss_weights_wavelengths_relative_to_mse(wavelength: int, along_x: bool) -> None:
    """A wave has 4 * sin(pi / n)**2 times its MSE weight (up to the open domain edges)."""
    n_long, n_short = 1200, 2
    wave = torch.cos(2 * math.pi * torch.arange(n_long, dtype=torch.float64) / wavelength)
    field = wave.expand(n_short, n_long)
    y_dim, x_dim = (n_short, n_long) if along_x else (n_long, n_short)
    error = (field if along_x else field.T).reshape(1, 1, 1, -1, 1)
    target = torch.zeros_like(error)

    ratio = GradientLoss(x_dim=x_dim, y_dim=y_dim)(error, target) / MSELoss()(error, target)

    assert ratio.item() == pytest.approx(4 * math.sin(math.pi / wavelength) ** 2, rel=5e-3)


def test_gradient_loss_uses_mean_node_weight_of_each_pair() -> None:
    error = _field([[0.0, 1.0], [0.0, 1.0]])  # x-difference of 1 in both rows, no y-difference
    loss = GradientLoss(x_dim=2, y_dim=2)
    loss.add_scaler(TensorDim.GRID, torch.tensor([1.0, 2.0, 3.0, 6.0]), name="node_weights")
    loss.add_scaler(TensorDim.VARIABLE, torch.tensor([10.0]), name="general_variable")

    out = loss(error, torch.zeros_like(error))

    torch.testing.assert_close(out, torch.tensor(10.0 * (1.5 + 4.5), dtype=torch.float64))


def test_gradient_loss_drops_pairs_with_masked_points() -> None:
    """An imputed value must not affect the loss through its valid neighbours."""
    target = torch.randn(1, 1, 1, 9, 2)
    pred = torch.randn(1, 1, 1, 9, 2)
    mask = torch.ones(1, 9, 2, dtype=torch.int)
    mask[:, 4, 0] = 0
    loss = GradientLoss(x_dim=3, y_dim=3)
    loss.add_scaler(TensorDim.GRID, torch.full((9,), 1 / 9), name="node_weights")
    loss.add_scaler((TensorDim.BATCH_SIZE, TensorDim.GRID, TensorDim.VARIABLE), mask, name="nan_mask_weights")
    reference = loss(pred, target, squash=False)

    imputed_target = target.clone()
    imputed_target[..., 4, 0] = 100.0
    torch.testing.assert_close(loss(pred, imputed_target, squash=False), reference)

    # The other variable is valid at this point and still counts.
    changed_target = target.clone()
    changed_target[..., 4, 1] = 100.0
    assert loss(pred, changed_target, squash=False)[1] > reference[1]


def test_gradient_loss_ignore_nans_drops_pairs() -> None:
    target = _field([[0.0, float("nan"), 5.0], [1.0, 0.0, 3.0]])
    pred = torch.zeros_like(target).requires_grad_()

    out = GradientLoss(x_dim=3, y_dim=2, ignore_nans=True)(pred, target)
    out.backward()

    # Remaining pairs: x-differences 1 and 3 in the second row, y-differences 1 and 2.
    torch.testing.assert_close(out.detach(), torch.tensor(1.0 + 9.0 + 1.0 + 4.0, dtype=torch.float64))
    assert torch.isfinite(pred.grad).all()


def test_gradient_loss_propagates_nans_by_default() -> None:
    target = _field([[0.0, float("nan")], [1.0, 0.0]])

    assert torch.isnan(GradientLoss(x_dim=2, y_dim=2)(torch.zeros_like(target), target))


@pytest.mark.parametrize("p", [1, 2])
def test_gradient_loss_backpropagates(p: int) -> None:
    pred = torch.randn(2, 2, 1, 15, 3, requires_grad=True)
    target = torch.randn(2, 2, 1, 15, 3)

    GradientLoss(x_dim=5, y_dim=3, p=p)(pred, target).backward()

    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0


def test_gradient_loss_reduction_matches_other_losses() -> None:
    pred = torch.randn(2, 3, 1, 12, 4)
    target = torch.randn(2, 3, 1, 12, 4)
    loss = GradientLoss(x_dim=4, y_dim=3)

    per_variable = loss(pred, target, squash=False)

    assert per_variable.shape == MSELoss()(pred, target, squash=False).shape == (4,)
    torch.testing.assert_close(loss(pred, target), per_variable.mean())
    torch.testing.assert_close(loss(pred, target, squash_mode="sum"), per_variable.sum())


def test_gradient_loss_supports_scaler_indices() -> None:
    pred = torch.randn(1, 1, 1, 12, 2)
    target = torch.randn(1, 1, 1, 12, 2)
    loss = GradientLoss(x_dim=4, y_dim=3)
    loss.add_scaler(TensorDim.GRID, torch.rand(12), name="node_weights")
    loss.add_scaler(TensorDim.VARIABLE, torch.tensor([2.0, 3.0]), name="general_variable")

    out = loss(pred, target, squash=False, scaler_indices=(..., torch.tensor([1])))

    torch.testing.assert_close(out, loss(pred, target, squash=False)[1:])


@pytest.mark.parametrize(
    "kwargs",
    [{"x_dim": 1, "y_dim": 4}, {"x_dim": 4, "y_dim": 0}, {"x_dim": 4, "y_dim": 4, "p": 3}],
)
def test_gradient_loss_rejects_invalid_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="must be"):
        GradientLoss(**kwargs)


def test_gradient_loss_rejects_wrong_grid_size() -> None:
    field = torch.zeros(1, 1, 1, 10, 1)

    with pytest.raises(ValueError, match="got 10"):
        GradientLoss(x_dim=3, y_dim=3)(field, field)


def test_gradient_loss_rejects_sharded_grid() -> None:
    field = torch.zeros(1, 1, 1, 9, 1)
    loss = GradientLoss(x_dim=3, y_dim=3)

    assert loss.supports_sharding is False
    with pytest.raises(ValueError, match="full-grid"):
        loss(field, field, grid_shard_slice=slice(0, 9))


def test_mse_gradient_combined_config() -> None:
    """The example config validates and gives MSE + weight * gradient loss."""
    config_dir = Path(anemoi.training.config.__file__).parent
    config = OmegaConf.load(config_dir / "training/training_loss/mse_gradient_combined.yaml").datasets.data
    CombinedLossSchema(**config)

    config = DictConfig(config)
    config.loss_weights = [1.0, 0.5]
    config.losses[1].x_dim, config.losses[1].y_dim = 4, 3
    scalers = {
        "pressure_level": (TensorDim.VARIABLE, torch.tensor([1.0, 0.5])),
        "general_variable": (TensorDim.VARIABLE, torch.tensor([2.0, 3.0])),
        "nan_mask_weights": ((TensorDim.BATCH_SIZE, TensorDim.GRID, TensorDim.VARIABLE), torch.ones(1, 1, 1)),
        "node_weights": (TensorDim.GRID, torch.full((12,), 1 / 12)),
        "time_steps": (TensorDim.TIME, torch.ones(1)),
    }
    loss = get_loss_function(config, scalers=scalers)
    pred, target = torch.randn(2, 1, 1, 12, 2), torch.randn(2, 1, 1, 12, 2)

    assert isinstance(loss, CombinedLoss)
    mse, gradient = loss.losses
    assert isinstance(gradient, GradientLoss)
    assert gradient.p == 2
    torch.testing.assert_close(loss(pred, target), mse(pred, target) + 0.5 * gradient(pred, target))
