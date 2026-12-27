# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Spatial gradient loss."""

from __future__ import annotations

from typing import Literal

import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.utils.enums import TensorDim

# Dimensions of the unflattened (y, x) grid inside the
# ``(batch, time, ensemble, y, x, variables)`` layout.
_Y_DIM = -3
_X_DIM = -2


class GradientLoss(BaseLoss):
    """Error of the horizontal gradients on a flattened regular grid.

    With the error ``e = pred - target`` and differences between neighbouring grid points

    ``Dx e(j, i) = e(j, i + 1) - e(j, i)`` and ``Dy e(j, i) = e(j + 1, i) - e(j, i)``,

    the loss of each variable is

    ``sum_(j, i) [ wx(j, i) * |Dx e(j, i)|**p + wy(j, i) * |Dy e(j, i)|**p ]``

    where ``wx`` and ``wy`` are the mean scaler weights of the two points of each pair.
    The differences are linear, so this compares both the size and the direction of the
    gradients of prediction and target.

    Notes
    -----
    * Gradients are per grid spacing, in the (normalised) units of the fields.
    * A pair is dropped if either point has zero weight (e.g. imputed values masked by
      ``nan_mask_weights``) or, with ``ignore_nans``, is NaN. There is no wrap-around at
      the domain edges.
    * The loss does not see a constant offset, so combine it with a pointwise loss such as
      ``MSELoss`` in a ``CombinedLoss``.
    * With ``p=2``, an error wave along a grid axis with a wavelength of ``n`` grid spacings
      has ``4 * sin(pi / n)**2`` times the weight it has in the MSE: 4 at ``n=2``, 1 at
      ``n=6`` and about 0.14 at ``n=17``.
    """

    name: str = "gradient"

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        *,
        p: Literal[1, 2] = 2,
        ignore_nans: bool = False,
    ) -> None:
        """Initialise the gradient loss.

        Parameters
        ----------
        x_dim : int
            Size of the regular-grid x dimension (the fastest-varying one).
        y_dim : int
            Size of the regular-grid y dimension.
        p : {1, 2}, optional
            Exponent of the gradient error. ``1`` is less dominated by a few sharp gradients.
        ignore_nans : bool, optional
            Drop pairs in which the prediction or target is NaN.
        """
        super().__init__(ignore_nans=ignore_nans)

        if x_dim < 2 or y_dim < 2:
            msg = f"x_dim and y_dim must be at least 2, got x_dim={x_dim}, y_dim={y_dim}."
            raise ValueError(msg)
        if p not in (1, 2):
            msg = f"p must be 1 or 2, got {p}."
            raise ValueError(msg)

        self.x_dim = x_dim
        self.y_dim = y_dim
        self.p = p

        # Neighbouring points can be on different shards, so the framework must gather
        # the full grid before calling this loss.
        self.supports_sharding = False

    def _reshape_grid(self, x: torch.Tensor) -> torch.Tensor:
        expected_grid = self.y_dim * self.x_dim
        if x.shape[TensorDim.GRID] != expected_grid:
            msg = (
                "GradientLoss expected the flattened grid dimension to equal "
                f"y_dim * x_dim = {self.y_dim} * {self.x_dim} = {expected_grid}, "
                f"got {x.shape[TensorDim.GRID]}."
            )
            raise ValueError(msg)
        return x.unflatten(int(TensorDim.GRID), (self.y_dim, self.x_dim))

    def _pair_loss(self, error: torch.Tensor, weights: torch.Tensor, dim: int) -> torch.Tensor:
        """Weighted loss of all neighbouring pairs along ``dim``, with the grid flattened."""
        difference = torch.diff(error, dim=dim)
        pair_loss = difference.abs() if self.p == 1 else difference.square()

        n_pairs = difference.shape[dim]
        first, second = weights.narrow(dim, 0, n_pairs), weights.narrow(dim, 1, n_pairs)
        both_valid = (first != 0) & (second != 0)
        pair_weights = torch.where(both_valid, 0.5 * (first + second), 0.0)

        return (pair_loss * pair_weights).flatten(start_dim=_Y_DIM, end_dim=_X_DIM)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        """Compute the weighted gradient loss."""
        if grid_shard_slice is not None:
            msg = (
                "GradientLoss requires full-grid tensors. In normal Anemoi training this is handled by "
                "supports_sharding=False before the loss is called."
            )
            raise ValueError(msg)

        del group  # The training framework gathers sharded tensors before calling this loss.

        error = pred - target
        weights = self.scale(torch.ones_like(error), scaler_indices, without_scalers=without_scalers)
        if scaler_indices is not None:
            error = error[scaler_indices]

        if self.ignore_nans:
            missing = torch.isnan(error)
            error = error.masked_fill(missing, 0.0)
            weights = weights.masked_fill(missing, 0.0)

        error, weights = self._reshape_grid(error), self._reshape_grid(weights)
        pair_losses = torch.cat(
            [self._pair_loss(error, weights, dim) for dim in (_X_DIM, _Y_DIM)],
            dim=int(TensorDim.GRID),
        )
        return self.reduce(pair_losses, squash=squash, squash_mode=squash_mode)
