# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Haar wavelet losses."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Literal

import torch
import torch.nn.functional as F
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.utils.enums import TensorDim

LOGGER = logging.getLogger(__name__)

CoefficientNormalization = Literal["orthonormal", "average"]
LossNormalization = Literal["none", "band", "scale"]
OddSizeMode = Literal["error", "trim", "pad", "replicate"]
ScalerApplication = Literal["pre_transform", "post_transform"]
WaveletLoss = Literal["mse", "huber", "amse"]

DETAIL_SUBBANDS = ("lh", "hl", "hh")
SUBBANDS = (*DETAIL_SUBBANDS, "ll")

# Dimensions of the unflattened (y, x) grid inside the
# ``(batch, time, ensemble, y, x, variables)`` layout.
_Y_DIM = -3
_X_DIM = -2


class HaarWaveletLoss(BaseLoss):
    """2-D Haar wavelet multiscale loss for flattened regular grids.

    The input tensors use Anemoi's standard loss shape
    ``(batch, time, ensemble, grid, variables)``. The flattened grid is
    reshaped to ``(y_dim, x_dim)`` before the wavelet decomposition.

    Notes
    -----
    * With ``loss="mse"``, orthonormal coefficients, ``normalization="none"``
      and all weights equal to one, the loss is *identical* to the scaled
      spatial MSE (Parseval). Scale selectivity only comes from non-uniform
      ``level_weights`` / ``subband_weights``.
    * Any weighted squared error on the coefficients of an invertible linear
      transform is still minimised by the conditional mean, so reweighting
      the MSE alone cannot remove the smoothing caused by forecast
      uncertainty. ``loss="amse"`` adds a per-band amplitude term that
      penalises missing small-scale energy directly (wavelet analogue of the
      AMSE of Subich et al., 2025, arXiv:2501.19374).
    * ``normalization="band"`` / ``"scale"`` rescale each band to its mean
      energy per coefficient (in MSE units). Because coarse coefficients
      aggregate many grid points this strongly emphasises *large* scales for
      red-spectrum errors; use ``"none"`` with explicit ``level_weights`` to
      emphasise small scales.
    """

    name: str = "haar_wavelet"

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        *,
        num_scales: int | None = None,
        level_weights: list[float] | None = None,
        lowpass_weight: float = 1.0,
        subband_weights: Mapping[str, float] | None = None,
        include_lowpass: bool = True,
        normalization: LossNormalization = "none",
        coefficient_normalization: CoefficientNormalization = "orthonormal",
        odd_size_mode: OddSizeMode = "pad",
        loss: WaveletLoss = "mse",
        delta: float = 1.0,
        scaler_application: ScalerApplication = "pre_transform",
        amse_window: int | None = None,
        eps: float = 1e-12,
        ignore_nans: bool = False,
    ) -> None:
        """Initialise a Haar wavelet loss.

        Parameters
        ----------
        x_dim : int
            Size of the regular-grid x dimension.
        y_dim : int
            Size of the regular-grid y dimension.
        num_scales : int | None, optional
            Number of repeated Haar decompositions. Defaults to the maximum
            possible number for ``x_dim``, ``y_dim`` and ``odd_size_mode``.
        level_weights : list[float] | None, optional
            Per-detail-level weights (level 1 = finest). Length must match ``num_scales``.
        lowpass_weight : float, optional
            Weight for the final ``ll`` approximation band.
        subband_weights : Mapping[str, float] | None, optional
            Optional weights for ``lh``, ``hl``, ``hh`` and ``ll`` subbands.
        include_lowpass : bool, optional
            Include the final low-pass approximation coefficients.
        normalization : {"none", "band", "scale"}, optional
            ``"none"`` keeps Anemoi's scaler/reduction semantics (MSE units).
            ``"band"`` rescales each subband by ``grid_size / n_coefficients``
            and ``"scale"`` by ``grid_size / (3 * n_coefficients)`` per detail
            level, i.e. each band contributes its mean energy per coefficient.
        coefficient_normalization : {"orthonormal", "average"}, optional
            Haar coefficient normalization. ``"orthonormal"`` uses the
            energy-preserving divisor 2. ``"average"`` uses divisor 4.
        odd_size_mode : {"error", "trim", "pad", "replicate"}, optional
            How to handle odd spatial dimensions at each level. ``"pad"`` pads
            with zeros (creates an artificial edge in the detail bands),
            ``"replicate"`` repeats the last row/column (no artificial edge).
        loss : {"mse", "huber", "amse"}, optional
            ``"mse"``/``"huber"`` are pointwise losses on the residual
            coefficients. ``"amse"`` compares band energies and coherence of
            prediction and target (see class notes).
        delta : float, optional
            Huber threshold when ``loss="huber"``, in the units of the
            (unscaled) wavelet coefficients when ``scaler_application="post_transform"``.
        scaler_application : {"pre_transform", "post_transform"}, optional
            ``"pre_transform"`` multiplies the spatial fields by
            ``sqrt(scaler)`` before the transform (exactly reproduces scaled
            MSE). ``"post_transform"`` transforms the unscaled fields and
            weights each coefficient by the scaler averaged over its support;
            required for a meaningful Huber ``delta``.
        amse_window : int | None, optional
            For ``loss="amse"``: side length, in grid points of the original
            grid, of the non-overlapping windows over which band energies are
            pooled (``ceil(amse_window / 2**level)`` coefficients at each level).
            ``None`` pools over the whole domain.
        eps : float, optional
            Numerical floor used in the AMSE amplitude/coherence terms.
        ignore_nans : bool, optional
            Mask NaNs in predictions or targets before computing residuals.
        """
        super().__init__(ignore_nans=ignore_nans)

        if x_dim <= 0 or y_dim <= 0:
            msg = f"x_dim and y_dim must be positive, got x_dim={x_dim}, y_dim={y_dim}."
            raise ValueError(msg)
        if normalization not in ("none", "band", "scale"):
            msg = f"Unknown normalization {normalization!r}; expected one of 'none', 'band' or 'scale'."
            raise ValueError(msg)
        if coefficient_normalization not in ("orthonormal", "average"):
            msg = (
                f"Unknown coefficient_normalization {coefficient_normalization!r}; "
                "expected 'orthonormal' or 'average'."
            )
            raise ValueError(msg)
        if odd_size_mode not in ("error", "trim", "pad", "replicate"):
            msg = (
                f"Unknown odd_size_mode {odd_size_mode!r}; "
                "expected one of 'error', 'trim', 'pad' or 'replicate'."
            )
            raise ValueError(msg)
        if loss not in ("mse", "huber", "amse"):
            msg = f"Unknown wavelet loss {loss!r}; expected 'mse', 'huber' or 'amse'."
            raise ValueError(msg)
        if delta <= 0:
            msg = f"delta must be positive, got {delta}."
            raise ValueError(msg)
        if scaler_application not in ("pre_transform", "post_transform"):
            msg = (
                f"Unknown scaler_application {scaler_application!r}; "
                "expected 'pre_transform' or 'post_transform'."
            )
            raise ValueError(msg)
        if amse_window is not None and amse_window < 1:
            msg = f"amse_window must be a positive integer or None, got {amse_window}."
            raise ValueError(msg)
        if eps <= 0:
            msg = f"eps must be positive, got {eps}."
            raise ValueError(msg)

        max_scales = self._max_decomposition_levels(y_dim, x_dim, odd_size_mode)
        if num_scales is None:
            num_scales = max_scales
        if num_scales < 1:
            msg = f"num_scales must be at least 1 for HaarWaveletLoss, got {num_scales}."
            raise ValueError(msg)
        if num_scales > max_scales:
            msg = (
                f"num_scales={num_scales} exceeds the {max_scales} available Haar levels "
                f"for grid ({y_dim}, {x_dim}) with odd_size_mode={odd_size_mode!r}."
            )
            raise ValueError(msg)

        if level_weights is None:
            level_weights = [1.0] * num_scales
        if len(level_weights) != num_scales:
            msg = f"Expected {num_scales} level_weights, got {len(level_weights)}."
            raise ValueError(msg)
        if any(weight < 0 for weight in level_weights):
            msg = "level_weights must be non-negative."
            raise ValueError(msg)
        if lowpass_weight < 0:
            msg = "lowpass_weight must be non-negative."
            raise ValueError(msg)

        resolved_subband_weights = dict.fromkeys(SUBBANDS, 1.0)
        if subband_weights is not None:
            unknown = set(subband_weights) - set(SUBBANDS)
            if unknown:
                msg = f"Unknown Haar subband weight keys {sorted(unknown)}; expected keys from {SUBBANDS}."
                raise ValueError(msg)
            resolved_subband_weights.update(subband_weights)
        if any(weight < 0 for weight in resolved_subband_weights.values()):
            msg = "subband_weights must be non-negative."
            raise ValueError(msg)

        if loss == "huber" and scaler_application == "pre_transform":
            LOGGER.warning(
                "HaarWaveletLoss: loss='huber' with scaler_application='pre_transform' compares delta=%s "
                "against coefficients multiplied by sqrt(scalers); with unit-sum node weights these are "
                "tiny and Huber reduces to 0.5 * MSE. Use scaler_application='post_transform'.",
                delta,
            )
        uniform_weights = (
            include_lowpass
            and lowpass_weight == 1.0
            and all(w == 1.0 for w in level_weights)
            and all(w == 1.0 for w in resolved_subband_weights.values())
        )
        if loss == "mse" and normalization == "none" and coefficient_normalization == "orthonormal" and uniform_weights:
            LOGGER.warning(
                "HaarWaveletLoss with uniform weights, loss='mse' and normalization='none' is "
                "mathematically equivalent to the spatial MSE. Set level_weights to emphasise scales.",
            )

        self.x_dim = x_dim
        self.y_dim = y_dim
        self.wavelet_scales = num_scales
        self.num_scales = num_scales + int(include_lowpass)
        self.level_weights = [float(weight) for weight in level_weights]
        self.lowpass_weight = float(lowpass_weight)
        self.subband_weights = {name: float(weight) for name, weight in resolved_subband_weights.items()}
        self.include_lowpass = include_lowpass
        self.normalization = normalization
        self.coefficient_normalization = coefficient_normalization
        self.odd_size_mode = odd_size_mode
        self.loss = loss
        self.delta = delta
        self.scaler_application = scaler_application
        self.amse_window = amse_window
        self.eps = eps

        # Unweighted per-band losses of the last forward call, for diagnostics/logging.
        self.last_band_losses: dict[str, torch.Tensor] = {}

        # The framework will gather grid-sharded tensors before calling losses
        # that do not support sharding. A 2-D wavelet transform needs the full
        # rectangular grid on each rank.
        self.supports_sharding = False

    @staticmethod
    def _max_decomposition_levels(height: int, width: int, odd_size_mode: OddSizeMode) -> int:
        """Return how many 2-D Haar decomposition levels can be applied."""
        levels = 0
        while height >= 2 and width >= 2:
            if odd_size_mode == "error" and (height % 2 != 0 or width % 2 != 0):
                break
            if odd_size_mode in ("pad", "replicate"):
                height = (height + 1) // 2
                width = (width + 1) // 2
            else:
                height = height // 2
                width = width // 2
            levels += 1
        return levels

    def _reshape_grid(self, x: torch.Tensor) -> torch.Tensor:
        expected_grid = self.y_dim * self.x_dim
        if x.shape[TensorDim.GRID] != expected_grid:
            msg = (
                "HaarWaveletLoss expected the flattened grid dimension to equal "
                f"y_dim * x_dim = {self.y_dim} * {self.x_dim} = {expected_grid}, "
                f"got {x.shape[TensorDim.GRID]}."
            )
            raise ValueError(msg)
        return x.unflatten(int(TensorDim.GRID), (self.y_dim, self.x_dim))

    def _prepare_even_grid(self, x: torch.Tensor, level: int) -> torch.Tensor:
        height = x.shape[_Y_DIM]
        width = x.shape[_X_DIM]
        pad_height = height % 2
        pad_width = width % 2

        if pad_height == 0 and pad_width == 0:
            return x

        if self.odd_size_mode == "error":
            msg = (
                "HaarWaveletLoss encountered an odd grid size at decomposition "
                f"level {level}: height={height}, width={width}."
            )
            raise ValueError(msg)

        if self.odd_size_mode == "trim":
            return x[..., : height - pad_height, : width - pad_width, :]

        if pad_height:
            edge = x[..., -1:, :, :]
            x = torch.cat([x, edge if self.odd_size_mode == "replicate" else torch.zeros_like(edge)], dim=_Y_DIM)
        if pad_width:
            edge = x[..., :, -1:, :]
            x = torch.cat([x, edge if self.odd_size_mode == "replicate" else torch.zeros_like(edge)], dim=_X_DIM)
        return x

    @staticmethod
    def _quadrants(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return x[..., 0::2, 0::2, :], x[..., 0::2, 1::2, :], x[..., 1::2, 0::2, :], x[..., 1::2, 1::2, :]

    def _haar_step(self, x: torch.Tensor, level: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Apply one separable 2-D Haar decomposition step."""
        top_left, top_right, bottom_left, bottom_right = self._quadrants(self._prepare_even_grid(x, level))

        divisor = 2.0 if self.coefficient_normalization == "orthonormal" else 4.0
        ll = (top_left + top_right + bottom_left + bottom_right) / divisor
        lh = (top_left - top_right + bottom_left - bottom_right) / divisor
        hl = (top_left + top_right - bottom_left - bottom_right) / divisor
        hh = (top_left - top_right - bottom_left + bottom_right) / divisor
        return ll, {"lh": lh, "hl": hl, "hh": hh}

    def _pool_weights(self, weights: torch.Tensor, level: int) -> torch.Tensor:
        """Average spatial weights over the 2x2 support of each coefficient."""
        top_left, top_right, bottom_left, bottom_right = self._quadrants(self._prepare_even_grid(weights, level))
        return (top_left + top_right + bottom_left + bottom_right) / 4.0

    @staticmethod
    def _flatten_coefficients(x: torch.Tensor) -> torch.Tensor:
        return x.flatten(start_dim=int(TensorDim.GRID), end_dim=int(TensorDim.GRID) + 1)

    def _coefficient_loss(self, coefficients: torch.Tensor) -> torch.Tensor:
        if self.loss == "mse":
            return torch.square(coefficients)

        diff = torch.abs(coefficients)
        return torch.where(diff < self.delta, 0.5 * torch.square(coefficients), self.delta * (diff - 0.5 * self.delta))

    @staticmethod
    def _window_sum(x: torch.Tensor, window: int | None) -> torch.Tensor:
        """Sum ``(..., y, x, v)`` over non-overlapping windows -> ``(..., n_windows, v)``."""
        if window is None:
            return x.sum(dim=(_Y_DIM, _X_DIM)).unsqueeze(-2)

        height, width = x.shape[_Y_DIM], x.shape[_X_DIM]
        win_y, win_x = min(window, height), min(window, width)
        pad_y, pad_x = (-height) % win_y, (-width) % win_x
        if pad_y or pad_x:
            x = F.pad(x, (0, 0, 0, pad_x, 0, pad_y), mode="constant", value=0.0)
        n_y, n_x = x.shape[_Y_DIM] // win_y, x.shape[_X_DIM] // win_x
        x = x.unflatten(_X_DIM, (n_x, win_x)).unflatten(_Y_DIM - 1, (n_y, win_y))
        # layout: (..., n_y, win_y, n_x, win_x, v)
        return x.sum(dim=(-4, -2)).flatten(start_dim=-3, end_dim=-2)

    def _amse(
        self,
        pred_coefficients: torch.Tensor,
        target_coefficients: torch.Tensor,
        weights: torch.Tensor | None,
        level: int,
    ) -> torch.Tensor:
        """Windowed wavelet AMSE: amplitude mismatch plus decorrelation penalty."""
        window = None if self.amse_window is None else max(1, -(-self.amse_window // 2**level))
        with torch.amp.autocast(device_type=pred_coefficients.device.type, enabled=False):
            pred_c = pred_coefficients.float()
            target_c = target_coefficients.float()
            pp, tt, pt = pred_c * pred_c, target_c * target_c, pred_c * target_c
            if weights is not None:
                weights = weights.float()
                pp, tt, pt = pp * weights, tt * weights, pt * weights
            energy_pred = self._window_sum(pp, window)
            energy_target = self._window_sum(tt, window)
            cross = self._window_sum(pt, window)

            amp_pred = torch.sqrt(energy_pred + self.eps)
            amp_target = torch.sqrt(energy_target + self.eps)
            coherence = cross / (amp_pred * amp_target)
            return torch.square(amp_pred - amp_target) + 2.0 * torch.maximum(energy_pred, energy_target) * (
                1.0 - coherence
            )

    def _normalize_loss(self, loss_tensor: torch.Tensor, n_coefficients: int, subbands_in_scale: int) -> torch.Tensor:
        if self.normalization == "none":
            return loss_tensor

        grid_size = self.x_dim * self.y_dim
        divisor = n_coefficients if self.normalization == "band" else n_coefficients * subbands_in_scale
        return loss_tensor * (grid_size / divisor)

    def _spatial_weights(
        self,
        like: torch.Tensor,
        scaler_indices: tuple[int, ...] | None,
        without_scalers: list[str] | list[int] | None,
    ) -> torch.Tensor | None:
        """Return the combined scaler tensor broadcast to ``like`` (subset by ``scaler_indices``)."""
        if len(self.scaler) == 0:
            return None
        return self.scale(torch.ones_like(like), scaler_indices, without_scalers=without_scalers)

    def _band_loss(
        self,
        coefficients: list[torch.Tensor],
        weights: torch.Tensor | None,
        level: int,
        subbands_in_scale: int,
        squash: bool,
        squash_mode: Squash_mode,
    ) -> torch.Tensor:
        n_coefficients = coefficients[0].shape[_Y_DIM] * coefficients[0].shape[_X_DIM]
        if self.loss == "amse":
            loss_tensor = self._amse(coefficients[0], coefficients[1], weights, level)
        else:
            loss_tensor = self._coefficient_loss(coefficients[0])
            if weights is not None:
                loss_tensor = loss_tensor * weights
            loss_tensor = self._flatten_coefficients(loss_tensor)
        loss_tensor = self._normalize_loss(loss_tensor, n_coefficients, subbands_in_scale)
        return self.reduce(loss_tensor, squash=squash, group=None, squash_mode=squash_mode)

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
        """Compute the weighted Haar wavelet loss."""
        if grid_shard_slice is not None:
            msg = (
                "HaarWaveletLoss requires full-grid tensors. In normal Anemoi training this is handled by "
                "supports_sharding=False before the loss is called."
            )
            raise ValueError(msg)

        del group  # This loss asks the training framework to gather sharded tensors before calling it.

        pred, target = self.mask_nans(pred, target)
        weights = self._spatial_weights(pred, scaler_indices, without_scalers)
        if scaler_indices is not None:
            pred, target = pred[scaler_indices], target[scaler_indices]

        fields = [pred, target] if self.loss == "amse" else [pred - target]
        coefficient_weights = None
        if weights is not None:
            if self.scaler_application == "pre_transform":
                sqrt_weights = torch.sqrt(weights)
                fields = [field * sqrt_weights for field in fields]
            else:
                coefficient_weights = self._reshape_grid(weights)
        currents = [self._reshape_grid(field) for field in fields]
        n_variables = currents[0].shape[-1]

        self.last_band_losses = {}
        weighted_losses: list[torch.Tensor] = []
        for level in range(1, self.wavelet_scales + 1):
            steps = [self._haar_step(current, level) for current in currents]
            currents = [step[0] for step in steps]
            if coefficient_weights is not None:
                coefficient_weights = self._pool_weights(coefficient_weights, level)
            for subband_name in DETAIL_SUBBANDS:
                weight = self.level_weights[level - 1] * self.subband_weights[subband_name]
                if weight == 0.0:
                    continue
                band_loss = self._band_loss(
                    [step[1][subband_name] for step in steps],
                    coefficient_weights,
                    level,
                    subbands_in_scale=len(DETAIL_SUBBANDS),
                    squash=squash,
                    squash_mode=squash_mode,
                )
                self.last_band_losses[f"level{level}_{subband_name}"] = band_loss.detach()
                weighted_losses.append(weight * band_loss)

        if self.include_lowpass and self.lowpass_weight != 0.0 and self.subband_weights["ll"] != 0.0:
            band_loss = self._band_loss(
                currents,
                coefficient_weights,
                self.wavelet_scales,
                subbands_in_scale=1,
                squash=squash,
                squash_mode=squash_mode,
            )
            self.last_band_losses["lowpass_ll"] = band_loss.detach()
            weighted_losses.append(self.lowpass_weight * self.subband_weights["ll"] * band_loss)

        if not weighted_losses:
            zero = pred.new_zeros(())
            if squash:
                return zero
            return pred.new_zeros((n_variables,))

        return torch.stack(weighted_losses).sum(dim=0)
