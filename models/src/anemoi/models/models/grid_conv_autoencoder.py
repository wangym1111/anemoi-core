# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Grid-native convolutional autoencoder for data on a regular (limited-area) grid.

The graph autoencoder decodes each grid point from a few hidden-mesh nodes, so its decoder
imprints the mesh on the output. This model works on the data grid itself: the flattened
grid is reshaped to an image ``(ny, nx)``, the encoder is a stack of residual convolution
blocks with 2x downsampling, and the decoder mirrors it with smooth (bilinear or bicubic)
upsampling followed by convolutions. Every operation is translation-equivariant, so the
decoder has no fixed cells and no seams; the latent state is a coarse image
``(latent_channels, ny / f, nx / f)`` with ``f = 2 ** (len(channels) - 1)``.

The data grid must be a regular grid flattened in row-major order, as in an anemoi dataset
built from a regional model (e.g. a Lambert-conformal grid). ``grid_shape`` can be given or
is inferred from the node coordinates; either way it is checked against them.

Optionally (``grid_conv.latent_transformer.num_layers > 0``) a transformer works on the latent
grid: after the last convolution stage of the encoder and before the first upsampling stage of
the decoder. It uses neighbourhood attention: every latent cell attends to the cells within
``window_radius`` of it, with a learned bias per relative offset. Unlike global attention this
keeps the decoder local (a latent increment changes the output only within a bounded distance,
which latent-space localisation in DA relies on), and unlike fixed (Swin) windows it has no
window boundaries that could imprint seams.

The graph only needs the data nodes: no hidden nodes and no edges are used.
"""

import logging
from typing import Optional

import einops
import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import HeteroData

from anemoi.models.distributed.shapes import DatasetShardSizes
from anemoi.models.layers.residual import NoResidual
from anemoi.models.models.base import BaseGraphModel
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)

# Decoder target features that feed the input to the decoder outside the latent state.
INPUT_LEAKING_TARGET_FEATURES = {"encoded_data", "prognostics"}


# --------------------------------------------------------------------------- #
# Grid geometry
# --------------------------------------------------------------------------- #


def latlon_to_xyz(latlon: Tensor) -> Tensor:
    """``(..., 2)`` latitude/longitude in radians to unit vectors ``(..., 3)``."""
    lat, lon = latlon[..., 0], latlon[..., 1]
    return torch.stack((torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)), dim=-1)


def xyz_to_latlon(xyz: Tensor) -> Tensor:
    """Unit (or unnormalised) vectors ``(..., 3)`` to latitude/longitude in radians ``(..., 2)``."""
    xyz = xyz / xyz.norm(dim=-1, keepdim=True)
    return torch.stack((torch.asin(xyz[..., 2].clamp(-1.0, 1.0)), torch.atan2(xyz[..., 1], xyz[..., 0])), dim=-1)


def infer_grid_shape(latlon: Tensor) -> tuple[int, int]:
    """Infer ``(ny, nx)`` of a regular grid flattened in row-major order from its coordinates.

    Consecutive points are one grid spacing apart except where a row ends and the next one
    starts; those wrap-arounds give the row length.
    """
    xyz = latlon_to_xyz(latlon.double())
    step = (xyz[1:] - xyz[:-1]).norm(dim=-1)
    jumps = torch.nonzero(step > 3.0 * step.median()).flatten() + 1
    n_grid = latlon.shape[0]
    if jumps.numel() == 0:
        msg = "Cannot infer grid_shape: the grid has no row wrap-arounds. Set model.grid_conv.grid_shape."
        raise ValueError(msg)
    nx = int(jumps[0])
    expected = torch.arange(1, n_grid // nx, dtype=jumps.dtype) * nx
    if n_grid % nx != 0 or jumps.numel() != expected.numel() or not torch.equal(jumps, expected):
        msg = (
            f"Cannot infer grid_shape from {n_grid} grid points: the coordinates are not a regular grid "
            "flattened in row-major order. Set model.grid_conv.grid_shape, or use a graph model."
        )
        raise ValueError(msg)
    return n_grid // nx, nx


def check_grid_shape(latlon: Tensor, grid_shape: tuple[int, int], max_spacing_ratio: float = 2.0) -> None:
    """Raise unless the coordinates reshaped to ``grid_shape`` form a regular grid."""
    ny, nx = grid_shape
    if ny * nx != latlon.shape[0]:
        msg = f"grid_shape {grid_shape} has {ny * nx} points, the dataset has {latlon.shape[0]}."
        raise ValueError(msg)
    if ny < 2 or nx < 2:
        msg = f"grid_shape {grid_shape} must have at least 2 points in each direction."
        raise ValueError(msg)
    xyz = latlon_to_xyz(latlon.double()).reshape(ny, nx, 3)
    for axis, name in ((1, "x"), (0, "y")):
        spacing = torch.diff(xyz, dim=axis).norm(dim=-1)
        ratio = float(spacing.max() / spacing.median().clamp_min(1e-12))
        if ratio > max_spacing_ratio:
            msg = (
                f"With grid_shape {grid_shape} the {name}-spacing varies by a factor {ratio:.1f}: the data "
                "is not a regular grid in row-major order with this shape."
            )
            raise ValueError(msg)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channels of each grid point separately.

    Unlike GroupNorm/BatchNorm it uses no statistics over the domain, so every output stays a
    local function of the input: a latent perturbation changes the decoded field only near it.
    """

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


def _norm(channels: int, kind: str) -> nn.Module:
    if kind == "channel_layer":
        return ChannelLayerNorm(channels)
    if kind == "none":
        return nn.Identity()
    msg = f"Unknown norm {kind!r}; use 'channel_layer' or 'none'."
    raise ValueError(msg)


def _conv3x3(in_channels: int, out_channels: int, padding_mode: str, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, padding_mode=padding_mode)


class ResidualBlock(nn.Module):
    """``norm -> SiLU -> conv3x3 -> norm -> SiLU -> conv3x3`` plus a (1x1-projected) skip."""

    def __init__(self, in_channels: int, out_channels: int, *, norm: str, padding_mode: str) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _norm(in_channels, norm),
            nn.SiLU(),
            _conv3x3(in_channels, out_channels, padding_mode),
            _norm(out_channels, norm),
            nn.SiLU(),
            _conv3x3(out_channels, out_channels, padding_mode),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.block(x)


class Downsample(nn.Module):
    """2x downsampling: average pooling then conv3x3 (``avgpool``), or a stride-2 conv3x3 (``conv``)."""

    def __init__(self, in_channels: int, out_channels: int, *, mode: str, padding_mode: str) -> None:
        super().__init__()
        if mode == "avgpool":
            self.op = nn.Sequential(nn.AvgPool2d(2), _conv3x3(in_channels, out_channels, padding_mode))
        elif mode == "conv":
            self.op = _conv3x3(in_channels, out_channels, padding_mode, stride=2)
        else:
            msg = f"Unknown downsample mode {mode!r}; use 'avgpool' or 'conv'."
            raise ValueError(msg)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """2x smooth interpolation (bilinear or bicubic) then conv3x3; no transposed convolution."""

    def __init__(self, in_channels: int, out_channels: int, *, mode: str, padding_mode: str) -> None:
        super().__init__()
        if mode not in ("bilinear", "bicubic"):
            msg = f"Unknown upsample mode {mode!r}; use 'bilinear' or 'bicubic'."
            raise ValueError(msg)
        self.mode = mode
        self.conv = _conv3x3(in_channels, out_channels, padding_mode)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode=self.mode, align_corners=False))


def _run(module: nn.Module, x: Tensor, use_checkpoint: bool) -> Tensor:
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(module, x, use_reentrant=False)
    return module(x)


# --------------------------------------------------------------------------- #
# Latent transformer (neighbourhood attention on the latent image)
# --------------------------------------------------------------------------- #


def neighborhood_attention(q: Tensor, k: Tensor, v: Tensor, radius: int, bias: Optional[Tensor] = None) -> Tensor:
    """Attention of every cell of an image to the cells within ``radius`` of it.

    ``q``, ``k``, ``v`` have shape ``(n, heads, h, w, head_dim)``. Cell ``(i, j)`` attends to the
    cells ``(i + dy, j + dx)`` with ``|dy|, |dx| <= radius`` that lie inside the image; ``bias``
    ``(heads, (2 * radius + 1) ** 2)`` is a learned score per head and relative offset, with
    offsets ordered row-major from ``(-radius, -radius)``. The window is centred on each cell (no
    fixed window partition), so the operation is translation-equivariant away from the boundary
    and the output at a cell does not depend on cells further than ``radius`` away.

    Cost and memory are linear in the number of cells: the ``(2 * radius + 1) ** 2`` offsets are
    visited one at a time and only their scores are stored.
    """
    n, heads, h, w, head_dim = q.shape
    size = 2 * radius + 1
    pad = (0, 0, radius, radius, radius, radius)
    k_pad, v_pad = F.pad(k, pad), F.pad(v, pad)
    inside = F.pad(torch.ones(h, w, dtype=torch.bool, device=q.device), (radius, radius, radius, radius))
    offsets = [(dy, dx) for dy in range(size) for dx in range(size)]

    scale = head_dim**-0.5
    scores = torch.stack([(q * k_pad[:, :, dy : dy + h, dx : dx + w]).sum(-1) for dy, dx in offsets], dim=2) * scale
    if bias is not None:
        scores = scores + bias.to(scores.dtype)[None, :, :, None, None]
    valid = torch.stack([inside[dy : dy + h, dx : dx + w] for dy, dx in offsets])  # (offsets, h, w)
    weights = scores.masked_fill(~valid, float("-inf")).softmax(dim=2)  # the centre is always valid

    out = torch.zeros_like(q)
    for o, (dy, dx) in enumerate(offsets):
        out = out + weights[:, :, o, ..., None] * v_pad[:, :, dy : dy + h, dx : dx + w]
    return out


class LatentTransformerBlock(nn.Module):
    """Pre-norm transformer block on an image ``(n, channels, h, w)`` with neighbourhood attention.

    LayerNorm acts on the channels of each cell separately (as ``ChannelLayerNorm``), and the
    attention and MLP output projections start at zero, so a new block is the identity: a model
    with it reproduces the trained convolutional autoencoder it is warm-started from.
    """

    def __init__(self, channels: int, *, num_heads: int, window_radius: int, mlp_hidden_ratio: int) -> None:
        super().__init__()
        if channels % num_heads != 0:
            msg = f"latent_transformer.num_heads ({num_heads}) must divide the bottleneck channels ({channels})."
            raise ValueError(msg)
        if window_radius < 1:
            msg = f"latent_transformer.window_radius must be at least 1, got {window_radius}."
            raise ValueError(msg)
        self.num_heads = num_heads
        self.window_radius = window_radius
        self.norm_attn = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, (2 * window_radius + 1) ** 2))
        self.norm_mlp = nn.LayerNorm(channels)
        hidden = mlp_hidden_ratio * channels
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))
        for layer in (self.proj, self.mlp[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        t = x.permute(0, 2, 3, 1)  # (n, h, w, channels)
        qkv = einops.rearrange(
            self.qkv(self.norm_attn(t)), "n h w (three heads d) -> three n heads h w d", three=3, heads=self.num_heads
        )
        attn = neighborhood_attention(qkv[0], qkv[1], qkv[2], self.window_radius, self.relative_bias)
        t = t + self.proj(einops.rearrange(attn, "n heads h w d -> n h w (heads d)"))
        t = t + self.mlp(self.norm_mlp(t))
        return t.permute(0, 3, 1, 2).contiguous()


class LatentTransformer(nn.Module):
    """``num_layers`` ``LatentTransformerBlock``; with ``num_layers == 0`` it is the identity and has no parameters.

    Each block widens the reach of the encoder or decoder by ``window_radius`` latent cells.
    """

    def __init__(
        self,
        channels: int,
        *,
        num_layers: int = 0,
        num_heads: int = 8,
        window_radius: int = 3,
        mlp_hidden_ratio: int = 4,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.reach = num_layers * window_radius
        self.blocks = nn.ModuleList(
            LatentTransformerBlock(
                channels, num_heads=num_heads, window_radius=window_radius, mlp_hidden_ratio=mlp_hidden_ratio
            )
            for _ in range(num_layers)
        )

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = _run(block, x, self.gradient_checkpointing)
        return x


class GridConvEncoder(nn.Module):
    """Image ``(n, in_channels, H, W)`` to latent ``(n, latent_channels, H / f, W / f)``."""

    def __init__(
        self,
        in_channels: int,
        *,
        channels: list[int],
        latent_channels: int,
        num_res_blocks: int,
        norm: str,
        padding_mode: str,
        downsample: str,
        gradient_checkpointing: bool,
        latent_transformer: Optional[dict] = None,
    ) -> None:
        super().__init__()
        block = dict(norm=norm, padding_mode=padding_mode)
        self.gradient_checkpointing = gradient_checkpointing
        self.stem = _conv3x3(in_channels, channels[0], padding_mode)
        stages = []
        for level, ch in enumerate(channels):
            layers = [ResidualBlock(ch, ch, **block) for _ in range(num_res_blocks)]
            if level < len(channels) - 1:
                layers.append(Downsample(ch, channels[level + 1], mode=downsample, padding_mode=padding_mode))
            stages.append(nn.Sequential(*layers))
        self.stages = nn.ModuleList(stages)
        # Optional neighbourhood-attention transformer on the bottleneck, before the latent projection.
        self.transformer = LatentTransformer(
            channels[-1], gradient_checkpointing=gradient_checkpointing, **(latent_transformer or {})
        )
        self.head = nn.Sequential(
            _norm(channels[-1], norm), nn.SiLU(), nn.Conv2d(channels[-1], latent_channels, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = _run(stage, x, self.gradient_checkpointing)
        return self.head(self.transformer(x))


class GridConvDecoder(nn.Module):
    """Latent ``(n, latent_channels, h, w)`` (plus target features at full size) to ``(n, out, H, W)``."""

    def __init__(
        self,
        out_channels: int,
        target_channels: int,
        *,
        channels: list[int],
        latent_channels: int,
        num_res_blocks: int,
        norm: str,
        padding_mode: str,
        upsample: str,
        gradient_checkpointing: bool,
        latent_transformer: Optional[dict] = None,
    ) -> None:
        super().__init__()
        block = dict(norm=norm, padding_mode=padding_mode)
        self.gradient_checkpointing = gradient_checkpointing
        self.target_channels = target_channels
        self.stem = _conv3x3(latent_channels, channels[-1], padding_mode)
        # Optional neighbourhood-attention transformer on the latent grid, before upsampling.
        self.transformer = LatentTransformer(
            channels[-1], gradient_checkpointing=gradient_checkpointing, **(latent_transformer or {})
        )
        stages = []
        for level in range(len(channels) - 1, -1, -1):
            ch = channels[level]
            layers = [ResidualBlock(ch, ch, **block) for _ in range(num_res_blocks)]
            if level > 0:
                layers.append(Upsample(ch, channels[level - 1], mode=upsample, padding_mode=padding_mode))
            stages.append(nn.Sequential(*layers))
        self.stages = nn.ModuleList(stages)
        # Target features (coordinates, forcings at the output time) join at full resolution.
        self.fuse = ResidualBlock(channels[0] + target_channels, channels[0], **block)
        self.head = nn.Sequential(
            _norm(channels[0], norm), nn.SiLU(), nn.Conv2d(channels[0], out_channels, 1)
        )

    def forward(self, z: Tensor, target: Optional[Tensor]) -> Tensor:
        x = self.transformer(self.stem(z))
        for stage in self.stages:
            x = _run(stage, x, self.gradient_checkpointing)
        if self.target_channels:
            x = torch.cat((x, target), dim=1)
        return self.head(_run(self.fuse, x, self.gradient_checkpointing))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class AnemoiModelGridConvAutoEncoder(BaseGraphModel):
    """Convolutional autoencoder on a regular data grid, with the anemoi model interface.

    Encoder: convolutions with downsampling, then (optionally) the latent transformer.
    Decoder: (optionally) the latent transformer, then smooth upsampling and convolutions.

    Configured by ``model.grid_conv`` (see ``GridConvSchema``); dataset routing, decoder
    target features, residual and bounding come from the usual ``model`` sections. The
    mapper and processor sections are not used.

    ``encode_latent`` returns ``z`` of shape ``batch x latent_grid x latent_channels``, with the
    latent grid flattened in row-major order; ``latent_coordinates`` gives its lat/lon.
    """

    def __init__(
        self,
        *,
        model_config: DotDict,
        data_indices: dict,
        statistics: dict,
        n_step_input: int,
        n_step_output: int,
        graph_data: HeteroData,
    ) -> None:
        super().__init__(
            model_config=model_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
            graph_data=graph_data,
        )

    # ----------------------------------------------------------- graph: data nodes only
    def _hidden_names_in_graph(self) -> list[str]:
        return [name for name in self._as_hidden_node_names(self._graph_name_hidden) if name in self._graph_data.node_types]

    def _build_named_node_attributes_graph(self) -> HeteroData:
        node_attributes_graph = HeteroData()
        for name in [*self.dataset_names, *self._hidden_names_in_graph()]:
            node_attributes_graph[name].x = self._graph_data[name].x
            node_attributes_graph[name].num_nodes = self._graph_data[name].num_nodes
        return node_attributes_graph

    def _assert_hidden_nodes_name(self, hidden_nodes_name) -> None:
        """Hidden nodes are not used: the latent state lives on a coarsened data grid."""

    def _calculate_input_dim_latent(self) -> int:
        return 0

    # ----------------------------------------------------------- networks
    def _build_networks(self, model_config: DotDict) -> None:
        cfg = model_config.grid_conv
        if len(self.input_datasets) != 1 or self.input_datasets != self.target_datasets:
            msg = (
                f"{type(self).__name__} supports one dataset that is both encoded and decoded, got inputs "
                f"{self.input_datasets} and targets {self.target_datasets}."
            )
            raise ValueError(msg)

        channels = [int(c) for c in cfg.channels]
        self.downsampling_factor = 2 ** (len(channels) - 1)
        common = dict(
            channels=channels,
            latent_channels=int(cfg.latent_channels),
            num_res_blocks=int(cfg.num_res_blocks),
            norm=str(cfg.norm),
            padding_mode=str(cfg.padding_mode),
            gradient_checkpointing=bool(cfg.gradient_checkpointing),
            latent_transformer=self._latent_transformer_settings(cfg),
        )

        grid_shapes = cfg.get("grid_shape") or {}
        self.grid_shapes: dict[str, tuple[int, int]] = {}
        self.latent_shapes: dict[str, tuple[int, int]] = {}
        self.encoder = nn.ModuleDict()
        self.decoder = nn.ModuleDict()
        for dataset_name in self.input_datasets:
            latlon = self.node_attributes.get_coordinates(dataset_name)[:, :2]
            shape = grid_shapes.get(dataset_name)
            shape = tuple(int(n) for n in shape) if shape is not None else infer_grid_shape(latlon)
            check_grid_shape(latlon, shape)
            self.grid_shapes[dataset_name] = shape
            f = self.downsampling_factor
            self.latent_shapes[dataset_name] = (-(-shape[0] // f), -(-shape[1] // f))
            self.register_buffer(f"latent_latlons_{dataset_name}", self._coarsen_coordinates(latlon, shape), persistent=True)
            LOGGER.info(
                "%s | dataset %s: grid %s -> latent grid %s x %d channels; latent transformer: %d layers per side, "
                "window radius %d cells",
                type(self).__name__,
                dataset_name,
                shape,
                self.latent_shapes[dataset_name],
                common["latent_channels"],
                common["latent_transformer"]["num_layers"],
                common["latent_transformer"]["window_radius"],
            )

            self.encoder[self.dataset2encoder[dataset_name]] = GridConvEncoder(
                self.input_dim[dataset_name], downsample=str(cfg.downsample), **common
            )
            self.decoder[self.dataset2decoder[dataset_name]] = GridConvDecoder(
                self.output_dim[dataset_name], self.target_dim[dataset_name], upsample=str(cfg.upsample), **common
            )

    @staticmethod
    def _latent_transformer_settings(cfg: DotDict) -> dict:
        """``grid_conv.latent_transformer`` with defaults; ``num_layers: 0`` (the default) disables it."""
        settings = {"num_layers": 0, "num_heads": 8, "window_radius": 3, "mlp_hidden_ratio": 4}
        settings.update({key: int(value) for key, value in (cfg.get("latent_transformer") or {}).items()})
        return settings

    # ----------------------------------------------------------- image <-> grid
    def _pad(self, x: Tensor) -> Tensor:
        """Pad ``(n, c, ny, nx)`` at the bottom/right to multiples of the downsampling factor."""
        f = self.downsampling_factor
        pad_y, pad_x = -x.shape[-2] % f, -x.shape[-1] % f
        if pad_y or pad_x:
            x = F.pad(x, (0, pad_x, 0, pad_y), mode="replicate")
        return x

    def _coarsen_coordinates(self, latlon: Tensor, shape: tuple[int, int]) -> Tensor:
        """Lat/lon in radians ``(n_latent, 2)`` of the latent cells: mean of their grid points."""
        xyz = einops.rearrange(latlon_to_xyz(latlon.double()), "(h w) c -> 1 c h w", h=shape[0], w=shape[1])
        coarse = F.avg_pool2d(self._pad(xyz), self.downsampling_factor)
        return xyz_to_latlon(einops.rearrange(coarse, "1 c h w -> (h w) c")).float()

    def latent_coordinates(self, dataset_name: Optional[str] = None) -> Tensor:
        """``(latent_grid, 2)`` latitude/longitude in radians of the latent cells, row-major."""
        return getattr(self, f"latent_latlons_{dataset_name or self.input_datasets[0]}")

    def _to_image(self, x: Tensor, dataset_name: str) -> Tensor:
        ny, nx = self.grid_shapes[dataset_name]
        return self._pad(einops.rearrange(x, "n (h w) c -> n c h w", h=ny, w=nx))

    def _from_image(self, x: Tensor, dataset_name: str) -> Tensor:
        ny, nx = self.grid_shapes[dataset_name]
        return einops.rearrange(x[..., :ny, :nx], "n c h w -> n (h w) c")

    # ----------------------------------------------------------- assembly
    def _assemble_input(
        self,
        x: Tensor,
        batch_size: int,
        grid_shard_sizes: DatasetShardSizes | None = None,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """``(batch, time, ensemble, grid, vars)`` to the encoder image and the residual skip."""
        x_skip = self.residual[dataset_name](x, grid_shard_sizes=None, model_comm_group=None, n_step_output=self.n_step_output)
        features = einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble) grid (time vars)")
        attributes = self.node_attributes(dataset_name, batch_size=1).to(features.dtype)
        attributes = attributes.unsqueeze(0).expand(features.shape[0], -1, -1)
        return self._to_image(torch.cat((features, attributes), dim=-1), dataset_name), x_skip

    def _assemble_targets(self, x: Tensor, batch_size: int, ensemble_size: int, dataset_name: str) -> Tensor | None:
        """Decoder target features (coordinates, forcings, ...) as an image, or ``None``."""
        if not self.target_dim[dataset_name]:
            return None
        # Members folded into the batch: per-node features (coordinates) are then repeated for
        # every member, consistently with the per-member ones (forcings).
        x_members = einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble) time 1 grid vars")
        target = self.decoders_target_input[self.dataset2decoder[dataset_name]].tensor(
            x_members, None, batch_size=batch_size * ensemble_size, dataset_name=dataset_name
        )
        target = einops.rearrange(target, "(n grid) f -> n grid f", n=batch_size * ensemble_size).to(x.dtype)
        return self._to_image(target, dataset_name)

    def _assemble_output(
        self,
        x_out: Tensor,
        x_skip: Tensor | None,
        batch_size: int,
        ensemble_size: int,
        dtype: torch.dtype,
        dataset_name: str,
    ) -> Tensor:
        x_out = einops.rearrange(
            self._from_image(x_out, dataset_name),
            "(batch ensemble) grid (time vars) -> batch time ensemble grid vars",
            batch=batch_size,
            ensemble=ensemble_size,
            time=self.n_step_output,
        ).to(dtype=dtype).clone()

        if x_skip is not None:
            x_out[..., self._internal_output_idx[dataset_name]] += x_skip[..., self._internal_input_idx[dataset_name]]

        for bounding in self.boundings[dataset_name]:
            x_out = bounding(x_out)
        return x_out

    # ----------------------------------------------------------- forward / latent API
    def _check_call(
        self, x: dict[str, Tensor], grid_shard_sizes: DatasetShardSizes | None, model_comm_group: Optional[ProcessGroup]
    ) -> tuple[int, int]:
        if grid_shard_sizes is not None and any(s is not None for s in grid_shard_sizes.values()):
            msg = f"{type(self).__name__} needs the whole grid on each device; grid sharding is not supported."
            raise NotImplementedError(msg)
        if model_comm_group is not None and model_comm_group.size() > 1:
            msg = f"{type(self).__name__} does not support model parallelism; use one GPU per model."
            raise NotImplementedError(msg)
        unknown = set(x) - set(self.input_datasets)
        if unknown:
            msg = f"Unknown datasets {sorted(unknown)}; the model encodes {self.input_datasets}."
            raise KeyError(msg)
        return self._get_consistent_dim(x, 0), self._get_consistent_dim(x, 2)

    def forward(
        self,
        x: dict[str, Tensor],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        """``(batch, time, ensemble, grid, vars)`` inputs to outputs of the same layout."""
        batch_size, ensemble_size = self._check_call(x, grid_shard_sizes, model_comm_group)
        out = {}
        for dataset_name in self.input_datasets:
            image, x_skip = self._assemble_input(x[dataset_name], batch_size, dataset_name=dataset_name)
            z = self.encoder[self.dataset2encoder[dataset_name]](image)
            target = self._assemble_targets(x[dataset_name], batch_size, ensemble_size, dataset_name)
            x_out = self.decoder[self.dataset2decoder[dataset_name]](z, target)
            out[dataset_name] = self._assemble_output(
                x_out, x_skip, batch_size, ensemble_size, x[dataset_name].dtype, dataset_name
            )
        return out

    def _assert_latent_is_bottleneck(self) -> None:
        """Raise unless the decoder output depends on the input only through the latent state."""
        for dataset_name, residual in self.residual.items():
            if not isinstance(residual, NoResidual):
                msg = (
                    f"Dataset '{dataset_name}' uses the residual connection {type(residual).__name__}; train the "
                    "autoencoder with model.residual set to anemoi.models.layers.residual.NoResidual."
                )
                raise ValueError(msg)
        for decoder_name, target_input in self.decoders_target_input.items():
            leaking = [f.name for f in target_input.features if f.name in INPUT_LEAKING_TARGET_FEATURES]
            if leaking:
                msg = (
                    f"Decoder '{decoder_name}' uses target_node_features {leaking}, which pass the input to the "
                    "decoder outside the latent state. Use only coordinates, forcings or trainable_parameters."
                )
                raise ValueError(msg)

    def encode_latent(
        self,
        x: dict[str, Tensor],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, Tensor | str | tuple[int, int]]:
        """Encode model-space inputs ``(batch, time, 1, grid, vars)`` into the latent state.

        Returns ``z`` with shape ``batch x latent_grid x latent_channels`` (latent grid flattened
        row-major, see ``latent_coordinates``), ``hidden_nodes_name`` and ``latent_grid_shape``.
        """
        self._assert_latent_is_bottleneck()
        _, ensemble_size = self._check_call(x, grid_shard_sizes, model_comm_group)
        if ensemble_size != 1:
            msg = f"encode_latent expects ensemble size 1 (members along batch), got {ensemble_size}."
            raise ValueError(msg)
        (dataset_name,) = self.input_datasets
        image, _ = self._assemble_input(x[dataset_name], x[dataset_name].shape[0], dataset_name=dataset_name)
        z = self.encoder[self.dataset2encoder[dataset_name]](image)
        return {
            "z": einops.rearrange(z, "n c h w -> n (h w) c"),
            "hidden_nodes_name": self._graph_name_hidden,
            "latent_grid_shape": self.latent_shapes[dataset_name],
        }

    def decode_latent(
        self,
        latent: dict[str, Tensor] | Tensor,
        template: dict[str, Tensor],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        """Decode ``z`` (``batch x latent_grid x latent_channels``) to model-space outputs.

        ``template`` (``batch x time x 1 x grid x vars``, model space) supplies the batch size,
        dtype and the decoder target features; its prognostic values are not used.
        """
        self._assert_latent_is_bottleneck()
        batch_size, ensemble_size = self._check_call(template, grid_shard_sizes, model_comm_group)
        if ensemble_size != 1:
            msg = f"decode_latent expects ensemble size 1 (members along batch), got {ensemble_size}."
            raise ValueError(msg)
        (dataset_name,) = self.input_datasets
        z = latent["z"] if isinstance(latent, dict) else latent
        hy, hx = self.latent_shapes[dataset_name]
        if z.ndim != 3 or z.shape[0] != batch_size or z.shape[1] != hy * hx:
            msg = f"Expected z of shape ({batch_size}, {hy * hx}, channels), got {tuple(z.shape)}."
            raise ValueError(msg)
        image = einops.rearrange(z, "n (h w) c -> n c h w", h=hy, w=hx)
        target = self._assemble_targets(template[dataset_name], batch_size, 1, dataset_name)
        x_out = self.decoder[self.dataset2decoder[dataset_name]](image, target)
        out = self._assemble_output(x_out, None, batch_size, 1, template[dataset_name].dtype, dataset_name)
        return {dataset_name: out}

    def fill_metadata(self, md_dict) -> None:
        for dataset in self.input_dim.keys():
            md_dict["metadata_inference"][dataset]["shapes"] = {
                "variables": self.input_dim[dataset],
                "input_timesteps": self.n_step_input,
                "ensemble": 1,
                "grid": None,
            }
