# (C) Copyright 2027- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Graph autoencoder whose latent state lives on two hidden grids, a fine and a coarse one.

::

    encoder: data --mapper--> fine --processor--> h --+--> to_latent ------------> [I - P] --> z_fine
                                                      +--R--> to_latent_coarse --------------> z_coarse

    decoder: z_fine ---> [I - P] --> from_latent ------------------------(+)--> decoder_processor --mapper--> data
             z_coarse -> from_latent_coarse --[coarse processor]--> U ----^

``R`` (fine -> coarse) and ``U`` (coarse -> fine) are fixed Gaussian-weighted averages along two
edge sets of the graph, with weights that sum to 1 for every receiving node. ``P = U R`` keeps what
the coarse grid resolves, so ``I - P`` removes the broad patterns from the fine latent state. They
then have to be stored in ``z_coarse``: without that filter nothing stops the model from ignoring
the coarse grid, since the fine grid alone can hold every scale.

Why two grids: in latent-space data assimilation with a diagonal background-error covariance an
observation only changes latent nodes inside the reach of the decoder. Changing one coarse node
changes a wide, smooth area (the footprint of ``U``); changing one fine node changes the detail
around it. The filter in the decoder makes this hold for increments too: a uniform ``z_fine``
increment decodes to nothing. ``I - P`` is a soft separation: scales near the coarse spacing are
shared by both grids, and the increment of a fine node has weak negative lobes as wide as ``R`` and ``U``.

The optional coarse processor (``model.coarse_latent.decoder_processor``) runs on the coarse -> coarse
edges before ``U``. Each ``GraphTransformerProcessor`` layer moves the influence of a coarse node one
coarse edge further, several times the distance of a layer on the fine grid. That is the largest
possible reach; training decides how much of it is used. The fine latent state does not pass through it.

``z`` is one tensor ``batch x (fine nodes + coarse nodes) x latent_channels``, fine nodes first, so
``encode_latent`` / ``decode_latent`` work as for a single grid. ``latent_grid_sizes`` gives the
split and ``latent_coordinates`` the position of every row.
"""

import logging
from typing import Optional

import torch
from torch import Tensor
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import DatasetShardSizes
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.models.latent_processor_autoencoder import AnemoiModelLatentProcessorAutoEncoder
from anemoi.models.models.latent_processor_autoencoder import zero_init_residual_branches
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class WeightedAverage(nn.Module):
    """Fixed weighted average from one node set to another along the edges of the graph.

    The weights are normalised to sum to 1 for each destination node, so a constant stays constant.
    No trainable parameters; the buffers are rebuilt from the graph and not stored in the state dict.
    """

    def __init__(self, graph: HeteroData, src: str, dst: str, weight_attribute: str) -> None:
        super().__init__()
        key = (src, "to", dst)
        if key not in graph.edge_types:
            msg = f"The graph has no {src} -> {dst} edges, needed by model.coarse_latent. Add them to graph.edges."
            raise ValueError(msg)
        edges = graph[key]
        if weight_attribute not in edges:
            msg = (
                f"The {src} -> {dst} edges have no attribute '{weight_attribute}' "
                "(model.coarse_latent.weight_attribute)."
            )
            raise ValueError(msg)
        self.num_src, self.num_dst = int(graph[src].num_nodes), int(graph[dst].num_nodes)
        edge_index = edges.edge_index.long()
        weight = edges[weight_attribute].reshape(-1).double()
        if weight.numel() != edge_index.shape[1]:
            msg = f"Edge attribute '{weight_attribute}' must have one value per edge."
            raise ValueError(msg)
        if (weight < 0).any():
            msg = f"Edge attribute '{weight_attribute}' of {src} -> {dst} has negative values, not averaging weights."
            raise ValueError(msg)

        total = torch.zeros(self.num_dst, dtype=weight.dtype).index_add_(0, edge_index[1].cpu(), weight.cpu())
        unused = self.num_src - int(torch.unique(edge_index[0]).numel())
        empty = int((total <= 0).sum())
        if empty or unused:
            msg = (
                f"{src} -> {dst}: {empty} of {self.num_dst} {dst} nodes receive nothing and {unused} of {self.num_src} "
                f"{src} nodes are not used. Increase the cutoff or max_num_neighbours of these edges."
            )
            raise ValueError(msg)
        self.register_buffer("src_index", edge_index[0].clone(), persistent=False)
        self.register_buffer("dst_index", edge_index[1].clone(), persistent=False)
        weight = (weight.cpu() / total[edge_index[1].cpu()]).float().to(edge_index.device)
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """``batch x num_src x channels -> batch x num_dst x channels``."""
        messages = x.index_select(1, self.src_index) * self.weight[None, :, None]
        out = messages.new_zeros(x.shape[0], self.num_dst, x.shape[2])
        return out.index_add(1, self.dst_index, messages)


class AnemoiModelTwoGridAutoEncoder(AnemoiModelLatentProcessorAutoEncoder):
    """``AnemoiModelLatentProcessorAutoEncoder`` with a second, coarse latent grid.

    Settings in ``model.coarse_latent``:

    * ``nodes_name``: the coarse hidden nodes of the graph. ``model.hidden_nodes_name`` stays the fine
      grid, which holds the mappers and both processors.
    * ``weight_attribute``: averaging weights of the fine -> coarse and coarse -> fine edges
      (e.g. ``GaussianDistanceWeights``).
    * ``filter_fine``: remove the broad patterns from the fine latent state (``I - P``), default True.
    * ``decoder_processor``: processor on the coarse grid of the decoder (same options as
      ``model.decoder_processor``), default None. It needs coarse -> coarse edges. With
      ``model.identity_init_processors`` it starts as the identity, so the weights of a model trained
      without it can be loaded (``strict=False``) and decode the same fields at first.

    Both grids have ``model.latent_channels`` channels.
    """

    def _build_networks(self, model_config: DotDict) -> None:
        coarse = model_config.get("coarse_latent")
        if coarse is None:
            msg = f"{type(self).__name__} needs model.coarse_latent (the coarse latent grid)."
            raise ValueError(msg)
        self._graph_name_coarse = str(coarse.get("nodes_name", "hidden_coarse"))
        if self._graph_name_coarse not in self._graph_data.node_types:
            msg = (
                f"Coarse latent nodes '{self._graph_name_coarse}' not found in the graph, "
                f"which has {self._graph_data.node_types}."
            )
            raise ValueError(msg)
        self.filter_fine = bool(coarse.get("filter_fine", True))

        super()._build_networks(model_config)

        fine, weight_attribute = self._graph_name_hidden, coarse.get("weight_attribute", "gauss_weight")
        self.fine_to_coarse = WeightedAverage(self._graph_data, fine, self._graph_name_coarse, weight_attribute)
        self.coarse_to_fine = WeightedAverage(self._graph_data, self._graph_name_coarse, fine, weight_attribute)
        self.num_fine, self.num_coarse = self.fine_to_coarse.num_src, self.fine_to_coarse.num_dst
        self.register_buffer("coarse_latlons", self._graph_data[self._graph_name_coarse].x.clone(), persistent=False)
        self._build_coarse_processor(
            coarse.get("decoder_processor"), identity_init=model_config.get("identity_init_processors", True)
        )

        LOGGER.info(
            "%s | latent grids: %s %d nodes + %s %d nodes, %d channels each; broad patterns %s the fine latent state; "
            "coarse decoder processor: %s",
            type(self).__name__,
            fine,
            self.num_fine,
            self._graph_name_coarse,
            self.num_coarse,
            self.latent_channels,
            "removed from" if self.filter_fine else "allowed in",
            "none" if self.coarse_decoder_processor is None else type(self.coarse_decoder_processor).__name__,
        )

    def _build_coarse_processor(self, config: Optional[DotDict], identity_init: bool) -> None:
        self.coarse_decoder_processor = self.coarse_decoder_processor_graph_provider = None
        if config is None:
            return
        name = self._graph_name_coarse
        uses_edges = str(config.get("_target_")).rsplit(".", 1)[-1] in ("GraphTransformerProcessor", "GNNProcessor")
        if uses_edges and (name, "to", name) not in self._graph_data.edge_types:
            msg = (
                f"The graph has no {name} -> {name} edges, needed by model.coarse_latent.decoder_processor. "
                "Add them to graph.edges and use a new graph file, or set the processor to null."
            )
            raise ValueError(msg)
        self.coarse_decoder_processor_graph_provider, self.coarse_decoder_processor = self._build_processor(
            config, name, "Coarse decoder processor"
        )
        if identity_init:
            zero_init_residual_branches(self.coarse_decoder_processor)

    def _build_latent_projections(self, latent_channels: Optional[int]) -> None:
        super()._build_latent_projections(latent_channels)
        width = self.latent_aggregator.hidden_dim
        if latent_channels is None:
            self.to_latent_coarse = nn.Identity()
            self.from_latent_coarse = nn.Identity()
            return
        self.to_latent_coarse = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.latent_channels))
        self.from_latent_coarse = nn.Linear(self.latent_channels, width)

    # ----------------------------------------------------------------- layout of z
    @property
    def latent_grid_sizes(self) -> dict[str, int]:
        """Number of nodes of each latent grid, in the order of the rows of z."""
        return {self._graph_name_hidden: self.num_fine, self._graph_name_coarse: self.num_coarse}

    def latent_coordinates(self, dataset_name: Optional[str] = None) -> Tensor:
        """Latitude and longitude in radians of every row of z, ``(fine + coarse nodes, 2)``."""
        fine = self.node_attributes.get_coordinates(self._graph_name_hidden)[:, :2]
        return torch.cat([fine, self.coarse_latlons[:, :2].to(fine)], dim=0)

    def encode_latent(self, x: dict[str, Tensor], **kwargs) -> dict:
        latent = super().encode_latent(x, **kwargs)
        latent["grid_sizes"] = self.latent_grid_sizes
        return latent

    def decode_latent(self, latent: dict[str, Tensor] | Tensor, template: dict[str, Tensor], **kwargs):
        z = latent["z"] if isinstance(latent, dict) else latent
        expected = self.num_fine + self.num_coarse
        if kwargs.get("model_comm_group") is None and z.ndim == 3 and z.shape[1] != expected:
            msg = f"Expected a latent state with {expected} nodes ({self.latent_grid_sizes}), got {z.shape[1]}."
            raise ValueError(msg)
        return super().decode_latent(latent, template, **kwargs)

    # ----------------------------------------------------------------- fine <-> coarse
    @staticmethod
    def _shard_sizes(num_nodes: int, batch_size: int, model_comm_group: Optional[ProcessGroup]) -> ShardSizes:
        comm_size = 1 if model_comm_group is None else model_comm_group.size()
        return get_balanced_partition_sizes(num_nodes * batch_size, comm_size)

    def _average(
        self, operator: WeightedAverage, x: Tensor, batch_size: int, model_comm_group: Optional[ProcessGroup]
    ) -> Tensor:
        """Apply ``operator`` to ``(batch nodes) x channels``, node-sharded on input and output.

        The average itself runs on all nodes (it has no parameters); only the small latent grids are gathered.
        """
        src_sizes = self._shard_sizes(operator.num_src, batch_size, model_comm_group)
        dst_sizes = self._shard_sizes(operator.num_dst, batch_size, model_comm_group)
        x = gather_tensor(x, 0, src_sizes, model_comm_group)
        out = operator(x.reshape(batch_size, operator.num_src, -1)).flatten(0, 1)
        return shard_tensor(out, 0, dst_sizes, model_comm_group)

    def _remove_broad(self, z_fine: Tensor, batch_size: int, model_comm_group: Optional[ProcessGroup]) -> Tensor:
        """``(I - P) z_fine`` with ``P`` = fine -> coarse -> fine average."""
        if not self.filter_fine:
            return z_fine
        coarse = self._average(self.fine_to_coarse, z_fine, batch_size, model_comm_group)
        return z_fine - self._average(self.coarse_to_fine, coarse, batch_size, model_comm_group)

    def _hidden_to_latent(
        self,
        x_hidden: Tensor,
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        z_fine = self._remove_broad(self.to_latent(x_hidden), batch_size, model_comm_group)
        z_coarse = self.to_latent_coarse(self._average(self.fine_to_coarse, x_hidden, batch_size, model_comm_group))
        # (batch nodes) x channels -> batch x nodes x channels, to put the two grids of each sample together
        channels = z_fine.shape[-1]
        z = [part.reshape(batch_size, -1, channels) for part in (z_fine, z_coarse.to(z_fine.dtype))]
        return torch.cat(z, dim=1).flatten(0, 1)

    def _latent_to_hidden(
        self,
        z: Tensor,
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        num_fine = shard_sizes_hidden[0 if model_comm_group is None else model_comm_group.rank()] // batch_size
        z = z.reshape(batch_size, -1, z.shape[-1])
        z_fine, z_coarse = z[:, :num_fine].flatten(0, 1), z[:, num_fine:].flatten(0, 1)
        fine = self.from_latent(self._remove_broad(z_fine, batch_size, model_comm_group))
        coarse = self.from_latent_coarse(z_coarse)
        processor = getattr(self, "coarse_decoder_processor", None)  # absent in models pickled before it existed
        if processor is not None:
            coarse = self._run_processor(
                processor,
                self.coarse_decoder_processor_graph_provider,
                coarse,
                batch_size=batch_size,
                shard_sizes=self._shard_sizes(self.num_coarse, batch_size, model_comm_group),
                model_comm_group=model_comm_group,
            )
        return fine + self._average(self.coarse_to_fine, coarse, batch_size, model_comm_group)

    def _decode(
        self,
        x_latent: Tensor,
        x: dict[str, Tensor],
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
        grid_shard_sizes: DatasetShardSizes | None,
        **kwargs,
    ) -> dict[str, Tensor]:
        # decode_latent() derives the shard sizes from all rows of z; the mapper and processor need the fine grid's
        return super()._decode(
            x_latent,
            x,
            batch_size=batch_size,
            shard_sizes_hidden=self._shard_sizes(self.num_fine, batch_size, model_comm_group),
            model_comm_group=model_comm_group,
            grid_shard_sizes=grid_shard_sizes,
            **kwargs,
        )
