# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Graph autoencoder with a processor (e.g. a transformer) on each side of the latent state.

::

    encoder: data --mapper (GNN / graph transformer)--> hidden --processor--> [to_latent] --> z
    decoder: z --> [from_latent] --decoder_processor--> hidden --mapper (GNN / graph transformer)--> data

``AnemoiModelEncProcDec`` trained as an autoencoder already runs ``model.processor`` before
the latent state (``encode_latent`` returns its output). This model adds a second, separately
trained processor, ``model.decoder_processor``, between the latent state and the decoder
mapper, so ``decode_latent`` is no longer a single mapper.

Both processors run on the hidden -> hidden edges of the graph (a ``GraphTransformerProcessor``
attends along them; a ``TransformerProcessor`` ignores them). Their reach sets how far a latent
increment spreads in the decoder: each ``GraphTransformerProcessor`` layer adds one hop of those
edges. Use short-range edges (e.g. ``CutOffEdges`` with a cutoff of ~2 mesh spacings) when the
latent state is used for localised data assimilation, not ``MultiScaleEdges`` over all
refinement levels, which link the whole domain in one hop.

``model.latent_channels`` (optional) sets the size of z per hidden node separately from the
network width ``num_channels``: ``to_latent`` (LayerNorm + linear, ``num_channels ->
latent_channels``) follows the encoder-side processor and ``from_latent`` (linear,
``latent_channels -> num_channels``) precedes the decoder-side processor. Both act on each
hidden node separately, so they do not change the decoder's spatial reach. Unset (default),
z is the processor output itself, with ``num_channels`` channels.

With ``model.identity_init_processors`` (default) the residual branches of every processor
block start at zero, so both processors start as the identity: without ``latent_channels`` the
model then reproduces a trained mapper-only autoencoder whose weights it is warm-started from.
"""

import logging
from typing import Optional

from hydra.utils import instantiate
from torch import Tensor
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.layers.block import GraphTransformerProcessorBlock
from anemoi.models.layers.block import TransformerProcessorBlock
from anemoi.models.layers.graph_provider import BaseGraphProvider
from anemoi.models.layers.graph_provider import create_graph_provider
from anemoi.models.layers.processor import NoOpProcessor
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


def _zero_(layer: nn.Module) -> None:
    nn.init.zeros_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        nn.init.zeros_(layer.bias)


def zero_init_residual_branches(processor: nn.Module) -> None:
    """Zero the output layer of each residual branch of a transformer processor's blocks.

    Every block then returns its input unchanged, so the processor starts as the identity.
    Supports ``GraphTransformerProcessor`` and ``TransformerProcessor``; ``NoOpProcessor`` is
    already the identity.
    """
    if isinstance(processor, NoOpProcessor):
        return
    blocks = getattr(processor, "proc", None)
    if blocks is None:
        msg = f"Cannot identity-initialise {type(processor).__name__}: it has no processor blocks (proc)."
        raise ValueError(msg)
    for block in blocks:
        if isinstance(block, GraphTransformerProcessorBlock):
            # out = projection(attention + lin_self(x)) + x;  out = node_dst_mlp(norm(out)) + out
            _zero_(block.projection)
            _zero_(block.node_dst_mlp.mlp[-1])
        elif isinstance(block, TransformerProcessorBlock):
            # x = x + attention(norm(x));  x = x + mlp(norm(x))
            _zero_(block.attention.projection)
            _zero_(block.mlp.mlp[-1])
        else:
            msg = (
                f"Cannot identity-initialise processor blocks of type {type(block).__name__}; set "
                "model.identity_init_processors: False, or use a GraphTransformerProcessor or TransformerProcessor."
            )
            raise ValueError(msg)


class AnemoiModelLatentProcessorAutoEncoder(AnemoiModelEncProcDec):
    """Autoencoder ``mapper -> processor -> z -> decoder_processor -> mapper`` on a graph.

    ``encode_latent`` returns ``z`` (``batch x hidden_grid x latent_channels``): the output of
    ``processor``, projected by ``to_latent`` when ``latent_channels`` is set; ``decode_latent``
    runs ``from_latent``, ``decoder_processor`` and the decoder mapper. Train it with
    ``model.residual`` set to ``NoResidual`` and decoder ``target_node_features`` without
    ``encoded_data``/``prognostics``, as the latent API requires.
    """

    def _build_networks(self, model_config: DotDict) -> None:
        super()._build_networks(model_config)

        decoder_processor_config = model_config.get("decoder_processor")
        if decoder_processor_config is None:
            msg = f"{type(self).__name__} needs model.decoder_processor (the processor between z and the decoder)."
            raise ValueError(msg)

        self.decoder_processor_graph_provider, self.decoder_processor = self._build_processor(
            decoder_processor_config, self._graph_name_hidden, "Decoder processor"
        )

        self._build_latent_projections(model_config.get("latent_channels"))

        if model_config.get("identity_init_processors", True):
            zero_init_residual_branches(self.processor)
            zero_init_residual_branches(self.decoder_processor)

        LOGGER.info(
            "%s | encoder-side processor %s, decoder-side processor %s, latent %d channels per hidden node "
            "(model width %d)",
            type(self).__name__,
            type(self.processor).__name__,
            type(self.decoder_processor).__name__,
            self.latent_channels,
            self.latent_aggregator.hidden_dim,
        )

    def _build_processor(self, config: DotDict, nodes_name: str, label: str) -> tuple[BaseGraphProvider, nn.Module]:
        """Edges ``nodes_name -> nodes_name`` and a processor of the model width on those nodes."""
        edges, num_nodes = (nodes_name, "to", nodes_name), int(self._graph_data[nodes_name].num_nodes)
        graph_provider = create_graph_provider(
            graph=self._graph_data[edges] if edges in self._graph_data.edge_types else None,
            edge_attributes=config.get("sub_graph_edge_attributes"),
            src_size=num_nodes,
            dst_size=num_nodes,
            trainable_size=config.get("trainable_size", 0),
        )
        processor = instantiate(
            config,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            edge_dim=graph_provider.edge_dim,
        )
        width = self.latent_aggregator.hidden_dim
        if not isinstance(processor, NoOpProcessor) and processor.num_channels != width:
            msg = (
                f"{label} number of channels ({processor.num_channels}) must match the model "
                f"width num_channels ({width})."
            )
            raise ValueError(msg)
        return graph_provider, processor

    def _build_latent_projections(self, latent_channels: Optional[int]) -> None:
        """``to_latent`` / ``from_latent`` between the model width and ``latent_channels`` (identity if unset)."""
        width = self.latent_aggregator.hidden_dim
        if latent_channels is None:
            self.latent_channels = width
            self.to_latent = nn.Identity()
            self.from_latent = nn.Identity()
            return
        latent_channels = int(latent_channels)
        if latent_channels < 1:
            msg = f"model.latent_channels must be a positive integer, got {latent_channels}."
            raise ValueError(msg)
        self.latent_channels = latent_channels
        self.to_latent = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_channels))
        self.from_latent = nn.Linear(latent_channels, width)

    def _encode(self, x: dict[str, Tensor], **kwargs) -> tuple[Tensor, ShardSizes, dict, dict]:
        """Encoder mappers and processor, then ``to_latent``: the returned latent state is z."""
        x_latent, shard_sizes_hidden, x_data_latent_dict, x_skip_dict = super()._encode(x, **kwargs)
        z = self._hidden_to_latent(
            x_latent,
            batch_size=kwargs["batch_size"],
            shard_sizes_hidden=shard_sizes_hidden,
            model_comm_group=kwargs.get("model_comm_group"),
        )
        return z, shard_sizes_hidden, x_data_latent_dict, x_skip_dict

    def _hidden_to_latent(
        self,
        x_hidden: Tensor,
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        """Encoder features on the hidden nodes -> latent state z."""
        return self.to_latent(x_hidden)

    def _latent_to_hidden(
        self,
        z: Tensor,
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        """Latent state z -> features on the hidden nodes, the input of the decoder-side processor."""
        return self.from_latent(z)

    def _run_processor(
        self,
        processor: nn.Module,
        graph_provider: BaseGraphProvider,
        x_latent: Tensor,
        *,
        batch_size: int,
        shard_sizes: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        """Run a decoder-side processor on node-sharded features ``(batch nodes) x channels``."""
        edge_attr, edge_index, edge_shard_sizes = graph_provider.get_edges(
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )
        x_proc = processor(
            x=x_latent,
            batch_size=batch_size,
            shard_info=GraphShardInfo(nodes=shard_sizes, edges=edge_shard_sizes),
            edge_attr=edge_attr,
            edge_index=edge_index,
            model_comm_group=model_comm_group,
        )
        # Same latent skip as around the encoder-side processor.
        return x_proc + x_latent if self.latent_skip else x_proc

    def _decode(
        self,
        x_latent: Tensor,
        x: dict[str, Tensor],
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
        **kwargs,
    ) -> dict[str, Tensor]:
        """Run ``from_latent`` and the decoder-side processor on z, then the decoder mappers."""
        if x_latent.shape[-1] != self.latent_channels:
            msg = f"Expected a latent state with {self.latent_channels} channels, got {x_latent.shape[-1]}."
            raise ValueError(msg)
        x_latent = self._run_processor(
            self.decoder_processor,
            self.decoder_processor_graph_provider,
            self._latent_to_hidden(
                x_latent,
                batch_size=batch_size,
                shard_sizes_hidden=shard_sizes_hidden,
                model_comm_group=model_comm_group,
            ),
            batch_size=batch_size,
            shard_sizes=shard_sizes_hidden,
            model_comm_group=model_comm_group,
        )
        return super()._decode(
            x_latent,
            x,
            batch_size=batch_size,
            shard_sizes_hidden=shard_sizes_hidden,
            model_comm_group=model_comm_group,
            **kwargs,
        )
