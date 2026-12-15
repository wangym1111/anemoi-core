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

    encoder: data --mapper (GNN / graph transformer)--> hidden --processor--> z
    decoder: z --decoder_processor--> hidden --mapper (GNN / graph transformer)--> data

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

With ``model.identity_init_processors`` (default) the residual branches of every processor
block start at zero, so both processors start as the identity: the model then reproduces a
trained mapper-only autoencoder whose weights it is warm-started from.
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

    ``encode_latent`` returns ``z`` = output of ``processor`` (``batch x hidden_grid x channels``);
    ``decode_latent`` runs ``decoder_processor`` and the decoder mapper. Train it with
    ``model.residual`` set to ``NoResidual`` and decoder ``target_node_features`` without
    ``encoded_data``/``prognostics``, as the latent API requires.
    """

    def _build_networks(self, model_config: DotDict) -> None:
        super()._build_networks(model_config)

        decoder_processor_config = model_config.get("decoder_processor")
        if decoder_processor_config is None:
            msg = f"{type(self).__name__} needs model.decoder_processor (the processor between z and the decoder)."
            raise ValueError(msg)

        self.decoder_processor_graph_provider = create_graph_provider(
            graph=self._graph_data[(self._graph_name_hidden, "to", self._graph_name_hidden)],
            edge_attributes=decoder_processor_config.get("sub_graph_edge_attributes"),
            src_size=self.node_attributes.num_nodes[self._graph_name_hidden],
            dst_size=self.node_attributes.num_nodes[self._graph_name_hidden],
            trainable_size=decoder_processor_config.get("trainable_size", 0),
        )
        self.decoder_processor = instantiate(
            decoder_processor_config,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            edge_dim=self.decoder_processor_graph_provider.edge_dim,
        )
        if not isinstance(self.decoder_processor, NoOpProcessor) and (
            self.decoder_processor.num_channels != self.latent_aggregator.hidden_dim
        ):
            msg = (
                f"Decoder processor number of channels ({self.decoder_processor.num_channels}) must match the latent "
                f"channels ({self.latent_aggregator.hidden_dim})."
            )
            raise ValueError(msg)

        if model_config.get("identity_init_processors", True):
            zero_init_residual_branches(self.processor)
            zero_init_residual_branches(self.decoder_processor)

        LOGGER.info(
            "%s | encoder-side processor %s, decoder-side processor %s",
            type(self).__name__,
            type(self.processor).__name__,
            type(self.decoder_processor).__name__,
        )

    def _run_decoder_processor(
        self,
        x_latent: Tensor,
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        model_comm_group: Optional[ProcessGroup],
    ) -> Tensor:
        edge_attr, edge_index, edge_shard_sizes = self.decoder_processor_graph_provider.get_edges(
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )
        x_proc = self.decoder_processor(
            x=x_latent,
            batch_size=batch_size,
            shard_info=GraphShardInfo(nodes=shard_sizes_hidden, edges=edge_shard_sizes),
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
        """Run the decoder-side processor on the latent state, then the decoder mappers."""
        x_latent = self._run_decoder_processor(
            x_latent,
            batch_size=batch_size,
            shard_sizes_hidden=shard_sizes_hidden,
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
