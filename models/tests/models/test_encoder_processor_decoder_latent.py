# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from types import SimpleNamespace

import einops
import pytest
import torch
from torch import nn

from anemoi.models.layers.residual import NoResidual
from anemoi.models.layers.residual import SkipConnection
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec

BATCH_SIZE = 2
NUM_GRID = 3
NUM_HIDDEN = 2
NUM_VARS = 2
NUM_CHANNELS = 4


class _GraphProvider(nn.Module):
    def get_edges(self, **kwargs):
        return None, None, None


class _NodeAttributes(nn.Module):
    def forward(self, node_name: str, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size * NUM_HIDDEN, NUM_CHANNELS)


class _Encoder(nn.Module):
    """Pools the data nodes of each sample and broadcasts them to that sample's hidden nodes."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(NUM_VARS, NUM_CHANNELS)

    def forward(self, x, batch_size: int, **kwargs):
        x_data, x_hidden = x
        pooled = self.linear(einops.reduce(x_data, "(batch grid) vars -> batch vars", "mean", batch=batch_size))
        x_latent = x_hidden + einops.repeat(pooled, "batch channels -> (batch hidden) channels", hidden=NUM_HIDDEN)
        return x_data, x_latent


class _Processor(nn.Module):
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return 2.0 * x


class _Aggregator(nn.Module):
    def forward(self, x_hidden: torch.Tensor, latents: dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(latents.values())


class _Decoder(nn.Module):
    """Pools the hidden nodes of each sample and broadcasts them to that sample's data nodes."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(NUM_CHANNELS, NUM_VARS)

    def forward(self, x, batch_size: int, **kwargs):
        x_hidden, x_target = x
        pooled = self.linear(einops.reduce(x_hidden, "(batch hidden) c -> batch c", "mean", batch=batch_size))
        return einops.repeat(pooled, "batch vars -> (batch grid) vars", grid=NUM_GRID) + x_target


class _LatentModel(AnemoiModelEncProcDec):
    def __init__(self, residual: nn.Module, target_features: list[str]) -> None:
        nn.Module.__init__(self)
        self.input_datasets = ["data"]
        self.target_datasets = ["data"]
        self.dataset2encoder = {"data": "0"}
        self.dataset2decoder = {"data": "0"}
        self._graph_name_hidden = "hidden"
        self.latent_skip = False
        self.node_attributes = _NodeAttributes()
        self.encoder_graph_provider = nn.ModuleDict({"data": _GraphProvider()})
        self.decoder_graph_provider = nn.ModuleDict({"data": _GraphProvider()})
        self.processor_graph_provider = _GraphProvider()
        self.encoder = nn.ModuleDict({"0": _Encoder()})
        self.decoder = nn.ModuleDict({"0": _Decoder()})
        self.processor = _Processor()
        self.latent_aggregator = _Aggregator()
        self.residual = nn.ModuleDict({"data": residual})
        self.decoders_target_input = {
            "0": SimpleNamespace(features=[SimpleNamespace(name=name) for name in target_features]),
        }

    def _build_networks(self, model_config) -> None:
        raise NotImplementedError

    def _assemble_input(self, x, batch_size, grid_shard_sizes=None, model_comm_group=None, dataset_name=None):
        x_skip = self.residual[dataset_name](x, n_step_output=1)
        x_data = einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)")
        return x_data, x_skip, None

    def _assemble_targets(
        self, x_input_data, x_encoded_data, batch_size, grid_shard_sizes=None, model_comm_group=None, dataset_name=None
    ):
        return torch.zeros(batch_size * NUM_GRID, NUM_VARS), None

    def _assemble_output(self, x_out, x_skip, batch_size, ensemble_size, dtype, dataset_name):
        x_out = einops.rearrange(
            x_out, "(batch ensemble grid) vars -> batch 1 ensemble grid vars", batch=batch_size, ensemble=ensemble_size
        )
        if x_skip is not None:
            x_out = x_out + x_skip
        return x_out


def _inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {"data": torch.randn(BATCH_SIZE, 1, 1, NUM_GRID, NUM_VARS)}


def test_decode_latent_of_encode_latent_matches_forward() -> None:
    model = _LatentModel(NoResidual(), ["coordinates"])
    x = _inputs()

    latent = model.encode_latent(x)
    decoded = model.decode_latent(latent, x)

    assert latent["z"].shape == (BATCH_SIZE, NUM_HIDDEN, NUM_CHANNELS)
    assert latent["hidden_nodes_name"] == "hidden"
    torch.testing.assert_close(decoded["data"], model(x)["data"])


def test_decode_latent_ignores_template_values() -> None:
    model = _LatentModel(NoResidual(), ["coordinates"])
    x = _inputs()

    latent = model.encode_latent(x)
    decoded = model.decode_latent(latent["z"], {"data": torch.zeros_like(x["data"])})

    torch.testing.assert_close(decoded["data"], model(x)["data"])


def test_latent_methods_reject_input_skip_connection() -> None:
    model = _LatentModel(SkipConnection(), ["coordinates"])

    with pytest.raises(ValueError, match="SkipConnection"):
        model.encode_latent(_inputs())


@pytest.mark.parametrize("feature", ["encoded_data", "prognostics"])
def test_latent_methods_reject_input_leaking_target_features(feature: str) -> None:
    model = _LatentModel(NoResidual(), ["coordinates", feature])

    with pytest.raises(ValueError, match=feature):
        model.encode_latent(_inputs())


def test_latent_methods_reject_subclass_with_own_forward() -> None:
    class _CustomForwardModel(_LatentModel):
        def forward(self, x, **kwargs):
            return x

    model = _CustomForwardModel(NoResidual(), ["coordinates"])

    with pytest.raises(NotImplementedError, match="_CustomForwardModel"):
        model.encode_latent(_inputs())
