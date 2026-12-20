# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy

import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.processor import NoOpProcessor
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.models.latent_processor_autoencoder import AnemoiModelLatentProcessorAutoEncoder
from anemoi.models.models.latent_processor_autoencoder import zero_init_residual_branches

NY, NX = 8, 8  # data grid, 0.1 deg
HY, HX = 5, 5  # hidden grid, 0.2 deg (~20 km)
CHANNELS = 16
NUM_LAYERS = 2
NAME_TO_INDEX = {"t": 0, "u": 1}
EARTH_RADIUS_KM = 6371.0

LAYER_KERNELS = {
    "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
    "Linear": {"_target_": "torch.nn.Linear"},
    "Activation": {"_target_": "torch.nn.GELU"},
    "QueryNorm": {"_target_": "anemoi.models.layers.normalization.AutocastLayerNorm", "bias": False},
    "KeyNorm": {"_target_": "anemoi.models.layers.normalization.AutocastLayerNorm", "bias": False},
}
EDGE_ATTRIBUTES = ["edge_length", "edge_dirs"]


# ----------------------------------------------------------------- graph
def _latlon(lat0: float, lon0: float, ny: int, nx: int, step: float) -> torch.Tensor:
    lat = lat0 + step * torch.arange(ny, dtype=torch.float64)
    lon = lon0 + step * torch.arange(nx, dtype=torch.float64)
    return torch.deg2rad(torch.stack(torch.meshgrid(lat, lon, indexing="ij"), dim=-1).reshape(-1, 2)).float()


def _distance_km(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Great-circle distance ``(len(a), len(b))`` between lat/lon points in radians."""
    dlat = b[None, :, 0] - a[:, None, 0]
    dlon = b[None, :, 1] - a[:, None, 1]
    h = torch.sin(dlat / 2) ** 2 + torch.cos(a[:, None, 0]) * torch.cos(b[None, :, 0]) * torch.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * torch.asin(h.clamp(0, 1).sqrt())


def _add_cutoff_edges(graph: HeteroData, src: str, dst: str, cutoff_km: float) -> None:
    src_xy, dst_xy = graph[src].x, graph[dst].x
    dist = _distance_km(src_xy, dst_xy)
    s, d = torch.nonzero(dist <= cutoff_km, as_tuple=True)
    edges = graph[(src, "to", dst)]
    edges.edge_index = torch.stack((s, d))
    edges.edge_length = (dist[s, d] / cutoff_km).float()[:, None]
    edges.edge_dirs = (dst_xy[d] - src_xy[s]).float() * 100.0


def _graph(processor_edges: bool = True) -> HeteroData:
    graph = HeteroData()
    graph["data"].x = _latlon(30.0, -100.0, NY, NX, 0.1)
    graph["hidden"].x = _latlon(29.95, -100.05, HY, HX, 0.2)
    _add_cutoff_edges(graph, "data", "hidden", 20.0)
    if processor_edges:
        _add_cutoff_edges(graph, "hidden", "hidden", 25.0)  # self + 4 nearest neighbours (no diagonals)
    _add_cutoff_edges(graph, "hidden", "data", 20.0)
    return graph


# ----------------------------------------------------------------- model
def _mapper(target: str, **extra) -> dict:
    return {
        "_target_": f"anemoi.models.layers.mapper.{target}",
        "num_channels": CHANNELS,
        "trainable_size": 0,
        "sub_graph_edge_attributes": EDGE_ATTRIBUTES,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "mlp_implementation": "mlp",
        "num_heads": 2,
        "qk_norm": False,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": LAYER_KERNELS,
        "shard_strategy": "edges",
        "graph_attention_backend": "pyg",
        "edge_pre_mlp": False,
        **extra,
    }


def _processor(kind: str, channels: int = CHANNELS) -> dict:
    common = {
        "num_channels": channels,
        "num_layers": NUM_LAYERS,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": LAYER_KERNELS,
        "trainable_size": 0,
        "sub_graph_edge_attributes": EDGE_ATTRIBUTES,
    }
    if kind == "graph_transformer":
        return {
            "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
            "qk_norm": False,
            "shard_strategy": "edges",
            "graph_attention_backend": "pyg",
            "edge_pre_mlp": False,
            **common,
        }
    if kind == "transformer":
        return {
            "_target_": "anemoi.models.layers.processor.TransformerProcessor",
            "attention_implementation": "scaled_dot_product_attention",
            "window_size": None,
            **common,
        }
    return {"_target_": "anemoi.models.layers.processor.NoOpProcessor"}


def _config(
    target: str = "AnemoiModelLatentProcessorAutoEncoder",
    processor: str = "graph_transformer",
    decoder_processor: str | None = "graph_transformer",
    identity_init: bool = False,
    decoder_channels: int = CHANNELS,
    latent_channels: int | None = None,
) -> DictConfig:
    config = {
        "num_channels": CHANNELS,
        "model": {"_target_": f"anemoi.models.models.{target}", "hidden_nodes_name": "hidden", "latent_skip": False},
        "layer_kernels": LAYER_KERNELS,
        "processor": _processor(processor),
        "identity_init_processors": identity_init,
        "encoders": {
            "0": {
                "source_datasets": ["data"],
                "dataset_fusing_strategy": "not_supported",
                "mapper": _mapper("GraphTransformerForwardMapper"),
            }
        },
        "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
        "decoders": {
            "0": {
                "target_datasets": ["data"],
                "target_node_features": ["coordinates"],
                "mapper": _mapper("GraphTransformerBackwardMapper", initialise_data_extractor_zero=False),
            }
        },
        "residual": {"datasets": {"data": {"_target_": "anemoi.models.layers.residual.NoResidual"}}},
        "node_trainable_parameters": {"data": 0, "hidden": 0},
        "bounding": {"datasets": {"data": []}},
    }
    if decoder_processor is not None:
        config["decoder_processor"] = _processor(decoder_processor, decoder_channels)
    if latent_channels is not None:
        config["latent_channels"] = latent_channels
    return OmegaConf.create(config)


def _build(config: DictConfig, graph: HeteroData, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    cls = AnemoiModelEncProcDec if "EncProcDec" in config.model._target_ else AnemoiModelLatentProcessorAutoEncoder
    data_config = DictConfig({"forcing": [], "diagnostic": [], "target": []})
    return cls(
        model_config=config,
        data_indices={"data": IndexCollection(data_config, NAME_TO_INDEX)},
        statistics={"data": {}},
        n_step_input=1,
        n_step_output=1,
        graph_data=graph,
    )


def _model(**kwargs) -> AnemoiModelLatentProcessorAutoEncoder:
    return _build(_config(**kwargs), _graph())


def _inputs(batch: int = 2, seed: int = 1) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return {"data": torch.randn(batch, 1, 1, NY * NX, len(NAME_TO_INDEX))}


# ----------------------------------------------------------------- tests
def test_forward_and_latent_api() -> None:
    model = _model().eval()
    x = _inputs()
    out = model(x)["data"]
    assert out.shape == (2, 1, 1, NY * NX, 2) and torch.isfinite(out).all()
    latent = model.encode_latent(x)
    assert latent["z"].shape == (2, HY * HX, CHANNELS)
    torch.testing.assert_close(model.decode_latent(latent, x)["data"], out)
    assert any(key.startswith("decoder_processor.proc.") for key in model.state_dict())


def test_decoder_processor_changes_the_decoding() -> None:
    model = _model().eval()
    x = _inputs()
    z = model.encode_latent(x)["z"]
    decoded = model.decode_latent(z, x)["data"]
    zero_init_residual_branches(model.decoder_processor)  # decoder processor -> identity
    assert not torch.allclose(model.decode_latent(z, x)["data"], decoded)


def test_training_step_has_gradients_in_both_processors() -> None:
    model = _model().train()
    model(_inputs())["data"].square().mean().backward()
    for name in ("processor", "decoder_processor"):
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(f"{name}.")]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0


@pytest.mark.parametrize("kind", ["graph_transformer", "transformer"])
def test_identity_init_reproduces_mapper_only_autoencoder(kind: str) -> None:
    """Warm start: a mapper-only autoencoder's weights + identity processors give the same model."""
    baseline = _build(
        _config(target="AnemoiModelEncProcDec", processor="noop", decoder_processor=None), _graph(processor_edges=False)
    ).eval()
    model = _model(processor=kind, decoder_processor=kind, identity_init=True).eval()
    result = model.load_state_dict(baseline.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert result.missing_keys
    assert all(key.startswith(("processor", "decoder_processor")) for key in result.missing_keys)

    x = _inputs()
    torch.testing.assert_close(model(x)["data"], baseline(x)["data"])
    torch.testing.assert_close(model.encode_latent(x)["z"], baseline.encode_latent(x)["z"])


def _reachable(edge_index: torch.Tensor, start: set[int], hops: int) -> set[int]:
    nodes = set(start)
    for _ in range(hops):
        nodes |= {int(d) for s, d in edge_index.T.tolist() if s in nodes}
    return nodes


@pytest.mark.parametrize("latent_channels", [None, 4])
def test_decoder_response_is_local(latent_channels: int | None) -> None:
    """A latent increment at one hidden node reaches only NUM_LAYERS processor hops + one decoder edge.

    This is the support of the decoder Jacobian that latent-space localisation relies on; the
    per-node latent projections do not widen it.
    """
    graph = _graph()
    model = _build(_config(latent_channels=latent_channels), graph).eval()
    x = _inputs(batch=1)
    z = model.encode_latent(x)["z"]
    node = (HY // 2) * HX + HX // 2  # centre hidden node
    dz = torch.zeros_like(z)
    dz[0, node] = 1.0
    with torch.no_grad():
        delta = (model.decode_latent(z + dz, x)["data"] - model.decode_latent(z, x)["data"]).abs().amax(-1)[0, 0, 0]

    h2h = graph[("hidden", "to", "hidden")].edge_index
    h2d = graph[("hidden", "to", "data")].edge_index
    hidden_reach = _reachable(h2h, {node}, NUM_LAYERS)
    data_reach = {int(d) for s, d in h2d.T.tolist() if s in hidden_reach}
    direct = {int(d) for s, d in h2d.T.tolist() if s == node}

    outside = torch.ones(NY * NX, dtype=torch.bool)
    outside[list(data_reach)] = False
    assert outside.any() and delta[outside].max() == 0
    via_processor = sorted(data_reach - direct)
    assert via_processor and delta[via_processor].max() > 0  # the decoder processor widens the reach


def test_decoder_processor_is_required() -> None:
    with pytest.raises(ValueError, match="decoder_processor"):
        _model(decoder_processor=None)


def test_decoder_processor_channels_must_match_latent() -> None:
    with pytest.raises(ValueError, match="Decoder processor number of channels"):
        _model(decoder_channels=8)


def test_identity_init_rejects_unsupported_processor_blocks() -> None:
    zero_init_residual_branches(NoOpProcessor())  # nothing to do
    fake = nn.Module()
    fake.proc = nn.ModuleList([nn.Linear(2, 2)])
    with pytest.raises(ValueError, match="identity_init_processors"):
        zero_init_residual_branches(fake)
    model = _model()
    original = copy.deepcopy(model.processor.proc[0].projection.weight)
    zero_init_residual_branches(model.processor)
    assert original.abs().sum() > 0 and model.processor.proc[0].projection.weight.abs().sum() == 0


# ----------------------------------------------------------------- GNN mappers
def _gnn_mapper(target: str) -> dict:
    return {
        "_target_": f"anemoi.models.layers.mapper.{target}",
        "num_channels": CHANNELS,
        "trainable_size": 0,
        "sub_graph_edge_attributes": EDGE_ATTRIBUTES,
        "num_chunks": 1,
        "mlp_extra_layers": 0,
        "mlp_hidden_ratio": 1.0,
        "mlp_implementation": "mlp",
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": LAYER_KERNELS,
    }


def test_gnn_mappers_with_coordinate_decoder_targets() -> None:
    """GNN + transformer: the GNN decoder embeds its (coordinate) target features, which are narrower than the
    latent channels; it used to require encoded_data, which passes the input around the latent state."""
    config = _config()
    config.encoders["0"].mapper = _gnn_mapper("GNNForwardMapper")
    config.decoders["0"].mapper = _gnn_mapper("GNNBackwardMapper")
    model = _build(config, _graph()).eval()
    assert model.target_dim["data"] != CHANNELS
    assert not isinstance(model.decoder["0"].emb_nodes_dst, nn.Identity)
    assert any(key.startswith("decoder.0.emb_nodes_dst.") for key in model.state_dict())
    x = _inputs()
    out = model(x)["data"]
    assert out.shape == (2, 1, 1, NY * NX, 2) and torch.isfinite(out).all()
    torch.testing.assert_close(model.decode_latent(model.encode_latent(x), x)["data"], out)


def test_gnn_backward_mapper_keeps_encoded_data_targets_unchanged() -> None:
    """With num_channels-wide targets (encoded_data) the destination features are used as before: no new weights."""
    from anemoi.models.layers.mapper import GNNBackwardMapper

    skip = ("_target_", "trainable_size", "sub_graph_edge_attributes")
    common = {k: v for k, v in _gnn_mapper("GNNBackwardMapper").items() if k not in skip}
    common["layer_kernels"] = OmegaConf.create(LAYER_KERNELS)
    wide = GNNBackwardMapper(in_channels_src=CHANNELS, in_channels_dst=CHANNELS, out_channels_dst=2, edge_dim=3, **common)
    assert isinstance(wide.emb_nodes_dst, nn.Identity)
    assert not any("emb_nodes_dst" in key for key in wide.state_dict())


# ----------------------------------------------------------------- latent_channels
LATENT = 4


def test_latent_channels_set_the_size_of_z() -> None:
    model = _model(latent_channels=LATENT).eval()
    assert model.latent_channels == LATENT
    x = _inputs()
    latent = model.encode_latent(x)
    assert latent["z"].shape == (2, HY * HX, LATENT)
    out = model(x)["data"]
    assert out.shape == (2, 1, 1, NY * NX, 2)
    torch.testing.assert_close(model.decode_latent(latent, x)["data"], out)
    torch.testing.assert_close(model.decode_latent(latent["z"], x)["data"], out)


def test_latent_channels_projections_are_trained() -> None:
    model = _model(latent_channels=LATENT).train()
    model(_inputs())["data"].square().mean().backward()
    for name in ("to_latent", "from_latent"):
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(f"{name}.")]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0


def test_decode_rejects_latent_of_the_wrong_width() -> None:
    model = _model(latent_channels=LATENT).eval()
    x = _inputs()
    with pytest.raises(ValueError, match=f"{LATENT} channels"):
        model.decode_latent(torch.zeros(2, HY * HX, CHANNELS), x)


def test_unset_latent_channels_adds_no_parameters() -> None:
    model = _model()
    assert model.latent_channels == CHANNELS
    assert isinstance(model.to_latent, nn.Identity) and isinstance(model.from_latent, nn.Identity)
    assert not any(key.startswith(("to_latent.", "from_latent.")) for key in model.state_dict())
    assert model.encode_latent(_inputs())["z"].shape[-1] == CHANNELS


def test_latent_channels_must_be_positive() -> None:
    with pytest.raises(ValueError, match="latent_channels"):
        _model(latent_channels=0)
