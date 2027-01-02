# (C) Copyright 2027- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""AnemoiModelTwoGridAutoEncoder on a 20 x 20 data grid, 10 x 10 fine and 4 x 4 coarse latent nodes."""

import importlib.util
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models import AnemoiModelTwoGridAutoEncoder

# the config and graph helpers of the single-grid model (test directories are not packages)
_spec = importlib.util.spec_from_file_location(
    "latent_processor_helpers", Path(__file__).with_name("test_latent_processor_autoencoder.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

N_DATA, N_FINE, N_COARSE, LATENT = 20, 10, 4, 4
COARSE_EDGE_KM = 75.0  # the 4 nearest coarse nodes (~58 and ~67 km), not the diagonal ones


def _add_gauss_edges(graph: HeteroData, src: str, dst: str, cutoff_km: float, sigma_km: float) -> None:
    dist = base._distance_km(graph[src].x, graph[dst].x)
    s, d = torch.nonzero(dist <= cutoff_km, as_tuple=True)
    edges = graph[(src, "to", dst)]
    edges.edge_index = torch.stack((s, d))
    edges.gauss_weight = torch.exp(-(dist[s, d] ** 2) / (2 * sigma_km**2)).float()[:, None]


def _graph() -> HeteroData:
    graph = HeteroData()
    graph["data"].x = base._latlon(30.0, -100.0, N_DATA, N_DATA, 0.1)
    graph["hidden"].x = base._latlon(30.05, -99.95, N_FINE, N_FINE, 0.2)
    graph["hidden_coarse"].x = base._latlon(30.05, -99.95, N_COARSE, N_COARSE, 0.6)
    base._add_cutoff_edges(graph, "data", "hidden", 20.0)
    base._add_cutoff_edges(graph, "hidden", "hidden", 25.0)
    base._add_cutoff_edges(graph, "hidden", "data", 20.0)
    _add_gauss_edges(graph, "hidden", "hidden_coarse", 50.0, 30.0)
    _add_gauss_edges(graph, "hidden_coarse", "hidden", 100.0, 36.0)
    base._add_cutoff_edges(graph, "hidden_coarse", "hidden_coarse", COARSE_EDGE_KM)
    return graph


def _config(coarse: dict | None = None, **kwargs):
    config = base._config(target="AnemoiModelTwoGridAutoEncoder", **{"latent_channels": LATENT, **kwargs})
    config.coarse_latent = {"nodes_name": "hidden_coarse", "weight_attribute": "gauss_weight", **(coarse or {})}
    return config


def _coarse_layers(kind: str = "graph_transformer", channels: int = base.CHANNELS) -> dict:
    return {"decoder_processor": base._processor(kind, channels)}


def _build(config=None, graph: HeteroData | None = None) -> AnemoiModelTwoGridAutoEncoder:
    torch.manual_seed(0)
    return AnemoiModelTwoGridAutoEncoder(
        model_config=_config() if config is None else config,
        data_indices={
            "data": IndexCollection(OmegaConf.create({"forcing": [], "diagnostic": [], "target": []}), base.NAME_TO_INDEX)
        },
        statistics={"data": {}},
        n_step_input=1,
        n_step_output=1,
        graph_data=_graph() if graph is None else graph,
    )


def _inputs(batch: int = 2) -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    return {"data": torch.randn(batch, 1, 1, N_DATA**2, len(base.NAME_TO_INDEX))}


def _response(model: nn.Module, rows, amplitude=1.0) -> torch.Tensor:
    """|change of the decoded field| per grid point for an increment at ``rows`` of z."""
    x = _inputs(batch=1)
    with torch.no_grad():
        z = model.encode_latent(x)["z"]
        dz = torch.zeros_like(z)
        dz[0, rows] = amplitude
        delta = model.decode_latent(z + dz, x)["data"] - model.decode_latent(z, x)["data"]
    return delta.abs().amax(-1)[0, 0, 0]


def test_latent_api() -> None:
    model = _build().eval()
    x = _inputs()
    out = model(x)["data"]
    assert out.shape == (2, 1, 1, N_DATA**2, 2) and torch.isfinite(out).all()
    latent = model.encode_latent(x)
    n_fine, n_coarse = N_FINE**2, N_COARSE**2
    assert latent["z"].shape == (2, n_fine + n_coarse, LATENT)
    assert latent["grid_sizes"] == model.latent_grid_sizes == {"hidden": n_fine, "hidden_coarse": n_coarse}
    torch.testing.assert_close(model.decode_latent(latent, x)["data"], out)
    torch.testing.assert_close(model.decode_latent(latent["z"], x)["data"], out)

    graph = _graph()
    expected = torch.cat([graph["hidden"].x, graph["hidden_coarse"].x])
    torch.testing.assert_close(model.latent_coordinates("data"), expected, atol=1e-5, rtol=0)


def test_samples_of_a_batch_do_not_mix() -> None:
    model = _build().eval()
    x = _inputs(batch=3)
    z = model.encode_latent(x)["z"]
    out = model(x)["data"]
    for i in range(3):
        xi = {"data": x["data"][i : i + 1]}
        torch.testing.assert_close(model.encode_latent(xi)["z"][0], z[i], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(model(xi)["data"][0], out[i], atol=1e-5, rtol=1e-4)


def test_fine_grid_cannot_carry_broad_patterns() -> None:
    """A uniform increment of z_fine decodes to nothing; of z_coarse it changes every grid point."""
    fine, coarse = slice(0, N_FINE**2), slice(N_FINE**2, None)
    filtered = _build().eval()
    assert _response(filtered, fine).max() < 1e-4
    assert _response(filtered, coarse).min() > 1e-3
    unfiltered = _build(_config(coarse={"filter_fine": False})).eval()
    assert _response(unfiltered, fine).max() > 1e-2

    z = filtered.encode_latent(_inputs(batch=1))["z"]
    p = lambda v: filtered.coarse_to_fine(filtered.fine_to_coarse(v))  # noqa: E731
    h = torch.ones(1, N_FINE**2, 1)
    torch.testing.assert_close(p(h), h)  # constants are broad: removed exactly
    assert p(z[:, fine]).std() < 0.5 * z[:, fine].std()


def test_one_coarse_node_reaches_further_than_one_fine_node() -> None:
    model = _build().eval()
    fine_node, coarse_node = 4 * N_FINE + 4, N_FINE**2 + 1 * N_COARSE + 1  # both near the middle
    coords, data = model.latent_coordinates(), _graph()["data"].x
    width = {}
    for name, row in (("fine", fine_node), ("coarse", coarse_node)):
        r = _response(model, row, 1e-2)
        d = base._distance_km(coords[row : row + 1], data)[0]
        width[name] = float(((r**2 * d**2).sum() / (r**2).sum()).sqrt())
        if name == "coarse":  # coarse -> fine edges, NUM_LAYERS processor hops, decoder edges
            assert r[d > 100 + base.NUM_LAYERS * 25 + 20].max() == 0
    assert width["coarse"] > 1.3 * width["fine"]


def test_training_reaches_both_grids() -> None:
    model = _build().train()
    model(_inputs())["data"].square().mean().backward()
    for name in ("to_latent", "from_latent", "to_latent_coarse", "from_latent_coarse", "processor", "decoder_processor"):
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(f"{name}.")]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
        assert sum(g.abs().sum() for g in grads) > 0, name
    assert not any(k.startswith(("fine_to_coarse", "coarse_to_fine")) for k in model.state_dict())  # fixed averages


@pytest.mark.parametrize("kind", ["graph_transformer", "transformer"])
def test_coarse_layers_start_as_identity_and_train(kind: str) -> None:
    """Weights trained without the coarse layers give the same model when the layers are added."""
    old, x = _build(_config(identity_init=True)).eval(), _inputs()
    new = _build(_config(_coarse_layers(kind), identity_init=True)).eval()
    with torch.no_grad():
        for name, p in old.named_parameters():  # not at its initial state
            p.add_(0.01 * torch.randn_like(p))
    result = new.load_state_dict(old.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert result.missing_keys and all(key.startswith("coarse_decoder_processor") for key in result.missing_keys)
    torch.testing.assert_close(new(x)["data"], old(x)["data"])
    torch.testing.assert_close(new.encode_latent(x)["z"], old.encode_latent(x)["z"])

    new.train()
    optimizer = torch.optim.SGD(new.coarse_decoder_processor.parameters(), 0.1)
    for _ in range(2):  # the first step only moves the zero output layers
        optimizer.zero_grad()
        new(x)["data"].square().mean().backward()
        optimizer.step()
    grads = [p.grad for p in new.coarse_decoder_processor.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads) > 0
    assert (new.eval()(x)["data"] - old(x)["data"]).abs().max() > 1e-4


def test_coarse_layers_extend_the_reach_of_coarse_nodes_only() -> None:
    plain, deep = _build().eval(), _build(_config(_coarse_layers())).eval()
    fine_node, corner = 0, N_FINE**2
    coords, data = plain.latent_coordinates(), _graph()["data"].x
    limit = 100 + base.NUM_LAYERS * 25 + 20  # coarse -> fine edges, fine layers, decoder edges

    d = base._distance_km(coords[corner : corner + 1], data)[0]
    reach = {name: float(d[_response(m, corner) > 0].max()) for name, m in (("plain", plain), ("deep", deep))}
    assert reach["plain"] <= limit < reach["deep"] <= limit + base.NUM_LAYERS * COARSE_EDGE_KM
    d = base._distance_km(coords[fine_node : fine_node + 1], data)[0]
    far = d > d[_response(plain, fine_node) > 0].max()
    assert far.any() and _response(deep, fine_node)[far].max() == 0


def test_coarse_layers_keep_samples_apart() -> None:
    model = _build(_config(_coarse_layers())).eval()
    x = _inputs(batch=3)
    out = model(x)["data"]
    for i in range(3):
        torch.testing.assert_close(model({"data": x["data"][i : i + 1]})["data"][0], out[i], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(model.decode_latent(model.encode_latent(x), x)["data"], out)


def test_models_pickled_before_the_coarse_layers_still_run() -> None:
    model, x = _build().eval(), _inputs()
    expected = model(x)["data"]
    del model.coarse_decoder_processor, model.coarse_decoder_processor_graph_provider
    torch.testing.assert_close(model(x)["data"], expected)


def test_coarse_layer_errors() -> None:
    graph = _graph()
    del graph[("hidden_coarse", "to", "hidden_coarse")]
    with pytest.raises(ValueError, match="no hidden_coarse -> hidden_coarse edges"):
        _build(_config(_coarse_layers()), graph)
    _build(_config(), graph)  # not needed without the coarse layers
    with pytest.raises(ValueError, match="Coarse decoder processor number of channels"):
        _build(_config(_coarse_layers(channels=2 * base.CHANNELS)))


def test_single_grid_weights_fit_except_for_the_coarse_part() -> None:
    torch.manual_seed(0)
    single = base._build(base._config(latent_channels=LATENT), _graph())
    result = _build().load_state_dict(single.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert result.missing_keys and all("coarse" in key for key in result.missing_keys)


def test_unset_latent_channels() -> None:
    model = _build(_config(latent_channels=None)).eval()
    x = _inputs()
    latent = model.encode_latent(x)
    assert latent["z"].shape[-1] == base.CHANNELS
    torch.testing.assert_close(model.decode_latent(latent, x)["data"], model(x)["data"])


@pytest.mark.parametrize(
    "change, message",
    [
        ("no_config", "needs model.coarse_latent"),
        ("nodes", "not found in the graph"),
        ("edges", "has no hidden -> hidden_coarse edges"),
        ("weights", "no attribute"),
        ("unused", "are not used"),
        ("empty", "receive nothing"),
    ],
)
def test_configuration_errors(change: str, message: str) -> None:
    config, graph = _config(), _graph()
    if change == "no_config":
        del config["coarse_latent"]
    elif change == "nodes":
        config.coarse_latent.nodes_name = "other"
    elif change == "edges":
        del graph[("hidden", "to", "hidden_coarse")]
    elif change == "weights":
        config.coarse_latent.weight_attribute = "other"
    else:
        edges = graph[("hidden", "to", "hidden_coarse")]
        keep = edges.edge_index[0 if change == "unused" else 1] != 0
        edges.edge_index, edges.gauss_weight = edges.edge_index[:, keep], edges.gauss_weight[keep]
    with pytest.raises(ValueError, match=message):
        _build(config, graph)


def test_decode_rejects_a_single_grid_latent() -> None:
    with pytest.raises(ValueError, match="116 nodes"):
        _build().eval().decode_latent(torch.zeros(2, N_FINE**2, LATENT), _inputs())
