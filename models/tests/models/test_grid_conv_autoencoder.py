# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models.grid_conv_autoencoder import AnemoiModelGridConvAutoEncoder
from anemoi.models.models.grid_conv_autoencoder import GridConvDecoder
from anemoi.models.models.grid_conv_autoencoder import check_grid_shape
from anemoi.models.models.grid_conv_autoencoder import infer_grid_shape
from anemoi.models.models.grid_conv_autoencoder import latlon_to_xyz

NY, NX = 10, 13  # not multiples of the downsampling factor: exercises the padding
NAME_TO_INDEX = {"t": 0, "u": 1, "cos_julian_day": 2, "tp": 3}


def _latlon(ny: int = NY, nx: int = NX) -> torch.Tensor:
    """Row-major regular grid of lat/lon in radians (y = latitude, x = longitude)."""
    lat = torch.linspace(30.0, 31.0, ny)
    lon = torch.linspace(-100.0, -98.5, nx)
    grid = torch.stack(torch.meshgrid(lat, lon, indexing="ij"), dim=-1).reshape(-1, 2)
    return torch.deg2rad(grid)


def _model_config(residual: str = "NoResidual", target_features=("coordinates", "forcings"), **grid_conv) -> DictConfig:
    settings = dict(
        grid_shape=None,
        channels=[8, 16, 16],
        latent_channels=4,
        num_res_blocks=1,
        norm="channel_layer",
        padding_mode="replicate",
        downsample="avgpool",
        upsample="bilinear",
        gradient_checkpointing=False,
    )
    settings.update(grid_conv)
    return OmegaConf.create(
        {
            "model": {
                "_target_": "anemoi.models.models.AnemoiModelGridConvAutoEncoder",
                "hidden_nodes_name": "hidden",
                "latent_skip": False,
            },
            "node_trainable_parameters": {"data": 0},
            "encoders": {"0": {"source_datasets": ["data"], "dataset_fusing_strategy": "not_supported"}},
            "decoders": {"0": {"target_datasets": ["data"], "target_node_features": list(target_features)}},
            "residual": {"datasets": {"data": {"_target_": f"anemoi.models.layers.residual.{residual}"}}},
            "bounding": [],
            "grid_conv": settings,
        }
    )


def _model(**kwargs) -> AnemoiModelGridConvAutoEncoder:
    torch.manual_seed(0)
    graph = HeteroData()
    graph["data"].x = _latlon()
    data_config = DictConfig({"forcing": ["cos_julian_day"], "diagnostic": ["tp"], "target": []})
    return AnemoiModelGridConvAutoEncoder(
        model_config=_model_config(**kwargs),
        data_indices={"data": IndexCollection(data_config, NAME_TO_INDEX)},
        statistics={"data": {}},
        n_step_input=1,
        n_step_output=1,
        graph_data=graph,
    )


def _inputs(batch: int = 2, ensemble: int = 1, seed: int = 1) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return {"data": torch.randn(batch, 1, ensemble, NY * NX, 3)}  # model input: t, u, cos_julian_day


# ----------------------------------------------------------------- grid geometry
def test_infer_grid_shape() -> None:
    assert infer_grid_shape(_latlon()) == (NY, NX)
    assert infer_grid_shape(_latlon(7, 5)) == (7, 5)


def test_infer_grid_shape_rejects_unstructured_points() -> None:
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="grid_shape"):
        infer_grid_shape(torch.deg2rad(torch.rand(50, 2) * 10.0))


def test_check_grid_shape_rejects_wrong_shape() -> None:
    check_grid_shape(_latlon(), (NY, NX))
    with pytest.raises(ValueError, match="spacing"):
        check_grid_shape(_latlon(), (NX, NY))
    with pytest.raises(ValueError, match="points"):
        check_grid_shape(_latlon(), (NY, NX + 1))


# ----------------------------------------------------------------- model
def test_forward_shapes() -> None:
    model = _model()
    assert model.grid_shapes == {"data": (NY, NX)}
    assert model.downsampling_factor == 4
    assert model.latent_shapes == {"data": (3, 4)}

    for ensemble in (1, 2):
        out = model(_inputs(ensemble=ensemble))["data"]
        assert out.shape == (2, 1, ensemble, NY * NX, 3)  # outputs t, u, tp
        assert torch.isfinite(out).all()


def test_explicit_grid_shape() -> None:
    model = _model(grid_shape={"data": [NY, NX]})
    assert model.grid_shapes["data"] == (NY, NX)
    with pytest.raises(ValueError, match="spacing"):
        _model(grid_shape={"data": [NX, NY]})


def test_latent_api_matches_forward() -> None:
    model = _model().eval()
    x = _inputs()
    latent = model.encode_latent(x)
    assert latent["z"].shape == (2, 3 * 4, 4)
    assert latent["latent_grid_shape"] == (3, 4)
    torch.testing.assert_close(model.decode_latent(latent, x)["data"], model(x)["data"])
    torch.testing.assert_close(model.decode_latent(latent["z"], x)["data"], model(x)["data"])


def test_decode_uses_template_forcings_only() -> None:
    model = _model().eval()
    x = _inputs()
    z = model.encode_latent(x)["z"]
    template = x["data"].clone()
    template[..., :2] = 0.0  # prognostic values must not matter
    torch.testing.assert_close(model.decode_latent(z, {"data": template})["data"], model.decode_latent(z, x)["data"])
    template[..., 2] = 5.0  # the forcing at the output time does
    assert not torch.allclose(model.decode_latent(z, {"data": template})["data"], model.decode_latent(z, x)["data"])


def test_latent_coordinates() -> None:
    model = _model()
    coords = model.latent_coordinates()
    assert coords.shape == (3 * 4, 2)
    latlon = _latlon()
    assert (coords[:, 0] >= latlon[:, 0].min() - 1e-6).all() and (coords[:, 0] <= latlon[:, 0].max() + 1e-6).all()
    assert (coords[:, 1] >= latlon[:, 1].min() - 1e-6).all() and (coords[:, 1] <= latlon[:, 1].max() + 1e-6).all()
    # row-major: latitude increases along rows of the latent grid, longitude along columns
    grid = coords.reshape(3, 4, 2)
    assert (torch.diff(grid[..., 0], dim=0) > 0).all() and (torch.diff(grid[..., 1], dim=1) > 0).all()
    # the first latent cell is the mean of the first 4 x 4 block of grid points
    block = latlon.reshape(NY, NX, 2)[:4, :4].reshape(-1, 2)
    mean = latlon_to_xyz(block.double()).mean(0)
    expected = torch.tensor([math.asin(mean[2] / mean.norm()), math.atan2(mean[1], mean[0])])
    torch.testing.assert_close(coords[0].double(), expected.double(), atol=1e-6, rtol=0)


def test_decoder_is_translation_equivariant_in_the_interior() -> None:
    """Shifting the latent by one cell shifts the output by f grid points: no fixed decoder cells."""
    torch.manual_seed(2)
    f = 4
    decoder = GridConvDecoder(
        3, 0, channels=[8, 16, 16], latent_channels=4, num_res_blocks=1, norm="channel_layer", padding_mode="replicate",
        upsample="bilinear", gradient_checkpointing=False,
    ).eval()
    z = torch.randn(1, 4, 24, 24)
    out = decoder(z, None)  # 96 x 96
    cropped = decoder(z[..., 1:], None)  # first latent column removed: 96 x 92
    m = 30  # beyond the reach of the boundary padding (26 points for this decoder)
    torch.testing.assert_close(cropped[..., m:-m, m : 92 - m], out[..., m:-m, m + f : 96 - m], atol=1e-5, rtol=1e-4)


def test_decoder_response_is_local() -> None:
    """A perturbation of one latent cell changes the output only within the decoder's receptive field.

    A domain-wide normalisation (GroupNorm) would spread it over the whole grid.
    """
    torch.manual_seed(3)
    decoder = GridConvDecoder(
        3, 0, channels=[8, 16, 16], latent_channels=4, num_res_blocks=1, norm="channel_layer", padding_mode="replicate",
        upsample="bilinear", gradient_checkpointing=False,
    ).eval()
    z = torch.randn(1, 4, 24, 24)
    dz = torch.zeros_like(z)
    dz[..., 12, 12] = 1.0
    delta = (decoder(z + dz, None) - decoder(z, None)).abs().amax(1)[0]  # 96 x 96, cell (12, 12) -> points 48..51
    assert delta[48:52, 48:52].max() > 1e-4
    far = torch.ones_like(delta, dtype=torch.bool)
    far[18:82, 18:82] = False  # beyond the decoder's reach of 26 points (6.5 latent cells)
    assert delta[far].max() == 0


def test_training_step_has_finite_gradients() -> None:
    model = _model(gradient_checkpointing=True).train()
    x = _inputs()
    loss = model(x)["data"].square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_state_dict_round_trip() -> None:
    model = _model().eval()
    other = _model()
    other.load_state_dict(model.state_dict())
    other.eval()
    x = _inputs()
    torch.testing.assert_close(other(x)["data"], model(x)["data"])
    assert "latent_latlons_data" in model.state_dict()


# ----------------------------------------------------------------- guards
def test_latent_api_requires_no_residual() -> None:
    model = _model(residual="SkipConnection")
    assert model(_inputs())["data"].shape == (2, 1, 1, NY * NX, 3)  # forward works with a skip
    with pytest.raises(ValueError, match="NoResidual"):
        model.encode_latent(_inputs())


def test_latent_api_rejects_leaking_target_features() -> None:
    model = _model(target_features=("coordinates", "prognostics"))
    with pytest.raises(ValueError, match="prognostics"):
        model.encode_latent(_inputs())


def test_latent_api_rejects_ensemble_dimension() -> None:
    with pytest.raises(ValueError, match="ensemble size 1"):
        _model().encode_latent(_inputs(ensemble=2))


def test_grid_sharding_is_rejected() -> None:
    with pytest.raises(NotImplementedError, match="sharding"):
        _model()(_inputs(), grid_shard_sizes={"data": [65, 65]})
