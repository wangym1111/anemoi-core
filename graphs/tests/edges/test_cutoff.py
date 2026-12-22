# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging

import pytest
import torch
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import CutOffEdges
from anemoi.graphs.edges import ReversedCutOffEdges


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
def test_init(edge_builder):
    """Test CutOffEdges initialization."""
    edge_builder("test_nodes1", "test_nodes2", 0.5)


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
@pytest.mark.parametrize("cutoff_factor", [-0.5, "hello"])
def test_fail_init_invalid_cutoff_factor(edge_builder, cutoff_factor: str):
    """Test CutOffEdges initialization with invalid cutoff_factor."""
    with pytest.raises(AssertionError):
        edge_builder("test_nodes1", "test_nodes2", cutoff_factor=cutoff_factor)


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
def test_fail_init_no_params(edge_builder):
    """Test CutOffEdges initialization with neither cutoff_factor nor cutoff_distance_km."""
    with pytest.raises(AssertionError, match="Either cutoff_factor or cutoff_distance_km must be provided"):
        edge_builder("test_nodes1", "test_nodes2")


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
def test_fail_init_both_params(edge_builder):
    """Test CutOffEdges initialization with both cutoff_factor and cutoff_distance_km."""
    with pytest.raises(AssertionError, match="mutually exclusive"):
        edge_builder("test_nodes1", "test_nodes2", cutoff_factor=0.5, cutoff_distance_km=500.0)


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
def test_cutoff(edge_builder, graph_with_nodes: HeteroData):
    """Test CutOffEdges with cutoff_factor."""
    builder = edge_builder("test_nodes", "test_nodes", cutoff_factor=0.5)
    graph = builder.update_graph(graph_with_nodes)
    assert ("test_nodes", "to", "test_nodes") in graph.edge_types


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
def test_cutoff_with_distance_km(edge_builder, graph_with_nodes: HeteroData):
    """Test CutOffEdges with cutoff_distance_km."""
    builder = edge_builder("test_nodes", "test_nodes", cutoff_distance_km=500.0)
    graph = builder.update_graph(graph_with_nodes)
    assert ("test_nodes", "to", "test_nodes") in graph.edge_types


@pytest.mark.parametrize("edge_builder", [CutOffEdges, ReversedCutOffEdges])
@pytest.mark.parametrize("cutoff_distance_km", [-500.0, "hello"])
def test_fail_init_invalid_cutoff_distance_km(edge_builder, cutoff_distance_km):
    """Test CutOffEdges initialization with invalid cutoff_distance_km."""
    with pytest.raises(AssertionError):
        edge_builder("test_nodes1", "test_nodes2", cutoff_distance_km=cutoff_distance_km)


@pytest.fixture
def graph_dense_to_sparse() -> HeteroData:
    """10 x 10 points ~3 km apart ("dense") around a single node ("sparse")."""
    offsets = (torch.arange(10, dtype=torch.float64) - 4.5) * 3.0 / 6371.0
    lat, lon = torch.meshgrid(offsets, offsets, indexing="ij")
    graph = HeteroData()
    graph["dense"].x = torch.stack([lat.flatten(), lon.flatten()], dim=-1)
    graph["sparse"].x = torch.zeros(1, 2, dtype=torch.float64)
    return graph


@pytest.mark.parametrize(
    ("edge_builder", "source", "target", "dense_row"),
    [(CutOffEdges, "dense", "sparse", 0), (ReversedCutOffEdges, "sparse", "dense", 1)],
)
@pytest.mark.parametrize(("max_num_neighbours", "num_connected"), [(64, 64), (256, 100)])
def test_warns_when_cap_disconnects_nodes(
    edge_builder, source, target, dense_row, max_num_neighbours, num_connected, graph_dense_to_sparse, caplog
):
    """The neighbour cap must not silently leave nodes without edges."""
    builder = edge_builder(source, target, cutoff_distance_km=25.0, max_num_neighbours=max_num_neighbours)
    with caplog.at_level(logging.WARNING, logger="anemoi.graphs.edges.builders.euclidean.cutoff"):
        graph = builder.update_graph(graph_dense_to_sparse)

    edge_index = graph[(source, "to", target)].edge_index
    assert edge_index[dense_row].unique().numel() == num_connected
    assert ("have no edge" in caplog.text) == (num_connected < 100)
