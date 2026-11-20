"""Invariant tests for graph constructors and spectral/Markov operators."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import eigvalsh

from quantum_walk.graphs import (
    adjacency_matrix,
    build_graph_operators,
    complete_graph,
    cycle_graph,
    erdos_renyi_graph,
    grid_2d_graph,
    hypercube_graph,
    laplacian_matrix,
    normalized_laplacian_matrix,
    path_graph,
    thesis_asymmetric_5node,
    transition_matrix_column,
    transition_matrix_row,
)


def test_thesis_asymmetric_5node_structure() -> None:
    graph = thesis_asymmetric_5node()
    ops = build_graph_operators(graph)
    expected_adj = np.array(
        [
            [0, 1, 1, 0, 0],
            [1, 0, 0, 1, 1],
            [1, 0, 0, 1, 0],
            [0, 1, 1, 0, 1],
            [0, 1, 0, 1, 0],
        ],
        dtype=np.float64,
    )
    assert ops.num_nodes == 5
    np.testing.assert_allclose(ops.adjacency, expected_adj)
    np.testing.assert_allclose(ops.degrees, [2.0, 3.0, 2.0, 3.0, 2.0])


@pytest.mark.parametrize(
    "graph",
    [
        thesis_asymmetric_5node(),
        path_graph(8),
        cycle_graph(6),
        complete_graph(5),
        hypercube_graph(3),
        grid_2d_graph(3, 4),
        grid_2d_graph(3, 3, periodic=True),
        erdos_renyi_graph(10, 0.5, seed=42),
    ],
)
def test_graph_operator_invariants(graph: nx.Graph) -> None:
    ops = build_graph_operators(graph)
    n = ops.num_nodes
    assert ops.adjacency.shape == (n, n)
    np.testing.assert_allclose(ops.adjacency, ops.adjacency.T)
    np.testing.assert_allclose(ops.degree_matrix, np.diag(ops.degrees))
    np.testing.assert_allclose(ops.laplacian, ops.degree_matrix - ops.adjacency)

    # Row/col stochasticity on active vertices.
    assert np.all(ops.active_mask)
    np.testing.assert_allclose(np.sum(ops.transition_column, axis=0), np.ones(n), atol=1e-13)
    np.testing.assert_allclose(np.sum(ops.transition_row, axis=1), np.ones(n), atol=1e-13)
    np.testing.assert_allclose(ops.transition_row, ops.transition_column.T, atol=1e-14)

    # Symmetry and positive semidefiniteness of L and L_norm.
    np.testing.assert_allclose(ops.laplacian, ops.laplacian.T, atol=1e-14)
    np.testing.assert_allclose(ops.normalized_laplacian, ops.normalized_laplacian.T, atol=1e-14)
    l_eigs = eigvalsh(ops.laplacian)
    ln_eigs = eigvalsh(ops.normalized_laplacian)
    assert l_eigs[0] >= -1e-12
    assert abs(l_eigs[0]) < 1e-12
    assert ln_eigs[0] >= -1e-12
    assert ln_eigs[-1] <= 2.0 + 1e-12

    nx_lnorm = nx.normalized_laplacian_matrix(graph).toarray()
    np.testing.assert_allclose(ops.normalized_laplacian, nx_lnorm, atol=1e-12)


def test_isolated_node_handling() -> None:
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)
    ops = build_graph_operators(graph)

    assert ops.active_mask.tolist() == [True, True, False]
    np.testing.assert_allclose(ops.transition_column[:, 2], np.zeros(3))
    np.testing.assert_allclose(ops.transition_row[2, :], np.zeros(3))
    np.testing.assert_allclose(ops.normalized_laplacian[2, :], np.zeros(3))
    np.testing.assert_allclose(ops.normalized_laplacian[:, 2], np.zeros(3))
    eigs = eigvalsh(ops.normalized_laplacian)
    assert np.all(eigs >= -1e-12)
    assert np.all(eigs <= 2.0 + 1e-12)


def test_graph_validation_and_standalone_helpers() -> None:
    g = hypercube_graph(3)
    assert g.number_of_nodes() == 8
    assert all(deg == 3 for _, deg in g.degree())

    adj = adjacency_matrix(g)
    np.testing.assert_allclose(laplacian_matrix(adj), build_graph_operators(g).laplacian)
    np.testing.assert_allclose(
        normalized_laplacian_matrix(adj),
        build_graph_operators(g).normalized_laplacian,
    )
    np.testing.assert_allclose(
        transition_matrix_column(adj),
        build_graph_operators(g).transition_column,
    )
    np.testing.assert_allclose(transition_matrix_row(adj), build_graph_operators(g).transition_row)

    with pytest.raises(ValueError):
        path_graph(0)
    with pytest.raises(ValueError):
        cycle_graph(2)
    with pytest.raises(ValueError):
        complete_graph(0)
    with pytest.raises(ValueError):
        hypercube_graph(0)
    with pytest.raises(ValueError):
        grid_2d_graph(0, 3)
    with pytest.raises(ValueError):
        erdos_renyi_graph(5, 1.5)
    with pytest.raises(ValueError):
        adjacency_matrix(nx.Graph())
