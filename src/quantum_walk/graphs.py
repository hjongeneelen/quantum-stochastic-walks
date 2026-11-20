"""Graph constructors and spectral/Markov matrix operators for random walks."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class GraphOperators:
    """Canonical matrix representations derived from an undirected graph.

    Attributes:
        num_nodes: Number of vertices ``N``.
        adjacency: Symmetric adjacency matrix ``A`` of shape ``(N, N)``.
        degrees: Vertex degree vector ``d`` of shape ``(N,)``.
        degree_matrix: Diagonal degree matrix ``D = diag(d)``.
        laplacian: Combinatorial Laplacian ``L = D - A``.
        normalized_laplacian: Symmetric normalized Laplacian ``L_norm``.
        transition_column: Column-stochastic transition matrix ``T = A D^{-1}``.
        transition_row: Row-stochastic transition matrix ``P = D^{-1} A``.
        active_mask: Boolean mask of non-isolated vertices (``d_i > 0``).
    """

    num_nodes: int
    adjacency: FloatArray
    degrees: FloatArray
    degree_matrix: FloatArray
    laplacian: FloatArray
    normalized_laplacian: FloatArray
    transition_column: FloatArray
    transition_row: FloatArray
    active_mask: BoolArray


def thesis_asymmetric_5node() -> nx.Graph:
    """Construct the asymmetric 5-node benchmark graph from the thesis.

    Vertices ``{0, 1, 2, 3, 4}`` with edges
    ``{(0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (3, 4)}``.
    The exact discrete-time classical expected hitting time from node 4 to
    node 0 is ``79 / 11`` (approximately ``7.181818``).
    """
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    graph.add_edges_from([(0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (3, 4)])
    return graph


def path_graph(n: int) -> nx.Graph:
    """Construct an ``n``-vertex path graph with integer labels ``0..n-1``."""
    if n < 1:
        raise ValueError(f"path_graph requires n >= 1, got {n}.")
    return nx.path_graph(n)


def cycle_graph(n: int) -> nx.Graph:
    """Construct an ``n``-vertex cycle graph with integer labels ``0..n-1``."""
    if n < 3:
        raise ValueError(f"cycle_graph requires n >= 3, got {n}.")
    return nx.cycle_graph(n)


def complete_graph(n: int) -> nx.Graph:
    """Construct an ``n``-vertex complete graph ``K_n`` with labels ``0..n-1``."""
    if n < 1:
        raise ValueError(f"complete_graph requires n >= 1, got {n}.")
    return nx.complete_graph(n)


def hypercube_graph(dim: int) -> nx.Graph:
    """Construct a ``dim``-dimensional hypercube relabeled to ``0..2^dim-1``."""
    if dim < 1:
        raise ValueError(f"hypercube_graph requires dim >= 1, got {dim}.")
    raw = nx.hypercube_graph(dim)
    return nx.convert_node_labels_to_integers(raw, ordering="sorted")


def grid_2d_graph(rows: int, cols: int, *, periodic: bool = False) -> nx.Graph:
    """Construct a ``rows x cols`` 2D lattice relabeled to ``0..rows*cols-1``."""
    if rows < 1 or cols < 1:
        raise ValueError(f"grid_2d_graph requires positive dimensions, got ({rows}, {cols}).")
    raw = nx.grid_2d_graph(rows, cols, periodic=periodic)
    return nx.convert_node_labels_to_integers(raw, ordering="sorted")


def erdos_renyi_graph(n: int, p: float, *, seed: int = 42) -> nx.Graph:
    """Construct a deterministic Erdos-Renyi random graph ``G(n, p)``."""
    if n < 1:
        raise ValueError(f"erdos_renyi_graph requires n >= 1, got {n}.")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Edge probability p must be in [0, 1], got {p}.")
    return nx.erdos_renyi_graph(n=n, p=p, seed=seed)


def _ordered_nodes(graph: nx.Graph) -> list[object]:
    n = graph.number_of_nodes()
    if n == 0:
        raise ValueError("Graph must contain at least one node.")
    nodes = list(graph.nodes())
    if set(nodes) == set(range(n)):
        return list(range(n))
    return nodes


def adjacency_matrix(graph: nx.Graph) -> FloatArray:
    """Return the dense float64 adjacency matrix ``A`` of ``graph``."""
    nodelist = _ordered_nodes(graph)
    arr = nx.to_numpy_array(graph, nodelist=nodelist, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def degree_matrix(adjacency: FloatArray) -> FloatArray:
    """Return the diagonal degree matrix ``D = diag(sum_j A_{ij})``."""
    degrees = np.sum(adjacency, axis=1, dtype=np.float64)
    return np.diag(degrees)


def laplacian_matrix(adjacency: FloatArray) -> FloatArray:
    """Return the unnormalized combinatorial Laplacian ``L = D - A``."""
    return degree_matrix(adjacency) - adjacency


def normalized_laplacian_matrix(adjacency: FloatArray) -> FloatArray:
    """Return the symmetric normalized Laplacian ``L_norm = I_act - D^{-1/2} A D^{-1/2}``.

    Isolated vertices (degree 0) receive zero rows and zero columns so that
    ``L_norm`` remains symmetric positive semidefinite with spectrum in ``[0, 2]``.
    """
    n = adjacency.shape[0]
    degrees = np.asarray(np.sum(adjacency, axis=1, dtype=np.float64), dtype=np.float64)
    active = degrees > 0.0
    inv_sqrt = np.zeros(n, dtype=np.float64)
    inv_sqrt[active] = 1.0 / np.sqrt(degrees[active])
    norm_adj = (inv_sqrt[:, None] * adjacency) * inv_sqrt[None, :]
    l_norm = np.diag(active.astype(np.float64)) - norm_adj
    return 0.5 * (l_norm + l_norm.T)


def transition_matrix_column(adjacency: FloatArray) -> FloatArray:
    """Return the column-stochastic transition matrix ``T = A D^{-1}``.

    Columns corresponding to isolated vertices (degree 0) are zero vectors.
    """
    degrees = np.asarray(np.sum(adjacency, axis=0, dtype=np.float64), dtype=np.float64)
    inv_deg = np.zeros_like(degrees, dtype=np.float64)
    active = degrees > 0.0
    inv_deg[active] = 1.0 / degrees[active]
    return np.asarray(adjacency * inv_deg[None, :], dtype=np.float64)


def transition_matrix_row(adjacency: FloatArray) -> FloatArray:
    """Return the row-stochastic transition matrix ``P = D^{-1} A``."""
    return np.asarray(transition_matrix_column(adjacency).T, dtype=np.float64)


def build_graph_operators(graph: nx.Graph) -> GraphOperators:
    """Build all canonical graph matrices for ``graph`` in a single pass."""
    adj = adjacency_matrix(graph)
    degrees = np.asarray(np.sum(adj, axis=1, dtype=np.float64), dtype=np.float64)
    deg_mat = np.diag(degrees)
    lap = deg_mat - adj
    l_norm = normalized_laplacian_matrix(adj)
    t_col = transition_matrix_column(adj)
    p_row = np.asarray(t_col.T, dtype=np.float64)
    active = np.asarray(degrees > 0.0, dtype=np.bool_)
    return GraphOperators(
        num_nodes=adj.shape[0],
        adjacency=adj,
        degrees=degrees,
        degree_matrix=deg_mat,
        laplacian=lap,
        normalized_laplacian=l_norm,
        transition_column=t_col,
        transition_row=p_row,
        active_mask=active,
    )
