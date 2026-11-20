"""Classical discrete-time and continuous-time Markov random walks on graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh

from quantum_walk.graphs import build_graph_operators

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

HittingTimeMode = Literal["discrete", "continuous_uniform", "continuous_laplacian"]
ContinuousGenerator = Literal["laplacian", "transition"]
ReflectingBoundary = Literal["bounce", "stay"]


@dataclass(frozen=True, slots=True)
class ReflectingWalkResult:
    """Summary of a simulated 1D reflecting classical random walk.

    Attributes:
        counts: Total visit counts per node ``0..num_nodes-1``.
        empirical_distribution: Normalized visit probabilities per node.
        final_positions: Final vertex occupied by each walker trajectory.
    """

    counts: IntArray
    empirical_distribution: FloatArray
    final_positions: IntArray


def _validate_node(num_nodes: int, node: int, name: str) -> None:
    if not 0 <= node < num_nodes:
        raise ValueError(f"{name} must be in [0, {num_nodes - 1}], got {node}.")


def _normalize_distribution(dist: FloatArray, num_nodes: int) -> FloatArray:
    arr = np.asarray(dist, dtype=np.float64)
    if arr.shape != (num_nodes,):
        raise ValueError(f"Expected initial_dist of shape ({num_nodes},), got {arr.shape}.")
    if np.any(arr < -1e-15):
        raise ValueError("Initial probability distribution cannot contain negative entries.")
    total = float(np.sum(arr))
    if not np.isclose(total, 1.0, atol=1e-10):
        raise ValueError(f"Initial probability distribution must sum to 1.0, got {total}.")
    return np.clip(arr, 0.0, None) / np.sum(np.clip(arr, 0.0, None))


def exact_hitting_times(
    graph: nx.Graph,
    target: int,
    *,
    mode: HittingTimeMode = "discrete",
) -> FloatArray:
    """Compute exact expected hitting times from every vertex to ``target``.

    Solves the absorbing Markov linear system:
    - ``"discrete"`` or ``"continuous_uniform"``: ``(I - P_{-w}) tau = 1``
      (uniform holding rate 1 at each vertex).
    - ``"continuous_laplacian"``: ``L_{-w} tau = 1`` (jump rate equal to degree).

    Vertices in disconnected components not containing ``target`` receive ``np.inf``.
    """
    ops = build_graph_operators(graph)
    n = ops.num_nodes
    _validate_node(n, target, "target")

    taus = np.full(n, np.inf, dtype=np.float64)
    taus[target] = 0.0

    # Determine vertices connected to target (if graph is undirected).
    reachable = sorted(nx.node_connected_component(graph, target))
    transient = [idx for idx in reachable if idx != target]
    if not transient:
        return taus

    idx = np.asarray(transient, dtype=np.int64)
    if mode in ("discrete", "continuous_uniform"):
        sub_mat = np.eye(len(idx), dtype=np.float64) - ops.transition_row[np.ix_(idx, idx)]
    elif mode == "continuous_laplacian":
        sub_mat = ops.laplacian[np.ix_(idx, idx)]
    else:
        raise ValueError(f"Unknown hitting-time mode: {mode!r}")

    rhs = np.ones(len(idx), dtype=np.float64)
    taus[idx] = np.linalg.solve(sub_mat, rhs)
    return taus


def exact_hitting_time(
    graph: nx.Graph,
    start: int,
    target: int,
    *,
    mode: HittingTimeMode = "discrete",
) -> float:
    """Return exact expected hitting time ``E[T(start -> target)]``."""
    _validate_node(graph.number_of_nodes(), start, "start")
    taus = exact_hitting_times(graph, target, mode=mode)
    return float(taus[start])


def exact_hitting_time_pmf(
    graph: nx.Graph,
    start: int,
    target: int,
    max_steps: int,
) -> FloatArray:
    """Compute the exact discrete-time first-passage PMF ``P(T = k)`` for ``k=0..max_steps``."""
    if max_steps < 0:
        raise ValueError(f"max_steps must be >= 0, got {max_steps}.")
    ops = build_graph_operators(graph)
    n = ops.num_nodes
    _validate_node(n, start, "start")
    _validate_node(n, target, "target")

    pmf = np.zeros(max_steps + 1, dtype=np.float64)
    if start == target:
        pmf[0] = 1.0
        return pmf

    transient = [i for i in range(n) if i != target]
    t_idx = transient.index(start)
    sub_p = ops.transition_row[np.ix_(transient, transient)]
    to_target = ops.transition_row[transient, target]

    state = np.zeros(len(transient), dtype=np.float64)
    state[t_idx] = 1.0
    for step in range(1, max_steps + 1):
        pmf[step] = float(state @ to_target)
        state = state @ sub_p
    return pmf


def discrete_time_evolution(
    graph: nx.Graph,
    initial_dist: FloatArray,
    steps: int,
) -> FloatArray:
    """Evolve a discrete-time Markov random walk ``p_{k+1} = T p_k``."""
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")
    ops = build_graph_operators(graph)
    p0 = _normalize_distribution(initial_dist, ops.num_nodes)
    traj = np.empty((steps + 1, ops.num_nodes), dtype=np.float64)
    traj[0] = p0
    # Preserve mass on isolated vertices if any exist.
    t_eff = ops.transition_column.copy()
    isolated = ~ops.active_mask
    t_eff[isolated, isolated] = 1.0
    for k in range(steps):
        traj[k + 1] = t_eff @ traj[k]
    return traj


def continuous_time_evolution(
    graph: nx.Graph,
    initial_dist: FloatArray,
    times: FloatArray,
    *,
    generator: ContinuousGenerator = "laplacian",
) -> FloatArray:
    """Evolve a continuous-time classical Markov walk over ``times``.

    Modes:
    - ``"laplacian"``: ``dp/dt = -L p = (A - D) p`` (rate equal to degree).
    - ``"transition"``: ``dp/dt = (T - I_active) p`` (uniform exit rate 1,
      matching the ``epsilon = 1`` QSW classical limit).
    """
    ops = build_graph_operators(graph)
    p0 = _normalize_distribution(initial_dist, ops.num_nodes)
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("times must be a 1D array.")
    if np.any(t_arr < 0.0):
        raise ValueError("times must be non-negative.")

    if generator == "laplacian":
        evals, evecs = eigh(ops.laplacian)
        coeffs = evecs.T @ p0
        factors = np.exp(-np.outer(t_arr, evals))
        traj = (factors * coeffs[None, :]) @ evecs.T
        return np.asarray(np.clip(traj, 0.0, None), dtype=np.float64)

    if generator == "transition":
        # T - I_act = -D^{1/2} L_norm D^{-1/2} on active vertices; 0 on isolated vertices.
        traj = np.tile(p0, (len(t_arr), 1))
        act = ops.active_mask
        if np.any(act):
            d_act = ops.degrees[act]
            sqrt_d = np.sqrt(d_act)
            inv_sqrt_d = 1.0 / sqrt_d
            l_norm_act = ops.normalized_laplacian[np.ix_(act, act)]
            evals, evecs = eigh(l_norm_act)
            p0_sym = inv_sqrt_d * p0[act]
            coeffs = evecs.T @ p0_sym
            factors = np.exp(-np.outer(t_arr, evals))
            sol_sym = (factors * coeffs[None, :]) @ evecs.T
            traj[:, act] = sol_sym * sqrt_d[None, :]
        return np.asarray(np.clip(traj, 0.0, None), dtype=np.float64)

    raise ValueError(f"Unknown continuous generator: {generator!r}")


def simulate_hitting_times(
    graph: nx.Graph,
    start: int,
    target: int,
    *,
    num_walks: int = 10_000,
    max_steps: int = 100_000,
    seed: int = 42,
) -> IntArray:
    """Sample discrete-time classical hitting times ``T(start -> target)``."""
    if num_walks < 1:
        raise ValueError(f"num_walks must be >= 1, got {num_walks}.")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    n = graph.number_of_nodes()
    _validate_node(n, start, "start")
    _validate_node(n, target, "target")

    if start != target and not nx.has_path(graph, start, target):
        raise ValueError(f"Target {target} is unreachable from start {start}.")

    neighbors = [np.asarray(list(graph.neighbors(i)), dtype=np.int64) for i in range(n)]
    rng = np.random.default_rng(seed)
    times = np.empty(num_walks, dtype=np.int64)

    for walk_idx in range(num_walks):
        pos = start
        steps = 0
        while pos != target:
            if steps >= max_steps:
                raise RuntimeError(
                    f"Walk {walk_idx} exceeded max_steps={max_steps} without reaching {target}."
                )
            nbrs = neighbors[pos]
            pos = int(nbrs[int(rng.integers(0, len(nbrs)))])
            steps += 1
        times[walk_idx] = steps
    return times


def simulate_reflecting_walk_1d(
    num_nodes: int,
    start: int,
    num_steps: int,
    *,
    num_walks: int = 1,
    boundary: ReflectingBoundary = "bounce",
    seed: int = 42,
) -> ReflectingWalkResult:
    """Simulate a 1D symmetric random walk on ``{0, ..., num_nodes - 1}`` with reflection.

    Corrects the legacy off-by-one bug where ``pos == 0`` was treated as out of
    bounds (causing zero visits at node 0). Both ``"bounce"`` (reflecting
    path graph ``-1 -> 1``, ``N -> N-2``) and ``"stay"`` (hard wall ``-1 -> 0``,
    ``N -> N-1``) treat both endpoints symmetrically and visit node 0 properly.
    """
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}.")
    _validate_node(num_nodes, start, "start")
    if num_steps < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}.")
    if num_walks < 1:
        raise ValueError(f"num_walks must be >= 1, got {num_walks}.")
    if boundary not in ("bounce", "stay"):
        raise ValueError(f"Unknown boundary mode: {boundary!r}")

    rng = np.random.default_rng(seed)
    positions = np.full(num_walks, start, dtype=np.int64)
    counts = np.zeros(num_nodes, dtype=np.int64)
    counts[start] += num_walks

    left_target = 1 if boundary == "bounce" else 0
    right_target = num_nodes - 2 if boundary == "bounce" else num_nodes - 1

    for _ in range(num_steps):
        steps = rng.choice(np.array([-1, 1], dtype=np.int64), size=num_walks)
        positions = positions + steps
        positions = np.where(positions < 0, left_target, positions)
        positions = np.where(positions >= num_nodes, right_target, positions)
        counts += np.bincount(positions, minlength=num_nodes)

    total_visits = int(np.sum(counts))
    empirical = counts.astype(np.float64) / float(total_visits)
    return ReflectingWalkResult(
        counts=counts,
        empirical_distribution=empirical,
        final_positions=positions,
    )


def spatial_moments(
    probabilities: FloatArray,
    positions: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(mean, std)`` of vertex position under probability distributions."""
    probs = np.asarray(probabilities, dtype=np.float64)
    single = probs.ndim == 1
    if single:
        probs = probs[None, :]
    if probs.ndim != 2:
        raise ValueError("probabilities must be 1D or 2D.")
    n = probs.shape[1]
    pos = np.arange(n, dtype=np.float64) if positions is None else np.asarray(positions, np.float64)
    if pos.shape != (n,):
        raise ValueError(f"positions must have shape ({n},), got {pos.shape}.")
    mean = probs @ pos
    second = probs @ (pos**2)
    var = np.maximum(0.0, second - mean**2)
    std = np.sqrt(var)
    if single:
        return mean[0:1], std[0:1]
    return mean, std
