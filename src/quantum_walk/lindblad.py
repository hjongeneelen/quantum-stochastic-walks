"""Open Quantum Stochastic Walk (QSW) Lindblad master equation solvers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from quantum_walk.graphs import BoolArray, FloatArray, build_graph_operators

ComplexArray = NDArray[np.complex128]
LaplacianKind = Literal["normalized", "unnormalized"]


@dataclass(frozen=True, slots=True)
class QSWModel:
    """Open Quantum Stochastic Walk parameters and operators.

    The graph occupies basis states ``0..N-1``. When a trapping sink is active
    (``sink_rate > 0`` or ``include_sink=True``), state ``N`` acts as an
    irreversible sink fed from ``target`` via ``L_sink = sqrt(kappa) |s><w|``.
    """

    num_graph_nodes: int
    dim: int
    epsilon: float
    gamma: float
    target: int | None
    sink_rate: float
    sink_index: int | None
    hamiltonian: ComplexArray
    transition_column: FloatArray
    active_mask: BoolArray
    jump_damping_diag: FloatArray


@dataclass(frozen=True, slots=True)
class LindbladTrajectory:
    """Time-domain solution of a Lindblad master equation."""

    times: FloatArray
    states: ComplexArray
    populations: FloatArray
    sink_population: FloatArray
    survival_probability: FloatArray
    purity: FloatArray
    trace: FloatArray


def density_matrix_from_ket(
    ket: ComplexArray | FloatArray,
    *,
    total_dim: int | None = None,
) -> ComplexArray:
    """Construct density matrix ``|psi><psi|``, optionally zero-padded to ``total_dim``."""
    vec = np.asarray(ket, dtype=np.complex128)
    if vec.ndim != 1:
        raise ValueError(f"ket must be 1D, got shape {vec.shape}.")
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("ket must have strictly positive norm.")
    vec = vec / norm
    n = vec.shape[0]
    dim = n if total_dim is None else total_dim
    if dim < n:
        raise ValueError(f"total_dim ({dim}) must be >= len(ket) ({n}).")
    padded = np.zeros(dim, dtype=np.complex128)
    padded[:n] = vec
    return np.asarray(np.outer(padded, padded.conj()), dtype=np.complex128)


def build_qsw_model(
    graph: nx.Graph,
    *,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    target: int | None = None,
    laplacian: LaplacianKind = "normalized",
    sink_rate: float = 0.0,
    include_sink: bool = False,
    hamiltonian: ComplexArray | FloatArray | None = None,
) -> QSWModel:
    """Construct a ``QSWModel`` combining coherent CTQW and classical jump channels.

    With default ``hamiltonian=None``:
    ``H = (1 - epsilon) * (gamma * L_type - |target><target|)`` (omitting oracle if
    ``target is None``).
    Incoherent graph jumps are ``L_{nm} = sqrt(epsilon * A_{nm} / d_m) |n><m|``.
    """
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must lie in [0, 1], got {epsilon}.")
    if sink_rate < 0.0:
        raise ValueError(f"sink_rate must be non-negative, got {sink_rate}.")

    ops = build_graph_operators(graph)
    n = ops.num_nodes
    if target is not None and not 0 <= target < n:
        raise ValueError(f"target must be in [0, {n - 1}], got {target}.")
    if sink_rate > 0.0 and target is None:
        raise ValueError("sink_rate > 0 requires a target node.")

    has_sink = include_sink or sink_rate > 0.0
    dim = n + 1 if has_sink else n
    sink_index = n if has_sink else None

    if hamiltonian is None:
        if laplacian == "normalized":
            h_raw = gamma * ops.normalized_laplacian
        elif laplacian == "unnormalized":
            h_raw = gamma * ops.laplacian
        else:
            raise ValueError(f"Unknown laplacian kind: {laplacian!r}")
        if target is not None:
            h_raw = h_raw.copy()
            h_raw[target, target] -= 1.0
        h_mat = np.asarray((1.0 - epsilon) * h_raw, dtype=np.complex128)
    else:
        h_arr = np.asarray(hamiltonian, dtype=np.complex128)
        if h_arr.shape != (n, n):
            raise ValueError(f"hamiltonian must have shape ({n}, {n}), got {h_arr.shape}.")
        if not np.allclose(h_arr, h_arr.conj().T, atol=1e-10):
            raise ValueError("hamiltonian must be Hermitian.")
        h_mat = np.asarray(0.5 * (h_arr + h_arr.conj().T), dtype=np.complex128)

    damping = np.zeros(dim, dtype=np.float64)
    damping[:n] = epsilon * ops.active_mask.astype(np.float64)
    if has_sink and target is not None and sink_rate > 0.0:
        damping[target] += sink_rate

    return QSWModel(
        num_graph_nodes=n,
        dim=dim,
        epsilon=float(epsilon),
        gamma=float(gamma),
        target=target,
        sink_rate=float(sink_rate),
        sink_index=sink_index,
        hamiltonian=h_mat,
        transition_column=ops.transition_column,
        active_mask=ops.active_mask,
        jump_damping_diag=damping,
    )


def qsw_jump_operators(model: QSWModel) -> list[ComplexArray]:
    """Return explicit Lindblad jump operators ``{L_k}`` of shape ``(dim, dim)``."""
    jumps: list[ComplexArray] = []
    n = model.num_graph_nodes
    d = model.dim
    if model.epsilon > 0.0:
        rows, cols = np.nonzero(model.transition_column > 0.0)
        for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
            rate = model.epsilon * float(model.transition_column[row, col])
            op = np.zeros((d, d), dtype=np.complex128)
            op[row, col] = np.sqrt(rate)
            jumps.append(op)
    if model.sink_index is not None and model.sink_rate > 0.0 and model.target is not None:
        op_sink = np.zeros((d, d), dtype=np.complex128)
        op_sink[model.sink_index, model.target] = np.sqrt(model.sink_rate)
        jumps.append(op_sink)
    if not jumps and d > 0:
        _ = n  # no active jumps when epsilon == 0 and sink_rate == 0
    return jumps


def lindblad_superoperator(
    hamiltonian_full: ComplexArray,
    jump_operators: Sequence[ComplexArray],
) -> ComplexArray:
    """Build the explicit ``(d^2, d^2)`` row-major Liouvillian superoperator matrix."""
    d = hamiltonian_full.shape[0]
    ident = np.eye(d, dtype=np.complex128)
    liouvillian = -1j * (np.kron(hamiltonian_full, ident) - np.kron(ident, hamiltonian_full.T))
    for jump in jump_operators:
        j_dag_j = jump.conj().T @ jump
        liouvillian += np.kron(jump, jump.conj())
        liouvillian -= 0.5 * (np.kron(j_dag_j, ident) + np.kron(ident, j_dag_j.T))
    return np.asarray(liouvillian, dtype=np.complex128)


def _prepare_reset_state(
    model: QSWModel,
    reset_rate: float,
    reset_state: ComplexArray | FloatArray | None,
) -> ComplexArray | None:
    if reset_rate < 0.0:
        raise ValueError(f"reset_rate must be non-negative, got {reset_rate}.")
    if reset_rate == 0.0:
        return None
    if reset_state is None:
        raise ValueError("reset_state must be provided when reset_rate > 0.")
    arr = np.asarray(reset_state, dtype=np.complex128)
    n = model.num_graph_nodes
    if arr.shape == (model.dim, model.dim):
        rho_r = arr[:n, :n]
    elif arr.shape == (n, n):
        rho_r = arr
    else:
        raise ValueError(
            f"reset_state must have shape ({n}, {n}) or "
            f"({model.dim}, {model.dim}), got {arr.shape}."
        )
    tr = float(np.real(np.trace(rho_r)))
    if not np.isclose(tr, 1.0, atol=1e-10):
        raise ValueError(f"reset_state graph trace must be 1.0, got {tr}.")
    return np.asarray(0.5 * (rho_r + rho_r.conj().T), dtype=np.complex128)


def build_qsw_superoperator(
    model: QSWModel,
    *,
    reset_rate: float = 0.0,
    reset_state: ComplexArray | FloatArray | None = None,
) -> ComplexArray:
    """Build the explicit ``(dim^2, dim^2)`` Liouvillian for ``model`` (with optional resetting)."""
    n = model.num_graph_nodes
    d = model.dim
    h_full = np.zeros((d, d), dtype=np.complex128)
    h_full[:n, :n] = model.hamiltonian
    jumps = qsw_jump_operators(model)
    liouvillian = lindblad_superoperator(h_full, jumps)

    rho_r_graph = _prepare_reset_state(model, reset_rate, reset_state)
    if rho_r_graph is not None and reset_rate > 0.0:
        rho_r_full = np.zeros((d, d), dtype=np.complex128)
        rho_r_full[:n, :n] = rho_r_graph
        p_graph = np.zeros((d, d), dtype=np.complex128)
        p_graph[np.arange(n), np.arange(n)] = 1.0
        ident = np.eye(d, dtype=np.complex128)
        liouvillian += reset_rate * np.outer(rho_r_full.reshape(-1), p_graph.reshape(-1))
        liouvillian -= 0.5 * reset_rate * (np.kron(p_graph, ident) + np.kron(ident, p_graph.T))
    return liouvillian


def lindblad_rhs_matrix_free(
    model: QSWModel,
    rho: ComplexArray,
    *,
    reset_rate: float = 0.0,
    reset_state: ComplexArray | FloatArray | None = None,
) -> ComplexArray:
    """Evaluate ``L(rho)`` in ``O(dim^2)`` operations without forming a superoperator.

    Algebraically identical to ``build_qsw_superoperator(model, ...) @ rho.reshape(-1)``.
    """
    n = model.num_graph_nodes
    d = model.dim
    if rho.shape != (d, d):
        raise ValueError(f"Expected rho shape ({d}, {d}), got {rho.shape}.")

    h = model.hamiltonian
    drho = np.zeros((d, d), dtype=np.complex128)
    drho[:n, :n] = -1j * (h @ rho[:n, :n] - rho[:n, :n] @ h)
    if d > n:
        drho[:n, n] = -1j * (h @ rho[:n, n])
        drho[n, :n] = 1j * (rho[n, :n] @ h)

    if model.epsilon > 0.0:
        diag_in = np.diag(rho[:n, :n])
        drho[np.arange(n), np.arange(n)] += model.epsilon * (model.transition_column @ diag_in)

    if model.sink_index is not None and model.sink_rate > 0.0 and model.target is not None:
        sink_gain = model.sink_rate * rho[model.target, model.target]
        drho[model.sink_index, model.sink_index] += sink_gain

    damping = model.jump_damping_diag
    rho_r_graph = _prepare_reset_state(model, reset_rate, reset_state)
    if rho_r_graph is not None and reset_rate > 0.0:
        alive_prob = np.trace(rho[:n, :n])
        drho[:n, :n] += reset_rate * alive_prob * rho_r_graph
        damping = damping.copy()
        damping[:n] += reset_rate

    drho -= 0.5 * (damping[:, None] + damping[None, :]) * rho
    return drho


def _package_trajectory(
    model: QSWModel,
    times: FloatArray,
    states: ComplexArray,
) -> LindbladTrajectory:
    n = model.num_graph_nodes
    populations = np.real(np.diagonal(states, axis1=1, axis2=2)[:, :n]).copy()
    if model.sink_index is not None:
        sink_pop = np.real(states[:, model.sink_index, model.sink_index]).copy()
    else:
        sink_pop = np.zeros(len(times), dtype=np.float64)
    survival = np.sum(populations, axis=1)
    purity = np.real(np.einsum("tij,tji->t", states, states))
    trace = np.real(np.trace(states, axis1=1, axis2=2))
    return LindbladTrajectory(
        times=times,
        states=states,
        populations=populations,
        sink_population=sink_pop,
        survival_probability=survival,
        purity=purity,
        trace=trace,
    )


def _prepare_initial_rho(model: QSWModel, initial_rho: ComplexArray | FloatArray) -> ComplexArray:
    arr = np.asarray(initial_rho, dtype=np.complex128)
    n = model.num_graph_nodes
    d = model.dim
    if arr.shape == (d, d):
        rho0 = arr.copy()
    elif arr.shape == (n, n) and d == n + 1:
        rho0 = np.zeros((d, d), dtype=np.complex128)
        rho0[:n, :n] = arr
    else:
        raise ValueError(f"initial_rho must have shape ({d}, {d}), got {arr.shape}.")
    tr = float(np.real(np.trace(rho0)))
    if not np.isclose(tr, 1.0, atol=1e-10):
        raise ValueError(f"initial_rho must have unit trace, got {tr}.")
    return np.asarray(0.5 * (rho0 + rho0.conj().T), dtype=np.complex128)


def evolve_lindblad(
    model: QSWModel,
    initial_rho: ComplexArray | FloatArray,
    times: FloatArray,
    *,
    reset_rate: float = 0.0,
    reset_state: ComplexArray | FloatArray | None = None,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> LindbladTrajectory:
    """Integrate the QSW Lindblad equation using the ``O(dim^2)`` matrix-free RHS."""
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or len(t_arr) < 1:
        raise ValueError("times must be a non-empty 1D array.")
    if np.any(np.diff(t_arr) < 0.0) or t_arr[0] < 0.0:
        raise ValueError("times must be non-negative and non-decreasing.")

    rho0 = _prepare_initial_rho(model, initial_rho)
    rho_r_graph = _prepare_reset_state(model, reset_rate, reset_state)
    d = model.dim

    if len(t_arr) == 1 and t_arr[0] == 0.0:
        return _package_trajectory(model, t_arr, rho0[None, :, :])

    def rhs(_t: float, y: ComplexArray) -> ComplexArray:
        mat = y.reshape((d, d))
        out = lindblad_rhs_matrix_free(
            model,
            mat,
            reset_rate=reset_rate,
            reset_state=rho_r_graph,
        )
        return out.reshape(-1)

    sol = solve_ivp(
        rhs,
        t_span=(0.0, float(t_arr[-1])),
        y0=rho0.reshape(-1),
        t_eval=t_arr,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Lindblad ODE solver failed: {sol.message}")

    states = sol.y.T.reshape((len(t_arr), d, d))
    states = 0.5 * (states + np.swapaxes(states.conj(), 1, 2))
    return _package_trajectory(model, t_arr, states)


def evolve_lindblad_exact(
    model: QSWModel,
    initial_rho: ComplexArray | FloatArray,
    times: FloatArray,
    *,
    reset_rate: float = 0.0,
    reset_state: ComplexArray | FloatArray | None = None,
) -> LindbladTrajectory:
    """Evolve the QSW Lindblad equation using explicit superoperator exponentials."""
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or len(t_arr) < 1:
        raise ValueError("times must be a non-empty 1D array.")
    rho0 = _prepare_initial_rho(model, initial_rho)
    liouvillian = build_qsw_superoperator(
        model,
        reset_rate=reset_rate,
        reset_state=reset_state,
    )
    d = model.dim
    y0 = rho0.reshape(-1)
    states = np.empty((len(t_arr), d, d), dtype=np.complex128)
    for idx, t_val in enumerate(t_arr):
        vec = y0 if t_val == 0.0 else expm(liouvillian * float(t_val)) @ y0
        mat = vec.reshape((d, d))
        states[idx] = 0.5 * (mat + mat.conj().T)
    return _package_trajectory(model, t_arr, states)


def graph_block_superoperator(
    model: QSWModel,
    *,
    reset_rate: float = 0.0,
    reset_state: ComplexArray | FloatArray | None = None,
) -> ComplexArray:
    """Return the ``(N^2, N^2)`` effective superoperator on the unabsorbed graph block."""
    n = model.num_graph_nodes
    ident_n = np.eye(n, dtype=np.complex128)
    h = model.hamiltonian
    liouv = -1j * (np.kron(h, ident_n) - np.kron(ident_n, h.T))

    if model.epsilon > 0.0:
        rows, cols = np.nonzero(model.transition_column > 0.0)
        for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
            rate = model.epsilon * float(model.transition_column[row, col])
            jump = np.zeros((n, n), dtype=np.complex128)
            jump[row, col] = np.sqrt(rate)
            j_dag_j = jump.conj().T @ jump
            liouv += np.kron(jump, jump.conj())
            liouv -= 0.5 * (np.kron(j_dag_j, ident_n) + np.kron(ident_n, j_dag_j.T))

    if model.sink_rate > 0.0 and model.target is not None:
        proj_w = np.zeros((n, n), dtype=np.complex128)
        proj_w[model.target, model.target] = model.sink_rate
        liouv -= 0.5 * (np.kron(proj_w, ident_n) + np.kron(ident_n, proj_w.T))

    rho_r_graph = _prepare_reset_state(model, reset_rate, reset_state)
    if rho_r_graph is not None and reset_rate > 0.0:
        liouv += reset_rate * (
            np.outer(rho_r_graph.reshape(-1), ident_n.reshape(-1))
            - np.eye(n * n, dtype=np.complex128)
        )
    return np.asarray(liouv, dtype=np.complex128)


def exact_laplace_survival(
    model: QSWModel,
    initial_rho_graph: ComplexArray | FloatArray,
    s: float,
) -> float:
    """Compute exact Laplace transform ``S_tilde(s) = int_0^inf e^{-s t} S(t) dt`` for ``s > 0``."""
    if s <= 0.0:
        raise ValueError(f"Laplace variable s must be > 0, got {s}.")
    n = model.num_graph_nodes
    rho0 = np.asarray(initial_rho_graph, dtype=np.complex128)
    if rho0.shape == (model.dim, model.dim):
        rho0 = rho0[:n, :n]
    if rho0.shape != (n, n):
        raise ValueError(f"Expected initial_rho_graph shape ({n}, {n}), got {rho0.shape}.")
    liouv_0 = graph_block_superoperator(model, reset_rate=0.0)
    resolvent = s * np.eye(n * n, dtype=np.complex128) - liouv_0
    sol = np.linalg.solve(resolvent, rho0.reshape(-1)).reshape((n, n))
    return float(np.real(np.trace(sol)))


def exact_mean_hitting_time(
    model: QSWModel,
    initial_rho_graph: ComplexArray | FloatArray,
    *,
    reset_rate: float = 0.0,
    reset_state: ComplexArray | FloatArray | None = None,
) -> float:
    """Compute exact mean hitting time ``E[T] = int_0^inf S(t) dt`` from the superoperator.

    Returns ``np.inf`` when ``initial_rho_graph`` has non-decaying support in a dark
    subspace (so ``lim_{t->inf} S(t) > 0``).
    """
    if model.sink_rate <= 0.0 or model.target is None:
        raise ValueError("exact_mean_hitting_time requires sink_rate > 0 and a target node.")
    n = model.num_graph_nodes
    rho0 = np.asarray(initial_rho_graph, dtype=np.complex128)
    if rho0.shape == (model.dim, model.dim):
        rho0 = rho0[:n, :n]
    if rho0.shape != (n, n):
        raise ValueError(f"Expected initial_rho_graph shape ({n}, {n}), got {rho0.shape}.")

    liouv = graph_block_superoperator(model, reset_rate=reset_rate, reset_state=reset_state)
    rhs = -rho0.reshape(-1)
    sol_vec, _, _, _ = np.linalg.lstsq(liouv, rhs, rcond=1e-11)
    residual = float(np.linalg.norm(liouv @ sol_vec - rhs))
    if residual > 1e-7:
        return float(np.inf)
    sol_mat = sol_vec.reshape((n, n))
    mean_time = float(np.real(np.trace(sol_mat)))
    if mean_time < -1e-9:
        return float(np.inf)
    return max(0.0, mean_time)
