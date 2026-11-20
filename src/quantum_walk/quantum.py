"""Pure-state Continuous-Time Quantum Walk (CTQW) and spatial search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh, expm
from scipy.special import jv

from quantum_walk.graphs import build_graph_operators

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
LaplacianKind = Literal["unnormalized", "normalized"]


def basis_state(num_nodes: int, node: int) -> ComplexArray:
    """Return computational basis ket ``|node>`` in ``C^{num_nodes}``."""
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
    if not 0 <= node < num_nodes:
        raise ValueError(f"node must be in [0, {num_nodes - 1}], got {node}.")
    state = np.zeros(num_nodes, dtype=np.complex128)
    state[node] = 1.0 + 0.0j
    return state


def uniform_superposition(num_nodes: int) -> ComplexArray:
    """Return the equal superposition state ``|s> = (1/sqrt(N)) sum_j |j>``."""
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
    return np.full(num_nodes, 1.0 / np.sqrt(num_nodes), dtype=np.complex128)


def subset_superposition(num_nodes: int, nodes: Sequence[int]) -> ComplexArray:
    """Return an equal superposition over the specified subset of ``nodes``."""
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
    unique_nodes = sorted(set(nodes))
    if not unique_nodes:
        raise ValueError("nodes subset must not be empty.")
    state = np.zeros(num_nodes, dtype=np.complex128)
    for node in unique_nodes:
        if not 0 <= node < num_nodes:
            raise ValueError(f"node index {node} out of bounds [0, {num_nodes - 1}].")
        state[node] = 1.0 + 0.0j
    state /= np.linalg.norm(state)
    return state


def optimal_complete_graph_gamma(
    num_nodes: int,
    *,
    laplacian: LaplacianKind = "unnormalized",
) -> float:
    """Return the critical Childs-Goldstone hopping coupling ``gamma_c`` on ``K_N``.

    For unnormalized ``L = N I - J``, ``gamma_c = 1 / N``.
    For normalized ``L_norm = L / (N - 1)``, ``gamma_c = (N - 1) / N``.
    """
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2 for K_N search, got {num_nodes}.")
    if laplacian == "unnormalized":
        return 1.0 / float(num_nodes)
    if laplacian == "normalized":
        return float(num_nodes - 1) / float(num_nodes)
    raise ValueError(f"Unknown laplacian kind: {laplacian!r}")


def ctqw_hamiltonian(
    graph: nx.Graph,
    *,
    gamma: float = 1.0,
    laplacian: LaplacianKind = "unnormalized",
) -> FloatArray:
    """Construct the CTQW Hamiltonian ``H = gamma * L`` or ``gamma * L_norm``."""
    ops = build_graph_operators(graph)
    if laplacian == "unnormalized":
        return np.asarray(gamma * ops.laplacian, dtype=np.float64)
    if laplacian == "normalized":
        return np.asarray(gamma * ops.normalized_laplacian, dtype=np.float64)
    raise ValueError(f"Unknown laplacian kind: {laplacian!r}")


def spatial_search_hamiltonian(
    graph: nx.Graph,
    target: int,
    *,
    gamma: float = 1.0,
    laplacian: LaplacianKind = "unnormalized",
) -> FloatArray:
    """Construct the Childs-Goldstone search Hamiltonian ``H = gamma * L - |w><w|``."""
    h_mat = ctqw_hamiltonian(graph, gamma=gamma, laplacian=laplacian).copy()
    n = h_mat.shape[0]
    if not 0 <= target < n:
        raise ValueError(f"target must be in [0, {n - 1}], got {target}.")
    h_mat[target, target] -= 1.0
    return h_mat


def _validate_hermitian_and_state(
    hamiltonian: FloatArray | ComplexArray,
    initial_state: ComplexArray | FloatArray,
) -> tuple[ComplexArray, ComplexArray]:
    h_arr = np.asarray(hamiltonian, dtype=np.complex128)
    if h_arr.ndim != 2 or h_arr.shape[0] != h_arr.shape[1]:
        raise ValueError(f"hamiltonian must be square, got shape {h_arr.shape}.")
    if not np.allclose(h_arr, h_arr.conj().T, atol=1e-10):
        raise ValueError("hamiltonian must be Hermitian.")
    h_herm = np.asarray(0.5 * (h_arr + h_arr.conj().T), dtype=np.complex128)

    psi0 = np.asarray(initial_state, dtype=np.complex128)
    if psi0.shape != (h_arr.shape[0],):
        raise ValueError(f"initial_state must have shape ({h_arr.shape[0]},), got {psi0.shape}.")
    norm = float(np.linalg.norm(psi0))
    if norm <= 0.0:
        raise ValueError("initial_state must have strictly positive norm.")
    return h_herm, psi0 / norm


def ctqw_unitary_evolution(
    hamiltonian: FloatArray | ComplexArray,
    initial_state: ComplexArray | FloatArray,
    times: FloatArray,
) -> ComplexArray:
    """Evolve ``|psi(t)> = exp(-i H t) |psi(0)>`` via spectral decomposition."""
    h_herm, psi0 = _validate_hermitian_and_state(hamiltonian, initial_state)
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("times must be a 1D array.")

    evals, evecs = eigh(h_herm)
    coeffs = evecs.conj().T @ psi0
    phases = np.exp(-1j * np.outer(t_arr, evals))
    states = (phases * coeffs[None, :]) @ evecs.T
    return np.asarray(states, dtype=np.complex128)


def ctqw_state_at(
    hamiltonian: FloatArray | ComplexArray,
    initial_state: ComplexArray | FloatArray,
    t: float,
) -> ComplexArray:
    """Evolve a single state ``|psi(t)> = expm(-i H t) |psi(0)>`` directly."""
    h_herm, psi0 = _validate_hermitian_and_state(hamiltonian, initial_state)
    unitary = expm(-1j * h_herm * float(t))
    return np.asarray(unitary @ psi0, dtype=np.complex128)


def ctqw_probabilities(states: ComplexArray) -> FloatArray:
    """Compute site occupation probabilities ``|psi_n(t)|^2``."""
    return np.asarray(np.abs(states) ** 2, dtype=np.float64)


def infinite_line_bessel_probabilities(
    num_nodes: int,
    start: int,
    t: float,
) -> FloatArray:
    """Return analytical 1D infinite-chain CTQW probabilities ``|J_{|n-start|}(2t)|^2``."""
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
    if not 0 <= start < num_nodes:
        raise ValueError(f"start must be in [0, {num_nodes - 1}], got {start}.")
    distances = np.abs(np.arange(num_nodes, dtype=np.int64) - start)
    amplitudes = jv(distances, 2.0 * float(t))
    return np.asarray(amplitudes**2, dtype=np.float64)


def spatial_search_complete_graph_peak(
    num_nodes: int,
    *,
    num_points: int = 1000,
    laplacian: LaplacianKind = "unnormalized",
) -> tuple[float, float, float]:
    """Simulate spatial search on ``K_N`` at critical ``gamma_c``.

    Returns ``(numerical_peak_time, peak_probability, theoretical_peak_time)``
    where ``theoretical_peak_time = (pi / 2) * sqrt(N)``.
    """
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}.")
    graph = nx.complete_graph(num_nodes)
    gamma_c = optimal_complete_graph_gamma(num_nodes, laplacian=laplacian)
    h_search = spatial_search_hamiltonian(graph, target=0, gamma=gamma_c, laplacian=laplacian)
    psi0 = uniform_superposition(num_nodes)
    t_theory = 0.5 * np.pi * float(np.sqrt(num_nodes))
    times = np.linspace(0.0, 1.35 * t_theory, num_points, dtype=np.float64)
    states = ctqw_unitary_evolution(h_search, psi0, times)
    p_target = np.abs(states[:, 0]) ** 2
    peak_idx = int(np.argmax(p_target))
    return float(times[peak_idx]), float(p_target[peak_idx]), float(t_theory)


def fit_power_law_exponent(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    """Fit ``y = prefactor * x ** exponent`` via least-squares in log-log space."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1 or len(x_arr) < 2:
        raise ValueError("x and y must be 1D arrays of equal length >= 2.")
    if np.any(x_arr <= 0.0) or np.any(y_arr <= 0.0):
        raise ValueError("x and y must be strictly positive for log-log fitting.")
    slope, intercept = np.polyfit(np.log(x_arr), np.log(y_arr), 1)
    return float(slope), float(np.exp(intercept))
