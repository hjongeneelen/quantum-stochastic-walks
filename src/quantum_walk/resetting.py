"""Stochastic Poissonian resetting, Evans-Majumdar renewal, and adaptive resetting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np
from scipy.integrate import simpson
from scipy.optimize import minimize_scalar

from quantum_walk.graphs import FloatArray
from quantum_walk.lindblad import (
    ComplexArray,
    LaplacianKind,
    QSWModel,
    build_qsw_model,
    density_matrix_from_ket,
    evolve_lindblad,
    exact_laplace_survival,
    exact_mean_hitting_time,
)
from quantum_walk.quantum import subset_superposition, uniform_superposition

AdaptiveStrategy = Literal["fixed", "linear", "exponential"]


@dataclass(frozen=True, slots=True)
class AdaptiveResetResult:
    """Trajectory and summary statistics of periodic adaptive-dimension resetting."""

    times: FloatArray
    populations: FloatArray
    target_probabilities: FloatArray
    subspace_sizes: list[int]
    selected_nodes: list[list[int]]
    cycle_end_times: FloatArray
    final_target_probability: float
    peak_target_probability: float
    mean_target_probability: float


def laplace_transform_on_grid(
    times: FloatArray,
    values: FloatArray,
    rate: float,
) -> float:
    """Approximate ``int_0^{t_max} e^{-rate * t} values(t) dt`` via Simpson quadrature."""
    if rate <= 0.0:
        raise ValueError(f"rate must be > 0 for Laplace quadrature, got {rate}.")
    t_arr = np.asarray(times, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    if t_arr.shape != v_arr.shape or t_arr.ndim != 1 or len(t_arr) < 2:
        raise ValueError("times and values must be 1D arrays of equal length >= 2.")
    integrand = np.exp(-float(rate) * t_arr) * v_arr
    if len(t_arr) == 2:
        return float(np.trapezoid(integrand, t_arr))
    return float(simpson(integrand, x=t_arr))


def evans_majumdar_mean_hitting_time(s0_laplace: float, reset_rate: float) -> float:
    """Compute Poissonian-reset mean hitting time ``E[T_r] = S_tilde_0(r) / (1 - r S_tilde_0(r))``.

    Returns ``np.inf`` when ``1 - r * S_tilde_0(r) <= 0``.
    """
    if reset_rate <= 0.0:
        raise ValueError(f"reset_rate must be > 0 in renewal formula, got {reset_rate}.")
    denom = 1.0 - float(reset_rate) * float(s0_laplace)
    if denom <= 1e-14:
        return float(np.inf)
    return float(s0_laplace / denom)


def evans_majumdar_mean_hitting_time_exact(
    model: QSWModel,
    reset_rho: ComplexArray | FloatArray,
    reset_rate: float,
) -> float:
    """Evaluate exact Poissonian-reset ``E[T_r]`` using the Evans-Majumdar renewal identity."""
    if reset_rate < 0.0:
        raise ValueError(f"reset_rate must be >= 0, got {reset_rate}.")
    if reset_rate == 0.0:
        return exact_mean_hitting_time(model, reset_rho, reset_rate=0.0)
    s0_lap = exact_laplace_survival(model, reset_rho, s=reset_rate)
    return evans_majumdar_mean_hitting_time(s0_lap, reset_rate)


def renewal_survival_curve(
    times: FloatArray,
    survival_0: FloatArray,
    reset_rate: float,
) -> FloatArray:
    """Solve the Evans-Majumdar Volterra renewal equation for ``S_r(t)`` on uniform ``times``.

    Solves:
        ``S_r(t) = e^{-r t} S_0(t) + int_0^t r e^{-r tau} S_0(tau) S_r(t - tau) d tau``
    via composite trapezoidal quadrature on an evenly spaced grid.
    """
    if reset_rate < 0.0:
        raise ValueError(f"reset_rate must be >= 0, got {reset_rate}.")
    t_arr = np.asarray(times, dtype=np.float64)
    s0_arr = np.asarray(survival_0, dtype=np.float64)
    if t_arr.shape != s0_arr.shape or t_arr.ndim != 1 or len(t_arr) < 2:
        raise ValueError("times and survival_0 must be 1D arrays of equal length >= 2.")
    if reset_rate == 0.0:
        return s0_arr.copy()

    diffs = np.diff(t_arr)
    dt = float(diffs[0])
    if not np.allclose(diffs, dt, rtol=1e-6, atol=1e-10) or dt <= 0.0:
        raise ValueError("times must be strictly increasing and uniformly spaced.")
    if 0.5 * dt * reset_rate >= 1.0:
        raise ValueError("Time step dt is too coarse for stable Volterra trapezoidal quadrature.")

    kernel = reset_rate * np.exp(-reset_rate * t_arr) * s0_arr
    exp_s0 = np.exp(-reset_rate * t_arr) * s0_arr
    sr = np.empty_like(s0_arr)
    sr[0] = s0_arr[0]
    denom = 1.0 - 0.5 * dt * reset_rate * s0_arr[0]

    for k in range(1, len(t_arr)):
        mid_sum = 0.0
        if k > 1:
            mid_sum = float(np.dot(kernel[1:k], sr[k - 1 : 0 : -1]))
        rhs = exp_s0[k] + dt * mid_sum + 0.5 * dt * kernel[k] * sr[0]
        sr[k] = rhs / denom
    return sr


def optimize_poisson_reset_rate(
    model: QSWModel,
    reset_rho: ComplexArray | FloatArray,
    *,
    rate_bounds: tuple[float, float] = (1e-3, 15.0),
) -> tuple[float, float]:
    """Find ``(optimal_rate, min_mean_hitting_time)`` via bounded scalar minimization."""
    low, high = rate_bounds
    if low <= 0.0 or low >= high:
        raise ValueError(f"rate_bounds must satisfy 0 < low < high, got {rate_bounds}.")

    def objective(log_rate: float) -> float:
        rate = float(np.exp(log_rate))
        val = evans_majumdar_mean_hitting_time_exact(model, reset_rho, rate)
        return val if np.isfinite(val) else 1e12

    result = minimize_scalar(
        objective,
        bounds=(float(np.log(low)), float(np.log(high))),
        method="bounded",
    )
    opt_rate = float(np.exp(result.x))
    opt_time = evans_majumdar_mean_hitting_time_exact(model, reset_rho, opt_rate)
    return opt_rate, opt_time


def select_subspace_dimension(
    iteration: int,
    total_iterations: int,
    max_states: int,
    *,
    strategy: AdaptiveStrategy = "exponential",
    decay_rate: float = 0.2,
    min_states: int = 1,
) -> int:
    """Compute reset support cardinality ``k_i`` for cycle ``iteration``."""
    if iteration < 0:
        raise ValueError(f"iteration must be >= 0, got {iteration}.")
    if total_iterations < 1:
        raise ValueError(f"total_iterations must be >= 1, got {total_iterations}.")
    if min_states < 1:
        raise ValueError(f"min_states must be >= 1, got {min_states}.")
    if max_states < min_states:
        raise ValueError(f"max_states ({max_states}) must be >= min_states ({min_states}).")
    if decay_rate < 0.0:
        raise ValueError(f"decay_rate must be >= 0, got {decay_rate}.")

    if strategy == "fixed":
        return max_states
    if strategy == "linear":
        if total_iterations == 1:
            return max_states
        clamped_iter = min(iteration, total_iterations - 1)
        val = max_states - clamped_iter * (max_states - min_states) // (total_iterations - 1)
        return max(min_states, val)
    if strategy == "exponential":
        val = int(min_states + (max_states - min_states) * np.exp(-decay_rate * float(iteration)))
        return max(min_states, val)
    raise ValueError(f"Unknown adaptive resetting strategy: {strategy!r}")


def simulate_adaptive_resetting(
    graph: nx.Graph,
    target: int,
    *,
    epsilon: float = 0.1,
    reset_rate: float = 0.6,
    gamma: float = 1.0,
    iterations: int = 10,
    max_states: int = 5,
    min_states: int = 1,
    strategy: AdaptiveStrategy = "exponential",
    decay_rate: float = 0.2,
    steps_per_cycle: int = 100,
    initial_rho: ComplexArray | FloatArray | None = None,
    laplacian: LaplacianKind = "normalized",
) -> AdaptiveResetResult:
    """Simulate periodic adaptive variable-dimensionality resetting on ``graph``.

    At the end of each evolution interval ``Delta t = 1 / reset_rate``, the top
    ``k_i`` nodes by occupation probability are selected according to ``strategy``
    and re-injected as an equal coherent superposition ``|psi_top><psi_top|``.
    """
    n = graph.number_of_nodes()
    if not 0 <= target < n:
        raise ValueError(f"target must be in [0, {n - 1}], got {target}.")
    if reset_rate <= 0.0:
        raise ValueError(f"reset_rate must be > 0, got {reset_rate}.")
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")
    if steps_per_cycle < 2:
        raise ValueError(f"steps_per_cycle must be >= 2, got {steps_per_cycle}.")

    eff_min = min(min_states, n)
    eff_max = min(max_states, n)
    if eff_min < 1:
        raise ValueError(f"min_states must be >= 1, got {min_states}.")
    if eff_max < eff_min:
        raise ValueError(f"max_states ({max_states}) must be >= min_states ({min_states}).")

    model = build_qsw_model(
        graph,
        epsilon=epsilon,
        gamma=gamma,
        target=target,
        laplacian=laplacian,
        sink_rate=0.0,
    )
    if initial_rho is None:
        rho_curr = density_matrix_from_ket(uniform_superposition(n))
    else:
        rho_curr = np.asarray(initial_rho, dtype=np.complex128).copy()

    cycle_dt = 1.0 / float(reset_rate)
    local_times = np.linspace(0.0, cycle_dt, steps_per_cycle + 1, dtype=np.float64)

    all_times: list[FloatArray] = []
    all_pops: list[FloatArray] = []
    subspace_sizes: list[int] = []
    selected_nodes: list[list[int]] = []
    cycle_end_times: list[float] = []

    for cycle in range(iterations):
        traj = evolve_lindblad(model, rho_curr, local_times)
        t_offset = float(cycle) * cycle_dt
        if cycle < iterations - 1:
            all_times.append(t_offset + local_times[:-1])
            all_pops.append(traj.populations[:-1])
        else:
            all_times.append(t_offset + local_times)
            all_pops.append(traj.populations)

        end_probs = traj.populations[-1]
        k_i = select_subspace_dimension(
            cycle,
            iterations,
            eff_max,
            strategy=strategy,
            decay_rate=decay_rate,
            min_states=eff_min,
        )
        top_nodes: list[int] = [int(idx) for idx in np.argsort(end_probs, kind="stable")[-k_i:]]
        top_nodes_sorted = sorted(top_nodes)
        subspace_sizes.append(k_i)
        selected_nodes.append(top_nodes_sorted)
        cycle_end_times.append(t_offset + cycle_dt)

        reset_ket = subset_superposition(n, top_nodes_sorted)
        rho_curr = density_matrix_from_ket(reset_ket)

    times_concat = np.concatenate(all_times)
    pops_concat = np.vstack(all_pops)
    target_probs = pops_concat[:, target]

    return AdaptiveResetResult(
        times=times_concat,
        populations=pops_concat,
        target_probabilities=target_probs,
        subspace_sizes=subspace_sizes,
        selected_nodes=selected_nodes,
        cycle_end_times=np.asarray(cycle_end_times, dtype=np.float64),
        final_target_probability=float(target_probs[-1]),
        peak_target_probability=float(np.max(target_probs)),
        mean_target_probability=float(
            np.trapezoid(target_probs, times_concat) / float(times_concat[-1])
        ),
    )
