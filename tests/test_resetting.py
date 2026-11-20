"""Invariant tests for Poissonian resetting, Evans-Majumdar renewal, and adaptive resetting."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_walk.graphs import cycle_graph, erdos_renyi_graph, path_graph
from quantum_walk.lindblad import (
    build_qsw_model,
    density_matrix_from_ket,
    evolve_lindblad,
    exact_mean_hitting_time,
)
from quantum_walk.quantum import basis_state
from quantum_walk.resetting import (
    evans_majumdar_mean_hitting_time,
    evans_majumdar_mean_hitting_time_exact,
    laplace_transform_on_grid,
    optimize_poisson_reset_rate,
    renewal_survival_curve,
    select_subspace_dimension,
    simulate_adaptive_resetting,
)


def test_evans_majumdar_renewal_matches_master_equation_and_ode() -> None:
    graph = cycle_graph(4)
    model = build_qsw_model(graph, epsilon=0.0, gamma=1.0, target=2, sink_rate=1.0)
    rho0 = density_matrix_from_ket(basis_state(4, 1))
    assert np.isinf(exact_mean_hitting_time(model, rho0))

    times = np.linspace(0.0, 120.0, 4801)
    traj_0 = evolve_lindblad(model, rho0, times, rtol=1e-9, atol=1e-11)

    for rate in (0.15, 0.5, 1.2):
        et_superop = exact_mean_hitting_time(model, rho0, reset_rate=rate, reset_state=rho0)
        et_renewal_exact = evans_majumdar_mean_hitting_time_exact(model, rho0, rate)
        assert et_renewal_exact == pytest.approx(et_superop, rel=1e-12, abs=1e-12)

        # Verify time-domain Volterra renewal curve matches direct Lindblad ODE with resetting.
        sr_volterra = renewal_survival_curve(times, traj_0.survival_probability, rate)
        traj_r = evolve_lindblad(
            model,
            rho0,
            times,
            reset_rate=rate,
            reset_state=rho0,
            rtol=1e-9,
            atol=1e-11,
        )
        np.testing.assert_allclose(sr_volterra, traj_r.survival_probability, atol=1e-3)

        # Verify Laplace quadrature on un-reset curve recovers E[T_r].
        s0_lap_grid = laplace_transform_on_grid(times, traj_0.survival_probability, rate)
        et_lap_grid = evans_majumdar_mean_hitting_time(s0_lap_grid, rate)
        assert abs(et_lap_grid - et_superop) < 1e-2


def test_poisson_reset_rate_optimization_speedup() -> None:
    graph = erdos_renyi_graph(10, 0.5, seed=42)
    model = build_qsw_model(graph, epsilon=0.0, gamma=1.0, target=4, sink_rate=1.0)
    rho0 = density_matrix_from_ket(basis_state(10, 0))
    et_unreset = exact_mean_hitting_time(model, rho0)
    opt_rate, opt_time = optimize_poisson_reset_rate(model, rho0, rate_bounds=(0.05, 5.0))
    assert 0.05 < opt_rate < 5.0
    assert opt_time < et_unreset / 10.0


def test_select_subspace_dimension_strategies_and_edge_cases() -> None:
    assert select_subspace_dimension(0, 1, 5, strategy="linear") == 5
    assert select_subspace_dimension(3, 10, 5, strategy="fixed") == 5

    lin_seq = [
        select_subspace_dimension(i, 10, 5, strategy="linear") for i in range(10)
    ]
    assert lin_seq[0] == 5
    assert lin_seq[-1] == 1
    assert all(lin_seq[i] >= lin_seq[i + 1] for i in range(9))

    exp_seq = [
        select_subspace_dimension(i, 10, 5, strategy="exponential", decay_rate=0.2)
        for i in range(10)
    ]
    assert exp_seq == [5, 4, 3, 3, 2, 2, 2, 1, 1, 1]

    with pytest.raises(ValueError):
        select_subspace_dimension(-1, 5, 3)
    with pytest.raises(ValueError):
        select_subspace_dimension(0, 0, 3)
    with pytest.raises(ValueError):
        select_subspace_dimension(0, 5, 1, min_states=2)


def test_adaptive_resetting_strategies_and_clamping() -> None:
    graph = erdos_renyi_graph(10, 0.5, seed=42)
    res_fixed = simulate_adaptive_resetting(
        graph,
        target=4,
        epsilon=0.1,
        reset_rate=0.6,
        iterations=10,
        max_states=5,
        strategy="fixed",
        steps_per_cycle=50,
    )
    res_exp = simulate_adaptive_resetting(
        graph,
        target=4,
        epsilon=0.1,
        reset_rate=0.6,
        iterations=10,
        max_states=5,
        strategy="exponential",
        steps_per_cycle=50,
    )
    assert np.allclose(np.sum(res_exp.populations, axis=1), 1.0, atol=1e-7)
    assert np.all(res_exp.populations >= -1e-10)
    assert res_exp.mean_target_probability > res_fixed.mean_target_probability
    assert res_exp.final_target_probability > res_fixed.final_target_probability

    # Clamping when max_states exceeds graph size N=3.
    g_small = path_graph(3)
    res_small = simulate_adaptive_resetting(
        g_small,
        target=1,
        iterations=4,
        max_states=10,
        strategy="linear",
        steps_per_cycle=20,
    )
    assert res_small.subspace_sizes[0] == 3
    assert res_small.subspace_sizes[-1] == 1
