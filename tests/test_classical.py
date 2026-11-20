"""Invariant tests for classical Markov walks and exact hitting times."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from quantum_walk.classical import (
    ContinuousGenerator,
    continuous_time_evolution,
    discrete_time_evolution,
    exact_hitting_time,
    exact_hitting_time_pmf,
    exact_hitting_times,
    simulate_hitting_times,
    simulate_reflecting_walk_1d,
    spatial_moments,
)
from quantum_walk.graphs import complete_graph, path_graph, thesis_asymmetric_5node


def test_thesis_5node_exact_hitting_time_79_over_11() -> None:
    graph = thesis_asymmetric_5node()
    expected = 79.0 / 11.0
    t_discrete = exact_hitting_time(graph, start=4, target=0, mode="discrete")
    t_ctmc_unif = exact_hitting_time(graph, start=4, target=0, mode="continuous_uniform")
    assert t_discrete == pytest.approx(expected, rel=1e-13, abs=1e-13)
    assert t_ctmc_unif == pytest.approx(expected, rel=1e-13, abs=1e-13)

    all_taus = exact_hitting_times(graph, target=0)
    assert all_taus[0] == 0.0
    assert all_taus[4] == pytest.approx(expected, rel=1e-13)
    assert all_taus[1] == pytest.approx(62.0 / 11.0, rel=1e-13)

    # Continuous-time Laplacian generator has rate = degree (tau_lap <= tau_unif).
    t_lap = exact_hitting_time(graph, start=4, target=0, mode="continuous_laplacian")
    assert 0.0 < t_lap < t_discrete


def test_exact_hitting_time_pmf_and_monte_carlo_convergence() -> None:
    graph = thesis_asymmetric_5node()
    pmf = exact_hitting_time_pmf(graph, start=4, target=0, max_steps=400)
    assert pmf[0] == 0.0
    assert pmf[1] == 0.0  # Distance from 4 to 0 is 2.
    assert np.sum(pmf) == pytest.approx(1.0, abs=1e-10)
    expected_mean = float(np.dot(np.arange(len(pmf)), pmf))
    assert expected_mean == pytest.approx(79.0 / 11.0, abs=1e-8)

    samples = simulate_hitting_times(graph, start=4, target=0, num_walks=12_000, seed=42)
    sample_mean = float(np.mean(samples))
    std_err = float(np.std(samples, ddof=1) / np.sqrt(len(samples)))
    assert abs(sample_mean - 79.0 / 11.0) < 4.0 * std_err

    # Self-hitting PMF.
    self_pmf = exact_hitting_time_pmf(graph, start=2, target=2, max_steps=10)
    assert self_pmf[0] == 1.0
    assert np.all(self_pmf[1:] == 0.0)


def test_complete_graph_hitting_time() -> None:
    for n in (3, 5, 10, 20):
        kn = complete_graph(n)
        assert exact_hitting_time(kn, start=1, target=0) == pytest.approx(float(n - 1), rel=1e-12)


def test_reflecting_walk_fixes_node_zero_bug() -> None:
    # Bounce mode (exact path graph reflection: pi_0 = pi_{N-1} = 0.5 * pi_interior).
    res_bounce = simulate_reflecting_walk_1d(
        num_nodes=10,
        start=5,
        num_steps=3_000,
        num_walks=200,
        boundary="bounce",
        seed=42,
    )
    assert res_bounce.counts[0] > 0
    assert res_bounce.counts[-1] > 0
    np.testing.assert_allclose(np.sum(res_bounce.empirical_distribution), 1.0, atol=1e-14)
    assert abs(res_bounce.empirical_distribution[0] - res_bounce.empirical_distribution[-1]) < 0.005
    expected_interior = 1.0 / 9.0
    expected_edge = 0.5 / 9.0
    assert abs(res_bounce.empirical_distribution[0] - expected_edge) < 0.005
    assert abs(res_bounce.empirical_distribution[4] - expected_interior) < 0.005

    # Stay mode (hard walls at -0.5 and N-0.5 -> uniform stationary distribution 1/N).
    res_stay = simulate_reflecting_walk_1d(
        num_nodes=10,
        start=5,
        num_steps=3_000,
        num_walks=200,
        boundary="stay",
        seed=7,
    )
    assert res_stay.counts[0] > 0
    np.testing.assert_allclose(res_stay.empirical_distribution, np.full(10, 0.1), atol=0.008)


def test_markov_evolutions_and_moments() -> None:
    graph = path_graph(11)
    p0 = np.zeros(11, dtype=np.float64)
    p0[5] = 1.0

    traj_d = discrete_time_evolution(graph, p0, steps=10)
    assert traj_d.shape == (11, 11)
    np.testing.assert_allclose(np.sum(traj_d, axis=1), np.ones(11), atol=1e-14)

    times = np.linspace(0.0, 5.0, 21)
    generators: tuple[ContinuousGenerator, ...] = ("laplacian", "transition")
    for gen in generators:
        traj_c = continuous_time_evolution(graph, p0, times, generator=gen)
        assert traj_c.shape == (21, 11)
        assert np.all(traj_c >= 0.0)
        np.testing.assert_allclose(np.sum(traj_c, axis=1), np.ones(21), atol=1e-12)

    mean, std = spatial_moments(traj_c)
    np.testing.assert_allclose(mean, np.full(21, 5.0), atol=1e-12)
    assert std[0] == pytest.approx(0.0, abs=1e-14)
    assert std[-1] > std[1]


def test_disconnected_graph_hitting_time() -> None:
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)
    taus = exact_hitting_times(graph, target=0)
    assert taus[0] == 0.0
    assert taus[1] == pytest.approx(1.0)
    assert np.isinf(taus[2])
