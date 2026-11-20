"""Invariant tests for pure-state CTQW and spatial search."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_walk.classical import continuous_time_evolution, spatial_moments
from quantum_walk.graphs import complete_graph, cycle_graph, path_graph
from quantum_walk.quantum import (
    basis_state,
    ctqw_hamiltonian,
    ctqw_probabilities,
    ctqw_state_at,
    ctqw_unitary_evolution,
    fit_power_law_exponent,
    infinite_line_bessel_probabilities,
    optimal_complete_graph_gamma,
    spatial_search_complete_graph_peak,
    spatial_search_hamiltonian,
    subset_superposition,
    uniform_superposition,
)


def test_ctqw_unitarity_and_expm_agreement() -> None:
    graph = cycle_graph(7)
    h_mat = ctqw_hamiltonian(graph, gamma=1.0, laplacian="unnormalized")
    psi0 = basis_state(7, 0)
    times = np.linspace(0.0, 6.0, 25)
    states = ctqw_unitary_evolution(h_mat, psi0, times)
    probs = ctqw_probabilities(states)

    norms = np.linalg.norm(states, axis=1)
    np.testing.assert_allclose(norms, np.ones(25), atol=1e-13)
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(25), atol=1e-13)

    psi_end = ctqw_state_at(h_mat, psi0, float(times[-1]))
    np.testing.assert_allclose(states[-1], psi_end, atol=1e-12)


def test_ballistic_vs_diffusive_dispersion_and_bessel_match() -> None:
    n = 61
    center = 30
    graph = path_graph(n)
    h_mat = ctqw_hamiltonian(graph, gamma=1.0, laplacian="unnormalized")
    psi0 = basis_state(n, center)
    p0 = np.zeros(n, dtype=np.float64)
    p0[center] = 1.0

    times = np.linspace(1.0, 10.0, 30)
    q_probs = ctqw_probabilities(ctqw_unitary_evolution(h_mat, psi0, times))
    c_probs = continuous_time_evolution(graph, p0, times, generator="laplacian")

    _, q_std = spatial_moments(q_probs)
    _, c_std = spatial_moments(c_probs)

    q_slope, _ = fit_power_law_exponent(times, q_std)
    c_slope, _ = fit_power_law_exponent(times, c_std)
    assert 0.98 < q_slope < 1.02
    assert 0.48 < c_slope < 0.52

    # Compare t=5.0 against analytical infinite-line Bessel formula |J_n(2t)|^2.
    psi_t5 = ctqw_state_at(h_mat, psi0, 5.0)
    p_num = ctqw_probabilities(psi_t5)
    p_bessel = infinite_line_bessel_probabilities(n, center, 5.0)
    assert float(np.sum(np.abs(p_num - p_bessel))) < 1e-8


@pytest.mark.parametrize("laplacian", ["unnormalized", "normalized"])
def test_spatial_search_complete_graph_sqrt_n_scaling(laplacian: str) -> None:
    ns = np.array([4, 9, 16, 25, 36, 49], dtype=np.float64)
    peak_times = []
    for n_val in ns:
        n = int(n_val)
        t_num, p_peak, t_theo = spatial_search_complete_graph_peak(
            n,
            num_points=1500,
            laplacian=laplacian,  # type: ignore[arg-type]
        )
        assert p_peak > 0.999
        assert abs(t_num - t_theo) < 0.02 * t_theo
        peak_times.append(t_num)

    slope, _ = fit_power_law_exponent(ns, np.asarray(peak_times))
    assert 0.48 < slope < 0.52


def test_state_helpers_and_validation() -> None:
    psi = subset_superposition(5, [1, 3, 1])
    np.testing.assert_allclose(np.abs(psi) ** 2, [0.0, 0.5, 0.0, 0.5, 0.0], atol=1e-14)

    psi_u = uniform_superposition(4)
    np.testing.assert_allclose(np.abs(psi_u) ** 2, np.full(4, 0.25), atol=1e-14)

    g = complete_graph(4)
    h = spatial_search_hamiltonian(g, target=2, gamma=optimal_complete_graph_gamma(4))
    assert h.shape == (4, 4)

    with pytest.raises(ValueError):
        basis_state(4, 5)
    with pytest.raises(ValueError):
        subset_superposition(4, [])
    with pytest.raises(ValueError):
        ctqw_unitary_evolution(
            np.array([[0.0, 1.0], [0.0, 0.0]]),
            np.array([1.0, 0.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValueError):
        fit_power_law_exponent(np.array([-1.0, 2.0]), np.array([1.0, 2.0]))
