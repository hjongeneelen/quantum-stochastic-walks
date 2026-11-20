"""Invariant tests for QSW Lindblad superoperator and matrix-free solver."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import eigvalsh

from quantum_walk.classical import continuous_time_evolution
from quantum_walk.graphs import cycle_graph, erdos_renyi_graph, thesis_asymmetric_5node
from quantum_walk.lindblad import (
    build_qsw_model,
    build_qsw_superoperator,
    density_matrix_from_ket,
    evolve_lindblad,
    evolve_lindblad_exact,
    exact_mean_hitting_time,
    lindblad_rhs_matrix_free,
)
from quantum_walk.quantum import (
    basis_state,
    ctqw_hamiltonian,
    ctqw_probabilities,
    ctqw_unitary_evolution,
    uniform_superposition,
)


@pytest.mark.parametrize("sink_rate", [0.0, 1.2])
@pytest.mark.parametrize("epsilon", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("reset_rate", [0.0, 0.7])
def test_matrix_free_rhs_equals_explicit_superoperator(
    sink_rate: float,
    epsilon: float,
    reset_rate: float,
) -> None:
    graph = thesis_asymmetric_5node()
    model = build_qsw_model(
        graph,
        epsilon=epsilon,
        gamma=1.0,
        target=0,
        sink_rate=sink_rate,
        include_sink=sink_rate > 0.0,
    )
    rho_reset = density_matrix_from_ket(basis_state(5, 4))
    liouv = build_qsw_superoperator(model, reset_rate=reset_rate, reset_state=rho_reset)

    rng = np.random.default_rng(123)
    d = model.dim
    probe = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rhs_super = (liouv @ probe.reshape(-1)).reshape((d, d))
    rhs_free = lindblad_rhs_matrix_free(
        model,
        probe,
        reset_rate=reset_rate,
        reset_state=rho_reset,
    )
    np.testing.assert_allclose(rhs_free, rhs_super, atol=1e-13, rtol=1e-13)


def test_matrix_free_with_isolated_node_equals_superoperator() -> None:
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)
    model = build_qsw_model(graph, epsilon=0.4, gamma=1.0, target=0, sink_rate=0.5)
    rho_reset = density_matrix_from_ket(basis_state(3, 1))
    liouv = build_qsw_superoperator(model, reset_rate=0.3, reset_state=rho_reset)

    rng = np.random.default_rng(9)
    probe = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rhs_super = (liouv @ probe.reshape(-1)).reshape((4, 4))
    rhs_free = lindblad_rhs_matrix_free(model, probe, reset_rate=0.3, reset_state=rho_reset)
    np.testing.assert_allclose(rhs_free, rhs_super, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("sink_rate", [0.0, 0.8])
@pytest.mark.parametrize("epsilon", [0.0, 0.3, 1.0])
def test_lindblad_cptp_invariants_and_exact_solver_match(
    sink_rate: float,
    epsilon: float,
) -> None:
    graph = erdos_renyi_graph(6, 0.5, seed=42)
    model = build_qsw_model(graph, epsilon=epsilon, gamma=1.0, target=2, sink_rate=sink_rate)
    rho0 = density_matrix_from_ket(uniform_superposition(6), total_dim=model.dim)
    times = np.linspace(0.0, 4.0, 9)

    traj_ode = evolve_lindblad(model, rho0, times, rtol=1e-10, atol=1e-12)
    traj_expm = evolve_lindblad_exact(model, rho0, times)

    np.testing.assert_allclose(traj_ode.states, traj_expm.states, atol=1e-7)
    np.testing.assert_allclose(traj_ode.trace, np.ones(len(times)), atol=1e-9)

    for state in traj_ode.states:
        assert np.max(np.abs(state - state.conj().T)) < 1e-12
        eigs = eigvalsh(state)
        assert float(eigs[0]) >= -1e-9


def test_pure_unitary_and_classical_limits() -> None:
    graph = thesis_asymmetric_5node()
    psi0 = basis_state(5, 4)
    rho0 = density_matrix_from_ket(psi0)
    times = np.linspace(0.0, 5.0, 21)

    # epsilon = 0, no sink -> pure CTQW with unit purity.
    m_unitary = build_qsw_model(graph, epsilon=0.0, gamma=1.0, target=0, laplacian="normalized")
    traj_u = evolve_lindblad(m_unitary, rho0, times, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(traj_u.purity, np.ones(len(times)), atol=1e-8)

    h_u = ctqw_hamiltonian(graph, gamma=1.0, laplacian="normalized")
    h_u[0, 0] -= 1.0
    p_ctqw = ctqw_probabilities(ctqw_unitary_evolution(h_u, psi0, times))
    np.testing.assert_allclose(traj_u.populations, p_ctqw, atol=1e-8)

    # epsilon = 1, no sink -> continuous-time classical Markov walk dp/dt = (T - I)p.
    m_classical = build_qsw_model(graph, epsilon=1.0, gamma=1.0, target=0, laplacian="normalized")
    traj_c = evolve_lindblad(m_classical, rho0, times, rtol=1e-10, atol=1e-12)
    p0 = np.zeros(5, dtype=np.float64)
    p0[4] = 1.0
    p_markov = continuous_time_evolution(graph, p0, times, generator="transition")
    np.testing.assert_allclose(traj_c.populations, p_markov, atol=1e-8)


def test_exact_mean_hitting_time_matches_quadrature_and_detects_dark_state() -> None:
    # Bright finite hitting time.
    g5 = thesis_asymmetric_5node()
    model = build_qsw_model(g5, epsilon=0.2, gamma=1.0, target=0, sink_rate=1.0)
    rho0 = density_matrix_from_ket(basis_state(5, 4))
    et_exact = exact_mean_hitting_time(model, rho0)

    times = np.linspace(0.0, 220.0, 2201)
    traj = evolve_lindblad(model, rho0, times)
    et_quad = float(np.trapezoid(traj.survival_probability, times))
    assert abs(et_exact - et_quad) < 1e-4

    # C_4 starting at node 1 targeting node 2 with epsilon=0 has 50% dark-state overlap.
    c4 = cycle_graph(4)
    m_dark = build_qsw_model(c4, epsilon=0.0, gamma=1.0, target=2, sink_rate=1.0)
    rho_dark = density_matrix_from_ket(basis_state(4, 1))
    assert np.isinf(exact_mean_hitting_time(m_dark, rho_dark))
