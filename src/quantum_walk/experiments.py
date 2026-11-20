"""Reproducible experiment suite and CLI entrypoint for quantum_walk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantum_walk.classical import (
    continuous_time_evolution,
    exact_hitting_time,
    exact_hitting_time_pmf,
    simulate_hitting_times,
    simulate_reflecting_walk_1d,
    spatial_moments,
)
from quantum_walk.graphs import (
    complete_graph,
    cycle_graph,
    erdos_renyi_graph,
    path_graph,
    thesis_asymmetric_5node,
)
from quantum_walk.lindblad import (
    build_qsw_model,
    density_matrix_from_ket,
    evolve_lindblad,
    exact_mean_hitting_time,
)
from quantum_walk.plotting import (
    plot_classical_vs_quantum_walk,
    plot_qsw_decoherence_spectrum,
    plot_spatial_search_scaling,
    plot_stochastic_resetting_optimization,
)
from quantum_walk.quantum import (
    basis_state,
    ctqw_hamiltonian,
    ctqw_probabilities,
    ctqw_unitary_evolution,
    fit_power_law_exponent,
    infinite_line_bessel_probabilities,
    spatial_search_complete_graph_peak,
    uniform_superposition,
)
from quantum_walk.resetting import (
    AdaptiveStrategy,
    evans_majumdar_mean_hitting_time_exact,
    optimize_poisson_reset_rate,
    simulate_adaptive_resetting,
)

FloatArray = NDArray[np.float64]


def _run_experiment_1(figures_dir: Path, seed: int) -> dict[str, Any]:
    num_nodes = 101
    start = 50
    snapshot_time = 18.0
    times = np.linspace(1.0, snapshot_time, 35, dtype=np.float64)

    graph = path_graph(num_nodes)
    h_mat = ctqw_hamiltonian(graph, gamma=1.0, laplacian="unnormalized")
    psi0 = basis_state(num_nodes, start)
    p0 = np.zeros(num_nodes, dtype=np.float64)
    p0[start] = 1.0

    q_states = ctqw_unitary_evolution(h_mat, psi0, times)
    q_probs = ctqw_probabilities(q_states)
    c_probs = continuous_time_evolution(graph, p0, times, generator="laplacian")

    _, q_std = spatial_moments(q_probs)
    _, c_std = spatial_moments(c_probs)
    q_slope, q_pref = fit_power_law_exponent(times, q_std)
    c_slope, c_pref = fit_power_law_exponent(times, c_std)

    bessel_profile = infinite_line_bessel_probabilities(num_nodes, start, snapshot_time)
    bessel_l1_error = float(np.sum(np.abs(q_probs[-1] - bessel_profile)))

    fig_path = plot_classical_vs_quantum_walk(
        figures_dir / "fig1_classical_vs_quantum_walk.png",
        nodes=np.arange(num_nodes, dtype=np.float64),
        quantum_profile=q_probs[-1],
        bessel_profile=bessel_profile,
        classical_profile=c_probs[-1],
        snapshot_time=snapshot_time,
        times=times,
        quantum_std=q_std,
        classical_std=c_std,
        quantum_slope=q_slope,
        classical_slope=c_slope,
    )

    reflecting = simulate_reflecting_walk_1d(
        num_nodes=100,
        start=50,
        num_steps=2000,
        num_walks=400,
        boundary="bounce",
        seed=seed,
    )

    return {
        "figure": str(fig_path.as_posix()),
        "num_nodes": num_nodes,
        "snapshot_time": snapshot_time,
        "quantum_dispersion_slope": round(q_slope, 6),
        "quantum_dispersion_prefactor": round(q_pref, 6),
        "classical_dispersion_slope": round(c_slope, 6),
        "classical_dispersion_prefactor": round(c_pref, 6),
        "final_quantum_std": round(float(q_std[-1]), 6),
        "final_classical_std": round(float(c_std[-1]), 6),
        "bessel_l1_error": float(f"{bessel_l1_error:.3e}"),
        "reflecting_walk_node0_visits": int(reflecting.counts[0]),
        "reflecting_walk_node99_visits": int(reflecting.counts[-1]),
        "reflecting_walk_node0_prob": round(float(reflecting.empirical_distribution[0]), 6),
        "reflecting_walk_node99_prob": round(float(reflecting.empirical_distribution[-1]), 6),
    }


def _run_experiment_2(figures_dir: Path, seed: int) -> dict[str, Any]:
    epsilons = np.asarray(
        np.round(np.linspace(0.0, 1.0, 41, dtype=np.float64), 4), dtype=np.float64
    )

    g_er = erdos_renyi_graph(10, 0.5, seed=seed)
    rho0_er = density_matrix_from_ket(basis_state(10, 0))
    er_times = np.array(
        [
            exact_mean_hitting_time(
                build_qsw_model(
                    g_er,
                    epsilon=float(eps),
                    gamma=2.0,
                    target=4,
                    laplacian="normalized",
                    sink_rate=1.0,
                ),
                rho0_er,
            )
            for eps in epsilons
        ],
        dtype=np.float64,
    )

    g5 = thesis_asymmetric_5node()
    rho0_5 = density_matrix_from_ket(basis_state(5, 4))
    t5_times = np.array(
        [
            exact_mean_hitting_time(
                build_qsw_model(
                    g5,
                    epsilon=float(eps),
                    gamma=1.0,
                    target=0,
                    laplacian="unnormalized",
                    sink_rate=0.5,
                ),
                rho0_5,
            )
            for eps in epsilons
        ],
        dtype=np.float64,
    )

    er_opt_idx = int(np.argmin(er_times))
    t5_opt_idx = int(np.argmin(t5_times))

    purity_times = np.linspace(0.0, 15.0, 121, dtype=np.float64)
    purity_epsilons = (0.0, 0.05, 0.15, 0.5, 1.0)
    rho0_closed = density_matrix_from_ket(basis_state(10, 0))
    purity_curves: list[tuple[float, FloatArray]] = []
    final_purities: dict[str, float] = {}
    for eps_val in purity_epsilons:
        m_closed = build_qsw_model(
            g_er,
            epsilon=eps_val,
            gamma=1.0,
            target=4,
            laplacian="normalized",
            sink_rate=0.0,
        )
        traj = evolve_lindblad(m_closed, rho0_closed, purity_times)
        purity_curves.append((eps_val, traj.purity))
        final_purities[f"eps_{eps_val:.2f}"] = round(float(traj.purity[-1]), 6)

    fig_path = plot_qsw_decoherence_spectrum(
        figures_dir / "fig2_qsw_decoherence_spectrum.png",
        epsilons=epsilons,
        er_hitting_times=er_times,
        thesis5_hitting_times=t5_times,
        er_opt_eps=float(epsilons[er_opt_idx]),
        er_opt_time=float(er_times[er_opt_idx]),
        thesis5_opt_eps=float(epsilons[t5_opt_idx]),
        thesis5_opt_time=float(t5_times[t5_opt_idx]),
        purity_times=purity_times,
        purity_curves=purity_curves,
        num_nodes_purity=10,
    )

    return {
        "figure": str(fig_path.as_posix()),
        "er10_unitary_mean_hitting_time": round(float(er_times[0]), 6),
        "er10_classical_mean_hitting_time": round(float(er_times[-1]), 6),
        "er10_optimal_epsilon": round(float(epsilons[er_opt_idx]), 4),
        "er10_optimal_mean_hitting_time": round(float(er_times[er_opt_idx]), 6),
        "er10_enaqt_speedup_vs_classical": round(float(er_times[-1] / er_times[er_opt_idx]), 6),
        "er10_enaqt_speedup_vs_unitary": round(float(er_times[0] / er_times[er_opt_idx]), 6),
        "thesis5_unitary_mean_hitting_time": round(float(t5_times[0]), 6),
        "thesis5_classical_mean_hitting_time": round(float(t5_times[-1]), 6),
        "thesis5_optimal_epsilon": round(float(epsilons[t5_opt_idx]), 4),
        "thesis5_optimal_mean_hitting_time": round(float(t5_times[t5_opt_idx]), 6),
        "thesis5_enaqt_speedup_vs_classical": round(float(t5_times[-1] / t5_times[t5_opt_idx]), 6),
        "thesis5_enaqt_speedup_vs_unitary": round(float(t5_times[0] / t5_times[t5_opt_idx]), 6),
        "final_purities_t15": final_purities,
    }


def _run_experiment_3(figures_dir: Path, seed: int) -> dict[str, Any]:
    # Part A: Poissonian resetting curing dark state on C_4 (1 -> 2, eps=0).
    c4 = cycle_graph(4)
    m_c4 = build_qsw_model(c4, epsilon=0.0, gamma=1.0, target=2, sink_rate=1.0)
    rho0_c4 = density_matrix_from_ket(basis_state(4, 1))
    unreset_hitting_time = exact_mean_hitting_time(m_c4, rho0_c4)

    reset_rates = np.linspace(0.06, 2.4, 60, dtype=np.float64)
    master_times = np.array(
        [
            exact_mean_hitting_time(m_c4, rho0_c4, reset_rate=float(r), reset_state=rho0_c4)
            for r in reset_rates
        ],
        dtype=np.float64,
    )
    renewal_times = np.array(
        [evans_majumdar_mean_hitting_time_exact(m_c4, rho0_c4, float(r)) for r in reset_rates],
        dtype=np.float64,
    )
    max_renewal_diff = float(np.max(np.abs(master_times - renewal_times)))

    ode_rates = np.array([0.15, 0.30, 0.48, 0.75, 1.10, 1.50, 2.00], dtype=np.float64)
    ode_grid = np.linspace(0.0, 240.0, 2401, dtype=np.float64)
    ode_mean_times = []
    ode_exact_ref = []
    for rate in ode_rates:
        traj = evolve_lindblad(
            m_c4,
            rho0_c4,
            ode_grid,
            reset_rate=float(rate),
            reset_state=rho0_c4,
            rtol=1e-9,
            atol=1e-11,
        )
        ode_mean_times.append(float(np.trapezoid(traj.survival_probability, ode_grid)))
        ode_exact_ref.append(evans_majumdar_mean_hitting_time_exact(m_c4, rho0_c4, float(rate)))
    ode_mean_arr = np.asarray(ode_mean_times, dtype=np.float64)
    max_ode_diff = float(np.max(np.abs(ode_mean_arr - np.asarray(ode_exact_ref))))

    opt_rate, opt_time = optimize_poisson_reset_rate(m_c4, rho0_c4, rate_bounds=(0.05, 5.0))

    # Part B: Adaptive variable-dimensionality resetting on ER(10, 0.5).
    g_er = erdos_renyi_graph(10, 0.5, seed=seed)
    strategies: tuple[AdaptiveStrategy, ...] = ("fixed", "linear", "exponential")
    adaptive_summary: dict[str, Any] = {}
    adaptive_curves: list[tuple[str, FloatArray, FloatArray]] = []
    cycle_times = np.array([], dtype=np.float64)

    for strat in strategies:
        res = simulate_adaptive_resetting(
            g_er,
            target=4,
            epsilon=0.1,
            reset_rate=0.6,
            gamma=1.0,
            iterations=10,
            max_states=5,
            min_states=1,
            strategy=strat,
            decay_rate=0.2,
            steps_per_cycle=80,
            initial_rho=density_matrix_from_ket(uniform_superposition(10)),
        )
        adaptive_curves.append((strat, res.times, res.target_probabilities))
        cycle_times = res.cycle_end_times
        adaptive_summary[strat] = {
            "subspace_sizes": res.subspace_sizes,
            "final_target_probability": round(res.final_target_probability, 6),
            "peak_target_probability": round(res.peak_target_probability, 6),
            "mean_target_probability": round(res.mean_target_probability, 6),
        }

    fig_path = plot_stochastic_resetting_optimization(
        figures_dir / "fig3_stochastic_resetting_optimization.png",
        reset_rates=reset_rates,
        mean_times_master=master_times,
        mean_times_renewal=renewal_times,
        ode_rates=ode_rates,
        ode_mean_times=ode_mean_arr,
        opt_rate=opt_rate,
        opt_mean_time=opt_time,
        adaptive_results=adaptive_curves,
        reset_cycle_times=cycle_times,
    )

    return {
        "figure": str(fig_path.as_posix()),
        "c4_unreset_hitting_time_is_inf": bool(np.isinf(unreset_hitting_time)),
        "c4_optimal_reset_rate": round(opt_rate, 6),
        "c4_optimal_mean_hitting_time": round(opt_time, 6),
        "max_renewal_vs_superoperator_diff": float(f"{max_renewal_diff:.3e}"),
        "max_ode_vs_renewal_diff": float(f"{max_ode_diff:.3e}"),
        "adaptive_resetting_er10": adaptive_summary,
    }


def _run_experiment_4(figures_dir: Path, seed: int) -> dict[str, Any]:
    graph_sizes = np.array([4, 8, 16, 32, 64, 128, 256], dtype=np.float64)
    q_peak_times: list[float] = []
    q_peak_probs: list[float] = []
    q_theory_times: list[float] = []
    c_hit_times: list[float] = []

    for n_float in graph_sizes:
        n_int = int(n_float)
        t_peak, p_peak, t_theo = spatial_search_complete_graph_peak(
            n_int,
            num_points=2500,
            laplacian="unnormalized",
        )
        q_peak_times.append(t_peak)
        q_peak_probs.append(p_peak)
        q_theory_times.append(t_theo)
        c_hit_times.append(exact_hitting_time(complete_graph(n_int), start=1, target=0))

    q_arr = np.asarray(q_peak_times, dtype=np.float64)
    c_arr = np.asarray(c_hit_times, dtype=np.float64)
    q_slope, q_pref = fit_power_law_exponent(graph_sizes, q_arr)
    c_slope, c_pref = fit_power_law_exponent(graph_sizes, c_arr)

    g5 = thesis_asymmetric_5node()
    exact_mean = exact_hitting_time(g5, start=4, target=0, mode="discrete")
    exact_pmf = exact_hitting_time_pmf(g5, start=4, target=0, max_steps=40)
    mc_samples = simulate_hitting_times(g5, start=4, target=0, num_walks=20_000, seed=seed)
    mc_mean = float(np.mean(mc_samples))
    mc_std_err = float(np.std(mc_samples, ddof=1) / np.sqrt(len(mc_samples)))

    fig_path = plot_spatial_search_scaling(
        figures_dir / "fig4_spatial_search_scaling.png",
        graph_sizes=graph_sizes,
        quantum_peak_times=q_arr,
        quantum_theory_times=np.asarray(q_theory_times, dtype=np.float64),
        classical_hit_times=c_arr,
        quantum_scaling_slope=q_slope,
        classical_scaling_slope=c_slope,
        mc_samples=mc_samples,
        exact_pmf=exact_pmf,
        exact_mean=exact_mean,
        mc_mean=mc_mean,
    )

    return {
        "figure": str(fig_path.as_posix()),
        "complete_graph_sizes": [int(n) for n in graph_sizes],
        "quantum_peak_times": [round(val, 6) for val in q_peak_times],
        "quantum_peak_probabilities": [round(val, 6) for val in q_peak_probs],
        "classical_hitting_times": [round(val, 6) for val in c_hit_times],
        "quantum_scaling_slope": round(q_slope, 6),
        "quantum_scaling_prefactor": round(q_pref, 6),
        "classical_scaling_slope": round(c_slope, 6),
        "classical_scaling_prefactor": round(c_pref, 6),
        "thesis_5node_exact_fraction": "79/11",
        "thesis_5node_exact_mean_hitting_time": round(exact_mean, 8),
        "thesis_5node_mc_walks": len(mc_samples),
        "thesis_5node_mc_sample_mean": round(mc_mean, 6),
        "thesis_5node_mc_std_error": round(mc_std_err, 6),
        "thesis_5node_abs_error": round(abs(mc_mean - exact_mean), 6),
    }


def run_all_experiments(output_dir: Path | None = None, *, seed: int = 42) -> dict[str, Any]:
    """Run all 4 thesis experiment suites, saving figures and ``results/summary.json``."""
    base_dir = Path(".") if output_dir is None else Path(output_dir)
    figures_dir = base_dir / "figures"
    results_dir = base_dir / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "seed": seed,
        "experiment_1_classical_vs_quantum": _run_experiment_1(figures_dir, seed=seed),
        "experiment_2_qsw_decoherence": _run_experiment_2(figures_dir, seed=seed),
        "experiment_3_stochastic_resetting": _run_experiment_3(figures_dir, seed=seed),
        "experiment_4_spatial_search_and_5node": _run_experiment_4(figures_dir, seed=seed),
    }

    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for reproducing all figures and summary metrics."""
    parser = argparse.ArgumentParser(
        prog="quantum-walk",
        description="Run reproducible quantum walk, QSW, and resetting experiments.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Base output directory where figures/ and results/ will be written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for graph generation and Monte Carlo walks.",
    )
    args = parser.parse_args(argv)
    summary = run_all_experiments(output_dir=args.output_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
