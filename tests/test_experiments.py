"""End-to-end smoke tests for the reproducible experiments and CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

from quantum_walk.experiments import main, run_all_experiments


def test_run_all_experiments_and_cli_smoke(tmp_path: Path) -> None:
    exit_code = main(["--output-dir", str(tmp_path), "--seed", "42"])
    assert exit_code == 0

    summary_path = tmp_path / "results" / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for key in (
        "experiment_1_classical_vs_quantum",
        "experiment_2_qsw_decoherence",
        "experiment_3_stochastic_resetting",
        "experiment_4_spatial_search_and_5node",
    ):
        assert key in summary

    expected_figures = [
        tmp_path / "figures" / "fig1_classical_vs_quantum_walk.png",
        tmp_path / "figures" / "fig2_qsw_decoherence_spectrum.png",
        tmp_path / "figures" / "fig3_stochastic_resetting_optimization.png",
        tmp_path / "figures" / "fig4_spatial_search_scaling.png",
    ]
    for fig_path in expected_figures:
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 10_000

    # Verify key scientific invariants directly from summary JSON.
    exp1 = summary["experiment_1_classical_vs_quantum"]
    assert 0.98 < exp1["quantum_dispersion_slope"] < 1.02
    assert 0.48 < exp1["classical_dispersion_slope"] < 0.52
    assert exp1["reflecting_walk_node0_visits"] > 0

    exp2 = summary["experiment_2_qsw_decoherence"]
    assert 0.0 < exp2["er10_optimal_epsilon"] < 1.0
    assert exp2["er10_enaqt_speedup_vs_classical"] > 1.2

    exp3 = summary["experiment_3_stochastic_resetting"]
    assert exp3["c4_unreset_hitting_time_is_inf"] is True
    assert exp3["max_renewal_vs_superoperator_diff"] < 1e-11
    assert exp3["max_ode_vs_renewal_diff"] < 1e-2

    exp4 = summary["experiment_4_spatial_search_and_5node"]
    assert 0.48 < exp4["quantum_scaling_slope"] < 0.52
    assert abs(exp4["thesis_5node_exact_mean_hitting_time"] - 79.0 / 11.0) < 1e-7

    # Direct programmatic call also returns identical structure.
    direct = run_all_experiments(output_dir=tmp_path, seed=42)
    assert direct["seed"] == 42
