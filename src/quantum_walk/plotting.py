"""Publication-grade Matplotlib visualizations for quantum walk experiments."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "charcoal": "#333333",
    "gray": "#7A7A7A",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "figure.dpi": 300,
        }
    )


def _save_figure(fig: Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return output_path


def plot_classical_vs_quantum_walk(
    output_path: Path,
    *,
    nodes: FloatArray,
    quantum_profile: FloatArray,
    bessel_profile: FloatArray,
    classical_profile: FloatArray,
    snapshot_time: float,
    times: FloatArray,
    quantum_std: FloatArray,
    classical_std: FloatArray,
    quantum_slope: float,
    classical_slope: float,
) -> Path:
    """Render Figure 1: path distribution profile and log-log dispersion scaling."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)

    ax1.plot(
        nodes,
        quantum_profile,
        color=PALETTE["blue"],
        linewidth=1.7,
        label="Quantum CTQW",
    )
    ax1.plot(
        nodes,
        bessel_profile,
        color=PALETTE["sky"],
        linewidth=1.3,
        linestyle="--",
        label=r"Bessel $|J_{|n-n_0|}(2t)|^2$",
    )
    ax1.plot(
        nodes,
        classical_profile,
        color=PALETTE["vermilion"],
        linewidth=1.9,
        label="Classical CTMC",
    )
    ax1.set_title(f"(a) Spatial Probability Profile on $P_{{101}}$ ($t = {snapshot_time:.1f}$)")
    ax1.set_xlabel("Vertex index $n$")
    ax1.set_ylabel("Occupation probability $P_n(t)$")
    y_max = max(float(np.max(quantum_profile)), float(np.max(classical_profile)))
    ax1.set_ylim(0.0, y_max * 1.28)
    ax1.set_xlim(float(nodes[0]), float(nodes[-1]))
    ax1.legend(loc="upper center", ncol=3, frameon=False)

    ax2.loglog(
        times,
        quantum_std,
        color=PALETTE["blue"],
        marker="o",
        markersize=3.8,
        linewidth=1.8,
        label=f"Quantum CTQW (slope = {quantum_slope:.3f})",
    )
    ax2.loglog(
        times,
        classical_std,
        color=PALETTE["vermilion"],
        marker="s",
        markersize=3.8,
        linewidth=1.8,
        label=f"Classical CTMC (slope = {classical_slope:.3f})",
    )
    ref_q = np.sqrt(2.0) * times
    ref_c = np.sqrt(2.0 * times)
    ax2.loglog(
        times,
        ref_q,
        color=PALETTE["charcoal"],
        linestyle="--",
        linewidth=1.1,
        alpha=0.75,
        label=r"Ballistic $\sqrt{2}\,t$",
    )
    ax2.loglog(
        times,
        ref_c,
        color=PALETTE["gray"],
        linestyle="-.",
        linewidth=1.1,
        alpha=0.85,
        label=r"Diffusive $\sqrt{2t}$",
    )
    ax2.set_title(r"(b) Dispersion Scaling $\sigma(t)$ (Ballistic vs. Diffusive)")
    ax2.set_xlabel("Evolution time $t$")
    ax2.set_ylabel(r"Spatial standard deviation $\sigma(t)$")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    return _save_figure(fig, output_path)


def plot_qsw_decoherence_spectrum(
    output_path: Path,
    *,
    epsilons: FloatArray,
    er_hitting_times: FloatArray,
    thesis5_hitting_times: FloatArray,
    er_opt_eps: float,
    er_opt_time: float,
    thesis5_opt_eps: float,
    thesis5_opt_time: float,
    purity_times: FloatArray,
    purity_curves: Sequence[tuple[float, FloatArray]],
    num_nodes_purity: int,
) -> Path:
    """Render Figure 2: ENAQT decoherence minimum and purity relaxation dynamics."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)

    ax1.semilogy(
        epsilons,
        er_hitting_times,
        color=PALETTE["blue"],
        linewidth=2.0,
        label=r"ER(10, 0.5): $0 \to 4$ ($\gamma=2, \kappa=1$)",
    )
    ax1.semilogy(
        epsilons,
        thesis5_hitting_times,
        color=PALETTE["green"],
        linewidth=2.0,
        label=r"Thesis 5-node: $4 \to 0$ ($\gamma=1, \kappa=0.5$)",
    )
    ax1.scatter(
        [er_opt_eps],
        [er_opt_time],
        color=PALETTE["vermilion"],
        marker="*",
        s=120,
        zorder=5,
        label=rf"ER optimum $\varepsilon^*={er_opt_eps:.2f}$ ($\mathbb{{E}}[T]={er_opt_time:.2f}$)",
    )
    ax1.scatter(
        [thesis5_opt_eps],
        [thesis5_opt_time],
        color=PALETTE["amber"],
        marker="*",
        s=120,
        zorder=5,
        label=(
            rf"5-node optimum $\varepsilon^*={thesis5_opt_eps:.2f}$ "
            rf"($\mathbb{{E}}[T]={thesis5_opt_time:.2f}$)"
        ),
    )
    ax1.set_title("(a) Environment-Assisted Quantum Transport (ENAQT)")
    ax1.set_xlabel(r"Decoherence weight $\varepsilon$")
    ax1.set_ylabel(r"Mean hitting time $\mathbb{E}[T(\varepsilon)]$")
    ax1.set_xlim(0.0, 1.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    purity_colors = [
        PALETTE["charcoal"],
        PALETTE["blue"],
        PALETTE["green"],
        PALETTE["amber"],
        PALETTE["vermilion"],
    ]
    for idx, (eps_val, curve) in enumerate(purity_curves):
        color = purity_colors[idx % len(purity_colors)]
        label = (
            r"$\varepsilon = 0.00$ (unitary)"
            if eps_val == 0.0
            else rf"$\varepsilon = {eps_val:.2f}$"
        )
        ax2.plot(purity_times, curve, color=color, linewidth=1.8, label=label)

    inv_n = 1.0 / float(num_nodes_purity)
    ax2.axhline(
        inv_n,
        color=PALETTE["gray"],
        linestyle="--",
        linewidth=1.1,
        label=rf"Maximally mixed $1/N = {inv_n:.2f}$",
    )
    ax2.set_title(r"(b) Purity Dynamics $\mathrm{Tr}(\rho(t)^2)$ on ER(10, 0.5)")
    ax2.set_xlabel("Evolution time $t$")
    ax2.set_ylabel(r"State purity $\mathrm{Tr}(\rho^2)$")
    ax2.set_ylim(0.0, 1.06)
    ax2.set_xlim(float(purity_times[0]), float(purity_times[-1]))
    ax2.legend(loc="center right", frameon=True, framealpha=0.92)

    return _save_figure(fig, output_path)


def plot_stochastic_resetting_optimization(
    output_path: Path,
    *,
    reset_rates: FloatArray,
    mean_times_master: FloatArray,
    mean_times_renewal: FloatArray,
    ode_rates: FloatArray,
    ode_mean_times: FloatArray,
    opt_rate: float,
    opt_mean_time: float,
    adaptive_results: Sequence[tuple[str, FloatArray, FloatArray]],
    reset_cycle_times: FloatArray,
) -> Path:
    """Render Figure 3: Poissonian renewal cure and adaptive-dimension resetting."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)

    ax1.plot(
        reset_rates,
        mean_times_master,
        color=PALETTE["blue"],
        linewidth=2.0,
        label="Lindblad superoperator (exact)",
    )
    step = max(1, len(reset_rates) // 16)
    ax1.scatter(
        reset_rates[::step],
        mean_times_renewal[::step],
        facecolors="none",
        edgecolors=PALETTE["amber"],
        s=48,
        linewidths=1.6,
        zorder=4,
        label="Evans-Majumdar renewal",
    )
    ax1.scatter(
        ode_rates,
        ode_mean_times,
        color=PALETTE["vermilion"],
        marker="x",
        s=45,
        linewidths=1.6,
        zorder=5,
        label="Direct ODE integration",
    )
    ax1.scatter(
        [opt_rate],
        [opt_mean_time],
        color=PALETTE["green"],
        marker="*",
        s=140,
        zorder=6,
        label=rf"Optimum $r^*={opt_rate:.3f}$, $\mathbb{{E}}[T^*]={opt_mean_time:.2f}$",
    )
    ax1.set_title(r"(a) Poissonian Resetting Cures Dark State ($C_4: 1 \to 2$)")
    ax1.set_xlabel("Reset rate $r$")
    ax1.set_ylabel(r"Mean hitting time $\mathbb{E}[T_r]$")
    ax1.set_ylim(0.0, 47.0)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94)

    strat_styles = {
        "fixed": (PALETTE["sky"], "--", "Fixed ($k_i = 5$)"),
        "linear": (PALETTE["amber"], "-.", "Linear ($5 \\to 1$)"),
        "exponential": (PALETTE["green"], "-", "Exponential ($5 \\to 1$)"),
    }
    for t_cycle in reset_cycle_times[:-1]:
        ax2.axvline(float(t_cycle), color=PALETTE["gray"], linestyle=":", linewidth=0.8, alpha=0.4)

    for strat_name, t_arr, target_probs in adaptive_results:
        color, lstyle, label = strat_styles[strat_name]
        ax2.plot(t_arr, target_probs, color=color, linestyle=lstyle, linewidth=1.7, label=label)

    ax2.set_title("(b) Adaptive Variable-Dimensionality Resetting (ER(10, 0.5))")
    ax2.set_xlabel("Evolution time $t$")
    ax2.set_ylabel("Target occupation probability $P_w(t)$")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlim(0.0, float(reset_cycle_times[-1]))
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    return _save_figure(fig, output_path)


def plot_spatial_search_scaling(
    output_path: Path,
    *,
    graph_sizes: FloatArray,
    quantum_peak_times: FloatArray,
    quantum_theory_times: FloatArray,
    classical_hit_times: FloatArray,
    quantum_scaling_slope: float,
    classical_scaling_slope: float,
    mc_samples: NDArray[np.int64],
    exact_pmf: FloatArray,
    exact_mean: float,
    mc_mean: float,
) -> Path:
    """Render Figure 4: K_N spatial search O(sqrt(N)) scaling and 5-node hitting validation."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)

    ax1.loglog(
        graph_sizes,
        quantum_peak_times,
        color=PALETTE["blue"],
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        label=rf"CTQW peak $t^*(N)$ (slope = {quantum_scaling_slope:.3f})",
    )
    ax1.loglog(
        graph_sizes,
        quantum_theory_times,
        color=PALETTE["sky"],
        linestyle="--",
        linewidth=1.4,
        label=r"Theory $\frac{\pi}{2}\sqrt{N}$",
    )
    ax1.loglog(
        graph_sizes,
        classical_hit_times,
        color=PALETTE["vermilion"],
        marker="s",
        markersize=5.0,
        linewidth=1.8,
        label=rf"Classical $\mathbb{{E}}[T]=N-1$ (slope = {classical_scaling_slope:.3f})",
    )
    ax1.set_title(r"(a) Spatial Search Scaling on Complete Graphs $K_N$")
    ax1.set_xlabel("Number of vertices $N$")
    ax1.set_ylabel("Search / hitting time")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    max_k = min(35, len(exact_pmf) - 1)
    bins = np.arange(1, max_k + 2, dtype=np.float64) - 0.5
    ax2.hist(
        mc_samples[mc_samples <= max_k],
        bins=bins,
        density=True,
        color=PALETTE["sky"],
        alpha=0.55,
        edgecolor="white",
        linewidth=0.6,
        label=f"Monte Carlo ($n={len(mc_samples):,}$)",
    )
    ks = np.arange(1, max_k + 1)
    ax2.plot(
        ks,
        exact_pmf[1 : max_k + 1],
        color=PALETTE["blue"],
        marker="o",
        markersize=3.8,
        linewidth=1.5,
        label="Exact Markov PMF",
    )
    ax2.axvline(
        exact_mean,
        color=PALETTE["vermilion"],
        linestyle="-",
        linewidth=2.0,
        label=rf"Exact mean $79/11 = {exact_mean:.4f}$",
    )
    ax2.axvline(
        mc_mean,
        color=PALETTE["charcoal"],
        linestyle=":",
        linewidth=1.8,
        label=rf"MC sample mean $= {mc_mean:.4f}$",
    )
    ax2.set_title(r"(b) Thesis 5-Node Hitting Time ($4 \to 0$)")
    ax2.set_xlabel("Hitting time $T$ (steps)")
    ax2.set_ylabel("Probability mass $P(T = k)$")
    ax2.set_xlim(0.5, float(max_k) + 0.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    return _save_figure(fig, output_path)
