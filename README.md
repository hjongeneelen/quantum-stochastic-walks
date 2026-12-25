# Quantum Stochastic Walks: Lindblad Open-System Transport & Resetting

A quantitative Python 3.12 scientific computing package modeling **classical Markov random walks**, **Continuous-Time Quantum Walks (CTQWs)**, **Quantum Stochastic Walks (QSWs)** via the **GKLS / Lindblad master equation**, and **Poissonian & adaptive variable-dimensionality stochastic resetting** on arbitrary graphs.

Originally developed for a bachelor thesis in Applied Mathematics and Applied Physics at TU Delft, this library replaces the original scripts with a QuTiP-free, algebraically exact $O(N^2)$ Lindblad solver, analytical Markov & renewal verifiers, strict static typing, and reproducible experiments.

---

## Mathematical Formulation

### 1. Classical vs. Pure-State Quantum Walks

On an undirected graph $G = (V, E)$ with $|V| = N$, adjacency matrix $A$, degree matrix $D = \operatorname{diag}(d_1, \dots, d_N)$, combinatorial Laplacian $L = D - A$, and symmetric normalized Laplacian $L_{\mathrm{norm}} = I_{\mathrm{act}} - D^{-1/2} A D^{-1/2}$:

- **Classical continuous-time random walk (CTMC)**:
  $$\frac{dp}{dt} = -L p \quad \text{or} \quad \frac{dp}{dt} = (T - I_{\mathrm{act}}) p, \qquad T = A D^{-1},$$
  exhibiting diffusive spatial spreading $\sigma(t) = \sqrt{2t} \propto t^{1/2}$.
- **Classical discrete-time hitting times**: Solving the absorbing Markov system $(I - P_{-w}) \tau = \mathbf{1}$ ($P = D^{-1} A$) yields exact expected first-passage times $\tau_i = \mathbb{E}[T(i \to w)]$. On the thesis 5-node asymmetric graph, $\mathbb{E}[T(4 \to 0)] = 79/11 \approx 7.18181818$.
- **Continuous-time quantum walk (CTQW)**: Unitary evolution under $|\psi(t)\rangle = e^{-i H t} |\psi(0)\rangle$ produces ballistic spreading $\sigma(t) = \sqrt{2}\,t \propto t^1$ with site probabilities $P_n(t) = |J_{|n - n_0|}(2t)|^2$ on an infinite 1D lattice.
- **Childs–Goldstone spatial search**: Under $H = \gamma L - |w\rangle\langle w|$ on the complete graph $K_N$ at critical coupling $\gamma_c = 1/N$ (or $(N-1)/N$ for $L_{\mathrm{norm}}$), the uniform superposition rotates onto target $|w\rangle$ with unit probability in $t^*(N) = \frac{\pi}{2}\sqrt{N} = O(\sqrt{N})$, achieving a quadratic speedup over classical $O(N)$ search.

### 2. Quantum Stochastic Walk (Lindblad Master Equation)

Interpolating coherently and incoherently via $\varepsilon \in [0, 1]$ with target oracle $H_w = -|w\rangle\langle w|$ and optional irreversible trapping sink $L_{\mathrm{sink}} = \sqrt{\kappa}\,|s\rangle\langle w|$:

$$H = (1 - \varepsilon)\bigl(\gamma L_{\mathrm{type}} - |w\rangle\langle w|\bigr), \qquad L_{nm} = \sqrt{\varepsilon \frac{A_{nm}}{d_m}}\,|n\rangle\langle m|,$$

$$\dot{\rho} = -i[H, \rho] + \sum_{n,m} \mathcal{D}[L_{nm}](\rho) + \mathcal{D}[L_{\mathrm{sink}}](\rho).$$

Because all jump operators are rank-1 site transitions, `quantum_walk.lindblad` evaluates the exact Lindbladian in $O(N^2)$ matrix-free operations (`lindblad_rhs_matrix_free`) without building an $N^4$-cost operator list, verified to machine precision ($< 10^{-12}$) against the explicit $(N+1)^2 \times (N+1)^2$ superoperator matrix (`build_qsw_superoperator`).

### 3. Stochastic Resetting & Evans–Majumdar Renewal Theory

- **Continuous-time Poissonian resetting**: At rate $r > 0$, surviving probability mass on the graph subspace $P_{\mathrm{graph}}$ resets to $\rho_r$:
  $$\dot{\rho} = \mathcal{L}_{\mathrm{QSW}}(\rho) + r\left(\operatorname{Tr}(P_{\mathrm{graph}}\rho)\,\rho_r - \frac{1}{2}\{P_{\mathrm{graph}}, \rho\}\right).$$
  The un-reset survival Laplace transform $\tilde{S}_0(r) = \int_0^\infty e^{-rt} S_0(t)\,dt$ determines the exact reset mean hitting time via the **Evans–Majumdar renewal identity**:
  $$\mathbb{E}[T_r] = \frac{\tilde{S}_0(r)}{1 - r\,\tilde{S}_0(r)},$$
  curing unitary dark-state trapping ($\mathbb{E}[T_0] = \infty \implies \mathbb{E}[T_{r^*}] < \infty$).
- **Adaptive variable-dimensionality resetting**: Across periodic intervals $\Delta t = 1/r$, `simulate_adaptive_resetting` projects the walker onto an equal coherent superposition of the top-$k_i$ occupied nodes under `fixed`, `linear`, or `exponential` subspace schedules $k_i \in [k_{\min}, k_{\max}]$.

---

## Verified Quantitative Results

All metrics below are generated reproducibly by `python -m quantum_walk.experiments` (seed `42`) and stored in [`results/summary.json`](results/summary.json).

### Experiment 1 — Classical vs. Quantum Dispersion & Boundary Reflection Fix

| Metric | Value | Notes |
| --- | --- | --- |
| Quantum CTQW dispersion slope ($P_{101}$, $t \in [1, 18]$) | `1.0` | Ballistic $\sigma(t) = 1.414214\,t$ (`final_quantum_std = 25.455844`) |
| Classical CTMC dispersion slope ($P_{101}$, $t \in [1, 18]$) | `0.5` | Diffusive $\sigma(t) = 1.414214\,\sqrt{t}$ (`final_classical_std = 6.0`) |
| Analytical Bessel $\|J_{\|n-n_0\|}(2t)\|^2$ $L^1$ error ($t = 18.0$) | `1.736e-10` | Exact agreement prior to boundary reflection |
| 1D reflecting walk boundary visits (`N=100`, `400` walks $\times$ `2000` steps) | Node `0`: `2322` (`0.002901`) / Node `99`: `2477` (`0.003095`) | Fixes legacy off-by-one node-0 zero-visit bug |

![Classical vs Quantum Walk Dispersion](figures/fig1_classical_vs_quantum_walk.png)

### Experiment 2 — Environment-Assisted Quantum Transport (ENAQT)

| Benchmark | Unitary ($\varepsilon = 0$) | Classical ($\varepsilon = 1$) | Optimal $\varepsilon^*$ | Min $\mathbb{E}[T(\varepsilon^*)]$ | Speedup vs. Classical / Unitary |
| --- | --- | --- | --- | --- | --- |
| `ER(10, 0.5)` ($0 \to 4$, $\gamma = 2$, $\kappa = 1$) | `155.940807` | `40.279661` | `0.15` | `25.914813` | `1.55431x` / `6.017439x` |
| Thesis 5-node ($4 \to 0$, $\gamma = 1$, $\kappa = 0.5$) | `43.278926` | `19.181818` | `0.25` | `14.080411` | `1.362305x` / `3.073698x` |

In the closed `ER(10, 0.5)` QSW at $t = 15.0$, purity $\operatorname{Tr}(\rho^2)$ stays at `1.0` for $\varepsilon = 0.00$ and relaxes to `0.300519` ($\varepsilon = 0.05$), `0.114942` ($\varepsilon = 0.15$), `0.10949` ($\varepsilon = 0.50$), and `0.111114` ($\varepsilon = 1.00$) near the maximally mixed $1/N = 0.10$ limit.

![QSW Decoherence Spectrum and Purity](figures/fig2_qsw_decoherence_spectrum.png)

### Experiment 3 — Poissonian Renewal & Adaptive Dimensionality Resetting

- **Dark-state cure ($C_4: 1 \to 2$, $\varepsilon = 0$, $\kappa = 1$)**: Un-reset hitting time is $\infty$ due to 50% overlap with the dark eigenstate $(|1\rangle - |3\rangle)/\sqrt{2}$. Optimal Poissonian resetting at $r^* = 0.484022$ achieves $\mathbb{E}[T^*] = 17.767051$.
- **Exact theoretical agreement**: Maximum deviation between exact superoperator solves and the Evans–Majumdar renewal formula across $r \in [0.06, 2.4]$ is `6.288e-13`; maximum deviation against direct time-domain Lindblad ODE integration is `0.003907`.
- **Adaptive variable-dimensionality resetting (`ER(10, 0.5)`, target `4`, $\varepsilon = 0.1$, $r = 0.6$, `10` cycles)**:

| Schedule | Subspace Cardinality $k_i$ | Mean $P_w(t)$ | Peak $P_w(t)$ | Final $P_w(t_{\mathrm{end}})$ |
| --- | --- | --- | --- | --- |
| `fixed` | `[5, 5, 5, 5, 5, 5, 5, 5, 5, 5]` | `0.178993` | `0.2` | `0.163221` |
| `linear` | `[5, 5, 5, 4, 4, 3, 3, 2, 2, 1]` | `0.261412` | `0.5` | `0.280905` |
| `exponential` | `[5, 4, 3, 3, 2, 2, 2, 1, 1, 1]` | `0.436957` | `1.0` | `0.615189` |

![Stochastic Resetting Optimization](figures/fig3_stochastic_resetting_optimization.png)

### Experiment 4 — $K_N$ Spatial Search Scaling & Thesis 5-Node Validation

- **Complete graph spatial search ($N \in \{4, 8, 16, 32, 64, 128, 256\}$)**:
  - Quantum CTQW peak time scales as $t^*(N) = 1.570702\,N^{0.5}$ (`quantum_scaling_slope = 0.5`, matching $\pi/2 \approx 1.570796$), attaining `1.0` target probability at every tested $N$.
  - Classical expected hitting time scales as $N - 1$ (`classical_scaling_slope = 1.059329` over finite $N \in [4, 256]$).
- **Thesis 5-node benchmark ($4 \to 0$)**: Exact Markov chain hitting time is `79/11` (`7.18181818`), matched by `20,000` seeded Monte Carlo walks giving sample mean `7.2021` (standard error `0.040437`, absolute error `0.020282`).

![Spatial Search Scaling and 5-Node Validation](figures/fig4_spatial_search_scaling.png)

---

## Architecture

```text
quantum-stochastic-walks/
├── .github/workflows/ci.yml   # Python 3.11/3.12 CI: ruff, mypy, pytest (>=85% cov)
├── figures/                   # Publication-grade 300 DPI PNG outputs
├── results/summary.json       # Machine-readable verified experiment metrics
├── src/quantum_walk/
│   ├── __init__.py            # Public package exports
│   ├── graphs.py              # Thesis 5-node, canonical lattices, L / L_norm / T / P
│   ├── classical.py           # Exact Markov hitting times, CTMC/DTMC, seeded MC walks
│   ├── quantum.py             # Spectral CTQW unitary solver, Bessel formula, K_N search
│   ├── lindblad.py            # Explicit superoperator & O(N^2) matrix-free QSW solver
│   ├── resetting.py           # Poissonian renewal, Volterra solver, adaptive k_i reset
│   ├── plotting.py            # Headless 300 DPI colorblind-safe Matplotlib plotting
│   └── experiments.py         # End-to-end experiment suite & CLI entrypoint
└── tests/                     # Mathematical/physical invariant & CLI test suites
```

---

## Quickstart

### Installation

```bash
python -m pip install -e ".[dev]"
```

### Reproduce All Experiments & Figures

```bash
quantum-walk --output-dir . --seed 42
# or equivalently:
python -m quantum_walk.experiments --output-dir . --seed 42
```

### Verification Commands

```bash
ruff check src tests
mypy src tests
pytest --cov=quantum_walk --cov-report=term-missing --cov-fail-under=85
```

---

## License

MIT License — Copyright (c) 2026 Hugo Jongeneelen. See [LICENSE](LICENSE).
