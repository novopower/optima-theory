# Optima Lab · optima-theory

**Watch optimization algorithms think, compete, and fail.**

[Open the lab after Pages deployment](https://novopower.github.io/optima-theory/) · [中文](README_ZH.md) · [Build offline](lab/README.md) · [Python library](#python-library)

![Five optimizers start at the same point on Himmelblau's surface](lab/demo.gif)

**One start, three valleys.** At iteration 32, compare Gradient Descent, Heavy Ball and Nesterov on Himmelblau. Switch to 2D to see where they went, then rewind and change momentum. Adam and AdaGrad use the same step size here for exploration, not a tuned performance comparison.

**Can a strongly convex function trap momentum?** Choose Failure cases → Heavy Ball · Period 3. Starting at 3.3 with α = 1/9 and β = 4/9, the last three positions at step 60 are approximately −1.80245, 2.11592 and 0.64653. Step forward three times. Compare the result with the [original regression test](tests/test_momentum.py).

Runs locally in your browser. No login or API key. Drag to orbit, scroll or pinch to zoom. Share a URL online, or pass the offline HTML and experiment code together. The theory panel includes a runnable NumPy example. [Report a reproducible case](https://github.com/novopower/optima-theory/issues).

## Python library

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Verification Tests](https://img.shields.io/badge/Verification%20Tests-26%2F26%20Passing-brightgreen.svg)](#verification--reproducibility)
[![SymPy Certificates](https://img.shields.io/badge/SymPy%20Proofs-7%2F7%20Certified-blueviolet.svg)](src/optima_theory/symbolic_proofs.py)
[![Papers](https://img.shields.io/badge/Papers-3%20AMS%20PDFs-orange.svg)](papers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A self-contained mathematical research repository combining **3 complete AMS-style papers** (`.tex` + `.pdf`), **7 SymPy machine-checked algebraic proof certificates**, **reusable Python optimization solvers (`src/optima_theory/`)**, and **6 reproducible benchmark figures**.

---

## Three Mathematical Papers (`papers/`)

| Paper | Title & Focus | Files |
| :--- | :--- | :--- |
| **Paper 1** | *Exact Minimax Spectral Analysis of Polyak Heavy Ball, Lyapunov Contraction of Nesterov Acceleration, and Constructive Non-Quadratic Limit Cycles* | [`paper1_momentum_stability.pdf`](papers/paper1_momentum_stability.pdf) · [`tex`](papers/paper1_momentum_stability.tex) |
| **Paper 2** | *Parameter-Free and Geometry-Adapted First-Order Methods: Exact Convergence Bounds for Polyak Step Size, AdaGrad-Norm, and Entropic Mirror Descent* | [`paper2_adaptive_mirror_bounds.pdf`](papers/paper2_adaptive_mirror_bounds.pdf) · [`tex`](papers/paper2_adaptive_mirror_bounds.tex) |
| **Paper 3** | *Spectral Polynomial Acceleration, Variance-Reduced Finite-Sum Optimization, and Sharp Bounds for Diagonal Preconditioning* | [`paper3_spectral_chebyshev_svrg.pdf`](papers/paper3_spectral_chebyshev_svrg.pdf) · [`tex`](papers/paper3_spectral_chebyshev_svrg.tex) |

*Note on scholarship:* Each manuscript is an expository synthesis, formal SymPy algebraic verification, and computational-benchmark study building on classical and modern results by Polyak (1964, 1969), Nesterov (1983), Lessard–Recht–Packard (2016), Bansal–Gupta (2019), Duchi–Hazan–Singer (2011), Ward–Wu–Bottou (2019), Nemirovski–Yudin (1983), Hestenes–Stiefel (1952), Johnson–Zhang (2013), Forsythe–Straus (1955), and van der Sluis (1969).

---

## Verified Theorems & SymPy Certificates

| Theorem | Core Mathematical Result | SymPy Certificate & Test |
| :--- | :--- | :--- |
| **Theorem 1.1** | Sharp Schur–Cohn stability (`-1 < β < 1`, `0 < α < 2(1+β)/L`) and minimax spectral radius `ρ* = (√κ - 1)/(√κ + 1)` for Heavy Ball on quadratics. | `verify_heavy_ball_minimax` (`disc_at_mu = 0`, `disc_at_L = 0`) · `test_momentum.py` |
| **Theorem 1.2** | Global Lyapunov contraction `V_{k+1} ≤ (1 - 1/√κ) V_k` for NAG across all non-quadratic `L`-smooth, `μ`-strongly convex functions. | `verify_nag_lyapunov` (`z_consistency_diff = 0`) · `test_momentum.py` |
| **Theorem 1.3** | Exact rational 3-cycles on the LRP (`μ=1, L=25`) piecewise-quadratic: attracting `{792/1225, -2208/1225, 2592/1225}` (eigenvalue `-8/27`) and saddle `{792/1367, -2208/1367, 2592/1367}` (`ρ ≈ 2.9330`). | `verify_lrp_3cycles` · `test_momentum.py` |
| **Theorem 2.1** | Parameter-free Polyak step size achieves `(1 - 3μ/(4L))` contraction on general `F_{μ,L}` and `(1 - μ/L)` on quadratics without knowing `L` or `μ`. | `verify_polyak_contraction_identity` · `test_adaptive.py` |
| **Theorem 2.2** | Sharp AdaGrad-Norm telescoping bound `∑ ||g_t||² / b_t ≤ 2(b_T - b_0)` yielding scale-invariant `O(1/√T)` convergence. | `verify_adagrad_telescoping_step` (slack `b² ≥ 0`) · `test_adaptive.py` |
| **Theorem 2.3** | Entropic Mirror Descent on `Δ^{d-1}` achieves `O(√(ln d / T))` vs. Euclidean PGD's `O(√(d / T))` under `ℓ_∞`-bounded gradients. | `test_entropic_mirror_beats_pgd_in_high_dimension` |
| **Theorem 3.1** | Minimax Chebyshev polynomial & CG bound `||x_k - x*||_A / ||x_0 - x*||_A ≤ 1 / T_k((κ+1)/(κ-1))`. | `verify_chebyshev_recurrence` (deg 0–6) · `test_spectral.py` |
| **Theorem 3.2** | SVRG epoch contraction `ρ_SVRG < 1` and `O((n + L_max/μ) log(1/ε))` gradient complexity. | `test_svrg_beats_full_gd_and_matches_contraction` |
| **Theorem 3.3** | Forsythe–Straus `2×2` Jacobi optimality (`(a-b)² ≥ 0`), van der Sluis `n`-factor bound, and exact `3×3` worsening counterexample (`κ(A) = (9+√33)/2 ≈ 7.3723 < 8 = κ(B)`). | `verify_jacobi_2x2_optimality_and_3x3_counterexample` · `test_spectral.py` |

---

## Reproducible Benchmarks (`figures/`)

### Paper 1: Momentum Stability & Non-Quadratic Limit Cycles
- **Quadratic Minimax (`κ=100, d=50`, 100 steps)**: Heavy Ball reaches `1.21e-13` objective gap vs. NAG `2.56e-10`, Restarted NAG `2.13e-08` (2 restarts), and optimal GD `1.80e-02`.
- **LRP Piecewise-Quadratic (`μ=1, L=25`)**: Initialized from rest at `x_0 = 3.3`, Heavy Ball locks onto the exact attracting rational 3-cycle within `1.82e-09` at `k=60`, while NAG converges monotonically with max Lyapunov ratio `0.4758 ≤ 0.8000`.

![Momentum Stability Region](figures/fig1_momentum_stability_region.png)
![Heavy Ball Limit Cycle vs NAG Lyapunov](figures/fig2_heavy_ball_limit_cycle.png)

### Paper 2: Parameter-Free Adaptive Steps & Mirror Geometry
- **Polyak Step Size (`κ=50`, 120 steps)**: Without knowing `L`, Polyak reaches `||x - x*||² = 1.42e-11` vs. tuned GD (`α = 1/L`) `6.65e-04`.
- **AdaGrad-Norm Scale Invariance**: Across `100×` gradient rescaling (`c ∈ {0.1, 1.0, 10.0}`), AdaGrad-Norm attains identical normalized suboptimality (`9.70e-41`) while fixed-step GD diverges at `c = 10.0`.
- **Probability Simplex (`T=300`)**: On `f(x) = |x_0 - 0.7| + |x_1 - 0.3| + ∑_{i≥2} x_i`, Entropic Mirror Descent achieves `0.1582` vs. PGD `0.3746` at `d=1000` (`2.37×` lower), and `0.1399` vs. `0.8398` at `d=5000` (`6.00×` lower).

![Polyak and AdaGrad-Norm](figures/fig3_polyak_adagrad_convergence.png)
![Mirror Descent vs Euclidean PGD](figures/fig4_mirror_vs_euclidean_simplex.png)

### Paper 3: Spectral Acceleration, SVRG & Diagonal Preconditioning
- **Chebyshev & CG (`κ=400, n=80, k=60`)**: Chebyshev reaches `3.52e-03` relative `A`-norm error (strictly below the `4.93e-03` minimax bound) and CG reaches `9.19e-05`, compared to `0.1664` for GD.
- **Finite-Sum Ridge Regression (`n=1200, d=30, ρ_SVRG=0.451`)**: SVRG reaches `0.0` suboptimality in 10 epochs, outperforming Full GD (`2.58e-12`) and constant-step SGD (`2.44e-03`).
- **Jacobi Scaling**: Reduces `κ` from `1.12e+06` to `3.997` (`2.80e+05×`) on a poorly scaled `50×50` SPD system (halving CG steps `60 → 30`), while our explicit `3×3` counterexample demonstrates strict worsening `κ(B)/κ(A) = 8 / 7.3723 = 1.0851`.

![Chebyshev CG and SVRG](figures/fig5_chebyshev_cg_svrg.png)
![Jacobi Preconditioning Bounds](figures/fig6_jacobi_preconditioning_bounds.png)

---

## Quickstart & Usage

```python
import numpy as np
from optima_theory import (
    heavy_ball_optimal_params,
    LRPPiecewiseQuadratic,
    run_heavy_ball,
    run_nag,
    run_all_symbolic_verifications,
)

# 1. Run all 7 SymPy symbolic proof certificates
report = run_all_symbolic_verifications()
print("All symbolic proofs passed:", report["all_passed"])

# 2. Reproduce the Heavy Ball 3-cycle vs NAG convergence on LRP
lrp = LRPPiecewiseQuadratic()
hb_p = heavy_ball_optimal_params(lrp.mu, lrp.L)
traj_hb = run_heavy_ball(lrp.value, lrp.grad, np.array([3.3]), hb_p.alpha, hb_p.beta, n_iter=60)
print("Last 3 Heavy Ball iterates:", np.round(traj_hb.xs[-3:, 0], 6))
```

## Verification & Reproducibility

```bash
git clone https://github.com/novopower/optima-theory.git
cd optima-theory
pip install -e ".[dev]"

# Run all 26 unit & symbolic verification tests
PYTHONPATH=src python -m unittest discover -s tests -v
# Or with pytest:
pytest -v

# Reproduce all 6 figures and figures/benchmark_summary.json
PYTHONPATH=src python experiments/run_all_benchmarks.py

# Recompile all 3 PDF papers from benchmark_summary.json
PYTHONPATH=src python papers/build_papers.py
```

## License

MIT License — see [LICENSE](LICENSE).
