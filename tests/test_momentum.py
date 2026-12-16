"""Tests for Heavy Ball stability, minimax optimality, NAG Lyapunov contraction, and LRP 3-cycle."""

from __future__ import annotations

import unittest

import numpy as np

from optima_theory.momentum import (
    LRPPiecewiseQuadratic,
    heavy_ball_companion_spectral_radius,
    heavy_ball_is_stable,
    heavy_ball_optimal_params,
    nag_lyapunov_value,
    nag_optimal_params,
    run_heavy_ball,
    run_nag,
    run_restarted_nag,
)


class TestMomentumTheory(unittest.TestCase):
    """Numerical and analytical tests for Paper 1 theorems."""

    def test_schur_cohn_stability_boundary(self) -> None:
        mu, L = 1.0, 25.0
        p = heavy_ball_optimal_params(mu, L)
        self.assertTrue(heavy_ball_is_stable(p.alpha, p.beta, mu, L))
        rho_mu = heavy_ball_companion_spectral_radius(p.alpha, p.beta, mu)
        rho_L = heavy_ball_companion_spectral_radius(p.alpha, p.beta, L)
        self.assertAlmostEqual(rho_mu, p.spectral_radius, places=12)
        self.assertAlmostEqual(rho_L, p.spectral_radius, places=12)

        # Crossing the Schur-Cohn boundary alpha = 2*(1+beta)/L must yield rho > 1 at lambda = L
        beta = 0.5
        alpha_unstable = 2.05 * (1.0 + beta) / L
        self.assertFalse(heavy_ball_is_stable(alpha_unstable, beta, mu, L))
        self.assertGreater(heavy_ball_companion_spectral_radius(alpha_unstable, beta, L), 1.0)

    def test_minimax_spectral_optimality_over_perturbations(self) -> None:
        mu, L = 2.0, 50.0
        opt = heavy_ball_optimal_params(mu, L)
        lams = np.linspace(mu, L, 41)
        opt_max_rho = max(heavy_ball_companion_spectral_radius(opt.alpha, opt.beta, float(l)) for l in lams)
        self.assertAlmostEqual(opt_max_rho, opt.spectral_radius, places=12)

        for da in (-0.02, 0.0, 0.02):
            for db in (-0.05, 0.0, 0.05):
                if da == 0.0 and db == 0.0:
                    continue
                pert_rho = max(
                    heavy_ball_companion_spectral_radius(opt.alpha * (1.0 + da), opt.beta + db, float(l))
                    for l in lams
                )
                self.assertGreaterEqual(pert_rho, opt_max_rho - 1e-12)

    def test_nag_lyapunov_monotone_contraction_nonquadratic(self) -> None:
        # Smooth strongly convex non-quadratic: f(x) = 0.5*||x||^2 + sum log(1 + exp(x_i)) + c^T x
        # Actually use f(x) = 0.5 * x^T A x + 0.5 * sum((sqrt(1 + x_i^2) - 1)) which has exact minimizer x*=0
        # Let A = diag(1, 5, 25), g_phi(t) = t / sqrt(1 + t^2) has derivative (1+t^2)^{-3/2} in (0, 1]
        # So mu >= 1.0, L <= 25.5
        A = np.diag([1.0, 5.0, 25.0])
        mu = 1.0
        L = 25.5

        def f(x: np.ndarray) -> float:
            return 0.5 * float(x @ (A @ x)) + 0.5 * float(np.sum(np.sqrt(1.0 + x * x) - 1.0))

        def grad(x: np.ndarray) -> np.ndarray:
            return A @ x + 0.5 * x / np.sqrt(1.0 + x * x)

        nag_p = nag_optimal_params(mu, L)
        x0 = np.array([2.5, -1.7, 0.9])
        res = run_nag(f, grad, x0, alpha=nag_p.alpha, beta=nag_p.beta, n_iter=60)
        V = []
        for k in range(len(res.xs)):
            x_prev = res.xs[0] if k == 0 else res.xs[k - 1]
            V.append(nag_lyapunov_value(res.f_vals[k], 0.0, res.xs[k], x_prev, np.zeros(3), mu, L))
        for k in range(len(V) - 1):
            self.assertLessEqual(V[k + 1], nag_p.lyapunov_contraction * V[k] + 1e-12)

    def test_restarted_nag_reduces_oscillation(self) -> None:
        A = np.diag([1.0, 100.0])
        mu, L = 1.0, 100.0
        nag_p = nag_optimal_params(mu, L)
        x0 = np.array([5.0, 5.0])
        res_rnag = run_restarted_nag(
            lambda x: 0.5 * float(x @ (A @ x)),
            lambda x: A @ x,
            x0,
            alpha=nag_p.alpha,
            n_iter=80,
        )
        self.assertGreater(res_rnag.restarts, 0)
        self.assertLess(res_rnag.f_vals[-1], 1e-8)

    def test_lrp_exact_3cycle_invariance_and_attractivity(self) -> None:
        lrp = LRPPiecewiseQuadratic()
        hb_p = heavy_ball_optimal_params(lrp.mu, lrp.L)

        # Exact invariance when initialized on the 3-cycle
        c0, c1, c2 = lrp.attracting_3cycle
        res_exact = run_heavy_ball(
            lrp.value,
            lrp.grad,
            np.array([c1]),
            alpha=hb_p.alpha,
            beta=hb_p.beta,
            n_iter=9,
            x_prev0=np.array([c0]),
        )
        self.assertAlmostEqual(float(res_exact.xs[1, 0]), c2, places=12)
        self.assertAlmostEqual(float(res_exact.xs[2, 0]), c0, places=12)
        self.assertAlmostEqual(float(res_exact.xs[3, 0]), c1, places=12)

        # Basin attraction from rest at x0 = 3.3
        res_basin = run_heavy_ball(
            lrp.value,
            lrp.grad,
            np.array([3.3]),
            alpha=hb_p.alpha,
            beta=hb_p.beta,
            n_iter=60,
        )
        last3 = sorted(float(v) for v in res_basin.xs[-3:, 0])
        exact3 = sorted(lrp.attracting_3cycle)
        for a, b in zip(last3, exact3):
            self.assertAlmostEqual(a, b, places=8)


if __name__ == "__main__":
    unittest.main()
