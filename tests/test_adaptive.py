"""Tests for Polyak step size, AdaGrad-Norm, simplex projection, and Entropic Mirror Descent."""

from __future__ import annotations

import unittest

import numpy as np

from optima_theory.adaptive import (
    project_simplex,
    run_adagrad_norm,
    run_entropic_mirror_descent,
    run_fista_lasso,
    run_polyak_step,
    run_projected_gd_simplex,
)


class TestAdaptiveAndMirror(unittest.TestCase):
    """Numerical and theoretical tests for Paper 2 theorems."""

    def test_polyak_step_contraction_without_knowing_L(self) -> None:
        A = np.diag(np.geomspace(1.0, 40.0, 25))
        mu, L = 1.0, 40.0
        x0 = np.ones(25) / np.sqrt(25)
        res = run_polyak_step(
            lambda x: 0.5 * float(x @ (A @ x)),
            lambda x: A @ x,
            x0,
            f_star=0.0,
            n_iter=80,
        )
        d2 = np.sum(res.xs**2, axis=1)
        for k in range(len(d2) - 1):
            self.assertLessEqual(d2[k + 1], (1.0 - mu / L) * d2[k] + 1e-13)
        self.assertLess(d2[-1], 1e-7)

    def test_adagrad_norm_scale_invariance_and_bound(self) -> None:
        B = np.diag([1.0, 2.0, 4.0, 8.0])
        x0 = np.array([1.0, -1.0, 0.5, -0.5])
        gaps = []
        for scale in (0.1, 1.0, 10.0):
            res = run_adagrad_norm(
                lambda x, s=scale: s * 0.5 * float(x @ (B @ x)),
                lambda x, s=scale: s * (B @ x),
                x0,
                lr=1.5,
                b0=1e-4,
                n_iter=200,
            )
            gaps.append(res.f_vals[-1] / scale)
            # Check telescoping bound: sum ||g_t||^2 / b_t <= 2 * b_T
            b_sq = 1e-8 + np.cumsum(res.grad_norms[:-1] ** 2)
            lhs = float(np.sum((res.grad_norms[:-1] ** 2) / np.sqrt(b_sq)))
            rhs = 2.0 * float(np.sqrt(b_sq[-1]))
            self.assertLessEqual(lhs, rhs + 1e-12)
        for g in gaps:
            self.assertLess(g, 1e-12)

    def test_simplex_projection_kkt(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(20):
            v = rng.standard_normal(50) * 3.0
            p = project_simplex(v)
            self.assertAlmostEqual(float(np.sum(p)), 1.0, places=12)
            self.assertTrue(np.all(p >= -1e-15))
            # KKT optimality: (p - v)_i is constant on p_i > 0 and >= that constant on p_i == 0
            pos = p > 1e-12
            lambdas = (p - v)[pos]
            self.assertLess(float(np.max(lambdas) - np.min(lambdas)), 1e-11)
            if np.any(~pos):
                self.assertGreaterEqual(float(np.min((p - v)[~pos])), float(np.mean(lambdas)) - 1e-11)

    def test_entropic_mirror_beats_pgd_in_high_dimension(self) -> None:
        rng = np.random.default_rng(123)
        d = 1000
        A_hp = rng.uniform(-1.0, 1.0, size=(12, d))
        b_hp = rng.uniform(-0.1, 0.1, size=12)
        tau = 15.0

        def f(x: np.ndarray) -> float:
            z = tau * (A_hp @ x + b_hp)
            m = float(np.max(z))
            return float((m + np.log(np.sum(np.exp(z - m)))) / tau)

        def g(x: np.ndarray) -> np.ndarray:
            z = tau * (A_hp @ x + b_hp)
            m = float(np.max(z))
            w = np.exp(z - m)
            w /= np.sum(w)
            return A_hp.T @ w

        x0 = np.ones(d) / float(d)
        n_iter = 250
        res_emd = run_entropic_mirror_descent(f, g, x0, lr=np.sqrt(2.0 * np.log(d) / n_iter), n_iter=n_iter)
        res_pgd = run_projected_gd_simplex(f, g, x0, lr=np.sqrt(2.0 / (d * n_iter)), n_iter=n_iter)
        self.assertLess(res_emd.f_vals[-1], res_pgd.f_vals[-1])

    def test_fista_beats_ista(self) -> None:
        rng = np.random.default_rng(5)
        A = rng.standard_normal((30, 60))
        b = rng.standard_normal(30)
        x0 = np.zeros(60)
        res_ista = run_fista_lasso(A, b, lam=0.5, x0=x0, n_iter=80, accelerated=False)
        res_fista = run_fista_lasso(A, b, lam=0.5, x0=x0, n_iter=80, accelerated=True)
        self.assertLess(res_fista.f_vals[-1], res_ista.f_vals[-1])


if __name__ == "__main__":
    unittest.main()
