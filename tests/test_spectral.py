"""Tests for Chebyshev iteration, CG, SVRG, Forsythe-Straus 2x2 optimality, and Jacobi bounds."""

from __future__ import annotations

import unittest

import numpy as np

from optima_theory.spectral import (
    chebyshev_theoretical_bound,
    jacobi_precondition,
    jacobi_worsening_counterexample,
    run_chebyshev_iteration,
    run_conjugate_gradient,
    run_full_gd,
    run_svrg,
    svrg_theoretical_epoch_factor,
)


class TestSpectralAndVarianceReduction(unittest.TestCase):
    """Numerical and structural tests for Paper 3 theorems."""

    def test_chebyshev_and_cg_respect_minimax_bound(self) -> None:
        rng = np.random.default_rng(42)
        n = 40
        mu, L = 1.0, 200.0
        kappa = L / mu
        eigs = np.geomspace(mu, L, n)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = 0.5 * ((Q * eigs) @ Q.T + ((Q * eigs) @ Q.T).T)
        x_star = rng.standard_normal(n)
        b = A @ x_star
        x0 = np.zeros(n)

        res_cheb = run_chebyshev_iteration(A, b, x0, mu=mu, L=L, n_iter=35, x_star=x_star)
        res_cg = run_conjugate_gradient(A, b, x0, n_iter=35, tol=1e-14, x_star=x_star)

        for k in range(1, 36):
            bound = chebyshev_theoretical_bound(kappa, k)
            self.assertLessEqual(res_cheb.a_errors[k] / res_cheb.a_errors[0], bound + 1e-12)
            if k < len(res_cg.a_errors):
                self.assertLessEqual(res_cg.a_errors[k] / res_cg.a_errors[0], bound + 1e-10)

    def test_cg_finite_termination(self) -> None:
        rng = np.random.default_rng(9)
        n = 12
        M = rng.standard_normal((n, n))
        A = M.T @ M + np.eye(n)
        x_star = rng.standard_normal(n)
        b = A @ x_star
        res_n = run_conjugate_gradient(A, b, np.zeros(n), n_iter=n, tol=1e-15, x_star=x_star)
        self.assertLess(res_n.residual_norms[-1], 1e-6)
        res_np2 = run_conjugate_gradient(A, b, np.zeros(n), n_iter=n + 2, tol=1e-15, x_star=x_star)
        self.assertLess(res_np2.residual_norms[-1], 1e-12)

    def test_svrg_beats_full_gd_and_matches_contraction(self) -> None:
        rng = np.random.default_rng(99)
        n_samples, d_feat = 1000, 25
        cov_eigs = np.geomspace(0.01, 1.0, d_feat)
        U, _ = np.linalg.qr(rng.standard_normal((d_feat, d_feat)))
        X = rng.standard_normal((n_samples, d_feat)) @ (U * np.sqrt(cov_eigs))
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        w_gen = rng.standard_normal(d_feat)
        y = X @ w_gen + 0.05 * rng.standard_normal(n_samples)
        reg = 0.03

        H_full = (X.T @ X) / float(n_samples) + reg * np.eye(d_feat)
        w_star = np.linalg.solve(H_full, (X.T @ y) / float(n_samples))
        f_star = 0.5 * float(np.mean((X @ w_star - y) ** 2)) + 0.5 * reg * float(np.dot(w_star, w_star))
        mu_fs = float(np.min(np.linalg.eigvalsh(H_full)))
        L_max = float(np.max(np.sum(X * X, axis=1)) + reg)
        L_full = float(np.max(np.linalg.eigvalsh(H_full)))

        lr_svrg = 1.0 / (10.0 * L_max)
        m_epoch = 2 * n_samples
        rho = svrg_theoretical_epoch_factor(mu_fs, L_max, lr_svrg, m_epoch)
        self.assertLess(rho, 1.0)

        svrg = run_svrg(X, y, reg, np.zeros(d_feat), lr=lr_svrg, epoch_len=m_epoch, n_epochs=8, seed=7)
        gd_steps = int(svrg.grad_evals[-1] // n_samples)
        gd = run_full_gd(X, y, reg, np.zeros(d_feat), lr=1.0 / L_full, n_steps=gd_steps)
        self.assertLess(svrg.f_vals[-1] - f_star, gd.f_vals[-1] - f_star)

    def test_forsythe_straus_2x2_optimality(self) -> None:
        rng = np.random.default_rng(17)
        for _ in range(50):
            M = rng.standard_normal((2, 2))
            A = M.T @ M + 0.1 * np.eye(2)
            _, _, kA, kB = jacobi_precondition(A)
            self.assertLessEqual(kB, kA + 1e-12)

    def test_jacobi_3x3_worsening_and_van_der_sluis(self) -> None:
        _, _, kA, kB = jacobi_worsening_counterexample()
        self.assertAlmostEqual(kA, 0.5 * (9.0 + np.sqrt(33.0)), places=12)
        self.assertAlmostEqual(kB, 8.0, places=12)
        self.assertGreater(kB, kA)

        # Verify van der Sluis bound: kappa(D^{-1/2} A D^{-1/2}) <= n * min_D kappa(D A D) <= n * kappa(A)
        rng = np.random.default_rng(31)
        for n in (3, 5, 8):
            M = rng.standard_normal((n, n))
            A = M.T @ M + 0.1 * np.eye(n)
            _, _, k_orig, k_jac = jacobi_precondition(A)
            self.assertLessEqual(k_jac, float(n) * k_orig + 1e-10)


if __name__ == "__main__":
    unittest.main()
