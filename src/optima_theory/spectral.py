"""Spectral polynomial acceleration (Chebyshev, CG), SVRG variance reduction, and Jacobi bounds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

Array = np.ndarray


@dataclass
class LinearSolverResult:
    """Result container for SPD linear system solvers."""

    x_final: Array
    xs: Array
    a_errors: Array
    residual_norms: Array


@dataclass
class FiniteSumResult:
    """Result container for finite-sum ridge regression solvers."""

    x_final: Array
    f_vals: Array
    grad_evals: Array


def chebyshev_theoretical_bound(kappa: float, k: int) -> float:
    """Return the exact minimax Chebyshev residual factor 1 / T_k((kappa+1)/(kappa-1))."""
    if kappa < 1.0:
        raise ValueError(f"Condition number kappa must be >= 1, got {kappa}")
    if k < 0:
        raise ValueError("Iteration k must be >= 0")
    if k == 0:
        return 1.0
    if kappa == 1.0:
        return 0.0
    sk = float(np.sqrt(kappa))
    sigma = (sk + 1.0) / (sk - 1.0)
    return float(2.0 / (sigma**k + sigma ** (-k)))


def run_chebyshev_iteration(
    A: Array,
    b: Array,
    x0: Array,
    mu: float,
    L: float,
    n_iter: int,
    x_star: Array | None = None,
) -> LinearSolverResult:
    """Run optimal 3-term Chebyshev polynomial iteration for SPD Ax = b with spectrum in [mu, L]."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    x = np.asarray(x0, dtype=float).copy()
    if x_star is None:
        x_star = np.linalg.solve(A_arr, b_arr)
    else:
        x_star = np.asarray(x_star, dtype=float)

    c = 0.5 * (L + mu)
    d = 0.5 * (L - mu)

    def a_norm(vec: Array) -> float:
        err = vec - x_star
        return float(np.sqrt(max(0.0, float(err @ (A_arr @ err)))))

    xs = [x.copy()]
    a_errors = [a_norm(x)]
    r = b_arr - A_arr @ x
    residual_norms = [float(np.linalg.norm(r))]

    if n_iter == 0:
        return LinearSolverResult(x, np.array(xs), np.array(a_errors), np.array(residual_norms))

    if d <= 1e-15:
        for _ in range(n_iter):
            x = x + (1.0 / c) * r
            r = b_arr - A_arr @ x
            xs.append(x.copy())
            a_errors.append(a_norm(x))
            residual_norms.append(float(np.linalg.norm(r)))
        return LinearSolverResult(x, np.array(xs), np.array(a_errors), np.array(residual_norms))

    z = c / d
    x_prev = x.copy()
    x = x + (1.0 / c) * r
    r = b_arr - A_arr @ x
    xs.append(x.copy())
    a_errors.append(a_norm(x))
    residual_norms.append(float(np.linalg.norm(r)))

    omega = 2.0
    for _ in range(1, n_iter):
        omega = 1.0 / (1.0 - omega / (4.0 * z * z))
        x_next = omega * (x + (1.0 / c) * r) + (1.0 - omega) * x_prev
        x_prev, x = x, x_next
        r = b_arr - A_arr @ x
        xs.append(x.copy())
        a_errors.append(a_norm(x))
        residual_norms.append(float(np.linalg.norm(r)))

    return LinearSolverResult(
        x_final=x,
        xs=np.array(xs),
        a_errors=np.array(a_errors),
        residual_norms=np.array(residual_norms),
    )


def run_conjugate_gradient(
    A: Array,
    b: Array,
    x0: Array,
    n_iter: int,
    tol: float = 1e-14,
    x_star: Array | None = None,
) -> LinearSolverResult:
    """Run Conjugate Gradient for SPD Ax = b and track A-norm error history."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    x = np.asarray(x0, dtype=float).copy()
    if x_star is None:
        x_star = np.linalg.solve(A_arr, b_arr)
    else:
        x_star = np.asarray(x_star, dtype=float)

    def a_norm(vec: Array) -> float:
        err = vec - x_star
        return float(np.sqrt(max(0.0, float(err @ (A_arr @ err)))))

    r = b_arr - A_arr @ x
    p = r.copy()
    rs_old = float(np.dot(r, r))

    xs = [x.copy()]
    a_errors = [a_norm(x)]
    residual_norms = [float(np.sqrt(rs_old))]

    for _ in range(n_iter):
        if np.sqrt(rs_old) <= tol:
            break
        Ap = A_arr @ p
        denom = float(np.dot(p, Ap))
        if denom <= 0.0:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))
        xs.append(x.copy())
        a_errors.append(a_norm(x))
        residual_norms.append(float(np.sqrt(rs_new)))
        if np.sqrt(rs_new) <= tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return LinearSolverResult(
        x_final=x,
        xs=np.array(xs),
        a_errors=np.array(a_errors),
        residual_norms=np.array(residual_norms),
    )


def svrg_theoretical_epoch_factor(mu: float, L_max: float, lr: float, m: int) -> float:
    """Compute the Johnson-Zhang (2013) SVRG single-epoch contraction factor."""
    if not (0.0 < lr < 1.0 / (2.0 * L_max)):
        raise ValueError("Step size lr must satisfy 0 < lr < 1 / (2 * L_max)")
    denom = 1.0 - 2.0 * L_max * lr
    return float(1.0 / (mu * lr * denom * m) + (2.0 * L_max * lr) / denom)


def _ridge_objective(X: Array, y: Array, reg: float, x: Array) -> float:
    res = X @ x - y
    return 0.5 * float(np.mean(res * res)) + 0.5 * reg * float(np.dot(x, x))


def _ridge_full_grad(X: Array, y: Array, reg: float, x: Array) -> Array:
    n = X.shape[0]
    res = X @ x - y
    return (X.T @ res) / float(n) + reg * x


def _ridge_sample_grad(X: Array, y: Array, reg: float, x: Array, idx: int) -> Array:
    row = X[idx]
    err = float(np.dot(row, x) - y[idx])
    return err * row + reg * x


def run_svrg(
    X: Array,
    y: Array,
    reg: float,
    x0: Array,
    lr: float,
    epoch_len: int,
    n_epochs: int,
    seed: int = 0,
) -> FiniteSumResult:
    """Run Option-II SVRG on finite-sum ridge regression, tracking exact gradient evaluations."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    w_tilde = np.asarray(x0, dtype=float).copy()
    f_vals = [_ridge_objective(X, y, reg, w_tilde)]
    grad_evals = [0]
    total_evals = 0

    for _ in range(n_epochs):
        mu_tilde = _ridge_full_grad(X, y, reg, w_tilde)
        total_evals += n
        w = w_tilde.copy()
        w_sum = np.zeros_like(w)
        indices = rng.integers(0, n, size=epoch_len)
        for idx in indices:
            g_w = _ridge_sample_grad(X, y, reg, w, int(idx))
            g_tilde = _ridge_sample_grad(X, y, reg, w_tilde, int(idx))
            w = w - lr * (g_w - g_tilde + mu_tilde)
            w_sum += w
            total_evals += 2
        w_tilde = w_sum / float(epoch_len)
        f_vals.append(_ridge_objective(X, y, reg, w_tilde))
        grad_evals.append(total_evals)

    return FiniteSumResult(
        x_final=w_tilde,
        f_vals=np.array(f_vals),
        grad_evals=np.array(grad_evals),
    )


def run_full_gd(
    X: Array,
    y: Array,
    reg: float,
    x0: Array,
    lr: float,
    n_steps: int,
) -> FiniteSumResult:
    """Run full-batch Gradient Descent on finite-sum ridge regression."""
    n = X.shape[0]
    w = np.asarray(x0, dtype=float).copy()
    f_vals = [_ridge_objective(X, y, reg, w)]
    grad_evals = [0]
    total_evals = 0

    for _ in range(n_steps):
        g = _ridge_full_grad(X, y, reg, w)
        w = w - lr * g
        total_evals += n
        f_vals.append(_ridge_objective(X, y, reg, w))
        grad_evals.append(total_evals)

    return FiniteSumResult(x_final=w, f_vals=np.array(f_vals), grad_evals=np.array(grad_evals))


def run_sgd(
    X: Array,
    y: Array,
    reg: float,
    x0: Array,
    lr0: float,
    n_steps: int,
    record_every: int = 100,
    seed: int = 0,
    decay: float = 0.0,
) -> FiniteSumResult:
    """Run SGD with optional 1/(1 + decay*t) step schedule on finite-sum ridge regression."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    w = np.asarray(x0, dtype=float).copy()
    f_vals = [_ridge_objective(X, y, reg, w)]
    grad_evals = [0]

    for t in range(1, n_steps + 1):
        idx = int(rng.integers(0, n))
        eta = lr0 / (1.0 + decay * t) if decay > 0.0 else lr0
        w = w - eta * _ridge_sample_grad(X, y, reg, w, idx)
        if t % record_every == 0 or t == n_steps:
            f_vals.append(_ridge_objective(X, y, reg, w))
            grad_evals.append(t)

    return FiniteSumResult(x_final=w, f_vals=np.array(f_vals), grad_evals=np.array(grad_evals))


def jacobi_precondition(A: Array) -> Tuple[Array, Array, float, float]:
    """Compute diagonal Jacobi scaling D^{-1/2} A D^{-1/2} and exact spectral condition numbers."""
    A_arr = np.asarray(A, dtype=float)
    diag = np.diag(A_arr)
    if np.any(diag <= 0.0):
        raise ValueError("Matrix diagonal must be strictly positive for Jacobi scaling")
    d_inv_sqrt = 1.0 / np.sqrt(diag)
    B = A_arr * np.outer(d_inv_sqrt, d_inv_sqrt)
    B = 0.5 * (B + B.T)
    eigs_A = np.linalg.eigvalsh(0.5 * (A_arr + A_arr.T))
    eigs_B = np.linalg.eigvalsh(B)
    kappa_A = float(eigs_A[-1] / eigs_A[0])
    kappa_B = float(eigs_B[-1] / eigs_B[0])
    return d_inv_sqrt, B, kappa_A, kappa_B


def jacobi_worsening_counterexample() -> Tuple[Array, Array, float, float]:
    """Return the exact 3x3 SPD counterexample where Jacobi scaling strictly worsens kappa."""
    A = np.array(
        [
            [4.0, -1.0, -3.0],
            [-1.0, 2.0, 1.0],
            [-3.0, 1.0, 4.0],
        ],
        dtype=float,
    )
    _, B, kappa_A, kappa_B = jacobi_precondition(A)
    return A, B, kappa_A, kappa_B
