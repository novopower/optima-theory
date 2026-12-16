"""Momentum methods, exact spectral analysis, Lyapunov diagnostics, and LRP counterexample."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

Array = np.ndarray
ScalarFn = Callable[[Array], float]
GradFn = Callable[[Array], Array]


@dataclass(frozen=True)
class HeavyBallParams:
    """Optimal Polyak Heavy Ball parameters for mu-strongly convex, L-smooth quadratics."""

    alpha: float
    beta: float
    spectral_radius: float


@dataclass(frozen=True)
class NAGParams:
    """Optimal Nesterov Accelerated Gradient parameters for mu-strongly convex, L-smooth functions."""

    alpha: float
    beta: float
    lyapunov_contraction: float


@dataclass
class TrajectoryResult:
    """Optimization trajectory and objective/distance histories."""

    x_final: Array
    xs: Array
    f_vals: Array
    grad_norms: Array
    restarts: int = 0


def heavy_ball_optimal_params(mu: float, L: float) -> HeavyBallParams:
    """Return optimal Polyak Heavy Ball step size, momentum, and quadratic spectral radius."""
    if not (0.0 < mu <= L):
        raise ValueError(f"Require 0 < mu <= L, got mu={mu}, L={L}")
    sqrt_l = float(np.sqrt(L))
    sqrt_mu = float(np.sqrt(mu))
    alpha = 4.0 / (sqrt_l + sqrt_mu) ** 2
    beta = ((sqrt_l - sqrt_mu) / (sqrt_l + sqrt_mu)) ** 2
    rho = (sqrt_l - sqrt_mu) / (sqrt_l + sqrt_mu)
    return HeavyBallParams(alpha=alpha, beta=beta, spectral_radius=rho)


def heavy_ball_companion_spectral_radius(alpha: float, beta: float, lam: float) -> float:
    """Compute exact spectral radius of the 2x2 Heavy Ball companion matrix T(lam)."""
    mat = np.array([[1.0 + beta - alpha * lam, -beta], [1.0, 0.0]], dtype=float)
    eigs = np.linalg.eigvals(mat)
    return float(np.max(np.abs(eigs)))


def heavy_ball_is_stable(alpha: float, beta: float, mu: float, L: float) -> bool:
    """Check Schur-Cohn stability for Heavy Ball across all eigenvalues in [mu, L]."""
    if not (0.0 < mu <= L):
        raise ValueError(f"Require 0 < mu <= L, got mu={mu}, L={L}")
    return (-1.0 < beta < 1.0) and (0.0 < alpha < 2.0 * (1.0 + beta) / L)


def nag_optimal_params(mu: float, L: float) -> NAGParams:
    """Return optimal strongly-convex NAG parameters and Lyapunov contraction factor."""
    if not (0.0 < mu <= L):
        raise ValueError(f"Require 0 < mu <= L, got mu={mu}, L={L}")
    s = float(np.sqrt(mu / L))
    alpha = 1.0 / L
    beta = (1.0 - s) / (1.0 + s)
    return NAGParams(alpha=alpha, beta=beta, lyapunov_contraction=1.0 - s)


def nag_lyapunov_value(
    f_x: float,
    f_star: float,
    x_k: Array,
    x_prev: Array,
    x_star: Array,
    mu: float,
    L: float,
) -> float:
    """Evaluate V_k = (f(x_k) - f*) + (mu/2) * ||z_k - x*||^2 with s = sqrt(mu/L)."""
    s = float(np.sqrt(mu / L))
    z_k = np.asarray(x_k, dtype=float) + ((1.0 - s) / s) * (
        np.asarray(x_k, dtype=float) - np.asarray(x_prev, dtype=float)
    )
    diff = z_k - np.asarray(x_star, dtype=float)
    return float((f_x - f_star) + 0.5 * mu * float(np.dot(diff, diff)))


def run_gd(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    alpha: float,
    n_iter: int,
) -> TrajectoryResult:
    """Run fixed-step Gradient Descent."""
    x = np.asarray(x0, dtype=float).copy()
    xs = [x.copy()]
    f_vals = [float(f(x))]
    g0 = np.asarray(grad_f(x), dtype=float)
    grad_norms = [float(np.linalg.norm(g0))]

    g = g0
    for _ in range(n_iter):
        x = x - alpha * g
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        g = np.asarray(grad_f(x), dtype=float)
        grad_norms.append(float(np.linalg.norm(g)))

    return TrajectoryResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
    )


def run_heavy_ball(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    alpha: float,
    beta: float,
    n_iter: int,
    x_prev0: Array | None = None,
) -> TrajectoryResult:
    """Run Polyak Heavy Ball: x_{k+1} = x_k - alpha * grad f(x_k) + beta * (x_k - x_{k-1})."""
    x = np.asarray(x0, dtype=float).copy()
    x_prev = x.copy() if x_prev0 is None else np.asarray(x_prev0, dtype=float).copy()
    xs = [x.copy()]
    f_vals = [float(f(x))]
    g = np.asarray(grad_f(x), dtype=float)
    grad_norms = [float(np.linalg.norm(g))]

    for _ in range(n_iter):
        x_next = x - alpha * g + beta * (x - x_prev)
        x_prev, x = x, x_next
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        g = np.asarray(grad_f(x), dtype=float)
        grad_norms.append(float(np.linalg.norm(g)))

    return TrajectoryResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
    )


def run_nag(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    alpha: float,
    beta: float,
    n_iter: int,
    x_prev0: Array | None = None,
) -> TrajectoryResult:
    """Run Nesterov Accelerated Gradient (constant momentum)."""
    x = np.asarray(x0, dtype=float).copy()
    x_prev = x.copy() if x_prev0 is None else np.asarray(x_prev0, dtype=float).copy()
    xs = [x.copy()]
    f_vals = [float(f(x))]
    grad_norms = [float(np.linalg.norm(grad_f(x)))]

    for _ in range(n_iter):
        y = x + beta * (x - x_prev)
        g_y = np.asarray(grad_f(y), dtype=float)
        x_next = y - alpha * g_y
        x_prev, x = x, x_next
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        grad_norms.append(float(np.linalg.norm(grad_f(x))))

    return TrajectoryResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
    )


def run_restarted_nag(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    alpha: float,
    n_iter: int,
    beta_fixed: float | None = None,
) -> TrajectoryResult:
    """Run Nesterov Accelerated Gradient with gradient-scheme adaptive restart (O'Donoghue-Candes 2015)."""
    x = np.asarray(x0, dtype=float).copy()
    y = x.copy()
    t = 1.0
    restarts = 0
    xs = [x.copy()]
    f_vals = [float(f(x))]
    grad_norms = [float(np.linalg.norm(grad_f(x)))]

    for _ in range(n_iter):
        g_y = np.asarray(grad_f(y), dtype=float)
        x_next = y - alpha * g_y
        if float(np.dot(y - x_next, x_next - x)) > 0.0:
            restarts += 1
            t = 1.0
            y = x_next.copy()
            x = x_next
        else:
            if beta_fixed is None:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
                beta = (t - 1.0) / t_next
                t = t_next
            else:
                beta = beta_fixed
            y = x_next + beta * (x_next - x)
            x = x_next

        xs.append(x.copy())
        f_vals.append(float(f(x)))
        grad_norms.append(float(np.linalg.norm(grad_f(x))))

    return TrajectoryResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
        restarts=restarts,
    )


class LRPPiecewiseQuadratic:
    """Lessard-Recht-Packard (2016) 1-strongly convex, 25-smooth piecewise-quadratic counterexample."""

    mu: float = 1.0
    L: float = 25.0
    kappa: float = 25.0
    attracting_3cycle: Tuple[float, float, float] = (
        792.0 / 1225.0,
        -2208.0 / 1225.0,
        2592.0 / 1225.0,
    )
    saddle_3cycle: Tuple[float, float, float] = (
        792.0 / 1367.0,
        -2208.0 / 1367.0,
        2592.0 / 1367.0,
    )

    @staticmethod
    def value(x: Array | float) -> float:
        """Evaluate exact C^1 piecewise-quadratic objective with f(0) = 0."""
        v = float(np.asarray(x).reshape(-1)[0])
        if v < 1.0:
            return 12.5 * v * v
        if v <= 2.0:
            return 0.5 * v * v + 24.0 * v - 12.0
        return 12.5 * v * v - 24.0 * v + 36.0

    @staticmethod
    def grad(x: Array | float) -> Array:
        """Evaluate continuous piecewise-linear gradient g(x)."""
        v = float(np.asarray(x).reshape(-1)[0])
        if v < 1.0:
            g = 25.0 * v
        elif v <= 2.0:
            g = v + 24.0
        else:
            g = 25.0 * v - 24.0
        return np.array([g], dtype=float)
