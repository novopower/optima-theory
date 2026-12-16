"""Parameter-free adaptive step sizes, AdaGrad-Norm, simplex projection, and mirror descent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray
ScalarFn = Callable[[Array], float]
GradFn = Callable[[Array], Array]


@dataclass
class AdaptiveResult:
    """Result container for adaptive and mirror-descent methods."""

    x_final: Array
    xs: Array
    f_vals: Array
    grad_norms: Array
    step_sizes: Array


def run_polyak_step(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    f_star: float,
    n_iter: int,
    eps: float = 1e-15,
) -> AdaptiveResult:
    """Run exact Polyak step-size gradient descent: eta_k = (f(x_k) - f*) / ||grad f(x_k)||^2."""
    x = np.asarray(x0, dtype=float).copy()
    xs = [x.copy()]
    f_vals = [float(f(x))]
    g = np.asarray(grad_f(x), dtype=float)
    grad_norms = [float(np.linalg.norm(g))]
    step_sizes = []

    for _ in range(n_iter):
        gnorm_sq = float(np.dot(g, g))
        gap = max(0.0, f_vals[-1] - f_star)
        if gnorm_sq <= eps * eps or gap <= 0.0:
            eta = 0.0
        else:
            eta = gap / gnorm_sq
        step_sizes.append(eta)
        x = x - eta * g
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        g = np.asarray(grad_f(x), dtype=float)
        grad_norms.append(float(np.linalg.norm(g)))

    return AdaptiveResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
        step_sizes=np.array(step_sizes),
    )


def run_adagrad_norm(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    lr: float = 1.0,
    b0: float = 1e-6,
    n_iter: int = 500,
) -> AdaptiveResult:
    """Run AdaGrad-Norm with scalar cumulative gradient norm squared b_t^2 = b0^2 + sum ||g_s||^2."""
    if b0 <= 0.0:
        raise ValueError("b0 must be strictly positive")
    x = np.asarray(x0, dtype=float).copy()
    b_sq = float(b0 * b0)
    xs = [x.copy()]
    f_vals = [float(f(x))]
    g = np.asarray(grad_f(x), dtype=float)
    grad_norms = [float(np.linalg.norm(g))]
    step_sizes = []

    for _ in range(n_iter):
        b_sq += float(np.dot(g, g))
        b_t = float(np.sqrt(b_sq))
        eta_t = lr / b_t
        step_sizes.append(eta_t)
        x = x - eta_t * g
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        g = np.asarray(grad_f(x), dtype=float)
        grad_norms.append(float(np.linalg.norm(g)))

    return AdaptiveResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
        step_sizes=np.array(step_sizes),
    )


def project_simplex(v: Array) -> Array:
    """Compute exact Euclidean projection onto the probability simplex Delta^{d-1} in O(d log d)."""
    v_arr = np.asarray(v, dtype=float)
    if v_arr.ndim != 1 or v_arr.size == 0:
        raise ValueError("Input vector must be a non-empty 1D array")
    u = np.sort(v_arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v_arr.size + 1)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v_arr - theta, 0.0)


def run_projected_gd_simplex(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    lr: float,
    n_iter: int,
    time_varying: bool = False,
) -> AdaptiveResult:
    """Run Euclidean Projected Gradient Descent on the probability simplex."""
    x = project_simplex(np.asarray(x0, dtype=float))
    xs = [x.copy()]
    f_vals = [float(f(x))]
    g = np.asarray(grad_f(x), dtype=float)
    grad_norms = [float(np.linalg.norm(g))]
    step_sizes = []

    for k in range(n_iter):
        eta = lr / np.sqrt(k + 1.0) if time_varying else lr
        step_sizes.append(float(eta))
        x = project_simplex(x - eta * g)
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        g = np.asarray(grad_f(x), dtype=float)
        grad_norms.append(float(np.linalg.norm(g)))

    return AdaptiveResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
        step_sizes=np.array(step_sizes),
    )


def run_entropic_mirror_descent(
    f: ScalarFn,
    grad_f: GradFn,
    x0: Array,
    lr: float,
    n_iter: int,
    time_varying: bool = False,
) -> AdaptiveResult:
    """Run Entropic Mirror Descent (Exponentiated Gradient) on the probability simplex."""
    x = np.asarray(x0, dtype=float).copy()
    x = np.maximum(x, 1e-16)
    x /= np.sum(x)

    xs = [x.copy()]
    f_vals = [float(f(x))]
    g = np.asarray(grad_f(x), dtype=float)
    grad_norms = [float(np.linalg.norm(g, ord=np.inf))]
    step_sizes = []

    for k in range(n_iter):
        eta = lr / np.sqrt(k + 1.0) if time_varying else lr
        step_sizes.append(float(eta))
        log_w = np.log(np.maximum(x, 1e-300)) - eta * g
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        x = w / np.sum(w)
        xs.append(x.copy())
        f_vals.append(float(f(x)))
        g = np.asarray(grad_f(x), dtype=float)
        grad_norms.append(float(np.linalg.norm(g, ord=np.inf)))

    return AdaptiveResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
        step_sizes=np.array(step_sizes),
    )


def _soft_threshold(v: Array, thresh: float) -> Array:
    return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)


def run_fista_lasso(
    A: Array,
    b: Array,
    lam: float,
    x0: Array,
    n_iter: int,
    accelerated: bool = True,
) -> AdaptiveResult:
    """Run ISTA (accelerated=False) or FISTA (accelerated=True) on 0.5*||Ax-b||_2^2 + lam*||x||_1."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    L = float(np.linalg.norm(A_arr, ord=2) ** 2)
    if L <= 0.0:
        raise ValueError("Matrix A must be nonzero")
    eta = 1.0 / L

    def obj(x_vec: Array) -> float:
        r = A_arr @ x_vec - b_arr
        return 0.5 * float(np.dot(r, r)) + lam * float(np.sum(np.abs(x_vec)))

    x = np.asarray(x0, dtype=float).copy()
    y = x.copy()
    t = 1.0
    xs = [x.copy()]
    f_vals = [obj(x)]
    grad_norms = [float(np.linalg.norm(A_arr.T @ (A_arr @ x - b_arr)))]
    step_sizes = []

    for _ in range(n_iter):
        grad_y = A_arr.T @ (A_arr @ y - b_arr)
        x_next = _soft_threshold(y - eta * grad_y, lam * eta)
        if accelerated:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)
            t = t_next
        else:
            y = x_next
        x = x_next
        step_sizes.append(eta)
        xs.append(x.copy())
        f_vals.append(obj(x))
        grad_norms.append(float(np.linalg.norm(A_arr.T @ (A_arr @ x - b_arr))))

    return AdaptiveResult(
        x_final=x,
        xs=np.array(xs),
        f_vals=np.array(f_vals),
        grad_norms=np.array(grad_norms),
        step_sizes=np.array(step_sizes),
    )
