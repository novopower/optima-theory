"""Optima-Theory: Exact mathematical analysis, SymPy proof certificates, and solvers."""

from optima_theory.adaptive import (
    project_simplex,
    run_adagrad_norm,
    run_entropic_mirror_descent,
    run_fista_lasso,
    run_polyak_step,
    run_projected_gd_simplex,
)
from optima_theory.momentum import (
    LRPPiecewiseQuadratic,
    heavy_ball_companion_spectral_radius,
    heavy_ball_is_stable,
    heavy_ball_optimal_params,
    nag_lyapunov_value,
    nag_optimal_params,
    run_gd,
    run_heavy_ball,
    run_nag,
    run_restarted_nag,
)
from optima_theory.spectral import (
    chebyshev_theoretical_bound,
    jacobi_precondition,
    jacobi_worsening_counterexample,
    run_chebyshev_iteration,
    run_conjugate_gradient,
    run_full_gd,
    run_sgd,
    run_svrg,
    svrg_theoretical_epoch_factor,
)
from optima_theory.symbolic_proofs import run_all_symbolic_verifications

__all__ = [
    "LRPPiecewiseQuadratic",
    "chebyshev_theoretical_bound",
    "heavy_ball_companion_spectral_radius",
    "heavy_ball_is_stable",
    "heavy_ball_optimal_params",
    "jacobi_precondition",
    "jacobi_worsening_counterexample",
    "nag_lyapunov_value",
    "nag_optimal_params",
    "project_simplex",
    "run_adagrad_norm",
    "run_all_symbolic_verifications",
    "run_chebyshev_iteration",
    "run_conjugate_gradient",
    "run_entropic_mirror_descent",
    "run_fista_lasso",
    "run_full_gd",
    "run_gd",
    "run_heavy_ball",
    "run_nag",
    "run_polyak_step",
    "run_projected_gd_simplex",
    "run_restarted_nag",
    "run_sgd",
    "run_svrg",
    "svrg_theoretical_epoch_factor",
]

__version__ = "1.0.0"
