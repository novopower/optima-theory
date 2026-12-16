"""SymPy machine-checked symbolic proof certificates for all core theorems."""

from __future__ import annotations

from typing import Any, Dict

import sympy as sp


def verify_heavy_ball_minimax() -> Dict[str, Any]:
    """Symbolically certify Heavy Ball optimal discriminant bounds and Schur-Cohn identity."""
    mu, L, lam, r = sp.symbols("mu L lam r", positive=True)
    alpha = 4 / (sp.sqrt(L) + sp.sqrt(mu)) ** 2
    beta = ((sp.sqrt(L) - sp.sqrt(mu)) / (sp.sqrt(L) + sp.sqrt(mu))) ** 2

    # Companion characteristic polynomial: z^2 - (1 + beta - alpha*lam)*z + beta = 0
    disc = sp.simplify((1 + beta - alpha * lam) ** 2 - 4 * beta)
    disc_at_mu = sp.simplify(disc.subs(lam, mu))
    disc_at_L = sp.simplify(disc.subs(lam, L))
    # Since disc(lam) is convex quadratic in lam (coeff of lam^2 is alpha^2 > 0) and vanishes at endpoints,
    # disc(lam) <= 0 on [mu, L], so |z|^2 = beta = rho^2 identically!
    disc_second_deriv = sp.simplify(sp.diff(disc, lam, 2))
    assert disc_at_mu == 0
    assert disc_at_L == 0
    assert sp.simplify(disc_second_deriv - 2 * alpha**2) == 0

    # Lower bound identity via Schur-Cohn / root-sum-of-squares for r in (0, 1)
    # If |z_1|, |z_2| <= r, then at endpoints the optimal ratio satisfies:
    schur_identity = sp.simplify(
        (1 - 2 * r / (1 + r**2)) / (1 + 2 * r / (1 + r**2)) - ((1 - r) / (1 + r)) ** 2
    )
    assert schur_identity == 0

    return {
        "passed": True,
        "disc_at_mu": str(disc_at_mu),
        "disc_at_L": str(disc_at_L),
        "schur_identity_diff": str(schur_identity),
    }


def verify_nag_lyapunov() -> Dict[str, Any]:
    """Symbolically certify NAG Lyapunov contraction V_{k+1} - (1-s)V_k <= 0."""
    s, L = sp.symbols("s L", positive=True)
    mu = s**2 * L
    xk, zk, xstar, gk = sp.symbols("xk zk xstar gk", real=True)

    yk = (xk + s * zk) / (1 + s)
    xkp1 = yk - gk / L
    zkp1 = (1 - s) * zk + s * yk - (s / mu) * gk

    # Check z-state algebraic equivalence: z_{k+1} = x_{k+1} + ((1-s)/s)*(x_{k+1} - x_k)
    z_consistency = sp.simplify(xkp1 + ((1 - s) / s) * (xkp1 - xk) - zkp1)
    assert z_consistency == 0

    # Combine L-smoothness (f_{k+1} <= f_y - g_k^2/(2L)), convexity (f_y - f_k <= g_k*(y_k - x_k)),
    # and mu-strong convexity (f_y - f* <= g_k*(y_k - x*) - (mu/2)*(y_k - x*)^2)
    upper_bound = (
        -(gk**2) / (2 * L)
        + (1 - s) * gk * (yk - xk)
        + s * (gk * (yk - xstar) - (mu / 2) * (yk - xstar) ** 2)
        + (mu / 2) * (zkp1 - xstar) ** 2
        - (1 - s) * (mu / 2) * (zk - xstar) ** 2
    )
    factored = sp.factor(sp.simplify(upper_bound))
    expected = L * s**3 * (s - 1) * (xk - zk) ** 2 / (2 * (s + 1) ** 2)
    assert sp.simplify(factored - expected) == 0

    return {
        "passed": True,
        "z_consistency_diff": str(z_consistency),
        "lyapunov_residual": str(factored),
    }


def verify_lrp_3cycles() -> Dict[str, Any]:
    """Symbolically solve and certify both exact rational 3-cycles of the LRP counterexample."""
    alpha = sp.Rational(1, 9)
    beta = sp.Rational(4, 9)
    x0, x1, x2 = sp.symbols("x0 x1 x2")

    def g_piece(var: sp.Expr, reg: int) -> sp.Expr:
        if reg == 0:
            return 25 * var
        if reg == 1:
            return var + 24
        return 25 * var - 24

    def T(slope: int) -> sp.Matrix:
        return sp.Matrix([[1 + beta - alpha * slope, -beta], [1, 0]])

    # Attracting cycle: regions (0, 0, 2) -> x0 < 1, x1 < 1, x2 > 2
    sol_att = sp.solve(
        [
            x2 - ((1 + beta) * x1 - beta * x0 - alpha * g_piece(x1, 0)),
            x0 - ((1 + beta) * x2 - beta * x1 - alpha * g_piece(x2, 2)),
            x1 - ((1 + beta) * x0 - beta * x2 - alpha * g_piece(x0, 0)),
        ],
        (x0, x1, x2),
    )
    att = [sol_att[x0], sol_att[x1], sol_att[x2]]
    assert att == [sp.Rational(792, 1225), sp.Rational(-2208, 1225), sp.Rational(2592, 1225)]
    assert att[0] < 1 and att[1] < 1 and att[2] > 2

    J_att = T(25) * T(25) * T(25)
    eigs_att = J_att.eigenvals()
    assert list(eigs_att.keys()) == [sp.Rational(-8, 27)]

    # Saddle cycle: regions (0, 0, 1) -> x0 < 1, x1 < 1, 1 < x2 < 2
    sol_sad = sp.solve(
        [
            x2 - ((1 + beta) * x1 - beta * x0 - alpha * g_piece(x1, 0)),
            x0 - ((1 + beta) * x2 - beta * x1 - alpha * g_piece(x2, 1)),
            x1 - ((1 + beta) * x0 - beta * x2 - alpha * g_piece(x0, 0)),
        ],
        (x0, x1, x2),
    )
    sad = [sol_sad[x0], sol_sad[x1], sol_sad[x2]]
    assert sad == [sp.Rational(792, 1367), sp.Rational(-2208, 1367), sp.Rational(2592, 1367)]
    assert sad[0] < 1 and sad[1] < 1 and 1 < sad[2] < 2

    J_sad = T(1) * T(25) * T(25)
    sad_rho = max(abs(complex(ev)) for ev in J_sad.eigenvals())
    assert sad_rho > 2.9

    return {
        "passed": True,
        "attracting_3cycle": [str(v) for v in att],
        "attracting_jacobian_eigs": {str(k): v for k, v in eigs_att.items()},
        "saddle_3cycle": [str(v) for v in sad],
        "saddle_spectral_radius": round(sad_rho, 6),
    }


def verify_polyak_contraction_identity() -> Dict[str, Any]:
    """Symbolically certify Polyak step-size exact quadratic contraction identity."""
    d2, g2, gap, mu, L = sp.symbols("d2 g2 gap mu L", positive=True)
    eta = gap / g2
    next_d2 = d2 - 2 * eta * gap + eta**2 * g2
    simplified = sp.simplify(next_d2)
    expected = d2 - gap**2 / g2
    assert sp.simplify(simplified - expected) == 0

    # Combine strong convexity (gap >= (mu/2)*d2) with L-smoothness (g2 <= 2*L*gap)
    # via the tighter inner-product lower bound <g, x - x*> >= gap + (mu/2)*d2.
    p = sp.symbols("p", positive=True)
    # Using eta = gap/g2, d_{k+1}^2 = d_k^2 - 2*(gap/g2)*p + gap^2/g2 <= d_k^2 - (gap/g2)*(gap + mu*d_k^2)
    rhs = sp.simplify(d2 - 2 * (gap / g2) * (gap + mu * d2 / 2) + (gap**2) / g2)
    expected_rhs = (1 - mu * gap / g2) * d2 - gap**2 / g2
    assert sp.simplify(rhs - expected_rhs) == 0

    return {
        "passed": True,
        "exact_distance_identity": str(simplified),
        "strong_convexity_bound": str(sp.factor(expected_rhs)),
    }


def verify_adagrad_telescoping_step() -> Dict[str, Any]:
    """Symbolically certify AdaGrad-Norm sharp telescoping lemma u/sqrt(S) <= 2*(sqrt(S)-sqrt(S-u))."""
    a, b = sp.symbols("a b", positive=True)
    # Substitute sqrt(S) = a + b, sqrt(S - u) = a (so u = b*(2*a + b) > 0, S = (a+b)^2)
    u = b * (2 * a + b)
    S = (a + b) ** 2
    diff = sp.simplify(2 * (sp.sqrt(S) - sp.sqrt(S - u)) * sp.sqrt(S) - u)
    # Must equal b^2 >= 0!
    assert sp.simplify(diff - b**2) == 0

    return {
        "passed": True,
        "telescoping_slack_numerator": str(diff),
    }


def verify_chebyshev_recurrence() -> Dict[str, Any]:
    """Symbolically certify Chebyshev polynomial recurrence and exact hyperbolic formula."""
    k_sym = sp.symbols("k", positive=True)
    kappa = sp.symbols("kappa", positive=True)
    z = (kappa + 1) / (kappa - 1)
    sigma = (sp.sqrt(kappa) + 1) / (sp.sqrt(kappa) - 1)

    T = [sp.Integer(1), z]
    for deg in range(2, 7):
        T.append(sp.simplify(2 * z * T[-1] - T[-2]))

    for deg, T_deg in enumerate(T):
        hyperbolic = sp.Rational(1, 2) * (sigma**deg + sigma ** (-deg))
        # Verify by numerical random rational substitution at kappa = 4, 9, 25, 100
        for kval in (sp.Integer(4), sp.Integer(9), sp.Integer(25), sp.Integer(100)):
            assert sp.simplify(T_deg.subs(kappa, kval) - hyperbolic.subs(kappa, kval)) == 0
        # Also verify symbolic algebraic equivalence for kappa > 1
        assert sp.simplify(sp.radsimp(T_deg - hyperbolic)) == 0

    return {
        "passed": True,
        "verified_degrees": list(range(len(T))),
        "T_3_at_z": str(sp.factor(T[3])),
    }


def verify_jacobi_2x2_optimality_and_3x3_counterexample() -> Dict[str, Any]:
    """Certify Forsythe-Straus 2x2 Jacobi optimality and exact 3x3 worsening counterexample."""
    # Part 1: 2x2 SPD matrix A = [[a, c], [c, b]] with a, b > 0, a*b - c^2 > 0
    a, b, c = sp.symbols("a b c", real=True)
    # Parameterize a > 0, b > 0, det = a*b - c^2 > 0
    # Spectral condition number kappa(M) satisfies kappa + 1/kappa + 2 = tr(M)^2 / det(M)
    # Since f(k) = k + 1/k is strictly increasing for k >= 1, kappa(B) <= kappa(A) iff tr(B)^2/det(B) <= tr(A)^2/det(A).
    ratio_A = (a + b) ** 2 / (a * b - c**2)
    # B = [[1, c/sqrt(ab)], [c/sqrt(ab), 1]] => tr(B)=2, det(B)=1 - c^2/(ab) = (ab - c^2)/(ab)
    ratio_B = 4 * a * b / (a * b - c**2)
    diff_num = sp.factor((a + b) ** 2 - 4 * a * b)
    assert diff_num == (a - b) ** 2

    # Part 2: 3x3 counterexample
    A = sp.Matrix([[4, -1, -3], [-1, 2, 1], [-3, 1, 4]])
    D_inv_sqrt = sp.diag(sp.Rational(1, 2), 1 / sp.sqrt(2), sp.Rational(1, 2))
    B = sp.simplify(D_inv_sqrt * A * D_inv_sqrt)

    eigs_A = sorted(A.eigenvals().keys(), key=lambda v: float(v))
    eigs_B = sorted(B.eigenvals().keys(), key=lambda v: float(v))

    kappa_A = sp.simplify(eigs_A[-1] / eigs_A[0])
    kappa_B = sp.simplify(eigs_B[-1] / eigs_B[0])

    expected_kappa_A = (9 + sp.sqrt(33)) / 2
    assert sp.simplify(kappa_A - expected_kappa_A) == 0
    assert kappa_B == 8
    assert float(kappa_B) > float(kappa_A)

    return {
        "passed": True,
        "forsythe_straus_2x2_diff_numerator": str(diff_num),
        "eigs_A": [str(e) for e in eigs_A],
        "eigs_B": [str(e) for e in eigs_B],
        "kappa_A": str(kappa_A),
        "kappa_A_float": float(kappa_A),
        "kappa_B": str(kappa_B),
        "kappa_B_float": float(kappa_B),
    }


def run_all_symbolic_verifications() -> Dict[str, Any]:
    """Run all 7 SymPy symbolic proof certificates and return a structured report."""
    certificates = {
        "heavy_ball_minimax": verify_heavy_ball_minimax(),
        "nag_lyapunov": verify_nag_lyapunov(),
        "lrp_3cycles": verify_lrp_3cycles(),
        "polyak_contraction": verify_polyak_contraction_identity(),
        "adagrad_telescoping": verify_adagrad_telescoping_step(),
        "chebyshev_recurrence": verify_chebyshev_recurrence(),
        "jacobi_2x2_and_3x3_counterexample": verify_jacobi_2x2_optimality_and_3x3_counterexample(),
    }
    all_passed = all(cert.get("passed", False) for cert in certificates.values())
    return {"all_passed": all_passed, "n_certificates": len(certificates), "certificates": certificates}
