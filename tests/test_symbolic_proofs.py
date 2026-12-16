"""Tests for SymPy machine-checked symbolic proof certificates."""

from __future__ import annotations

import unittest

from optima_theory.symbolic_proofs import (
    run_all_symbolic_verifications,
    verify_adagrad_telescoping_step,
    verify_chebyshev_recurrence,
    verify_heavy_ball_minimax,
    verify_jacobi_2x2_optimality_and_3x3_counterexample,
    verify_lrp_3cycles,
    verify_nag_lyapunov,
    verify_polyak_contraction_identity,
)


class TestSymbolicProofs(unittest.TestCase):
    """Assert that every algebraic proof certificate passes symbolically."""

    def test_heavy_ball_minimax(self) -> None:
        res = verify_heavy_ball_minimax()
        self.assertTrue(res["passed"])
        self.assertEqual(res["disc_at_mu"], "0")
        self.assertEqual(res["disc_at_L"], "0")
        self.assertEqual(res["schur_identity_diff"], "0")

    def test_nag_lyapunov(self) -> None:
        res = verify_nag_lyapunov()
        self.assertTrue(res["passed"])
        self.assertEqual(res["z_consistency_diff"], "0")

    def test_lrp_3cycles(self) -> None:
        res = verify_lrp_3cycles()
        self.assertTrue(res["passed"])
        self.assertEqual(res["attracting_3cycle"], ["792/1225", "-2208/1225", "2592/1225"])
        self.assertEqual(res["attracting_jacobian_eigs"], {"-8/27": 2})
        self.assertEqual(res["saddle_3cycle"], ["792/1367", "-2208/1367", "2592/1367"])
        self.assertGreater(res["saddle_spectral_radius"], 2.9)

    def test_polyak_contraction_identity(self) -> None:
        res = verify_polyak_contraction_identity()
        self.assertTrue(res["passed"])

    def test_adagrad_telescoping(self) -> None:
        res = verify_adagrad_telescoping_step()
        self.assertTrue(res["passed"])
        self.assertEqual(res["telescoping_slack_numerator"], "b**2")

    def test_chebyshev_recurrence(self) -> None:
        res = verify_chebyshev_recurrence()
        self.assertTrue(res["passed"])
        self.assertEqual(res["verified_degrees"], [0, 1, 2, 3, 4, 5, 6])

    def test_jacobi_2x2_and_3x3_counterexample(self) -> None:
        res = verify_jacobi_2x2_optimality_and_3x3_counterexample()
        self.assertTrue(res["passed"])
        self.assertEqual(res["forsythe_straus_2x2_diff_numerator"], "(a - b)**2")
        self.assertEqual(res["kappa_B"], "8")
        self.assertLess(res["kappa_A_float"], res["kappa_B_float"])

    def test_all_symbolic_suite(self) -> None:
        summary = run_all_symbolic_verifications()
        self.assertTrue(summary["all_passed"])
        self.assertEqual(summary["n_certificates"], 7)


if __name__ == "__main__":
    unittest.main()
