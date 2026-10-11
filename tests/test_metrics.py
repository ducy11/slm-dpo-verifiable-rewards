"""Unit tests for evaluation/metrics.py."""
import unittest

from evaluation.metrics import (
    aurc,
    balanced_f1,
    brier_score,
    calibration_report,
    eaurc,
    expected_calibration_error,
    hallucination_rate,
    optimal_aurc,
    risk_coverage_curve,
)


class TestSimpleMetrics(unittest.TestCase):
    def test_hallucination_rate(self):
        self.assertEqual(hallucination_rate(1.0), 0.0)
        self.assertEqual(hallucination_rate(0.0), 1.0)
        self.assertAlmostEqual(hallucination_rate(0.46), 0.54)

    def test_balanced_f1(self):
        self.assertAlmostEqual(balanced_f1(1.0, 1.0), 1.0)
        self.assertAlmostEqual(balanced_f1(0.5, 0.5), 0.5)
        # Harmonic mean penalises imbalance.
        self.assertLess(balanced_f1(1.0, 0.1), balanced_f1(0.55, 0.55))

    def test_balanced_f1_zero_when_either_zero(self):
        """Base SLM has ViQuAD refusal 0.00, so its balanced F1 must be 0."""
        self.assertEqual(balanced_f1(0.72, 0.0), 0.0)
        self.assertEqual(balanced_f1(0.0, 0.5), 0.0)


class TestRiskCoverage(unittest.TestCase):
    def test_perfect_ranking_gives_zero_eaurc(self):
        conf = [0.9, 0.8, 0.7, 0.1]
        corr = [1, 1, 1, 0]
        curve = risk_coverage_curve(conf, corr)
        self.assertEqual(aurc(curve), optimal_aurc(4, 3))
        self.assertAlmostEqual(eaurc(curve, 4, 3), 0.0, places=6)

    def test_worst_ranking_gives_positive_eaurc(self):
        conf = [0.9, 0.1]
        corr = [0, 1]  # most confident sample is wrong
        curve = risk_coverage_curve(conf, corr)
        self.assertGreater(eaurc(curve, 2, 1), 0.0)

    def test_risk_at_full_coverage_equals_error_rate(self):
        conf = [0.9, 0.8, 0.7, 0.6]
        corr = [1, 1, 0, 0]
        curve = risk_coverage_curve(conf, corr)
        self.assertAlmostEqual(curve[-1][0], 1.0)
        self.assertAlmostEqual(curve[-1][1], 0.5)

    def test_curve_coverage_is_monotonic(self):
        conf = [0.5] * 10
        corr = [1] * 5 + [0] * 5
        curve = risk_coverage_curve(conf, corr)
        covs = [c for c, _ in curve]
        self.assertEqual(covs, sorted(covs))
        self.assertAlmostEqual(covs[-1], 1.0)

    def test_optimal_aurc_all_correct_is_zero(self):
        self.assertEqual(optimal_aurc(5, 5), 0.0)

    def test_optimal_aurc_all_wrong_is_one(self):
        self.assertAlmostEqual(optimal_aurc(3, 0), 1.0)

    def test_empty_inputs(self):
        self.assertEqual(risk_coverage_curve([], []), [])
        self.assertEqual(aurc([]), 0.0)
        self.assertEqual(optimal_aurc(0, 0), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            risk_coverage_curve([0.5, 0.4], [1])

    def test_n_points_subsamples_curve(self):
        conf = [i / 100 for i in range(100)]
        corr = [1] * 50 + [0] * 50
        full = risk_coverage_curve(conf, corr)
        sparse = risk_coverage_curve(conf, corr, n_points=10)
        self.assertLess(len(sparse), len(full))
        self.assertAlmostEqual(sparse[-1][1], full[-1][1], places=6)


class TestCalibration(unittest.TestCase):
    def test_perfect_calibration_ece_zero(self):
        conf = [1.0] * 5 + [0.0] * 5
        corr = [1] * 5 + [0] * 5
        self.assertAlmostEqual(expected_calibration_error(conf, corr), 0.0, places=6)

    def test_overconfidence_raises_ece(self):
        conf = [1.0] * 10
        corr = [1] * 5 + [0] * 5  # says 100% but only 50% right
        self.assertGreater(expected_calibration_error(conf, corr), 0.4)

    def test_brier_bounds(self):
        self.assertAlmostEqual(brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(brier_score([1.0, 1.0], [0, 0]), 1.0)

    def test_brier_penalises_confident_errors(self):
        confident_wrong = brier_score([0.95], [0])
        unsure_wrong = brier_score([0.5], [0])
        self.assertGreater(confident_wrong, unsure_wrong)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([0.5], [1, 0])
        with self.assertRaises(ValueError):
            brier_score([0.5], [1, 0])

    def test_report_keys_and_consistency(self):
        conf = [0.9, 0.8, 0.4, 0.2]
        corr = [1, 1, 0, 0]
        rep = calibration_report(conf, corr)
        for key in ("n", "accuracy", "ece", "brier", "aurc", "optimal_aurc",
                    "eaurc", "mean_confidence"):
            self.assertIn(key, rep)
        self.assertEqual(rep["n"], 4)
        self.assertAlmostEqual(rep["accuracy"], 0.5)
        self.assertAlmostEqual(rep["eaurc"], rep["aurc"] - rep["optimal_aurc"], places=5)

    def test_report_empty(self):
        rep = calibration_report([], [])
        self.assertEqual(rep["n"], 0)
        self.assertEqual(rep["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
