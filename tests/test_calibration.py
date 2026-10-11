"""Unit tests for evaluation/calibration.py (CPU only, no torch)."""
import math
import unittest

import numpy as np

from evaluation.calibration import (
    apply_platt,
    apply_temperature,
    expected_cost,
    fit_platt,
    fit_temperature,
    fpr_at_tpr,
    logit,
    optimal_threshold_expected_cost,
    roc_curve,
    sigmoid,
    threshold_for_tpr,
)


class TestSigmoid(unittest.TestCase):
    def test_zero(self):
        self.assertAlmostEqual(float(sigmoid(np.array([0.0]))[0]), 0.5)

    def test_stable_for_large_negative(self):
        self.assertAlmostEqual(float(sigmoid(np.array([-1000.0]))[0]), 0.0)

    def test_logit_roundtrip(self):
        self.assertAlmostEqual(logit(float(sigmoid(np.array([1.3]))[0])), 1.3, places=6)


class TestTemperature(unittest.TestCase):
    def test_overconfident_wrong_gets_temperature_above_one(self):
        # Confident and half wrong -> NLL is minimised by shrinking confidence.
        logits = [3.0, -3.0, 3.0, -3.0]
        labels = [1, 0, 0, 1]
        self.assertGreater(fit_temperature(logits, labels), 1.0)

    def test_uninformative_stays_at_one(self):
        self.assertEqual(fit_temperature([0.0, 0.0, 0.0, 0.0], [1, 0, 1, 0]), 1.0)

    def test_apply_temperature_one_is_sigmoid(self):
        out = apply_temperature([2.0], 1.0)
        self.assertAlmostEqual(float(out[0]), float(sigmoid(np.array([2.0]))[0]))

    def test_calibration_does_not_increase_nll(self):
        logits = [3.0, -3.0, 3.0, -3.0]
        labels = np.array([1, 0, 0, 1])
        t = fit_temperature(logits, labels)
        p0 = sigmoid(np.array(logits))
        p1 = apply_temperature(logits, t)
        bce = lambda p: float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))
        self.assertLessEqual(bce(p1), bce(p0) + 1e-9)

    def test_empty(self):
        self.assertEqual(fit_temperature([], []), 1.0)


class TestPlatt(unittest.TestCase):
    def test_recovers_shrinkage(self):
        rng = np.random.default_rng(0)
        z = rng.normal(0, 1, 500)
        # True probability uses a shrunk slope (a=0.4).
        y = (rng.random(500) < 1 / (1 + np.exp(-0.4 * z))).astype(int)
        a, b = fit_platt(z, y, lr=0.5, steps=4000)
        self.assertLess(a, 1.0)

    def test_apply_platt_bounds(self):
        out = apply_platt([0.0], 1.0, 0.0)
        self.assertAlmostEqual(float(out[0]), 0.5)


class TestROC(unittest.TestCase):
    def test_separable_curve(self):
        fpr, tpr, thr = roc_curve([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
        self.assertEqual(fpr[0], 0.0)
        self.assertEqual(tpr[0], 0.0)
        self.assertAlmostEqual(float(tpr[-1]), 1.0)
        self.assertAlmostEqual(float(fpr[-1]), 1.0)

    def test_threshold_for_tpr_separable(self):
        sel = threshold_for_tpr([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], target_tpr=0.95)
        self.assertAlmostEqual(sel["tpr"], 1.0)
        self.assertAlmostEqual(sel["fpr"], 0.0)
        self.assertAlmostEqual(sel["tau"], 0.8, places=6)

    def test_fpr_at_tpr_wrapper(self):
        self.assertAlmostEqual(
            fpr_at_tpr([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], 0.95), 0.0
        )

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            roc_curve([0.5], [1, 0])


class TestCost(unittest.TestCase):
    def test_perfect_threshold_zero_cost(self):
        self.assertEqual(expected_cost([0.9, 0.1], [1, 0], 0.5), 0.0)

    def test_all_flagged_charges_false_positives(self):
        self.assertAlmostEqual(expected_cost([0.9, 0.1], [1, 0], -1.0), 0.5)

    def test_all_unflagged_charges_false_negatives(self):
        self.assertAlmostEqual(expected_cost([0.9, 0.1], [1, 0], 2.0), 0.5)

    def test_optimal_threshold_finds_zero_cost(self):
        sel = optimal_threshold_expected_cost([0.9, 0.1], [1, 0])
        self.assertEqual(sel["cost"], 0.0)
        self.assertLess(0.1, sel["tau"])
        self.assertLess(sel["tau"], 0.9)

    def test_asymmetric_costs_shift_threshold(self):
        # Non-separable data, so the optimal cost is non-zero and the cost ratio
        # actually moves the threshold.
        scores = [0.9, 0.6, 0.4, 0.1]
        labels = [1, 0, 1, 0]
        balanced = optimal_threshold_expected_cost(scores, labels)
        cheap_fp = optimal_threshold_expected_cost(scores, labels, cost_fp=0.1, cost_fn=1.0)
        # Cheap false positives -> abstain more aggressively (lower threshold).
        self.assertLess(cheap_fp["tau"], 0.5)
        self.assertLess(cheap_fp["cost"], balanced["cost"])

    def test_empty(self):
        self.assertEqual(expected_cost([], [], 0.5), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
