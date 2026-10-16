"""Unit tests for the calibration/leakage audits (CPU only, no model)."""
import unittest

from scripts.per_language_calibration import operating_point
from scripts.verifier_leakage_audit import separation


class TestOperatingPoint(unittest.TestCase):
    def test_perfect_separation(self):
        # probs 0.9/0.9 are above tau, 0.1/0.1 below; labels 1/1/0/0.
        out = operating_point([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], 0.5)
        self.assertEqual(out["precision"], 1.0)
        self.assertEqual(out["recall"], 1.0)
        self.assertEqual(out["f1"], 1.0)
        self.assertEqual(out["abstain_rate"], 0.5)

    def test_nothing_flagged_gives_zero_recall(self):
        out = operating_point([0.1, 0.2], [1, 1], 0.5)
        self.assertEqual(out["abstain_rate"], 0.0)
        self.assertEqual(out["recall"], 0.0)
        self.assertEqual(out["f1"], 0.0)

    def test_everything_flagged_precision_is_the_base_rate(self):
        out = operating_point([0.9, 0.9, 0.9, 0.9], [1, 1, 0, 0], 0.5)
        self.assertEqual(out["abstain_rate"], 1.0)
        self.assertEqual(out["precision"], 0.5)
        self.assertEqual(out["recall"], 1.0)

    def test_tau_is_recorded(self):
        self.assertEqual(operating_point([0.5], [1], 0.3495)["tau"], 0.3495)


class TestSeparation(unittest.TestCase):
    def test_chosen_always_higher(self):
        out = separation([(0.9, 0.1), (0.8, 0.2)])
        self.assertEqual(out["separation"], 1.0)
        self.assertEqual(out["ties"], 0)

    def test_ties_count_as_half(self):
        out = separation([(0.5, 0.5), (0.9, 0.1)])
        self.assertEqual(out["separation"], 0.75)
        self.assertEqual(out["ties"], 1)

    def test_reversed_pair_scores_zero(self):
        out = separation([(0.1, 0.9)])
        self.assertEqual(out["separation"], 0.0)
        self.assertAlmostEqual(out["mean_margin"], -0.8)

    def test_empty_is_safe(self):
        self.assertEqual(separation([])["n"], 0)


if __name__ == "__main__":
    unittest.main()
