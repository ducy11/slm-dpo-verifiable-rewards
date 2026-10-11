"""Unit tests for evaluation/statistics.py (CPU only, no torch)."""
import math
import unittest

from evaluation.statistics import (
    DEFAULT_SEEDS,
    aggregate,
    cohens_d,
    compare_arms,
    mean_std,
    paired_bootstrap_test,
    significance_gate,
    student_t_sf,
    welch_t_test,
)


class TestStudentT(unittest.TestCase):
    def test_t_zero_is_half(self):
        self.assertAlmostEqual(student_t_sf(0.0, 10), 0.5)

    def test_cauchy_df_one(self):
        # df=1 is the Cauchy: P(T > 1) = 0.5 - atan(1)/pi = 0.25.
        self.assertAlmostEqual(student_t_sf(1.0, 1), 0.25, places=6)

    def test_two_sided_p_at_critical_value(self):
        # df=10, t=2.228 is the 5 % two-sided critical value -> sf = 0.025.
        self.assertAlmostEqual(student_t_sf(2.228, 10), 0.025, places=4)

    def test_symmetry(self):
        self.assertAlmostEqual(
            student_t_sf(-2.0, 7) + student_t_sf(2.0, 7), 1.0, places=9
        )

    def test_large_t_is_tiny(self):
        self.assertLess(student_t_sf(20.0, 5), 1e-4)

    def test_degenerate_df_falls_back_to_normal(self):
        # sf(1.96) ~ 0.025 for the standard normal.
        self.assertAlmostEqual(student_t_sf(1.959964, 0), 0.025, places=4)


class TestMeanStd(unittest.TestCase):
    def test_known_values(self):
        out = mean_std([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(out["mean"], 2.5)
        self.assertAlmostEqual(out["std"], math.sqrt(5.0 / 3.0), places=6)
        self.assertEqual(out["n"], 4)
        self.assertLess(out["ci_low"], out["mean"])
        self.assertGreater(out["ci_high"], out["mean"])

    def test_single_value_has_no_spread(self):
        out = mean_std([0.7])
        self.assertEqual(out["std"], 0.0)
        self.assertEqual(out["ci_low"], out["ci_high"])

    def test_empty(self):
        self.assertEqual(mean_std([])["n"], 0)

    def test_cohens_d_zero_variance(self):
        self.assertEqual(cohens_d([0.5, 0.5], [0.5, 0.5]), 0.0)

    def test_cohens_d_large_effect(self):
        self.assertGreater(cohens_d([0.9, 0.9, 0.9], [0.1, 0.1, 0.1]), 5.0)


class TestWelch(unittest.TestCase):
    def test_clear_effect_is_significant(self):
        tr = [0.30, 0.31, 0.29, 0.305, 0.295]
        bl = [0.20, 0.21, 0.19, 0.205, 0.195]
        out = welch_t_test(tr, bl)
        self.assertAlmostEqual(out["delta"], 0.1, places=6)
        self.assertLess(out["p_value"], 0.01)

    def test_identical_arms_not_significant(self):
        a = [0.2, 0.3, 0.4]
        self.assertEqual(welch_t_test(a, list(a))["p_value"], 1.0)

    def test_single_sample_is_not_significant(self):
        self.assertEqual(welch_t_test([0.9], [0.1])["p_value"], 1.0)


class TestPairedBootstrap(unittest.TestCase):
    def test_consistent_positive_delta_is_significant(self):
        tr = [0.30, 0.31, 0.29, 0.305, 0.295, 0.30]
        bl = [0.20, 0.21, 0.19, 0.205, 0.195, 0.20]
        out = paired_bootstrap_test(tr, bl, n_resamples=2000, seed=1)
        self.assertGreater(out["delta"], 0.0)
        self.assertLess(out["p_value"], 0.05)
        self.assertGreater(out["ci_low"], 0.0)

    def test_zero_delta_is_not_significant(self):
        a = [0.2, 0.3, 0.4, 0.25]
        out = paired_bootstrap_test(a, list(a), n_resamples=1000, seed=2)
        self.assertEqual(out["p_value"], 1.0)

    def test_deterministic_for_fixed_seed(self):
        tr = [0.3, 0.4, 0.35, 0.33]
        bl = [0.2, 0.25, 0.22, 0.21]
        a = paired_bootstrap_test(tr, bl, n_resamples=500, seed=7)
        b = paired_bootstrap_test(tr, bl, n_resamples=500, seed=7)
        self.assertEqual(a, b)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_test([0.1, 0.2], [0.1])


class TestGate(unittest.TestCase):
    def test_below_seed_noise_rejected(self):
        g = significance_gate(delta=0.006, sigma_seed=0.01, p_value=0.001)
        self.assertFalse(g["significant"])
        self.assertEqual(g["reason"], "below seed noise")

    def test_significant_and_large_accepted(self):
        g = significance_gate(delta=0.05, sigma_seed=0.01, p_value=0.001)
        self.assertTrue(g["significant"])

    def test_significant_but_p_too_large_rejected(self):
        g = significance_gate(delta=0.05, sigma_seed=0.01, p_value=0.2)
        self.assertFalse(g["significant"])
        self.assertFalse(g["meets_p"])

    def test_practical_floor(self):
        g = significance_gate(delta=0.05, sigma_seed=0.01, p_value=0.001,
                              min_effect=0.1)
        self.assertFalse(g["significant"])
        self.assertEqual(g["reason"], "below practical floor")


class TestAggregateAndCompare(unittest.TestCase):
    def test_aggregate_union_of_metrics(self):
        per_seed = {
            42: {"EM": 0.2, "F1": 0.4},
            1337: {"EM": 0.3, "F1": 0.5, "AUROC": 0.6},
        }
        agg = aggregate(per_seed)
        self.assertEqual(agg["EM"]["n"], 2)
        self.assertEqual(agg["AUROC"]["n"], 1)
        self.assertAlmostEqual(agg["EM"]["mean"], 0.25)

    def test_compare_arms_end_to_end(self):
        results = {
            "proposed": {s: {"EM": 0.30 + 0.001 * i}
                         for i, s in enumerate(DEFAULT_SEEDS)},
            "vanilla_dpo": {s: {"EM": 0.20 + 0.001 * i}
                            for i, s in enumerate(DEFAULT_SEEDS)},
        }
        cmp = compare_arms(results, "proposed", "vanilla_dpo",
                           n_resamples=2000, bootstrap_seed=0)
        self.assertIn("EM", cmp)
        self.assertAlmostEqual(cmp["EM"]["treatment_mean"], 0.302, places=4)
        self.assertIn("welch", cmp["EM"])
        self.assertIn("bootstrap", cmp["EM"])
        self.assertIn("gate", cmp["EM"])

    def test_compare_arms_uses_only_shared_seeds(self):
        results = {
            "proposed": {42: {"EM": 0.3}, 1337: {"EM": 0.3}, 2024: {"EM": 0.3}},
            "vanilla_dpo": {42: {"EM": 0.2}, 1337: {"EM": 0.2}},
        }
        cmp = compare_arms(results, "proposed", "vanilla_dpo", n_resamples=100)
        self.assertEqual(cmp["EM"]["n_seeds"], 2)

    def test_missing_arm_raises(self):
        with self.assertRaises(KeyError):
            compare_arms({"a": {42: {"EM": 0.1}}}, "a", "b")


if __name__ == "__main__":
    unittest.main(verbosity=2)
