"""Unit tests for scripts/statistical_evaluation.py.

CPU-only: SciPy + NumPy, no torch/GPU. The paired *t*-test and Wilcoxon results
are checked against ``scipy.stats`` directly so the module cannot silently drift
from the reference implementation.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy import stats

from scripts.statistical_evaluation import (
    build_comparison,
    cohens_d_paired,
    cohens_d_pooled,
    compare_metric,
    format_mean_std,
    load_results,
    mean_std_ci,
    normalise,
    ordered_metrics,
    paired_t_test,
    significance_marker,
    to_csv,
    to_markdown,
    wilcoxon_signed_rank,
    write_artifacts,
)

FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "multiseed_synthetic.json"
)


class TestPairedT(unittest.TestCase):
    def test_matches_scipy_reference(self):
        x = [0.30, 0.31, 0.29, 0.305, 0.295]
        y = [0.20, 0.21, 0.19, 0.205, 0.195]
        out = paired_t_test(x, y)
        ref = stats.ttest_rel(x, y)
        self.assertAlmostEqual(out["t"], float(ref.statistic), places=6)
        self.assertAlmostEqual(out["p_two_sided"], float(ref.pvalue), places=6)
        self.assertAlmostEqual(out["delta"], 0.1, places=6)

    def test_one_sided_is_half_two_sided_when_positive(self):
        x = [0.30, 0.31, 0.29, 0.305, 0.295]
        y = [0.20, 0.21, 0.19, 0.205, 0.195]
        out = paired_t_test(x, y)
        self.assertGreater(out["t"], 0)
        self.assertAlmostEqual(out["p_one_sided"], out["p_two_sided"] / 2, places=6)

    def test_one_sided_high_when_negative(self):
        x = [0.10, 0.11, 0.09]
        y = [0.30, 0.31, 0.29]
        out = paired_t_test(x, y)
        self.assertLess(out["t"], 0)
        self.assertGreater(out["p_one_sided"], 0.5)

    def test_degenerate_inputs_not_significant(self):
        self.assertEqual(paired_t_test([0.9], [0.1])["p_two_sided"], 1.0)
        self.assertEqual(paired_t_test([0.5, 0.5], [0.5, 0.5])["p_two_sided"], 1.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            paired_t_test([0.1, 0.2], [0.1])


class TestWilcoxon(unittest.TestCase):
    def test_matches_scipy_reference(self):
        x = [0.30, 0.31, 0.29, 0.305, 0.295, 0.30]
        y = [0.20, 0.21, 0.19, 0.205, 0.195, 0.20]
        out = wilcoxon_signed_rank(x, y)
        ref = stats.wilcoxon(x, y, alternative="two-sided")
        self.assertAlmostEqual(out["statistic"], float(ref.statistic), places=6)
        self.assertAlmostEqual(out["p_two_sided"], float(ref.pvalue), places=6)

    def test_all_zero_diffs(self):
        a = [0.2, 0.3, 0.4]
        out = wilcoxon_signed_rank(a, list(a))
        self.assertEqual(out["p_two_sided"], 1.0)


class TestMeanStdCI(unittest.TestCase):
    def test_known_values(self):
        out = mean_std_ci([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(out["mean"], 2.5)
        self.assertAlmostEqual(out["std"], (5.0 / 3.0) ** 0.5, places=6)
        self.assertEqual(out["n"], 4)
        self.assertLess(out["ci_low"], out["mean"])
        self.assertGreater(out["ci_high"], out["mean"])

    def test_t_ci_matches_scipy(self):
        vals = [0.2, 0.25, 0.22, 0.21, 0.24]
        out = mean_std_ci(vals, ci="t")
        arr = np.asarray(vals)
        half = stats.t.ppf(0.975, df=len(vals) - 1) * arr.std(ddof=1) / np.sqrt(len(vals))
        self.assertAlmostEqual(out["ci_low"], float(arr.mean() - half), places=5)
        self.assertAlmostEqual(out["ci_high"], float(arr.mean() + half), places=5)

    def test_bootstrap_ci_brackets_mean(self):
        vals = [0.2, 0.25, 0.22, 0.21, 0.24, 0.23]
        out = mean_std_ci(vals, ci="bootstrap", n_resamples=2000, seed=1)
        self.assertLessEqual(out["ci_low"], out["mean"])
        self.assertGreaterEqual(out["ci_high"], out["mean"])
        self.assertEqual(out["ci_method"], "bootstrap")

    def test_single_value_collapses(self):
        out = mean_std_ci([0.7])
        self.assertEqual(out["std"], 0.0)
        self.assertEqual(out["ci_low"], out["ci_high"])


class TestEffectSize(unittest.TestCase):
    def test_paired_dz(self):
        self.assertAlmostEqual(cohens_d_paired([0.1, 0.1, 0.1]), 0.0)

    def test_paired_dz_large(self):
        self.assertGreater(cohens_d_paired([0.4, 0.5, 0.6]), 2.0)

    def test_pooled_d_zero_variance(self):
        self.assertEqual(cohens_d_pooled([0.5, 0.5], [0.5, 0.5]), 0.0)


class TestMarkers(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(significance_marker(0.20), "")
        self.assertEqual(significance_marker(0.04), "*")
        self.assertEqual(significance_marker(0.009), "**")
        self.assertEqual(significance_marker(None), "")

    def test_format(self):
        self.assertEqual(format_mean_std(0.217, 0.008), "0.217 ± 0.008")
        self.assertEqual(format_mean_std(0.217, 0.008, "*"), "0.217 ± 0.008*")


class TestCompareMetric(unittest.TestCase):
    def test_strong_consistent_gain_is_substantiated(self):
        # Realistic per-seed spread: the paired differences are noisy, not constant.
        tr = [0.300, 0.312, 0.288, 0.306, 0.293]
        bl = [0.201, 0.209, 0.191, 0.204, 0.197]
        cmp = compare_metric(tr, bl)
        self.assertTrue(cmp["substantiated"])
        self.assertLess(cmp["p_one_sided"], 0.05)
        self.assertIn(cmp["marker"], ("*", "**"))

    def test_null_effect_not_substantiated(self):
        a = [0.2, 0.3, 0.4, 0.25, 0.35]
        cmp = compare_metric(a, list(a))
        self.assertFalse(cmp["substantiated"])
        self.assertEqual(cmp["marker"], "")

    def test_regression_is_flagged(self):
        tr = [0.100, 0.104, 0.097, 0.103, 0.099]
        bl = [0.205, 0.198, 0.203, 0.201, 0.196]
        cmp = compare_metric(tr, bl)
        self.assertFalse(cmp["substantiated"])
        self.assertLess(cmp["delta"], 0.0)
        self.assertTrue(cmp["significant_05"])

    def test_paired_uses_only_shared_values(self):
        cmp = compare_metric([0.3, 0.4], [0.2, 0.3])
        self.assertEqual(cmp["treatment"]["n"], 2)


class TestBuildComparison(unittest.TestCase):
    def test_shared_seeds_only(self):
        results = {
            "proposed": {42: {"EM": 0.3}, 1337: {"EM": 0.3}, 2024: {"EM": 0.3}},
            "vanilla_dpo": {42: {"EM": 0.2}, 1337: {"EM": 0.2}},
        }
        cmp = build_comparison(results, "proposed", "vanilla_dpo")
        self.assertEqual(cmp["n_seeds"], 2)
        self.assertIn("EM", cmp["comparisons"])

    def test_missing_arm_raises(self):
        with self.assertRaises(KeyError):
            build_comparison({"a": {42: {"EM": 0.1}}}, "a", "b")

    def test_verdict_trade_off(self):
        # F1 improves significantly while Refusal_F1 regresses significantly.
        # Noisy per-seed values (never perfectly constant) so the paired test is
        # well-defined and Shapiro does not flip the primary test.
        results = {
            "proposed": {
                42: {"F1": 0.400, "Refusal_F1": 0.100},
                1337: {"F1": 0.420, "Refusal_F1": 0.120},
                2024: {"F1": 0.410, "Refusal_F1": 0.090},
                7: {"F1": 0.390, "Refusal_F1": 0.110},
                99: {"F1": 0.415, "Refusal_F1": 0.105},
            },
            "vanilla_dpo": {
                42: {"F1": 0.300, "Refusal_F1": 0.300},
                1337: {"F1": 0.310, "Refusal_F1": 0.310},
                2024: {"F1": 0.295, "Refusal_F1": 0.295},
                7: {"F1": 0.305, "Refusal_F1": 0.305},
                99: {"F1": 0.290, "Refusal_F1": 0.290},
            },
        }
        cmp = build_comparison(results, "proposed", "vanilla_dpo")
        self.assertEqual(cmp["claim_verdict"], "trade-off")
        self.assertIn("F1", cmp["substantiated_metrics"])
        self.assertIn("Refusal_F1", cmp["contradicted_metrics"])


class TestOrdering(unittest.TestCase):
    def test_canonical_then_extra(self):
        self.assertEqual(ordered_metrics(["AUROC", "EM", "zzz"]),
                         ["EM", "AUROC", "zzz"])


class TestArtifacts(unittest.TestCase):
    def setUp(self):
        self.payload_in = load_results(FIXTURE)
        self.results = normalise(self.payload_in)

    def test_write_artifacts(self):
        comparison = build_comparison(self.results, "proposed", "vanilla_dpo")
        payload = {"generated_at": "2026-01-01T00:00:00+00:00",
                   "provenance": {"synthetic_example": True,
                                  "input_results_file": FIXTURE,
                                  "input_sha256": "0" * 64},
                   "raw_per_seed": self.payload_in["results"], **comparison}
        with tempfile.TemporaryDirectory() as d:
            paths = write_artifacts(payload, self.results, d)
            for p in paths.values():
                self.assertTrue(os.path.exists(p), p)
            with open(paths["json"], "r", encoding="utf-8") as fh:
                out = json.load(fh)
            self.assertEqual(out["n_seeds"], 5)
            self.assertIn("EM", out["comparisons"])
            self.assertIn("raw_per_seed", out)
            with open(paths["report"], "r", encoding="utf-8") as fh:
                md = fh.read()
            self.assertIn("Verdict", md)
            self.assertIn("synthetic", md)

    def test_csv_shape(self):
        csv_text = to_csv(self.results)
        rows = [r for r in csv_text.strip().splitlines() if r]
        # header + 2 configs * 5 seeds * 4 metrics
        self.assertEqual(len(rows), 1 + 2 * 5 * 4)
        self.assertTrue(rows[0].startswith("config,seed,metric,value"))

    def test_markdown_has_mean_std(self):
        comparison = build_comparison(self.results, "proposed", "vanilla_dpo")
        payload = {"generated_at": "t", "provenance": {},
                   "raw_per_seed": self.payload_in["results"], **comparison}
        md = to_markdown(payload)
        self.assertIn("±", md)
        self.assertIn("Cohen", md)


class TestCli(unittest.TestCase):
    def test_module_runs_on_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            proc = subprocess.run(
                [sys.executable, "-m", "scripts.statistical_evaluation",
                 "--results", FIXTURE, "--proposed", "proposed",
                 "--baseline", "vanilla_dpo", "--out-dir", d, "--synthetic"],
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            json_path = os.path.join(d, "multi_seed_comparison.json")
            self.assertTrue(os.path.exists(json_path))
            with open(json_path, "r", encoding="utf-8") as fh:
                out = json.load(fh)
            self.assertTrue(out["provenance"]["synthetic_example"])
            self.assertIn("_WARNING", out)
            self.assertIn("Verdict", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
