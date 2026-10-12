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
from unittest import mock

import numpy as np
from scipy import stats

from scripts.statistical_evaluation import (
    CORRECTION_METHODS,
    DEFAULT_CORRECTION,
    apply_multiple_testing_correction,
    benjamini_hochberg,
    bonferroni,
    build_comparison,
    cohens_d_paired,
    cohens_d_pooled,
    compare_metric,
    format_mean_std,
    load_results,
    mean_std_ci,
    multipletests_adjust,
    normalise,
    ordered_metrics,
    paired_t_test,
    shapiro_normality,
    significance_marker,
    to_csv,
    to_markdown,
    wilcoxon_signed_rank,
    write_artifacts,
)
from src.utils import DETERMINISM_LOGGER_NAME, set_global_seed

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


class TestDualReporting(unittest.TestCase):
    """Both the parametric and non-parametric tests must be reported together."""

    def test_both_tests_present_with_stats_and_pvalues(self):
        tr = [0.300, 0.312, 0.288, 0.306, 0.293]
        bl = [0.201, 0.209, 0.191, 0.204, 0.197]
        cmp = compare_metric(tr, bl)
        for key in ("t", "p_two_sided", "p_one_sided"):
            self.assertIn(key, cmp["paired_t"])
        for key in ("statistic", "p_two_sided", "p_one_sided"):
            self.assertIn(key, cmp["wilcoxon"])
        self.assertEqual(cmp["n"], 5)

    def test_primary_and_secondary_are_complementary(self):
        cmp = compare_metric([0.3, 0.31, 0.29, 0.305, 0.295],
                             [0.2, 0.21, 0.19, 0.205, 0.195])
        self.assertIn(cmp["primary_test"], ("paired_t", "wilcoxon"))
        self.assertEqual({cmp["primary_test"], cmp["secondary_test"]},
                         {"paired_t", "wilcoxon"})

    def test_non_normal_diffs_make_wilcoxon_primary(self):
        # A single large outlier makes the paired differences strongly non-normal.
        out = shapiro_normality([0.0, 0.01, 0.02, 0.03, 0.80])
        self.assertFalse(out["normal"])
        cmp = compare_metric([0.10, 0.11, 0.12, 0.13, 0.90],
                             [0.10, 0.10, 0.10, 0.10, 0.10])
        self.assertEqual(cmp["primary_test"], "wilcoxon")
        self.assertEqual(cmp["secondary_test"], "paired_t")

    def test_low_power_note_at_n5(self):
        cmp = compare_metric([0.2, 0.25, 0.22, 0.21, 0.24],
                             [0.19, 0.20, 0.18, 0.21, 0.20])
        self.assertIsNotNone(cmp["power_note"])
        self.assertIn("low power", cmp["power_note"].lower())
        self.assertTrue(cmp["normality"]["low_power"])

    def test_no_power_note_above_n5(self):
        cmp = compare_metric([0.2, 0.25, 0.22, 0.21, 0.24, 0.23],
                             [0.19, 0.20, 0.18, 0.21, 0.20, 0.19])
        self.assertIsNone(cmp["power_note"])
        self.assertFalse(cmp["normality"]["low_power"])


class TestMultipleTestingCorrection(unittest.TestCase):
    def test_bh_hand_computed(self):
        np.testing.assert_allclose(benjamini_hochberg([0.005, 0.02, 0.03]),
                                   [0.015, 0.03, 0.03], rtol=1e-9)

    def test_bh_is_monotone_step_up(self):
        # p*m/i is 0.04 then 0.03; the step-up adjustment makes both 0.03.
        np.testing.assert_allclose(benjamini_hochberg([0.02, 0.03]),
                                   [0.03, 0.03], rtol=1e-9)

    def test_bh_matches_statsmodels(self):
        try:
            from statsmodels.stats.multitest import multipletests
        except ImportError:  # pragma: no cover - optional dependency
            self.skipTest("statsmodels not installed")
        p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212]
        np.testing.assert_allclose(benjamini_hochberg(p),
                                   multipletests(p, method="fdr_bh")[1],
                                   atol=1e-12)

    def test_bonferroni_hand_computed(self):
        np.testing.assert_allclose(bonferroni([0.005, 0.02, 0.03]),
                                   [0.015, 0.06, 0.09], rtol=1e-9)

    def test_bonferroni_caps_at_one(self):
        np.testing.assert_allclose(bonferroni([0.5, 0.6, 0.7]),
                                   [1.0, 1.0, 1.0], rtol=1e-9)

    def test_bonferroni_matches_statsmodels(self):
        try:
            from statsmodels.stats.multitest import multipletests
        except ImportError:  # pragma: no cover - optional dependency
            self.skipTest("statsmodels not installed")
        p = [0.001, 0.008, 0.039, 0.041]
        np.testing.assert_allclose(bonferroni(p),
                                   multipletests(p, method="bonferroni")[1],
                                   atol=1e-12)

    def test_none_is_identity(self):
        out = multipletests_adjust([0.01, 0.2], method="none")
        self.assertEqual(out["adjusted"], [0.01, 0.2])
        self.assertEqual(out["backend"], "none")
        self.assertTrue(out["reject"][0])    # 0.01 < alpha
        self.assertFalse(out["reject"][1])   # 0.2 >= alpha

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            multipletests_adjust([0.1], method="holm")

    def test_fdr_is_never_more_conservative_than_bonferroni(self):
        p = [0.01, 0.02, 0.03, 0.04]
        bh, bf = benjamini_hochberg(p), bonferroni(p)
        for b, c in zip(bh, bf):
            self.assertLessEqual(b, c + 1e-12)

    def test_correction_updates_markers_and_verdict(self):
        # Minimal comparison dicts; apply_multiple_testing_correction only needs
        # the raw p-values plus meets_direction / meets_noise.
        comps = {
            "A": {"p_two_sided": 0.03, "p_one_sided": 0.03,
                  "meets_direction": True, "meets_noise": True},
            "B": {"p_two_sided": 0.02, "p_one_sided": 0.02,
                  "meets_direction": True, "meets_noise": True},
        }
        info = apply_multiple_testing_correction(comps, method="bonferroni",
                                                 alpha=0.05)
        self.assertEqual(info["correction"], "bonferroni")
        self.assertEqual(info["n_tests"], 2)
        # A: raw p=0.03 is significant, but 0.03*2=0.06 is not -> star removed.
        self.assertAlmostEqual(comps["A"]["p_one_sided_adjusted"], 0.06, places=6)
        self.assertEqual(comps["A"]["marker"], "")
        self.assertFalse(comps["A"]["substantiated"])
        self.assertIn("bonferroni", comps["A"]["reason"])
        # B: 0.02*2=0.04 -> still significant.
        self.assertEqual(comps["B"]["marker"], "*")
        self.assertTrue(comps["B"]["substantiated"])

    def test_build_comparison_applies_default_fdr(self):
        results = {
            "proposed": {s: {"EM": 0.30 + 0.001 * i} for i, s in enumerate(range(5))},
            "vanilla_dpo": {s: {"EM": 0.20 + 0.001 * i} for i, s in enumerate(range(5))},
        }
        cmp = build_comparison(results, "proposed", "vanilla_dpo")
        self.assertEqual(cmp["correction"]["correction"], DEFAULT_CORRECTION)
        self.assertEqual(cmp["correction"]["n_tests"], 1)
        self.assertIn("p_one_sided_adjusted", cmp["comparisons"]["EM"])

    def test_raw_markers_are_preserved(self):
        comps = {
            "A": {"p_two_sided": 0.03, "p_one_sided": 0.03, "meets_direction": True,
                  "meets_noise": True, "marker_raw": "*", "marker_two_sided_raw": "*"},
            "B": {"p_two_sided": 0.02, "p_one_sided": 0.02, "meets_direction": True,
                  "meets_noise": True, "marker_raw": "*", "marker_two_sided_raw": "*"},
        }
        apply_multiple_testing_correction(comps, method="bonferroni", alpha=0.05)
        # Raw markers are untouched; only the adjusted markers move.
        self.assertEqual(comps["A"]["marker_two_sided_raw"], "*")
        self.assertEqual(comps["A"]["marker_two_sided"], "")
        self.assertEqual(comps["B"]["marker_two_sided_raw"], "*")
        self.assertEqual(comps["B"]["marker_two_sided"], "*")

    def test_correction_methods_registry(self):
        self.assertIn("fdr_bh", CORRECTION_METHODS)
        self.assertIn("bonferroni", CORRECTION_METHODS)
        self.assertIn("none", CORRECTION_METHODS)


class TestDeterministicFallback(unittest.TestCase):
    """set_global_seed must warn (not crash) and honour the fallback toggle."""

    @staticmethod
    def _fake_torch(cuda: bool = False) -> mock.MagicMock:
        t = mock.MagicMock(name="torch")
        t.cuda.is_available.return_value = cuda
        return t

    def test_warn_only_determinism_applied(self):
        fake = self._fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake}):
            status = set_global_seed(42, deterministic=True,
                                     allow_non_deterministic_fallback=True)
        self.assertTrue(status["torch"])
        self.assertTrue(status["cudnn_deterministic"])
        self.assertFalse(status["cudnn_benchmark"])
        self.assertEqual(status["use_deterministic_algorithms"], "warn_only")
        fake.use_deterministic_algorithms.assert_called_once_with(True, warn_only=True)
        fake.set_warn_always.assert_called_once_with(True)

    def test_advisory_and_fallback_are_logged(self):
        fake = self._fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake}):
            with self.assertLogs(DETERMINISM_LOGGER_NAME, level="WARNING") as cm:
                set_global_seed(7, deterministic=True,
                                allow_non_deterministic_fallback=True)
        joined = "\n".join(cm.output)
        self.assertIn("10-30", joined)          # overhead advisory
        self.assertIn("fall back", joined)      # fallback notice

    def test_env_flag_enables_fallback(self):
        fake = self._fake_torch()
        with mock.patch.dict(os.environ, {"ALLOW_NON_DETERMINISTIC_FALLBACK": "1"}):
            with mock.patch.dict(sys.modules, {"torch": fake}):
                status = set_global_seed(42, deterministic=True)
        self.assertTrue(status["allow_non_deterministic_fallback"])
        fake.set_warn_always.assert_called_once_with(True)

    def test_fallback_off_by_default(self):
        fake = self._fake_torch()
        env = {k: v for k, v in os.environ.items()
               if k != "ALLOW_NON_DETERMINISTIC_FALLBACK"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.dict(sys.modules, {"torch": fake}):
                status = set_global_seed(42, deterministic=True)
        self.assertFalse(status["allow_non_deterministic_fallback"])
        fake.set_warn_always.assert_not_called()

    def test_determinism_disabled_logs_no_advisory(self):
        fake = self._fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake}):
            with self.assertNoLogs(DETERMINISM_LOGGER_NAME, level="WARNING"):
                status = set_global_seed(42, deterministic=False)
        self.assertIsNone(status["cudnn_deterministic"])
        fake.use_deterministic_algorithms.assert_not_called()

    def test_runtime_error_does_not_crash(self):
        fake = self._fake_torch()
        fake.use_deterministic_algorithms.side_effect = RuntimeError("no det kernel")
        with mock.patch.dict(sys.modules, {"torch": fake}):
            status = set_global_seed(42, deterministic=True)
        self.assertEqual(status["use_deterministic_algorithms"], "unavailable")

    def test_type_error_falls_back_to_strict(self):
        fake = self._fake_torch()
        fake.use_deterministic_algorithms.side_effect = [TypeError("no kwarg"), None]
        with mock.patch.dict(sys.modules, {"torch": fake}):
            status = set_global_seed(42, deterministic=True)
        self.assertEqual(status["use_deterministic_algorithms"], "strict")

    def test_returns_status_without_torch(self):
        # ``None`` in sys.modules makes ``import torch`` raise ImportError, so this
        # is independent of whether torch is actually installed.
        with mock.patch.dict(sys.modules, {"torch": None}):
            status = set_global_seed(1)
        self.assertFalse(status["torch"])
        self.assertEqual(status["seed"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
