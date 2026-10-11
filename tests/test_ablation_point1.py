"""Unit tests for the Point-1 ablation evaluation and integrity helpers.

These cover the pure logic only -- no model, no GPU. The two metric groups that
carry the ablation's conclusions are tested here because they are easy to get
subtly wrong in a way that flatters the method:

* ``refusal_confusion`` must use BOTH halves of the split. A recall-only refusal
  metric (what ``evaluation/eval_all_baselines.py`` reports) gives a model that
  refuses everything a perfect score; precision is what catches that.
* ``extractive_metrics`` keeps the strict exact match separate from the repo's
  lenient overlap criterion, so a table can never silently mix the two.

The integrity helpers are tested too: they are the evidence that each ablation
arm actually ran the mechanism its label claims.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from evaluation.eval_ablation_point1 import (
    arm_fingerprint,
    cache_row_path,
    eval_cache_key,
    extractive_metrics,
    load_cached_row,
    normalize_answer,
    refusal_confusion,
    save_cached_row,
)
from scripts.check_ablation_integrity import (
    CSV_COLUMNS,
    MUST_MATCH_FIELDS,
    compare_variants,
    separation_matrix,
    series_values,
    write_csv,
)

VI_REFUSAL = ["không có thông tin"]


class TestNormalizeAnswer(unittest.TestCase):
    def test_strips_case_punctuation_and_articles(self):
        self.assertEqual(normalize_answer("The Paris."), "paris")
        self.assertEqual(normalize_answer("A dog!"), "dog")
        self.assertEqual(normalize_answer("  multiple   spaces "), "multiple spaces")

    def test_empty_and_none(self):
        self.assertEqual(normalize_answer(""), "")
        self.assertEqual(normalize_answer(None), "")

    def test_diacritics_preserved_and_case_folded(self):
        self.assertEqual(normalize_answer("Hồ Chí Minh"), "hồ chí minh")


class TestExtractiveMetrics(unittest.TestCase):
    def test_perfect_extraction_scores_one_on_all_three(self):
        out = extractive_metrics([{"chosen": "Paris"}], ["Paris"], is_chinese=False)
        self.assertEqual(out["extractive_em"], 1.0)
        self.assertEqual(out["extractive_acc"], 1.0)
        self.assertEqual(out["extractive_f1"], 1.0)

    def test_verbose_answer_keeps_acc_but_loses_exact_match(self):
        """The lenient criterion accepts a substring hit; strict EM must not."""
        out = extractive_metrics(
            [{"chosen": "Paris"}], ["I think Paris is the answer"], is_chinese=False)
        self.assertEqual(out["extractive_em"], 0.0)
        self.assertEqual(out["extractive_acc"], 1.0)
        self.assertAlmostEqual(out["extractive_f1"], 2 / 7, places=4)

    def test_wrong_answer_scores_zero(self):
        out = extractive_metrics([{"chosen": "Paris"}], ["London"], is_chinese=False)
        self.assertEqual(out["extractive_em"], 0.0)
        self.assertEqual(out["extractive_acc"], 0.0)
        self.assertEqual(out["extractive_f1"], 0.0)

    def test_empty_rows_return_none_not_zero(self):
        """An empty subset must read as 'not measured', never as a real 0.0."""
        out = extractive_metrics([], [], is_chinese=False)
        self.assertIsNone(out["extractive_em"])
        self.assertIsNone(out["extractive_acc"])
        self.assertIsNone(out["extractive_f1"])

    def test_averaged_over_multiple_rows(self):
        rows = [{"chosen": "Paris"}, {"chosen": "Berlin"}]
        out = extractive_metrics(rows, ["Paris", "Rome"], is_chinese=False)
        self.assertEqual(out["extractive_em"], 0.5)
        self.assertEqual(out["extractive_acc"], 0.5)

    def test_chinese_path_uses_keyword_overlap(self):
        out = extractive_metrics(
            [{"chosen": "北京是中国的首都"}], ["中国的首都是北京"], is_chinese=True)
        self.assertGreater(out["extractive_acc"], 0.0)


class TestRefusalConfusion(unittest.TestCase):
    def rows_and_responses(self, responses):
        rows = [{"is_impossible": True}, {"is_impossible": False}]
        return rows, responses

    def test_perfect_classifier_scores_one_everywhere(self):
        rows, responses = self.rows_and_responses(["không có thông tin", "Paris"])
        out = refusal_confusion(rows, responses, VI_REFUSAL)
        self.assertEqual((out["refusal_tp"], out["refusal_fp"]), (1, 0))
        self.assertEqual((out["refusal_fn"], out["refusal_tn"]), (0, 1))
        self.assertEqual(out["refusal_precision"], 1.0)
        self.assertEqual(out["refusal_recall"], 1.0)
        self.assertEqual(out["refusal_f1"], 1.0)

    def test_always_refusing_is_exposed_by_precision_not_recall(self):
        """The regression this metric exists to catch: recall alone says 1.0."""
        rows, responses = self.rows_and_responses(
            ["không có thông tin", "không có thông tin"])
        out = refusal_confusion(rows, responses, VI_REFUSAL)
        self.assertEqual(out["refusal_recall"], 1.0)
        self.assertEqual(out["refusal_precision"], 0.5)
        self.assertEqual(out["refusal_fp"], 1)
        self.assertLess(out["refusal_f1"], 0.7)

    def test_never_refusing_scores_zero(self):
        rows, responses = self.rows_and_responses(["Hà Nội", "Paris"])
        out = refusal_confusion(rows, responses, VI_REFUSAL)
        self.assertEqual(out["refusal_tp"], 0)
        self.assertEqual(out["refusal_fn"], 1)
        self.assertEqual(out["refusal_precision"], 0.0)
        self.assertEqual(out["refusal_recall"], 0.0)
        self.assertEqual(out["refusal_f1"], 0.0)

    def test_counts_always_sum_to_the_split_size(self):
        rows = [{"is_impossible": bool(i % 2)} for i in range(10)]
        responses = ["không có thông tin" if i % 3 == 0 else "answer"
                     for i in range(10)]
        out = refusal_confusion(rows, responses, VI_REFUSAL)
        total = (out["refusal_tp"] + out["refusal_fp"]
                 + out["refusal_fn"] + out["refusal_tn"])
        self.assertEqual(total, 10)

    def test_no_impossible_rows_gives_zero_recall_not_a_crash(self):
        # One false refusal, one true negative: precision 0.0, recall undefined->0.0.
        rows = [{"is_impossible": False}, {"is_impossible": False}]
        out = refusal_confusion(rows, ["không có thông tin", "Paris"], VI_REFUSAL)
        self.assertEqual(out["refusal_recall"], 0.0)
        self.assertEqual(out["refusal_precision"], 0.0)
        self.assertEqual(out["refusal_f1"], 0.0)

    def test_refusal_detected_inside_a_longer_sentence(self):
        rows = [{"is_impossible": True}]
        out = refusal_confusion(
            rows, ["Xin lỗi, không có thông tin trong đoạn văn."], VI_REFUSAL)
        self.assertEqual(out["refusal_tp"], 1)


def variant(**overrides):
    """A minimal but complete variant.json payload for the cross-arm diff."""
    base = {
        "lang": "vi", "config": "configs/dpo_config.yaml",
        "output_dir": "outputs/x", "margin_mode": "linear", "margin_w_min": 0.0,
        "margin_temperature": 0.2, "margin_normaliser": 0.77, "rpo_alpha": 1.0,
        "keep_degenerate": False, "n_train": 2163, "n_val": 260,
        "train_data": "data/preference/vr/vr_vi_dpo_train.jsonl",
        "val_data": "data/preference/vr/vr_vi_dpo_validation.jsonl",
    }
    base.update(overrides)
    return base


class TestCompareVariants(unittest.TestCase):
    def test_arms_differing_only_in_the_switches_pass(self):
        findings = compare_variants({
            "vanilla": variant(margin_mode="none", rpo_alpha=0.0,
                               margin_normaliser=1.0, output_dir="a"),
            "full": variant(margin_mode="linear", rpo_alpha=1.0,
                            margin_normaliser=0.77, output_dir="b"),
        })
        severities = {s for s, _ in findings}
        self.assertNotIn("FAIL", severities)

    def test_differing_training_data_is_a_failure(self):
        """Different data means the table is not an ablation at all."""
        findings = compare_variants({
            "a": variant(train_data="data/x.jsonl"),
            "b": variant(train_data="data/y.jsonl"),
        })
        self.assertTrue(any(s == "FAIL" and "train_data" in m for s, m in findings))

    def test_differing_sample_count_is_a_failure(self):
        findings = compare_variants({"a": variant(n_train=2163),
                                     "b": variant(n_train=1000)})
        self.assertTrue(any(s == "FAIL" and "n_train" in m for s, m in findings))

    def test_identical_margin_mode_warns_the_axis_is_not_ablated(self):
        findings = compare_variants({
            "a": variant(margin_mode="linear", output_dir="a"),
            "b": variant(margin_mode="linear", output_dir="b"),
        })
        self.assertTrue(any(s == "WARN" and "margin_mode" in m for s, m in findings))

    def test_single_arm_cannot_be_diffed(self):
        findings = compare_variants({"a": variant()})
        self.assertTrue(any(s == "WARN" for s, _ in findings))

    def test_every_required_field_is_actually_checked(self):
        findings = compare_variants({"a": variant(), "b": variant(output_dir="z")})
        mentioned = " ".join(m for _, m in findings)
        for field in MUST_MATCH_FIELDS:
            self.assertIn(field, mentioned)


class TestSeriesAndMatrix(unittest.TestCase):
    def test_series_values_skips_missing_and_non_numeric(self):
        history = [{"loss": 1.0}, {"loss": "nan-ish"}, {}, {"loss": 2.0}]
        self.assertEqual(series_values(history, "loss"), [1.0, 2.0])
        self.assertEqual(series_values(history, "nll_loss"), [])

    def test_separation_matrix_reflects_which_mechanism_logged(self):
        rows_by_arm = {
            "vanilla": [{"margin_weight_mean": None, "nll_loss": None,
                         "vr_margin_mean": 0.77}],
            "full": [{"margin_weight_mean": 0.9, "nll_loss": 0.6,
                      "vr_margin_mean": 0.77},
                     {"margin_weight_mean": 1.1, "nll_loss": 0.7,
                      "vr_margin_mean": 0.75}],
        }
        variants = {"vanilla": variant(margin_mode="none", rpo_alpha=0.0),
                    "full": variant(margin_mode="linear", rpo_alpha=1.0)}
        table = separation_matrix(["vanilla", "full"], rows_by_arm, variants)
        self.assertEqual(table[0][3:7], ["no", "no", "no", "yes"])
        self.assertEqual(table[1][3:7], ["yes", "yes", "yes", "yes"])

    def test_constant_weights_do_not_count_as_varying(self):
        """Guards the batch-size-1 degeneracy: all-1.0 weights are inert."""
        rows = [{"margin_weight_mean": 1.0, "nll_loss": None, "vr_margin_mean": 0.7}
                for _ in range(3)]
        table = separation_matrix(["arm"], {"arm": rows}, {"arm": variant()})
        self.assertEqual(table[0][3], "yes")   # logged
        self.assertEqual(table[0][4], "no")    # but never varies


class TestWriteCsv(unittest.TestCase):
    def test_csv_has_one_column_per_mechanism(self):
        rows = [{"arm": "full", "step": 1, "loss": 0.8, "margin_weight_mean": 1.1,
                 "nll_loss": 0.6, "vr_margin_mean": 0.77}]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "curves.csv")
            write_csv(path, rows)
            with open(path, encoding="utf-8") as f:
                parsed = list(csv.DictReader(f))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["margin_weight_mean"], "1.1")
        self.assertEqual(parsed[0]["nll_loss"], "0.6")
        self.assertIn("loss", CSV_COLUMNS)

    def test_missing_columns_become_empty_not_errors(self):
        """The vanilla arm logs no margin/nll columns at all."""
        rows = [{"arm": "vanilla", "step": 1, "loss": 0.7}]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "curves.csv")
            write_csv(path, rows)
            with open(path, encoding="utf-8") as f:
                parsed = list(csv.DictReader(f))
        self.assertEqual(parsed[0]["nll_loss"], "")
        self.assertEqual(parsed[0]["margin_weight_mean"], "")

    def test_json_roundtrip_of_a_variant_payload(self):
        payload = variant()
        self.assertEqual(json.loads(json.dumps(payload))["margin_mode"], "linear")


class TestResumeCompat(unittest.TestCase):
    """`--resume` must survive torch >= 2.6's `weights_only=True` default.

    Regression test for the crash that aborted Run A *after* its 8-minute
    reference precompute: transformers 4.45 calls `torch.load(rng_state.pth)`
    without `weights_only`, and the numpy RNG state inside it is rejected by the
    new default. It reads like an external kill, so it is pinned down here.
    """

    def _rng_state_file(self, directory):
        path = os.path.join(directory, "rng_state.pth")
        np.random.seed(0)
        state = np.random.get_state()
        torch.save({"numpy": state, "python": (3, 4, 5)}, path)
        return path, state

    def test_state_file_really_is_rejected_without_the_allowlist(self):
        """Proves the bug exists, in a fresh interpreter (allowlists are global)."""
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self._rng_state_file(tmp)
            code = (
                "import torch;"
                f"torch.load({path!r})"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=180
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Weights only load failed", proc.stderr + proc.stdout)

    def test_allowlist_makes_rng_state_loadable(self):
        from scripts.train_vr_dpo import allow_numpy_rng_state_load

        allow_numpy_rng_state_load()
        with tempfile.TemporaryDirectory() as tmp:
            path, state = self._rng_state_file(tmp)
            # weights_only=True is exactly what Trainer does by default now.
            loaded = torch.load(path, weights_only=True)
            self.assertEqual(loaded["numpy"][0], "MT19937")
            np.testing.assert_array_equal(loaded["numpy"][1], state[1])

    def test_helper_is_idempotent_and_tolerates_old_torch(self):
        from scripts.train_vr_dpo import allow_numpy_rng_state_load

        allow_numpy_rng_state_load()
        allow_numpy_rng_state_load()  # calling twice must not raise


class TestEvalCache(unittest.TestCase):
    """The per-(arm, dataset) cache that makes the ~80 min eval resumable.

    Getting a key wrong here would silently mix rows measured under different
    conditions into one table, so every rejection path is tested.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def key(self, **overrides):
        base = dict(arm_key="ablation_vi_vanilla_dpo", fingerprint="adapter:10:123",
                    dataset="ViQuAD", max_samples=0)
        base.update(overrides)
        return eval_cache_key(**base)

    def test_round_trip(self):
        path = cache_row_path(self.dir, "ablation_vi_vanilla_dpo", "ViQuAD")
        key = self.key()
        row = {"exact_match": 0.25, "n_answerable": 100, "n_impossible": 30}
        save_cached_row(path, key, row)
        self.assertEqual(load_cached_row(path, key), row)

    def test_no_temp_file_left_behind(self):
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        save_cached_row(path, self.key(arm_key="arm"), {"f1": 0.5})
        self.assertEqual(os.listdir(self.dir), [os.path.basename(path)])

    def test_missing_file_is_a_miss(self):
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        self.assertIsNone(load_cached_row(path, self.key(arm_key="arm")))

    def test_retrained_arm_is_a_miss(self):
        """Size/mtime change on retrain, so old rows must not be reused."""
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        save_cached_row(path, self.key(arm_key="arm"), {"f1": 0.5})
        self.assertIsNone(load_cached_row(path, self.key(arm_key="arm", fingerprint="adapter:20:456")))

    def test_different_dataset_is_a_miss(self):
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        save_cached_row(path, self.key(arm_key="arm"), {"f1": 0.5})
        self.assertIsNone(load_cached_row(path, self.key(arm_key="arm", dataset="SQuAD")))

    def test_max_samples_is_part_of_the_key(self):
        """A truncated row must never pass as a full-split row."""
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        save_cached_row(path, self.key(arm_key="arm", max_samples=20), {"f1": 0.5})
        self.assertIsNone(load_cached_row(path, self.key(arm_key="arm", max_samples=0)))

    def test_corrupt_file_is_a_miss(self):
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertIsNone(load_cached_row(path, self.key(arm_key="arm")))

    def test_non_dict_row_is_a_miss(self):
        path = cache_row_path(self.dir, "arm", "ViQuAD")
        key = self.key(arm_key="arm")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"key": key, "row": [1, 2, 3]}, f)
        self.assertIsNone(load_cached_row(path, key))

    def test_base_arm_fingerprint(self):
        self.assertEqual(arm_fingerprint(None), "base")

    def test_fingerprint_tracks_the_adapter_file(self):
        d = os.path.join(self.dir, "final")
        os.makedirs(d)
        path = os.path.join(d, "adapter_model.safetensors")
        with open(path, "wb") as f:
            f.write(b"x" * 10)
        first = arm_fingerprint(d)
        self.assertIn("adapter_model.safetensors:10:", first)
        with open(path, "wb") as f:
            f.write(b"x" * 20)
        self.assertNotEqual(first, arm_fingerprint(d))

    def test_missing_adapter_reports_missing(self):
        self.assertEqual(arm_fingerprint(self.dir), "missing")

    def test_cache_path_is_per_arm_and_dataset(self):
        a = cache_row_path(self.dir, "arm_a", "ViQuAD")
        b = cache_row_path(self.dir, "arm_a", "SQuAD")
        c = cache_row_path(self.dir, "arm_b", "ViQuAD")
        self.assertEqual(len({a, b, c}), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
