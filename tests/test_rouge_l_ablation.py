"""Tests for the generation-cached ROUGE-L ablation driver (CPU only).

The cache is the reason a metric change no longer costs a GPU re-run, so its
invalidation rules are the part worth pinning down: a stale response set must
never be scored as if it belonged to the current weights.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from scripts import rouge_l_ablation as rl


class TestJobMapping(unittest.TestCase):
    def test_known_datasets_resolve(self):
        path, lang, refusal = rl.dataset_spec("DuReader")
        self.assertTrue(path.endswith("zh_dpo_test.jsonl"))
        self.assertEqual(lang, "zh")
        self.assertEqual(refusal, "没有相关信息")

    def test_unknown_dataset_raises(self):
        with self.assertRaises(KeyError):
            rl.dataset_spec("NotARealSplit")

    def test_every_dataset_has_an_adapter_root(self):
        for name, _path, _lang, _refusal in rl.DATASETS:
            self.assertIn(name, rl.DATASET_ROOT)

    def test_language_and_root_agree(self):
        # A language must never be scored with an adapter trained on another one.
        for name, root in rl.DATASET_ROOT.items():
            _path, lang, _refusal = rl.dataset_spec(name)
            if lang == "zh":
                self.assertIn("zh", root)
            else:
                self.assertNotIn("_zh", root)

    def test_tag_is_unique_per_job(self):
        tags = {rl.tag_for(arm, root, 42, "DuReader")
                for arm, root in rl.ARM_ROOTS}
        self.assertEqual(len(tags), len(rl.ARM_ROOTS))

    def test_base_tag_has_no_root(self):
        self.assertEqual(rl.tag_for("base", None, 0, "ViQuAD"),
                         "base__base__s0__ViQuAD")


class TestOrderedSplit(unittest.TestCase):
    """The ordering that a misalignment bug hid: it must match ``evaluate_arm``."""

    def _rows(self):
        return [{"is_impossible": False, "prompt": "a1"},
                {"is_impossible": True, "prompt": "i1"},
                {"is_impossible": False, "prompt": "a2"},
                {"is_impossible": True, "prompt": "i2"}]

    def test_answerable_come_first(self):
        ordered = rl.ordered_split(self._rows())
        self.assertEqual([r["prompt"] for r in ordered],
                         ["a1", "a2", "i1", "i2"])

    def test_max_samples_truncates_each_half(self):
        ordered = rl.ordered_split(self._rows(), 1)
        self.assertEqual([r["prompt"] for r in ordered], ["a1", "i1"])

    def test_empty_input(self):
        self.assertEqual(rl.ordered_split([]), [])


class TestCacheKey(unittest.TestCase):
    def test_key_records_every_dependency(self):
        key = rl.cache_key("checkpoints/multiseed/margin_only_s42/final",
                           "ViQuAD", "vi", 64, None)
        self.assertEqual(key["dataset"], "ViQuAD")
        self.assertEqual(key["lang"], "vi")
        self.assertEqual(key["max_new_tokens"], 64)
        self.assertEqual(key["max_samples"], 0)
        self.assertIn("arm_fingerprint", key)

    def test_key_changes_with_max_samples(self):
        base = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        truncated = rl.cache_key(None, "ViQuAD", "vi", 64, 20)
        self.assertNotEqual(base, truncated)

    def test_key_changes_with_decoding_budget(self):
        a = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        b = rl.cache_key(None, "ViQuAD", "vi", 128, None)
        self.assertNotEqual(a, b)


class TestResponseCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(rl, "CACHE_DIR", self.tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _rows(self):
        return [{"chosen": "seven", "is_impossible": False, "prompt": "q"},
                {"chosen": "không có thông tin", "is_impossible": True,
                 "prompt": "q2"}]

    def test_round_trip(self):
        key = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        rl.save_cached("t", key, self._rows(), ["seven", "không có thông tin"])
        self.assertEqual(rl.load_cached("t", key),
                         ["seven", "không có thông tin"])

    def test_missing_file_is_none(self):
        key = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        self.assertIsNone(rl.load_cached("absent", key))

    def test_moved_key_invalidates(self):
        rl.save_cached("t", rl.cache_key(None, "ViQuAD", "vi", 64, None),
                       self._rows(), ["a", "b"])
        moved = rl.cache_key(None, "ViQuAD", "vi", 128, None)
        self.assertIsNone(rl.load_cached("t", moved))

    def test_retrained_adapter_invalidates(self):
        key = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        rl.save_cached("t", key, self._rows(), ["a", "b"])
        retrained = dict(key, arm_fingerprint="adapter_model.safetensors:1:2")
        self.assertIsNone(rl.load_cached("t", retrained))

    def test_corrupt_file_is_none_rather_than_a_crash(self):
        key = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        with open(os.path.join(self.tmp.name, "t.json"), "w",
                  encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertIsNone(rl.load_cached("t", key))

    def test_saved_payload_records_gold_and_labels(self):
        key = rl.cache_key(None, "ViQuAD", "vi", 64, None)
        rl.save_cached("t", key, self._rows(), ["a", "b"])
        with open(os.path.join(self.tmp.name, "t.json"), encoding="utf-8") as fh:
            blob = json.load(fh)
        self.assertEqual(blob["n"], 2)
        self.assertEqual(blob["gold"], ["seven", "không có thông tin"])
        self.assertEqual(blob["is_impossible"], [False, True])


class TestScoreResponses(unittest.TestCase):
    def _rows(self):
        return [{"chosen": "seven", "is_impossible": False, "prompt": "q1"},
                {"chosen": "eight", "is_impossible": False, "prompt": "q2"},
                {"chosen": "không có thông tin", "is_impossible": True,
                 "prompt": "q3"}]

    def test_answerable_first_ordering_is_respected(self):
        # ``evaluate_arm`` scores ``answerable + impossible``; the cached set has
        # to be consumed in that order or the extraction metrics are wrong.
        scored = rl.score_responses(self._rows(),
                                    ["seven", "nine", "không có thông tin"],
                                    "vi", ["không có thông tin"])
        self.assertEqual(scored["n_answerable"], 2)
        self.assertEqual(scored["n_impossible"], 1)
        self.assertAlmostEqual(scored["extractive_em"], 0.5)
        self.assertAlmostEqual(scored["extractive_rouge_l"], 0.5)
        # "seven" matches exactly (1.0); "nine" vs "eight" shares only the "i"
        # in order, so char ROUGE-L is 2*0.25*0.2/(0.25+0.2) = 0.2222 and the
        # mean is 0.6111. Character units are finer than tokens, so the char
        # score can only be at least as high as the token score.
        self.assertAlmostEqual(scored["extractive_rouge_l_char"], 0.611111, places=5)
        self.assertGreaterEqual(scored["extractive_rouge_l_char"],
                                scored["extractive_rouge_l"])

    def test_refusal_confusion_counts_both_halves(self):
        scored = rl.score_responses(self._rows(),
                                    ["seven", "nine", "không có thông tin"],
                                    "vi", ["không có thông tin"])
        self.assertEqual(scored["refusal_tp"], 1)
        self.assertEqual(scored["refusal_fp"], 0)
        self.assertEqual(scored["refusal_fn"], 0)
        self.assertEqual(scored["refusal_tn"], 2)
        self.assertAlmostEqual(scored["refusal_f1"], 1.0)

    def test_a_model_that_refuses_everything_is_penalised_on_precision(self):
        scored = rl.score_responses(
            self._rows(), ["không có thông tin"] * 3, "vi",
            ["không có thông tin"])
        self.assertEqual(scored["refusal_recall"], 1.0)
        self.assertLess(scored["refusal_precision"], 0.5)


if __name__ == "__main__":
    unittest.main()
