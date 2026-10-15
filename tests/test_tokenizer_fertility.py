"""Unit tests for ``evaluation/tokenizer_fertility.py`` (CPU-only)."""
import json
import os
import tempfile
import unittest

from evaluation.tokenizer_fertility import fertility, load_answers


class _FakeTokenizer:
    """Whitespace tokenizer: 1 token per whitespace-separated word."""

    vocab_size = 99

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split() or [""]}


class TestLoadAnswers(unittest.TestCase):
    def test_filters_impossible_and_blanks(self):
        rows = [
            {"chosen": "Hà Nội", "is_impossible": False},
            {"chosen": "", "is_impossible": False},
            {"chosen": "không có thông tin", "is_impossible": True},
            {"chosen": "Đà Nẵng", "is_impossible": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            self.assertEqual(load_answers(path), ["Hà Nội", "Đà Nẵng"])
            self.assertEqual(len(load_answers(path, answerable_only=False)), 3)


class TestFertility(unittest.TestCase):
    def test_counts_and_ratios(self):
        texts = ["alpha beta", "gamma"]
        out = fertility(texts, _FakeTokenizer())
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["tokens_total"], 3)
        self.assertEqual(out["words_total"], 3)
        self.assertEqual(out["tokens_per_word"], 1.0)
        self.assertAlmostEqual(out["mean_tokens_per_answer"], 1.5)
        self.assertAlmostEqual(out["pct_single_token"], 50.0)

    def test_tokens_per_char_uses_characters(self):
        out = fertility(["abcd"], _FakeTokenizer())
        self.assertEqual(out["chars_total"], 4)
        self.assertEqual(out["tokens_per_char"], 0.25)

    def test_empty_split_is_safe(self):
        self.assertEqual(fertility([], _FakeTokenizer()), {"n": 0})

    def test_percentiles_are_ordered(self):
        out = fertility(["a b c d e", "a b", "a b c"], _FakeTokenizer())
        self.assertLessEqual(out["median_tokens_per_answer"],
                             out["p90_tokens_per_answer"])
        self.assertGreaterEqual(out["max_tokens_per_answer"],
                                out["p90_tokens_per_answer"])


if __name__ == "__main__":
    unittest.main()
