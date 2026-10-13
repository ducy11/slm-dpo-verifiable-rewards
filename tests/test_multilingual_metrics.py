"""Unit tests for evaluation/multilingual_metrics.py (CPU only, no torch).

The optional segmenters (``jieba`` / ``underthesea`` / ``pyvi``) change the
tokenizer *backend*, so tests that assert fallback behaviour must force it
rather than depend on what happens to be installed. ``_force_fallback`` pins the
lazy getters to their "not installed" state for the duration of a test.
"""
import unittest
from unittest import mock

from evaluation import multilingual_metrics as ml
from evaluation.multilingual_metrics import (
    em_score,
    evaluate_predictions,
    f1_score,
    fold_accents,
    normalize_answer,
    tokenize,
    tokenizer_backend,
)


def _force_fallback():
    """Context manager pinning the lazy segmenter getters to 'unavailable'.

    Without this, installing ``jieba``/``underthesea`` silently flips the backend
    from ``char``/``syllable`` to ``jieba``/``underthesea`` and the fallback
    assertions below would pass only on a machine without the optional deps.
    """
    return mock.patch.multiple(
        ml,
        _JIEBA=None, _JIEBA_TRIED=True,
        _UNDERTHESEA=None, _UNDERTHESEA_TRIED=True,
        _PYVI=None, _PYVI_TRIED=True,
    )


class TestNormalisation(unittest.TestCase):
    def test_fold_accents_vietnamese(self):
        self.assertEqual(fold_accents("hoà"), "hoa")
        self.assertEqual(fold_accents("Đại Học"), "dai hoc")
        self.assertEqual(fold_accents("Việt Nam"), "viet nam")

    def test_normalize_strips_punctuation_and_collapses_space(self):
        self.assertEqual(normalize_answer("  Bảy,   lớp! "), "bảy lớp")
        self.assertEqual(normalize_answer("Hello — world."), "hello world")

    def test_none_is_empty(self):
        self.assertEqual(normalize_answer(None), "")


class TestChinese(unittest.TestCase):
    """The baseline tokenizer collapsed Han runs; char/jieba tokens must not."""

    def test_char_level_fallback_tokens(self):
        # Forced fallback (no jieba): exactly one token per Han character.
        with _force_fallback():
            tokens = tokenize("北京大学", "zh")
        self.assertEqual(len(tokens), 4)
        self.assertEqual("".join(tokens), "北京大学")

    def test_jieba_tokens_when_available_are_lossless(self):
        if tokenizer_backend("zh") != "jieba":
            self.skipTest("jieba not installed")
        tokens = tokenize("北京大学", "zh")
        self.assertGreaterEqual(len(tokens), 1)
        self.assertEqual("".join(tokens), "北京大学")   # lossless
        self.assertLessEqual(len(tokens), 4)            # merges, never fragments

    def test_em_exact(self):
        self.assertEqual(em_score("北京大学", "北京大学", "zh"), 1.0)
        self.assertEqual(em_score("北京", "北京大学", "zh"), 0.0)

    def test_em_ignores_whitespace(self):
        self.assertEqual(em_score("北京 大学", "北京大学", "zh"), 1.0)

    def test_f1_partial_overlap_char_fallback(self):
        # Forced char fallback: "北京" vs "北京大学" -> precision 1.0, recall 0.5.
        with _force_fallback():
            self.assertAlmostEqual(f1_score("北京", "北京大学", "zh"), 2 / 3, places=6)

    def test_unrelated_is_zero(self):
        self.assertEqual(f1_score("上海", "北京大学", "zh"), 0.0)


class TestVietnamese(unittest.TestCase):
    def test_accent_insensitive_em(self):
        self.assertEqual(em_score("hoà", "hòa", "vi"), 1.0)
        self.assertEqual(em_score("bảy", "bay", "vi"), 1.0)

    def test_syllable_fallback_tokens(self):
        with _force_fallback():
            tokens = tokenize("Việt Nam có bảy lớp từ", "vi")
        self.assertIn("viet", tokens)
        self.assertIn("bay", tokens)

    def test_segmenter_tokens_when_available_are_accent_folded(self):
        if tokenizer_backend("vi") not in ("underthesea", "pyvi"):
            self.skipTest("no Vietnamese segmenter installed")
        tokens = tokenize("Việt Nam có bảy lớp từ", "vi")
        self.assertTrue(tokens)
        # Every emitted token must already be accent-folded.
        self.assertTrue(all(t == fold_accents(t) for t in tokens))

    def test_f1_partial(self):
        self.assertGreater(f1_score("bảy lớp từ", "bảy lớp", "vi"), 0.0)
        self.assertLess(f1_score("bảy lớp từ", "bảy lớp", "vi"), 1.0)


class TestEnglish(unittest.TestCase):
    def test_em(self):
        self.assertEqual(em_score("The answer, is 7.", "the answer is 7", "en"), 1.0)

    def test_f1(self):
        self.assertAlmostEqual(f1_score("seven classes", "seven", "en"), 2 / 3, places=6)


class TestEvaluatePredictions(unittest.TestCase):
    def test_mean_metrics_and_backend(self):
        preds = ["北京", "上海"]
        refs = [["北京"], ["北京大学"]]
        out = evaluate_predictions(preds, refs, "zh")
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["EM"], 0.5)
        self.assertIn("tokenizer", out)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(["a"], [["a"], ["b"]], "en")

    def test_empty(self):
        self.assertEqual(evaluate_predictions([], [], "en")["n"], 0)

    def test_backend_names(self):
        self.assertIn(tokenizer_backend("zh"), ("jieba", "char"))
        self.assertIn(tokenizer_backend("vi"), ("underthesea", "pyvi", "syllable"))
        self.assertEqual(tokenizer_backend("en"), "word")


if __name__ == "__main__":
    unittest.main(verbosity=2)
