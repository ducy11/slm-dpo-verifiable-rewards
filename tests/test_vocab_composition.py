"""Unit tests for ``evaluation/vocab_composition.py`` (CPU-only, no model download).

The byte-level decoding is the part worth testing: it is the difference between the
paper's "16.8% of the vocabulary contains a Han character" and the zero a naive
``isascii`` scan returns, and it fails silently if it is wrong.
"""
import unittest

from evaluation.vocab_composition import (
    byte_level_alphabet,
    classify,
    composition,
    decode_token,
    has_han,
)


def encode(text: str) -> str:
    """Inverse of the byte alphabet: UTF-8 text -> the vocabulary entry Qwen stores."""
    encoder = {b: c for c, b in byte_level_alphabet().items()}
    return "".join(encoder[b] for b in text.encode("utf-8"))


class TestByteAlphabet(unittest.TestCase):
    def test_is_a_bijection_over_all_256_bytes(self):
        decoder = byte_level_alphabet()
        self.assertEqual(len(decoder), 256)
        self.assertEqual(sorted(decoder.values()), list(range(256)))

    def test_round_trips_ascii(self):
        self.assertEqual(decode_token("the", byte_level_alphabet()), "the")

    def test_leading_space_is_the_byte_level_form_of_space(self):
        self.assertEqual(decode_token("\u0120the", byte_level_alphabet()), " the")

    def test_round_trips_han_and_vietnamese(self):
        decoder = byte_level_alphabet()
        self.assertEqual(decode_token(encode("\u4e2d"), decoder), "\u4e2d")
        self.assertEqual(decode_token(encode("h\u1ecdc"), decoder), "h\u1ecdc")

    def test_utf8_prefix_byte_alone_is_undecodable(self):
        # 0xE4 opens a three-byte sequence; alone it is not valid UTF-8.
        lone = encode("x")[0:0] + "".join(
            c for c, b in byte_level_alphabet().items() if b == 0xE4)
        self.assertIsNone(decode_token(lone, byte_level_alphabet()))


class TestClassify(unittest.TestCase):
    def setUp(self):
        self.decoder = byte_level_alphabet()

    def test_pure_ascii(self):
        self.assertEqual(classify("token", self.decoder), "ascii")

    def test_han_single_and_multi_character(self):
        self.assertEqual(classify(encode("\u4e2d"), self.decoder), "han")
        self.assertEqual(classify(encode("\u5317\u4eac"), self.decoder), "han")

    def test_vietnamese_diacritics_are_other_not_han(self):
        self.assertEqual(classify(encode("h\u1ecdc"), self.decoder), "other")

    def test_undecodable(self):
        lone = "".join(c for c, b in self.decoder.items() if b == 0xE4)
        self.assertEqual(classify(lone, self.decoder), "undecodable")


class TestHasHan(unittest.TestCase):
    def test_detects_both_blocks(self):
        self.assertTrue(has_han("\u4e2d"))
        self.assertTrue(has_han("\u3400"))   # extension A
        self.assertFalse(has_han("\u3042"))  # hiragana is not Han
        self.assertFalse(has_han("abc"))


class TestComposition(unittest.TestCase):
    def test_counts_and_percentages(self):
        tokens = ["the", "\u0120the", encode("\u4e2d"), encode("\u5317\u4eac"),
                  encode("h\u1ecdc"), "".join(c for c, b in
                                              byte_level_alphabet().items() if b == 0xE4)]
        out = composition(tokens)
        self.assertEqual(out["vocab_entries"], 6)
        self.assertEqual(out["ascii_only"], 2)
        self.assertEqual(out["han_containing"], 2)
        self.assertEqual(out["han_single_character"], 1)  # only \u4e2d is one character
        self.assertEqual(out["other_non_ascii"], 1)
        self.assertEqual(out["undecodable_bytes"], 1)

    def test_percentages_sum_to_one_hundred(self):
        tokens = ["the", encode("\u4e2d"), encode("h\u1ecdc")]
        out = composition(tokens)
        total = (out["ascii_only_pct"] + out["han_containing_pct"]
                 + out["other_non_ascii_pct"] + out["undecodable_bytes_pct"])
        self.assertAlmostEqual(total, 100.0, places=1)

    def test_empty_vocabulary_is_safe(self):
        out = composition([])
        self.assertEqual(out["vocab_entries"], 0)
        self.assertEqual(out["han_containing_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
