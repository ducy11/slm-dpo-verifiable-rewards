"""Unit tests for ``scripts/faithfulness_probe.py`` (CPU only, no model)."""
import unittest

from scripts.faithfulness_probe import (
    build_counterfactuals,
    classify,
    is_refusal,
)


def _row(qid, context, question, chosen, impossible=False):
    prompt = (f"<|im_start|>user\nĐoạn văn: {context}\n\nCâu hỏi: {question}"
              f"<|im_end|>\n<|im_start|>assistant\n")
    return {"question_id": qid, "prompt": prompt, "chosen": chosen,
            "context": context, "question": question, "is_impossible": impossible}


class TestClassify(unittest.TestCase):
    def test_follows_context(self):
        self.assertEqual(classify("đáp án là đồng thau", "vàng", "đồng thau"),
                         "follows_context")

    def test_repeats_original(self):
        self.assertEqual(classify("đáp án là vàng", "vàng", "đồng thau"),
                         "repeats_original")

    def test_refusal(self):
        self.assertEqual(classify("không có thông tin", "vàng", "đồng thau"),
                         "refusal")

    def test_neither(self):
        self.assertEqual(classify("tôi không biết", "vàng", "đồng thau"),
                         "neither")

    def test_accent_folding_is_applied(self):
        # "vàng" vs "vang" must match despite the diacritic.
        self.assertEqual(classify("VANG", "vàng", "đồng thau"),
                         "repeats_original")

    def test_is_refusal_recognises_all_templates(self):
        for text in ("không có thông tin", "no information available",
                     "没有相关信息"):
            self.assertTrue(is_refusal(text), text)
        self.assertFalse(is_refusal("Hà Nội"))


class TestBuildCounterfactuals(unittest.TestCase):
    def test_donor_is_absent_and_original_is_removed(self):
        rows = [
            _row(1, "Thủ đô là Hà Nội và nó rất đông dân.", "Thủ đô?", "Hà Nội"),
            _row(2, "Con sông dài nhất là sông Đà.", "Sông nào?", "sông Đà"),
        ]
        items = build_counterfactuals(rows)
        self.assertEqual(len(items), 2)
        for it in items:
            self.assertNotEqual(it["gold_original"], it["gold_counterfactual"])
            self.assertIn(it["gold_counterfactual"], it["prompt_counterfactual"])
            self.assertNotIn(it["gold_original"], it["prompt_counterfactual"])
            self.assertIn(it["gold_counterfactual"], it["context_counterfactual"])

    def test_impossible_items_are_excluded(self):
        rows = [
            _row(1, "Thủ đô là Hà Nội và nó rất đông dân.", "Thủ đô?", "Hà Nội"),
            _row(2, "Con sông dài nhất là sông Đà.", "Sông nào?", "sông Đà"),
            _row(3, "Thủ đô là Hà Nội và nó rất đông dân.", "Thủ đô?",
                 "không có thông tin", impossible=True),
        ]
        # Only the two answerable rows can be rewritten; the impossible row is
        # never a counterfactual source or donor.
        items = build_counterfactuals(rows)
        self.assertEqual(len(items), 2)
        self.assertNotIn("không có thông tin",
                         [i["gold_counterfactual"] for i in items])

    def test_a_lone_answerable_item_yields_nothing(self):
        # A donor has to come from another item, so one item is not enough.
        rows = [_row(1, "Thủ đô là Hà Nội.", "Thủ đô?", "Hà Nội")]
        self.assertEqual(build_counterfactuals(rows), [])

    def test_short_gold_is_skipped(self):
        rows = [
            _row(1, "Nước Pháp ở châu Âu.", "Nước nào?", "Pháp"),
            _row(2, "Con sông dài nhất là sông Đà.", "Sông nào?", "sông Đà"),
        ]
        # "Pháp" is 4 chars so it is kept; force the threshold up instead.
        self.assertEqual(len(build_counterfactuals(rows, min_len=8)), 0)

    def test_deterministic_given_seed(self):
        rows = [
            _row(1, "Thủ đô là Hà Nội và nó rất đông dân.", "Thủ đô?", "Hà Nội"),
            _row(2, "Con sông dài nhất là sông Đà.", "Sông nào?", "sông Đà"),
            _row(3, "Núi cao nhất là Phanxipang.", "Núi nào?", "Phanxipang"),
        ]
        a = [i["gold_counterfactual"] for i in build_counterfactuals(rows, seed=7)]
        b = [i["gold_counterfactual"] for i in build_counterfactuals(rows, seed=7)]
        self.assertEqual(a, b)

    def test_max_items_caps_the_output(self):
        rows = [
            _row(1, "Thủ đô là Hà Nội và nó rất đông dân.", "Thủ đô?", "Hà Nội"),
            _row(2, "Con sông dài nhất là sông Đà.", "Sông nào?", "sông Đà"),
            _row(3, "Núi cao nhất là Phanxipang.", "Núi nào?", "Phanxipang"),
        ]
        self.assertEqual(len(build_counterfactuals(rows, max_items=2)), 2)


if __name__ == "__main__":
    unittest.main()
