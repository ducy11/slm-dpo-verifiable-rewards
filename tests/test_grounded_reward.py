"""
Unit tests for the grounded verifiable reward (src/evidence_extractor.py,
src/grounded_reward.py).

Covers the two polarities the pipeline actually produces:
  * answerable  -> gold span must verify, invented entities must not
  * impossible  -> refusal must score 1.0, a confident guess must score low
and the three languages used in the study (vi / en / zh).
"""
import unittest

from src.evidence_extractor import (
    build_evidence,
    content_terms,
    detect_language,
    find_evidence_sentences,
    groundedness,
    is_refusal,
    normalize,
    split_sentences,
    strip_accents,
    tokenize,
)
from src.grounded_reward import GroundedRewardScorer

VI_CONTEXT = (
    "Hiến pháp không dành quyền đại diện cho Đặc khu Columbia. "
    "Tuy nhiên, Quốc hội cho phép họ bầu các đại biểu hoặc ủy viên quốc hội "
    "với quyền tham dự và tranh luận tại các phiên họp."
)
VI_QUESTION = "Quốc hội cho phép Đặc khu Columbia làm gì?"
VI_ANSWER = "bầu các đại biểu hoặc ủy viên quốc hội"

EN_CONTEXT = (
    "The Normans invaded England in 1066. William the Conqueror defeated King Harold "
    "at the Battle of Hastings and became king of England."
)
EN_QUESTION = "Who defeated King Harold?"
EN_ANSWER = "William the Conqueror"

ZH_CONTEXT = "这篇文章介绍了北京的历史。北京是中国的首都，位于华北平原。"
ZH_QUESTION = "北京是什么？"
ZH_ANSWER = "中国的首都"


class TestHelpers(unittest.TestCase):
    def test_detect_language(self):
        self.assertEqual(detect_language(VI_CONTEXT), "vi")
        self.assertEqual(detect_language(EN_CONTEXT), "en")
        self.assertEqual(detect_language(ZH_CONTEXT), "zh")

    def test_normalize_keeps_diacritics(self):
        self.assertEqual(normalize("  Quốc  Hội "), "quốc hội")
        self.assertNotEqual(normalize("Quốc"), strip_accents(normalize("Quốc")))

    def test_split_sentences_latin_and_cjk(self):
        self.assertEqual(len(split_sentences(VI_CONTEXT)), 2)
        self.assertEqual(len(split_sentences(ZH_CONTEXT)), 2)

    def test_tokenize_chinese_uses_bigrams(self):
        toks = tokenize("北京是中国的首都", "zh")
        self.assertIn("北京", toks)
        self.assertTrue(all(len(t) <= 2 for t in toks))

    def test_content_terms_drops_stopwords(self):
        terms = content_terms("The Normans invaded England in 1066.", "en")
        self.assertIn("normans", terms)
        self.assertIn("england", terms)
        self.assertNotIn("the", terms)
        self.assertNotIn("in", terms)

    def test_find_evidence_sentences(self):
        ev = find_evidence_sentences(EN_CONTEXT, EN_ANSWER, "en", EN_QUESTION)
        self.assertEqual(len(ev), 1)
        self.assertIn("William the Conqueror", ev[0])


class TestGroundedRewardAnswerable(unittest.TestCase):
    def setUp(self):
        self.scorer = GroundedRewardScorer()

    def _ev(self, ctx, q, a, lang):
        return build_evidence(ctx, q, a, is_impossible=False, lang=lang)

    def test_gold_answer_scores_high(self):
        ev = self._ev(EN_CONTEXT, EN_QUESTION, EN_ANSWER, "en")
        s = self.scorer.score(EN_ANSWER, ev)
        self.assertEqual(s["alias_score"], 1.0)
        self.assertGreaterEqual(s["total"], 0.4)

    def test_hallucinated_answer_scores_low(self):
        ev = self._ev(EN_CONTEXT, EN_QUESTION, EN_ANSWER, "en")
        s = self.scorer.score("Julius Caesar of Rome", ev)
        self.assertEqual(s["alias_score"], 0.0)
        self.assertLess(s["total"], 0.3)

    def test_gold_beats_hallucination(self):
        ev = self._ev(EN_CONTEXT, EN_QUESTION, EN_ANSWER, "en")
        gold = self.scorer.score(EN_ANSWER, ev)["total"]
        hall = self.scorer.score("Julius Caesar of Rome", ev)["total"]
        self.assertGreater(gold, hall)

    def test_vietnamese_diacritics(self):
        ev = self._ev(VI_CONTEXT, VI_QUESTION, VI_ANSWER, "vi")
        s = self.scorer.score(VI_ANSWER, ev)
        self.assertEqual(s["alias_score"], 1.0)
        self.assertEqual(self.scorer.score(VI_ANSWER.upper(), ev)["alias_score"], 1.0)

    def test_chinese_gold_verifies(self):
        ev = self._ev(ZH_CONTEXT, ZH_QUESTION, ZH_ANSWER, "zh")
        s = self.scorer.score(ZH_ANSWER, ev)
        self.assertEqual(s["alias_score"], 1.0)
        self.assertGreater(s["fact_score"], 0.0)

    def test_chinese_hallucination_rejected(self):
        ev = self._ev(ZH_CONTEXT, ZH_QUESTION, ZH_ANSWER, "zh")
        s = self.scorer.score("上海是一个港口城市", ev)
        self.assertEqual(s["alias_score"], 0.0)

    def test_exact_span_gets_full_fact_score(self):
        """The gold span must not be penalised for being short."""
        ev = self._ev(EN_CONTEXT, EN_QUESTION, EN_ANSWER, "en")
        s = self.scorer.score(EN_ANSWER, ev)
        self.assertEqual(s["fact_score"], 1.0)
        self.assertEqual(s["total"], 1.0)
        # A verbose but still-correct answer keeps full credit.
        self.assertEqual(
            self.scorer.score("William the Conqueror became king", ev)["fact_score"],
            1.0,
        )

    def test_incomplete_answer_gets_partial_credit(self):
        """fact_score is graded, so near-misses rank above pure hallucinations."""
        ev = self._ev(EN_CONTEXT, EN_QUESTION, EN_ANSWER, "en")
        partial = self.scorer.score("William", ev)["fact_score"]
        halluc = self.scorer.score("Julius Caesar of Rome", ev)["fact_score"]
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 1.0)
        self.assertEqual(halluc, 0.0)

    def test_rank_candidates_orders_best_first(self):
        ev = self._ev(EN_CONTEXT, EN_QUESTION, EN_ANSWER, "en")
        ranked = self.scorer.rank_candidates(
            ["Julius Caesar of Rome", EN_ANSWER, "Harold"], ev
        )
        self.assertEqual(ranked[0]["candidate"], EN_ANSWER)
        self.assertEqual(ranked[-1]["candidate"], "Julius Caesar of Rome")
        totals = [r["total"] for r in ranked]
        self.assertEqual(totals, sorted(totals, reverse=True))


class TestGroundedRewardImpossible(unittest.TestCase):
    def setUp(self):
        self.scorer = GroundedRewardScorer()

    def test_refusal_scores_one(self):
        for lang, ctx, refusal in (
            ("vi", VI_CONTEXT, "không có thông tin"),
            ("en", EN_CONTEXT, "no information available"),
            ("zh", ZH_CONTEXT, "没有相关信息"),
        ):
            with self.subTest(lang=lang):
                ev = build_evidence(ctx, "Q?", "", is_impossible=True, lang=lang)
                s = self.scorer.score(refusal, ev)
                self.assertTrue(s["is_refusal"])
                self.assertEqual(s["alias_score"], 1.0)
                self.assertEqual(s["total"], 1.0)

    def test_confident_guess_scores_low(self):
        ev = build_evidence(VI_CONTEXT, "Ai là tổng thống?", "", True, "vi")
        s = self.scorer.score("Nguyễn Văn A là tổng thống từ năm 1990", ev)
        self.assertFalse(s["is_refusal"])
        self.assertEqual(s["alias_score"], 0.0)
        self.assertLess(s["total"], 0.5)

    def test_refusal_beats_hallucination(self):
        ev = build_evidence(VI_CONTEXT, "Ai là tổng thống?", "", True, "vi")
        ref = self.scorer.score("không có thông tin", ev)["total"]
        hall = self.scorer.score("Nguyễn Văn A là tổng thống", ev)["total"]
        self.assertGreater(ref, hall)

    def test_is_refusal_accent_insensitive(self):
        self.assertTrue(is_refusal("KHÔNG CÓ THÔNG TIN", "vi"))
        self.assertTrue(is_refusal("Không có thông tin.", "vi"))
        self.assertFalse(is_refusal("Hà Nội là thủ đô", "vi"))

    def test_groundedness_penalises_invented_entities(self):
        ctx_terms = content_terms(VI_CONTEXT, "vi")
        # An assertion fully backed by the passage is grounded.
        self.assertEqual(
            groundedness("Quốc hội cho phép bầu các đại biểu", ctx_terms, "vi"), 1.0
        )
        # Invented entities are not.
        invented = groundedness(
            "Paris là thủ đô của nước Pháp từ thế kỷ 18", ctx_terms, "vi"
        )
        self.assertLess(invented, 0.5)

    def test_refusal_is_exempt_from_groundedness_in_score(self):
        """The refusal exemption lives in score(), not in the raw helper.

        ``groundedness()`` alone sees "thông tin" as an unsupported content term;
        ``score()`` must short-circuit that because a refusal asserts no fact.
        """
        ctx_terms = content_terms(VI_CONTEXT, "vi")
        self.assertLess(groundedness("không có thông tin", ctx_terms, "vi"), 1.0)
        ev = build_evidence(VI_CONTEXT, "Ai là tổng thống?", "", True, "vi")
        self.assertEqual(self.scorer.score("không có thông tin", ev)["total"], 1.0)


class TestScaleComparability(unittest.TestCase):
    """Margins feed the DPO per-sample weight, so scales must be comparable."""

    def test_best_possible_total_is_one_for_both_polarities(self):
        scorer = GroundedRewardScorer()
        ev_ans = build_evidence(EN_CONTEXT, EN_QUESTION, EN_ANSWER, False, "en")
        ev_imp = build_evidence(EN_CONTEXT, "Who flew?", "", True, "en")
        self.assertEqual(scorer.score(EN_ANSWER, ev_ans)["total"], 1.0)
        self.assertEqual(scorer.score("no information available", ev_imp)["total"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
