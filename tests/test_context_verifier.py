"""Unit tests for src/context_verifier.py and the reference-free pair builder."""
import unittest

from src.context_verifier import ContextGroundingVerifier
from src.verifiable_pairs import build_pair_context_grounded

CONTEXT = (
    "The Eiffel Tower is located in Paris, France. "
    "It was completed in 1889 and is 330 metres tall."
)
QUESTION = "Where is the Eiffel Tower located?"


class TestSupport(unittest.TestCase):
    def setUp(self):
        self.v = ContextGroundingVerifier()

    def test_grounded_answer_fully_supported(self):
        self.assertAlmostEqual(self.v.support("Paris", CONTEXT, "en"), 1.0)

    def test_hallucinated_answer_unsupported(self):
        self.assertLess(self.v.support("Berlin", CONTEXT, "en"), 0.5)

    def test_unsupported_terms_itemised(self):
        self.assertIn("berlin", self.v.unsupported_terms("Berlin", CONTEXT, "en"))

    def test_refusal_is_trivially_supported(self):
        self.assertAlmostEqual(
            self.v.support("no information available", CONTEXT, "en"), 1.0
        )


class TestQ2(unittest.TestCase):
    def setUp(self):
        self.v = ContextGroundingVerifier()

    def test_relevant_grounded_answer_scores_one(self):
        self.assertAlmostEqual(
            self.v.q2_consistency("Paris", QUESTION, CONTEXT, "en"), 1.0
        )

    def test_off_topic_grounded_answer_scores_zero(self):
        # "1889" is in the context but in a sentence unrelated to the question.
        self.assertAlmostEqual(
            self.v.q2_consistency("1889", QUESTION, CONTEXT, "en"), 0.0
        )

    def test_hallucination_scores_zero(self):
        self.assertAlmostEqual(
            self.v.q2_consistency("Berlin", QUESTION, CONTEXT, "en"), 0.0
        )


class TestScore(unittest.TestCase):
    def setUp(self):
        self.v = ContextGroundingVerifier()

    def test_grounded_beats_hallucination(self):
        good = self.v.score("Paris", CONTEXT, QUESTION, "en", is_impossible=False)
        bad = self.v.score("Berlin", CONTEXT, QUESTION, "en", is_impossible=False)
        self.assertGreater(good["total"], bad["total"])
        self.assertAlmostEqual(good["total"], 1.0, places=6)

    def test_total_in_unit_interval(self):
        for resp in ("Paris", "Berlin", "no information available", ""):
            s = self.v.score(resp, CONTEXT, QUESTION, "en")
            self.assertGreaterEqual(s["total"], 0.0)
            self.assertLessEqual(s["total"], 1.0)

    def test_impossible_refusal_rewarded(self):
        ref = self.v.score("no information available", CONTEXT, QUESTION, "en",
                           is_impossible=True)
        guess = self.v.score("Paris", CONTEXT, QUESTION, "en", is_impossible=True)
        self.assertGreater(ref["total"], guess["total"])
        self.assertEqual(ref["answerability_alignment"], 1.0)
        self.assertEqual(guess["answerability_alignment"], 0.0)

    def test_no_gold_argument_exists(self):
        import inspect

        params = inspect.signature(self.v.score).parameters
        self.assertNotIn("gold", params)
        self.assertNotIn("answer", params)

    def test_rank_candidates_best_first(self):
        ranked = self.v.rank_candidates(
            ["Berlin", "Paris", "1889"], CONTEXT, QUESTION, "en"
        )
        self.assertEqual(ranked[0]["candidate"], "Paris")


class TestReferenceFreePairs(unittest.TestCase):
    def test_chosen_is_best_grounded_not_gold(self):
        # The gold string is "Paris" but the best-grounded candidate is longer.
        candidates = [
            {"text": "Paris, France", "mean_logprob": -1.0},
            {"text": "Berlin", "mean_logprob": -0.5},
        ]
        pair = build_pair_context_grounded(
            candidates, CONTEXT, QUESTION, lang="en", is_impossible=False,
            gold_response="Paris",
        )
        self.assertIsNotNone(pair)
        self.assertEqual(pair["chosen"], "Paris, France")
        self.assertEqual(pair["rejected"], "Berlin")
        self.assertFalse(pair["gold_used_for_reward"])
        self.assertEqual(pair["reward_source"], "context_grounding")

    def test_gold_grounding_recorded_but_not_reward(self):
        candidates = [
            {"text": "Paris", "mean_logprob": -1.0},
            {"text": "Berlin", "mean_logprob": -1.0},
        ]
        pair = build_pair_context_grounded(
            candidates, CONTEXT, QUESTION, gold_response="Paris"
        )
        self.assertIn("gold_grounding", pair)
        self.assertFalse(pair["gold_used_for_reward"])

    def test_gold_prefilter_can_drop_pair(self):
        # Chosen candidate is grounded but worse than the gold -> pre-filter drops.
        candidates = [
            {"text": "1889", "mean_logprob": -1.0},
            {"text": "Berlin", "mean_logprob": -2.0},
        ]
        pair = build_pair_context_grounded(
            candidates, CONTEXT, QUESTION, gold_response="Paris",
            gold_prefilter=True,
        )
        self.assertIsNone(pair)

    def test_no_candidates_returns_none(self):
        self.assertIsNone(
            build_pair_context_grounded([], CONTEXT, QUESTION)
        )

    def test_impossible_pair_prefers_refusal(self):
        candidates = [
            {"text": "no information available", "mean_logprob": -0.5},
            {"text": "Paris", "mean_logprob": -0.5},
        ]
        pair = build_pair_context_grounded(
            candidates, CONTEXT, QUESTION, lang="en", is_impossible=True
        )
        self.assertEqual(pair["chosen"], "no information available")


if __name__ == "__main__":
    unittest.main(verbosity=2)
