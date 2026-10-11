"""Unit tests for src/verifiable_pairs.py (hard-negative mining + purification)."""
import math
import unittest

from src.evidence_extractor import build_evidence
from src.grounded_reward import GroundedRewardScorer
from src.verifiable_pairs import (
    build_pair,
    confidence_from_logprob,
    disagreement,
    summarise,
)

EN_CONTEXT = (
    "The Normans invaded England in 1066. William the Conqueror defeated King Harold "
    "at the Battle of Hastings and became king of England."
)
EN_QUESTION = "Who defeated King Harold?"
EN_ANSWER = "William the Conqueror"


def ev_answerable(lang="en"):
    return build_evidence(EN_CONTEXT, EN_QUESTION, EN_ANSWER, False, lang=lang)


def ev_impossible(lang="en"):
    return build_evidence(EN_CONTEXT, "Who flew to the moon in 1066?", "", True, lang=lang)


def cand(text, lp=-1.0):
    return {"text": text, "mean_logprob": lp}


class TestHelpers(unittest.TestCase):
    def test_disagreement_peaks_when_confident_and_wrong(self):
        self.assertAlmostEqual(disagreement(1.0, 0.0), 1.0)
        self.assertAlmostEqual(disagreement(1.0, 1.0), 0.0)
        self.assertAlmostEqual(disagreement(0.0, 0.0), 0.0)
        self.assertGreater(disagreement(0.9, 0.1), disagreement(0.2, 0.1))

    def test_confidence_from_logprob_bounds(self):
        self.assertAlmostEqual(confidence_from_logprob(0.0), 1.0)
        self.assertLess(confidence_from_logprob(-1.0), 1.0)
        self.assertGreater(confidence_from_logprob(-1.0), 0.0)
        # Very unlikely samples are clamped by the floor, not driven to exactly 0.
        self.assertLess(confidence_from_logprob(-100.0), 0.01)
        self.assertAlmostEqual(confidence_from_logprob(-100.0), math.exp(-6.0), places=4)
        # Monotonic in log-prob.
        self.assertGreater(
            confidence_from_logprob(-0.5), confidence_from_logprob(-2.0)
        )


class TestBuildPairAnswerable(unittest.TestCase):
    def setUp(self):
        self.scorer = GroundedRewardScorer()

    def test_selects_confident_wrong_as_hard_negative(self):
        cands = [
            cand("Julius Caesar of Rome", -0.1),   # confident + wrong  -> pick
            cand("Harold Godwinson", -0.1),        # wrong, same conf
            cand("William the Conqueror", -0.1),   # correct -> low disagreement
        ]
        rec = build_pair(cands, ev_answerable(), EN_ANSWER, self.scorer)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["chosen"], EN_ANSWER)
        self.assertEqual(rec["rejected"], "Julius Caesar of Rome")
        self.assertGreater(rec["reward_margin"], 0.0)
        self.assertFalse(rec["is_degenerate"])

    def test_prefers_higher_confidence_among_equal_reward(self):
        cands = [
            cand("Julius Caesar of Rome", -0.05),  # conf ~0.95
            cand("Napoleon Bonaparte", -3.0),      # conf ~0.05
        ]
        rec = build_pair(cands, ev_answerable(), EN_ANSWER, self.scorer)
        self.assertEqual(rec["rejected"], "Julius Caesar of Rome")
        self.assertGreater(rec["rejected_confidence"], 0.5)

    def test_degenerate_pair_dropped_by_default(self):
        """A verbose-but-correct rejected carries no preference signal."""
        cands = [cand("William the Conqueror became king of England", -0.2)]
        self.assertIsNone(build_pair(cands, ev_answerable(), EN_ANSWER, self.scorer))

    def test_degenerate_pair_kept_when_requested(self):
        cands = [cand("William the Conqueror became king of England", -0.2)]
        rec = build_pair(
            cands, ev_answerable(), EN_ANSWER, self.scorer, keep_degenerate=True
        )
        self.assertIsNotNone(rec)
        self.assertTrue(rec["is_degenerate"])
        self.assertLessEqual(rec["reward_margin"], 0.1)

    def test_empty_and_identical_candidates_skipped(self):
        cands = [cand("", -0.1), cand(EN_ANSWER, -0.1)]
        self.assertIsNone(build_pair(cands, ev_answerable(), EN_ANSWER, self.scorer))

    def test_metadata_is_persisted(self):
        rec = build_pair(
            [cand("Julius Caesar of Rome", -0.2)], ev_answerable(), EN_ANSWER, self.scorer
        )
        for key in (
            "chosen_score", "rejected_score", "reward_margin",
            "rejected_confidence", "rejected_disagreement", "is_degenerate",
            "n_candidates", "candidate_rewards", "candidate_confidences",
        ):
            self.assertIn(key, rec)
        self.assertEqual(rec["chosen_score"], 1.0)
        self.assertEqual(rec["rejected_score"], 0.0)


class TestBuildPairImpossible(unittest.TestCase):
    def setUp(self):
        self.scorer = GroundedRewardScorer()

    def test_refusal_beats_confident_guess(self):
        cands = [cand("William the Conqueror flew to the moon", -0.1)]
        rec = build_pair(
            cands, ev_impossible(), "no information available", self.scorer
        )
        self.assertEqual(rec["chosen_score"], 1.0)
        self.assertLess(rec["rejected_score"], 1.0)
        self.assertFalse(rec["rejected_is_refusal"])

    def test_sampled_refusal_is_degenerate(self):
        """If the base model already abstains, there is nothing to prefer."""
        cands = [cand("no information available in the passage", -0.1)]
        self.assertIsNone(
            build_pair(cands, ev_impossible(), "no information available", self.scorer)
        )


class TestSummarise(unittest.TestCase):
    def test_stats(self):
        recs = [
            build_pair([cand("Julius Caesar", -0.1)], ev_answerable(), EN_ANSWER),
            build_pair(
                [cand("William the Conqueror won", -0.1)],
                ev_answerable(), EN_ANSWER, keep_degenerate=True,
            ),
        ]
        recs = [r for r in recs if r]
        s = summarise(recs)
        self.assertEqual(s["n"], len(recs))
        self.assertIn("degenerate_rate", s)
        self.assertGreaterEqual(s["mean_margin"], 0.0)

    def test_empty(self):
        self.assertEqual(summarise([]), {"n": 0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
