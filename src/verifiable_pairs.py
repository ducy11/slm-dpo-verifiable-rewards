"""
Reward-ranked DPO pair construction with confident-wrong hard-negative mining.

Why this module
---------------
The original generator (``scripts/generate_*_dpo.py``) labels *any* sampled
output as ``rejected`` and only drops pairs byte-identical to the gold answer.
Measured with a verifiable reward, that leaves a large share of **degenerate
pairs** -- ``rejected`` responses that contain the correct answer and therefore
score exactly as well as ``chosen``:

    vi  363/2313 (15.7 %)     en  967/4000 (24.2 %)     zh  ~0 %

Training DPO on such pairs injects pure stylistic noise ("prefer the shorter
string") with no factual justification -- a plausible driver of the
extraction-accuracy collapse reported in ``docs/report.md``.

What this module does
---------------------
Given ``K`` sampled candidates per question, each with the model's own
confidence (mean token log-prob) and its verifiable reward:

1. ``chosen`` stays the gold span / canonical refusal, so results remain
   comparable with the previously trained baselines.
2. ``rejected`` is the **hard negative** -- the candidate with the largest
   *disagreement* ``confidence x (1 - reward)``, i.e. what the model is most
   confident about while being least verifiable. Strictly more informative
   than a random hallucination.
3. Pairs whose reward margin is below ``min_margin`` are flagged
   ``is_degenerate`` so they can be dropped (purification) or down-weighted.

All functions here are pure and GPU-free, hence unit-testable.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from src.grounded_reward import GroundedRewardScorer


def disagreement(confidence: float, reward: float) -> float:
    """Confident-wrong score: high when the model is sure *and* unverifiable.

    ``confidence`` must be in [0, 1] (see :func:`confidence_from_logprob`).
    """
    return float(confidence) * (1.0 - float(reward))


def confidence_from_logprob(mean_logprob: float, floor: float = -6.0) -> float:
    """Map a mean token log-prob to [0, 1].

    ``exp(mean_logprob)`` is the geometric-mean per-token probability; values
    below ``floor`` are clamped so degenerate samples cannot dominate.
    """
    lp = max(float(mean_logprob), floor)
    return min(1.0, max(0.0, math.exp(lp)))


def build_pair(
    candidates: Sequence[Dict[str, Any]],
    evidence: Dict[str, Any],
    gold_response: str,
    scorer: Optional[GroundedRewardScorer] = None,
    min_margin: float = 0.1,
    keep_degenerate: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build one verifiable-reward-ranked DPO pair.

    Parameters
    ----------
    candidates : sequence of ``{"text": str, "mean_logprob": float}``
        Sampled outputs from the base SLM for this question.
    evidence : dict
        Output of :func:`src.evidence_extractor.build_evidence`.
    gold_response : str
        The gold span, or the canonical refusal for impossible questions.
    min_margin : float
        Minimum ``chosen_score - rejected_score`` for a usable pair.
    keep_degenerate : bool
        If False (default) degenerate pairs are dropped and None is returned.
    """
    scorer = scorer or GroundedRewardScorer()

    gold_detail = scorer.score(gold_response, evidence)
    chosen_score = gold_detail["total"]

    scored: List[Dict[str, Any]] = []
    gold_norm = (gold_response or "").strip()
    for cand in candidates:
        text = (cand.get("text") or "").strip()
        if not text or text == gold_norm:
            continue
        detail = scorer.score(text, evidence)
        conf = confidence_from_logprob(cand.get("mean_logprob", -6.0))
        scored.append(
            {
                "text": text,
                "reward": detail["total"],
                "confidence": conf,
                "disagreement": disagreement(conf, detail["total"]),
                "is_refusal": detail["is_refusal"],
            }
        )

    if not scored:
        return None

    # Hard negative: most confident among the least verifiable.
    eligible = [c for c in scored if chosen_score - c["reward"] >= min_margin]
    if eligible:
        rejected = max(eligible, key=lambda c: (c["disagreement"], -c["reward"]))
        is_degenerate = False
    else:
        # No candidate is verifiably worse -> the pair carries no signal.
        rejected = min(scored, key=lambda c: (c["reward"], -c["disagreement"]))
        is_degenerate = True
        if not keep_degenerate:
            return None

    return {
        "chosen": gold_response,
        "rejected": rejected["text"],
        "chosen_score": round(chosen_score, 4),
        "rejected_score": round(rejected["reward"], 4),
        "reward_margin": round(chosen_score - rejected["reward"], 4),
        "rejected_confidence": round(rejected["confidence"], 4),
        "rejected_disagreement": round(rejected["disagreement"], 4),
        "rejected_is_refusal": bool(rejected["is_refusal"]),
        "is_degenerate": bool(is_degenerate),
        "n_candidates": len(scored),
        "gold_alias_score": gold_detail["alias_score"],
        "gold_fact_score": gold_detail["fact_score"],
        "candidate_rewards": [round(c["reward"], 4) for c in scored],
        "candidate_confidences": [round(c["confidence"], 4) for c in scored],
    }


def summarise(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate statistics for the generation report / paper appendix."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    margins = [r["reward_margin"] for r in records]
    n_deg = sum(1 for r in records if r["is_degenerate"])
    return {
        "n": n,
        "n_degenerate": n_deg,
        "degenerate_rate": round(n_deg / n, 4),
        "mean_margin": round(sum(margins) / n, 4),
        "min_margin": round(min(margins), 4),
        "max_margin": round(max(margins), 4),
        "mean_rejected_confidence": round(
            sum(r["rejected_confidence"] for r in records) / n, 4
        ),
        "mean_disagreement": round(
            sum(r["rejected_disagreement"] for r in records) / n, 4
        ),
        "n_impossible": sum(1 for r in records if r.get("is_impossible")),
    }
