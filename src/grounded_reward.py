"""
Grounded Verifiable Reward -- the scorer actually used by the pipeline.

``src/reward_verifier.VerifiableRewardVerifier`` implements the documented
formula ``Score = alias_score * 0.4 + fact_score * 0.6`` but requires
``knowledge_facts`` / ``verified_aliases`` fields that the shipped datasets do
not carry. ``GroundedRewardScorer`` keeps that exact formula and weights, and
supplies the missing evidence itself via ``src.evidence_extractor`` -- derived
deterministically from the context passage.

Scoring rules
-------------
answerable question
    ``alias_score``  1.0 if the candidate contains a context-verified surface
                     form of the gold answer (accent-insensitive), else 0.0
    ``fact_score``   share of mined ``(subject, relation, object)`` triples whose
                     object appears in the candidate  ->  evidence coverage
    ``total``        alias_score * alias_w + fact_score * fact_w

impossible question
    ``alias_score``  1.0 if the candidate abstains (matches an accepted refusal
                     form), else 0.0
    ``fact_score``   replaced by ``groundedness`` = share of the candidate's
                     content terms supported by the passage, so inventing
                     entities is penalised while a bare refusal scores 1.0
    ``total``        alias_score * alias_w + groundedness * fact_w

Both polarities therefore land on the same [0, 1] scale, which is required
because ``total`` differences (the reward *margin*) are used as per-sample DPO
weights downstream.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.evidence_extractor import (
    build_evidence,
    content_terms,
    groundedness,
    is_refusal,
    normalize,
    strip_accents,
)
from src.reward_verifier import VerifiableRewardVerifier


class GroundedRewardScorer:
    """Verifiable reward over evidence mined from the context passage."""

    def __init__(self, alias_weight: float = 0.4, fact_weight: float = 0.6):
        self.alias_weight = alias_weight
        self.fact_weight = fact_weight
        # Reused for the fact-coverage term so the documented formula is kept.
        self._verifier = VerifiableRewardVerifier(
            alias_weight=alias_weight, fact_weight=fact_weight
        )
        # Lazily built reference-free scorer (see ``score_reference_free``).
        self._reference_free = None

    # -- reference-free variant --------------------------------------------
    def score_reference_free(
        self,
        candidate: str,
        context: str,
        question: str,
        lang: str = "en",
        is_impossible: bool = False,
    ) -> Dict[str, Any]:
        """Reward by **context grounding only** -- no gold answer involved.

        Delegates to :class:`src.context_verifier.ContextGroundingVerifier`. The
        gold-span-based :meth:`score` above is retained for the supervisory
        pre-filter and for comparability with the baseline, but it must not be
        used as the DPO reward: anchoring the reward on the gold span is what
        turned DPO into pseudo-SFT (see ``AUDIT.md``, Flaw 5).
        """
        if self._reference_free is None:
            from src.context_verifier import ContextGroundingVerifier

            self._reference_free = ContextGroundingVerifier()
        return self._reference_free.score(
            candidate, context, question, lang=lang, is_impossible=is_impossible
        )

    # -- components ---------------------------------------------------------
    def alias_score(self, candidate: str, aliases: Sequence[str], lang: str) -> float:
        """1.0 if any context-verified alias occurs in the candidate."""
        if not aliases:
            return 0.0
        cand = normalize(candidate)
        if not cand:
            return 0.0
        cand_flat = strip_accents(cand)
        for alias in aliases:
            a = normalize(alias)
            if not a:
                continue
            if a in cand or strip_accents(a) in cand_flat:
                return 1.0
        return 0.0

    def fact_score(self, candidate: str, facts: Sequence[Dict[str, str]]) -> float:
        """Share of mined answer-facts present in the candidate (answer recall)."""
        if not facts:
            return 0.0
        cand = normalize(candidate)
        cand_flat = strip_accents(cand)
        matched = 0
        for fact in facts:
            obj = normalize(str(fact.get("object", "")))
            if not obj:
                continue
            if obj in cand or strip_accents(obj) in cand_flat:
                matched += 1
        return matched / len(facts)

    # -- main entry ---------------------------------------------------------
    def score(self, candidate: str, evidence: Dict[str, Any]) -> Dict[str, float]:
        """Score one candidate against an evidence record from :func:`build_evidence`."""
        lang = evidence.get("lang", "en")
        is_imp = bool(evidence.get("is_impossible"))
        aliases = evidence.get("verified_aliases", []) or []

        if is_imp:
            refused = is_refusal(candidate, lang)
            a_score = 1.0 if refused else 0.0
            # A refusal asserts no fact, so it is trivially fully grounded.
            # Only non-refusing candidates are checked for unsupported claims.
            f_score = 1.0 if refused else groundedness(
                candidate, evidence.get("context_terms", []) or [], lang
            )
            kind = "groundedness"
        else:
            a_score = self.alias_score(candidate, aliases, lang)
            f_score = self.fact_score(candidate, evidence.get("knowledge_facts", []) or [])
            kind = "evidence_coverage"

        total = a_score * self.alias_weight + f_score * self.fact_weight
        return {
            "alias_score": round(a_score, 4),
            "fact_score": round(f_score, 4),
            "groundedness": round(f_score, 4) if is_imp else 0.0,
            "evidence_coverage": 0.0 if is_imp else round(f_score, 4),
            "fact_kind": kind,
            "total": round(total, 4),
            "is_refusal": bool(is_refusal(candidate, lang)),
        }

    def score_item(
        self,
        candidate: str,
        context: str,
        question: str,
        answer: str,
        is_impossible: bool,
        lang: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Convenience wrapper that builds the evidence on the fly."""
        if evidence is None:
            evidence = build_evidence(
                context, question, answer, is_impossible, lang=lang
            )
        return self.score(candidate, evidence)

    def rank_candidates(
        self, candidates: Sequence[str], evidence: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Score and sort candidates best-first (deterministic tie-break on text)."""
        scored = []
        for cand in candidates:
            detail = self.score(cand, evidence)
            scored.append({"candidate": cand, **detail})
        scored.sort(key=lambda r: (-r["total"], normalize(r["candidate"])))
        return scored
