r"""
Reference-free, context-grounded verification.

The leak this closes
--------------------
``src/grounded_reward.py`` scores a candidate by whether it contains a
**context-verified surface form of the gold answer** (``alias_score``) and by how
much of the gold answer's mined facts it reproduces (``fact_score``). Both terms
are functions of the *reference*, so DPO was rewarded for reproducing the gold
string -- it degenerated into pseudo-SFT and could not penalise unsupported
extrapolation that happened to share tokens with the gold span.

This module scores a response against the **context** only:

``support``
    Share of the response's content terms that the passage actually contains.
    A response that invents entities scores low; a refusal asserts nothing and
    scores 1.0.
``unsupported_terms``
    The complement, itemised -- the concrete hallucination evidence.
``q2_consistency``
    A deterministic Q\ :sup:`2`-style check: does the grounded part of the
    response actually address the *question* (coverage of the question's content
    terms by the response ∩ context)? This penalises a grounded but off-topic
    answer without consulting any gold span.
``answerability_alignment``
    1.0 when the response's refusal/answer decision matches ``is_impossible``.
``total``
    A [0, 1] reward combining the above, computed **without the gold answer**.

The gold answer is never an argument to :meth:`ContextGroundingVerifier.score`.
If a pipeline still wants gold supervision it must apply it as a separate
*pre-filter* (see ``src.verifiable_pairs.build_pair_context_grounded``), keeping
the reward itself reference-free.

``NLIPremiseChecker`` optionally upgrades ``support`` from lexical coverage to a
cross-encoder entailment judgement (premise = context, hypothesis = response
sentence); it is opt-in because it needs a model, and the lexical path is the
always-available, fully deterministic default.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.evidence_extractor import content_terms, is_refusal, normalize, strip_accents

__all__ = ["NLIPremiseChecker", "ContextGroundingVerifier"]


class NLIPremiseChecker:
    """Optional entailment scorer: does the context entail the response?

    Wraps a HuggingFace sequence-classification model (an MNLI cross-encoder or
    an NLI fine-tune) and returns ``P(entailment)`` for each (premise, hypothesis)
    pair. Imported lazily and never constructed unless a caller asks for it, so
    the module stays importable and testable with no model available.
    """

    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 512):
        import torch  # local import: keeps the module import-light
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device).eval()
        self.device = device
        self.max_length = max_length
        # MNLI label order is (contradiction, neutral, entailment).
        self._entail_idx = self._resolve_entail_index()

    def _resolve_entail_index(self) -> int:
        id2label = getattr(self.model.config, "id2label", {}) or {}
        for idx, label in id2label.items():
            if "entail" in str(label).lower():
                return int(idx)
        return 2

    def entailment(self, premise: str, hypothesis: str) -> float:
        """``P(entailment)`` for one pair."""
        with self.torch.no_grad():
            enc = self.tokenizer(
                premise, hypothesis, return_tensors="pt", truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            logits = self.model(**enc).logits[0]
            probs = self.torch.softmax(logits.float(), dim=-1)
        return float(probs[self._entail_idx])


class ContextGroundingVerifier:
    """Reward a response for being *supported by the passage* -- no gold span.

    ``nli`` is an optional :class:`NLIPremiseChecker`; when provided,
    :meth:`support` blends its entailment score with lexical coverage. Without it
    the verifier is fully deterministic and dependency-free, which is what the
    unit tests and the default pipeline use.
    """

    def __init__(
        self,
        grounding_weight: float = 0.6,
        q2_weight: float = 0.4,
        nli: Optional[NLIPremiseChecker] = None,
        nli_weight: float = 0.5,
        max_claims: int = 8,
    ):
        self.grounding_weight = float(grounding_weight)
        self.q2_weight = float(q2_weight)
        self.nli = nli
        self.nli_weight = float(nli_weight)
        self.max_claims = int(max_claims)

    # -- lexical grounding --------------------------------------------------
    @staticmethod
    def _context_term_set(context: str, lang: str) -> set:
        return set(content_terms(context, lang))

    def unsupported_terms(self, response: str, context: str, lang: str) -> List[str]:
        """Content terms the response asserts that the passage does not contain."""
        ctx = self._context_term_set(context, lang)
        return [t for t in content_terms(response, lang) if t not in ctx]

    def support(self, response: str, context: str, lang: str) -> float:
        """Share of the response's content terms supported by the passage.

        A refusal makes no factual claim, so it is trivially fully supported and
        scores 1.0 (this is checked explicitly, because a refusal string such as
        "no information available" does contain content words).
        """
        if is_refusal(response, lang):
            return 1.0
        resp_terms = content_terms(response, lang)
        if not resp_terms:
            return 1.0
        ctx = self._context_term_set(context, lang)
        if not ctx:
            return 0.0
        supported = sum(1 for t in resp_terms if t in ctx)
        lexical = supported / len(resp_terms)
        if self.nli is None:
            return lexical
        # Blend with a sentence-level entailment judgement when available.
        claims = self._claims(response)
        if not claims:
            return lexical
        entail = sum(self.nli.entailment(context, c) for c in claims) / len(claims)
        return (1 - self.nli_weight) * lexical + self.nli_weight * entail

    def _claims(self, response: str) -> List[str]:
        """Split a response into sentence-level claims (capped at ``max_claims``)."""
        import re

        parts = [p.strip() for p in re.split(r"[.!?;\n。！？；]+", response) if p.strip()]
        return parts[: self.max_claims]

    # -- Q2-style consistency ----------------------------------------------
    @staticmethod
    def _sentences(text: str) -> List[str]:
        import re

        return [s.strip() for s in re.split(r"[.!?;\n。！？；]+", text) if s.strip()]

    def q2_consistency(self, response: str, question: str, context: str, lang: str) -> float:
        r"""Does the response draw its content from the *question-relevant* passage?

        Q\ :sup:`2` re-derives the question from the answer to check consistency;
        with no model available this deterministic proxy finds the context
        sentences that mention the question's content terms (the passages that
        could answer it) and measures what share of the response's content terms
        come from those sentences. A grounded but off-topic answer (drawn from an
        unrelated sentence) scores 0, and no gold answer is consulted.
        """
        q_terms = set(content_terms(question, lang))
        resp_terms = content_terms(response, lang)
        if not q_terms:
            return 1.0
        if not resp_terms:
            return 0.0
        relevant_terms: set = set()
        for sent in self._sentences(context):
            sent_terms = set(content_terms(sent, lang))
            if sent_terms & q_terms:
                relevant_terms |= sent_terms
        if not relevant_terms:
            return 0.0
        grounded = sum(1 for t in resp_terms if t in relevant_terms)
        return grounded / len(resp_terms)


    # -- main entry ---------------------------------------------------------
    def score(
        self,
        response: str,
        context: str,
        question: str,
        lang: str = "en",
        is_impossible: bool = False,
    ) -> Dict[str, Any]:
        """Reference-free reward for one response.

        Returns ``support``/``groundedness`` (aliases), ``unsupported_rate``,
        ``unsupported_terms``, ``q2_consistency``, ``answerability_alignment``,
        ``is_refusal`` and the combined ``total`` in [0, 1].
        """
        refused = is_refusal(response, lang)
        support = self.support(response, context, lang)
        unsupported = self.unsupported_terms(response, context, lang)
        n_resp_terms = len(content_terms(response, lang)) or 1
        unsupported_rate = len(unsupported) / n_resp_terms

        q2 = self.q2_consistency(response, question, context, lang)
        align = 1.0 if bool(refused) == bool(is_impossible) else 0.0

        if is_impossible:
            # Abstaining is the aligned behaviour; a non-refusal is only rewarded
            # to the extent it stays grounded.
            base = 0.5 * align + 0.5 * support
        else:
            base = self.grounding_weight * support + self.q2_weight * q2
        total = min(max(base, 0.0), 1.0)

        return {
            "support": round(support, 6),
            "groundedness": round(support, 6),
            "unsupported_rate": round(unsupported_rate, 6),
            "unsupported_terms": unsupported[:20],
            "q2_consistency": round(q2, 6),
            "answerability_alignment": align,
            "is_refusal": bool(refused),
            "total": round(total, 6),
        }

    def rank_candidates(
        self,
        candidates: Sequence[str],
        context: str,
        question: str,
        lang: str = "en",
        is_impossible: bool = False,
    ) -> List[Dict[str, Any]]:
        """Score and sort candidates best-first (deterministic tie-break)."""
        scored = [
            {"candidate": c,
             **self.score(c, context, question, lang, is_impossible)}
            for c in candidates
        ]
        scored.sort(key=lambda r: (-r["total"], normalize(r["candidate"])))
        return scored


