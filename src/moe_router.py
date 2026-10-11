"""
Abstention-aware MoE router: two axes instead of one.

The original ``scripts/train_lora_moe.LanguageRouter`` predicts only *which
language* an input is, using labels produced by a hand-written heuristic
(``detect_language``: CJK codepoints + Vietnamese diacritics). That has two
problems:

1. It duplicates information the base model already encodes and cannot handle
   code-switched or diacritic-free text.
2. Routing by language alone gives the mixture **no role in hallucination
   reduction** -- it only avoids overwriting language knowledge. Since the
   measured forgetting rate of continual fine-tuning is already small (~2.6%),
   that leaves the architecture without a compelling justification.

This module adds a second axis. The router emits:

``language_logits`` -> which specialist expert should answer (vi / en / zh)
``abstain_logits``  -> how likely the question is *unanswerable* from the passage

At inference the two are combined with a threshold ``tau``: when
``P(unanswerable) > tau`` the input is routed to a dedicated **abstention
expert**, otherwise to the language specialist. Sweeping ``tau`` therefore
traces an extraction/refusal trade-off *at inference time* instead of freezing
one operating point during training -- and the resulting confidences can be
scored with the risk-coverage / calibration metrics in ``evaluation/metrics.py``.

Labels come from ground truth (``source_dataset``/``lang`` for the language axis,
``is_impossible`` for the abstention axis), so the router is trained on real
signal rather than asked to imitate the old heuristic. ``detect_language`` is
kept only as an inference-time fallback for records with no metadata.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from src.evidence_extractor import detect_language

#: Expert index -> language code. Index 3 is the shared abstention expert.
LANGUAGE_EXPERTS = ("vi", "en", "zh")
ABSTAIN_INDEX = 3
NUM_EXPERTS = len(LANGUAGE_EXPERTS) + 1

#: ``source_dataset`` values used by the existing DPO data -> language code.
SOURCE_TO_LANG = {"viquad": "vi", "squad": "en", "dureader": "zh"}


class AbstentionRouter(nn.Module):
    """Two-headed gate over mean-pooled last-layer hidden states.

    Deliberately tiny (``hidden -> 128 -> heads``): training needs no gradient
    through the base model and inference overhead stays negligible.
    """

    def __init__(self, hidden_size: int = 896, dropout: float = 0.1, width: int = 128):
        super().__init__()
        self.hidden_size = hidden_size
        self.width = width
        self.dropout = dropout
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, width),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.language_head = nn.Linear(width, len(LANGUAGE_EXPERTS))
        self.abstain_head = nn.Linear(width, 2)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``hidden_states``: ``(B, H)`` or ``(B, T, H)`` (mean-pooled if 3-D)."""
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.mean(dim=1)
        h = self.shared(hidden_states.float())
        return self.language_head(h), self.abstain_head(h)

    @torch.no_grad()
    def route(
        self, hidden_states: torch.Tensor, tau: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """Resolve expert assignments for a batch at abstention threshold ``tau``.

        Returns
        -------
        ``expert_index`` : int tensor, 0..3 (3 = abstention expert) -- hard routing
        ``p_abstain``    : float tensor, P(unanswerable); the per-sample
                           confidence consumed by risk-coverage / ECE metrics
        ``p_language``   : float tensor ``(B, 3)`` softmax over languages
        ``gates``        : float tensor ``(B, 4)`` soft expert weights that blend
                           the language expert with the abstention expert in
                           proportion to ``p_abstain``. Soft routing is
                           deliberately **tau-independent**: tau only selects the
                           hard ``expert_index``, so the soft variant is a genuine
                           alternative rather than a restatement of the hard one.
        """
        lang_logits, abst_logits = self.forward(hidden_states)
        p_lang = torch.softmax(lang_logits, dim=-1)
        p_abst = torch.softmax(abst_logits, dim=-1)[:, 1]

        lang_idx = p_lang.argmax(dim=-1)
        hard_idx = torch.where(
            p_abst > tau,
            torch.full_like(lang_idx, ABSTAIN_INDEX),
            lang_idx,
        )

        gates = torch.zeros(
            lang_idx.shape[0], NUM_EXPERTS, device=p_lang.device, dtype=p_lang.dtype
        )
        gates.scatter_(1, lang_idx.unsqueeze(-1), (1.0 - p_abst).unsqueeze(-1))
        gates[:, ABSTAIN_INDEX] = gates[:, ABSTAIN_INDEX] + p_abst

        return {
            "expert_index": hard_idx,
            "p_abstain": p_abst,
            "p_language": p_lang,
            "gates": gates,
        }


def save_router(
    router: AbstentionRouter, path: str, extra: Optional[Dict[str, Any]] = None
) -> None:
    """Persist weights plus the metadata needed to rebuild the expert set.

    ``width`` must be stored: without it a router built with a non-default width
    cannot be reconstructed and ``load_state_dict`` fails on a shape mismatch.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, Any] = {
        "router_state_dict": router.state_dict(),
        "hidden_size": router.hidden_size,
        "width": router.width,
        "dropout": router.dropout,
        "num_experts": NUM_EXPERTS,
        "language_experts": list(LANGUAGE_EXPERTS),
        "abstain_index": ABSTAIN_INDEX,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_router(
    path: str, device: str = "cpu"
) -> Tuple[AbstentionRouter, Dict[str, Any]]:
    payload = torch.load(path, map_location=device)
    router = AbstentionRouter(
        hidden_size=payload.get("hidden_size", 896),
        width=payload.get("width", 128),
        dropout=payload.get("dropout", 0.1),
    )
    router.load_state_dict(payload["router_state_dict"])
    router.to(device)
    router.eval()
    meta = {k: v for k, v in payload.items() if k != "router_state_dict"}
    return router, meta


def build_router_labels(
    items: Sequence[Dict[str, Any]]
) -> Tuple[List[int], List[int]]:
    """Return ``(language_labels, abstain_labels)`` for a list of data records.

    Language labels prefer ground-truth ``lang`` / ``source_dataset`` and fall
    back to text detection only when both are absent.
    """
    lang_labels: List[int] = []
    abstain_labels: List[int] = []
    for it in items:
        lang = it.get("lang") or SOURCE_TO_LANG.get(it.get("source_dataset", ""), "")
        if lang not in LANGUAGE_EXPERTS:
            probe = it.get("prompt") or "{}\n{}".format(
                it.get("context", ""), it.get("question", "")
            )
            lang = detect_language(probe)
            if lang not in LANGUAGE_EXPERTS:
                lang = "en"
        lang_labels.append(LANGUAGE_EXPERTS.index(lang))
        abstain_labels.append(1 if it.get("is_impossible") else 0)
    return lang_labels, abstain_labels
