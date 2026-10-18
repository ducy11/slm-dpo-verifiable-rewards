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

#: Minimum dropout for the router. The baseline used 0.1 and overfit; the
#: constructor clamps to at least this value so a config cannot quietly undo it.
MIN_DROPOUT = 0.3

#: Fallback threshold, used only when a router was never calibrated. The
#: pipeline should set a calibrated ``tau`` (see evaluation/calibration.py);
#: this is an explicit named constant rather than a literal buried in the code.
DEFAULT_TAU = 0.5


class AbstentionRouter(nn.Module):
    """Two-headed gate over pooled hidden states.

    Deliberately small (``hidden -> width -> heads``), but **regularised**: a
    LayerNorm on the input, a dropout of at least :data:`MIN_DROPOUT` between the
    shared projection and the heads, and (at the training site) L2 weight decay.
    The baseline used ``dropout=0.1`` and no normalisation, which is what let the
    abstention head memorise the training split (train AUROC 0.799 vs test 0.657).

    ``num_layers`` controls multi-layer aggregation: when the caller passes a
    *sequence* of hidden states (one per transformer layer), each is mean-pooled
    and the results are concatenated, so the head sees more than the single
    frozen final layer the baseline pooled.
    """

    def __init__(
        self,
        hidden_size: int = 896,
        dropout: float = 0.3,
        width: int = 128,
        num_layers: int = 1,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.width = width
        # Heavy regularisation is the point, not a default to be tuned down.
        self.dropout = max(float(dropout), MIN_DROPOUT)
        self.num_layers = max(int(num_layers), 1)
        self.use_layer_norm = bool(use_layer_norm)
        in_dim = hidden_size * self.num_layers
        self.input_norm = nn.LayerNorm(in_dim) if use_layer_norm else nn.Identity()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.language_head = nn.Linear(width, len(LANGUAGE_EXPERTS))
        self.abstention_head = nn.Linear(width, 2)
        #: Calibrated decision threshold, set after temperature scaling on the
        #: validation split (see evaluation/calibration.py). ``None`` means "not
        #: yet calibrated" and falls back to :data:`DEFAULT_TAU`.
        self.tau: Optional[float] = None

    def _pool(self, hidden_states: Any) -> torch.Tensor:
        """Mean-pool one state (or concatenate several mean-pooled states)."""
        if isinstance(hidden_states, (list, tuple)):
            pooled = [self._pool(h) for h in hidden_states]
            return torch.cat(pooled, dim=-1)
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.mean(dim=1)
        return hidden_states

    def forward(self, hidden_states: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """``hidden_states``: ``(B, H)``, ``(B, T, H)``, or a sequence of them.

        A 3-D tensor is mean-pooled over time; a sequence is pooled per layer and
        concatenated (multi-layer aggregation).
        """
        h = self._pool(hidden_states).float()
        h = self.input_norm(h)
        h = self.shared(h)
        return self.language_head(h), self.abstention_head(h)

    def resolve_tau(self, tau: Optional[float] = None) -> float:
        """Explicit ``tau`` > calibrated ``self.tau`` > :data:`DEFAULT_TAU`."""
        if tau is not None:
            return float(tau)
        if self.tau is not None:
            return float(self.tau)
        return DEFAULT_TAU

    @torch.no_grad()
    def route(self, hidden_states: Any, tau: Optional[float] = None) -> Dict[str, torch.Tensor]:
        """Resolve expert assignments for a batch at the resolved threshold.

        ``tau`` overrides the router's calibrated threshold for this call (the
        sweep still needs to vary it); when omitted the calibrated value from
        ``save_router``/``self.tau`` is used, falling back to
        :data:`DEFAULT_TAU` only when the head was never calibrated.
        """
        tau = self.resolve_tau(tau)
        lang_logits, abst_logits = self.forward(hidden_states)

        # Returns
        # -------
        # ``expert_index`` : int tensor, 0..3 (3 = abstention expert) -- hard routing
        # ``p_abstain``    : float tensor, P(unanswerable); the per-sample
        #                    confidence consumed by risk-coverage / ECE metrics
        # ``p_language``   : float tensor ``(B, 3)`` softmax over languages
        # ``gates``        : float tensor ``(B, 4)`` soft expert weights that blend
        #                    the language expert with the abstention expert in
        #                    proportion to ``p_abstain``. Soft routing is
        #                    deliberately **tau-independent**: tau only selects the
        #                    hard ``expert_index``, so the soft variant is a genuine
        #                    alternative rather than a restatement of the hard one.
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


def pool_last_layers(
    hidden_states: Sequence[torch.Tensor],
    attention_mask: torch.Tensor,
    num_layers: int,
) -> torch.Tensor:
    """Padding-masked mean of the last ``num_layers`` states, concatenated.

    Masking is load-bearing, not cosmetic. Averaging with ``mean(dim=1)`` divides
    by the *padded* sequence length, so the pooled vector depends on the longest
    prompt in the batch: measured on the ViQuAD test split, the same question
    yields pooled vectors differing by up to 24.3 at batch 8 versus batch 32,
    against a mean magnitude of 1.1. The router is trained at batch 8
    (``train_abstention_router --hidden-batch-size``) while ``MoEEngine`` chunks
    at 32, so without masking the abstention head sees inputs it was never
    trained on, and its decision depends on how requests happen to be batched.

    Callers must also pass mask-derived ``position_ids``
    (:func:`position_ids_from_mask`): with left padding the default ``arange``
    positions include the pads, so every real token's RoPE phase shifts with the
    amount of padding.
    """
    mask = attention_mask.unsqueeze(-1).float()          # (B, T, 1)
    denom = mask.sum(dim=1).clamp(min=1.0)               # (B, 1)
    layers = list(hidden_states)[-num_layers:]
    return torch.cat([((h.float() * mask).sum(dim=1) / denom) for h in layers],
                     dim=-1)


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Left-padding-safe ``position_ids``: pads get 0, real tokens count 0..n-1.

    Qwen2's default is ``arange(seq_len)``, which counts the pads too, so with
    left padding a row's real tokens start at position ``n_pad`` instead of 0.
    The representation then depends on the batch, which is the second half of the
    batch-dependence fixed by :func:`pool_last_layers`.
    """
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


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
        "num_layers": getattr(router, "num_layers", 1),
        "use_layer_norm": getattr(router, "use_layer_norm", True),
        "tau": getattr(router, "tau", None),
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
    payload = torch.load(path, map_location=device, weights_only=False)
    router = AbstentionRouter(
        hidden_size=payload.get("hidden_size", 896),
        width=payload.get("width", 128),
        dropout=payload.get("dropout", 0.3),
        num_layers=payload.get("num_layers", 1),
        use_layer_norm=payload.get("use_layer_norm", True),
    )
    router.load_state_dict(payload["router_state_dict"])
    router.tau = payload.get("tau")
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
