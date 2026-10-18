"""
Router-driven LoRA-MoE inference.

``evaluation/eval_all_baselines.py`` evaluates the "LoRA-MoE" model by manually
loading whichever single-language expert matches the dataset being scored
(``expert_vi`` for ViQuAD, ``expert_en`` for SQuAD, ...), with a code comment
admitting *"full MoE would use the router"*. As a result the reported LoRA-MoE
row is numerically identical to the single-language DPO rows, the trained router
is never exercised, and the "FR = 0.0%" claim is vacuous -- a frozen Vi expert
re-evaluated on ViQuAD cannot have forgotten anything. The ``Combined`` column
is worse: it falls back to ``expert_vi``, so English questions there are
answered by the Vietnamese expert.

This module runs the real thing:

1. Load the shared base model **once** and attach every expert as a named PEFT
   adapter (each is ~1.5M params, so four fit easily in 12 GB next to the 0.5B
   base).
2. With adapters disabled, run one batched forward pass for mean-pooled
   last-layer hidden states and let
   :class:`~src.moe_router.AbstentionRouter` assign an expert per sample at
   threshold ``tau``.
3. Group samples by assigned expert, switch the active adapter once per group,
   and generate in batches.
4. Return per-sample routing metadata (``expert_index``, ``p_abstain``,
   ``gates``) so sweeping ``tau`` yields the inference-time extraction/refusal
   trade-off and feeds the risk-coverage / calibration metrics.

Adapter switching is cheap (it only flips which LoRA matrices are active), which
is what makes per-sample routing practical at evaluation scale.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evidence_extractor import REFUSAL_TEXT
from src.moe_router import (
    ABSTAIN_INDEX,
    LANGUAGE_EXPERTS,
    load_router,
    pool_last_layers,
    position_ids_from_mask,
)

#: Adapter name used for the shared abstention expert.
ABSTAIN_NAME = "abstain"


class MoEEngine:
    """Base model + N named LoRA experts + a learned 2-axis router."""

    def __init__(
        self,
        base_model_name: str,
        expert_paths: Dict[str, str],
        router_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_input_length: int = 384,
        max_new_tokens: int = 64,
        abstention_mode: str = "fallback",
        refusal_text: Optional[Dict[str, str]] = None,
    ):
        """``abstention_mode``: ``"fallback"`` (default; the abstention index maps
        to the router's top language expert, pre-config behaviour) or
        ``"template"`` (the abstention branch deterministically emits the
        canonical refusal template of the top language -- no fourth LoRA
        adapter exists, see ``moe_config.json``'s ``abstention.decision``).
        ``refusal_text`` overrides the canonical per-language refusal strings.
        """
        self.device = device
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.abstention_mode = abstention_mode
        self.refusal_text: Dict[str, str] = (
            dict(refusal_text) if refusal_text else dict(REFUSAL_TEXT)
        )
        # Index -> adapter name: language experts first, abstention expert last.
        self.index_to_name: List[str] = list(LANGUAGE_EXPERTS) + [ABSTAIN_NAME]

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left padding is required for correct batched generation.
        self.tokenizer.padding_side = "left"

        base = AutoModelForCausalLM.from_pretrained(
            base_model_name, torch_dtype=dtype, trust_remote_code=True,
            attn_implementation="eager",
        )
        self.hidden_size = base.config.hidden_size

        self.loaded: Dict[str, str] = {}
        model = None
        for name in self.index_to_name:
            path = expert_paths.get(name)
            if not path or not os.path.exists(path):
                continue
            if model is None:
                model = PeftModel.from_pretrained(base, path, adapter_name=name)
            else:
                model.load_adapter(path, adapter_name=name)
            self.loaded[name] = path
        if model is None:
            raise FileNotFoundError(f"No expert adapters found in {expert_paths}")

        self.model = model.to(device)
        self.model.eval()
        self.router, self.router_meta = load_router(router_path, device=device)
        #: How many transformer layers the router aggregates (from its checkpoint).
        self.num_layers = int(self.router_meta.get("num_layers", 1))
        self.pooled_dim = self.hidden_size * self.num_layers

        #: Adapter names requested but unavailable -> routing falls back.
        self.missing = [n for n in self.index_to_name if n not in self.loaded]
        if self.missing:
            if self.missing == [ABSTAIN_NAME] and self.abstention_mode == "template":
                print("  [MoE] abstention branch = template mode: no abstain adapter "
                      "needed (deterministic refusal of the top language choice)")
            else:
                print(f"  [MoE] missing experts {self.missing}; routing will fall back")

    # -- routing -----------------------------------------------------------
    @torch.no_grad()
    def pooled_hidden_states(self, prompts: Sequence[str]) -> torch.Tensor:
        """Mean-pooled hidden states with **all adapters disabled**.

        Routing must see the shared base representation, not an expert-specific
        one; otherwise the assignment would depend on which adapter happens to be
        active and would no longer be well defined.

        The last ``self.num_layers`` layers are mean-pooled and concatenated, so
        the representation matches what ``scripts/train_abstention_router.py``
        produced when it trained the router (``--num-layers``). If the two
        disagree the router silently sees out-of-distribution inputs.
        """
        prompts = list(prompts)
        if not prompts:
            return torch.zeros(0, self.pooled_dim, device=self.device)
        # Chunked forward: requesting hidden_states over a whole split in one
        # shot materialises every layer for every sample (24 x (B, seq, 896)),
        # which is what OOMs the 12 GiB card at B=286+. Chunking keeps the
        # per-layer activation slice small while producing (bit-)identical
        # pooled vectors to a single batched call.
        chunk = 32
        pooled: List[torch.Tensor] = []
        for start in range(0, len(prompts), chunk):
            enc = self.tokenizer(
                prompts[start:start + chunk], return_tensors="pt", padding=True,
                truncation=True, max_length=self.max_input_length,
            ).to(self.device)
            # num_logits_to_keep=1: only hidden_states are used, but the
            # CausalLM head would otherwise materialise (batch, seq, vocab) fp32
            # logits and OOM this 12 GiB card from allocator fragmentation. The
            # trunk runs before the LM head, so the pooled vectors are
            # bit-identical. Must match scripts/train_abstention_router.py,
            # which produced the router's training representation.
            enc["position_ids"] = position_ids_from_mask(enc["attention_mask"])
            with self.model.disable_adapter():
                out = self.model(**enc, output_hidden_states=True, return_dict=True,
                                 num_logits_to_keep=1)
            pooled.append(pool_last_layers(out.hidden_states, enc["attention_mask"],
                                           self.num_layers))
            # freed before the next chunk: the whole-split case is the one that
            # OOM'd, not the chunk itself.
            torch.cuda.empty_cache()
        return torch.cat(pooled, dim=0)   # (B, H * num_layers)

    @torch.no_grad()
    def assign(self, prompts: Sequence[str], tau: Optional[float] = None) -> Dict[str, Any]:
        """Route a batch; returns resolved indices plus confidence metadata.

        ``requested_index`` is what the router asked for; ``expert_index`` is what
        will actually be used after falling back for any unavailable adapter.

        ``tau`` defaults to the router's **calibrated** threshold (stored in the
        checkpoint by ``scripts/train_abstention_router.py``), not a literal 0.5.
        """
        pooled = self.pooled_hidden_states(prompts)
        routed = self.router.route(pooled, tau=tau)
        requested = routed["expert_index"].tolist()
        lang_argmax = routed["p_language"].argmax(dim=-1).tolist()

        fallback = next(
            (i for i, n in enumerate(self.index_to_name) if n in self.loaded), 0
        )

        resolved: List[int] = []
        for pos, i in enumerate(requested):
            name = self.index_to_name[i]
            if name in self.loaded:
                resolved.append(i)
                continue
            if name == ABSTAIN_NAME:
                if self.abstention_mode == "template":
                    # Branch 3 is not a LoRA expert: it is the deterministic
                    # refusal template of the top language choice. Keep the
                    # requested index; generate() emits the template directly.
                    resolved.append(i)
                    continue
                # Legacy fallback: use the router's language choice.
                cand = lang_argmax[pos]
            else:
                cand = LANGUAGE_EXPERTS.index(name)
            resolved.append(cand if self.index_to_name[cand] in self.loaded else fallback)

        return {
            "expert_index": resolved,
            "requested_index": requested,
            "p_abstain": routed["p_abstain"].tolist(),
            "gates": routed["gates"].tolist(),
            "p_language": routed["p_language"].tolist(),
        }

    # -- generation --------------------------------------------------------
    @torch.no_grad()
    def _generate_group(self, prompts: Sequence[str], adapter_name: str) -> List[str]:
        """Greedy-decode a group that shares one active adapter."""
        self.model.set_adapter(adapter_name)
        enc = self.tokenizer(
            list(prompts), return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_input_length,
        ).to(self.device)
        in_len = enc["input_ids"].shape[1]
        out = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen = out[:, in_len:]
        return [
            self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen
        ]

    @torch.no_grad()
    def generate(
        self, prompts: Sequence[str], tau: float = 0.5, batch_size: int = 8
    ) -> List[Dict[str, Any]]:
        """Route then generate, returning one record per input prompt (in order).

        Each record carries ``response``, ``expert``, ``expert_index`` and
        ``p_abstain`` -- the last being the per-sample confidence consumed by the
        risk-coverage and ECE metrics.
        """
        prompts = list(prompts)
        if not prompts:
            return []
        routing = self.assign(prompts, tau=tau)
        # Top language choice per sample (used both by the template refusals
        # and included as metadata on every record).
        lang_idx = [
            int(max(range(len(pl)), key=pl.__getitem__))
            for pl in routing["p_language"]
        ]

        # Group by resolved expert so the adapter is switched once per group
        # rather than once per sample.
        groups: Dict[int, List[int]] = {}
        for pos, eidx in enumerate(routing["expert_index"]):
            groups.setdefault(eidx, []).append(pos)

        results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
        for eidx, positions in groups.items():
            if eidx == ABSTAIN_INDEX and self.abstention_mode == "template":
                # Deterministic abstention branch: no generation, no adapter.
                # The response is the canonical refusal template of the
                # router's top language choice (from moe_config.json).
                for p in positions:
                    lang = LANGUAGE_EXPERTS[lang_idx[p]]
                    results[p] = {
                        "response": self.refusal_text.get(lang, ""),
                        "expert": ABSTAIN_NAME,
                        "expert_index": eidx,
                        "requested_index": routing["requested_index"][p],
                        "p_abstain": routing["p_abstain"][p],
                        "p_language": routing["p_language"][p],
                        "gates": routing["gates"][p],
                        "from_template": True,
                    }
                continue
            name = self.index_to_name[eidx]
            for start in range(0, len(positions), batch_size):
                chunk = positions[start:start + batch_size]
                texts = self._generate_group([prompts[p] for p in chunk], name)
                for p, text in zip(chunk, texts):
                    results[p] = {
                        "response": text,
                        "expert": name,
                        "expert_index": eidx,
                        "requested_index": routing["requested_index"][p],
                        "p_abstain": routing["p_abstain"][p],
                        "p_language": routing["p_language"][p],
                        "gates": routing["gates"][p],
                        "from_template": False,
                    }
        return [r for r in results if r is not None]

    def route_distribution(self, prompts: Sequence[str], tau: Optional[float] = None) -> Dict[str, int]:
        """How many samples each adapter receives -- useful sanity check."""
        out = self.assign(prompts, tau=tau)
        counts: Dict[str, int] = {n: 0 for n in self.index_to_name}
        for i in out["expert_index"]:
            counts[self.index_to_name[i]] += 1
        return counts


def load_expert_paths(moe_config_path: str) -> Dict[str, str]:
    """Map adapter names to paths from a ``moe_config.json``.

    Accepts both the new ``{"experts": {...}}`` layout and the legacy
    ``expert_<lang>`` keys written by ``scripts/train_lora_moe.py``.
    """
    with open(moe_config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    paths: Dict[str, str] = {}
    experts = cfg.get("experts", {})
    for lang in LANGUAGE_EXPERTS:
        if lang in experts:
            paths[lang] = experts[lang]
        elif f"expert_{lang}" in cfg:
            paths[lang] = cfg[f"expert_{lang}"]
    if ABSTAIN_NAME in experts:
        paths[ABSTAIN_NAME] = experts[ABSTAIN_NAME]
    elif "expert_abstain" in cfg:
        paths[ABSTAIN_NAME] = cfg["expert_abstain"]
    return paths
