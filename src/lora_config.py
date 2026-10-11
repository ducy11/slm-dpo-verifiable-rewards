"""
Config-driven LoRA capacity, incl. per-language (LoRA-MoE) adapters.

Why this module exists
----------------------
Both training entry points hard-coded the adapter::

    LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
               bias="none", task_type="CAUSAL_LM", target_modules="all-linear")

so there was **no config path** to scale rank/alpha or to attach language
specific adapters. On a 0.5B backbone that matters: a single shared adapter has
to hold three languages at once, and cross-lingual interference is a plausible
driver of the DuReader extraction collapse (EM 0.007).

This module provides:

``LANGUAGE_TARGET_MODULES``
    The seven linear projections of a Qwen2 decoder block. ``"all-linear"``
    already expands to these, but naming them explicitly makes the *choice*
    auditable and lets a caller deliberately restrict to attention-only
    (``ATTENTION_TARGET_MODULES``) for an ablation.
``resolve_lora_params``
    Pure rank/alpha resolution with a ``scale`` multiplier
    (``scale=4`` turns ``r=16, alpha=32`` into ``r=64, alpha=128``), plus named
    presets.
``build_lora_config``
    A single :class:`peft.LoraConfig` from explicit or preset arguments.
``build_lora_moe_configs``
    One adapter per language, so each language gets its own low-rank update and
    gradients cannot overwrite another language's subspace (Language MoE).

``peft`` is imported lazily so the pure helpers stay unit-testable on CPU
without the dependency (``tests/test_lora_config.py``).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "LANGUAGE_TARGET_MODULES",
    "ATTENTION_TARGET_MODULES",
    "RANK_PRESETS",
    "resolve_lora_params",
    "resolve_target_modules",
    "build_lora_config",
    "build_lora_moe_configs",
    "describe_lora_config",
]

#: Every linear projection in a Qwen2 decoder block. Extending beyond
#: ``q_proj, v_proj`` is required so the MLP pathway (gate/up/down) is adapted
#: too -- the baseline relied on PEFT's ``"all-linear"`` alias for this, but
#: never recorded *which* modules that expanded to.
LANGUAGE_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)

#: Attention-only variant, kept for the capacity ablation.
ATTENTION_TARGET_MODULES: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

#: Named (rank, alpha) presets. ``small`` reproduces the baseline exactly.
RANK_PRESETS: Dict[str, Tuple[int, int]] = {
    "small": (16, 32),
    "medium": (32, 64),
    "large": (64, 128),
}

TargetModules = Union[str, Sequence[str]]


def resolve_lora_params(
    rank: int = 16,
    alpha: Optional[int] = None,
    scale: Optional[float] = None,
    preset: Optional[str] = None,
) -> Tuple[int, int]:
    """Resolve ``(r, alpha)`` from explicit values, a preset, and/or a scale.

    Precedence: ``preset`` sets the base, ``rank``/``alpha`` override it, and
    ``scale`` multiplies whatever results. ``alpha`` defaults to ``2 * rank``
    (the common heuristic), so scaling rank alone keeps the ratio sensible.

    Raises ``ValueError`` for a non-positive rank or an unknown preset, so a bad
    config fails loudly instead of silently training with ``r=0``.
    """
    if preset is not None:
        if preset not in RANK_PRESETS:
            raise ValueError(
                f"unknown lora preset {preset!r}; choose from {sorted(RANK_PRESETS)}"
            )
        base_rank, base_alpha = RANK_PRESETS[preset]
        if rank == 16:  # default: let the preset win
            rank = base_rank
        if alpha is None:
            alpha = base_alpha

    r = int(rank)
    a = int(alpha) if alpha is not None else 2 * r
    if scale is not None:
        if scale <= 0:
            raise ValueError(f"lora scale must be positive, got {scale}")
        r = int(round(r * scale))
        a = int(round(a * scale))
    if r <= 0:
        raise ValueError(f"lora rank must be positive, got {r}")
    return r, a


def resolve_target_modules(
    target_modules: TargetModules = "all-linear",
    include_mlp: bool = True,
) -> Union[str, List[str]]:
    """Normalise a ``target_modules`` spec.

    * ``"all-linear"`` (PEFT alias) is passed through unchanged.
    * ``"attention"`` expands to :data:`ATTENTION_TARGET_MODULES`.
    * ``"all"`` / ``"language"`` expand to :data:`LANGUAGE_TARGET_MODULES`.
    * an explicit sequence is returned as a list.

    ``include_mlp=False`` drops the MLP projections from the named sets, which is
    how the "attention-only" ablation is expressed without a separate constant.
    """
    if isinstance(target_modules, str):
        key = target_modules.strip().lower()
        if key == "all-linear":
            return "all-linear"
        if key in ("all", "language", "all_linear_explicit"):
            modules = list(LANGUAGE_TARGET_MODULES)
        elif key == "attention":
            modules = list(ATTENTION_TARGET_MODULES)
        else:
            raise ValueError(
                f"unknown target_modules {target_modules!r}; use 'all-linear', "
                f"'all', 'attention', or an explicit list"
            )
    else:
        modules = [str(m) for m in target_modules]

    if not include_mlp:
        mlp = {"gate_proj", "up_proj", "down_proj"}
        modules = [m for m in modules if m not in mlp]
    return modules


def build_lora_config(
    rank: int = 16,
    alpha: Optional[int] = None,
    scale: Optional[float] = None,
    preset: Optional[str] = None,
    dropout: float = 0.05,
    target_modules: TargetModules = "all-linear",
    include_mlp: bool = True,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
    modules_to_save: Optional[Sequence[str]] = None,
):
    """Build a single :class:`peft.LoraConfig` from resolved parameters."""
    from peft import LoraConfig

    r, a = resolve_lora_params(rank=rank, alpha=alpha, scale=scale, preset=preset)
    kwargs: Dict[str, Any] = dict(
        r=r,
        lora_alpha=a,
        lora_dropout=float(dropout),
        bias=bias,
        task_type=task_type,
        target_modules=resolve_target_modules(target_modules, include_mlp),
    )
    if modules_to_save:
        kwargs["modules_to_save"] = list(modules_to_save)
    return LoraConfig(**kwargs)


def build_lora_moe_configs(
    languages: Iterable[str],
    **kwargs: Any,
) -> Dict[str, Any]:
    """One :class:`peft.LoraConfig` per language (Language MoE).

    Each language trains its own low-rank update on the shared frozen backbone,
    so an English gradient cannot overwrite the Vietnamese/Chinese subspace.
    The returned mapping is what an expert-per-language training loop iterates.
    """
    langs: List[str] = list(languages)
    if not langs:
        raise ValueError("build_lora_moe_configs needs at least one language")
    return {lang: build_lora_config(**kwargs) for lang in langs}


def describe_lora_config(config: Any) -> Dict[str, Any]:
    """JSON-serialisable summary of a ``LoraConfig`` for ``variant.json``/logs.

    Records the *resolved* target modules (not just ``"all-linear"``), so a
    published table can state exactly which projections were adapted.
    """
    targets = getattr(config, "target_modules", None)
    if isinstance(targets, (set, frozenset)):
        targets = sorted(targets)
    return {
        "r": getattr(config, "r", None),
        "lora_alpha": getattr(config, "lora_alpha", None),
        "lora_dropout": getattr(config, "lora_dropout", None),
        "bias": getattr(config, "bias", None),
        "task_type": str(getattr(config, "task_type", "")),
        "target_modules": targets,
    }

