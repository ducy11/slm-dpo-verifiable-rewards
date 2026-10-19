"""
Verifiable-Reward-weighted DPO trainer.

Standard DPO weights every preference pair equally. But pairs are not equally
informative: a pair whose ``chosen`` and ``rejected`` differ only slightly under
the verifiable reward carries little factual signal, while a pair with a large
reward margin is an unambiguous correctness contrast. This trainer uses the
reward margin -- persisted per sample by
``scripts/generate_verifiable_candidates.py`` -- as a per-sample weight:

    L = (1/B) * sum_i w_i * L_DPO(i)               (+ rpo_alpha * NLL)

where ``w_i = f(margin_i) / mean_dataset(f(margin))`` has mean 1 *over the
dataset*, so the effective learning rate is unchanged. That normalisation matters
experimentally: it isolates the effect of relative weighting from any effect of
simply scaling the gradient, keeping the comparison against the plain-DPO
baselines fair.

The divisor being dataset-level rather than batch-level is load-bearing. Every
config in ``configs/`` trains with ``per_device_train_batch_size=1``, and a
batch-level divisor makes a one-sample batch divide by its own weight, so
``w == 1`` for every sample and the "weighted" arm becomes bit-identical to plain
DPO (measured: loss 12.573493004 either way). It also keeps ``w_i`` a function of
sample ``i`` alone instead of letting it depend on batch composition.
``scripts/smoke_vr_dpo.py`` defaults to batch size 1 so that regression stays
visible.

The NLL anchor (``rpo_alpha``, available in TRL 0.11.0's ``DPOConfig``) is left
unweighted, matching TRL's own semantics where the scalar NLL term is added to
the mean loss. It counteracts the extraction-accuracy collapse reported in
``docs/report.md`` (ViQuAD 0.72 -> 0.38) by keeping the policy close to the gold
responses instead of only pushing rejected answers down.

Setting ``margin_weight_mode="none"`` reproduces standard DPO exactly, which is
what the ablation relies on.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
from datasets import Dataset
from trl import DPOTrainer

from src.utils import read_records

WeightMode = Literal["none", "linear", "sqrt", "shifted", "sigmoid", "power"]

#: Column carrying the per-sample verifiable reward margin.
MARGIN_COLUMN = "reward_margin"

#: Column carrying the per-sample language (for per-language loss scaling).
LANG_COLUMN = "lang"


def _raw_margin_weights(
    m: torch.Tensor, mode: WeightMode, w_min: float, temperature: float,
    gamma: float = 1.0,
) -> torch.Tensor:
    """``f(margin)`` before any normalisation.

    ``mode``
        none     -> all weights 1 (plain DPO)
        linear   -> w = clamp(margin, min=w_min)
        sqrt     -> w = sqrt(clamp(margin, min=w_min))   (softer, compresses
                    the dominance of very large margins)
        shifted  -> w = clamp(margin - w_min, min=0)      (hard threshold)
        sigmoid  -> w = sigmoid((margin - w_min) / temperature)
        power    -> w = clamp(margin, min=w_min) ** gamma

    ``gamma`` is the margin-scaling exponent used by ``power`` (and by the
    Pareto sweep over the margin strength); ``gamma=1`` reproduces ``linear``.
    """
    if mode == "none":
        return torch.ones_like(m)
    if mode == "linear":
        return m.clamp(min=w_min)
    if mode == "sqrt":
        return m.clamp(min=w_min).sqrt()
    if mode == "shifted":
        return (m - w_min).clamp(min=0.0)
    if mode == "sigmoid":
        return torch.sigmoid((m - w_min) / max(temperature, 1e-6))
    if mode == "power":
        return m.clamp(min=w_min) ** float(gamma)
    raise ValueError(f"Unknown margin_weight_mode: {mode!r}")


def weight_normaliser(
    margins: Union[List[float], torch.Tensor],
    mode: WeightMode = "linear",
    w_min: float = 0.0,
    temperature: float = 0.2,
    gamma: float = 1.0,
) -> float:
    """Dataset-level mean of ``f(margin)``: the divisor that makes ``E[w] == 1``.

    Pass the result to ``compute_weights(normalise_by=...)``. Normalising over the
    whole dataset rather than over each mini-batch is what keeps the weighting
    alive at ``per_device_train_batch_size=1`` -- which is what every config in
    ``configs/`` uses. Per-batch normalisation divides a single-sample batch by
    its own weight, so ``w`` is exactly 1.0 for every sample and the "weighted"
    run is bit-identical to plain DPO (measured: loss 12.573493004 both ways).

    A dataset-level divisor also makes ``w_i`` a function of sample ``i`` alone,
    matching ``w_i = f(margin_i)`` in the module docstring; with per-batch
    normalisation a sample's weight depends on which samples share its batch.
    """
    m = torch.as_tensor(list(margins), dtype=torch.float32)
    if m.numel() == 0:
        return 1.0
    w = _raw_margin_weights(m, mode, w_min, temperature, gamma)
    total = float(w.sum())
    if total <= 1e-12:
        return 1.0
    return total / m.numel()


def compute_weights(
    margins: Union[List[float], torch.Tensor],
    mode: WeightMode = "linear",
    w_min: float = 0.0,
    temperature: float = 0.2,
    device: Optional[torch.device] = None,
    normalise_by: Optional[float] = None,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Turn reward margins into per-sample weights with mean 1.

    ``normalise_by``
        None  -> divide by *this batch's* own mean (legacy behaviour; degenerates
                 to all-ones when the batch holds a single sample)
        float -> divide by that dataset-level mean, from ``weight_normaliser``.
                 Works at any batch size, including 1.

    Returns a float32 tensor of mean 1 (unless every weight is 0, in which case
    uniform weights are returned to avoid a 0/0 loss).
    """
    m = torch.as_tensor(list(margins), dtype=torch.float32)
    if device is not None:
        m = m.to(device)

    if m.numel() == 0:
        return m

    w = _raw_margin_weights(m, mode, w_min, temperature, gamma)

    total = w.sum()
    if float(total) <= 1e-12:
        return torch.ones_like(m)
    if normalise_by is not None:
        return w / max(float(normalise_by), 1e-12)
    return w * (w.numel() / total)


def load_vr_preference_dataset(
    data_path: str,
    split_name: str = "train",
    drop_degenerate: bool = True,
    keep_lang: bool = False,
) -> Optional[Dataset]:
    """Load verifiable-reward DPO pairs, keeping ``reward_margin`` as a column.

    The margin column survives TRL's ``.map(_tokenize)`` (no ``remove_columns``)
    and is passed through ``DPODataCollatorWithPadding`` as a plain list, so it
    reaches ``get_batch_loss_metrics`` aligned with the batch.

    ``keep_lang`` additionally carries a ``lang`` column (from ``lang`` or
    ``source_dataset``) so :class:`VRDPOTrainer` can apply per-language loss
    scaling when a train file mixes languages.
    """
    if not data_path:
        return None
    try:
        pairs = read_records(data_path)
    except FileNotFoundError:
        print(f"[{split_name}] No data file at '{data_path}' -> skipping.")
        return None
    if not pairs:
        print(f"[{split_name}] Empty data file '{data_path}' -> skipping.")
        return None

    data: Dict[str, List[Any]] = {
        "prompt": [], "chosen": [], "rejected": [], MARGIN_COLUMN: [],
    }
    if keep_lang:
        from src.moe_router import SOURCE_TO_LANG
        data[LANG_COLUMN] = []
    n_dropped = 0
    for p in pairs:
        if drop_degenerate and p.get("is_degenerate"):
            n_dropped += 1
            continue
        data["prompt"].append(p["prompt"])
        data["chosen"].append(p["chosen"])
        data["rejected"].append(p["rejected"])
        data[MARGIN_COLUMN].append(
            float(p.get(MARGIN_COLUMN, p.get("chosen_score", 1.0) - p.get("rejected_score", 0.0)))
        )
        if keep_lang:
            data[LANG_COLUMN].append(
                p.get("lang") or SOURCE_TO_LANG.get(p.get("source_dataset", ""), "en")
            )

    if not data["prompt"]:
        print(f"[{split_name}] All {n_dropped} pairs degenerate -> skipping.")
        return None

    ds = Dataset.from_dict(data)
    margins = data[MARGIN_COLUMN]
    print(
        f"[{split_name}] Loaded {len(ds)} VR pairs from '{data_path}' "
        f"(dropped {n_dropped} degenerate; margin mean="
        f"{sum(margins) / len(margins):.3f} min={min(margins):.3f} max={max(margins):.3f})"
    )
    return ds


#: Bumped whenever the meaning of a cached array changes, so an old file is
#: ignored instead of being trusted.
REF_LOGPS_CACHE_VERSION = "vr-dpo-ref-logps-v2"


def dataset_fingerprint(dataset: Any) -> str:
    """``datasets`` fingerprint of ``dataset``, or ``""`` when it has none.

    Only a fallback: TRL tokenizes the train set with ``Dataset.map``, and
    ``datasets`` assigns a **random** fingerprint when the mapped function cannot
    be hashed, so the same data gets a different fingerprint in every process.
    Measured on the vi train set: ``e43bdffdca6ea503`` in one run and
    ``d9bf01c9093a6d6a`` in the next, same file. Prefer ``data_file_digest``.
    """
    return str(getattr(dataset, "_fingerprint", "") or "")


def data_file_digest(path: str, chunk_size: int = 1 << 20) -> str:
    """sha256 of a data file's bytes -- a deterministic dataset identifier.

    This is what the ref-logps cache is keyed on, so that the same rows can never
    be served while a regenerated or edited VR set gets its own entry.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()[:32]


def trl_version() -> str:
    """Installed TRL version.

    Part of the cache key because TRL decides the prompt/target formatting that
    the reference forward pass sees; the same jsonl under a different TRL can
    tokenize to different ids, hence different log-probs.
    """
    try:
        import trl
        return str(getattr(trl, "__version__", "") or "")
    except Exception:  # pragma: no cover - import failure only
        return ""


def base_model_id(model: Any) -> str:
    """Identifier of the *base* weights behind ``model``.

    With ``precompute_ref_log_probs`` TRL derives the reference by disabling the
    adapter (``null_ref_context``), so the cached values depend on the base
    checkpoint and not on the LoRA adapter -- which is also why the vanilla and
    margin-only arms can share one cache entry.
    """
    getter = getattr(model, "get_base_model", None)
    if callable(getter):
        try:
            model = getter() or model
        except Exception:  # pragma: no cover - depends on the model wrapper
            pass
    config = getattr(model, "config", None)
    name = getattr(config, "_name_or_path", None) if config is not None else None
    return str(name) if name else type(model).__name__


def ref_logps_cache_meta(
    *,
    data_id: str,
    n_examples: int,
    model_id: str,
    tokenizer_id: str,
    max_length: int,
    max_prompt_length: int,
    max_target_length: int,
    trl_version: str = "",
) -> Dict[str, Any]:
    """The inputs that fully determine the reference log-probs of a train set.

    ``data_id`` pins the rows, ``model_id`` the frozen reference weights, the
    tokenizer and truncation settings pin the tokenization, and ``trl_version``
    pins the prompt formatting TRL applies before it -- any of them changing must
    produce a different cache entry.
    """
    return {
        "version": REF_LOGPS_CACHE_VERSION,
        "data_id": data_id,
        "n_examples": int(n_examples),
        "model_id": model_id,
        "tokenizer_id": tokenizer_id,
        "max_length": int(max_length),
        "max_prompt_length": int(max_prompt_length),
        "max_target_length": int(max_target_length),
        "trl_version": trl_version,
    }


def ref_logps_cache_path(cache_dir: str, meta: Dict[str, Any]) -> str:
    """``cache_dir/ref_logps_<hash>.npz`` for ``meta``."""
    key = hashlib.sha256(
        json.dumps(meta, sort_keys=True).encode("utf-8")
    ).hexdigest()[:32]
    return os.path.join(cache_dir, f"ref_logps_{key}.npz")


def save_ref_logps_cache(
    path: str,
    *,
    chosen: Any,
    rejected: Any,
    meta: Dict[str, Any],
) -> str:
    """Atomically write a reference log-probs cache file, returning ``path``.

    Written to a temporary file and moved into place, so a kill during the write
    leaves either no file or a complete one -- never a truncated cache that the
    next run would happily load.
    """
    chosen_arr = np.asarray(chosen, dtype=np.float32)
    rejected_arr = np.asarray(rejected, dtype=np.float32)
    if chosen_arr.shape != rejected_arr.shape:
        raise ValueError(
            f"chosen/rejected shape mismatch: {chosen_arr.shape} vs {rejected_arr.shape}"
        )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.npz"
    np.savez_compressed(
        tmp,
        chosen=chosen_arr,
        rejected=rejected_arr,
        meta=np.array([json.dumps(meta, sort_keys=True)]),
    )
    os.replace(tmp, path)
    return path


def load_ref_logps_cache(
    path: str,
    *,
    expected_meta: Dict[str, Any],
    expected_len: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Cached ``(chosen, rejected)`` log-probs, or ``None`` if unusable.

    Any mismatch -- wrong dataset, base model, truncation settings, or length --
    is reported and treated as a miss, so the caller recomputes. Being wrong
    here would silently change what the model is trained against.
    """
    if not os.path.exists(path):
        print(
            f"  [ref-logps-cache] miss: {os.path.basename(path)} does not exist "
            f"(model={expected_meta.get('model_id')!r}, "
            f"tokenizer={expected_meta.get('tokenizer_id')!r}, "
            f"fingerprint={str(expected_meta.get('data_id'))[:12]}, "
            f"n_examples={expected_meta.get('n_examples')}, "
            f"truncation={expected_meta.get('max_length')}/"
            f"{expected_meta.get('max_prompt_length')}/"
            f"{expected_meta.get('max_target_length')})"
        )
        return None
    try:
        with np.load(path) as data:
            meta = json.loads(str(data["meta"][0]))
            chosen = data["chosen"]
            rejected = data["rejected"]
    except Exception as exc:
        print(f"  [ref-logps-cache] ignoring unreadable {path}: {exc}")
        return None
    if meta != expected_meta:
        print(f"  [ref-logps-cache] ignoring stale {path}: metadata mismatch")
        return None
    if chosen.shape != (expected_len,) or rejected.shape != (expected_len,):
        print(
            f"  [ref-logps-cache] ignoring stale {path}: expected {expected_len} rows, "
            f"found {chosen.shape} and {rejected.shape}"
        )
        return None
    return chosen, rejected


class VRDPOTrainer(DPOTrainer):
    """``DPOTrainer`` with per-sample verifiable-reward-margin weighting."""

    def __init__(
        self,
        *args,
        margin_weight_mode: WeightMode = "linear",
        margin_w_min: float = 0.0,
        margin_temperature: float = 0.2,
        margin_gamma: float = 1.0,
        margin_normaliser: Optional[float] = None,
        dpo_alpha: float = 1.0,
        ref_logps_cache_dir: Optional[str] = None,
        ref_logps_cache_data_id: Optional[str] = None,
        lang_loss_scales: Optional[Dict[str, float]] = None,
        gradient_balancer: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.margin_weight_mode = margin_weight_mode
        self.margin_w_min = margin_w_min
        self.margin_temperature = margin_temperature
        #: Exponent applied to the margin under ``margin_weight_mode="power"``;
        #: the margin-strength axis of the Pareto sweep (see scripts/pareto_sweep.py).
        self.margin_gamma = float(margin_gamma)
        #: Scale on the preference term. ``dpo_alpha = 0`` with
        #: ``rpo_alpha = 1`` removes the preference contrast and keeps only the
        #: NLL on the chosen completion -- the supervised fine-tuning arm used as
        #: a reviewer-requested baseline. The default 1.0 is a no-op.
        self.dpo_alpha = float(dpo_alpha)
        #: Dataset-level mean of ``f(margin)`` from ``weight_normaliser``. When
        #: set, weights no longer depend on batch composition, which is what makes
        #: the mechanism survive ``per_device_train_batch_size=1``.
        self.margin_normaliser = margin_normaliser
        #: Optional directory holding cached reference log-probs, see
        #: ``get_train_dataloader``. ``None`` disables caching and leaves TRL's
        #: behaviour untouched.
        self.ref_logps_cache_dir = ref_logps_cache_dir
        #: Deterministic id of the train rows (``data_file_digest`` of the source
        #: jsonl). Taking it from the caller rather than from the dataset is
        #: deliberate: ``Dataset._fingerprint`` is randomized by TRL's
        #: ``Dataset.map`` tokenization, so it cannot key a cache.
        self.ref_logps_cache_data_id = ref_logps_cache_data_id
        self._ref_logps_cache_used = False
        #: Dataset-level per-language loss multipliers from
        #: ``src.lang_balancing.inverse_frequency_weights``. Mean 1 over samples,
        #: so relative re-balancing does not change the effective LR.
        self.lang_loss_scales = dict(lang_loss_scales) if lang_loss_scales else None
        #: Optional dynamic gradient balancer (PCGrad/GradNorm) for the
        #: margin-DPO vs NLL-anchor conflict, see ``src/gradient_balancing.py``.
        self.gradient_balancer = gradient_balancer

    def _extract_langs(self, batch: Dict[str, Any]) -> Optional[List[str]]:
        """Pop the language column so downstream TRL code never sees it."""
        raw = batch.pop(LANG_COLUMN, None)
        if raw is None:
            return None
        return [str(x) for x in raw]

    # -- reference log-probs cache ------------------------------------------
    def _ref_logps_cache_target(self) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """``(cache file, metadata)`` for this trainer's train set.

        The metadata (and therefore the file name) is computed from the dataset
        *before* TRL adds its two ``reference_*_logps`` columns, because
        ``Dataset.add_column`` changes ``_fingerprint``; computing it afterwards
        would produce a key that never matches on the next run.
        """
        if not self.ref_logps_cache_dir or not self.precompute_ref_log_probs:
            return None, None
        if not isinstance(self.train_dataset, Dataset):
            return None, None
        data_id = self.ref_logps_cache_data_id or dataset_fingerprint(self.train_dataset)
        if not data_id:
            print("  [ref-logps-cache] no data id available; caching disabled")
            return None, None
        meta = self._ref_logps_cache_meta(data_id)
        return ref_logps_cache_path(self.ref_logps_cache_dir, meta), meta

    def _ref_logps_cache_meta(self, data_id: str) -> Dict[str, Any]:
        tokenizer = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        return ref_logps_cache_meta(
            data_id=data_id,
            n_examples=len(self.train_dataset),
            model_id=base_model_id(self.model),
            tokenizer_id=getattr(tokenizer, "name_or_path", "") or "unknown",
            max_length=int(getattr(self.args, "max_length", 0) or 0),
            max_prompt_length=int(getattr(self.args, "max_prompt_length", 0) or 0),
            max_target_length=int(getattr(self.args, "max_target_length", 0) or 0),
            trl_version=trl_version(),
        )

    def get_train_dataloader(self):
        """``DPOTrainer.get_train_dataloader`` plus a disk cache for ref log-probs.

        TRL computes the reference log-probs lazily here and guards them with an
        in-memory flag only (``_precomputed_train_ref_log_probs``), so every new
        process pays the full pass again: 2163 examples at ~4.2 it/s is **8 min
        24 s**, measured on this host. That is fatal for an experiment that is
        killed from outside every ~13 min (see ``scripts/run_ablation_point1.sh``)
        and then restarted with ``--resume``: without a cache every restart is
        almost entirely precompute.

        The values are a deterministic property of (frozen reference model,
        tokenization, dataset), so caching them cannot change the training maths;
        it only skips recomputing the same numbers. The cache key hashes all of
        those inputs, and ``load_ref_logps_cache`` refuses a file whose metadata
        or length does not match, so a stale or foreign cache falls back to
        recomputing rather than being trusted silently.
        """
        cache_path, meta = self._ref_logps_cache_target()
        if cache_path and not self._precomputed_train_ref_log_probs:
            cached = load_ref_logps_cache(
                cache_path, expected_meta=meta, expected_len=len(self.train_dataset)
            )
            if cached is not None:
                chosen, rejected = cached
                # Same order as TRL (chosen, then rejected) so the column order
                # -- and hence the collator's view of the dataset -- is identical.
                self.train_dataset = self.train_dataset.add_column(
                    name="reference_chosen_logps", column=chosen
                )
                self.train_dataset = self.train_dataset.add_column(
                    name="reference_rejected_logps", column=rejected
                )
                self._precomputed_train_ref_log_probs = True
                self._ref_logps_cache_used = True
                print(f"  [ref-logps-cache] hit {cache_path}; skipped reference precompute")

        loader = super().get_train_dataloader()

        # Populate the cache from whatever was computed (TRL may have set
        # _precomputed_train_ref_log_probs itself in the meantime). Never
        # overwrite a file we just read from.
        if (cache_path and not self._ref_logps_cache_used
                and self._precomputed_train_ref_log_probs):
            save_ref_logps_cache(
                cache_path,
                chosen=self.train_dataset["reference_chosen_logps"],
                rejected=self.train_dataset["reference_rejected_logps"],
                meta=meta,
            )
            print(f"  [ref-logps-cache] stored {cache_path}")
        return loader

    def _extract_margins(self, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Pop the margin column so downstream TRL code never sees an extra key."""
        raw = batch.pop(MARGIN_COLUMN, None)
        if raw is None:
            return None
        try:
            return torch.as_tensor([float(x) for x in raw], dtype=torch.float32)
        except (TypeError, ValueError):
            return None

    def get_batch_loss_metrics(
        self,
        model,
        batch: Dict[str, Union[List, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        """Faithful copy of TRL 0.11.0's implementation plus margin weighting.

        ``DPOTrainer.get_batch_loss_metrics`` returns the already-reduced scalar
        ``losses.mean()``, so the per-sample losses cannot be re-weighted after
        the fact; the body is reproduced here instead.
        """
        margins = self._extract_margins(batch)
        langs = self._extract_langs(batch)
        metrics = {}

        forward_output = self.concatenated_forward(model, batch)
        (
            policy_chosen_logps,
            policy_rejected_logps,
            policy_chosen_logits,
            policy_rejected_logits,
            policy_nll_loss,
        ) = forward_output[:5]
        if self.aux_loss_enabled:
            aux_loss = forward_output[5]

        if (
            "reference_chosen_logps" in batch
            and "reference_rejected_logps" in batch
            and (self.precompute_ref_log_probs or self.args.rpo_alpha is not None)
        ):
            reference_chosen_logps = batch["reference_chosen_logps"]
            reference_rejected_logps = batch["reference_rejected_logps"]
        else:
            with torch.no_grad():
                if self.ref_model is None:
                    with self.null_ref_context():
                        reference_chosen_logps, reference_rejected_logps = (
                            self.concatenated_forward(self.model, batch)[:2]
                        )
                else:
                    reference_chosen_logps, reference_rejected_logps = (
                        self.concatenated_forward(self.ref_model, batch)[:2]
                    )

        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            reference_chosen_logps,
            reference_rejected_logps,
        )
        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        # ---- per-language loss scaling (Task 2) ---------------------------
        # Applied to the per-sample losses before reduction so a high-resource
        # language cannot dominate the gradient. The scale mapping is
        # dataset-level (mean 1 over samples), so this re-balances languages
        # without changing the average loss magnitude.
        if langs is not None and self.lang_loss_scales is not None:
            lang_scale = torch.tensor(
                [self.lang_loss_scales.get(l, 1.0) for l in langs],
                dtype=losses.dtype, device=losses.device,
            )
            if lang_scale.numel() != losses.numel():
                raise ValueError(
                    f"lang batch size {lang_scale.numel()} != loss batch size "
                    f"{losses.numel()}"
                )
            losses = losses * lang_scale
            metrics["lang_scale/min"] = lang_scale.min().detach().cpu()
            metrics["lang_scale/max"] = lang_scale.max().detach().cpu()
            metrics["lang_scale/mean"] = lang_scale.mean().detach().cpu()

        # ---- verifiable-reward margin weighting ---------------------------
        if margins is not None and self.margin_weight_mode != "none":
            w = compute_weights(
                margins,
                mode=self.margin_weight_mode,
                w_min=self.margin_w_min,
                temperature=self.margin_temperature,
                device=losses.device,
                normalise_by=self.margin_normaliser,
                gamma=self.margin_gamma,
            )
            if w.numel() != losses.numel():
                # Batch/margin misalignment must never silently corrupt training.
                raise ValueError(
                    f"margin batch size {w.numel()} != loss batch size {losses.numel()}"
                )
            # A plain mean, not ``sum()/w.sum()``: re-dividing by this batch's own
            # weight sum would undo the dataset-level normalisation and put the
            # batch-size-1 degeneracy straight back.
            weighted = (losses * w).mean()
            metrics["margin_weight/max"] = w.max().detach().cpu()
            metrics["margin_weight/min"] = w.min().detach().cpu()
            metrics["margin_weight/mean"] = w.mean().detach().cpu()
        else:
            weighted = losses.mean()

        # Optional scale on the preference term (default 1.0 = no-op). With
        # ``dpo_alpha = 0`` and an active anchor the preference contrast is
        # dropped entirely and only the NLL on the chosen completion remains,
        # which is the supervised fine-tuning baseline the reviewers asked for.
        if self.dpo_alpha != 1.0:
            weighted = weighted * self.dpo_alpha
            metrics["dpo_alpha"] = self.dpo_alpha

        # NLL anchor: either the fixed-scalar TRL behaviour, or a dynamic
        # balancer that re-weights the two objectives per step (see
        # src/gradient_balancing.py). With no balancer this is exactly
        # `losses.mean() + alpha * nll`, matching TRL.
        if self.args.rpo_alpha is not None:
            nll_term = policy_nll_loss * self.args.rpo_alpha
            if self.gradient_balancer is not None:
                weighted = self.gradient_balancer.combine(weighted, nll_term)
                weights = getattr(self.gradient_balancer, "weights", None)
                if weights:
                    metrics["grad_balance/w_main"] = weights[0]
                    metrics["grad_balance/w_aux"] = weights[1]
            else:
                weighted = weighted + nll_term

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().cpu()
        metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().cpu()
        metrics[f"{prefix}rewards/accuracies"] = reward_accuracies.mean().cpu()
        metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().cpu()
        metrics[f"{prefix}logps/rejected"] = policy_rejected_logps.detach().mean().cpu()
        metrics[f"{prefix}logps/chosen"] = policy_chosen_logps.detach().mean().cpu()
        metrics[f"{prefix}logits/rejected"] = policy_rejected_logits.detach().mean().cpu()
        metrics[f"{prefix}logits/chosen"] = policy_chosen_logits.detach().mean().cpu()
        if self.args.rpo_alpha is not None:
            metrics[f"{prefix}nll_loss"] = policy_nll_loss.detach().mean().cpu()
        if margins is not None:
            metrics[f"{prefix}vr_margin/mean"] = margins.mean().cpu()

        if self.aux_loss_enabled:
            return (
                weighted + getattr(model.config, "router_aux_loss_coef", 0.0) * aux_loss,
                metrics,
            )
        return weighted, metrics
