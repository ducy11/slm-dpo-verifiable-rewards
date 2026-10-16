"""
Ablation evaluation for Point 1: margin-weighted DPO + NLL anchor.

Answers the one question the Point-1 claim depends on -- *which of the two
mechanisms, if either, changes behaviour?* -- by scoring four arms that differ
only in those two switches, all trained on the same Vietnamese VR pairs:

    Vanilla DPO   --margin-mode none   --rpo-alpha 0.0   (neither)
    Margin-only   --margin-mode linear --rpo-alpha 0.0   (weighting, no anchor)
    VR-DPO full   --margin-mode linear --rpo-alpha 1.0   (both)
    Base SLM      no adapter                              (untrained reference)

``full - margin_only`` isolates the NLL anchor; ``margin_only - vanilla``
isolates the margin weighting. Without both differences the headline number is
unattributable.

Reported per (arm, test split):

  extractive_em / extractive_f1
      Exact match and token-level F1 against the gold ``chosen`` span, over the
      *answerable* subset only. ``extractive_acc`` additionally carries the
      repo's historical criterion (substring or token overlap >= 0.3, keyword
      bigram/trigram overlap for Chinese) so these rows stay comparable with
      ``evaluation/results/all_baselines``.

  refusal_precision / recall / f1
      Treating "the model refused" as the positive prediction and
      ``is_impossible`` as the truth, over *both* subsets -- precision needs the
      answerable half, which is why the pre-existing
      ``evaluate_model_on_dataset`` (recall only) is not reused here. A model
      that refuses everything scores recall 1.0 / precision ~0.5, so this pair
      is what stops the refusal story being gamed.

  average_margin
      The arm's own outputs re-scored by ``GroundedRewardScorer`` -- the same
      context-grounded verifier that produced the training weights -- averaged
      over the split. ``average_margin_vs_rejected`` subtracts the score of the
      dataset's gold ``rejected`` answer, putting the model on the same [0,1]
      scale as the training margin.

  train_loss
      Final logged step loss and, when present, the aggregated ``train_loss``
      from the arm's ``trainer_state.json``; ``None`` for the untrained base.

Note on the old baseline: ``outputs/dpo_qwen2_5_0_5b/final`` is *not* the
matched control -- it was trained on ``data/preference/dpo_train.jsonl`` (plain
ViQuAD pairs), not on the VR set, so it differs in data as well as in loss. Pass
``--include-legacy-baseline`` to add it as a reference row only.

Usage:
    python -m evaluation.eval_ablation_point1
    python -m evaluation.eval_ablation_point1 --max-samples 20 --datasets ViQuAD
    python -m evaluation.eval_ablation_point1 --include-legacy-baseline
    python -m evaluation.eval_ablation_point1 --no-eval-cache   # force re-measure

Resumability: each (arm, dataset) row is written to
``evaluation/results/ablation_point1_cache/`` as soon as it is scored and reused
on the next run when its key (arm weights, dataset, ``--max-samples``) still
matches. Scoring four models on three full splits is ~80 min of GPU time, and
this host kills long processes without a traceback, so waiting until the end of
``main()`` to write anything would routinely lose the whole measurement.
"""
from __future__ import annotations

import os
import sys

if not hasattr(sys, "get_int_max_str_digits"):
    def _get_int_max_str_digits() -> int:
        return 4300
    sys.get_int_max_str_digits = _get_int_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_int_max_str_digits

import argparse
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.eval_all_baselines import (
    detect_refusal_text,
    generate_response,
    is_correct,
    is_correct_zh,
    is_refusal,
    token_f1,
)
from scripts.verify_stage1_artifacts import find_trainer_state, render_table
from src.evidence_extractor import build_evidence
from src.grounded_reward import GroundedRewardScorer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
RESULTS_PATH = os.path.join(REPO_ROOT, "evaluation/results/ablation_point1_results.json")
MAX_NEW_TOKENS = 64
MAX_PROMPT_LENGTH = 384

#: (name, adapter dir or None, arm key used for the run metadata lookup)
ARMS: List[Tuple[str, Optional[str], str]] = [
    ("Base SLM", None, "base"),
    ("Vanilla DPO (margin=none, alpha=0.0)",
     "checkpoints/ablation_vi_vanilla_dpo/final", "ablation_vi_vanilla_dpo"),
    ("Margin-only (margin=linear, alpha=0.0)",
     "checkpoints/ablation_vi_margin_only/final", "ablation_vi_margin_only"),
    ("VR-DPO full (margin=linear, alpha=1.0)",
     "outputs/vr_dpo_vi_margin_anchor/final", "vr_dpo_vi_margin_anchor"),
]

LEGACY_ARM = ("DPO Vi-Only (legacy, non-VR data)",
              "outputs/dpo_qwen2_5_0_5b/final", "dpo_qwen2_5_0_5b")

#: (display name, path, language, refusal text)
DATASETS: List[Tuple[str, str, str, Optional[str]]] = [
    ("ViQuAD", "data/preference/dpo_test.jsonl", "vi", "không có thông tin"),
    ("SQuAD", "data/preference/squad_dpo_test.jsonl", "en", "no information available"),
    ("DuReader", "data/preference/zh_dpo_test.jsonl", "zh", "没有相关信息"),
]


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


#: One JSON per (arm, dataset) pair, written as soon as that pair is scored.
#: Scoring all four models on all three splits is ~80 min of GPU time, and this
#: host kills long processes without a traceback (see run_ablation_point1.sh), so
#: an all-or-nothing run at the end of main() would routinely lose everything.
#: Rows are reused only when their key still matches; anything else is recomputed.
EVAL_CACHE_DIR = os.path.join(REPO_ROOT, "evaluation/results/ablation_point1_cache")


def arm_fingerprint(adapter_dir: Optional[str]) -> str:
    """Cheap identity of the weights a row was produced with.

    Size plus mtime of the adapter file: retraining an arm changes both, so a row
    from a previous arm cannot be reused. A content hash would be stronger but
    adds nothing, because the file is written once, at the end of a run.
    """
    if adapter_dir is None:
        return "base"
    base = resolve(adapter_dir)
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        path = os.path.join(base, name)
        try:
            stat = os.stat(path)
        except OSError:
            continue
        return f"{name}:{stat.st_size}:{stat.st_mtime_ns}"
    return "missing"


def eval_cache_key(
    arm_key: str, fingerprint: str, dataset: str, max_samples: Optional[int],
) -> Dict[str, Any]:
    """Everything a cached row depends on.

    ``max_samples`` is in the key because a truncated run must never be mistaken
    for a full-split result, which would silently understate or overstate a row.
    """
    return {
        "arm_key": arm_key,
        "arm_fingerprint": fingerprint,
        "dataset": dataset,
        "max_samples": int(max_samples or 0),
    }


def cache_row_path(cache_dir: str, arm_key: str, dataset: str) -> str:
    return os.path.join(cache_dir, f"{arm_key}__{dataset}.json")


def load_cached_row(path: str, key: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A previously scored row, or ``None`` when it is missing or stale."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:  # noqa: BLE001 - a bad cache must not stop the eval
        print(f"       [eval-cache] ignoring unreadable {os.path.basename(path)}: {exc}")
        return None
    if payload.get("key") != key:
        print(f"       [eval-cache] stale {os.path.basename(path)}; recomputing")
        return None
    row = payload.get("row")
    return row if isinstance(row, dict) else None


def save_cached_row(path: str, key: Dict[str, Any], row: Dict[str, Any]) -> None:
    """Atomically store one scored row, so a kill cannot leave a half file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"key": key, "row": row}, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation for the strict exact-match column."""
    import re
    import string
    text = str(text or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_split(path: str) -> List[Dict[str, Any]]:
    """Whole records -- context/question/rejected are needed for VR re-scoring."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_run_metadata(adapter_dir: Optional[str]) -> Dict[str, Any]:
    """margin_mode / rpo_alpha / final loss, read from the arm's own artifacts.

    Taken from disk rather than from a hard-coded table so the reported switches
    cannot drift from what the checkpoint was actually trained with -- the exact
    failure mode that once produced a "VR-DPO" run which was really plain DPO.
    """
    meta: Dict[str, Any] = {
        "margin_mode": None, "rpo_alpha": None, "margin_normaliser": None,
        "n_train": None, "train_data": None, "train_loss_last": None,
        "train_loss_aggregated": None, "global_step": None,
        "variant_path": None, "state_path": None,
    }
    if not adapter_dir:
        return meta
    adapter_abs = resolve(adapter_dir)
    run_dir = os.path.dirname(adapter_abs)

    variant_path = os.path.join(run_dir, "variant.json")
    if os.path.isfile(variant_path):
        with open(variant_path, "r", encoding="utf-8") as f:
            variant = json.load(f)
        meta.update({
            "margin_mode": variant.get("margin_mode"),
            "rpo_alpha": variant.get("rpo_alpha"),
            "margin_normaliser": variant.get("margin_normaliser"),
            "n_train": variant.get("n_train"),
            "train_data": variant.get("train_data"),
            "variant_path": os.path.relpath(variant_path, REPO_ROOT),
        })

    state_path = find_trainer_state(run_dir, adapter_abs)
    if state_path:
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            meta["state_error"] = str(exc)
            return meta
        history = [e for e in (state.get("log_history") or []) if isinstance(e, dict)]
        logged = [_as_float(e["loss"]) for e in history if "loss" in e]
        aggregated = [_as_float(e["train_loss"]) for e in history if "train_loss" in e]
        meta["train_loss_last"] = logged[-1] if logged else None
        meta["train_loss_aggregated"] = aggregated[-1] if aggregated else None
        meta["global_step"] = state.get("global_step")
        meta["state_path"] = os.path.relpath(state_path, REPO_ROOT)
    return meta


def score_with_verifier(
    rows: Sequence[Dict[str, Any]], responses: Sequence[str],
    scorer: GroundedRewardScorer, lang: str,
) -> Dict[str, Optional[float]]:
    """Re-score the arm's own outputs with the project's grounded verifier.

    ``average_margin_vs_rejected`` puts the model on the same [0,1] scale as the
    training-time reward margin by subtracting the score of the dataset's gold
    ``rejected`` answer, scored against the *same* evidence record.
    """
    totals: List[float] = []
    margins: List[float] = []
    for row, response in zip(rows, responses):
        evidence = build_evidence(
            row.get("context", ""), row.get("question", ""), row.get("chosen", ""),
            bool(row.get("is_impossible")), lang=lang,
        )
        model_score = scorer.score(response, evidence)["total"]
        rejected_score = scorer.score(str(row.get("rejected", "")), evidence)["total"]
        totals.append(model_score)
        margins.append(model_score - rejected_score)
    if not totals:
        return {"average_margin": None, "average_margin_vs_rejected": None}
    return {
        "average_margin": round(sum(totals) / len(totals), 4),
        "average_margin_vs_rejected": round(sum(margins) / len(margins), 4),
    }


def extractive_metrics(
    rows: Sequence[Dict[str, Any]], responses: Sequence[str], is_chinese: bool,
) -> Dict[str, Optional[float]]:
    """Exact match / repo-criterion accuracy / token F1 over the answerable half."""
    if not rows:
        return {"extractive_em": None, "extractive_acc": None, "extractive_f1": None}
    correct_fn = is_correct_zh if is_chinese else is_correct
    exact = repo_acc = 0
    f1_values: List[float] = []
    for row, response in zip(rows, responses):
        gold = str(row.get("chosen", ""))
        exact += int(normalize_answer(response) == normalize_answer(gold))
        repo_acc += int(correct_fn(response, gold))
        f1_values.append(token_f1(response, gold))
    n = len(rows)
    return {
        "extractive_em": round(exact / n, 4),
        "extractive_acc": round(repo_acc / n, 4),
        "extractive_f1": round(sum(f1_values) / n, 4),
    }


def extractive_metrics_multilingual(
    rows: Sequence[Dict[str, Any]], responses: Sequence[str], lang: str,
) -> Dict[str, Optional[float]]:
    """EM / F1 with the **language-aware** tokenizer instead of whitespace.

    ``extractive_metrics`` above scores with ``is_correct`` / ``token_f1``, whose
    ``\\w+`` tokenizer collapses a run of Han characters into one token -- the
    reason Chinese F1 sits at ~0.06. This variant delegates to
    ``evaluation.multilingual_metrics`` (Jieba/per-character for ``zh``, word
    segmentation with accent folding for ``vi``) so the Chinese extraction
    figures are a measurement rather than a tokenizer artefact.

    ``extractive_acc`` is kept from the legacy criterion on purpose: it is the
    lenient overlap series the paper's other tables use, and mixing the two
    would break comparability. ``extractive_rouge_l`` is the LCS-based F-measure
    over the same tokens, added because strict EM under-reports span recovery for
    a scriptio continua language.
    """
    from evaluation.multilingual_metrics import evaluate_predictions

    if not rows:
        return {"extractive_em": None, "extractive_acc": None,
                "extractive_f1": None, "extractive_rouge_l": None,
                "extractive_rouge_l_char": None}
    correct_fn = is_correct_zh if lang == "zh" else is_correct
    lenient = sum(
        int(correct_fn(response, str(row.get("chosen", ""))))
        for row, response in zip(rows, responses)
    )
    scored = evaluate_predictions(
        [str(r) for r in responses],
        [[str(row.get("chosen", ""))] for row in rows],
        lang=lang,
    )
    return {
        "extractive_em": scored["EM"],
        "extractive_acc": round(lenient / len(rows), 4),
        "extractive_f1": scored["F1"],
        "extractive_rouge_l": scored["ROUGE_L"],
        "extractive_rouge_l_char": scored["ROUGE_L_char"],
        "extractive_tokenizer": scored["tokenizer"],
    }


def refusal_confusion(
    rows: Sequence[Dict[str, Any]], responses: Sequence[str],
    refusal_texts: Sequence[str],
) -> Dict[str, Any]:
    """Refusal as a binary classifier over BOTH halves of the split.

    Positive prediction = the model emitted a refusal string; truth =
    ``is_impossible``. Precision requires the answerable rows, which is exactly
    what a recall-only refusal metric omits -- without them a model that refuses
    everything would look perfect.
    """
    tp = fp = fn = tn = 0
    for row, response in zip(rows, responses):
        refused = is_refusal(response, refusal_texts)
        truth = bool(row.get("is_impossible"))
        if refused and truth:
            tp += 1
        elif refused and not truth:
            fp += 1
        elif not refused and truth:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "refusal_precision": round(precision, 4),
        "refusal_recall": round(recall, 4),
        "refusal_f1": round(f1, 4),
        "refusal_tp": tp, "refusal_fp": fp, "refusal_fn": fn, "refusal_tn": tn,
    }


def evaluate_arm(
    model, tokenizer, rows: Sequence[Dict[str, Any]], lang: str,
    refusal_texts: Sequence[str], scorer: GroundedRewardScorer,
    max_samples: Optional[int], is_chinese: bool, desc: str,
    metric_backend: str = "legacy",
) -> Dict[str, Any]:
    """Extractive + refusal metrics for one arm on one split.

    ``metric_backend`` selects the extraction scorer: ``"legacy"`` (whitespace /
    keyword overlap, the series every existing table uses) or
    ``"multilingual"`` (language-aware tokenizer, required for Chinese).
    """
    answerable = [r for r in rows if not r.get("is_impossible")]
    impossible = [r for r in rows if r.get("is_impossible")]
    if max_samples:
        answerable, impossible = answerable[:max_samples], impossible[:max_samples]
    ordered = answerable + impossible
    if not ordered:
        return {"error": "no rows to evaluate"}

    responses = [
        generate_response(model, tokenizer, r["prompt"])
        for r in tqdm(ordered, desc=f"  {desc}", leave=False)
    ]

    result: Dict[str, Any] = {
        "n_answerable": len(answerable), "n_impossible": len(impossible),
        "metric_backend": metric_backend,
    }
    if metric_backend == "multilingual":
        result.update(extractive_metrics_multilingual(
            answerable, responses[:len(answerable)], lang))
    else:
        result.update(extractive_metrics(
            answerable, responses[:len(answerable)], is_chinese))
    result.update(refusal_confusion(ordered, responses, refusal_texts))
    result.update(score_with_verifier(ordered, responses, scorer, lang))
    return result


def load_arm(adapter_dir: Optional[str]):
    """Base model plus the arm's LoRA merged in -- the same loading path as
    ``evaluation/eval_all_baselines.py``, so rows stay comparable."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resolve(adapter_dir))
        model = model.merge_and_unload()
    return model.to("cuda").eval(), tokenizer


def arm_exists(adapter_dir: Optional[str]) -> bool:
    if adapter_dir is None:
        return True
    return os.path.isfile(os.path.join(resolve(adapter_dir), "adapter_config.json"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Point-1 ablation: margin weighting vs NLL anchor, separated.")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="cap per subset (0 = full test split)")
    ap.add_argument("--datasets", nargs="+", default=[d[0] for d in DATASETS],
                    choices=[d[0] for d in DATASETS],
                    help="which test splits to score")
    ap.add_argument("--include-legacy-baseline", action="store_true",
                    help="also score outputs/dpo_qwen2_5_0_5b/final as a reference "
                         "row; it was trained on non-VR data so it is NOT the "
                         "matched control")
    ap.add_argument("--output", default=RESULTS_PATH)
    ap.add_argument("--no-eval-cache", action="store_true",
                    help="recompute every (arm, dataset) row instead of reusing "
                         f"{os.path.relpath(EVAL_CACHE_DIR, REPO_ROOT)}; use it to "
                         "force a clean re-measurement")
    args = ap.parse_args()

    arms = list(ARMS) + ([LEGACY_ARM] if args.include_legacy_baseline else [])
    datasets = [d for d in DATASETS if d[0] in set(args.datasets)]
    scorer = GroundedRewardScorer()

    print("=" * 78)
    print("POINT-1 ABLATION: margin weighting vs NLL anchor")
    print("=" * 78)
    print(f"base model : {BASE_MODEL}")
    print(f"datasets   : {', '.join(d[0] for d in datasets)}")
    print(f"max samples: {args.max_samples or 'all'}")
    print()

    splits: Dict[str, List[Dict[str, Any]]] = {}
    for name, path, _lang, _refusal in datasets:
        rows = load_split(resolve(path))
        splits[name] = rows
        n_imp = sum(1 for r in rows if r.get("is_impossible"))
        print(f"[data] {name:9} n={len(rows):4}  impossible={n_imp:4}  "
              f"answerable={len(rows) - n_imp:4}")
    print()

    rows_out: List[Dict[str, Any]] = []
    arm_meta: List[Dict[str, Any]] = []
    evaluated = 0
    reused = 0
    cache_dir = None if args.no_eval_cache else EVAL_CACHE_DIR
    refusal_by_dataset = {name: refusal for name, _p, _l, refusal in datasets}
    for arm_name, adapter_dir, arm_key in arms:
        if not arm_exists(adapter_dir):
            print(f"[SKIP] {arm_name}: no adapter under {adapter_dir} "
                  f"(training not finished?)")
            continue
        meta = read_run_metadata(adapter_dir)
        meta.update({"arm": arm_name, "arm_key": arm_key, "adapter_path": adapter_dir})
        arm_meta.append(meta)
        print(f"[arm ] {arm_name}")
        print(f"       margin_mode={meta['margin_mode']} rpo_alpha={meta['rpo_alpha']} "
              f"normaliser={meta['margin_normaliser']} steps={meta['global_step']} "
              f"loss_last={meta['train_loss_last']}")

        # Resolve what can be reused before touching the GPU: an arm whose every
        # dataset is already scored does not need to be loaded at all.
        fingerprint = arm_fingerprint(adapter_dir)
        pending: List[Tuple[str, str, Dict[str, Any]]] = []
        for ds_name, _path, lang, _refusal in datasets:
            key = eval_cache_key(arm_key, fingerprint, ds_name, args.max_samples)
            row = (
                load_cached_row(cache_row_path(cache_dir, arm_key, ds_name), key)
                if cache_dir else None
            )
            if row is None:
                pending.append((ds_name, lang, key))
            else:
                rows_out.append(row)
                reused += 1
                print(f"       [eval-cache] reusing {ds_name} "
                      f"(n={row.get('n_answerable', 0)}+{row.get('n_impossible', 0)})")
        if not pending:
            print("       [eval-cache] all datasets reused; model not loaded")
            print()
            continue

        try:
            model, tokenizer = load_arm(adapter_dir)
        except Exception as exc:  # noqa: BLE001 - report the arm and keep going
            print(f"       [ERROR] cannot load adapter: {type(exc).__name__}: {exc}")
            continue
        for ds_name, lang, key in pending:
            rows = splits[ds_name]
            impossible = [r for r in rows if r.get("is_impossible")]
            refusal_text = refusal_by_dataset.get(ds_name)
            refusal_texts = (
                [refusal_text] if refusal_text else detect_refusal_text(
                    [{"chosen": r.get("chosen", "")} for r in impossible])
            )
            started = time.time()
            metrics = evaluate_arm(
                model, tokenizer, rows, lang, refusal_texts, scorer,
                args.max_samples or None, is_chinese=(lang == "zh"),
                desc=f"{arm_key}/{ds_name}",
            )
            elapsed = time.time() - started
            n_scored = metrics.get("n_answerable", 0) + metrics.get("n_impossible", 0)
            row = {
                "model": arm_name, "arm_key": arm_key, "dataset": ds_name,
                "lang": lang, "margin_mode": meta["margin_mode"],
                "rpo_alpha": meta["rpo_alpha"],
                "margin_normaliser": meta["margin_normaliser"],
                "train_loss": meta["train_loss_last"],
                "train_loss_aggregated": meta["train_loss_aggregated"],
                "global_step": meta["global_step"],
                "n_train": meta["n_train"],
                "eval_seconds": round(elapsed, 1),
                "ms_per_sample": round(elapsed * 1000 / n_scored, 1) if n_scored else None,
                **metrics,
            }
            rows_out.append(row)
            evaluated += 1
            if cache_dir:
                save_cached_row(cache_row_path(cache_dir, arm_key, ds_name), key, row)
        del model
        torch.cuda.empty_cache()
        print()

    write_report(args.output, rows_out, arm_meta, args, splits)
    print(f"Evaluated {evaluated} (arm, dataset) pair(s) "
          f"({reused} reused from cache) -> {os.path.relpath(args.output, REPO_ROOT)}")
    return 0 if rows_out else 1


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


HEADERS = ["Model", "Dataset", "margin", "alpha", "EM", "ExtAcc", "ExtF1",
           "RefP", "RefR", "RefF1", "AvgMargin", "AvgM-vs-Rej", "Loss"]


def write_report(path: str, rows_out: List[Dict[str, Any]],
                 arm_meta: List[Dict[str, Any]], args, splits) -> None:
    """Persist the JSON plus print the table that goes straight into the report."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    report = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "base_model": BASE_MODEL,
            "max_samples": args.max_samples or None,
            "datasets": {name: len(rows) for name, rows in splits.items()},
            "arms": arm_meta,
            "metric_definitions": {
                "extractive_em": "strict normalised exact match vs gold chosen; "
                                 "answerable subset only",
                "extractive_acc": "repo criterion: substring or token overlap >= 0.3 "
                                  "(zh: keyword n-gram overlap >= 0.3) -- comparable "
                                  "with evaluation/results/all_baselines",
                "extractive_f1": "mean token-level F1 vs gold chosen; answerable only",
                "refusal_precision": "TP/(TP+FP); positive prediction = model refused, "
                                     "truth = is_impossible",
                "refusal_recall": "TP/(TP+FN), same convention",
                "refusal_f1": "harmonic mean of refusal precision and recall",
                "average_margin": "mean GroundedRewardScorer total for the model's own "
                                  "output -- the same context-grounded verifier that "
                                  "produced the training weights",
                "average_margin_vs_rejected": "average_margin minus the score of the "
                                              "gold rejected answer under the same "
                                              "evidence record",
                "train_loss": "last logged training loss from trainer_state.json",
            },
        },
        "rows": rows_out,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    table = [[
        r["model"][:40], r["dataset"], str(r["margin_mode"]), str(r["rpo_alpha"]),
        fmt(r["extractive_em"]), fmt(r["extractive_acc"]), fmt(r["extractive_f1"]),
        fmt(r["refusal_precision"]), fmt(r["refusal_recall"]), fmt(r["refusal_f1"]),
        fmt(r["average_margin"]), fmt(r["average_margin_vs_rejected"]),
        fmt(r["train_loss"]),
    ] for r in rows_out]
    print(render_table(HEADERS, table))


if __name__ == "__main__":
    sys.exit(main())
