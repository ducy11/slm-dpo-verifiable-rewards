"""End-to-end evaluation of the two-axis router (Novelty 3).

What this replaces: ``eval_all_baselines.py`` scores the "LoRA-MoE" row by
hand-loading the single-language expert that matches the dataset being scored
(``expert_vi`` for ViQuAD, ...), so the trained router is never exercised and
the combined row is numerically identical to a frozen per-language DPO expert.

What this script actually runs:

1. Load the routing config (``configs/moe_config.json``: three VR-DPO experts
   vi/en/zh + the learned ``abstention_router.pt``).
2. Input text goes through both router heads on the real pooled base-model
   hidden states (``MoEEngine``):
     head 1: language prediction p(vi/en/zh);
     head 2: abstention probability p(abstain) compared with ``tau``.
3. Branch 3 (abstention) is deterministic: it returns the canonical refusal
   template of the router's top language choice (see config ``abstention``);
   there is no fourth LoRA adapter.
4. Generation is batched per assigned expert; results are cached per split so a
   killed run resumes, which matters because this host terminates long
   processes without a traceback.

Outputs
-------
evaluation/results/moe_end2end_eval.json
    per-split + pooled accuracy / AUROC / precision / recall / F1 / Brier /
    ECE at the configured threshold, plus extraction & refusal accuracy.
evaluation/results/confusion_matrix_router.csv
    4x4 matrix over the branches (vi, en, zh, abstain).

Usage:
    python -m evaluation.eval_moe_pipeline
    python -m evaluation.eval_moe_pipeline --split ViQuAD      # single split
    python -m evaluation.eval_moe_pipeline --tau 0.6 --no-cache
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.eval_all_baselines import is_correct, is_correct_zh, is_refusal
from evaluation.metrics import brier_score, expected_calibration_error
from scripts.train_abstention_router import auroc
from src.moe_inference import MoEEngine, load_expert_paths
from src.moe_router import DEFAULT_TAU, load_router

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Canonical routing config.  It lives under ``configs/`` (version-controlled)
#: so that a fresh clone can reproduce Table 3 without first regenerating a
#: training run; the legacy location inside ``outputs/`` is still accepted as a
#: fallback for runs produced by ``scripts/train_lora_moe.py``.  ``outputs/``
#: itself is git-ignored, which is why the committed copy was moved out of it.
_CONFIG_CANDIDATES = (
    os.path.join(REPO_ROOT, "configs/moe_config.json"),
    os.path.join(REPO_ROOT, "outputs/dpo_lora_moe_qwen2_5_0_5b/moe_config.json"),
)


def _default_config() -> str:
    """First existing config, preferring the committed ``configs/`` copy."""
    for path in _CONFIG_CANDIDATES:
        if os.path.exists(path):
            return path
    return _CONFIG_CANDIDATES[0]


DEFAULT_CONFIG = _default_config()
RESULTS_PATH = os.path.join(REPO_ROOT, "evaluation/results/moe_end2end_eval.json")
CONFUSION_PATH = os.path.join(REPO_ROOT, "evaluation/results/confusion_matrix_router.csv")
CACHE_DIR = os.path.join(REPO_ROOT, "evaluation/results/moe_pipeline_cache")

#: (split name, test file, ground-truth language). Language is the source
#: dataset's language -- the test splits are monolingual, so this is ground
#: truth and not a heuristic (the router itself never sees it).
SPLITS: List[Tuple[str, str, str]] = [
    ("ViQuAD", "data/preference/dpo_test.jsonl", "vi"),
    ("SQuAD", "data/preference/squad_dpo_test.jsonl", "en"),
    ("DuReader", "data/preference/zh_dpo_test.jsonl", "zh"),
]

CANONICAL_REFUSAL = {
    "vi": "không có thông tin",
    "en": "no information available",
    "zh": "没有相关信息",
}


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def prf(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
    precision = tp / max(tp + fp, 1e-9)
    recall = tp / max(tp + fn, 1e-9)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return round(precision, 6), round(recall, 6), round(f1, 6)


CACHE_SCHEMA = "v2"  # bump when cached record fields change (e.g. p_language)


def config_key(cfg: Dict[str, Any], tau: float) -> str:
    blob = json.dumps(
        {k: cfg.get(k) for k in ("base_model", "experts", "router_path")},
        sort_keys=True,
    )
    return hashlib.sha1(f"{CACHE_SCHEMA}|{blob}|tau={tau}".encode()).hexdigest()[:12]
def run_split(
    engine: MoEEngine, name: str, lang: str, rows: Sequence[Dict[str, Any]],
    tau: float, use_cache: bool,
) -> Dict[str, Any]:
    """Route + generate one split; metrics are computed by the caller.

    Results are cached per split (JSON) so a killed run resumes without redoing
    the GPU forwards. The cache key includes the engine config and ``tau``, so
    changing either invalidates it.
    """
    cache_path = os.path.join(CACHE_DIR, f"{name}.json")
    key = config_key({"base_model": engine.tokenizer.name_or_path}, tau)
    cached = None
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("key") == key and cached.get("n") == len(rows):
            print(f"  [{name}] reusing cached routing ({len(cached['records'])} records)")
            records = cached["records"]
        else:
            cached = None
    if cached is None:
        prompts = [r["prompt"] for r in rows]
        print(f"  [{name}] routing + generating {len(prompts)} prompts (tau={tau}) ...")
        # batch_size=2: each generate step materialises logits over the
        # 151,936-token vocab, and batch 4 OOM'd the 12 GiB card after the
        # routing pass (measured). Abstention-routed prompts are not generated
        # at all (template mode), so only the language groups pay this cost.
        generated = engine.generate(prompts, tau=tau, batch_size=2)
        records = [dict(g) for g in generated]
        if use_cache:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"key": key, "n": len(rows), "tau": tau, "records": records},
                          f, ensure_ascii=False)
    # Decorate with labels.
    out: List[Dict[str, Any]] = []
    for r, rec in zip(rows, records):
        rec["is_impossible"] = bool(r.get("is_impossible"))
        rec["gold_lang"] = lang
        rec["chosen"] = r.get("chosen", "")
        out.append(rec)
    return {"split": name, "lang": lang, "records": out}


def evaluate_split(meta: Dict[str, Any], tau: float) -> Dict[str, Any]:
    lang = meta["lang"]
    records = meta["records"]
    n = len(records)
    lang_rank = {"vi": 0, "en": 1, "zh": 2}

    # head 1: language
    lang_correct = sum(
        1 for r in records
        if max(enumerate(r["p_language"]), key=lambda x: x[1])[0] == lang_rank[lang]
    )
    lang_acc = lang_correct / max(n, 1)

    # head 2: abstention vs threshold
    p_abst = [float(r["p_abstain"]) for r in records]
    y_imp = [1 if r["is_impossible"] else 0 for r in records]
    auc = auroc(p_abst, y_imp)
    pred = [1 if p > tau else 0 for p in p_abst]
    tp = sum(1 for p, y in zip(pred, y_imp) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(pred, y_imp) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(pred, y_imp) if p == 0 and y == 1)
    abstain_rate = sum(pred) / max(n, 1)
    precision, recall, f1 = prf(tp, fp, fn)

    # end-to-end branch accuracy (4-way branch)
    branches = ["vi", "en", "zh"]
    branch_correct = 0
    for i, r in enumerate(records):
        true_b = "abstain" if r["is_impossible"] else r["gold_lang"]
        pred_b = "abstain" if pred[i] else branches[
            max(enumerate(r["p_language"]), key=lambda x: x[1])[0]]
        branch_correct += int(true_b == pred_b)
    branch_acc = branch_correct / max(n, 1)

    # extraction / refusal behaviour implied by routing
    n_ans = sum(1 for r in records if not r["is_impossible"])
    n_imp = n - n_ans
    ext_correct = 0
    ref_correct = 0
    for r in records:
        resp = r["response"]
        if r["is_impossible"]:
            ref_correct += int(is_refusal(resp, [CANONICAL_REFUSAL[lang]])
                               or resp.strip() == "")
        elif lang == "zh":
            ext_correct += int(is_correct_zh(resp, r["chosen"]))
        else:
            ext_correct += int(is_correct(resp, r["chosen"]))

    return {
        "split": meta["split"], "lang": lang, "n": n,
        "language_accuracy": round(lang_acc, 6),
        "abstain_rate_at_tau": round(abstain_rate, 6),
        "abstain_auroc": round(auc, 6),
        "abstain_precision": precision, "abstain_recall": recall,
        "abstain_f1": f1,
        "brier": brier_score(p_abst, y_imp),
        "ece": expected_calibration_error(p_abst, y_imp),
        "branch_accuracy": round(branch_acc, 6),
        "extraction_acc": round(ext_correct / max(n_ans, 1), 6) if n_ans else None,
        "refusal_acc": round(ref_correct / max(n_imp, 1), 6) if n_imp else None,
        "n_answerable": n_ans, "n_impossible": n_imp,
    }

def pooled_abstention(
    all_records: Iterable[Dict[str, Any]], tau: float,
) -> Tuple[float, float, float, float]:
    """Pooled abstention-head metrics over the whole test set."""
    p_abst: List[float] = []
    y_imp: List[int] = []
    for r in all_records:
        p_abst.append(float(r["p_abstain"]))
        y_imp.append(1 if r["is_impossible"] else 0)
    pred = [1 if p > tau else 0 for p in p_abst]
    tp = sum(1 for p, y in zip(pred, y_imp) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(pred, y_imp) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(pred, y_imp) if p == 0 and y == 1)
    precision, recall, f1 = prf(tp, fp, fn)
    return round(auroc(p_abst, y_imp), 6), precision, recall, f1


def confusion_matrix(records: Sequence[Dict[str, Any]], tau: float) -> List[List[int]]:
    """4x4 counts: rows = ground truth branch, cols = predicted branch."""
    branches = ["vi", "en", "zh", "abstain"]
    idx = {b: i for i, b in enumerate(branches)}
    matrix = [[0] * 4 for _ in range(4)]
    for r in records:
        true_b = "abstain" if r["is_impossible"] else r["gold_lang"]
        if r["p_abstain"] > tau:
            pred_b = "abstain"
        else:
            pred_b = ["vi", "en", "zh"][
                max(enumerate(r["p_language"]), key=lambda x: x[1])[0]]
        matrix[idx[true_b]][idx[pred_b]] += 1
    return matrix

def main() -> int:
    ap = argparse.ArgumentParser(description="Two-axis router end-to-end evaluation")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--tau", type=float, default=None,
                    help="abstention threshold (default: config refusal_threshold, "
                         "else the router's calibrated tau)")
    ap.add_argument("--split", default=None, choices=[s[0] for s in SPLITS])
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg_tau = cfg.get("refusal_threshold")
    # tau resolution: --tau > config refusal_threshold > router's calibrated tau.
    # ``refusal_threshold: null`` in the config means "use the calibrated value",
    # which the router checkpoint stores (Task 4).
    if args.tau is not None:
        tau = float(args.tau)
    elif cfg_tau is not None:
        tau = float(cfg_tau)
    else:
        _, _router_meta = load_router(cfg["router_path"], device="cpu")
        _cal = _router_meta.get("tau")
        tau = float(_cal) if _cal is not None else DEFAULT_TAU
        print(f"  [tau] using router's calibrated threshold {tau}")

    abst_mode = (cfg.get("abstention") or {}).get("mode", "fallback")
    print(f"config        : {args.config}")
    print(f"router        : {cfg['router_path']}")
    print(f"experts       : {cfg['experts']}")
    print(f"tau           : {tau}  (abstention mode: {abst_mode})")

    engine = MoEEngine(
        base_model_name=cfg["base_model"],
        expert_paths=load_expert_paths(args.config),
        router_path=cfg["router_path"],
        abstention_mode=abst_mode,
        refusal_text=(cfg.get("abstention") or {}).get("refusal_text"),
    )
    print(f"loaded adapters: {engine.loaded}")

    selected = [s for s in SPLITS if args.split is None or s[0] == args.split]
    per_split: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    for name, path, lang in selected:
        rows = load_rows(os.path.join(REPO_ROOT, path))
        meta = run_split(engine, name, lang, rows, tau, use_cache=not args.no_cache)
        report = evaluate_split(meta, tau)
        per_split.append(report)
        all_records.extend(meta["records"])
        print(f"  [{name}] lang_acc={report['language_accuracy']:.4f} "
              f"auroc={report['abstain_auroc']:.4f} "
              f"P/R/F1={report['abstain_precision']:.3f}/"
              f"{report['abstain_recall']:.3f}/{report['abstain_f1']:.3f} "
              f"brier={report['brier']:.4f} ece={report['ece']:.4f}")

    pooled_auc, prec, rec, f1 = pooled_abstention(all_records, tau)
    matrix = confusion_matrix(all_records, tau)
    p_abst_all = [float(r["p_abstain"]) for r in all_records]
    y_imp_all = [1 if r["is_impossible"] else 0 for r in all_records]
    overall = {
        "n": len(all_records),
        "tau": tau,
        "abstention_mode": abst_mode,
        # Repository-relative on purpose: an absolute path here would embed the
        # build machine's checkout directory (username included) in a committed
        # result file.
        "config": os.path.relpath(args.config, REPO_ROOT),
        "router_path": cfg["router_path"],
        "abstain_auroc": pooled_auc,
        "abstain_precision": prec, "abstain_recall": rec, "abstain_f1": f1,
        "brier": brier_score(p_abst_all, y_imp_all),
        "ece": expected_calibration_error(p_abst_all, y_imp_all),
        "language_accuracy": round(
            sum(s["language_accuracy"] * s["n"] for s in per_split) / len(all_records), 6),
        "branch_accuracy": round(
            sum(s["branch_accuracy"] * s["n"] for s in per_split) / len(all_records), 6),
        "confusion_matrix": matrix,
        "per_split": per_split,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(overall, fh, ensure_ascii=False, indent=2)

    branches = ["vi", "en", "zh", "abstain"]
    with open(CONFUSION_PATH, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\predicted"] + branches)
        for b, row in zip(branches, matrix):
            w.writerow([b] + row)
        total = sum(sum(r) for r in matrix)
        acc = sum(matrix[i][i] for i in range(4)) / max(total, 1)
        w.writerow(["accuracy", round(acc, 6)])

    print()
    print(f"=== pooled abstention @ tau={tau:.3f} ===")
    print(f"  AUROC={pooled_auc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")
    print(f"  language_acc={overall['language_accuracy']:.4f}  "
          f"branch_acc={overall['branch_accuracy']:.4f}")
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {CONFUSION_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

