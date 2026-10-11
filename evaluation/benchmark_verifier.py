"""Benchmark the self-contained verifier (GroundedRewardScorer + evidence).

Novelty 2 is a deterministic, context-only reward: ``build_evidence`` mines
aliases/facts from the passage and ``GroundedRewardScorer`` scores a candidate
on the same [0, 1] scale for both polarities. Until now that logic was only
unit-tested; this script measures it on the held-out test splits and reports,
honestly, how well it separates supported from unsupported content.

Detection task
--------------
Every questionable item contributes two candidates with a ground-truth label:

* ``chosen``  -> label 0 (supported: the gold span, or the refusal for an
                 impossible question);
* ``rejected``-> label 1 (unsupported / hallucinated: the high-temperature
                 sample used to build the DPO pair).

Unsupported = reward total below a threshold ``theta``; P/R/F1 are reported at
theta = 0.5 and at the best-F1 threshold, plus the threshold-independent AUROC.
No score below is fabricated: every number is computed here.

Latency
-------
Single-candidate, single-item calls (batch_size = 1 semantics), CPU-only on the
RTX 3060 host (the verifier contains no GPU op). Timing is separated into
evidence extraction and reward scoring, with a warm-up before measurement, and
all 1,135 test items are measured.

Outputs
-------
evaluation/results/verifier_benchmark_results.json

Usage:
    python -m evaluation.benchmark_verifier
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.train_abstention_router import auroc
from src.evidence_extractor import build_evidence
from src.grounded_reward import GroundedRewardScorer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(REPO_ROOT, "evaluation/results/verifier_benchmark_results.json")

#: (split name, test file, language)
SPLITS: List[Tuple[str, str, str]] = [
    ("ViQuAD", "data/preference/dpo_test.jsonl", "vi"),
    ("SQuAD", "data/preference/squad_dpo_test.jsonl", "en"),
    ("DuReader", "data/preference/zh_dpo_test.jsonl", "zh"),
]


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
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


def detection_metrics(
    scores: Sequence[float], labels: Sequence[int], theta: Optional[float],
) -> Dict[str, Any]:
    """P/R/F1 for detecting *unsupported* content (label 1) at ``theta``
    (``score < theta`` => unsupported), plus the threshold-independent AUROC.

    ``auroc`` keeps the flag polarity ``P(unsupported score > supported score)``;
    ``auroc_supported_gt_unsupported`` is the conventional separation quality
    ``P(supported score > unsupported score)`` = 1 - auroc (up to ties).
    """
    out: Dict[str, Any] = {"n": len(scores)}
    auc = auroc(list(scores), list(labels))
    out["auroc_unsupported_higher"] = round(auc, 6)
    out["auroc_supported_gt_unsupported"] = round(1.0 - auc, 6)
    if theta is not None:
        pred = [1 if s < theta else 0 for s in scores]
        tp = sum(1 for p, y in zip(pred, labels) if p == 1 and y == 1)
        fp = sum(1 for p, y in zip(pred, labels) if p == 1 and y == 0)
        fn = sum(1 for p, y in zip(pred, labels) if p == 0 and y == 1)
        p, r, f = prf(tp, fp, fn)
        out["threshold"] = theta
        out["precision"] = p
        out["recall"] = r
        out["f1"] = f
        out["tp"], out["fp"], out["fn"] = int(tp), int(fp), int(fn)
    return out


def best_f1_threshold(
    scores: Sequence[float], labels: Sequence[int],
) -> Dict[str, Any]:
    """Sweep the unique scores and return the threshold with maximum F1."""
    best: Optional[Dict[str, Any]] = None
    for theta in sorted(set(round(float(s), 6) for s in scores)):
        m = detection_metrics(scores, labels, theta)
        if best is None or m["f1"] > best["f1"]:
            best = m
    assert best is not None
    best["is_best_f1"] = True
    return best


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {}
    v = sorted(values)
    n = len(v)

    def q(pct: float) -> float:
        idx = min(n - 1, int(pct * n))
        return float(v[idx])

    return {
        "mean": round(sum(v) / n, 6),
        "p50": round(q(0.5), 6),
        "p95": round(q(0.95), 6),
    }
def main() -> int:
    ap = argparse.ArgumentParser(description="Verifier (Novelty 2) benchmark")
    ap.add_argument("--theta", type=float, default=0.5,
                    help="unsupported threshold on the reward total")
    ap.add_argument("--min-samples", type=int, default=200,
                    help="minimum latency samples required")
    args = ap.parse_args()

    scorer = GroundedRewardScorer()
    print(f"theta       : {args.theta} (score < theta => unsupported)")
    print(f"hardware    : {platform.platform()} /"
          f" {platform.processor() or 'unknown CPU'}")
    print()

    detection_scores: List[float] = []
    detection_labels: List[int] = []
    margins: List[float] = []
    degenerate: int = 0
    t_evidence: List[float] = []
    t_score: List[float] = []

    # Warm-up (5 items) so the first measurements are not loading caches.
    warm = load_rows(os.path.join(REPO_ROOT, SPLITS[0][1]))[:5]
    for r in warm:
        ev = build_evidence(r["context"], r["question"],
                            "" if r["is_impossible"] else r["chosen"],
                            r["is_impossible"], lang=SPLITS[0][2])
        scorer.score(r["chosen"], ev)
        scorer.score(r["rejected"], ev)

    per_split: List[Dict[str, Any]] = []
    total_items = 0
    for name, path, lang in SPLITS:
        rows = load_rows(os.path.join(REPO_ROOT, path))
        total_items += len(rows)
        sd: List[float] = []
        sl: List[int] = []
        md: List[float] = []
        n_degen = 0
        te: List[float] = []
        ts: List[float] = []
        for r in rows:
            ctx, q, imp = r["context"], r["question"], bool(r["is_impossible"])
            gold = "" if imp else r["chosen"]
            t0 = time.perf_counter()
            evidence = build_evidence(ctx, q, gold, imp, lang=lang)
            t1 = time.perf_counter()
            detail_c = scorer.score(r["chosen"], evidence)
            t2 = time.perf_counter()
            detail_r = scorer.score(r["rejected"], evidence)
            t3 = time.perf_counter()
            te.append((t1 - t0) * 1000.0)
            # mean per single score() call
            ts.append(((t2 - t1) + (t3 - t2)) * 1000.0 / 2.0)

            sd.append(float(detail_c["total"]))
            sl.append(0)
            sd.append(float(detail_r["total"]))
            sl.append(1)
            md.append(float(detail_c["total"]) - float(detail_r["total"]))
            if imp:
                n_degen += int(not evidence.get("context_terms"))
            else:
                n_degen += int(
                    not evidence.get("verified_aliases")
                    and not evidence.get("knowledge_facts")
                )

        detection_scores.extend(sd)
        detection_labels.extend(sl)
        margins.extend(md)
        degenerate += n_degen
        t_evidence.extend(te)
        t_score.extend(ts)

        per_split.append({
            "split": name, "lang": lang, "n_items": len(rows),
            "n_candidates": len(sd),
            "detection@theta": detection_metrics(sd, sl, args.theta),
            "detection_best_f1": best_f1_threshold(sd, sl),
            "degenerate_items": n_degen,
            "degenerate_rate": round(n_degen / max(len(rows), 1), 6),
            "margin": {"mean": round(statistics.mean(md), 6), **quantiles(md)},
            "evidence_ms": quantiles(te),
            "score_ms": quantiles(ts),
        })
        d = per_split[-1]
        det = d["detection@theta"]
        print(f"  [{name}] n={len(rows)} sep_auc={det['auroc_supported_gt_unsupported']:.4f} "
              f"P/R/F1@{args.theta}="
              f"{det['precision']:.3f}/{det['recall']:.3f}/{det['f1']:.3f} "
              f"degen={d['degenerate_rate']:.3f}")

    n_lat = len(t_evidence)
    if n_lat < args.min_samples:
        print(f"  [WARN] only {n_lat} latency samples measured "
              f"(requested >= {args.min_samples})")

    report = {
        "detection_threshold_theta": args.theta,
        "n_items": total_items,
        "n_candidates": len(detection_scores),
        "labels": "1 = rejected/unsupported candidate, 0 = chosen/supported",
        "pooled_detection@theta": detection_metrics(
            detection_scores, detection_labels, args.theta),
        "pooled_detection_best_f1": best_f1_threshold(
            detection_scores, detection_labels),
        "degenerate_rate": round(degenerate / max(total_items, 1), 6),
        "margin_distribution": {
            "mean": round(statistics.mean(margins), 6), **quantiles(margins),
        },
        "margin_non_positive_share": round(
            sum(1 for m in margins if m <= 0) / len(margins), 6),
        "latency_ms_per_sample": {
            "evidence_extractor": quantiles(t_evidence),
            "reward_scorer_per_candidate": quantiles(t_score),
        },
        "latency_n_measured": n_lat,
        "hardware": platform.platform(),
        "per_split": per_split,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    pooled = report["pooled_detection@theta"]
    best = report["pooled_detection_best_f1"]
    print()
    print("=== pooled detection of unsupported content ===")
    print(f"  separation AUROC       : "
          f"{pooled['auroc_supported_gt_unsupported']:.4f} "
          f"(supported outranks unsupported)")
    print(f"  P/R/F1 @ theta={args.theta:.2f} : "
          f"{pooled['precision']:.4f} / {pooled['recall']:.4f} / {pooled['f1']:.4f}")
    print(f"  best-F1 threshold      : {best['threshold']:.4f} "
          f"(F1={best['f1']:.4f}, P={best['precision']:.4f}, R={best['recall']:.4f})")
    print(f"  degenerate rate        : {report['degenerate_rate']:.4f}")
    print(f"  margin mean            : {report['margin_distribution']['mean']:.4f} "
          f"(non-pos share {report['margin_non_positive_share']:.4f})")
    print(f"  evidence ms/sample     : "
          f"{report['latency_ms_per_sample']['evidence_extractor']['mean']:.3f}")
    print(f"  score ms/candidate     : "
          f"{report['latency_ms_per_sample']['reward_scorer_per_candidate']['mean']:.3f}")
    print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

