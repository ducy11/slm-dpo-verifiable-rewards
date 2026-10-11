"""Coverage/risk sweep of the two-axis router on the pooled multilingual test set.

The paper quotes three operating points of the router's abstention gate:
``tau = 0.5`` (coverage 0.543, mis-branch risk 0.347), ``tau = 0.85``
(coverage 0.967, risk 0.434) and ``tau = 0.3`` (coverage 0.101, risk 0.183).
Those numbers were previously only in the manuscript prose. This script
recomputes them, and writes the artefact

    evaluation/results/router_tau_sweep_test.json

so the claim is reproducible from committed inputs.

Inputs
------
``evaluation/results/moe_pipeline_cache/{ViQuAD,SQuAD,DuReader}.json``
    Per-item routing probabilities (``p_abstain``) written by
    ``evaluation.eval_moe_pipeline``. The cache is regenerable (the files are
    git-ignored) and is used in the same row order as the test files below.
``data/preference/{dpo_test,squad_dpo_test,zh_dpo_test}.jsonl``
    The test splits, which supply the ground-truth ``is_impossible`` labels.

Definitions (as in the paper)
-----------------------------
``coverage``   = fraction of items the router commits to answering,
                 i.e. ``1 - mean(p_abstain > tau)``.
``risk``       = mis-branch rate among covered items = share of covered items
                 that are impossible and therefore answered when they should
                 have been refused. Language routing is exact on these
                 monolingual splits, so a false language branch never occurs.

Usage:
    python -m evaluation.router_tau_sweep
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(REPO_ROOT, "evaluation/results/moe_pipeline_cache")
OUT_PATH = os.path.join(REPO_ROOT, "evaluation/results/router_tau_sweep_test.json")

#: (split name, test file, cached routing file) -- identical order in both.
SPLITS: List[Tuple[str, str, str]] = [
    ("ViQuAD", "data/preference/dpo_test.jsonl", "ViQuAD.json"),
    ("SQuAD", "data/preference/squad_dpo_test.jsonl", "SQuAD.json"),
    ("DuReader", "data/preference/zh_dpo_test.jsonl", "DuReader.json"),
]

TAUS: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]

#: The operating points quoted in the manuscript.
PAPER_POINTS: Dict[float, Tuple[float, float]] = {
    0.3: (0.101, 0.183),
    0.5: (0.543, 0.347),
    0.85: (0.967, 0.434),
}


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(os.path.join(REPO_ROOT, path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_pairs() -> Tuple[List[Tuple[bool, float]], Dict[str, List[Tuple[bool, float]]]]:
    """Return ``(pooled, per_split)`` lists of ``(is_impossible, p_abstain)``."""
    pooled: List[Tuple[bool, float]] = []
    per_split: Dict[str, List[Tuple[bool, float]]] = {}
    for name, test_path, cache_name in SPLITS:
        rows = load_rows(test_path)
        with open(os.path.join(CACHE_DIR, cache_name), encoding="utf-8") as fh:
            records = json.load(fh)["records"]
        if len(rows) != len(records):
            raise SystemExit(
                f"{name}: {len(rows)} test rows but {len(records)} cached routing "
                "records -- regenerate the cache with "
                "`python -m evaluation.eval_moe_pipeline`."
            )
        pairs = [
            (bool(r.get("is_impossible")), float(rec["p_abstain"]))
            for r, rec in zip(rows, records)
        ]
        per_split[name] = pairs
        pooled.extend(pairs)
    return pooled, per_split


def sweep(pairs: Sequence[Tuple[bool, float]], tau: float) -> Dict[str, Any]:
    n = len(pairs)
    abstained = sum(1 for _, p in pairs if p > tau)
    covered = n - abstained
    false_answer = sum(1 for imp, p in pairs if imp and p <= tau)
    false_abstain = sum(1 for imp, p in pairs if (not imp) and p > tau)
    return {
        "tau": tau,
        "n": n,
        "abstain_rate": round(abstained / n, 4),
        "coverage": round(covered / n, 4),
        "mis_branch_risk": round(false_answer / covered, 4) if covered else 0.0,
        "false_abstain_answerable": false_abstain,
        "false_answer_impossible": false_answer,
    }



def main() -> None:
    pooled, per_split = load_pairs()
    n_imp = sum(1 for imp, _ in pooled if imp)
    print(f"pooled test items: {len(pooled)} ({n_imp} impossible, "
          f"{len(pooled) - n_imp} answerable)")
    for name, pairs in per_split.items():
        print(f"  {name:<9} n={len(pairs):<4} impossible="
              f"{sum(1 for imp, _ in pairs if imp)}")

    curve = [sweep(pooled, tau) for tau in TAUS]
    print("\ntau   abstain_rate  coverage  mis_branch_risk  false_abstain  false_answer")
    for point in curve:
        print(f"{point['tau']:>4}  {point['abstain_rate']:>11.3f}  "
              f"{point['coverage']:>8.3f}  {point['mis_branch_risk']:>15.3f}  "
              f"{point['false_abstain_answerable']:>13}  "
              f"{point['false_answer_impossible']:>12}")

    ok = True
    print("\nmanuscript operating points:")
    for tau, (cov, risk) in sorted(PAPER_POINTS.items()):
        got = next(p for p in curve if abs(p["tau"] - tau) < 1e-9)
        match = (abs(got["coverage"] - cov) < 5e-4
                 and abs(got["mis_branch_risk"] - risk) < 5e-4)
        ok &= match
        print(f"  tau={tau:<5} coverage {got['coverage']:.3f} (paper {cov})  "
              f"risk {got['mis_branch_risk']:.3f} (paper {risk})  "
              f"{'MATCH' if match else 'MISMATCH'}")

    payload = {
        "n_items": len(pooled),
        "n_impossible": n_imp,
        "taus": TAUS,
        "pooled_curve": curve,
        "per_split_at_tau_0.5": {
            name: sweep(pairs, 0.5) for name, pairs in per_split.items()
        },
        "manuscript_points_reproduced": bool(ok),
        "source": {
            "routing_cache": "evaluation/results/moe_pipeline_cache/*.json "
                             "(git-ignored; regenerate with "
                             "`python -m evaluation.eval_moe_pipeline`)",
            "labels": [path for _, path, _ in SPLITS],
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUT_PATH}")
    print(f"manuscript points reproduced: {ok}")


if __name__ == "__main__":
    main()

