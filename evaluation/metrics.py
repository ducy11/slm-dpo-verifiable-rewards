"""
Evaluation metrics beyond extraction / refusal accuracy.

Adds the measures the study was missing (see the week-4 report plan):

``hallucination_rate``
    1 - refusal accuracy on impossible questions -- the direct measure of the
    failure mode the paper targets.

``balanced_f1``
    Harmonic mean of extraction and refusal accuracy. A model that trades one
    away for the other cannot score well here, which is exactly the property the
    plain two-column table hides.

``risk_coverage_curve`` / ``aurc`` / ``eaurc``
    Selective-prediction metrics. Because the abstention-aware router exposes a
    per-sample risk estimate, the model can *decline to answer*; the
    risk-coverage curve shows how error falls as coverage is reduced, and AURC
    summarises it in one number (lower is better). E-AURC normalises by the
    best achievable curve for that sample set.

``expected_calibration_error`` / ``brier_score``
    Whether the router's confidence actually tracks correctness -- required to
    claim the threshold tau means anything.

All functions take plain sequences and are GPU-free / framework-free.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple


def hallucination_rate(refusal_accuracy: float) -> float:
    """Share of unanswerable questions the model answered anyway."""
    return round(1.0 - float(refusal_accuracy), 6)


def balanced_f1(extraction_accuracy: float, refusal_accuracy: float) -> float:
    """Harmonic mean of the two accuracies; 0 if either is 0."""
    e, r = float(extraction_accuracy), float(refusal_accuracy)
    if e <= 0.0 or r <= 0.0:
        return 0.0
    return round(2 * e * r / (e + r), 6)


def risk_coverage_curve(
    confidences: Sequence[float],
    correct: Sequence[int],
    n_points: Optional[int] = None,
) -> List[Tuple[float, float]]:
    """Risk (error rate) as a function of coverage, most-confident first.

    Returns ``[(coverage, risk), ...]`` for coverage in (0, 1]. ``risk`` at
    coverage ``k/n`` is the error rate among the ``k`` most confident samples.
    """
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have equal length")
    n = len(confidences)
    if n == 0:
        return []

    # Descending confidence; ties broken by keeping the sample order stable.
    order = sorted(range(n), key=lambda i: (-float(confidences[i]), i))
    errs = [1 - int(correct[i]) for i in order]

    cum = 0
    curve: List[Tuple[float, float]] = []
    steps = n_points if n_points and n_points < n else n
    for k in range(1, n + 1):
        cum += errs[k - 1]
        if k % max(1, n // steps) == 0 or k == n:
            curve.append((k / n, cum / k))
    # Guarantee the final point is exactly coverage 1.0.
    if curve and curve[-1][0] != 1.0:
        curve.append((1.0, cum / n))
    return curve


def aurc(curve: Sequence[Tuple[float, float]]) -> float:
    """Area under the risk-coverage curve, averaged over its points (lower=better)."""
    if not curve:
        return 0.0
    return round(sum(r for _, r in curve) / len(curve), 6)


def optimal_aurc(n: int, n_correct: int) -> float:
    """AURC of a perfect selector: all correct samples ranked above all errors."""
    if n <= 0:
        return 0.0
    total = 0.0
    for k in range(1, n + 1):
        err = max(0, k - n_correct)
        total += err / k
    return round(total / n, 6)


def eaurc(curve: Sequence[Tuple[float, float]], n: int, n_correct: int) -> float:
    """Excess AURC = AURC - optimal AURC (0 for a perfect confidence ranking)."""
    return round(aurc(curve) - optimal_aurc(n, n_correct), 6)


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[int], n_bins: int = 15
) -> float:
    """ECE with equal-width bins: mean |accuracy - confidence| weighted by bin size."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have equal length")
    n = len(confidences)
    if n == 0:
        return 0.0

    bins: List[List[int]] = [[] for _ in range(n_bins)]
    for i, c in enumerate(confidences):
        idx = int(min(max(float(c), 0.0), 1.0) * n_bins)
        idx = min(idx, n_bins - 1)
        bins[idx].append(i)

    ece = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(int(correct[i]) for i in b) / len(b)
        conf = sum(float(confidences[i]) for i in b) / len(b)
        ece += (len(b) / n) * abs(acc - conf)
    return round(ece, 6)


def brier_score(confidences: Sequence[float], correct: Sequence[int]) -> float:
    """Mean squared error between confidence and the 0/1 outcome."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have equal length")
    n = len(confidences)
    if n == 0:
        return 0.0
    return round(
        sum((float(c) - int(y)) ** 2 for c, y in zip(confidences, correct)) / n, 6
    )


def calibration_report(
    confidences: Sequence[float], correct: Sequence[int], n_bins: int = 15
) -> Dict[str, float]:
    """Bundle the calibration + selective-prediction numbers for one setting."""
    n = len(confidences)
    n_correct = sum(int(y) for y in correct)
    curve = risk_coverage_curve(confidences, correct)
    return {
        "n": n,
        "accuracy": round(n_correct / n, 6) if n else 0.0,
        "ece": expected_calibration_error(confidences, correct, n_bins),
        "brier": brier_score(confidences, correct),
        "aurc": aurc(curve),
        "optimal_aurc": optimal_aurc(n, n_correct),
        "eaurc": eaurc(curve, n, n_correct),
        "mean_confidence": round(sum(float(c) for c in confidences) / n, 6) if n else 0.0,
    }
