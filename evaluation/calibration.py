"""
Probability calibration and threshold selection for the abstention head.

The baseline hard-coded the decision threshold: ``p_abstain > 0.5`` in
``train_abstention_router.evaluate_router``, ``tau: float = 0.5`` in
``AbstentionRouter.route`` and ``"refusal_threshold": 0.5`` in
``configs/moe_config.json``. On an over-confident head (train AUROC 0.799 vs test
0.657) a raw ``0.5`` cut is arbitrary and usually far from the operating point a
deployment wants.

This module supplies the missing pieces, in NumPy only:

``fit_temperature`` / ``apply_temperature``
    Temperature scaling: find ``T`` minimising the binary NLL of
    ``sigmoid(logit / T)`` on a validation split, then use it to produce
    well-calibrated probabilities (``T > 1`` shrinks over-confidence).
``fit_platt`` / ``apply_platt``
    Full Platt scaling ``sigmoid(a * logit + b)`` (temperature is the ``b = 0``
    special case), fitted by gradient descent.
``roc_curve`` / ``threshold_for_tpr``
    ROC points and the threshold whose TPR reaches a target, returning the
    **FPR at that TPR** -- the "FPR@95TPR" operating point.
``optimal_threshold_expected_cost``
    The threshold minimising ``c_fp * FPR + c_fn * FNR`` weighted by the class
    prior, i.e. the cost-optimal abstention rule.

All functions are pure and framework-free (``tests/test_calibration.py``).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "sigmoid",
    "logit",
    "fit_temperature",
    "apply_temperature",
    "fit_platt",
    "apply_platt",
    "roc_curve",
    "threshold_for_tpr",
    "fpr_at_tpr",
    "expected_cost",
    "optimal_threshold_expected_cost",
]


def _arr(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(list(x), dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("expected a 1-D sequence")
    return a


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p: float) -> float:
    """Inverse sigmoid, clipped to avoid infinities at 0/1."""
    p = min(max(float(p), 1e-12), 1 - 1e-12)
    return math.log(p / (1.0 - p))


def _bce(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.clip(probs, 1e-12, 1 - 1e-12)
    return float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)))


# ---------------------------------------------------------------------------
# Temperature / Platt scaling
# ---------------------------------------------------------------------------
def fit_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    grid: Optional[Sequence[float]] = None,
) -> float:
    """Temperature ``T > 0`` minimising the NLL of ``sigmoid(logit / T)``.

    Searched on a log grid, so it needs no optimiser dependency. ``T = 1`` means
    the head was already calibrated; ``T > 1`` shrinks over-confidence (the usual
    case here).
    """
    z = _arr(logits)
    y = _arr(labels)
    if z.size == 0:
        return 1.0
    if grid is None:
        grid = np.exp(np.linspace(math.log(0.05), math.log(50.0), 120))
    # Start from T = 1.0 and only accept a strictly better loss, so a head whose
    # NLL is flat in T (e.g. constant logits) is left un-rescaled rather than
    # collapsed onto the first grid point.
    best_t = 1.0
    best_loss = _bce(sigmoid(z / best_t), y)
    for t in grid:
        loss = _bce(sigmoid(z / float(t)), y)
        if loss < best_loss - 1e-12:
            best_loss, best_t = loss, float(t)
    return best_t


def apply_temperature(logits: Sequence[float], temperature: float) -> np.ndarray:
    """Calibrated probabilities ``sigmoid(logit / T)``."""
    z = _arr(logits)
    t = max(float(temperature), 1e-6)
    return sigmoid(z / t)


def fit_platt(
    logits: Sequence[float],
    labels: Sequence[int],
    lr: float = 0.1,
    steps: int = 2000,
    l2: float = 0.0,
) -> Tuple[float, float]:
    """Platt scaling ``sigmoid(a * logit + b)`` fitted by gradient descent.

    Returns ``(a, b)``. ``a`` is the inverse temperature (``a < 1`` shrinks
    over-confidence) and ``b`` a bias that temperature scaling cannot express.
    ``l2`` adds a small penalty on ``a`` to keep it near 1 when data is scarce.
    """
    z = _arr(logits)
    y = _arr(labels)
    if z.size == 0:
        return 1.0, 0.0
    a, b = 1.0, 0.0
    n = z.size
    for _ in range(steps):
        p = sigmoid(a * z + b)
        err = p - y
        ga = float(np.dot(err, z) / n) + l2 * (a - 1.0)
        gb = float(np.mean(err))
        a -= lr * ga
        b -= lr * gb
    return float(a), float(b)


def apply_platt(logits: Sequence[float], a: float, b: float) -> np.ndarray:
    """Calibrated probabilities under fitted Platt parameters."""
    return sigmoid(float(a) * _arr(logits) + float(b))


# ---------------------------------------------------------------------------
# ROC + threshold selection
# ---------------------------------------------------------------------------
def roc_curve(
    scores: Sequence[float], labels: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROC curve with tie-aware thresholds.

    Returns ``(fpr, tpr, thresholds)`` including the implicit ``(0, 0)`` start,
    so the arrays are usable directly by ``threshold_for_tpr``.
    """
    s = _arr(scores)
    y = _arr(labels)
    if s.shape != y.shape:
        raise ValueError("scores and labels must have equal length")
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return (np.array([0.0, 1.0]), np.array([0.0, 1.0]),
                np.array([np.inf, -np.inf]))

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    thr = np.concatenate([[np.inf], s_sorted])
    return fpr, tpr, thr


def threshold_for_tpr(
    scores: Sequence[float], labels: Sequence[int], target_tpr: float = 0.95
) -> Dict[str, float]:
    """Smallest threshold whose TPR reaches ``target_tpr``, plus its FPR.

    This is the "FPR@95TPR" operating point: it answers "if I must catch 95 % of
    the unanswerable questions, how often do I wrongly abstain on answerable
    ones?". Returns ``{"tau", "tpr", "fpr"}``.

    The returned ``tau`` is one representable value *below* the ROC threshold, so
    that the deployed rule ``score > tau`` (``operating_point``, ``expected_cost``)
    flags exactly the scores the ROC curve counted under ``score >= thr``.
    Returning ``thr`` verbatim under-delivers the target whenever scores tie at it.
    """
    fpr, tpr, thr = roc_curve(scores, labels)
    idx = int(np.argmax(tpr >= target_tpr))
    thr_i = float(thr[idx])
    tau = float(np.nextafter(thr_i, -np.inf)) if np.isfinite(thr_i) else thr_i
    return {"tau": tau, "tpr": float(tpr[idx]), "fpr": float(fpr[idx])}


def fpr_at_tpr(
    scores: Sequence[float], labels: Sequence[int], target_tpr: float = 0.95
) -> float:
    """Convenience wrapper returning only the FPR at ``target_tpr``."""
    return threshold_for_tpr(scores, labels, target_tpr)["fpr"]


def expected_cost(
    scores: Sequence[float],
    labels: Sequence[int],
    tau: float,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
) -> float:
    """Expected cost of abstaining when ``score > tau``.

    ``cost_fp`` is charged when an *answerable* item is wrongly abstained
    (label 0, flagged); ``cost_fn`` when an *unanswerable* item is wrongly
    answered (label 1, not flagged). Costs are averaged over the split, so
    unequal class sizes are handled explicitly rather than implicitly.
    """
    s = _arr(scores)
    y = _arr(labels)
    n = s.size
    if n == 0:
        return 0.0
    flagged = s > float(tau)
    fp = float(np.sum(flagged & (y == 0)))
    fn = float(np.sum((~flagged) & (y == 1)))
    return (cost_fp * fp + cost_fn * fn) / n


def optimal_threshold_expected_cost(
    scores: Sequence[float],
    labels: Sequence[int],
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
) -> Dict[str, float]:
    """Threshold minimising :func:`expected_cost` over the observed scores.

    Only the observed scores (and the midpoints between them) are candidates
    because the cost is piecewise constant between them, so the search is exact
    and cheap. Returns ``{"tau", "cost"}``.
    """
    s = _arr(scores)
    if s.size == 0:
        return {"tau": 0.5, "cost": 0.0}
    uniq = sorted(set(float(v) for v in s))
    candidates = [-1e18]
    candidates += [(uniq[i] + uniq[i + 1]) / 2 for i in range(len(uniq) - 1)]
    candidates += [1e18]
    best_tau, best_cost = 0.5, float("inf")
    for tau in candidates:
        c = expected_cost(s, labels, tau, cost_fp, cost_fn)
        if c < best_cost:
            best_cost, best_tau = c, float(tau)
    return {"tau": best_tau, "cost": round(best_cost, 6)}


