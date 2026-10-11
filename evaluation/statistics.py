"""
Multi-seed aggregation and significance testing for the evaluation pipeline.

Why this module exists
----------------------
Every headline number in the baseline was a **single run** (``README.md``
§*Scope, limitations*: *"One seed per arm; no variance or confidence interval is
reported"*). An effect like ViQuAD EM ``0.211 -> 0.217`` therefore could not be
distinguished from seed noise, and the paper had to hedge every claim as
*directional*.

This module supplies the missing machinery, with no SciPy dependency:

``aggregate``
    Mean +/- standard deviation (and a normal-approximation 95 % CI) for each
    metric across seeds, plus the raw per-seed values.

``welch_t_test``
    Welch's unequal-variance t-test, including the exact two-sided p-value via
    the regularised incomplete beta function (:func:`_student_t_sf`). Welch is
    the right default here because the two arms need not have equal variance.

``paired_bootstrap_test``
    Paired bootstrap over the per-seed metric values. The arms are evaluated on
    the *same* test splits, so the differences are paired; resampling the paired
    differences is more powerful than an unpaired test and needs no normality
    assumption.

``significance_gate``
    The decision rule the paper asked for: **reject a claim when
    ``|delta| < sigma_seed`` or ``p >= alpha``**. A gain that does not clear
    seed noise is reported as "not significant" rather than as a win.

All functions take plain sequences and are GPU-free / framework-free, so they
are unit-testable on CPU (see ``tests/test_statistics.py``).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEFAULT_SEEDS",
    "mean_std",
    "cohens_d",
    "student_t_sf",
    "welch_t_test",
    "paired_bootstrap_test",
    "aggregate",
    "significance_gate",
    "compare_arms",
]

#: Default seed list used by ``scripts/run_multiseed_eval.sh``.
DEFAULT_SEEDS: Tuple[int, ...] = (42, 1337, 2024, 7, 99)


# ---------------------------------------------------------------------------
# Student-t tail probability (no SciPy)
# ---------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method).

    Numerical Recipes, §6.4. Converges in a handful of iterations for the
    ``(df/2, 1/2)`` arguments used here.
    """
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta ``I_x(a, b)`` in ``[0, 1]``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """Upper-tail probability ``P(T > t)`` for a Student-t with ``df`` dof.

    ``P(|T| > |t|) = 2 * student_t_sf(|t|, df)``. Returns 0.5 for ``t == 0``
    and handles ``df <= 0`` by falling back to the normal tail (via ``df=1e9``).
    """
    if df <= 0 or not math.isfinite(df):
        df = 1e9
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    p = 0.5 * _reg_incomplete_beta(x, df / 2.0, 0.5)
    return p if t > 0 else 1.0 - p


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def _as_float_array(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("expected a 1-D sequence of metric values")
    return arr


def mean_std(values: Sequence[float], ci_z: float = 1.959963984540054) -> Dict[str, float]:
    """Mean, sample std (ddof=1) and a normal-approximation ``ci_z`` CI.

    ``std`` is 0.0 for a single value (there is nothing to estimate), which is
    exactly the information a single-run paper was missing: it reports "no
    variance available" rather than pretending the point estimate is precise.
    """
    arr = _as_float_array(values)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0, "ci_low": 0.0, "ci_high": 0.0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    half = ci_z * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "n": n,
        "ci_low": round(mean - half, 6),
        "ci_high": round(mean + half, 6),
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Standardised mean difference using the pooled sample std.

    Returns 0.0 when the pooled std is 0 (no spread to standardise against).
    """
    x, y = _as_float_array(a), _as_float_array(b)
    if x.size < 2 or y.size < 2:
        return 0.0
    nx, ny = x.size, y.size
    pooled_var = ((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2)
    if pooled_var <= 0.0:
        return 0.0
    return float((x.mean() - y.mean()) / math.sqrt(pooled_var))


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------
def welch_t_test(
    treatment: Sequence[float], baseline: Sequence[float]
) -> Dict[str, float]:
    """Welch's unequal-variance two-sided t-test.

    Returns ``t``, ``df``, ``p_value`` and the observed ``delta`` (treatment -
    baseline). Degenerate inputs (fewer than 2 samples per arm, or zero variance
    in both) return ``p_value = 1.0``: with no evidence of spread we must not
    claim significance.
    """
    x, y = _as_float_array(treatment), _as_float_array(baseline)
    delta = float(x.mean() - y.mean()) if x.size and y.size else 0.0
    nx, ny = int(x.size), int(y.size)
    if nx < 2 or ny < 2:
        return {"delta": round(delta, 6), "t": 0.0, "df": 0.0, "p_value": 1.0}
    vx, vy = x.var(ddof=1) / nx, y.var(ddof=1) / ny
    denom = vx + vy
    if denom <= 0.0:
        return {"delta": round(delta, 6), "t": 0.0, "df": 0.0, "p_value": 1.0}
    t = delta / math.sqrt(denom)
    df = denom**2 / (
        (vx**2) / (nx - 1) + (vy**2) / (ny - 1)
    )
    p = 2.0 * student_t_sf(abs(t), df)
    return {
        "delta": round(delta, 6),
        "t": round(float(t), 6),
        "df": round(float(df), 6),
        "p_value": round(float(min(1.0, p)), 6),
    }


def paired_bootstrap_test(
    treatment: Sequence[float],
    baseline: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Paired bootstrap test on the per-seed differences.

    ``treatment`` and ``baseline`` must be aligned (same seed order). The
    statistic is the mean paired difference; the two-sided p-value is the
    bootstrap analogue of ``2 * min(P(diff <= 0), P(diff >= 0))``, and the CI is
    the percentile interval of the resampled means.
    """
    x, y = _as_float_array(treatment), _as_float_array(baseline)
    if x.shape != y.shape:
        raise ValueError(
            f"paired bootstrap needs aligned arms: {x.shape} vs {y.shape}"
        )
    n = int(x.size)
    if n == 0:
        return {"delta": 0.0, "p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0,
                "n": 0, "n_resamples": 0}
    diffs = x - y
    delta = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diffs[idx].mean(axis=1)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    ci_low, ci_high = np.percentile(boot, [lo_q, hi_q])
    p_lo = float(np.mean(boot <= 0.0))
    p_hi = float(np.mean(boot >= 0.0))
    p = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        "delta": round(delta, 6),
        "p_value": round(p, 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "n": n,
        "n_resamples": int(n_resamples),
    }


# ---------------------------------------------------------------------------
# Aggregation + significance gating
# ---------------------------------------------------------------------------
def aggregate(
    per_seed: Mapping[int, Mapping[str, float]]
) -> Dict[str, Dict[str, float]]:
    """Aggregate ``{seed: {metric: value}}`` into ``{metric: mean/std/...}``.

    Metric keys are the union over seeds, so an arm that failed to produce a
    metric on one seed is still summarised on the seeds where it exists (``n``
    records how many that was) rather than silently dropped.
    """
    metrics: List[str] = []
    for values in per_seed.values():
        for key in values:
            if key not in metrics:
                metrics.append(key)
    out: Dict[str, Dict[str, float]] = {}
    for metric in sorted(metrics):
        vals = [
            float(v[metric])
            for v in per_seed.values()
            if metric in v and v[metric] is not None
        ]
        out[metric] = mean_std(vals)
    return out


def significance_gate(
    delta: float,
    sigma_seed: float,
    p_value: float,
    alpha: float = 0.05,
    min_effect: Optional[float] = None,
) -> Dict[str, object]:
    """Decide whether a claimed gain survives seed noise and a significance test.

    A claim is accepted only when **all** of:

    * ``|delta| >= sigma_seed``  — the effect is larger than the across-seed
      standard deviation (the rule the paper asked for);
    * ``p_value < alpha``        — the effect is statistically significant;
    * ``|delta| >= min_effect``  — (optional) it clears a practical floor.

    The returned ``reason`` names the first failing check so a table can say
    *why* a row is not a win instead of only printing "n.s.".
    """
    meets_noise = abs(delta) >= sigma_seed
    meets_p = p_value < alpha
    meets_floor = min_effect is None or abs(delta) >= min_effect
    if not meets_noise:
        reason = "below seed noise"
    elif not meets_p:
        reason = f"not significant (p={p_value:.3g})"
    elif not meets_floor:
        reason = "below practical floor"
    else:
        reason = "ok"
    return {
        "delta": round(float(delta), 6),
        "sigma_seed": round(float(sigma_seed), 6),
        "p_value": round(float(p_value), 6),
        "alpha": float(alpha),
        "meets_noise": bool(meets_noise),
        "meets_p": bool(meets_p),
        "meets_floor": bool(meets_floor),
        "significant": bool(meets_noise and meets_p and meets_floor),
        "reason": reason,
    }


def compare_arms(
    results: Mapping[str, Mapping[int, Mapping[str, float]]],
    treatment: str,
    baseline: str,
    metrics: Optional[Iterable[str]] = None,
    n_resamples: int = 10000,
    bootstrap_seed: int = 12345,
    alpha: float = 0.05,
    min_effect: Optional[float] = None,
) -> Dict[str, Dict[str, object]]:
    """Full comparison of one treatment arm against a baseline arm, per metric.

    ``results`` is ``{arm: {seed: {metric: value}}}``. Only seeds present in
    *both* arms are used for the paired tests, so an interrupted seed run cannot
    silently un-pair the comparison.
    """
    if treatment not in results or baseline not in results:
        raise KeyError(
            f"both arms must be present; got {sorted(results)} "
            f"(need {treatment!r} and {baseline!r})"
        )
    tr, bl = results[treatment], results[baseline]
    shared_seeds = sorted(set(tr) & set(bl))
    metric_names = (
        list(metrics)
        if metrics is not None
        else sorted({m for s in shared_seeds for m in tr[s]} & {m for s in shared_seeds for m in bl[s]})
    )

    out: Dict[str, Dict[str, object]] = {}
    for metric in metric_names:
        tv = [float(tr[s][metric]) for s in shared_seeds if metric in tr[s] and metric in bl[s]]
        bv = [float(bl[s][metric]) for s in shared_seeds if metric in tr[s] and metric in bl[s]]
        welch = welch_t_test(tv, bv)
        boot = paired_bootstrap_test(
            tv, bv, n_resamples=n_resamples, seed=bootstrap_seed, alpha=alpha
        )
        agg_t, agg_b = mean_std(tv), mean_std(bv)
        gate = significance_gate(
            delta=welch["delta"],
            sigma_seed=max(agg_t["std"], agg_b["std"]),
            p_value=min(welch["p_value"], boot["p_value"]),
            alpha=alpha,
            min_effect=min_effect,
        )
        out[metric] = {
            "treatment_mean": agg_t["mean"],
            "treatment_std": agg_t["std"],
            "baseline_mean": agg_b["mean"],
            "baseline_std": agg_b["std"],
            "n_seeds": agg_t["n"],
            "welch": welch,
            "bootstrap": boot,
            "cohens_d": round(cohens_d(tv, bv), 6),
            "gate": gate,
        }
    return out

