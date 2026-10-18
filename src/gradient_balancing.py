"""
Dynamic gradient balancing between the margin-DPO loss and the NLL anchor.

The problem this solves
-----------------------
``src/vr_dpo_trainer.py`` combined the two objectives with a fixed scalar::

    weighted = weighted + policy_nll_loss * self.args.rpo_alpha

When the margin term (push ``rejected`` down) and the NLL anchor (keep ``chosen``
likely) point in opposite directions, the sum is a tug-of-war whose outcome
depends on ``alpha`` alone -- which is why the paper only ever measured the two
extremes ``alpha in {0, 1}`` and called the result "a genuine trade-off, not a
free improvement".

This module provides two ways to make that coupling adaptive:

``pcgrad_project`` / ``pcgrad_project_vectors``
    Yu et al. (2020) *Gradient Surgery for Multi-Task Learning*: for each pair of
    task gradients ``g_i, g_j`` with negative cosine similarity, replace ``g_i``
    by its projection off ``g_j``. Conflicting components are removed instead of
    cancelling. ``pcgrad_project_vectors`` is the same maths on plain float lists,
    so it is unit-testable without torch (``tests/test_gradient_balancing.py``).

``GradNormBalancer``
    Chen et al. (2018) *GradNorm*: scale each task loss by a weight updated from
    its relative training rate, so neither objective dominates. Its weight update
    works on loss magnitudes only, so it can be applied *inside* the loss function
    (no second backward pass) and is therefore the default wired path.

``PCGradBalancer``
    Records the two component losses so a caller can project their gradients.
    Because projection needs a second backward pass it cannot run inside
    ``get_batch_loss_metrics``; it is opt-in and applied in ``training_step``
    (see ``VRDPOTrainer.training_step``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "cosine_similarity",
    "pcgrad_project_vectors",
    "pcgrad_project",
    "GradNormBalancer",
    "PCGradBalancer",
    "build_balancer",
]


# ---------------------------------------------------------------------------
# Pure PCGrad core (no torch)
# ---------------------------------------------------------------------------
def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0.0 if either has zero norm."""
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def pcgrad_project_vectors(
    grads: Sequence[Sequence[float]],
    seed: int = 0,
) -> List[List[float]]:
    """PCGrad: project each gradient off the others it conflicts with.

    ``grads`` is a list of task gradients. For each ``g_i`` the algorithm walks a
    (seeded) random permutation of the other tasks and, whenever
    ``cos(g_i, g_j) < 0``, subtracts the component of ``g_i`` along ``g_j``::

        g_i <- g_i - (g_i . g_j / ||g_j||^2) g_j

    The order of the pairwise projections is randomised (as in the paper) so the
    result is not biased by task ordering; seeding keeps it reproducible.
    """
    import random

    if not grads:
        return []
    n = len(grads)
    out: List[List[float]] = [list(g) for g in grads]
    rng = random.Random(seed)

    for i in range(n):
        order = [j for j in range(n) if j != i]
        rng.shuffle(order)
        for j in order:
            gi, gj = out[i], grads[j]
            sim = cosine_similarity(gi, gj)
            if sim < 0.0:
                norm_sq = sum(v * v for v in gj)
                if norm_sq <= 0.0:
                    continue
                coeff = sum(x * y for x, y in zip(gi, gj)) / norm_sq
                out[i] = [x - coeff * y for x, y in zip(gi, gj)]
    return out


def pcgrad_project(grads: List[Any], seed: int = 0) -> List[Any]:
    """Torch wrapper around :func:`pcgrad_project_vectors` (keeps tensors).

    Flattens each gradient tensor, runs the pure projection, and reshapes back,
    so callers get tensors with the same shape/device/dtype as the inputs.
    """
    import torch

    if not grads:
        return []
    shapes = [g.shape for g in grads]
    devices = [g.device for g in grads]
    dtypes = [g.dtype for g in grads]
    flat = [g.reshape(-1).tolist() for g in grads]
    projected = pcgrad_project_vectors(flat, seed=seed)
    return [
        torch.tensor(p, dtype=dtypes[i], device=devices[i]).reshape(shapes[i])
        for i, p in enumerate(projected)
    ]


# ---------------------------------------------------------------------------
# GradNorm-style dynamic loss weighting (works inside the loss function)
# ---------------------------------------------------------------------------
class GradNormBalancer:
    """Dynamic weighting of ``(margin-DPO loss, NLL anchor)`` by loss magnitude.

    Implements the practical, single-backward variant of GradNorm: each task
    weight is proportional to the inverse of its (EMA-smoothed) loss magnitude,
    ``w_i ∝ (1 / L_i)^alpha``, normalised so the weights have mean 1. A task whose
    loss is small stops dominating; a task whose loss is large gets more weight.
    Because it only reads scalar loss values it can be applied *inside*
    ``get_batch_loss_metrics`` -- no second backward pass, unlike full GradNorm
    (which needs per-task gradient norms) or PCGrad (which needs the gradients).

    Weights are EMA-smoothed and clipped, so a single noisy batch cannot flip the
    balance and the effective learning rate stays bounded.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        ema: float = 0.9,
        min_weight: float = 0.05,
        max_weight: float = 5.0,
    ):
        self.alpha = float(alpha)
        self.ema = float(ema)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.weights: List[float] = [1.0, 1.0]
        self._smoothed: Optional[List[float]] = None

    def update_weights(self, losses: Sequence[float]) -> List[float]:
        """Pure weight update from the current task losses (mean-normalised)."""
        losses = [max(float(l), 1e-8) for l in losses]
        if self._smoothed is None:
            self._smoothed = list(losses)
        else:
            self._smoothed = [
                self.ema * s + (1.0 - self.ema) * l
                for s, l in zip(self._smoothed, losses)
            ]
        raw = [(1.0 / s) ** self.alpha for s in self._smoothed]
        mean = sum(raw) / len(raw)
        if mean <= 0.0:
            self.weights = [1.0] * len(raw)
        else:
            self.weights = [
                min(max(w / mean, self.min_weight), self.max_weight) for w in raw
            ]
        return list(self.weights)

    def combine(self, main: Any, aux: Any) -> Any:
        """Torch: ``w_main * main + w_aux * aux`` with freshly updated weights."""
        self.update_weights([float(main.detach()), float(aux.detach())])
        return main * self.weights[0] + aux * self.weights[1]

    def state(self) -> Dict[str, Any]:
        """JSON-serialisable state for logging / ``variant.json``."""
        return {
            "type": "gradnorm",
            "alpha": self.alpha,
            "ema": self.ema,
            "weights": [round(w, 6) for w in self.weights],
        }


# ---------------------------------------------------------------------------
# PCGrad (needs gradients -> opt-in, applied in training_step)
# ---------------------------------------------------------------------------
class PCGradBalancer:
    """Records the two component losses so their gradients can be projected.

    :meth:`combine` returns the plain sum (so training still runs without the
    opt-in ``training_step``), but also stores the two component tensors. A
    caller that wants true gradient surgery reads :attr:`components`, calls
    ``torch.autograd.grad`` on each w.r.t. the shared parameters and passes the
    resulting gradients to :func:`pcgrad_project` before stepping.
    """

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.components: Optional[List[Any]] = None

    def combine(self, main: Any, aux: Any) -> Any:
        self.components = [main, aux]
        return main + aux

    def has_components(self) -> bool:
        return self.components is not None

    def project(self, grads: List[Any]) -> List[Any]:
        """Project conflicting gradients (thin wrapper over :func:`pcgrad_project`)."""
        return pcgrad_project(grads, seed=self.seed)

    def state(self) -> Dict[str, Any]:
        return {"type": "pcgrad", "seed": self.seed,
                "has_components": self.has_components()}


def build_balancer(name: Optional[str], **kwargs: Any):
    """Factory: ``"none"``/``None`` -> None, ``"gradnorm"``/``"pcgrad"`` -> balancer.

    Unknown keyword arguments are ignored per-class, so one call site can pass a
    superset of the options without knowing which balancer will be built.
    """
    if name is None or str(name).lower() in ("none", "off", ""):
        return None
    key = str(name).lower()
    if key == "gradnorm":
        allowed = ("alpha", "ema", "min_weight", "max_weight")
        return GradNormBalancer(**{k: v for k, v in kwargs.items() if k in allowed})
    if key == "pcgrad":
        allowed = ("seed",)
        return PCGradBalancer(**{k: v for k, v in kwargs.items() if k in allowed})
    raise ValueError(f"unknown gradient balancer {name!r}; use 'none', 'gradnorm', 'pcgrad'")

