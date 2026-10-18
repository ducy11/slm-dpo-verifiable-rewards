"""
Language-balanced batching and per-language loss scaling.

Why this module exists
----------------------
The combined VR-DPO set mixes Vietnamese, English and Chinese, but the baseline
trained on it with a uniform sampler and a uniform loss. English (SQuAD) is the
largest and easiest split, so its gradient dominates: a batch is whatever the
shuffler happened to draw, and nothing re-weights a language whose examples are
rare. That is the standard recipe for the "multilingual collapse" the paper
reports (DuReader extraction EM 0.007).

Two complementary tools are provided:

``inverse_frequency_weights`` / ``sample_loss_scales``
    Per-language loss multipliers ``1/freq(lang)**temperature``, normalised so
    the **sample-weighted mean scale is 1**. Preserving that mean matters for the
    same reason it does for the margin weights in ``src/vr_dpo_trainer.py``: it
    isolates *relative* re-balancing from a global change in effective LR.
``balanced_index_order`` / ``LanguageBalancedSampler``
    A deterministic round-robin index order that interleaves languages so every
    batch of size ``B`` draws from several languages instead of one. Seeded, so
    it is reproducible and independent of the optimiser seed.

All helpers except the sampler are pure and framework-free
(``tests/test_lang_balancing.py``).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

__all__ = [
    "language_counts",
    "inverse_frequency_weights",
    "sample_loss_scales",
    "balanced_index_order",
    "LanguageBalancedSampler",
]


def language_counts(labels: Sequence[str]) -> Dict[str, int]:
    """Count occurrences of each language label."""
    counts: Dict[str, int] = {}
    for lang in labels:
        counts[lang] = counts.get(lang, 0) + 1
    return counts


def inverse_frequency_weights(
    counts: Mapping[str, int],
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Per-language weights ``(1/freq)**temperature`` with sample-mean 1.

    ``temperature`` interpolates between uniform (``0``) and fully inverse
    frequency (``1``); values above 1 over-correct. The result is normalised by
    the **sample-weighted** mean ``sum_l freq_l * w_l / N`` so applying it does
    not change the average loss magnitude.
    """
    if not counts:
        return {}
    total = float(sum(counts.values()))
    raw = {
        lang: (1.0 / float(n)) ** float(temperature)
        for lang, n in counts.items()
        if n > 0
    }
    if not raw:
        return {}
    mean_scale = sum((counts[lang] / total) * w for lang, w in raw.items())
    if mean_scale <= 0.0:
        return {lang: 1.0 for lang in raw}
    return {lang: w / mean_scale for lang, w in raw.items()}


def sample_loss_scales(
    labels: Sequence[str],
    temperature: float = 1.0,
) -> List[float]:
    """Per-sample loss scale from the inverse-frequency weights of ``labels``."""
    weights = inverse_frequency_weights(language_counts(labels), temperature)
    return [weights.get(lang, 1.0) for lang in labels]


def balanced_index_order(
    labels: Sequence[str],
    seed: int = 0,
    epochs: int = 1,
) -> List[int]:
    """Deterministic round-robin index order that interleaves languages.

    Groups indices by language, shuffles each group with a seeded RNG, then
    emits them round-robin (one from each language per pass, cycling shorter
    languages until all are exhausted). The resulting order guarantees that any
    contiguous window -- and hence any batch -- is language-diverse, without
    dropping examples or duplicating them.

    Pure Python (``random`` only) so it is reproducible across processes and
    testable without torch.
    """
    import random

    rng = random.Random(seed)
    by_lang: Dict[str, List[int]] = {}
    for idx, lang in enumerate(labels):
        by_lang.setdefault(lang, []).append(idx)
    for lang in by_lang:
        rng.shuffle(by_lang[lang])

    order: List[int] = []
    for _ in range(max(1, int(epochs))):
        cursors = {lang: 0 for lang in by_lang}
        remaining = True
        while remaining:
            remaining = False
            for lang in sorted(by_lang):
                pos = cursors[lang]
                if pos < len(by_lang[lang]):
                    order.append(by_lang[lang][pos])
                    cursors[lang] = pos + 1
                    remaining = True
    return order


class LanguageBalancedSampler:
    """``torch`` sampler yielding :func:`balanced_index_order`.

    Duck-typed rather than subclassing ``torch.utils.data.Sampler`` so this
    module stays importable without torch; ``DataLoader`` only needs
    ``__iter__`` and ``__len__``.
    """

    def __init__(self, labels: Sequence[str], seed: int = 0, epochs: int = 1):
        self.labels = list(labels)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self._order = balanced_index_order(self.labels, seed=self.seed,
                                           epochs=self.epochs)

    def __iter__(self):
        return iter(self._order)

    def __len__(self) -> int:
        return len(self._order)
