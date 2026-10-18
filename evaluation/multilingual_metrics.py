"""
Language-specific EM / F1 metrics.

The baseline scored every language with one whitespace tokenizer
(``eval_all_baselines.tokenize`` = ``re.findall(r'\\w+', text.lower())``). That is
correct for English but wrong for the other two languages in the study:

* **Chinese** — ``\\w+`` matches a *whole run* of Han characters as a single
  token, so a one-character answer and a ten-character one compare as unrelated
  strings; ``token_f1`` collapses and strict EM is near zero (DuReader EM 0.007).
* **Vietnamese** — tone-marked syllables are space-separated, so a naive split
  gives syllable F1 and never a word F1; and no diacritic normalisation means
  ``hoà`` and ``hòa`` are treated as different answers.

This module provides the correct tokenisation per language, with graceful
degradation when the optional segmenters are absent:

===========  ==========================================================
language     tokenizer
===========  ==========================================================
``en``       regex word tokens
``zh``       ``jieba`` word segmentation if installed, else per-character
``vi``       ``underthesea`` then ``pyvi`` word segmentation if installed,
             else space-separated syllables
===========  ==========================================================

Accent folding (``đ``→``d``, removal of combining marks) is applied for the
*comparison* so that diacritic variants match, while the segmenter still sees the
original text. ``tokenizer_backend`` records which backend was used, so a paper
table can state it instead of silently depending on what happens to be installed.

:func:`rouge_l_score` adds the LCS-based ROUGE-L F-measure on top of the same
tokens, so a reviewer asking for ROUGE-L (the standard soft metric for a
scriptio continua language) gets a number computed with the language-aware
tokenizer rather than a whitespace split that would reproduce the artefact.

All functions are pure and framework-free (``tests/test_multilingual_metrics.py``).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "SUPPORTED_LANGS",
    "fold_accents",
    "normalize_answer",
    "tokenize",
    "tokenizer_backend",
    "em_score",
    "f1_score",
    "max_em",
    "max_f1",
    "lcs_length",
    "rouge_l_score",
    "max_rouge_l",
    "evaluate_predictions",
]

SUPPORTED_LANGS: Tuple[str, ...] = ("en", "vi", "zh")

_PUNCT = re.compile(
    r"[\s\.,;:!?\-_/\\|@#$%^&*\(\)\[\]\{\}<>'\"`~"
    r"\u200b-\u200f\ufeff\u3000-\u303f\uff00-\uffef"
    r"\u2010-\u2027\u2030-\u205e]+"
)
_WORD = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def fold_accents(text: str) -> str:
    """Lower-cased, diacritic-free form of ``text`` (for accent-insensitive match).

    Decomposes with NFD and drops combining marks, then maps ``đ``/``Đ`` (which
    NFD does not decompose) to ``d``. This is what lets ``hoà`` match ``hòa`` and
    a Vietnamese answer typed without tones still count.
    """
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "d")


def normalize_answer(text: str) -> str:
    """Lower-case, NFKC-normalise, strip punctuation and collapse whitespace.

    Applied before tokenisation for every language; the accent-folded twin is
    produced on demand by :func:`fold_accents` rather than baked in, so a
    diacritic-sensitive comparison remains possible.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Optional segmenters (imported once, lazily)
# ---------------------------------------------------------------------------
_JIEBA = None
_JIEBA_TRIED = False
_UNDERTHESEA = None
_UNDERTHESEA_TRIED = False
_PYVI = None
_PYVI_TRIED = False


def _get_jieba():
    global _JIEBA, _JIEBA_TRIED
    if not _JIEBA_TRIED:
        _JIEBA_TRIED = True
        try:  # pragma: no cover - depends on optional dependency
            import jieba  # type: ignore

            _JIEBA = jieba
        except Exception:
            _JIEBA = None
    return _JIEBA


def _get_underthesea():
    global _UNDERTHESEA, _UNDERTHESEA_TRIED
    if not _UNDERTHESEA_TRIED:
        _UNDERTHESEA_TRIED = True
        try:  # pragma: no cover
            from underthesea import word_tokenize  # type: ignore

            _UNDERTHESEA = word_tokenize
        except Exception:
            _UNDERTHESEA = None
    return _UNDERTHESEA


def _get_pyvi():
    global _PYVI, _PYVI_TRIED
    if not _PYVI_TRIED:
        _PYVI_TRIED = True
        try:  # pragma: no cover
            from pyvi import ViTokenizer  # type: ignore

            _PYVI = ViTokenizer.tokenize
        except Exception:
            _PYVI = None
    return _PYVI


def tokenizer_backend(lang: str) -> str:
    """Name of the segmenter that :func:`tokenize` will use for ``lang``.

    ``jieba`` / ``underthesea`` / ``pyvi`` when available, otherwise a documented
    fallback (``char`` for Chinese, ``syllable`` for Vietnamese, ``word`` for
    English). Recorded in evaluation output so a table can state its tokeniser.
    """
    if lang == "zh":
        return "jieba" if _get_jieba() is not None else "char"
    if lang == "vi":
        if _get_underthesea() is not None:
            return "underthesea"
        if _get_pyvi() is not None:
            return "pyvi"
        return "syllable"
    return "word"


def tokenize(text: str, lang: str = "en") -> List[str]:
    """Language-aware tokens used by EM/F1.

    ``zh``: Jieba words when available, else individual Han characters (never a
    whole run). ``vi``: word segmentation when available, else space-separated
    syllables. ``en``: alphanumeric words. Accents are folded for the comparison
    in every case so diacritic variants match.
    """
    norm = normalize_answer(text)
    if not norm:
        return []
    folded = fold_accents(norm)

    if lang == "zh":
        jieba = _get_jieba()
        if jieba is not None:  # pragma: no cover - optional dependency
            return [t for t in jieba.lcut(norm) if t.strip()]
        # Character-level fallback: CJK chars individually, other runs as words.
        tokens: List[str] = []
        buf = ""
        for ch in norm:
            if _CJK.match(ch):
                if buf:
                    tokens.append(buf)
                    buf = ""
                tokens.append(ch)
            elif ch == " ":
                if buf:
                    tokens.append(buf)
                    buf = ""
            else:
                buf += ch
        if buf:
            tokens.append(buf)
        return tokens

    if lang == "vi":
        seg = _get_underthesea()
        if seg is not None:  # pragma: no cover
            parts = seg(norm, format="text").split()
            return [fold_accents(p) for p in parts if p.strip()]
        pyvi = _get_pyvi()
        if pyvi is not None:  # pragma: no cover
            parts = pyvi(norm).split()
            return [fold_accents(p.replace("_", " ")).replace(" ", "_")
                    for p in parts if p.strip()]
        return folded.split()

    return _WORD.findall(folded)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _em_key(text: str, lang: str) -> str:
    """Normalised string used for exact match (spaces removed for Chinese)."""
    key = fold_accents(normalize_answer(text))
    if lang == "zh":
        key = key.replace(" ", "")
    return key


def _char_units(text: str, lang: str) -> List[str]:
    """Accent-folded, whitespace-free characters -- the ROUGE-L ``"char"`` units.

    Whitespace is dropped rather than kept as a unit so that a model's or a
    segmenter's spacing choice cannot move the score; for Chinese there are no
    spaces to begin with, and for Vietnamese and English the comparison then
    isolates content characters from layout.
    """
    folded = fold_accents(normalize_answer(text))
    return [ch for ch in folded if not ch.isspace()]


def em_score(prediction: str, gold: str, lang: str = "en") -> float:
    """1.0 if the normalised prediction equals the normalised gold, else 0.0."""
    gold_key = _em_key(gold, lang)
    if not gold_key:
        return 0.0
    return 1.0 if _em_key(prediction, lang) == gold_key else 0.0


def f1_score(prediction: str, gold: str, lang: str = "en") -> float:
    """Multiset token F1 (SQuAD-style) over language-specific tokens."""
    from collections import Counter

    pred_tokens = tokenize(prediction, lang)
    gold_tokens = tokenize(gold, lang)
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_tokens)
    recall = n_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def max_em(prediction: str, golds: Sequence[str], lang: str = "en") -> float:
    """Best EM over several acceptable gold answers."""
    return max((em_score(prediction, g, lang) for g in golds), default=0.0)


def max_f1(prediction: str, golds: Sequence[str], lang: str = "en") -> float:
    """Best token F1 over several acceptable gold answers."""
    return max((f1_score(prediction, g, lang) for g in golds), default=0.0)


# ---------------------------------------------------------------------------
# ROUGE-L (LCS-based, Lin 2004)
# ---------------------------------------------------------------------------
def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token sequences.

    Iterative dynamic programming with a rolling row, so memory is O(|b|)
    rather than O(|a| * |b|) -- the answers here are short, but the function is
    also used on whole responses.
    """
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l_score(
    prediction: str, gold: str, lang: str = "en", beta: float = 1.0,
    granularity: str = "token",
) -> float:
    """ROUGE-L F-measure over the units of ``granularity`` (Lin 2004).

    ROUGE-L scores the longest common subsequence of prediction and gold, so it
    rewards partial span recovery that exact match and (to a lesser extent)
    token F1 both discard. That is the metric a reviewer asks for when strict
    EM is near zero for a scriptio continua language, and it is the reason it is
    implemented here with the same tokenizer as :func:`f1_score` rather than
    with a whitespace split: on Chinese a whitespace split would compare whole
    Han runs and reproduce the very artefact ROUGE-L is meant to diagnose.

    ``granularity`` selects the comparison units:

    ``"token"``
        the language-aware tokens of :func:`tokenize` (jieba for ``zh``, word
        segmentation for ``vi``). This is the variant comparable with
        :func:`f1_score`.
    ``"char"``
        accent-folded, whitespace-free characters. This is the standard
        granularity for Chinese, where a word segmenter applied to a *wrong*
        span can differ from the gold segmentation for reasons that have nothing
        to do with the span, so character units isolate span recovery.

    ``beta = 1.0`` is the balanced F-measure; ``beta`` weights recall, so
    ``beta > 1`` is the recall-oriented variant used in summarisation.
    """
    if granularity not in ("token", "char"):
        raise ValueError(f"granularity must be 'token' or 'char', got {granularity!r}")
    if granularity == "char":
        pred_units = _char_units(prediction, lang)
        gold_units = _char_units(gold, lang)
    else:
        pred_units = tokenize(prediction, lang)
        gold_units = tokenize(gold, lang)
    if not pred_units or not gold_units:
        return 0.0
    lcs = lcs_length(pred_units, gold_units)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_units)
    recall = lcs / len(gold_units)
    b2 = float(beta) ** 2
    denom = recall + b2 * precision
    if denom <= 0.0:
        return 0.0
    return (1.0 + b2) * precision * recall / denom


def max_rouge_l(prediction: str, golds: Sequence[str], lang: str = "en",
                beta: float = 1.0, granularity: str = "token") -> float:
    """Best ROUGE-L over several acceptable gold answers."""
    return max((rouge_l_score(prediction, g, lang, beta, granularity)
                for g in golds), default=0.0)


def evaluate_predictions(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    lang: str = "en",
) -> Dict[str, object]:
    """Mean EM / F1 over a split, plus the tokenizer backend actually used.

    ``references`` is a sequence of *lists* of acceptable answers (a list with
    one element for the single-gold case), matching the SQuAD convention.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions/references length mismatch: "
            f"{len(predictions)} vs {len(references)}"
        )
    n = len(predictions)
    if n == 0:
        return {"n": 0, "EM": 0.0, "F1": 0.0, "ROUGE_L": 0.0, "ROUGE_L_char": 0.0,
                "lang": lang, "tokenizer": tokenizer_backend(lang)}
    ems = [max_em(p, refs, lang) for p, refs in zip(predictions, references)]
    f1s = [max_f1(p, refs, lang) for p, refs in zip(predictions, references)]
    rouges = [max_rouge_l(p, refs, lang) for p, refs in zip(predictions, references)]
    rouge_chars = [max_rouge_l(p, refs, lang, 1.0, "char")
                   for p, refs in zip(predictions, references)]
    return {
        "n": n,
        "EM": round(sum(ems) / n, 6),
        "F1": round(sum(f1s) / n, 6),
        "ROUGE_L": round(sum(rouges) / n, 6),
        "ROUGE_L_char": round(sum(rouge_chars) / n, 6),
        "lang": lang,
        "tokenizer": tokenizer_backend(lang),
    }


