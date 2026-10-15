r"""
Tokenizer fertility of the 0.5B backbone on the three test languages.

Why this module exists
----------------------
The paper reports that Chinese span extraction is "negligible" and that
Vietnamese abstention is "near chance", but it never measured *why* the
extraction side is hard. A 151,936-token SentencePiece vocabulary is trained
mostly on English, so a Vietnamese answer with diacritics or a Chinese answer in
Han characters is fragmented into many more tokens than the same content in
English. Exact-match and token-F1 are computed over those fragments, so the
tokenizer sets an upper bound on the achievable span metrics.

This module measures that bound directly: tokens per character and tokens per
whitespace word for the gold answers of each test split, the share of gold
answers that collapse to a single token, and the token-length distribution.

Usage
-----
    python -m evaluation.tokenizer_fertility
    python -m evaluation.tokenizer_fertility --output results/tokenizer_fertility.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Sequence

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

#: (split name, test jsonl, language)
SPLITS: Sequence[tuple] = (
    ("ViQuAD", "data/preference/dpo_test.jsonl", "vi"),
    ("SQuAD", "data/preference/squad_dpo_test.jsonl", "en"),
    ("DuReader", "data/preference/zh_dpo_test.jsonl", "zh"),
)


def load_answers(path: str, answerable_only: bool = True) -> List[str]:
    """Gold answer strings of one split (the ``chosen`` field)."""
    rows: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if answerable_only and rec.get("is_impossible"):
                continue
            chosen = str(rec.get("chosen", "")).strip()
            if chosen:
                rows.append(chosen)
    return rows


def _percentile(sorted_values: List[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return float(sorted_values[idx])


def fertility(texts: Sequence[str], tokenizer: Any) -> Dict[str, Any]:
    """Token counts for one language, plus normalisers and the token histogram."""
    n = len(texts)
    if n == 0:
        return {"n": 0}

    token_counts: List[int] = []
    char_counts: List[int] = []
    word_counts: List[int] = []
    for text in texts:
        token_counts.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
        char_counts.append(len(text))
        # Whitespace words: meaningful for English/Vietnamese, and for Chinese it
        # degenerates to "one word per run of Han characters", which is itself the
        # reason a whitespace tokenizer collapses Chinese -- so it is reported.
        word_counts.append(len(text.split()))

    total_tokens = sum(token_counts)
    total_chars = sum(char_counts) or 1
    total_words = sum(word_counts) or 1
    single = sum(1 for c in token_counts if c == 1)
    ordered = sorted(token_counts)

    return {
        "n": n,
        "tokens_total": total_tokens,
        "chars_total": total_chars,
        "words_total": sum(word_counts),
        "tokens_per_char": round(total_tokens / total_chars, 4),
        "tokens_per_word": round(total_tokens / total_words, 4),
        "mean_tokens_per_answer": round(total_tokens / n, 3),
        "median_tokens_per_answer": _percentile(ordered, 0.5),
        "p90_tokens_per_answer": _percentile(ordered, 0.9),
        "max_tokens_per_answer": float(ordered[-1]) if ordered else 0.0,
        "pct_single_token": round(100.0 * single / n, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--output", default="results/tokenizer_fertility.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"tokenizer: {args.model}  (vocab {tok.vocab_size})")
    print()

    report: Dict[str, Any] = {"model": args.model, "vocab_size": tok.vocab_size,
                              "splits": {}}
    header = ("split", "lang", "n", "tok/char", "tok/word", "mean tok",
              "% 1-token", "p90 tok")
    print("{:9s} {:5s} {:>4s} {:>9s} {:>9s} {:>9s} {:>10s} {:>8s}".format(*header))
    for name, path, lang in SPLITS:
        if not os.path.exists(path):
            print(f"{name:9s} (missing {path})")
            continue
        texts = load_answers(path)
        stats = fertility(texts, tok)
        stats["lang"] = lang
        stats["path"] = path
        report["splits"][name] = stats
        print("{:9s} {:5s} {:4d} {:9.4f} {:9.4f} {:9.3f} {:9.2f}% {:8.0f}".format(
            name, lang, stats["n"], stats["tokens_per_char"],
            stats["tokens_per_word"], stats["mean_tokens_per_answer"],
            stats["pct_single_token"], stats["p90_tokens_per_answer"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print()
    print(f"-> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
