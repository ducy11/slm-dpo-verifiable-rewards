r"""
How much of the 0.5B vocabulary can even represent Chinese?

``evaluation/tokenizer_fertility.py`` measures the *consequence* -- a Chinese answer
costs 2.7x more tokens per character than an English one. This module measures the
*cause* inside the vocabulary itself, so that Section 4.5 can state the claim as a
count instead of as an inference about what the model saw during pre-training:

* how many of the tokenizer's entries contain a Han character at all (and how many
  of those are single characters), and
* how many entries are pure ASCII.

Byte-level BPE makes the naive count wrong: Qwen stores ``中`` as the Latin-1
rendering of its UTF-8 bytes (``ä¸\xad``), so an ``isascii``/``isalpha`` scan reports
**zero** Han entries. The GPT-2 byte alphabet is inverted before classifying.

Usage
-----
    python -m evaluation.vocab_composition
    python -m evaluation.vocab_composition --output results/vocab_composition.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional, Sequence

from evaluation.tokenizer_fertility import SPLITS, fertility, load_answers

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def byte_level_alphabet() -> Dict[str, int]:
    """GPT-2 byte-level alphabet: printable character -> the byte it stands for."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    chars = printable[:]
    spare = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + spare)
            spare += 1
    return {chr(c): b for b, c in zip(printable, chars)}


def decode_token(token: str, decoder: Dict[str, int]) -> Optional[str]:
    """Undo byte-level encoding. ``None`` when the entry is not valid UTF-8."""
    try:
        return bytes(decoder[c] for c in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def has_han(text: str) -> bool:
    """CJK Unified Ideographs plus the extension-A block."""
    return any("\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf" for c in text)


def classify(token: str, decoder: Dict[str, int]) -> str:
    """One of ``han``/``ascii``/``other``/``undecodable`` for a vocabulary entry."""
    text = decode_token(token, decoder)
    if text is None:
        return "undecodable"
    if has_han(text):
        return "han"
    if all(ord(c) < 128 for c in text):
        return "ascii"
    return "other"


def composition(tokens: Sequence[str]) -> Dict[str, Any]:
    """Counts and percentages of a vocabulary by script class."""
    decoder = byte_level_alphabet()
    counts = {"han": 0, "ascii": 0, "other": 0, "undecodable": 0}
    han_single = 0
    for token in tokens:
        kind = classify(token, decoder)
        counts[kind] += 1
        if kind == "han" and len(decode_token(token, decoder) or "") == 1:
            han_single += 1
    total = len(tokens) or 1
    return {
        "vocab_entries": len(tokens),
        "han_containing": counts["han"],
        "han_containing_pct": round(100.0 * counts["han"] / total, 2),
        "han_single_character": han_single,
        "ascii_only": counts["ascii"],
        "ascii_only_pct": round(100.0 * counts["ascii"] / total, 2),
        "other_non_ascii": counts["other"],
        "other_non_ascii_pct": round(100.0 * counts["other"] / total, 2),
        "undecodable_bytes": counts["undecodable"],
        "undecodable_bytes_pct": round(100.0 * counts["undecodable"] / total, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--output", default="results/vocab_composition.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    comp = composition(list(tok.get_vocab().keys()))
    print(f"tokenizer: {args.model}")
    print(f"{comp['vocab_entries']} vocabulary entries")
    print(f"  Han-containing    : {comp['han_containing']:6d} "
          f"({comp['han_containing_pct']:.2f}%), "
          f"{comp['han_single_character']} of them single characters")
    print(f"  pure ASCII        : {comp['ascii_only']:6d} ({comp['ascii_only_pct']:.2f}%)")
    print(f"  other non-ASCII   : {comp['other_non_ascii']:6d} "
          f"({comp['other_non_ascii_pct']:.2f}%)")
    print(f"  undecodable bytes : {comp['undecodable_bytes']:6d} "
          f"({comp['undecodable_bytes_pct']:.2f}%)")
    print()

    report: Dict[str, Any] = {
        "model": args.model,
        "note": "Counts are over AutoTokenizer.get_vocab(); byte-level BPE entries "
                "are decoded before script classification.",
        "composition": comp,
        "splits": {},
    }
    print("{:9s} {:5s} {:>4s} {:>9s} {:>10s} {:>9s}".format(
        "split", "lang", "n", "tok/char", "chars/tok", "tok/word"))
    for name, path, lang in SPLITS:
        if not os.path.exists(path):
            print(f"{name:9s} (missing {path})")
            continue
        stats = fertility(load_answers(path), tok)
        stats["lang"] = lang
        stats["path"] = path
        # Characters per token is the reciprocal the paper quotes; keep it explicit.
        stats["chars_per_token"] = (round(stats["chars_total"] / stats["tokens_total"], 2)
                                    if stats.get("tokens_total") else 0.0)
        report["splits"][name] = stats
        print("{:9s} {:5s} {:4d} {:9.4f} {:10.2f} {:9.4f}".format(
            name, lang, stats["n"], stats["tokens_per_char"],
            stats["chars_per_token"], stats["tokens_per_word"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print()
    print(f"-> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
