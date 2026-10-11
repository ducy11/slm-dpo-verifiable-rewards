"""
Utility helpers for reading/writing record-oriented data files.

Supports both JSON array (``.json``) and JSON Lines (``.jsonl``) formats.
Format is auto-detected from the file extension so existing ``.json`` files
keep working while new data can be written as streaming-friendly ``.jsonl``.
"""
import json
import os
from typing import Any, Iterable, List


def _is_jsonl(path: str) -> bool:
    return path.lower().endswith(".jsonl")


def read_records(path: str) -> List[dict]:
    """Read a list of JSON records from a ``.json`` or ``.jsonl`` file.

    - ``.json``  : a single JSON array of objects.
    - ``.jsonl`` : one JSON object per line (blank lines are skipped).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    if _is_jsonl(path):
        records: List[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_no} in '{path}': {exc}"
                    ) from exc
        return records

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_records(path: str, records: Iterable[dict], indent: int = 2) -> None:
    """Write records to a ``.json`` or ``.jsonl`` file.

    - ``.json``  : pretty-printed JSON array (``indent``).
    - ``.jsonl`` : one compact JSON object per line (streaming-friendly).
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    if _is_jsonl(path):
        with open(path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return

    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(records), f, ensure_ascii=False, indent=indent)