"""
Utility helpers for reading/writing record-oriented data files.

Supports both JSON array (``.json``) and JSON Lines (``.jsonl``) formats.
Format is auto-detected from the file extension so existing ``.json`` files
keep working while new data can be written as streaming-friendly ``.jsonl``.
"""
import json
import os
import random
from typing import Any, Iterable, List


def _is_jsonl(path: str) -> bool:
    return path.lower().endswith(".jsonl")


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG that affects a training or evaluation run.

    The baseline pipeline seeded nothing but ``torch.manual_seed`` inside the
    *data-generation* script, so two runs of the same config were not
    reproducible and a single number could not be interpreted. This helper
    seeds Python, NumPy and PyTorch (CPU + all CUDA devices) from one value.

    ``deterministic`` additionally forces cuDNN into deterministic mode and asks
    PyTorch for deterministic kernels. That is slower and can raise for
    operations with no deterministic implementation, so ``warn_only=True`` is
    used: a run stays reproducible where the kernel allows it instead of
    aborting. ``CUBLAS_WORKSPACE_CONFIG`` is set (not overwritten) because
    ``torch.use_deterministic_algorithms`` requires it before the first cuBLAS
    handle is created.

    Torch/NumPy are imported lazily so this module stays importable (and
    unit-testable) on a CPU-only machine with neither installed.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy always present in practice
        pass

    try:
        import torch
    except ImportError:  # pragma: no cover - torch always present in practice
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - older torch without warn_only
            pass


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