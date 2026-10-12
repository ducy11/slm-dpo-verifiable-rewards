"""
Utility helpers for reading/writing record-oriented data files.

Supports both JSON array (``.json``) and JSON Lines (``.jsonl``) formats.
Format is auto-detected from the file extension so existing ``.json`` files
keep working while new data can be written as streaming-friendly ``.jsonl``.
"""
import json
import logging
import os
import random
from typing import Any, Dict, Iterable, List, Optional


#: Logger for determinism advisories. Named (not the root logger) so callers and
#: tests can attach a handler / assert on records without touching logging config.
DETERMINISM_LOGGER_NAME = "slm.determinism"
_LOG = logging.getLogger(DETERMINISM_LOGGER_NAME)


def _env_flag(name: str) -> bool:
    """True when env var ``name`` is set to a truthy value (1/true/yes/on)."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _is_jsonl(path: str) -> bool:
    return path.lower().endswith(".jsonl")


def set_global_seed(
    seed: int,
    deterministic: bool = False,
    allow_non_deterministic_fallback: Optional[bool] = None,
) -> Dict[str, Any]:
    """Seed every RNG that affects a training or evaluation run.

    The baseline pipeline seeded nothing but ``torch.manual_seed`` inside the
    *data-generation* script, so two runs of the same config were not
    reproducible and a single number could not be interpreted. This helper
    seeds Python, NumPy and PyTorch (CPU + all CUDA devices) from one value.

    ``deterministic`` additionally forces cuDNN into deterministic mode and asks
    PyTorch for deterministic kernels. That is slower -- a **10-30 % GPU
    throughput overhead** is typical -- and some operations have *no*
    deterministic implementation at all.

    Safety over strictness
    ----------------------
    ``torch.use_deterministic_algorithms(True, warn_only=True)`` is used so such
    an operation emits a **warning that names the op** instead of a fatal
    ``RuntimeError`` that would kill a long training run mid-epoch. Set
    ``allow_non_deterministic_fallback=True`` (or ``ALLOW_NON_DETERMINISTIC_FALLBACK=1``)
    to also un-deduplicate those warnings (``torch.set_warn_always``) and route
    them through ``logging`` so every non-deterministic fallback is recorded.
    ``CUBLAS_WORKSPACE_CONFIG`` is set (never overwritten) because
    ``torch.use_deterministic_algorithms`` requires it before the first cuBLAS
    handle is created.

    Torch/NumPy are imported lazily so this module stays importable (and
    unit-testable) on a CPU-only machine with neither installed.

    Returns a small status dict describing what was actually applied, which the
    training script prints and tests assert on.
    """
    if allow_non_deterministic_fallback is None:
        allow_non_deterministic_fallback = _env_flag("ALLOW_NON_DETERMINISTIC_FALLBACK")

    status: Dict[str, Any] = {
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "allow_non_deterministic_fallback": bool(allow_non_deterministic_fallback),
        "torch": False,
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
        "use_deterministic_algorithms": None,
    }

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy always present in practice
        pass

    try:
        import torch
    except ImportError:  # pragma: no cover - torch always present in practice
        _LOG.info("torch not installed: seeded Python/NumPy RNGs only")
        return status

    status["torch"] = True
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if not deterministic:
        return status

    # ---- Full determinism ------------------------------------------------
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    status["cudnn_deterministic"] = True
    status["cudnn_benchmark"] = False

    _LOG.warning(
        "Full determinism enabled: cuDNN deterministic kernels + "
        "torch.use_deterministic_algorithms(True, warn_only=True). Expect a "
        "~10-30%% GPU throughput overhead; unset DETERMINISTIC=1 to disable."
    )

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        status["use_deterministic_algorithms"] = "warn_only"
    except TypeError:
        # Older torch without the warn_only kwarg: keep strict mode rather than
        # silently dropping the guarantee.
        try:
            torch.use_deterministic_algorithms(True)
            status["use_deterministic_algorithms"] = "strict"
        except Exception:  # pragma: no cover - very old torch
            status["use_deterministic_algorithms"] = "unavailable"
    except Exception:  # pragma: no cover - defensive
        status["use_deterministic_algorithms"] = "unavailable"

    if allow_non_deterministic_fallback:
        # Report *every* fallback (PyTorch de-duplicates identical warnings by
        # default) and route Python warnings into logging so the operator/CI log
        # records exactly which ops fell back to a non-deterministic kernel.
        try:
            torch.set_warn_always(True)
        except Exception:  # pragma: no cover - older torch
            pass
        try:
            logging.captureWarnings(True)
        except Exception:  # pragma: no cover - defensive
            pass
        _LOG.warning(
            "ALLOW_NON_DETERMINISTIC_FALLBACK=1: operations without a "
            "deterministic kernel will fall back instead of aborting, and "
            "PyTorch will log each one (e.g. 'aten::... does not have a "
            "deterministic implementation'). Results stay bit-reproducible "
            "wherever a deterministic kernel exists and are merely non-exact "
            "for the flagged ops."
        )

    return status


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