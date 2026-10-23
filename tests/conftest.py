"""Public-checkout guard for the tests that exercise the internal sweep code.

``scripts/`` is deliberately not published (see section 8 of .gitignore): it holds
the sweep drivers, the debugging helpers and the manuscript tooling, none of which
is needed to read or consume the released artefacts.  The test suite, however, grew
around that code, so in a checkout without ``scripts/``:

* the ten modules that import it at module level cannot even be collected, and
  pytest would report them as errors -- they are ignored here;
* the two modules that import it inside a test would error at run time -- those
  tests are skipped here.

Both lists are exact: every other test in this directory runs in a public
checkout, so a skip here means "this test needs unpublished code", never "this
test is broken".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
#: Presence of the directory decides, but the override lets CI exercise the
#: public-checkout path on an internal machine (SOICT_SCRIPTS_PUBLISHED=0).
_override = os.environ.get("SOICT_SCRIPTS_PUBLISHED")
SCRIPTS_PUBLISHED = ((_override != "0") if _override in ("0", "1")
                     else (REPO / "scripts").is_dir())

#: imported at module level -> a collection error without scripts/
NEEDS_SCRIPTS_AT_IMPORT = (
    "test_ablation_point1",
    "test_calibration_audits",
    "test_faithfulness_probe",
    "test_multiseed_ablation_eval",
    "test_pareto",
    "test_pareto_points",
    "test_rouge_l_ablation",
    "test_router_seed_study",
    "test_statistical_evaluation",
    "test_verify_stage1_artifacts",
)

#: imported inside a test -> collects, then errors without scripts/
NEEDS_SCRIPTS_AT_RUNTIME = (
    "test_ablation_point1",
    "test_hidden_pooling",
    "test_vr_dpo_trainer",
)

if not SCRIPTS_PUBLISHED:
    collect_ignore = [f"{name}.py" for name in NEEDS_SCRIPTS_AT_IMPORT]

    def pytest_runtest_setup(item):
        """Skip the lazily-importing tests instead of letting them error."""
        module = getattr(item, "module", None)
        name = Path(getattr(module, "__file__", "")).stem
        if name in NEEDS_SCRIPTS_AT_RUNTIME:
            pytest.skip(f"{name} needs the unpublished scripts/ tree")


def pytest_report_header(config):
    """Say which mode the suite is running in, so the count is never a mystery."""
    if SCRIPTS_PUBLISHED:
        return "scripts/ present: the full suite runs (internal checkout)"
    return (f"scripts/ not published: {len(NEEDS_SCRIPTS_AT_IMPORT)} modules ignored, "
            f"{len(set(NEEDS_SCRIPTS_AT_RUNTIME))} skipped (public checkout)")


# The repository root must be importable for `from src...` / `from evaluation...`
# even when pytest is invoked as a console script rather than `python -m pytest`.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
