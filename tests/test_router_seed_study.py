"""Tests for the multi-seed abstention-head study (Table 3 seed caveat)."""
from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch

from evaluation.calibration import sigmoid
from scripts import router_seed_study as rl
from scripts.router_seed_study import (
    DEFAULT_SEEDS,
    LANG_ORDER,
    _operating_point,
    mean_std,
)


class _StubRouter(torch.nn.Module):
    """Two-head stub with abstention logits ``z0 = w0*h``, ``z1 = w1*h + b``.

    The language head is unused by the calibration helpers, so it returns zeros;
    making the abstention logits depend on the input lets a test build a head that
    separates perfectly and check the calibrated operating points analytically.
    """

    def __init__(self, w1: float = 1.0, w0: float = 0.0, b: float = 0.0) -> None:
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.tensor(float(w1)))
        self.w0 = torch.nn.Parameter(torch.tensor(float(w0)))
        self.b = torch.nn.Parameter(torch.tensor(float(b)))

    def forward(self, hidden):
        n = int(hidden.shape[0])
        h = hidden[:, 0]
        return torch.zeros(n, 3), torch.stack(
            [self.w0 * h, self.w1 * h + self.b], dim=1)


def _split(values, lang_labels, abstain_labels):
    """``(hidden, lang, abstain)`` where ``hidden[:,0]`` carries ``values``."""
    hidden = torch.zeros(len(values), 4)
    hidden[:, 0] = torch.tensor([float(v) for v in values])
    return hidden, list(lang_labels), list(abstain_labels)


class TestLogitDiff:
    def test_returns_z1_minus_z0_per_row(self):
        router = _StubRouter(w1=2.0, w0=0.0, b=0.5)
        hidden, _, _ = _split([1.0, -1.0, 0.0], [0, 0, 0], [0, 0, 0])
        assert rl.logit_diff(router, hidden) == [2.5, -1.5, 0.5]

    def test_uses_the_difference_not_a_single_logit(self):
        # A common component must cancel: z0 == z1 gives a flat score even though
        # neither logit is zero, which is the bug ``calibrate_router`` used to have.
        hidden, _, _ = _split([1.0, 2.0], [0, 0], [0, 0])
        assert rl.logit_diff(_StubRouter(w1=1.0, w0=1.0), hidden) == [0.0, 0.0]
        assert rl.logit_diff(_StubRouter(w1=1.0, w0=0.0), hidden) == [1.0, 2.0]

    def test_is_a_probability_after_sigmoid(self):
        router = _StubRouter(w1=1.0, w0=0.0, b=0.0)
        hidden, _, _ = _split([10.0, -10.0], [0, 0], [0, 0])
        d = rl.logit_diff(router, hidden)
        assert sigmoid(d[0]) > 0.99
        assert sigmoid(d[1]) < 0.01


def _perfect_split():
    # Abstain exactly when h > 0, with one negative and one positive per language
    # in both splits (a language with no positives has an undefined recall).
    val = _split([-3.0, -2.0, -1.0, 3.0, 2.0, 1.0], [0, 1, 2, 0, 1, 2],
                 [0, 0, 0, 1, 1, 1])
    test = _split([-3.0, -2.0, -1.0, 3.0, 2.0, 1.0], [0, 1, 2, 0, 1, 2],
                  [0, 0, 0, 1, 1, 1])
    return val, test


class TestCalibrateAndScore:
    def test_reports_the_three_operating_points_per_language(self):
        val, test = _perfect_split()
        out = rl.calibrate_and_score(_StubRouter(), val, test)
        assert set(out["per_language"]) == set(LANG_ORDER)
        assert set(out["test"]) == set(LANG_ORDER)
        for lang in LANG_ORDER:
            assert set(out["test"][lang]) == {
                "n", "tau_0.5", "global_calibrated", "per_language_calibrated"}
            for key in ("tau_0.5", "global_calibrated",
                        "per_language_calibrated"):
                assert set(out["test"][lang][key]) == {
                    "tau", "abstain_rate", "precision", "recall", "f1"}

    def test_calibration_hits_the_tpr_target_on_a_separating_head(self):
        # The threshold is fitted at TPR = 0.95, so a separating head must flag
        # every positive on test and refuse at least as much as tau = 0.5 does.
        val, test = _perfect_split()
        out = rl.calibrate_and_score(_StubRouter(), val, test)
        for lang in LANG_ORDER:
            row = out["test"][lang]
            assert row["per_language_calibrated"]["recall"] == pytest.approx(1.0)
            assert (row["per_language_calibrated"]["abstain_rate"]
                    >= row["tau_0.5"]["abstain_rate"])

    def test_global_and_per_language_thresholds_are_reported(self):
        val, test = _perfect_split()
        out = rl.calibrate_and_score(_StubRouter(), val, test)
        assert "global_tau" in out and "global_temperature" in out
        for lang in LANG_ORDER:
            assert "tau" in out["per_language"][lang]
            assert "temperature" in out["per_language"][lang]

    def test_missing_language_rows_are_skipped_not_fatal(self):
        val = _split([-2.0, 2.0], [0, 0], [0, 1])
        test = _split([-2.0, 2.0], [0, 0], [0, 1])
        out = rl.calibrate_and_score(_StubRouter(), val, test)
        assert set(out["test"]) == {"vi"}

    def test_threshold_convention_matches_the_scorer(self):
        # ``threshold_for_tpr`` counts a positive at ``score >= thr`` while
        # ``operating_point`` flags at ``score > tau``; if the two disagreed, a
        # threshold fitted at TPR 0.95 would not deliver 0.95.
        from evaluation.calibration import threshold_for_tpr
        scores = [0.9, 0.9, 0.9, 0.1, 0.1]      # tie at the ROC threshold
        labels = [1, 1, 0, 0, 1]
        tau = threshold_for_tpr(scores, labels, 1.0)["tau"]
        flagged = [i for i, s in enumerate(scores) if s > tau]
        tpr = sum(1 for i in flagged if labels[i] == 1) / sum(labels)
        assert tpr == pytest.approx(1.0)


class TestMeanStd:
    def test_single_value_has_zero_std(self):
        out = mean_std([0.5])
        assert out == {"mean": 0.5, "std": 0.0, "n": 1}

    def test_sample_std_uses_n_minus_one(self):
        # Population std of [1, 2, 3] is sqrt(2/3) ~ 0.4714; the sample std is 1.0.
        out = mean_std([1.0, 2.0, 3.0])
        assert out["mean"] == pytest.approx(2.0)
        assert out["std"] == pytest.approx(1.0)
        assert out["n"] == 3

    def test_identical_values_have_zero_std(self):
        out = mean_std([0.7, 0.7, 0.7, 0.7])
        assert out["std"] == 0.0
        assert out["n"] == 4

    def test_empty_input_is_safe(self):
        assert mean_std([]) == {"mean": 0.0, "std": 0.0, "n": 0}


class TestOperatingPoint:
    def test_perfect_separation(self):
        out = _operating_point([0.9, 0.8, 0.1, 0.05], [1, 1, 0, 0])
        assert out == {"abstain_rate": 0.5, "precision": 1.0,
                       "recall": 1.0, "f1": 1.0}

    def test_no_flags_gives_zero_f1_not_a_crash(self):
        # The Vietnamese failure mode: nothing crosses tau, so recall is undefined
        # and must collapse to 0 rather than raise ZeroDivisionError.
        out = _operating_point([0.1, 0.2, 0.3], [1, 1, 0])
        assert out["abstain_rate"] == 0.0
        assert out["precision"] == 0.0
        assert out["recall"] == 0.0
        assert out["f1"] == 0.0

    def test_threshold_is_strict_greater_than(self):
        # A probability exactly equal to tau must not be flagged.
        assert _operating_point([0.5], [1])["abstain_rate"] == 0.0
        assert _operating_point([0.50001], [1])["abstain_rate"] == 1.0

    def test_false_positives_lower_precision(self):
        out = _operating_point([0.9, 0.9, 0.9, 0.9], [1, 0, 0, 0])
        assert out["precision"] == pytest.approx(0.25)
        assert out["recall"] == 1.0
        assert out["f1"] == pytest.approx(0.4)


class TestSeedConfig:
    def test_five_seeds_including_the_paper_seed(self):
        assert len(DEFAULT_SEEDS) == 5
        assert DEFAULT_SEEDS[0] == 42

    def test_language_order_matches_the_label_encoding(self):
        assert LANG_ORDER == ("vi", "en", "zh")


class TestArtifact:
    def test_committed_artifact_has_mean_std_for_every_metric(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "results", "router_seed_study.json")
        if not os.path.exists(path):
            pytest.skip("results/router_seed_study.json not generated")
        with open(path, encoding="utf-8") as fh:
            blob = json.load(fh)
        for key in ("train_auroc", "val_auroc", "test_auroc", "gap_train_val",
                    "language_accuracy"):
            assert blob[key]["n"] == len(blob["seeds"]), key
            assert blob[key]["std"] >= 0.0, key
        # Language routing is a function of frozen hidden states: no seed variance.
        assert blob["language_accuracy"]["std"] == 0.0
        assert blob["language_accuracy"]["mean"] == 1.0
        # The regularised gap must beat the 0.1500 single-seed baseline's mean.
        assert blob["gap_train_val"]["mean"] < 0.15
        for lang in LANG_ORDER:
            assert lang in blob["per_language"]
