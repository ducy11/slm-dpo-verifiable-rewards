"""Tests for the multi-seed abstention-head study (Table 3 seed caveat)."""
from __future__ import annotations

import json
import os
import tempfile

import pytest

from scripts.router_seed_study import DEFAULT_SEEDS, LANG_ORDER, _operating_point, mean_std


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
