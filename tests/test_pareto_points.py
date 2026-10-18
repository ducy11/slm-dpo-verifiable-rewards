"""Unit tests for ``scripts/pareto_points.py`` (CPU only)."""
import json
import os
import tempfile
import unittest

from scripts.pareto_points import ARM_TO_TAG, build, mean_std, parse_tag
from scripts.pareto_sweep import build_grid, evaluate_grid, pareto_frontier


class TestTagParsing(unittest.TestCase):
    def test_parses_integer_and_decimal_tags(self):
        self.assertEqual(parse_tag("g0_a1"), {"gamma": 0.0, "alpha": 1.0})
        self.assertEqual(parse_tag("g1_a0.25"), {"gamma": 1.0, "alpha": 0.25})
        self.assertEqual(parse_tag("g2_a1"), {"gamma": 2.0, "alpha": 1.0})

    def test_rejects_non_grid_names(self):
        for bad in ("margin_only", "g1", "a1", "g1_a"):
            with self.assertRaises(ValueError):
                parse_tag(bad)

    def test_ablation_arms_map_onto_the_grid(self):
        # uniform weighting == gamma 0, linear == power with gamma 1.
        self.assertEqual(ARM_TO_TAG["vanilla_dpo"], "g0_a0")
        self.assertEqual(ARM_TO_TAG["margin_only"], "g1_a0")
        self.assertEqual(ARM_TO_TAG["margin_nll"], "g1_a1")


class TestMeanStd(unittest.TestCase):
    def test_sample_std(self):
        out = mean_std([0.211, 0.205, 0.216])
        self.assertAlmostEqual(out["mean"], 0.2106666667, places=6)
        self.assertAlmostEqual(out["std"], 0.00550757, places=6)
        self.assertEqual(out["n"], 3)

    def test_single_value_has_zero_std(self):
        self.assertEqual(mean_std([0.5]), {"mean": 0.5, "std": 0.0, "n": 1})

    def test_none_values_are_dropped(self):
        out = mean_std([0.4, None, 0.6])  # type: ignore[list-item]
        self.assertAlmostEqual(out["mean"], 0.5)
        self.assertEqual(out["n"], 2)


def _write(tmp, name, payload):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


class TestBuild(unittest.TestCase):
    def _ablation(self, tmp):
        return _write(tmp, "ablation.json", {
            "seeds": [42, 1337],
            "results": {
                "vanilla_dpo": {
                    "42": {"EM": 0.211, "F1": 0.360, "Refusal_F1": 0.264},
                    "1337": {"EM": 0.205, "F1": 0.352, "Refusal_F1": 0.255},
                },
                "margin_only": {
                    "42": {"EM": 0.217, "F1": 0.372, "Refusal_F1": 0.191},
                    "1337": {"EM": 0.213, "F1": 0.368, "Refusal_F1": 0.184},
                },
                "margin_nll": {
                    "42": {"EM": 0.177, "F1": 0.321, "Refusal_F1": 0.441},
                    "1337": {"EM": 0.180, "F1": 0.325, "Refusal_F1": 0.436},
                },
            },
        })

    def test_merges_arms_into_grid_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            flat, summary = build([self._ablation(tmp)], ("EM", "F1", "Refusal_F1"))
        self.assertEqual(set(flat), {"g0_a0", "g1_a0", "g1_a1"})
        self.assertAlmostEqual(flat["g0_a0"]["F1"], 0.356)
        self.assertEqual(summary["g1_a0"]["n_seeds"], 2)
        self.assertEqual(summary["g1_a0"]["gamma"], 1.0)

    def test_second_source_adds_grid_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            swept = _write(tmp, "points_per_seed.json", {
                "seeds": [42],
                "results": {"g1_a0.5": {"42": {"EM": 0.20, "F1": 0.36,
                                               "Refusal_F1": 0.30}}},
            })
            flat, summary = build([self._ablation(tmp), swept],
                                  ("EM", "F1", "Refusal_F1"))
        self.assertIn("g1_a0.5", flat)
        self.assertEqual(summary["g1_a0.5"]["alpha"], 0.5)
        self.assertEqual(summary["g1_a0.5"]["n_seeds"], 1)

    def test_missing_input_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            flat, _ = build([os.path.join(tmp, "nope.json")], ("F1",))
        self.assertEqual(flat, {})

    def test_output_feeds_pareto_sweep(self):
        """The flat mapping must drive evaluate_grid + the dominance test."""
        with tempfile.TemporaryDirectory() as tmp:
            flat, _ = build([self._ablation(tmp)], ("EM", "F1", "Refusal_F1"))
        grid = build_grid([0.0, 1.0], [0.0, 1.0])
        evaluated = evaluate_grid(grid, flat)
        self.assertEqual(len(evaluated), 3)
        # H_Macro is added by pareto_sweep.enrich
        for row in evaluated:
            self.assertIn("H_Macro", row["metrics"])
        idx = pareto_frontier([r["metrics"] for r in evaluated],
                              ("F1", "Refusal_F1"))
        # All three are non-dominated: margin_only has the best F1, margin_nll
        # the best Refusal_F1, and vanilla beats margin_only on refusal while
        # losing on F1 -- which is exactly why the table needs a joint metric
        # rather than a single winner.
        keys = {evaluated[i]["key"] for i in idx}
        self.assertEqual(keys, {"g0_a0", "g1_a0", "g1_a1"})
        # The joint metric breaks the tie.
        h = {r["key"]: r["metrics"]["H_Macro"] for r in evaluated}
        self.assertGreater(h["g1_a1"], h["g0_a0"])


if __name__ == "__main__":
    unittest.main()
