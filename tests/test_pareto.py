"""Unit tests for scripts/pareto_sweep.py (pure frontier logic; no torch)."""
import unittest

from scripts.pareto_sweep import (
    build_grid,
    dominates,
    enrich,
    evaluate_grid,
    pareto_frontier,
    point_key,
)


class TestGrid(unittest.TestCase):
    def test_cartesian_product(self):
        grid = build_grid([0.0, 1.0], [0.0, 0.5, 1.0])
        self.assertEqual(len(grid), 6)
        self.assertEqual(grid[0], {"gamma": 0.0, "alpha": 0.0})

    def test_point_key_is_stable(self):
        self.assertEqual(point_key(1.0, 0.5), "g1_a0.5")
        self.assertEqual(point_key(0.0, 0.0), "g0_a0")


class TestDominance(unittest.TestCase):
    def test_strict_dominance(self):
        a = {"F1": 0.5, "Refusal_F1": 0.4}
        b = {"F1": 0.4, "Refusal_F1": 0.3}
        self.assertTrue(dominates(a, b, ["F1", "Refusal_F1"]))
        self.assertFalse(dominates(b, a, ["F1", "Refusal_F1"]))

    def test_trade_off_does_not_dominate(self):
        a = {"F1": 0.5, "Refusal_F1": 0.2}
        b = {"F1": 0.3, "Refusal_F1": 0.6}
        self.assertFalse(dominates(a, b, ["F1", "Refusal_F1"]))
        self.assertFalse(dominates(b, a, ["F1", "Refusal_F1"]))

    def test_equal_vectors_do_not_dominate(self):
        a = {"F1": 0.5, "Refusal_F1": 0.5}
        self.assertFalse(dominates(a, dict(a), ["F1", "Refusal_F1"]))

    def test_minimise_direction(self):
        a = {"AURC": 0.1}
        b = {"AURC": 0.2}
        self.assertTrue(dominates(a, b, ["AURC"], maximize=False))


class TestFrontier(unittest.TestCase):
    def test_keeps_trade_off_points(self):
        points = [
            {"F1": 0.5, "Refusal_F1": 0.2},  # frontier (best F1)
            {"F1": 0.3, "Refusal_F1": 0.6},  # frontier (best refusal)
            {"F1": 0.2, "Refusal_F1": 0.2},  # dominated
        ]
        front = pareto_frontier(points, ["F1", "Refusal_F1"])
        self.assertEqual(sorted(front), [0, 1])

    def test_single_point_is_frontier(self):
        self.assertEqual(pareto_frontier([{"F1": 0.1}], ["F1"]), [0])

    def test_all_identical_are_kept(self):
        points = [{"F1": 0.4}, {"F1": 0.4}]
        self.assertEqual(pareto_frontier(points, ["F1"]), [0, 1])


class TestEnrichAndGrid(unittest.TestCase):
    def test_enrich_adds_h_macro(self):
        m = enrich({"F1": 0.5, "Refusal_F1": 0.5})
        self.assertAlmostEqual(m["H_Macro"], 0.5, places=6)

    def test_enrich_zero_when_one_axis_zero(self):
        self.assertEqual(enrich({"F1": 0.5, "Refusal_F1": 0.0})["H_Macro"], 0.0)

    def test_evaluate_grid_skips_missing(self):
        grid = build_grid([0.0, 1.0], [0.0])
        results = {"g0_a0": {"F1": 0.3, "Refusal_F1": 0.3}}
        rows = evaluate_grid(grid, results)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["key"], "g0_a0")
        self.assertIn("H_Macro", rows[0]["metrics"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
