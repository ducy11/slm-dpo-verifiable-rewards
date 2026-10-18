"""Unit tests for ``evaluation/generate_multiseed_ablation_table.py``."""
import json
import os
import tempfile
import unittest

from evaluation.generate_multiseed_ablation_table import (
    ARMS,
    COLUMNS,
    main as table_main,
    markers_for,
    mean_std,
    render,
)


class TestMeanStd(unittest.TestCase):
    def test_sample_std_uses_ddof_one(self):
        mean, std = mean_std([0.211, 0.205, 0.216])
        self.assertAlmostEqual(mean, 0.2106666667, places=6)
        # sample std (ddof=1) of [0.211, 0.205, 0.216] is 0.005507...
        self.assertAlmostEqual(std, 0.00550757, places=6)

    def test_single_seed_has_zero_std(self):
        self.assertEqual(mean_std([0.217]), (0.217, 0.0))

    def test_empty_is_zero(self):
        self.assertEqual(mean_std([]), (0.0, 0.0))


class TestMarkers(unittest.TestCase):
    def test_markers_only_for_significant_metrics(self):
        comparison = {
            "comparisons": {
                "EM": {"marker": ""},
                "F1": {"marker": "**"},
                "Refusal_F1": {"marker": ""},
            }
        }
        self.assertEqual(markers_for(comparison), {"F1": "**"})

    def test_none_comparison_is_empty(self):
        self.assertEqual(markers_for(None), {})


class TestRender(unittest.TestCase):
    def setUp(self):
        self.payload = {
            "seeds": [42, 1337, 2024],
            "results": {
                "vanilla_dpo": {
                    "42": {"EM": 0.211, "Acc": 0.371, "F1": 0.360,
                           "Refusal_P": 0.438, "Refusal_R": 0.189, "Refusal_F1": 0.264},
                    "1337": {"EM": 0.205, "Acc": 0.365, "F1": 0.352,
                             "Refusal_P": 0.430, "Refusal_R": 0.180, "Refusal_F1": 0.255},
                    "2024": {"EM": 0.216, "Acc": 0.375, "F1": 0.365,
                             "Refusal_P": 0.440, "Refusal_R": 0.195, "Refusal_F1": 0.270},
                },
                "margin_only": {
                    "42": {"EM": 0.217, "Acc": 0.389, "F1": 0.372,
                           "Refusal_P": 0.389, "Refusal_R": 0.126, "Refusal_F1": 0.191},
                    "1337": {"EM": 0.213, "Acc": 0.383, "F1": 0.368,
                             "Refusal_P": 0.380, "Refusal_R": 0.120, "Refusal_F1": 0.184},
                    "2024": {"EM": 0.220, "Acc": 0.392, "F1": 0.375,
                             "Refusal_P": 0.395, "Refusal_R": 0.130, "Refusal_F1": 0.196},
                },
                "margin_nll": {
                    "42": {"EM": 0.177, "Acc": 0.354, "F1": 0.321,
                           "Refusal_P": 0.484, "Refusal_R": 0.405, "Refusal_F1": 0.441},
                    "1337": {"EM": 0.180, "Acc": 0.358, "F1": 0.325,
                             "Refusal_P": 0.480, "Refusal_R": 0.400, "Refusal_F1": 0.436},
                    "2024": {"EM": 0.174, "Acc": 0.350, "F1": 0.318,
                             "Refusal_P": 0.488, "Refusal_R": 0.410, "Refusal_F1": 0.446},
                },
            },
        }

    def test_every_arm_and_column_present(self):
        table = render(self.payload, {})
        self.assertIn("\\toprule", table)
        self.assertIn("\\bottomrule", table)
        for label, _arm in ARMS:
            self.assertIn(label, table)
        for name, _metric in COLUMNS:
            self.assertIn(name, table)

    def test_cells_are_mean_pm_std(self):
        table = render(self.payload, {})
        # vanilla EM mean = 0.210666.., std = 0.005507.. -> "0.211 $\pm$ 0.006"
        self.assertIn("0.211 $\\pm$ 0.006", table)

    def test_markers_are_appended_to_the_right_row(self):
        table = render(self.payload, {"margin_only": {"EM": "*"}})
        margin_row = [ln for ln in table.splitlines() if ln.startswith("Margin-only")][0]
        vanilla_row = [ln for ln in table.splitlines() if ln.startswith("Vanilla DPO")][0]
        self.assertIn("*", margin_row)
        self.assertNotIn("*", vanilla_row)

    def test_column_count_matches_header(self):
        table = render(self.payload, {})
        header = [ln for ln in table.splitlines() if ln.startswith("Setting")][0]
        self.assertEqual(header.count("&"), len(COLUMNS))
        for label, _arm in ARMS:
            row = [ln for ln in table.splitlines() if ln.startswith(label)][0]
            self.assertEqual(row.count("&"), len(COLUMNS))


class TestCli(unittest.TestCase):
    def test_writes_file(self):
        payload = {
            "seeds": [42],
            "results": {"vanilla_dpo": {"42": {k: 0.1 for _n, k in COLUMNS}}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "ablation_per_seed.json")
            out = os.path.join(tmp, "latex", "multiseed_ablation.tex")
            with open(src, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            import sys
            argv = sys.argv
            sys.argv = ["prog", "--results", src, "--output", out]
            try:
                rc = table_main()
            finally:
                sys.argv = argv
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out))
            with open(out, "r", encoding="utf-8") as fh:
                self.assertIn("Vanilla DPO", fh.read())


if __name__ == "__main__":
    unittest.main()
