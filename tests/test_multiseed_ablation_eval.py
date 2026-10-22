"""Unit tests for ``scripts/multiseed_ablation_eval.py``.

CPU-only: the module imports the metric code from
``evaluation.eval_ablation_point1`` (so a per-seed row is comparable with the
single-run table), but nothing here touches the GPU -- only the adapter-path
resolution, the canonical-schema merge and the contract with
``scripts/statistical_evaluation`` are exercised.
"""
import json
import os
import re
import tempfile
import unittest

from scripts.multiseed_ablation_eval import (
    ADAPTER_ROOT,
    ADAPTER_TMPL,
    ARMS,
    METRIC_BACKENDS,
    METRIC_MAP,
    adapter_dir,
    already_scored,
    arm_available,
    load_detail,
    load_payload,
    save_payload,
)
from scripts.statistical_evaluation import load_results, normalise, ordered_metrics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVER = os.path.join(REPO_ROOT, "scripts", "run_multiseed_ablation.sh")


class TestAdapterLayout(unittest.TestCase):
    def test_adapter_dir_matches_template(self):
        self.assertEqual(
            adapter_dir("margin_only", 42),
            "checkpoints/multiseed/margin_only_s42/final",
        )
        self.assertEqual(
            ADAPTER_TMPL.format(root=ADAPTER_ROOT, arm="vanilla_dpo", seed=1337),
            "checkpoints/multiseed/vanilla_dpo_s1337/final",
        )

    def test_adapter_root_is_overridable(self):
        """A per-language root keeps a Chinese replication out of the vi tree."""
        self.assertEqual(
            adapter_dir("margin_nll", 42, "checkpoints/multiseed_zh"),
            "checkpoints/multiseed_zh/margin_nll_s42/final",
        )

    def test_arm_available_is_false_for_missing_dir(self):
        self.assertFalse(arm_available("vanilla_dpo", 987654321))

    def test_arms_match_the_training_driver(self):
        """The eval arms must be exactly the arms the driver knows how to train."""
        with open(DRIVER, "r", encoding="utf-8") as fh:
            script = fh.read()
        declared = set(re.findall(r"^\s*(\w+)\)\s*echo\s+\"(?:none|linear)", script,
                                 flags=re.MULTILINE))
        self.assertEqual(declared, set(ARMS))
        for arm in ARMS:
            self.assertIn(f"{arm})", script)


class TestMetricMap(unittest.TestCase):
    def test_canonical_keys_present(self):
        # The claim in the paper is about EM / Acc / F1 / ROUGE-L / refusal F1.
        for key in ("EM", "Acc", "F1", "ROUGE_L", "ROUGE_L_char",
                    "Refusal_P", "Refusal_R", "Refusal_F1"):
            self.assertIn(key, METRIC_MAP)

    def test_values_are_evaluate_arm_output_keys(self):
        expected = {
            "extractive_em", "extractive_acc", "extractive_f1",
            "extractive_rouge_l", "extractive_rouge_l_char",
            "refusal_precision", "refusal_recall", "refusal_f1",
        }
        self.assertEqual(set(METRIC_MAP.values()), expected)

    def test_extraction_values_are_emitted_by_the_scorer(self):
        """Every extraction key must be one the multilingual scorer really returns.

        Without this, adding a metric to ``METRIC_MAP`` and forgetting to emit it
        from ``extractive_metrics_multilingual`` would silently write ``None``
        into the canonical table.
        """
        from evaluation.eval_ablation_point1 import extractive_metrics_multilingual

        emitted = set(extractive_metrics_multilingual(
            [{"chosen": "seven"}], ["seven"], "en"))
        for metric, key in METRIC_MAP.items():
            if key.startswith("extractive_"):
                self.assertIn(key, emitted, metric)

    def test_metric_backends(self):
        # 'multilingual' is the language-aware scorer needed for Chinese.
        self.assertEqual(set(METRIC_BACKENDS), {"legacy", "multilingual"})


class TestPayloadMerge(unittest.TestCase):
    def test_round_trip_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "ablation_per_seed.json")
            payload = load_payload(path)
            self.assertEqual(payload, {"seeds": [], "results": {}})

            payload["results"].setdefault("margin_only", {})["42"] = {"EM": 0.217}
            payload["seeds"] = [42]
            save_payload(path, payload)

            again = load_payload(path)
            self.assertTrue(already_scored(again, "margin_only", 42))
            self.assertFalse(already_scored(again, "margin_only", 7))
            self.assertFalse(already_scored(again, "vanilla_dpo", 42))

    def test_merge_preserves_other_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.json")
            payload = {"seeds": [42], "results": {"vanilla_dpo": {"42": {"EM": 0.211}}}}
            save_payload(path, payload)
            payload = load_payload(path)
            payload["results"].setdefault("margin_only", {})["42"] = {"EM": 0.217}
            save_payload(path, payload)
            out = load_payload(path)
            self.assertEqual(set(out["results"]), {"vanilla_dpo", "margin_only"})


class TestDetailSidecarMerge(unittest.TestCase):
    """A re-run must not wipe per-dataset rows it did not measure.

    ``results[arm][seed]`` holds only the *last* dataset scored for a seed (DuReader
    for the shared adapter), so the sidecar is what carries the per-dataset numbers.
    It is rewritten at the end of every run: before the merge fix, re-running the
    evaluation for one new seed wrote an empty ``rows`` and the downstream finaliser
    waited for per-dataset numbers that had already been computed.
    """

    def write_sidecar(self, path, rows):
        save_payload(path, {"generated_from": "x_per_seed.json", "rows": rows})
        return path

    def test_missing_sidecar_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_detail(os.path.join(tmp, "nope_detail.json")), {})

    def test_reads_existing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_sidecar(os.path.join(tmp, "d.json"),
                                      {"sft_s42/ViQuAD": {"seed": 42, "dataset": "ViQuAD"}})
            self.assertEqual(sorted(load_detail(path)), ["sft_s42/ViQuAD"])

    def test_corrupt_sidecar_does_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            self.assertEqual(load_detail(path), {})

    def test_merge_keeps_rows_from_the_previous_run(self):
        """The exact sequence main() performs: load, add the new seed, save."""
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_sidecar(
                os.path.join(tmp, "sft_per_seed_detail.json"),
                {"sft_s42/ViQuAD": {"seed": 42, "dataset": "ViQuAD"},
                 "sft_s1337/ViQuAD": {"seed": 1337, "dataset": "ViQuAD"}})
            detail = load_detail(path)
            detail["sft_s2024/ViQuAD"] = {"seed": 2024, "dataset": "ViQuAD"}
            save_payload(path, {"generated_from": "x", "rows": detail})
            self.assertEqual(sorted(load_detail(path)),
                             ["sft_s1337/ViQuAD", "sft_s2024/ViQuAD", "sft_s42/ViQuAD"])


class TestStatisticalEvaluationContract(unittest.TestCase):
    """The artefact written here must load in scripts.statistical_evaluation."""

    def test_schema_is_consumable(self):
        artefact = {
            "seeds": [42, 1337, 2024],
            "results": {
                "vanilla_dpo": {
                    "42": {"EM": 0.211, "Acc": 0.371, "F1": 0.360, "Refusal_F1": 0.264},
                    "1337": {"EM": 0.205, "Acc": 0.365, "F1": 0.352, "Refusal_F1": 0.255},
                    "2024": {"EM": 0.216, "Acc": 0.375, "F1": 0.365, "Refusal_F1": 0.270},
                },
                "margin_only": {
                    "42": {"EM": 0.217, "Acc": 0.389, "F1": 0.372, "Refusal_F1": 0.191},
                    "1337": {"EM": 0.213, "Acc": 0.383, "F1": 0.368, "Refusal_F1": 0.184},
                    "2024": {"EM": 0.220, "Acc": 0.392, "F1": 0.375, "Refusal_F1": 0.196},
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ablation_per_seed.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(artefact, fh)

            loaded = load_results(path)
            coerced = normalise(loaded)
            self.assertEqual(sorted(coerced), ["margin_only", "vanilla_dpo"])
            self.assertEqual(sorted(coerced["margin_only"]), [42, 1337, 2024])
            self.assertAlmostEqual(coerced["margin_only"][42]["EM"], 0.217)

            metrics = ordered_metrics(
                set(coerced["margin_only"][42]) | set(coerced["vanilla_dpo"][42]))
            # EM/F1/Refusal_F1 are canonical (in that order); extras are appended.
            self.assertEqual(metrics[:3], ["EM", "F1", "Refusal_F1"])
            self.assertIn("Acc", metrics)


if __name__ == "__main__":
    unittest.main()
