"""Unit tests for scripts/verify_stage1_artifacts.py.

The verifier is the gate between Stage 1 and Stage 2, so what matters is that it
fails loudly in exactly the ways Stage 1 can leave a half-written expert behind:
a killed run truncates ``adapter_model.safetensors``, an unfinished run never
writes ``variant.json``, and a run that died before ``save_model()`` leaves the
adapter only inside a ``checkpoint-*`` directory that no consumer loads. Each of
those is asserted here together with its severity and the resulting exit code.

Everything is built inside a temporary directory, so the tests never touch the
real ``outputs/`` tree.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest

import torch
import yaml
from safetensors.torch import save_file

from scripts.verify_stage1_artifacts import (
    ADAPTER_CONFIG_FILENAME,
    FINAL_SUBDIR,
    VARIANT_FILENAME,
    checkpoint_dirs,
    fmt_num,
    human_size,
    inspect_adapter_config,
    inspect_variant,
    inspect_weights,
    parse_safetensors_header,
    read_train_loss,
    render_table,
    resolve_hyperparams,
    resumable_checkpoint_dirs,
    status_of,
    summarise,
    verify_expert,
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

#: What ``train_vr_dpo.py`` builds: r=16, alpha=32, all-linear targets.
ADAPTER_CONFIG = {
    "base_model_name_or_path": BASE_MODEL,
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def lora_state():
    """A tiny state dict shaped like a real PEFT LoRA adapter (4 A/B pairs)."""
    state = {}
    for layer in range(2):
        for proj in ("q_proj", "v_proj"):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
            state[f"{prefix}.lora_A.weight"] = torch.zeros(16, 64)
            state[f"{prefix}.lora_B.weight"] = torch.zeros(64, 16)
    return state


class ArtifactTestCase(unittest.TestCase):
    """Builders for a fake Stage 1 output tree under ``self.root``."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = temporary.name

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def write_config(self, beta=0.1, learning_rate=5e-7, epochs=3):
        """A YAML mirroring configs/dpo_config.yaml's relevant keys."""
        path = self.path("dpo_config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump({
                "model": {"model_name_or_path": BASE_MODEL},
                "training": {"beta": beta, "learning_rate": learning_rate,
                             "num_train_epochs": epochs},
            }, f)
        return path

    def write_adapter(self, directory, weights_name="adapter_model.safetensors",
                      truncate=0, config=ADAPTER_CONFIG):
        """Write weights + adapter_config.json; ``truncate`` fakes a killed run."""
        os.makedirs(directory, exist_ok=True)
        weights_path = os.path.join(directory, weights_name)
        if weights_name.endswith(".safetensors"):
            save_file(lora_state(), weights_path)
        else:
            torch.save(lora_state(), weights_path)
        if truncate:
            with open(weights_path, "r+b") as f:
                f.truncate(os.path.getsize(weights_path) - truncate)
        if config is not None:
            with open(os.path.join(directory, ADAPTER_CONFIG_FILENAME), "w",
                      encoding="utf-8") as f:
                json.dump(config, f)
        return weights_path

    def write_variant(self, run_dir, lang="vi", config=None, **overrides):
        """Write variant.json at the run root, like train_vr_dpo.py does."""
        os.makedirs(run_dir, exist_ok=True)
        payload = {
            "lang": lang,
            "config": config if config is not None else self.write_config(),
            "output_dir": run_dir,
            "margin_mode": "linear", "margin_w_min": 0.0,
            "margin_temperature": 0.2, "rpo_alpha": 1.0,
            # Written by train_vr_dpo.py since dataset-level normalisation; its
            # absence is what flags an artifact trained by the inert code path.
            "margin_normaliser": 0.5666666666666667,
            "keep_degenerate": False, "n_train": 2163, "n_val": 260,
        }
        payload.update(overrides)
        path = os.path.join(run_dir, VARIANT_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return path

    def write_state(self, directory, step=270, aggregated=True):
        """A trainer_state.json; ``aggregated`` adds the end-of-train train_loss."""
        os.makedirs(directory, exist_ok=True)
        history = [
            {"loss": 0.6121, "learning_rate": 4.1e-07, "epoch": 1.0, "step": 90},
            {"loss": 0.5384, "learning_rate": 1.2e-07, "epoch": 2.0, "step": 180},
        ]
        if aggregated:
            history.append({"train_loss": 0.4973, "train_runtime": 5123.4,
                            "epoch": 3.0, "step": step})
        path = os.path.join(directory, "trainer_state.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"global_step": step, "epoch": 3.0, "max_steps": step,
                       "log_history": history}, f)
        return path

    def build_expert(self, run_dir, lang="vi", adapter_subdir=FINAL_SUBDIR,
                     with_variant=True, with_state=True, **adapter_kwargs):
        """A complete, healthy expert run directory."""
        os.makedirs(run_dir, exist_ok=True)
        self.write_adapter(os.path.join(run_dir, adapter_subdir), **adapter_kwargs)
        if with_variant:
            self.write_variant(run_dir, lang=lang)
        if with_state:
            self.write_state(os.path.join(run_dir, "checkpoint-270"))
        return run_dir


class TestFormatting(unittest.TestCase):
    def test_fmt_num_handles_missing_and_scales(self):
        self.assertEqual(fmt_num(None), "n/a")
        self.assertEqual(fmt_num(3), "3")
        self.assertEqual(fmt_num(5e-7), "5.00e-07")
        self.assertEqual(fmt_num(0.4973), "0.4973")
        self.assertEqual(fmt_num(2163.0), "2163.0")

    def test_fmt_num_keeps_rpo_alpha_decimal(self):
        """rpo_alpha=1.0 must not collapse to "1" in the hyper-parameter table."""
        self.assertEqual(fmt_num(1.0), "1.0")

    def test_fmt_num_passes_through_non_numeric(self):
        self.assertEqual(fmt_num("linear"), "linear")

    def test_human_size_units(self):
        self.assertEqual(human_size(500), "500 B")
        self.assertEqual(human_size(2048), "2.0 KiB")
        self.assertEqual(human_size(17640808), "16.8 MiB")
        self.assertEqual(human_size(2147483648), "2.0 GiB")

    def test_render_table_pads_to_widest_cell(self):
        table = render_table(["Expert", "Status"], [["vi", "PASS"], ["zh", "FAIL"]])
        lines = table.splitlines()
        self.assertEqual(len(lines), 6)  # rule, header, rule, 2 rows, rule
        self.assertTrue(lines[0].startswith("+") and lines[0].endswith("+"))
        self.assertIn("| Expert | Status |", lines[1])
        self.assertIn("| vi     | PASS   |", lines[3])
        self.assertEqual(len({len(line) for line in lines}), 1)

    def test_render_table_widens_for_long_values(self):
        table = render_table(["Lang"], [["vi"], ["a-very-long-value"]])
        self.assertIn("a-very-long-value", table)
        self.assertTrue(all(line.startswith(("+", "|")) for line in table.splitlines()))


class TestCheckpointDiscovery(ArtifactTestCase):
    def test_checkpoints_sorted_by_step_descending(self):
        run = self.path("run")
        for step in (9, 270, 30):
            os.makedirs(os.path.join(run, f"checkpoint-{step}"))
        found = checkpoint_dirs(run)
        self.assertEqual([os.path.basename(p) for p in found],
                         ["checkpoint-270", "checkpoint-30", "checkpoint-9"])

    def test_ignores_files_and_non_numeric_suffixes(self):
        run = self.path("run")
        os.makedirs(os.path.join(run, "checkpoint-10"))
        with open(os.path.join(run, "checkpoint-99"), "w") as handle:
            handle.close()  # a file, not a directory
        os.makedirs(os.path.join(run, "checkpoint-tmp"))
        self.assertEqual([os.path.basename(p) for p in checkpoint_dirs(run)],
                         ["checkpoint-10"])

    def test_missing_directory_returns_empty(self):
        self.assertEqual(checkpoint_dirs(self.path("nope")), [])


class TestResumableCheckpointDiscovery(ArtifactTestCase):
    """A checkpoint whose save was interrupted must never be the resume target.

    On 22/10 a full disk left ``checkpoint-10`` holding only ``README.md``; because
    the resume path took the newest ``checkpoint-*`` it picked that husk, the
    trainer raised "Can't find a valid checkpoint", and the driver re-picked it for
    fifty attempts in each of ten watchdog passes.
    """

    def husk(self, run, step):
        """What a killed save leaves behind: README.md and nothing else."""
        directory = os.path.join(run, f"checkpoint-{step}")
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "README.md"), "w", encoding="utf-8") as f:
            f.write("interrupted save\n")
        return directory

    def complete(self, run, step):
        """A checkpoint with weights and the trainer state the trainer writes last."""
        directory = os.path.join(run, f"checkpoint-{step}")
        self.write_adapter(directory)
        self.write_state(directory, step=step)
        return directory

    def test_husk_is_skipped_in_favour_of_the_older_complete_one(self):
        run = self.path("run")
        self.complete(run, 10)
        self.husk(run, 20)
        self.assertEqual([os.path.basename(p) for p in resumable_checkpoint_dirs(run)],
                         ["checkpoint-10"])

    def test_newest_complete_checkpoint_wins(self):
        run = self.path("run")
        self.complete(run, 10)
        self.complete(run, 20)
        self.assertEqual([os.path.basename(p) for p in resumable_checkpoint_dirs(run)],
                         ["checkpoint-20", "checkpoint-10"])

    def test_only_husks_means_start_from_step_zero(self):
        run = self.path("run")
        self.husk(run, 10)
        self.assertEqual(resumable_checkpoint_dirs(run), [])

    def test_missing_directory_returns_empty(self):
        self.assertEqual(resumable_checkpoint_dirs(self.path("nope")), [])


class TestWeightsIntegrity(ArtifactTestCase):
    def test_valid_safetensors_reports_tensors_and_lora_pairs(self):
        path = self.write_adapter(self.path("run", FINAL_SUBDIR))
        errors, warnings, info = inspect_weights(path)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])
        self.assertEqual(info["format"], "safetensors")
        self.assertEqual(info["n_tensors"], 8)
        self.assertEqual(info["lora_pairs"], 4)
        self.assertEqual(info["n_params"], 4 * (16 * 64) * 2)

    def test_truncated_safetensors_is_an_error(self):
        """The signature of a run killed while writing the adapter."""
        path = self.write_adapter(self.path("run", FINAL_SUBDIR), truncate=4096)
        errors, _, info = inspect_weights(path)
        self.assertEqual(len(errors), 1)
        self.assertIn("truncated", errors[0])
        self.assertEqual(info["n_tensors"], 0)

    def test_truncation_detected_without_decoding_tensors(self):
        """--header-only must still catch it; no torch needed for that check."""
        path = self.write_adapter(self.path("run", FINAL_SUBDIR), truncate=4096)
        errors, _, _ = inspect_weights(path, deep=False)
        self.assertEqual(len(errors), 1)
        self.assertIn("truncated", errors[0])

    def test_empty_file_is_an_error(self):
        directory = self.path("run", FINAL_SUBDIR)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "adapter_model.safetensors")
        with open(path, "w") as handle:
            handle.close()
        errors, _, _ = inspect_weights(path)
        self.assertIn("empty", errors[0])

    def test_header_parse_rejects_short_file(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "adapter_model.safetensors")
        with open(path, "wb") as f:
            f.write(b"\x00\x01")
        with self.assertRaises(ValueError):
            parse_safetensors_header(path)

    def test_header_parse_rejects_overlong_header(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "adapter_model.safetensors")
        with open(path, "wb") as f:
            f.write((9999).to_bytes(8, "little") + b"{}")
        with self.assertRaises(ValueError):
            parse_safetensors_header(path)

    def test_bin_fallback_decodes_through_torch(self):
        path = self.write_adapter(self.path("run", FINAL_SUBDIR),
                                  weights_name="adapter_model.bin")
        errors, warnings, info = inspect_weights(path)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])
        self.assertEqual(info["format"], "pickle")
        self.assertEqual(info["n_tensors"], 8)
        self.assertEqual(info["lora_pairs"], 4)

    def test_state_dict_without_lora_keys_warns(self):
        """A full fine-tune saved by mistake is loadable but is not an adapter."""
        directory = self.path("run", FINAL_SUBDIR)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "adapter_model.safetensors")
        save_file({"model.embed_tokens.weight": torch.zeros(8, 8)}, path)
        errors, warnings, info = inspect_weights(path)
        self.assertEqual(errors, [])
        self.assertEqual(info["lora_pairs"], 0)
        self.assertTrue(any("lora_A" in warning for warning in warnings))


class TestAdapterConfig(ArtifactTestCase):
    def test_valid_config_passes(self):
        directory = self.path("run", FINAL_SUBDIR)
        self.write_adapter(directory)
        errors, warnings, info = inspect_adapter_config(
            os.path.join(directory, ADAPTER_CONFIG_FILENAME))
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])
        self.assertEqual(info["peft_type"], "LORA")
        self.assertEqual(info["task_type"], "CAUSAL_LM")
        self.assertEqual(info["r"], 16)
        self.assertEqual(info["lora_alpha"], 32)
        self.assertEqual(info["n_target_modules"], 4)

    def test_wrong_peft_type_is_an_error(self):
        config = dict(ADAPTER_CONFIG, peft_type="PREFIX_TUNING")
        path = self._write_config(config)
        errors, _, _ = inspect_adapter_config(path)
        self.assertTrue(any("peft_type" in e for e in errors))

    def test_non_positive_rank_is_an_error(self):
        path = self._write_config(dict(ADAPTER_CONFIG, r=0))
        errors, _, _ = inspect_adapter_config(path)
        self.assertTrue(any("'r'" in e or "r=" in e for e in errors))

    def test_rank_different_from_stage1_warns(self):
        """An r=8 adapter is loadable but is not the expert Stage 1 trained."""
        path = self._write_config(dict(ADAPTER_CONFIG, r=8))
        errors, warnings, _ = inspect_adapter_config(path)
        self.assertEqual(errors, [])
        self.assertTrue(any("r=8" in w for w in warnings))

    def test_missing_base_model_is_an_error(self):
        config = {k: v for k, v in ADAPTER_CONFIG.items()
                  if k != "base_model_name_or_path"}
        errors, _, _ = inspect_adapter_config(self._write_config(config))
        self.assertTrue(any("base_model_name_or_path" in e for e in errors))

    def test_base_model_mismatch_warns(self):
        path = self._write_config(dict(ADAPTER_CONFIG,
                                       base_model_name_or_path="bert-base-uncased"))
        errors, warnings, _ = inspect_adapter_config(path)
        self.assertEqual(errors, [])
        self.assertTrue(any("bert-base-uncased" in w for w in warnings))

    def test_empty_target_modules_warns(self):
        path = self._write_config(dict(ADAPTER_CONFIG, target_modules=[]))
        _, warnings, _ = inspect_adapter_config(path)
        self.assertTrue(any("target_modules" in w for w in warnings))

    def test_unreadable_json_is_an_error(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, ADAPTER_CONFIG_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        errors, _, info = inspect_adapter_config(path)
        self.assertEqual(len(errors), 1)
        self.assertEqual(info, {})

    def _write_config(self, config):
        directory = self.path("run", FINAL_SUBDIR)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, ADAPTER_CONFIG_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f)
        return path


class TestVariant(ArtifactTestCase):
    def test_valid_variant_has_no_findings(self):
        run = self.path("run")
        path = self.write_variant(run, lang="vi")
        errors, warnings, variant = inspect_variant(path, "vi")
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])
        self.assertEqual(variant["margin_mode"], "linear")
        self.assertEqual(variant["rpo_alpha"], 1.0)

    def test_language_mismatch_is_an_error(self):
        """variant.json in the vi directory must describe the vi expert."""
        path = self.write_variant(self.path("run"), lang="en")
        errors, _, _ = inspect_variant(path, "vi")
        self.assertEqual(len(errors), 1)
        self.assertIn("mislabelled", errors[0])

    def test_unknown_margin_mode_warns(self):
        path = self.write_variant(self.path("run"), margin_mode="bogus")
        errors, warnings, _ = inspect_variant(path, "vi")
        self.assertEqual(errors, [])
        self.assertTrue(any("margin_mode" in w for w in warnings))

    def test_missing_keys_warn(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, VARIANT_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"lang": "vi"}, f)
        errors, warnings, _ = inspect_variant(path, "vi")
        self.assertEqual(errors, [])
        self.assertTrue(any("margin_mode" in w for w in warnings))
        self.assertTrue(any("rpo_alpha" in w for w in warnings))
        self.assertTrue(any("config" in w for w in warnings))

    def test_zero_training_rows_warns(self):
        path = self.write_variant(self.path("run"), n_train=0)
        _, warnings, _ = inspect_variant(path, "vi")
        self.assertTrue(any("n_train" in w for w in warnings))

    def test_missing_margin_normaliser_flags_an_inert_weighting_run(self):
        """Artifacts from before dataset-level normalisation look perfectly valid.

        At ``per_device_train_batch_size: 1`` the per-batch divisor made every
        weight exactly 1.0, so such an expert is plain DPO wearing a
        ``margin_mode=linear`` label. Only the missing key reveals it.
        """
        path = self.write_variant(self.path("run"))
        variant = json.load(open(path, encoding="utf-8"))
        del variant["margin_normaliser"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(variant, f)
        errors, warnings, _ = inspect_variant(path, "vi")
        self.assertEqual(errors, [])
        self.assertTrue(any("margin_normaliser" in w and "no-op" in w
                            for w in warnings))

    def test_margin_mode_none_needs_no_normaliser(self):
        """The ablation arm legitimately has no weighting to normalise."""
        path = self.write_variant(self.path("run"), margin_mode="none",
                                  rpo_alpha=0.0)
        variant = json.load(open(path, encoding="utf-8"))
        del variant["margin_normaliser"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(variant, f)
        errors, warnings, _ = inspect_variant(path, "vi")
        self.assertEqual(errors, [])
        self.assertFalse(any("margin_normaliser" in w for w in warnings))

    def test_unreadable_json_is_an_error(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, VARIANT_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            f.write("[1, 2")
        errors, _, variant = inspect_variant(path, "vi")
        self.assertEqual(len(errors), 1)
        self.assertEqual(variant, {})


class TestHyperParams(ArtifactTestCase):
    def test_reads_beta_lr_epochs_from_the_named_yaml(self):
        """variant.json lacks them, so the YAML it names is the only source."""
        config = self.write_config(beta=0.2, learning_rate=1e-6, epochs=2)
        hp, source = resolve_hyperparams({"config": config})
        self.assertAlmostEqual(hp["beta"], 0.2)
        self.assertAlmostEqual(hp["learning_rate"], 1e-6)
        self.assertEqual(hp["num_train_epochs"], 2)
        self.assertIn("dpo_config.yaml", source)

    def test_no_config_falls_back_to_build_dpo_config_defaults(self):
        hp, source = resolve_hyperparams({})
        self.assertAlmostEqual(hp["beta"], 0.1)
        self.assertAlmostEqual(hp["learning_rate"], 5e-7)
        self.assertEqual(hp["num_train_epochs"], 3)
        self.assertIn("defaults", source)

    def test_missing_yaml_falls_back_to_defaults_and_says_so(self):
        hp, source = resolve_hyperparams({"config": "/no/such/config.yaml"})
        self.assertAlmostEqual(hp["beta"], 0.1)
        self.assertIn("defaults", source)
        self.assertIn("/no/such/config.yaml", source)

    def test_values_recorded_in_variant_win_over_the_yaml(self):
        config = self.write_config(beta=0.2)
        hp, source = resolve_hyperparams({"config": config, "beta": 0.5})
        self.assertAlmostEqual(hp["beta"], 0.5)
        self.assertIn("variant.json", source)


class TestTrainLoss(ArtifactTestCase):
    def test_prefers_the_aggregated_train_loss(self):
        path = self.write_state(self.path("run", "checkpoint-270"), step=270)
        loss, errors = read_train_loss(path)
        self.assertEqual(errors, [])
        self.assertAlmostEqual(loss["loss"], 0.4973)
        self.assertEqual(loss["kind"], "train_loss")
        self.assertEqual(loss["step"], 270)
        self.assertAlmostEqual(loss["epoch"], 3.0)

    def test_falls_back_to_the_last_logged_step_loss(self):
        """save_model() writes no trainer state, so checkpoints can lag behind."""
        path = self.write_state(self.path("run", "checkpoint-180"), step=180,
                                aggregated=False)
        loss, errors = read_train_loss(path)
        self.assertEqual(errors, [])
        self.assertAlmostEqual(loss["loss"], 0.5384)
        self.assertEqual(loss["kind"], "last_logged")
        self.assertEqual(loss["step"], 180)

    def test_empty_log_history_reports_no_loss_without_failing(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "trainer_state.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"global_step": 0, "log_history": []}, f)
        loss, errors = read_train_loss(path)
        self.assertEqual(errors, [])
        self.assertIsNone(loss["loss"])
        self.assertIsNone(loss["kind"])

    def test_unreadable_state_is_an_error(self):
        directory = self.path("run")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "trainer_state.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not json")
        loss, errors = read_train_loss(path)
        self.assertEqual(len(errors), 1)
        self.assertIsNone(loss["loss"])


class TestVerifyExpert(ArtifactTestCase):
    def test_missing_directory_is_an_error(self):
        result = verify_expert("vi", self.path("vr_dpo_vi_margin_anchor"))
        self.assertFalse(result["exists"])
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("not found", result["errors"][0])
        self.assertEqual(status_of(result), "FAIL")

    def test_complete_expert_passes_with_no_findings(self):
        run = self.build_expert(self.path("vr_dpo_vi_margin_anchor"))
        result = verify_expert("vi", run)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(status_of(result), "PASS")
        self.assertEqual(result["adapter_dir"], os.path.join(run, FINAL_SUBDIR))
        self.assertEqual(result["weights"], "adapter_model.safetensors")
        self.assertEqual(result["weights_info"]["lora_pairs"], 4)
        self.assertEqual(result["variant"]["margin_mode"], "linear")
        self.assertAlmostEqual(result["variant"]["rpo_alpha"], 1.0)
        self.assertAlmostEqual(result["hyper"]["beta"], 0.1)
        self.assertAlmostEqual(result["loss"]["loss"], 0.4973)

    def test_bin_weights_are_accepted(self):
        run = self.build_expert(self.path("run"), weights_name="adapter_model.bin")
        result = verify_expert("vi", run)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["weights"], "adapter_model.bin")

    def test_truncated_weights_is_an_error(self):
        run = self.build_expert(self.path("run"), truncate=4096)
        result = verify_expert("vi", run)
        self.assertTrue(any("truncated" in e for e in result["errors"]))
        self.assertEqual(status_of(result), "FAIL")

    def test_missing_variant_json_is_an_error(self):
        run = self.build_expert(self.path("run"), with_variant=False)
        result = verify_expert("vi", run)
        self.assertTrue(any(VARIANT_FILENAME in e for e in result["errors"]))

    def test_missing_adapter_config_is_an_error(self):
        run = self.build_expert(self.path("run"), config=None)
        result = verify_expert("vi", run)
        self.assertTrue(any(ADAPTER_CONFIG_FILENAME in e for e in result["errors"]))

    def test_missing_weights_entirely_is_an_error(self):
        run = self.path("run")
        os.makedirs(os.path.join(run, FINAL_SUBDIR), exist_ok=True)
        self.write_variant(run)
        result = verify_expert("vi", run)
        self.assertTrue(any("adapter_model.safetensors" in e for e in result["errors"]))

    def test_adapter_only_in_a_checkpoint_warns_but_still_loads(self):
        """The run died before save_model(); PEFT consumers load final/ only."""
        run = self.path("run")
        self.write_adapter(os.path.join(run, "checkpoint-180"))
        self.write_variant(run)
        self.write_state(os.path.join(run, "checkpoint-180"), step=180)
        result = verify_expert("vi", run)
        self.assertEqual(result["errors"], [])
        self.assertTrue(any(FINAL_SUBDIR in w for w in result["warnings"]))
        self.assertEqual(status_of(result), "WARN")
        self.assertEqual(status_of(result, strict=True), "FAIL")

    def test_missing_trainer_state_warns_without_failing(self):
        run = self.build_expert(self.path("run"), with_state=False)
        result = verify_expert("vi", run)
        self.assertEqual(result["errors"], [])
        self.assertTrue(any("trainer_state.json" in w for w in result["warnings"]))
        self.assertIsNone(result["loss"].get("loss"))

    def test_variant_in_final_subdir_is_found_and_warns(self):
        run = self.path("run")
        self.write_adapter(os.path.join(run, FINAL_SUBDIR))
        self.write_variant(os.path.join(run, FINAL_SUBDIR))
        result = verify_expert("vi", run)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["variant"]["margin_mode"], "linear")
        self.assertTrue(any("run root" in w for w in result["warnings"]))


class TestExitCodes(ArtifactTestCase):
    def run_quiet(self, func, *args, **kwargs):
        """Run a report-printing function without polluting the pytest output."""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            value = func(*args, **kwargs)
        return value, buffer.getvalue()

    def test_summarise_returns_zero_when_every_expert_is_clean(self):
        results = [verify_expert("vi", self.build_expert(self.path("vi")))]
        code, output = self.run_quiet(summarise, results, False)
        self.assertEqual(code, 0)
        self.assertIn("PASSED", output)

    def test_summarise_returns_one_on_a_corrupt_checkpoint(self):
        results = [verify_expert("vi", self.build_expert(self.path("vi"),
                                                         truncate=4096))]
        code, output = self.run_quiet(summarise, results, False)
        self.assertEqual(code, 1)
        self.assertIn("FAILED", output)
        self.assertIn("truncated", output)

    def test_summarise_returns_one_on_a_missing_expert(self):
        results = [verify_expert("zh", self.path("vr_dpo_zh_margin_anchor"))]
        code, output = self.run_quiet(summarise, results, False)
        self.assertEqual(code, 1)
        self.assertIn("zh", output)

    def test_warnings_alone_do_not_fail_unless_strict(self):
        results = [verify_expert("vi", self.build_expert(self.path("vi"),
                                                         with_state=False))]
        self.assertEqual(self.run_quiet(summarise, results, False)[0], 0)
        code, output = self.run_quiet(summarise, results, True)
        self.assertEqual(code, 1)
        self.assertIn("trainer_state.json", output)

    def test_one_bad_expert_fails_the_whole_gate(self):
        results = [
            verify_expert("vi", self.build_expert(self.path("vi"))),
            verify_expert("en", self.build_expert(self.path("en"),
                                                  with_variant=False)),
        ]
        code, output = self.run_quiet(summarise, results, False)
        self.assertEqual(code, 1)
        self.assertIn("1/2 experts unusable", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
