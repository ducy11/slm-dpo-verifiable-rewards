"""Unit tests for src/vr_dpo_trainer.py weighting + VR dataset loading.

These cover the pure logic. The GPU-side loss path is validated separately by
scripts/smoke_vr_dpo.py because it needs a model forward pass.
"""
import json
import os
import tempfile
import unittest

import numpy as np
import torch

from src.vr_dpo_trainer import (
    MARGIN_COLUMN,
    REF_LOGPS_CACHE_VERSION,
    VRDPOTrainer,
    base_model_id,
    compute_weights,
    data_file_digest,
    dataset_fingerprint,
    load_ref_logps_cache,
    load_vr_preference_dataset,
    ref_logps_cache_meta,
    ref_logps_cache_path,
    save_ref_logps_cache,
    weight_normaliser,
)


class TestComputeWeights(unittest.TestCase):
    def test_none_mode_is_uniform(self):
        w = compute_weights([0.1, 0.5, 0.9], mode="none")
        self.assertTrue(torch.allclose(w, torch.ones(3)))

    def test_mean_is_one_for_all_modes(self):
        margins = [0.0, 0.25, 0.5, 0.75, 1.0]
        for mode in ("linear", "sqrt", "shifted", "sigmoid"):
            with self.subTest(mode=mode):
                w = compute_weights(margins, mode=mode)
                self.assertAlmostEqual(float(w.mean()), 1.0, places=5)

    def test_higher_margin_gets_higher_weight(self):
        margins = [0.1, 0.3, 0.9]
        for mode in ("linear", "sqrt", "shifted", "sigmoid"):
            with self.subTest(mode=mode):
                w = compute_weights(margins, mode=mode, w_min=0.0)
                self.assertLess(float(w[0]), float(w[1]))
                self.assertLess(float(w[1]), float(w[2]))

    def test_normalisation_preserves_relative_order(self):
        w = compute_weights([0.2, 0.8], mode="linear")
        self.assertAlmostEqual(float(w[1] / w[0]), 4.0, places=4)

    def test_shifted_threshold_zeroes_low_margins(self):
        w = compute_weights([0.05, 0.5], mode="shifted", w_min=0.1)
        self.assertEqual(float(w[0]), 0.0)
        self.assertGreater(float(w[1]), 0.0)

    def test_all_zero_margins_falls_back_to_uniform(self):
        """Guards against a 0/0 loss when no pair carries signal."""
        w = compute_weights([0.0, 0.0, 0.0], mode="linear")
        self.assertTrue(torch.allclose(w, torch.ones(3)))

    def test_negative_margins_clamped(self):
        w = compute_weights([-0.5, 0.5], mode="linear")
        self.assertEqual(float(w[0]), 0.0)

    def test_empty_input(self):
        w = compute_weights([], mode="linear")
        self.assertEqual(w.numel(), 0)

    def test_device_argument(self):
        w = compute_weights([0.5, 0.5], mode="linear", device=torch.device("cpu"))
        self.assertEqual(w.device.type, "cpu")

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            compute_weights([0.5], mode="bogus")

    def test_dtype_is_float32(self):
        w = compute_weights([0.5, 0.5], mode="linear")
        self.assertEqual(w.dtype, torch.float32)


class TestWeightNormaliser(unittest.TestCase):
    """The dataset-level divisor that keeps weighting alive at batch size 1.

    Every config in ``configs/`` trains with ``per_device_train_batch_size: 1``,
    and per-batch normalisation divides a one-sample batch by its own weight, so
    ``w == 1.0`` exactly and the weighted arm is bit-identical to plain DPO.
    """

    MARGINS = [0.2, 0.4, 0.6, 0.8, 1.0]

    def test_normaliser_is_the_dataset_mean_of_f(self):
        self.assertAlmostEqual(
            weight_normaliser(self.MARGINS, mode="linear"), 0.6, places=5)

    def test_normaliser_is_one_for_mode_none(self):
        self.assertAlmostEqual(
            weight_normaliser([0.1, 0.9], mode="none"), 1.0, places=5)

    def test_normaliser_handles_empty_and_degenerate(self):
        self.assertEqual(weight_normaliser([], mode="linear"), 1.0)
        self.assertEqual(weight_normaliser([0.0, 0.0], mode="linear"), 1.0)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            weight_normaliser([0.5], mode="bogus")

    def test_weights_have_mean_one_over_the_dataset(self):
        n = weight_normaliser(self.MARGINS, mode="linear")
        w = compute_weights(self.MARGINS, mode="linear", normalise_by=n)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=5)

    def test_single_sample_batch_is_no_longer_forced_to_one(self):
        """Regression test for the no-op: this used to be exactly 1.0."""
        n = weight_normaliser(self.MARGINS, mode="linear")
        legacy = compute_weights([0.2], mode="linear")
        self.assertEqual(float(legacy[0]), 1.0)  # per-batch: degenerate
        fixed = compute_weights([0.2], mode="linear", normalise_by=n)
        self.assertAlmostEqual(float(fixed[0]), 0.2 / 0.6, places=5)
        self.assertNotAlmostEqual(float(fixed[0]), 1.0, places=5)

    def test_weight_does_not_depend_on_batch_composition(self):
        """``w_i = f(margin_i)`` must be a property of sample i alone."""
        n = weight_normaliser(self.MARGINS, mode="linear")
        alone = compute_weights([1.0], mode="linear", normalise_by=n)
        together = compute_weights(self.MARGINS, mode="linear", normalise_by=n)
        self.assertAlmostEqual(float(alone[0]), float(together[-1]), places=5)

    def test_relative_order_preserved_with_normaliser(self):
        n = weight_normaliser([0.1, 0.5, 0.9], mode="linear")
        w = compute_weights([0.1, 0.5, 0.9], mode="linear", normalise_by=n)
        self.assertLess(float(w[0]), float(w[1]))
        self.assertLess(float(w[1]), float(w[2]))

    def test_all_modes_normalise_to_mean_one(self):
        margins = [0.0, 0.25, 0.5, 0.75, 1.0]
        for mode in ("linear", "sqrt", "shifted", "sigmoid"):
            with self.subTest(mode=mode):
                n = weight_normaliser(margins, mode=mode)
                w = compute_weights(margins, mode=mode, normalise_by=n)
                self.assertAlmostEqual(float(w.mean()), 1.0, places=4)

    def test_all_zero_margins_still_falls_back_to_uniform(self):
        w = compute_weights([0.0, 0.0], mode="linear", normalise_by=0.6)
        self.assertTrue(torch.allclose(w, torch.ones(2)))

    def test_normalise_by_zero_is_clamped_not_a_division_by_zero(self):
        w = compute_weights(self.MARGINS, mode="linear", normalise_by=0.0)
        self.assertTrue(torch.isfinite(w).all())


class TestLoadVRPreferenceDataset(unittest.TestCase):
    def _write(self, rows):
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.addCleanup(os.remove, path)
        return path

    def _row(self, margin, degenerate=False):
        return {
            "prompt": "p", "chosen": "c", "rejected": "r",
            "reward_margin": margin, "is_degenerate": degenerate,
        }

    def test_margin_column_present_and_aligned(self):
        path = self._write([self._row(0.2), self._row(0.8)])
        ds = load_vr_preference_dataset(path, "train")
        self.assertEqual(len(ds), 2)
        self.assertIn(MARGIN_COLUMN, ds.column_names)
        self.assertEqual(ds[MARGIN_COLUMN], [0.2, 0.8])
        self.assertEqual(ds["prompt"], ["p", "p"])

    def test_degenerate_dropped_by_default(self):
        path = self._write([self._row(0.2), self._row(0.0, degenerate=True)])
        ds = load_vr_preference_dataset(path, "train")
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[MARGIN_COLUMN], [0.2])

    def test_degenerate_kept_when_requested(self):
        path = self._write([self._row(0.2), self._row(0.0, degenerate=True)])
        ds = load_vr_preference_dataset(path, "train", drop_degenerate=False)
        self.assertEqual(len(ds), 2)

    def test_margin_falls_back_to_score_difference(self):
        row = {"prompt": "p", "chosen": "c", "rejected": "r",
               "chosen_score": 0.9, "rejected_score": 0.3}
        path = self._write([row])
        ds = load_vr_preference_dataset(path, "train")
        self.assertAlmostEqual(ds[MARGIN_COLUMN][0], 0.6, places=5)

    def test_all_degenerate_returns_none(self):
        path = self._write([self._row(0.0, degenerate=True)])
        self.assertIsNone(load_vr_preference_dataset(path, "train"))

    def test_missing_file_returns_none(self):
        self.assertIsNone(load_vr_preference_dataset("/no/such/file.jsonl", "train"))

    def test_empty_path_returns_none(self):
        self.assertIsNone(load_vr_preference_dataset("", "train"))


class TestTRLAPICompatibility(unittest.TestCase):
    """Guard the TRL surface that ``VRDPOTrainer`` depends on.

    ``VRDPOTrainer.get_batch_loss_metrics`` is a copy of TRL 0.11.0's. TRL >= 0.12
    moved that logic into ``_compute_loss`` and dropped ``DPOConfig.rpo_alpha`` /
    ``max_prompt_length``, and the failure mode is not an import error: the
    override simply stops being called, training silently degrades to plain DPO,
    and ``variant.json`` still claims margin weighting. These assertions turn that
    silent breakage into a red test suite. ``scripts/smoke_vr_dpo.py`` proves the
    same thing end to end with a real forward pass.
    """

    def test_dpo_trainer_exposes_the_overridden_hook(self):
        from trl import DPOTrainer
        for name in ("get_batch_loss_metrics", "concatenated_forward",
                     "null_ref_context", "dpo_loss"):
            with self.subTest(method=name):
                self.assertTrue(
                    hasattr(DPOTrainer, name),
                    f"TRL no longer has DPOTrainer.{name}; VRDPOTrainer's override "
                    f"would never be called and training would silently be plain DPO",
                )

    def test_dpo_config_accepts_what_train_vr_dpo_passes(self):
        import dataclasses

        from trl import DPOConfig
        names = {f.name for f in dataclasses.fields(DPOConfig)}
        for field in ("rpo_alpha", "max_prompt_length", "precompute_ref_log_probs",
                      "loss_type", "beta", "max_length"):
            with self.subTest(field=field):
                self.assertIn(field, names)

    def test_trl_is_the_version_the_override_copies(self):
        import trl
        self.assertTrue(
            trl.__version__.startswith("0.11."),
            f"trl {trl.__version__} installed, but src/vr_dpo_trainer.py copies "
            f"TRL 0.11.0's get_batch_loss_metrics -- see the note in requirements.txt",
        )


class TestSFTBaselineSwitch(unittest.TestCase):
    """The ``--dpo-alpha`` switch that produces the SFT baseline arm.

    ``--dpo-alpha 0 --rpo-alpha 1`` removes the preference contrast and keeps
    only the NLL on the chosen completion, i.e. supervised fine-tuning on the same
    verifiable-reward pairs. The switch is a no-op at its default of 1.0, so an
    accidental wiring mistake would silently train plain (or weighted) DPO and
    still write a ``variant.json`` claiming an SFT arm; these assertions make that
    visible without needing a forward pass.
    """

    def test_trainer_accepts_the_scale_with_a_no_op_default(self):
        import inspect

        from src.vr_dpo_trainer import VRDPOTrainer
        params = inspect.signature(VRDPOTrainer.__init__).parameters
        self.assertIn("dpo_alpha", params,
                      "VRDPOTrainer must accept dpo_alpha")
        self.assertEqual(params["dpo_alpha"].default, 1.0,
                         "the default must be a no-op (1.0), not 0.0")

    def test_cli_flag_exists_and_is_forwarded(self):
        import inspect

        import scripts.train_vr_dpo as tvr
        src = inspect.getsource(tvr)
        self.assertIn('"--dpo-alpha"', src)
        self.assertIn("dpo_alpha=args.dpo_alpha", src,
                      "the flag is parsed but never forwarded to VRDPOTrainer")
        self.assertIn('"dpo_alpha": args.dpo_alpha', src,
                      "variant.json must record the switch for traceability")

    def test_scale_applies_to_the_preference_term_only(self):
        import inspect

        from src.vr_dpo_trainer import VRDPOTrainer
        src = inspect.getsource(VRDPOTrainer.get_batch_loss_metrics)
        scale_at = src.index("weighted = weighted * self.dpo_alpha")
        anchor_at = src.index("weighted = weighted + nll_term")
        self.assertLess(
            scale_at, anchor_at,
            "the scale must be applied to the preference term before the NLL "
            "anchor is added, otherwise the anchor is scaled too and "
            "dpo_alpha=0 would zero the whole loss",
        )
        self.assertNotIn("policy_nll_loss * self.dpo_alpha", src)


class TestRefLogpsCache(unittest.TestCase):
    """The disk cache that makes `--resume` restarts affordable.

    TRL recomputes the reference log-probs in every new process (~8 min for the
    vi train set). Skipping that must never change what the model is trained
    against, so every way of getting the key wrong is tested here.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def meta(self, **overrides):
        base = dict(
            data_id="digest-abc", n_examples=3, model_id="Qwen/Qwen2.5-0.5B",
            tokenizer_id="Qwen/Qwen2.5-0.5B", max_length=1024,
            max_prompt_length=512, max_target_length=512, trl_version="0.11.0",
        )
        base.update(overrides)
        return ref_logps_cache_meta(**base)

    def test_path_is_stable_for_identical_inputs(self):
        meta = self.meta()
        self.assertEqual(
            ref_logps_cache_path(self.dir, meta),
            ref_logps_cache_path(self.dir, meta),
        )

    def test_any_key_input_changes_the_path(self):
        base_path = ref_logps_cache_path(self.dir, self.meta())
        for field, value in (("data_id", "digest-other"), ("model_id", "other/model"),
                             ("n_examples", 4), ("max_length", 512),
                             ("max_prompt_length", 256), ("max_target_length", 256),
                             ("tokenizer_id", "other/tok"), ("trl_version", "0.12.0")):
            with self.subTest(field=field):
                self.assertNotEqual(
                    base_path, ref_logps_cache_path(self.dir, self.meta(**{field: value}))
                )

    def test_version_is_part_of_the_key(self):
        """A format/semantics change must not silently reuse old arrays."""
        self.assertIn("version", self.meta())
        self.assertEqual(self.meta()["version"], REF_LOGPS_CACHE_VERSION)

    def test_round_trip_preserves_values(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        chosen = np.array([-1.5, -2.25, -0.75], dtype=np.float32)
        rejected = np.array([-3.0, -4.5, -1.0], dtype=np.float32)
        save_ref_logps_cache(path, chosen=chosen, rejected=rejected, meta=self.meta())

        loaded = load_ref_logps_cache(
            path, expected_meta=self.meta(), expected_len=3
        )
        self.assertIsNotNone(loaded)
        np.testing.assert_allclose(loaded[0], chosen)
        np.testing.assert_allclose(loaded[1], rejected)

    def test_no_temp_file_left_behind(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        save_ref_logps_cache(path, chosen=[1.0], rejected=[2.0], meta=self.meta())
        self.assertEqual(os.listdir(self.dir), [os.path.basename(path)])

    def test_missing_file_is_a_miss(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        self.assertIsNone(
            load_ref_logps_cache(path, expected_meta=self.meta(), expected_len=3)
        )

    def test_metadata_mismatch_is_a_miss(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        save_ref_logps_cache(path, chosen=[1.0, 2.0, 3.0], rejected=[1.0, 2.0, 3.0], meta=self.meta())
        self.assertIsNone(load_ref_logps_cache(
            path, expected_meta=self.meta(model_id="other/model"), expected_len=3
        ))

    def test_length_mismatch_is_a_miss(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        save_ref_logps_cache(path, chosen=[1.0, 2.0, 3.0], rejected=[1.0, 2.0, 3.0], meta=self.meta())
        self.assertIsNone(load_ref_logps_cache(
            path, expected_meta=self.meta(), expected_len=9
        ))

    def test_corrupt_file_is_a_miss(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        with open(path, "wb") as f:
            f.write(b"not an npz")
        self.assertIsNone(load_ref_logps_cache(
            path, expected_meta=self.meta(), expected_len=3
        ))

    def test_shape_mismatch_refuses_to_write(self):
        path = ref_logps_cache_path(self.dir, self.meta())
        with self.assertRaises(ValueError):
            save_ref_logps_cache(path, chosen=[1.0, 2.0], rejected=[1.0], meta=self.meta())
        self.assertFalse(os.path.exists(path))

    def test_fingerprint_of_a_non_dataset_is_empty(self):
        """No fingerprint must disable caching, not invent a key."""
        self.assertEqual(dataset_fingerprint(object()), "")

    def test_data_file_digest_is_stable_and_content_addressed(self):
        """The key must follow the bytes, not the process."""
        path = os.path.join(self.dir, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"prompt": "a", "chosen": "b", "rejected": "c"}\n')
        first = data_file_digest(path)
        self.assertEqual(first, data_file_digest(path))
        self.assertEqual(len(first), 32)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"prompt": "d", "chosen": "e", "rejected": "f"}\n')
        self.assertNotEqual(first, data_file_digest(path))

    def test_data_file_digest_does_not_depend_on_mtime(self):
        """A touched-but-unchanged file must keep its cache entry."""
        path = os.path.join(self.dir, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{}\n")
        before = data_file_digest(path)
        os.utime(path, (0, 0))
        self.assertEqual(before, data_file_digest(path))

    def test_base_model_id_unwraps_peft(self):
        class Inner:
            config = type("C", (), {"_name_or_path": "Qwen/Qwen2.5-0.5B"})()

        class PeftLike:
            def get_base_model(self):
                return Inner()

        self.assertEqual(base_model_id(PeftLike()), "Qwen/Qwen2.5-0.5B")
        self.assertEqual(base_model_id(Inner()), "Qwen/Qwen2.5-0.5B")

    def test_base_model_id_falls_back_to_class_name(self):
        self.assertEqual(base_model_id(object()), "object")

    def test_cache_is_off_unless_a_dir_is_given(self):
        """Default behaviour stays bit-identical to TRL's: no cache, no change."""
        import inspect
        sig = inspect.signature(VRDPOTrainer.__init__)
        self.assertEqual(sig.parameters["ref_logps_cache_dir"].default, None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
