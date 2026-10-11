"""Unit tests for src/lora_config.py (pure helpers; peft optional)."""
import unittest

from src.lora_config import (
    ATTENTION_TARGET_MODULES,
    LANGUAGE_TARGET_MODULES,
    RANK_PRESETS,
    build_lora_moe_configs,
    describe_lora_config,
    resolve_lora_params,
    resolve_target_modules,
)

try:  # peft is an optional dependency for the pure-helper tests
    import peft  # noqa: F401
    HAS_PEFT = True
except Exception:
    HAS_PEFT = False


class TestResolveParams(unittest.TestCase):
    def test_baseline_default(self):
        self.assertEqual(resolve_lora_params(), (16, 32))

    def test_preset_large(self):
        self.assertEqual(resolve_lora_params(preset="large"), (64, 128))

    def test_scale_multiplies_rank_and_alpha(self):
        self.assertEqual(resolve_lora_params(rank=16, scale=4), (64, 128))

    def test_alpha_defaults_to_twice_rank(self):
        self.assertEqual(resolve_lora_params(rank=32), (32, 64))

    def test_explicit_alpha_wins_over_default(self):
        self.assertEqual(resolve_lora_params(rank=8, alpha=100), (8, 100))

    def test_explicit_rank_overrides_preset(self):
        self.assertEqual(resolve_lora_params(rank=48, preset="small"), (48, 32))

    def test_bad_preset_raises(self):
        with self.assertRaises(ValueError):
            resolve_lora_params(preset="gigantic")

    def test_non_positive_scale_raises(self):
        with self.assertRaises(ValueError):
            resolve_lora_params(scale=0)


class TestTargetModules(unittest.TestCase):
    def test_all_linear_passthrough(self):
        self.assertEqual(resolve_target_modules("all-linear"), "all-linear")

    def test_all_expands_to_seven_projections(self):
        mods = resolve_target_modules("all")
        self.assertEqual(set(mods), set(LANGUAGE_TARGET_MODULES))
        self.assertIn("gate_proj", mods)

    def test_attention_expands_to_four(self):
        self.assertEqual(set(resolve_target_modules("attention")),
                         set(ATTENTION_TARGET_MODULES))

    def test_include_mlp_false_drops_mlp(self):
        mods = resolve_target_modules("all", include_mlp=False)
        self.assertNotIn("gate_proj", mods)
        self.assertNotIn("down_proj", mods)
        self.assertIn("q_proj", mods)

    def test_explicit_list_passthrough(self):
        self.assertEqual(resolve_target_modules(["q_proj", "v_proj"]),
                         ["q_proj", "v_proj"])

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            resolve_target_modules("nonsense")


@unittest.skipUnless(HAS_PEFT, "peft not installed")
class TestBuildConfig(unittest.TestCase):
    def test_config_records_resolved_modules(self):
        from src.lora_config import build_lora_config

        cfg = build_lora_config(rank=64, alpha=128, target_modules="all")
        summary = describe_lora_config(cfg)
        self.assertEqual(summary["r"], 64)
        self.assertEqual(summary["lora_alpha"], 128)
        self.assertEqual(set(summary["target_modules"]), set(LANGUAGE_TARGET_MODULES))

    def test_moe_configs_per_language(self):
        cfgs = build_lora_moe_configs(["vi", "en", "zh"], preset="medium")
        self.assertEqual(set(cfgs), {"vi", "en", "zh"})
        self.assertEqual(cfgs["vi"].r, RANK_PRESETS["medium"][0])

    def test_moe_requires_a_language(self):
        with self.assertRaises(ValueError):
            build_lora_moe_configs([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
