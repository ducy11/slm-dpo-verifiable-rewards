"""Unit tests for src/moe_router.py (CPU only -- no model required)."""
import os
import tempfile
import unittest

import torch

from src.moe_router import (
    ABSTAIN_INDEX,
    LANGUAGE_EXPERTS,
    NUM_EXPERTS,
    AbstentionRouter,
    build_router_labels,
    load_router,
    save_router,
)


def make_router(seed=0):
    torch.manual_seed(seed)
    r = AbstentionRouter(hidden_size=32, width=16)
    r.eval()
    return r


class TestRouterShapes(unittest.TestCase):
    def test_forward_returns_two_heads(self):
        r = make_router()
        lang_logits, abst_logits = r(torch.randn(5, 32))
        self.assertEqual(lang_logits.shape, (5, len(LANGUAGE_EXPERTS)))
        self.assertEqual(abst_logits.shape, (5, 2))

    def test_forward_accepts_3d_and_mean_pools(self):
        r = make_router()
        x = torch.randn(4, 7, 32)
        lang_logits, _ = r(x)
        self.assertEqual(lang_logits.shape, (4, len(LANGUAGE_EXPERTS)))
        # Mean pooling over time must equal feeding the mean directly.
        lang2, _ = r(x.mean(dim=1))
        self.assertTrue(torch.allclose(lang_logits, lang2, atol=1e-5))

    def test_num_experts_includes_abstention(self):
        self.assertEqual(NUM_EXPERTS, len(LANGUAGE_EXPERTS) + 1)
        self.assertEqual(ABSTAIN_INDEX, NUM_EXPERTS - 1)

    def test_router_is_small(self):
        n = sum(p.numel() for p in make_router().parameters())
        self.assertLess(n, 20000, "router must stay negligible vs the 500M base")


class TestRouting(unittest.TestCase):
    def test_route_output_keys_and_shapes(self):
        out = make_router().route(torch.randn(6, 32), tau=0.5)
        self.assertEqual(
            set(out), {"expert_index", "p_abstain", "p_language", "gates"}
        )
        self.assertEqual(out["expert_index"].shape, (6,))
        self.assertEqual(out["p_abstain"].shape, (6,))
        self.assertEqual(out["p_language"].shape, (6, len(LANGUAGE_EXPERTS)))
        self.assertEqual(out["gates"].shape, (6, NUM_EXPERTS))

    def test_probabilities_are_normalised(self):
        out = make_router().route(torch.randn(8, 32))
        self.assertTrue(
            torch.allclose(out["p_language"].sum(-1), torch.ones(8), atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(out["gates"].sum(-1), torch.ones(8), atol=1e-5)
        )
        self.assertTrue(((out["p_abstain"] >= 0) & (out["p_abstain"] <= 1)).all())

    def test_low_tau_routes_everything_to_abstention(self):
        out = make_router().route(torch.randn(8, 32), tau=-1.0)  # p > -1 always
        self.assertTrue((out["expert_index"] == ABSTAIN_INDEX).all())

    def test_high_tau_never_uses_abstention(self):
        out = make_router().route(torch.randn(8, 32), tau=2.0)  # p > 2 never
        self.assertTrue((out["expert_index"] != ABSTAIN_INDEX).all())
        self.assertTrue((out["expert_index"] < len(LANGUAGE_EXPERTS)).all())

    def test_tau_sweep_is_monotonic(self):
        """Raising tau can only reduce abstention -- this is what makes the
        extraction/refusal trade-off controllable at inference time."""
        r = make_router()
        x = torch.randn(64, 32)
        counts = [
            int((r.route(x, tau=t)["expert_index"] == ABSTAIN_INDEX).sum())
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        self.assertEqual(counts, sorted(counts, reverse=True))

    def test_soft_gates_are_tau_independent(self):
        """Soft routing blends by P(unanswerable) and ignores tau by design;
        tau only affects the *hard* ``expert_index``. Conflating the two would
        make the soft ablation a restatement of the hard one."""
        r = make_router()
        x = torch.randn(16, 32)
        g_lo = r.route(x, tau=-1.0)["gates"]
        g_hi = r.route(x, tau=2.0)["gates"]
        self.assertTrue(torch.allclose(g_lo, g_hi, atol=1e-6))
        # But the hard assignments must differ at the two extremes.
        idx_lo = r.route(x, tau=-1.0)["expert_index"]
        idx_hi = r.route(x, tau=2.0)["expert_index"]
        self.assertTrue((idx_lo == ABSTAIN_INDEX).all())
        self.assertTrue((idx_hi != ABSTAIN_INDEX).all())

    def test_gates_split_by_p_abstain(self):
        out = make_router().route(torch.randn(10, 32))
        lang_mass = out["gates"][:, : len(LANGUAGE_EXPERTS)].sum(-1)
        self.assertTrue(
            torch.allclose(lang_mass, 1.0 - out["p_abstain"], atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(
                lang_mass + out["gates"][:, ABSTAIN_INDEX], torch.ones(10), atol=1e-5
            )
        )


class TestSaveLoad(unittest.TestCase):
    def test_roundtrip_preserves_routing(self):
        r = make_router(3)
        x = torch.randn(12, 32)
        before = r.route(x, tau=0.5)

        fd, path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        self.addCleanup(os.remove, path)
        save_router(r, path, extra={"experts": {"vi": "a", "en": "b", "zh": "c"}})

        r2, meta = load_router(path, device="cpu")
        after = r2.route(x, tau=0.5)
        self.assertTrue(torch.equal(before["expert_index"], after["expert_index"]))
        self.assertTrue(
            torch.allclose(before["p_abstain"], after["p_abstain"], atol=1e-6)
        )
        self.assertEqual(meta["num_experts"], NUM_EXPERTS)
        self.assertEqual(meta["hidden_size"], 32)
        self.assertEqual(meta["experts"]["vi"], "a")


class TestBuildLabels(unittest.TestCase):
    def test_uses_ground_truth_source_dataset(self):
        items = [
            {"source_dataset": "viquad", "is_impossible": False},
            {"source_dataset": "squad", "is_impossible": True},
            {"source_dataset": "dureader", "is_impossible": True},
        ]
        lang, abst = build_router_labels(items)
        self.assertEqual(lang, [0, 1, 2])
        self.assertEqual(abst, [0, 1, 1])

    def test_prefers_explicit_lang_field(self):
        lang, _ = build_router_labels([{"lang": "zh", "source_dataset": "squad"}])
        self.assertEqual(lang, [2])

    def test_falls_back_to_text_detection(self):
        vi_item = {
            "context": "Hiến pháp không dành quyền đại diện cho Đặc khu Columbia.",
            "question": "Quốc hội cho phép điều gì?",
        }
        lang, abst = build_router_labels([vi_item])
        self.assertEqual(lang, [0])
        self.assertEqual(abst, [0])

    def test_unknown_defaults_to_english(self):
        lang, _ = build_router_labels([{"context": "", "question": ""}])
        self.assertEqual(lang, [1])

    def test_abstain_label_from_is_impossible(self):
        _, abst = build_router_labels(
            [{"source_dataset": "squad", "is_impossible": True},
             {"source_dataset": "squad"}]
        )
        self.assertEqual(abst, [1, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
