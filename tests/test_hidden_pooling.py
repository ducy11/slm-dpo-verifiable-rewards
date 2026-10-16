"""The router's input must be a function of the prompt, not of its batch.

``h.float().mean(dim=1)`` divides by the *padded* sequence length, so the pooled
vector depended on the longest prompt in the batch. Measured on the ViQuAD test
split, the same question gave vectors differing by up to 24.3 at batch 8 versus
batch 32, against a mean magnitude of 1.1 -- and the router is trained at batch 8
while inference chunks at 32. These tests pin the masked, position-aware form and
guard both production call sites against a regression to the unmasked one.
"""
from __future__ import annotations

import os

import torch

from src.moe_router import pool_last_layers, position_ids_from_mask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestPoolLastLayers:
    def test_ignores_padding_columns(self):
        # Row A: three real tokens, no padding.
        h = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        mask = torch.ones(1, 3, dtype=torch.long)
        base = pool_last_layers([h], mask, 1)

        # Row B: the same three tokens behind two left pads.
        h_pad = torch.tensor([[[0.0, 0.0], [0.0, 0.0],
                               [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        mask_pad = torch.tensor([[0, 0, 1, 1, 1]])
        padded = pool_last_layers([h_pad], mask_pad, 1)

        torch.testing.assert_close(base, padded)

    def test_the_unmasked_mean_would_not_have(self):
        # Documents the bug: the old formula divides by the padded length, so the
        # same content pools differently. If this ever stops differing, the test
        # above has stopped proving anything.
        h = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        h_pad = torch.tensor([[[0.0, 0.0], [0.0, 0.0],
                               [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        assert not torch.allclose(h.float().mean(dim=1), h_pad.float().mean(dim=1))

    def test_concatenates_the_last_layers(self):
        layers = [torch.ones(1, 2, 3), torch.full((1, 2, 3), 2.0),
                  torch.full((1, 2, 3), 5.0)]
        mask = torch.ones(1, 2, dtype=torch.long)
        out = pool_last_layers(layers, mask, 2)
        assert out.shape == (1, 6)              # last two layers, not all three
        torch.testing.assert_close(out, torch.tensor([[2.0, 2.0, 2.0, 5.0, 5.0, 5.0]]))

    def test_all_padding_row_does_not_divide_by_zero(self):
        h = torch.zeros(1, 2, 3)
        mask = torch.zeros(1, 2, dtype=torch.long)
        assert torch.isfinite(pool_last_layers([h], mask, 1)).all()


class TestPositionIdsFromMask:
    def test_left_padding_starts_real_tokens_at_zero(self):
        mask = torch.tensor([[0, 0, 1, 1, 1]])
        assert position_ids_from_mask(mask).tolist() == [[0, 0, 0, 1, 2]]

    def test_no_padding_is_arange(self):
        mask = torch.ones(1, 4, dtype=torch.long)
        assert position_ids_from_mask(mask).tolist() == [[0, 1, 2, 3]]

    def test_batch_rows_are_independent(self):
        mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
        assert position_ids_from_mask(mask).tolist() == [[0, 1, 2], [0, 0, 1]]


class TestCallSites:
    """Both production paths must route through the shared helper."""

    PATHS = ("scripts/train_abstention_router.py", "src/moe_inference.py")

    def test_both_use_the_shared_pooling(self):
        for rel in self.PATHS:
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
                src = fh.read()
            assert "pool_last_layers(" in src, rel
            assert "position_ids_from_mask(" in src, rel

    def test_neither_keeps_the_unmasked_mean(self):
        for rel in self.PATHS:
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
                src = fh.read()
            assert "h.float().mean(dim=1)" not in src, rel

    def test_cache_path_carries_the_pooling_schema(self):
        # A stale cache must be invalidated by the schema, never silently reused.
        from scripts.train_abstention_router import POOL_SCHEMA, hidden_cache_path

        assert POOL_SCHEMA
        assert hidden_cache_path("test", 3).endswith(f"_L3_{POOL_SCHEMA}.pt")
