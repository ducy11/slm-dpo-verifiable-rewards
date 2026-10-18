"""Unit tests for src/gradient_balancing.py (pure cores; no torch needed)."""
import unittest

from src.gradient_balancing import (
    GradNormBalancer,
    PCGradBalancer,
    build_balancer,
    cosine_similarity,
    pcgrad_project_vectors,
)


class TestCosine(unittest.TestCase):
    def test_parallel(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [2, 0]), 1.0)

    def test_opposite(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [-3, 0]), -1.0)

    def test_orthogonal(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_zero_norm(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 1]), 0.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1])


class TestPCGradVectors(unittest.TestCase):
    def test_conflicting_gradients_cancel(self):
        out = pcgrad_project_vectors([[1.0, 0.0], [-1.0, 0.0]], seed=0)
        for vec in out:
            for v in vec:
                self.assertAlmostEqual(v, 0.0, places=9)

    def test_non_conflicting_unchanged(self):
        grads = [[1.0, 0.0], [1.0, 0.0]]
        out = pcgrad_project_vectors(grads, seed=0)
        self.assertEqual(out[0], [1.0, 0.0])

    def test_partial_conflict_reduces_conflicting_component(self):
        # g2 has a negative component along g1 -> g2 gets flattened onto g1's axis.
        out = pcgrad_project_vectors([[1.0, 0.0], [-1.0, 2.0]], seed=0)
        self.assertAlmostEqual(out[1][0], 0.0, places=9)

    def test_deterministic(self):
        grads = [[1.0, -2.0, 0.5], [-1.0, 1.0, 1.0], [0.2, -0.1, -3.0]]
        self.assertEqual(pcgrad_project_vectors(grads, seed=5),
                         pcgrad_project_vectors(grads, seed=5))

    def test_empty(self):
        self.assertEqual(pcgrad_project_vectors([]), [])


class TestGradNormBalancer(unittest.TestCase):
    def test_initial_equal_weights(self):
        b = GradNormBalancer()
        self.assertEqual(b.update_weights([1.0, 1.0]), [1.0, 1.0])

    def test_smaller_loss_gets_larger_weight(self):
        b = GradNormBalancer()
        w = b.update_weights([0.1, 1.0])
        self.assertGreater(w[0], w[1])

    def test_weights_have_mean_one_before_clipping(self):
        b = GradNormBalancer()
        w = b.update_weights([0.5, 2.0])
        self.assertAlmostEqual(sum(w) / len(w), 1.0, places=6)

    def test_ema_smooths_a_jump(self):
        b = GradNormBalancer(ema=0.9)
        b.update_weights([1.0, 1.0])
        w = b.update_weights([0.01, 1.0])  # big jump
        # Not fully reacted to the jump -> weight still well below the raw ratio.
        self.assertLess(w[0], 5.0)

    def test_state(self):
        b = GradNormBalancer()
        b.update_weights([1.0, 2.0])
        self.assertEqual(b.state()["type"], "gradnorm")


class TestPCGradBalancer(unittest.TestCase):
    def test_combine_returns_sum_and_records(self):
        b = PCGradBalancer()
        self.assertFalse(b.has_components())
        out = b.combine(2.0, 3.0)
        self.assertEqual(out, 5.0)
        self.assertTrue(b.has_components())
        self.assertEqual(b.components, [2.0, 3.0])

    def test_state(self):
        self.assertEqual(PCGradBalancer().state()["type"], "pcgrad")


class TestFactory(unittest.TestCase):
    def test_none(self):
        self.assertIsNone(build_balancer("none"))
        self.assertIsNone(build_balancer(None))

    def test_gradnorm_ignores_extra_kwargs(self):
        b = build_balancer("gradnorm", alpha=2.0, seed=7)
        self.assertIsInstance(b, GradNormBalancer)
        self.assertEqual(b.alpha, 2.0)

    def test_pcgrad_ignores_extra_kwargs(self):
        b = build_balancer("pcgrad", seed=7, alpha=2.0)
        self.assertIsInstance(b, PCGradBalancer)
        self.assertEqual(b.seed, 7)

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            build_balancer("nonsense")


if __name__ == "__main__":
    unittest.main(verbosity=2)
