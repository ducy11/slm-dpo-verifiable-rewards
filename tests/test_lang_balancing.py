"""Unit tests for src/lang_balancing.py (CPU only, no torch)."""
import unittest

from src.lang_balancing import (
    LanguageBalancedSampler,
    balanced_index_order,
    inverse_frequency_weights,
    language_counts,
    sample_loss_scales,
)


class TestCounts(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(language_counts(["vi", "en", "en", "zh"]),
                         {"vi": 1, "en": 2, "zh": 1})

    def test_empty(self):
        self.assertEqual(language_counts([]), {})


class TestInverseFrequency(unittest.TestCase):
    def test_sample_weighted_mean_is_one(self):
        counts = {"vi": 10, "en": 100, "zh": 5}
        w = inverse_frequency_weights(counts)
        total = sum(counts.values())
        mean = sum(counts[k] / total * w[k] for k in counts)
        self.assertAlmostEqual(mean, 1.0, places=9)

    def test_minority_language_gets_larger_weight(self):
        w = inverse_frequency_weights({"vi": 10, "en": 100, "zh": 5})
        self.assertGreater(w["zh"], w["en"])
        self.assertGreater(w["vi"], w["en"])

    def test_temperature_zero_is_uniform(self):
        w = inverse_frequency_weights({"vi": 10, "en": 100}, temperature=0.0)
        self.assertAlmostEqual(w["vi"], w["en"], places=9)

    def test_empty_counts(self):
        self.assertEqual(inverse_frequency_weights({}), {})


class TestSampleScales(unittest.TestCase):
    def test_length_and_mapping(self):
        labels = ["en", "en", "vi"]
        scales = sample_loss_scales(labels)
        self.assertEqual(len(scales), 3)
        self.assertAlmostEqual(scales[0], scales[1])
        self.assertGreater(scales[2], scales[0])


class TestBalancedOrder(unittest.TestCase):
    def test_covers_every_index_once(self):
        labels = ["vi", "en", "en", "zh", "en", "vi"]
        order = balanced_index_order(labels, seed=0)
        self.assertEqual(sorted(order), list(range(len(labels))))

    def test_is_deterministic(self):
        labels = ["vi", "en", "en", "zh", "en", "vi"]
        self.assertEqual(balanced_index_order(labels, seed=7),
                         balanced_index_order(labels, seed=7))

    def test_interleaves_languages_in_first_batch(self):
        labels = ["vi"] * 4 + ["en"] * 4 + ["zh"] * 4
        order = balanced_index_order(labels, seed=1)
        first_batch_langs = {labels[i] for i in order[:3]}
        self.assertEqual(len(first_batch_langs), 3)

    def test_epochs_repeat_the_cycle(self):
        labels = ["vi", "en"]
        order = balanced_index_order(labels, seed=0, epochs=2)
        self.assertEqual(len(order), 4)


class TestSampler(unittest.TestCase):
    def test_len_and_iteration(self):
        labels = ["vi", "en", "en", "zh"]
        sampler = LanguageBalancedSampler(labels, seed=3)
        self.assertEqual(len(sampler), len(labels))
        self.assertEqual(sorted(iter(sampler)), list(range(len(labels))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
