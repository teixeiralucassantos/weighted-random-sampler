import collections
import random

import pytest

from weighted_random_sampler import AliasMethod, reservoir_sample


class TestAliasMethodConstruction:
    def test_empty_items_raises(self):
        with pytest.raises(ValueError):
            AliasMethod([], [])

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            AliasMethod(["a"], [1, 2])

    def test_a_negative_weight_raises(self):
        with pytest.raises(ValueError):
            AliasMethod(["a", "b"], [1, -1])

    def test_all_zero_weights_raise(self):
        with pytest.raises(ValueError):
            AliasMethod(["a"], [0])


class TestAliasMethodSampling:
    def test_every_sample_is_one_of_the_given_items(self):
        am = AliasMethod(["a", "b", "c"], [1, 2, 7], rng=random.Random(1))
        for _ in range(100):
            assert am.sample() in {"a", "b", "c"}

    def test_a_single_item_with_any_positive_weight_is_always_returned(self):
        am = AliasMethod(["only"], [5], rng=random.Random(1))
        assert all(am.sample() == "only" for _ in range(20))

    def test_sampled_frequencies_approximate_the_given_weights(self):
        """The core statistical correctness check for a weighted
        sampler: over many draws, each item's observed frequency
        must land close to its weight's share of the total - not
        exactly equal (this is random, after all), but within a
        generous tolerance that a correctly implemented alias
        method comfortably satisfies and a broken one (e.g. uniform
        sampling that ignores weights entirely) would clearly fail."""
        items = ["a", "b", "c"]
        weights = [1, 2, 7]
        am = AliasMethod(items, weights, rng=random.Random(42))

        draws = 100_000
        counts = collections.Counter(am.sample() for _ in range(draws))
        total_weight = sum(weights)
        for item, weight in zip(items, weights):
            expected_fraction = weight / total_weight
            observed_fraction = counts[item] / draws
            assert abs(expected_fraction - observed_fraction) < 0.01

    def test_items_with_zero_weight_are_never_sampled(self):
        am = AliasMethod(["a", "b"], [1, 0], rng=random.Random(1))
        assert all(am.sample() == "a" for _ in range(500))


class TestReservoirSampleValidation:
    def test_k_less_than_one_raises(self):
        with pytest.raises(ValueError):
            reservoir_sample(range(10), 0)

    def test_a_stream_shorter_than_k_raises(self):
        with pytest.raises(ValueError):
            reservoir_sample(range(3), 5)


class TestReservoirSampleBasics:
    def test_the_sample_has_exactly_k_elements(self):
        sample = reservoir_sample(range(100), 10, rng=random.Random(1))
        assert len(sample) == 10

    def test_every_sampled_element_actually_came_from_the_stream(self):
        stream = list(range(50))
        sample = reservoir_sample(stream, 5, rng=random.Random(1))
        assert all(item in stream for item in sample)

    def test_sampling_exactly_k_items_from_a_k_item_stream_returns_all_of_them(self):
        stream = list(range(10))
        sample = sorted(reservoir_sample(stream, 10, rng=random.Random(1)))
        assert sample == stream


class TestReservoirSampleUniformity:
    def test_every_item_is_selected_with_roughly_equal_frequency_over_many_trials(self):
        """The core statistical correctness check for reservoir
        sampling: every item in the stream should have
        approximately the same k/n chance of ending up in the final
        sample, regardless of its position in the stream - a buggy
        implementation commonly favors items seen early (or late),
        which would show up here as a systematic skew rather than
        the expected roughly-uniform spread."""
        rng = random.Random(2)
        n, k, trials = 50, 5, 20_000
        counts = collections.Counter()
        for _ in range(trials):
            counts.update(reservoir_sample(range(n), k, rng=rng))

        expected = trials * k / n
        variance = trials * (k / n) * (1 - k / n)
        std_dev = variance**0.5
        max_z_score = max(abs(counts[i] - expected) / std_dev for i in range(n))
        assert max_z_score < 5  # a generous bound; a real bias would far exceed this
