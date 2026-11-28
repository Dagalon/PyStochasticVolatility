"""Deterministic contracts for pseudo-random and Sobol sampling."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

from Tools.RNG import RndGenerator, norm_inv
from Tools.Types import TYPE_STANDARD_NORMAL_SAMPLING as Sampling


class RandomGeneratorTests(unittest.TestCase):
    def test_seed_reset_replays_mixed_draws(self):
        generator = RndGenerator(1729)
        first_uniform = generator.uniform(-2., 3., 12)
        first_normal = generator.normal(.7, 1.2, (3, 4))
        generator.set_seed(1729)
        assert_array_equal(generator.uniform(-2., 3., 12), first_uniform)
        assert_array_equal(generator.normal(.7, 1.2, (3, 4)), first_normal)

    def test_separate_generators_do_not_share_state(self):
        first, second = RndGenerator(91), RndGenerator(91)
        expected = first.normal(size=8)
        first.normal(size=100)
        assert_array_equal(second.normal(size=8), expected)

    def test_regular_draws_match_numpy_randomstate(self):
        generator = RndGenerator(22)
        reference = np.random.RandomState(22)
        assert_array_equal(generator.uniform(-1., 2., (2, 5)), reference.uniform(-1., 2., (2, 5)))
        assert_array_equal(generator.normal(1.3, .4, (3, 4)), reference.normal(1.3, .4, (3, 4)))

    def test_standard_antithetic_pairs_cancel(self):
        draws = RndGenerator(42).normal(size=20, sampling_type=Sampling.ANTITHETIC)
        self.assertEqual(draws.shape, (20,))
        assert_array_equal(draws[:10], -draws[10:])

    def test_antithetic_pairs_are_centered_on_requested_mean(self):
        mean = 1.5
        draws = RndGenerator(42).normal(mean, .7, 20, Sampling.ANTITHETIC)
        assert_allclose((draws[:10]+draws[10:])/2, mean, atol=1e-14)

    def test_inverse_normal_respects_location_and_scale(self):
        probabilities = np.array([.01, .1, .5, .9, .99])
        assert_allclose(norm_inv(1.7, .6, probabilities),
                        norm.ppf(probabilities, loc=1.7, scale=.6), atol=1e-13)

    def test_sobol_uniform_has_known_first_points_and_scales_bounds(self):
        reference = np.array([.5, .75, .25, .375])
        assert_array_equal(RndGenerator.uniform_sobol(size=4), reference)
        assert_allclose(RndGenerator.uniform_sobol(-2., 3., 4), -2.+5.*reference)

    def test_sobol_normal_vector_matches_inverse_cdf(self):
        probabilities = RndGenerator.uniform_sobol(size=16)
        assert_allclose(RndGenerator.normal_sobol(1.2, .3, 16),
                        norm.ppf(probabilities, loc=1.2, scale=.3), atol=1e-13)

    def test_sobol_normal_matrix_preserves_shape_and_distribution_transform(self):
        probabilities = RndGenerator.uniform_sobol(size=(8, 2))
        draws = RndGenerator.normal_sobol(1.2, .3, (8, 2))
        self.assertEqual(draws.shape, (8, 2))
        assert_allclose(draws, norm.ppf(probabilities, loc=1.2, scale=.3), atol=1e-13)


if __name__ == '__main__':
    unittest.main()
