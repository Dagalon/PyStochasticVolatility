"""Small deterministic checks of simulation transitions and output contracts."""

import unittest

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import ncx2

from MC_Engines.GenericSDE.SDESimulation import get_euler_step, sde_euler_simulation
from MC_Engines.MC_Heston import Heston_Engine, HestonTools
from MC_Engines.MC_LocalVol import LocalVolEngine
from Tools.RNG import RndGenerator
from Tools.Types import EULER_SCHEME_TYPE, HESTON_OUTPUT, LOCAL_VOL_OUTPUT
from Tools.Types import TYPE_STANDARD_NORMAL_SAMPLING as Sampling


class FixedNormalDraws:
    """Supply prescribed shocks so path checks have no sampling uncertainty."""

    def __init__(self, columns):
        self.columns = iter(columns)

    def normal(self, mu=0., sigma=1., size=None, sampling_type=None):
        value = np.array(next(self.columns), dtype=float)
        if value.shape != (size,):
            raise AssertionError('Unexpected normal draw size')
        return value


class HestonTransitionTests(unittest.TestCase):
    def test_cir_conditional_moments_match_noncentral_chi_square_distribution(self):
        kappa, theta, epsilon, initial, time = 1.5, .04, .3, .07, .6
        decay = np.exp(-kappa*time)
        scale = epsilon**2*(1-decay)/(4*kappa)
        degrees = 4*kappa*theta/epsilon**2
        noncentrality = initial*decay/scale
        mean, variance = ncx2.stats(degrees, noncentrality, scale=scale, moments='mv')
        self.assertAlmostEqual(HestonTools.v_t_conditional_mean(kappa, theta, initial, .2, .2+time),
                               mean, places=13)
        self.assertAlmostEqual(HestonTools.v_t_conditional_variance(kappa, theta, epsilon, initial, .2, .2+time),
                               variance, places=13)

    def test_zero_vol_of_vol_has_deterministic_variance(self):
        self.assertEqual(HestonTools.v_t_conditional_variance(1.5, .04, 0., .07, 0., 1.), 0.)

    def test_quadratic_gaussian_moment_matching(self):
        mean, variance = .04, .00064
        shift, scale = HestonTools.matching_qe_moments_qg(mean, variance)
        nodes, weights = hermgauss(12)
        values = scale*(shift+np.sqrt(2)*nodes)**2
        expectation = np.dot(weights, values)/np.sqrt(np.pi)
        second_moment = np.dot(weights, values**2)/np.sqrt(np.pi)
        self.assertAlmostEqual(expectation, mean, places=13)
        self.assertAlmostEqual(second_moment-expectation**2, variance, places=13)

    def test_seeded_heston_simulation_replays_all_outputs(self):
        arguments = dict(t0=0., t1=.5, parameters=[1.5, .04, .3, -.6], f0=100., v0=.04,
                         no_paths=12, no_time_steps=5, type_random_numbers=Sampling.REGULAR_WAY)
        first = Heston_Engine.get_path_multi_step(**arguments, rnd_generator=RndGenerator(139))
        second = Heston_Engine.get_path_multi_step(**arguments, rnd_generator=RndGenerator(139))
        self.assertEqual(set(first), set(second))
        for key in first:
            with self.subTest(output=key.name):
                assert_array_equal(first[key], second[key])
                self.assertTrue(np.all(np.isfinite(first[key])))
        self.assertEqual(first[HESTON_OUTPUT.PATHS].shape, (12, 5))
        self.assertEqual(first[HESTON_OUTPUT.INTEGRAL_VARIANCE_PATHS].shape, (12, 4))
        assert_allclose(first[HESTON_OUTPUT.PATHS][:, 0], 100.)
        assert_allclose(first[HESTON_OUTPUT.SPOT_VARIANCE_PATHS][:, 0], .04)
        self.assertTrue(np.all(first[HESTON_OUTPUT.SPOT_VARIANCE_PATHS] >= 0.))


class EulerTests(unittest.TestCase):
    def test_lognormal_euler_matches_exact_gbm_with_prescribed_increments(self):
        noise = np.array([[.2, -1., .4], [-.3, .1, 1.2]])
        initial, rate, volatility, maturity = 100., .03, .2, .6
        actual = sde_euler_simulation(0., maturity, initial, 4, 2, noise,
                                      lambda t, x: rate*x, lambda t, x: volatility*x,
                                      EULER_SCHEME_TYPE.LOG_NORMAL)
        times = np.linspace(0., maturity, 4)
        brownian = np.c_[np.zeros(2), np.cumsum(noise*np.sqrt(np.diff(times)), axis=1)]
        expected = initial*np.exp((rate-.5*volatility**2)*times+volatility*brownian)
        assert_allclose(actual, expected, atol=1e-12)

    def test_standard_euler_clips_negative_states_without_changing_input(self):
        state = np.array([1., 2.])
        original = state.copy()
        actual = get_euler_step(state, 1., np.array([-3., 1.]), np.zeros(2), np.ones(2))
        assert_allclose(actual, [0., 3.])
        assert_array_equal(state, original)


class LocalVolatilityTests(unittest.TestCase):
    def setUp(self):
        self.noise = np.array([[.2, -.3], [-.4, .5], [.1, -.2]])
        self.arguments = dict(t0=.1, t1=.7, f0=1., no_paths=2, no_time_steps=4,
                              type_random_number=Sampling.REGULAR_WAY,
                              local_vol=lambda t, x: .3*np.ones(x.size))

    def test_constant_local_vol_paths_match_exact_lognormal_and_normal_paths(self):
        times = np.linspace(.1, .7, 4)
        brownian = np.c_[np.zeros(2), np.cumsum(self.noise.T*np.sqrt(np.diff(times)), axis=1)]
        cases = ((LocalVolEngine.get_path_multi_step,
                  np.exp(-.5*.3**2*(times-times[0])+.3*brownian)),
                 (LocalVolEngine.get_bachelier_path_multi_step, 1.+.3*brownian))
        for engine, expected in cases:
            with self.subTest(engine=engine.__name__):
                result = engine(**self.arguments, rnd_generator=FixedNormalDraws(self.noise))
                assert_allclose(result[LOCAL_VOL_OUTPUT.PATHS], expected, atol=1e-13)
                assert_allclose(result[LOCAL_VOL_OUTPUT.TIMES], times)
                assert_allclose(result[LOCAL_VOL_OUTPUT.INTEGRAL_VARIANCE_PATHS],
                                np.broadcast_to(.3**2*np.diff(times), (2, 3)), atol=1e-14)

    def test_spot_variance_includes_squared_initial_volatility(self):
        for engine in (LocalVolEngine.get_path_multi_step, LocalVolEngine.get_bachelier_path_multi_step):
            with self.subTest(engine=engine.__name__):
                result = engine(**self.arguments, rnd_generator=FixedNormalDraws(self.noise))
                assert_allclose(result[LOCAL_VOL_OUTPUT.SPOT_VARIANCE_PATHS], .3**2, atol=1e-14)

    def test_extra_observation_date_survives_in_returned_times(self):
        arguments = dict(self.arguments, t0=0., t1=1., no_time_steps=3)
        result = LocalVolEngine.get_path_multi_step(
            **arguments, rnd_generator=RndGenerator(71), extra_sampling_points=[.35])
        self.assertTrue(np.any(np.isclose(result[LOCAL_VOL_OUTPUT.TIMES], .35, atol=1e-14, rtol=0.)),
                        'Requested observation date was replaced by a uniform-grid date')


if __name__ == '__main__':
    unittest.main()
