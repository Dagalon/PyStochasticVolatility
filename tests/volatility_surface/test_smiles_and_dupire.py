"""Smile derivatives and local-volatility limits with independent references."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from AnalyticEngines.LocalVolatility.Dupire import DupireFormulas as dupire
from VolatilitySurface.Tools import SABRTools as sabr, SVITools as svi


class SVIContractsTests(unittest.TestCase):
    def setUp(self):
        self.parameters = np.array([.02, .12, -.4, .3, .05])  # a, b, rho, sigma, m

    def test_atm_center_value_matches_closed_form(self):
        a, b, rho, sigma, center = self.parameters
        self.assertAlmostEqual(svi.svi_total_imp_var_jit(a, b, rho, sigma, center, center),
                               a+b*sigma, places=14)

    def test_uncorrelated_smile_is_symmetric_about_center(self):
        parameters = self.parameters.copy()
        parameters[2] = 0.
        center = parameters[4]
        for offset in (.05, .3, 1.):
            with self.subTest(offset=offset):
                self.assertAlmostEqual(svi.svi_total_imp_var_jit(*parameters, center+offset),
                                       svi.svi_total_imp_var_jit(*parameters, center-offset), places=14)

    def test_log_moneyness_derivatives_match_finite_differences(self):
        z, step = .17, 1e-4
        value = lambda point: svi.svi_total_imp_var_jit(*self.parameters, point)
        expected = np.array([(value(z+step)-value(z-step))/(2*step),
                             (value(z+step)-2*value(z)+value(z-step))/step**2])
        actual = svi.get_derive_svi_to_z_jit(*self.parameters, z)
        assert_allclose(actual, expected, atol=5e-8, rtol=1e-6)

    def test_strike_derivatives_include_log_coordinate_chain_rule(self):
        forward, strike, step = 100., 93., .01
        value = lambda k: svi.svi_total_imp_var_jit(*self.parameters, np.log(k/forward))
        expected = np.array([(value(strike+step)-value(strike-step))/(2*step),
                             (value(strike+step)-2*value(strike)+value(strike-step))/step**2])
        actual = svi.get_derive_svi_to_k_jit(*self.parameters, strike, np.log(strike/forward))
        assert_allclose(actual, expected, atol=1e-10, rtol=1e-5)

    def test_parameter_gradient_matches_finite_differences(self):
        z, step = .17, 1e-6
        expected = np.empty(5)
        for index in range(5):
            plus, minus = self.parameters.copy(), self.parameters.copy()
            plus[index] += step
            minus[index] -= step
            expected[index] = (svi.svi_total_imp_var_jit(*plus, z)-svi.svi_total_imp_var_jit(*minus, z))/(2*step)
        actual = svi.get_gradient_svi_iv_to_parameters_jit(*self.parameters, z)
        assert_allclose(actual, expected, atol=1e-9, rtol=1e-7)


class DupireLimitsTests(unittest.TestCase):
    def test_flat_implied_volatility_returns_same_local_variance(self):
        for volatility, maturity, z in ((.2, .1, -.3), (.35, 2., .5), (.15, 1., 0.)):
            with self.subTest(volatility=volatility, maturity=maturity, z=z):
                actual = dupire.local_vol_from_variance(z, volatility**2*maturity, 0., 0., volatility**2)
                self.assertAlmostEqual(actual, volatility**2, places=14)

    def test_time_only_total_variance_returns_its_time_derivative(self):
        # w(t)=a*t+b*t^2 gives instantaneous local variance a+2*b*t.
        a, b, time = .03, .01, 1.7
        actual = dupire.local_vol_from_variance(.2, a*time+b*time*time, 0., 0., a+2*b*time)
        self.assertAlmostEqual(actual, a+2*b*time, places=14)

    def test_flat_surface_implied_volatility_form_returns_volatility(self):
        for strike, z in ((90., -.1), (100., 0.), (120., .2)):
            with self.subTest(strike=strike):
                actual = dupire.local_vol_from_implied_vol(.7, .23, z, strike, 0., 0., 0.)
                self.assertAlmostEqual(actual, .23, places=13)


class SABRLimitsTests(unittest.TestCase):
    def test_lognormal_zero_vol_of_vol_is_constant_volatility(self):
        for z in (-.2, 0., .3):
            with self.subTest(z=z):
                self.assertAlmostEqual(sabr.sabr_vol_jit(.2, -.4, 0., z, 1.2), .2, places=14)

    def test_normal_zero_vol_of_vol_is_constant_volatility_off_atm(self):
        for strike in (.02, .03, .04):
            with self.subTest(strike=strike):
                self.assertAlmostEqual(sabr.sabr_normal_jit(.03, strike, .01, -.4, 0., 1.2), .01, places=14)

    def test_normal_strike_derivative_matches_finite_difference(self):
        forward, strike, step = .03, .035, 1e-7
        value = lambda k: sabr.sabr_normal_jit(forward, k, .01, -.4, .3, 1.2)
        expected = (value(strike+step)-value(strike-step))/(2*step)
        self.assertAlmostEqual(sabr.sabr_normal_partial_k_jit(forward, strike, .01, -.4, .3, 1.2),
                               expected, places=8)


if __name__ == '__main__':
    unittest.main()
