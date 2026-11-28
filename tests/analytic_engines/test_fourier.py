"""Fourier pricing and densities against independent distribution formulas."""

from functools import partial
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm

from AnalyticEngines.FourierMethod.CharesticFunctions import HestonCharesticFunction as heston
from AnalyticEngines.FourierMethod.COSMethod import COSRepresentation as cos
from Tools.Types import TypeEuropeanOption as Option


class COSPricingTests(unittest.TestCase):
    def setUp(self):
        self.forward, self.volatility, self.maturity = 100., .35, 1.2
        self.strikes = np.array([60., 90., 100., 110., 140.])

    def cf(self, frequencies):
        variance = self.volatility**2*self.maturity
        return np.exp(1j*frequencies*(np.log(self.forward)-.5*variance)-.5*variance*frequencies**2)

    def test_call_and_put_prices_match_black_scholes(self):
        deviation = self.volatility*np.sqrt(self.maturity)
        d1 = np.log(self.forward/self.strikes)/deviation+.5*deviation
        d2 = d1-deviation
        for option, sign in ((Option.CALL, 1), (Option.PUT, -1)):
            with self.subTest(option=option.name):
                actual = cos.get_european_option_price(option, -5., 5., 512, self.strikes, self.cf)
                expected = sign*(self.forward*norm.cdf(sign*d1)-self.strikes*norm.cdf(sign*d2))
                self.assertEqual(actual.shape, self.strikes.shape)
                assert_allclose(actual, expected, atol=1e-9, rtol=0.)

    def test_prices_satisfy_put_call_parity_and_call_bounds(self):
        call = cos.get_european_option_price(Option.CALL, -5., 5., 512, self.strikes, self.cf)
        put = cos.get_european_option_price(Option.PUT, -5., 5., 512, self.strikes, self.cf)
        assert_allclose(call-put, self.forward-self.strikes, atol=1e-9, rtol=0.)
        self.assertTrue(np.all(call >= np.maximum(self.forward-self.strikes, 0.)-1e-9))
        self.assertTrue(np.all(call <= self.forward+1e-9))

    def test_reconstructed_density_matches_gaussian_pdf(self):
        mean, deviation = .3, .7
        locations = np.linspace(-3., 3., 51)
        cf = lambda u: np.exp(1j*u*mean-.5*deviation**2*u*u)
        actual = cos.get_cos_density(-8., 8., 128, cf, locations)
        assert_allclose(actual, norm.pdf(locations, loc=mean, scale=deviation), atol=1e-12, rtol=0.)

    def test_reconstructed_density_integrates_to_one(self):
        locations = np.linspace(-8., 8., 2001)
        density = cos.get_cos_density(-8., 8., 128, lambda u: np.exp(-.5*u*u+0j), locations)
        self.assertGreaterEqual(density.min(), -1e-12)
        self.assertAlmostEqual(np.trapz(density, locations), 1., places=11)


class HestonCharacteristicFunctionTests(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(t=.7, x=np.log(100.), v=.04, r_t=.02,
                               theta=.05, rho=-.6, k=1.5, epsilon=.3, b=1.5, u=-.5)

    def test_trap_characteristic_function_normalization_and_conjugate_symmetry(self):
        cf = partial(heston.get_trap_cf, **self.parameters)
        frequencies = np.array([0., .1, 1., 3.])
        values = cf(frequencies)
        self.assertAlmostEqual(abs(values[0]-1.), 0., places=14)
        assert_allclose(cf(-frequencies), values.conjugate(), atol=1e-13)
        self.assertTrue(np.all(np.abs(values) <= 1.+1e-13))

    def test_standard_and_trap_representations_agree_away_from_zero(self):
        frequencies = np.array([.1, .7, 2., 5.])
        assert_allclose(heston.get_cf(frequencies, **self.parameters),
                        heston.get_trap_cf(frequencies, **self.parameters), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
