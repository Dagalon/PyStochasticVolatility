"""Bachelier prices and implied-volatility inversion against normal formulas."""

import unittest

import numpy as np
from scipy.stats import norm

from Tools import Bachelier


class BachelierTests(unittest.TestCase):
    def test_prices_match_normal_payoff_expectation(self):
        for forward, strike in ((100., 95.), (100., 100.), (100., 105.), (-.01, .005)):
            for flag, sign in (('c', 1), ('p', -1)):
                with self.subTest(forward=forward, strike=strike, flag=flag):
                    volatility, maturity = (8., .7) if forward > 0 else (.03, 1.2)
                    deviation = volatility*np.sqrt(maturity)
                    d = (forward-strike)/deviation
                    expected = sign*(forward-strike)*norm.cdf(sign*d)+deviation*norm.pdf(d)
                    self.assertAlmostEqual(Bachelier.bachelier(forward, strike, maturity, volatility, flag),
                                           expected, places=12)

    def test_call_put_parity(self):
        forward, strike, maturity, volatility = 1.3, 1.1, .8, .3
        call = Bachelier.bachelier(forward, strike, maturity, volatility, 'c')
        put = Bachelier.bachelier(forward, strike, maturity, volatility, 'p')
        self.assertAlmostEqual(call-put, forward-strike, places=13)

    def test_implied_volatility_round_trip(self):
        for strike in (.9, 1., 1.15):
            for flag in ('c', 'p'):
                with self.subTest(strike=strike, flag=flag):
                    price = Bachelier.bachelier(1., strike, .75, .3, flag)
                    implied = Bachelier.implied_volatility(price, 1., strike, .75, flag)
                    self.assertAlmostEqual(implied, .3, places=8)

    def test_atm_price_is_homogeneous_in_volatility(self):
        base = Bachelier.bachelier(1., 1., 2., .2, 'c')
        self.assertAlmostEqual(Bachelier.bachelier(1., 1., 2., .6, 'c'), 3*base, places=13)


if __name__ == '__main__':
    unittest.main()
