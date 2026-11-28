"""Payoff statistics, option direction, terminal selection, and strike updates."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

from Instruments.EuropeanInstruments import DigitalEuropeanOption, EuropeanOption, QuadraticEuropeanOption
from MC_Pricers import EuropeanPricers as vanilla
from MC_Pricers import ForwardStartEuropeanPricers as forward_start
from Tools.Types import TypeEuropeanOption as Option, TypeSellBuy as Side


def payoff_statistics(payoff):
    """Use NumPy reductions as an independent reference for compiled loops."""
    return np.array([np.mean(payoff), np.std(payoff, ddof=0)/np.sqrt(payoff.size)])


class PayoffKernelTests(unittest.TestCase):
    def setUp(self):
        self.terminal = np.array([80., 93., 100., 104., 117.])

    def test_vanilla_call_and_put_statistics(self):
        for kernel, sign in ((vanilla.call_operator, 1), (vanilla.put_operator, -1)):
            with self.subTest(sign=sign):
                expected_payoff = np.maximum(sign*(self.terminal-100.), 0.)
                expected = np.r_[payoff_statistics(expected_payoff), np.mean(sign*(self.terminal-100.) > 0)]
                assert_allclose(kernel(self.terminal, 100.), expected, atol=1e-13)

    def test_quadratic_call_statistics(self):
        payoff = np.maximum(self.terminal-100., 0.)**2
        expected = np.r_[payoff_statistics(payoff), np.mean(self.terminal > 100.)]
        assert_allclose(vanilla.quadratic_call_operator(self.terminal, 100.), expected, atol=1e-13)

    def test_quadratic_put_statistics(self):
        payoff = np.maximum(100.-self.terminal, 0.)**2
        expected = np.r_[payoff_statistics(payoff), np.mean(self.terminal < 100.)]
        assert_allclose(vanilla.quadratic_put_operator(self.terminal, 100.), expected, atol=1e-13)

    def test_vanilla_empirical_put_call_parity(self):
        call = vanilla.call_operator(self.terminal, 100.)[0]
        put = vanilla.put_operator(self.terminal, 100.)[0]
        self.assertAlmostEqual(call-put, self.terminal.mean()-100., places=13)

    def test_smoothed_digital_call_and_put_statistics(self):
        terminal = np.array([80., 90., 99.5, 100., 100.5, 120.])
        call_payoff = np.clip((terminal-99.)/2., 0., 1.)
        for kernel, payoff in ((vanilla.digital_call_operator, call_payoff),
                               (vanilla.digital_put_operator, 1.-call_payoff)):
            with self.subTest(kernel=kernel.__name__):
                assert_allclose(kernel(terminal, 100., 1.), payoff_statistics(payoff), atol=1e-13)

    def test_payoff_kernels_preserve_terminal_input(self):
        original = self.terminal.copy()
        vanilla.call_operator(self.terminal, 100.)
        vanilla.put_operator(self.terminal, 100.)
        assert_array_equal(self.terminal, original)

    def test_forward_start_call_and_put_use_observed_start_level(self):
        paths = np.array([[100., 90., 120.], [100., 110., 105.], [100., 100., 80.]])
        strike_multiplier = 1.05
        for kernel, sign in ((forward_start.forward_start_call_operator, 1),
                             (forward_start.forward_start_put_operator, -1)):
            with self.subTest(sign=sign):
                payoff = np.maximum(sign*(paths[:, -1]-strike_multiplier*paths[:, 1]), 0.)
                assert_allclose(kernel(strike_multiplier, 1, paths), payoff_statistics(payoff), atol=1e-13)

    def test_black_scholes_kernel_prices_both_option_directions(self):
        forward, strike, volatility, maturity = 100., 105., .2, .7
        d1 = (np.log(forward/strike)+.5*volatility**2*maturity)/(volatility*np.sqrt(maturity))
        d2 = d1-volatility*np.sqrt(maturity)
        for sign in (1, -1):
            with self.subTest(sign=sign):
                expected = sign*(forward*norm.cdf(sign*d1)-strike*norm.cdf(sign*d2))
                self.assertAlmostEqual(vanilla.black_scholes(forward, strike, volatility, maturity, sign),
                                       expected, places=12)


class InstrumentTests(unittest.TestCase):
    def test_vanilla_instrument_uses_only_the_terminal_column(self):
        paths = np.array([[900., 80.], [1., 105.], [20., 120.]])
        for option_type, kernel in ((Option.CALL, vanilla.call_operator), (Option.PUT, vanilla.put_operator)):
            with self.subTest(option=option_type.name):
                option = EuropeanOption(100., 1., Side.BUY, option_type, 100., 1.)
                assert_allclose(option.get_price(paths), kernel(paths[:, -1], 100.))
                assert_allclose(option.get_price(paths[:, -1]), option.get_price(paths))

    def test_trade_direction_and_notional_scale_the_price(self):
        terminal = np.array([80., 110., 125.])
        bought = EuropeanOption(100., 1., Side.BUY, Option.CALL, 100., 1.).get_price(terminal)
        sold = EuropeanOption(100., 2.5, Side.SELL, Option.CALL, 100., 1.).get_price(terminal)
        self.assertAlmostEqual(sold[0], -2.5*bought[0], places=13)

    def test_updating_strike_rebuilds_payoff_for_each_instrument(self):
        terminal = np.array([90., 100., 103., 115.])
        for cls in (EuropeanOption, QuadraticEuropeanOption, DigitalEuropeanOption):
            with self.subTest(instrument=cls.__name__):
                extra = {'call_spread_parameter': 1.} if cls is DigitalEuropeanOption else {}
                option = cls(100., 1., Side.BUY, Option.CALL, 100., 1., **extra)
                option.update_strike(110.)
                reference = cls(110., 1., Side.BUY, Option.CALL, 100., 1., **extra)
                assert_allclose(option.get_price(terminal), reference.get_price(terminal), atol=1e-13)

    def test_digital_put_pays_below_strike(self):
        terminal = np.array([80., 90., 120.])  # Outside the smoothing band.
        option = DigitalEuropeanOption(100., 1., Side.BUY, Option.PUT, 100., 1., 1.)
        assert_allclose(option.get_price(terminal), payoff_statistics((terminal < 100.).astype(float)), atol=1e-13)


if __name__ == '__main__':
    unittest.main()
