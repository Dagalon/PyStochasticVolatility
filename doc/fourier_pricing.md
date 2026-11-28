# Characteristic functions and Fourier pricing

[Documentation index](README.md)

## Components

[AnalyticEngines/FourierMethod](../AnalyticEngines/FourierMethod/) contains characteristic functions, payoff expansion blocks, COS reconstruction routines, and comparison examples. The instrument layer also exposes selected Heston and Bates Fourier-integral formulas.

The characteristic function convention is

$$
\phi(u)=E[\exp(iuX_T)],
$$

where $X_T$ must be the same log-variable assumed by the pricing routine. `COSRepresentation.get_european_option_price` expects a vectorized callable for the log-underlying characteristic function and a NumPy array of positive strikes. Its strike-adjustment step accounts for log strike internally.

## COS methodology

On a chosen interval $[a,b]$, the COS method reconstructs a density using frequencies $u_k=k\pi/(b-a)$. Its density coefficients are approximated by

$$
A_k=\frac{2}{b-a}\Re\left[\phi(u_k)e^{-iu_ka}\right].
$$

Payoff coefficients are integrated analytically over the in-the-money region. The zero-frequency contribution receives half weight. The implementation combines these coefficients and applies strike scaling in [COSRepresentation.py](../AnalyticEngines/FourierMethod/COSMethod/COSRepresentation.py).

There are two separate approximation choices: the truncation interval and the number of cosine terms. Increasing the term count cannot recover probability mass excluded by an unsuitable interval. In option pricing the interval should cover the relevant log-moneyness range across the chosen strikes; a very wide interval can require more terms.

## A standalone benchmark with a lognormal characteristic function

This zero-rate example checks the actual COS API against a Black–Scholes call:

```python
import numpy as np
from scipy.stats import norm

from AnalyticEngines.FourierMethod.COSMethod import COSRepresentation
from Tools.Types import TypeEuropeanOption

forward, maturity, volatility = 100.0, 1.0, 0.2
strikes = np.array([90.0, 100.0, 110.0])

def characteristic_function(u):
    mean = np.log(forward) - 0.5 * volatility**2 * maturity
    return np.exp(1j*u*mean - 0.5*volatility**2*maturity*u*u)

prices = COSRepresentation.get_european_option_price(
    TypeEuropeanOption.CALL, -3.0, 3.0, 256, strikes,
    characteristic_function,
)
d1 = (np.log(forward/strikes) + 0.5*volatility**2*maturity) / (
    volatility*np.sqrt(maturity)
)
d2 = d1 - volatility*np.sqrt(maturity)
reference = forward*norm.cdf(d1) - strikes*norm.cdf(d2)
np.testing.assert_allclose(prices, reference, atol=1e-7, rtol=0.0)
print(prices)
```

The COS function does not apply a discount factor. If the characteristic function represents a forward distribution under a suitable pricing measure, multiply the resulting expected payoff by the corresponding discount factor outside this function.

## Heston characteristic functions

The existing Heston entry points are functions, not a `HestonCOSPricer` class. A callable can be built with `functools.partial`:

```python
from functools import partial
import numpy as np

from AnalyticEngines.FourierMethod.CharesticFunctions import HestonCharesticFunction
from AnalyticEngines.FourierMethod.COSMethod import COSRepresentation
from Tools.Types import TypeEuropeanOption

cf = partial(
    HestonCharesticFunction.get_trap_cf,
    t=1.0, x=np.log(100.0), v=0.04, r_t=0.0,
    theta=0.04, rho=-0.6, k=1.5, epsilon=0.3,
    b=1.5, u=-0.5,
)
prices = COSRepresentation.get_european_option_price(
    TypeEuropeanOption.CALL, -3.0, 3.0, 512,
    np.array([90.0, 100.0, 110.0]), cf,
)
assert np.all(np.isfinite(prices))
print(prices)
```

The `get_trap_cf` variant changes the algebraic representation of the complex characteristic function. Representation and branch choices matter when evaluating complex square roots and logarithms over a frequency grid.

[JumpDiffusionCharesticFunction.py](../AnalyticEngines/FourierMethod/CharesticFunctions/JumpDiffusionCharesticFunction.py) contains Merton, Bates, CGMY-with-Brownian, NIG-with-Brownian, and variance-gamma characteristic functions. Their parameter signatures and drift normalizations differ; they are not plug-compatible parameter vectors.

## Direct integration and verification

`EuropeanOption.get_analytic_value` contains Heston Attari, standard Heston, Heston Lewis, and Bates Lewis branches selected with `ANALYTIC_MODEL`. Selected branches compute Greek results when requested. The Black–Scholes and SABR enum branches are placeholders; their presence is not an implemented pricing path.

For verification, compare COS and integration only after matching the characteristic-function convention, initial variance, rates, maturity, strike, and discounting. Check $\phi(0)=1$, basic price bounds, put-call parity, and stability under changes to frequency resolution and integration/truncation choices.

The [existing Fourier examples](../AnalyticEngines/FourierMethod/Examples/) show method comparisons, density reconstruction, and jump-model usage. They are research scripts rather than an exhaustive test suite.
