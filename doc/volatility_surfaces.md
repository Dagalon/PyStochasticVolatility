# Volatility smiles, term structures, and local volatility

[Documentation index](README.md)

## Quantities and coordinates

The surface code works with both implied volatility and total implied variance:

$$
w(T,z)=T\,\sigma_{\rm imp}(T,z)^2.
$$

SVI uses $z=\log(K/F)$, while the lognormal SABR approximation is called with $\log(F/K)$. These signs matter for skew derivatives. A callback receiving log underlying, as in the lognormal PDE, receives $x=\log F_t$, which is a different coordinate again.

## Raw SVI

The implementation in [SVITools.py](../VolatilitySurface/Tools/SVITools.py) uses

$$
w(z)=a+b\left[\rho(z-m)+\sqrt{(z-m)^2+\sigma^2}\right].
$$

Its argument order is `(a,b,rho,sigma,m,z)`. Some publications list `m` before `sigma`; use the source signature when translating a calibration.

The scalar total-variance kernel can be used directly:

```python
import numpy as np
from VolatilitySurface.Tools.SVITools import svi_total_imp_var_jit

parameters = (0.01, 0.1, -0.4, 0.2, 0.0)  # a, b, rho, sigma, m
maturity = 1.0
log_moneyness = np.array([-0.1, 0.0, 0.1])
total_variance = np.array([
    svi_total_imp_var_jit(*parameters, float(z))
    for z in log_moneyness
])
implied_volatility = np.sqrt(total_variance/maturity)
assert np.all(total_variance > 0.0)
print(implied_volatility)
```

The shape parameters do not enforce no-arbitrage by themselves. A calibration should check positive total variance, sensible wing behavior, nonnegative implied density, and calendar consistency over its relevant domain.

## SABR smile approximations

[SABRTools.py](../VolatilitySurface/Tools/SABRTools.py) contains lognormal, normal, CEV-related, and quadratic-payoff approximation functions. The lognormal `sabr_vol_jit(alpha,rho,v,z,t)` is a beta-one approximation with `z=log(F/K)` and `v` denoting volatility of volatility. Its short-time correction is an asymptotic formula, not an exact option-pricing identity.

`sabr_normal_jit` uses forward and strike levels for the beta-zero approximation. A normal volatility and a lognormal volatility have different units, so they cannot be substituted into each other's pricing formulas.

## Term structures

[TermStructureVolatility.py](../VolatilitySurface/TermStructureVolatility.py) defines SABR and SVI surface classes with QuantLib value dates and day counters. Date dictionaries use serial-number keys in the relevant constructors.

The SVI surface interpolates slice total variance at a fixed log-moneyness and converts to volatility at the query maturity. Outside the supplied slice-date range, the same endpoint SVI total-variance slice is reused before dividing by the query time. This is not flat implied-volatility extrapolation.

The SABR surface parameterizes correlation and volatility of volatility over time, derives alpha from an ATM level, and interpolates ATM total variance between supplied dates. Its outer ATM treatment differs from SVI. Verify the selected class's interpolation and extrapolation rules before building a local volatility surface.

High-level wrappers include unfinished derivatives, serialization dependencies, and inconsistent argument forwarding in some `IVParametric` methods. The runnable SVI example above deliberately uses the direct total-variance kernel. These classes are a map of available components, not a guarantee that every convenience method is complete.

## Dupire methodology

For a sufficiently smooth total-variance surface expressed at fixed forward log-moneyness, the implemented local variance formula is

$$
\sigma_{\rm loc}^2(T,z)=
\frac{w_T}{
\left(1-\frac{zw_z}{2w}\right)^2
-\frac14\left(\frac14+\frac1w\right)w_z^2
+\frac12w_{zz}}.
$$

[DupireFormulas.local_vol_from_variance](../AnalyticEngines/LocalVolatility/Dupire/DupireFormulas.py) returns **local variance**, despite the `local_vol` name. The neighboring `local_vol_from_implied_vol` routine returns a volatility by taking a square root. Match the output quantity to the consuming callback.

A flat implied-volatility surface is a useful consistency check:

```python
import numpy as np
from AnalyticEngines.LocalVolatility.Dupire.DupireFormulas import local_vol_from_variance

sigma, maturity = 0.2, 1.0
variance = local_vol_from_variance(
    0.0, sigma*sigma*maturity, 0.0, 0.0, sigma*sigma
)
assert np.isclose(variance, sigma*sigma)
local_volatility = np.sqrt(variance)
print(local_volatility)
```

The [NonParametricLV.py](../AnalyticEngines/LocalVolatility/Dupire/NonParametricLV.py) adapters connect selected surface objects to local volatility calculations. Verify their coordinate and date arguments before passing them to a simulation or PDE callback.

## Calibration workflow

1. Fix the forward curve, discount factors, time convention, and quote type.
2. Convert prices or volatilities consistently and specify the fitting objective and weights.
3. Fit smile parameters with appropriate constraints; retain the residuals by strike and maturity.
4. Check static arbitrage and the behavior between and outside calibration points.
5. Validate derivatives using finite differences before relying on analytical helper functions for calibration sensitivities or Dupire inputs.
6. Compare prices from the fitted surface with numerical local-volatility prices, separating calibration error from solver error.

The repository includes research calibration scripts under [Examples/Svi](../Examples/Svi/), including an SSVI workflow. Such scripts are separate from a general reusable calibration API. No universal arbitrage-free calibration service is provided by the surface classes.
