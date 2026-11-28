# Monte Carlo simulation and pricing

[Documentation index](README.md)

## Separate simulation from valuation

An engine creates paths and auxiliary quantities. A payoff kernel or instrument wrapper computes statistics from those outputs. Discounting and position reporting are separate decisions unless a particular function explicitly includes them.

For independent payoff observations $X_i$ and deterministic discount factor $D(0,T)$, the basic price estimator is

$$
\widehat P=D(0,T)\frac1P\sum_{i=1}^P X_i.
$$

The vanilla kernels estimate a standard error using the empirical second moment, with denominator $P$ in the variance estimate. Their uncertainty estimate covers sampling variability, not time-discretization bias.

## A complete Heston example

The following uses a zero-rate forward convention, regular independent sampling, and a unit-notional bought call:

```python
import numpy as np

from Instruments.EuropeanInstruments import EuropeanOption
from MC_Engines.MC_Heston import Heston_Engine
from Tools.RNG import RndGenerator
from Tools.Types import (
    HESTON_OUTPUT,
    TYPE_STANDARD_NORMAL_SAMPLING,
    TypeEuropeanOption,
    TypeSellBuy,
)

bundle = Heston_Engine.get_path_multi_step(
    t0=0.0,
    t1=1.0,
    parameters=[1.5, 0.04, 0.3, -0.6],  # kappa, theta, epsilon, rho
    f0=100.0,
    v0=0.04,
    no_paths=2000,
    no_time_steps=33,  # nodes: 32 intervals
    type_random_numbers=TYPE_STANDARD_NORMAL_SAMPLING.REGULAR_WAY,
    rnd_generator=RndGenerator(12345),
)

paths = bundle[HESTON_OUTPUT.PATHS]
times = bundle[HESTON_OUTPUT.TIMES]
option = EuropeanOption(
    strike=100.0,
    notional=1.0,
    buy_sell=TypeSellBuy.BUY,
    option_type=TypeEuropeanOption.CALL,
    spot=100.0,
    delta_time=1.0,
)
statistics = option.get_price(paths)
price, standard_error, exercise_frequency = statistics
assert paths.shape == (2000, times.size)
assert np.all(np.isfinite(statistics))
print(f"Undiscounted price: {price:.6f}")
print(f"Estimated standard error: {standard_error:.6f}")
print(f"Exercise frequency: {exercise_frequency:.4f}")
```

Increase both path count and temporal resolution for a convergence study; the small example is an API demonstration. Reset the seed by constructing a new `RndGenerator` or calling `set_seed` when reproducing a calculation.

## Inspecting engine output

The Heston output includes underlying paths, spot variance, interval-integrated variance, times, and terminal delta/gamma Malliavin weights. SABR and rough Bergomi have separate output enums and different populated keys. Read keys directly from the returned dictionary.

For an interval-integrated variance array, sum along the time axis to obtain one accumulated integral per path. Do not multiply these entries by the time step again. For a spot variance array, perform numerical time integration instead.

Dates require care: some engines merge `extra_sampling_points` into their grid, while Heston and local-volatility implementations subsequently rebuild a uniform grid. Always inspect the returned `TIMES` array when an exact observation or forward-start date matters.

## Rough-volatility simulation example

```python
import numpy as np

from MC_Engines.MC_RBergomi import RBergomi_Engine
from Tools.RNG import RndGenerator
from Tools.Types import RBERGOMI_OUTPUT, TYPE_STANDARD_NORMAL_SAMPLING

bundle = RBergomi_Engine.get_path_multi_step(
    t0=0.0,
    t1=0.5,
    parameters=[0.7, -0.6, 0.1],  # nu, rho, H
    f0=100.0,
    sigma_0=0.2,
    no_paths=256,
    no_time_steps=17,
    type_random_number=TYPE_STANDARD_NORMAL_SAMPLING.REGULAR_WAY,
    rnd_generator=RndGenerator(2026),
)
paths = bundle[RBERGOMI_OUTPUT.PATHS]
volatility = bundle[RBERGOMI_OUTPUT.SPOT_VOLATILITY_PATHS]
assert paths.shape == volatility.shape == (256, 17)
assert np.all(np.isfinite(paths))
print(paths.shape)
```

This engine's volatility normalization is described in [Models](models.md). Its covariance factorization is dense; path count and time-node count have different computational effects.

## Payoff and reporting conventions

For bought vanilla calls or puts with unit notional, the result layout is:

| Index | Meaning |
| --- | --- |
| `0` | Mean terminal payoff |
| `1` | Estimated standard error |
| `2` | Fraction of paths strictly in the money |

`EuropeanOption.get_price` accepts terminal values or a two-dimensional path array. For the latter, it selects the final column. It does not return a vector of individual payoffs. To obtain observations for custom statistics, evaluate the payoff directly with NumPy.

For nonzero rates under a forward convention, initialize the simulated forward consistently and apply the deterministic discount factor to the mean and its standard error. An instrument named `spot` does not automatically change the engine's drift convention.

For positions, a clear reporting convention is

$$
P_{\rm position}=\mathrm{sign}\,N\,D\,\widehat\mu,
\qquad
\mathrm{SE}_{\rm position}=|N|\,D\,\widehat{\mathrm{SE}}.
$$

The instrument wrappers can scale the entire returned vector, including frequency and error entries. Use unit-notional bought statistics when applying the reporting convention above. Construct a new instrument when changing a strike: existing payoff closures capture constructor values, so an `update_strike` field change should not be assumed to rebuild every payoff.

Forward-start payoffs use $\max(F_T-kF_{T_s},0)$ or its put counterpart; their strike is a multiplier. Call `update_forward_start_date_index` with the actual sampling times and verify that the selected grid date is the intended observation time.

## Random numbers and variance reduction

[RndGenerator](../Tools/RNG.py) wraps `numpy.random.RandomState` and provides normal, uniform, and Sobol helpers. Scalar-size antithetic normal calls generate opposite-sign pairs and require compatible even sizes. Tuple-size calls concatenate along a different axis and can change the requested shape. Engines also adjust path counts themselves, so inspect the actual returned shape rather than assuming one rule for every backend.

For antithetic estimators, estimate uncertainty from independent pair averages or independent batches. Applying an independent-path standard-error formula to correlated paths is not automatically valid. Sobol calculations likewise require an uncertainty methodology suited to quasi-Monte Carlo, rather than the ordinary IID error formula.

Control-variate routines are present in the vanilla and forward-start pricers. A conventional control variate uses a known control expectation:

$$
\widehat\mu_{CV}=\overline X-\widehat\beta(\overline C-E[C]).
$$

The existing kernels center controls using the sample control mean. Their adjusted sample mean therefore remains the raw payoff mean in exact arithmetic. A smaller reported adjusted path variance alone does not demonstrate reduced error of that mean; assess the complete estimator across independent seeds and use an independently justified control expectation when designing a new estimator.

See [Numerical methodology](numerical_methodology.md) for convergence and reproducibility practices, and [Malliavin methods](malliavin_and_asymptotics.md) for weighted sensitivities.
