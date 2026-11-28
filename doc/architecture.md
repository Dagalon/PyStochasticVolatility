# Architecture and conventions

[Documentation index](README.md)

## Package responsibilities

| Package | Responsibility | Main entry points |
| --- | --- | --- |
| `AnalyticEngines` | Characteristic functions, COS pricing, local volatility formulas, and analytical approximations | `FourierMethod`, `MalliavinMethod`, `LocalVolatility`, `VolatilityTools` |
| `MC_Engines` | Model-specific paths and auxiliary stochastic integrals | Functions named `get_path_multi_step`, plus specialized samplers |
| `MC_Pricers` | Payoff statistics, control-variate routines, and weighted Greeks | `EuropeanPricers`, `ForwardStartEuropeanPricers`, `GreeksEuropeanPricer` |
| `Instruments` | Strike, option type, trade direction, and payoff/pricer wrappers | `EuropeanOption`, `QuadraticEuropeanOption`, `DigitalEuropeanOption`, `ForwardStartEuropeanOption` |
| `VolatilitySurface` | Parametric smiles and term structures | `IVParametric`, `TermStructureVolatility`, `Tools` |
| `Solvers` | One-dimensional PDE components and Euler integration helpers | `PDE_Solver`, `ODE_Solver`, legacy ODE modules |
| `FractionalBrownian` | Fractional Gaussian covariance and sampling routines | `fBM`, `ToolsFBM` |
| `Tools` | Shared enums, RNG, mathematical kernels, meshes, and Bachelier helpers | `Types`, `RNG`, `AnalyticTools`, `Bachelier` |
| `Examples` | Book experiments and research workflows | `Book/Chapter1` through `Book/Chapter11`, `SVI`, and other topic-specific directories |
| `tests/pde_solver` | Finite difference regression tests and numerical measurements | `test_numerics`, `test_boundaries_and_state`, `benchmark_numerics` |
| Other `tests` subpackages | Focused unit tests for pricing, random numbers, simulations, and smiles | `analytic_engines`, `pricers`, `tools`, `mc_engines`, `volatility_surface` |

The architecture is primarily function based. There is no universal model object, pricing service, or common parameter dictionary accepted by every engine.

## Calculation flows

Monte Carlo calculations generally follow:

```text
model parameters + RNG + time grid
                |
                v
         simulation engine
                |
                v
     enum-keyed output dictionary
                |
                v
 instrument / payoff statistics / Greek estimator
                |
                v
       discounting and reporting
```

A Fourier calculation passes a characteristic-function callable to a COS routine or an integration formula. A PDE calculation combines coefficient callbacks, a terminal condition, meshes, a boundary condition, and a time scheme. These paths share mathematical inputs, but their APIs remain distinct.

## Array and dictionary conventions

For an engine returning `P` paths on `N` time nodes, the usual shapes are:

| Quantity | Typical shape | Interpretation |
| --- | --- | --- |
| Simulated underlying | `(P, N)` | One path per row, time along columns |
| Spot variance or volatility | `(P, N)` | Check the output key to distinguish variance from volatility |
| Interval-integrated variance | `(P, N-1)` | One integral estimate per time interval |
| Terminal Malliavin weight | `(P,)` | One weight per path |
| Sampling times | `(N,)` | Actual output dates; do not reconstruct them from a requested count |
| PDE solution grid | `(Nx, Nt)` | Space along rows, time along columns |

Output keys are enum members from [Tools/Types.py](../Tools/Types.py), for example `HESTON_OUTPUT.PATHS`. They are not strings such as `"PATHS"`. Different engines populate different subsets of their output enum; inspect the returned dictionary instead of assuming every enum member is available.

Most `no_time_steps` arguments are passed to `np.linspace` as a node count. Thus `N` requested nodes normally create `N-1` intervals. Additional sampling-date handling is engine specific.

## Financial units

- Unless a QuantLib date API is explicitly involved, time inputs are floating-point year fractions. Keep the annualization convention consistent with model parameters.
- A normal volatility has underlying units per square root of time. A lognormal volatility is a relative volatility per square root of time.
- Heston `v0` and `theta` are variances. Rough Bergomi `sigma_0` and SABR `alpha` are volatility levels.
- Integrated variance has units of variance times time. Annualized realized variance is the accumulated integral divided by elapsed time.
- Many simulation engines evolve an underlying with no explicit risk-free drift. Interpret their `f0` as a forward or a zero-rate underlying for the calculation, and handle deterministic discounting outside the engine.

## Pricing results and instrument wrappers

For unit-notional bought vanilla options, `EuropeanOption.get_price` delegates to kernels returning `[mean payoff, estimated standard error, exercise frequency]`. It returns aggregate statistics, not the payoff on every path. Forward-start kernels normally return two statistics, and control-variate routines have their own result layouts.

Instrument wrappers can multiply the entire statistics vector by notional and trade sign. For reporting positions, keep a nonnegative standard error by applying absolute notional to uncertainty and signed notional to the price. See the [Monte Carlo guide](monte_carlo.md).

## Source and API naming

Import paths preserve the spelling in the repository, including `CharesticFunctions`, `HestonCharesticFunction`, and `BoundariesConditions`. Correcting the English spelling in an import does not locate an alternative module.

Use `Tools.Types` enums when calling instrument and engine APIs. PDE scheme and boundary enums are defined separately in `Solvers.PDE_Solver.Types`.
