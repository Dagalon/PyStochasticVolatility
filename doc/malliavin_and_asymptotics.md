# Malliavin methods, approximations, and variance estimation

[Documentation index](README.md)

## Weighted sensitivities

Malliavin integration by parts can move a parameter derivative from a payoff to a random weight. Schematically, under the required regularity and integrability conditions,

$$
\partial_\vartheta E[g(F_T)]
=E[g(F_T)\,W_\vartheta].
$$

The benefit is that a discontinuous or nonsmooth payoff need not be differentiated directly. The weight depends on the model, parameter, simulation convention, and time horizon. A weight computed by one engine is not a generic delta or gamma weight for another model.

The Heston and SABR engines return selected terminal weights through their output dictionaries. [GreeksEuropeanPricer.py](../MC_Pricers/GreeksEuropeanPricer.py) consumes terminal values and matching weight arrays. The instrument layer provides methods such as `get_malliavin_delta` and `get_malliavin_gamma`.

The implementations use localized payoff decompositions: a smooth local component contributes a pathwise term, and a remaining component is combined with a weight. The localization width affects variance and numerical behavior. Returned Greek statistics have their own layout, generally estimate and estimated standard error.

When interpreting a Greek, check whether the differentiated initial value is a spot or a forward and whether discounting, position sign, and notional have been included. Price and Greek wrapper methods should not be assumed to apply these factors identically.

## Validation of weighted Greeks

Use the same underlying model and payoff when comparing:

1. A weighted estimate and an analytical sensitivity where available.
2. A weighted estimate and a central finite difference with common random numbers.
3. Several finite-difference bump sizes to separate cancellation and truncation error.
4. Independent simulation batches to estimate the variability of each method.

Small variance levels, extreme correlation, and short maturities can amplify reciprocal factors in weights. Inspect the weight distribution, payoff-weight products, and estimator uncertainty. A stable price estimate does not establish a stable Greek estimate.

Automated tests cover the PDE implementation and selected pricing, sampling, and smile components. They do not certify the Malliavin estimators.

## Analytical and asymptotic components

| Location | Content |
| --- | --- |
| [MalliavinMethod/ExpansionTools.py](../AnalyticEngines/MalliavinMethod/ExpansionTools.py) | Model-specific volatility/variance swap and ATM approximation helpers |
| [MalliavinMethod/EuropeanOptionExpansion.py](../AnalyticEngines/MalliavinMethod/EuropeanOptionExpansion.py) | European option expansions with model-dependent corrections |
| [VolatilityTools/HestonTool.py](../AnalyticEngines/VolatilityTools/HestonTool.py) | Heston variance and volatility expectation approximations |
| [VolatilityTools/RoughSabrAnalytic.py](../AnalyticEngines/VolatilityTools/RoughSabrAnalytic.py) | Rough-SABR-style implied-volatility approximations |
| [LocalVolatility/Hagan/ExpansionLocVol.py](../AnalyticEngines/LocalVolatility/Hagan/ExpansionLocVol.py) | Separable local-volatility implied-volatility expansions and derivatives |
| [BetaZeroSabr](../AnalyticEngines/BetaZeroSabr/) | Normal SABR analytical and expansion building blocks |

An expansion organizes a price or volatility into a reference value and correction terms. Its useful regime depends on the expansion variable: maturity, volatility of volatility, distance from ATM, or another model scale. Establish that regime from the particular formula and its comparisons rather than treating all helpers as exact formulas.

Parameter orders can differ from simulation engines. For example, a SABR helper may read `[alpha,rho,nu]` while the engine reads `[alpha,nu,rho]`. Some branches are placeholders, including a rough Bergomi return path in `get_var_swap_apprx_price`; inspect the selected branch before interpreting a scalar result as a validated approximation.

The ODE helpers in [Solvers](../Solvers/) integrate deterministic-in-time functionals along supplied stochastic paths using Euler steps. Duplicate legacy module locations exist. They are building blocks for these calculations, rather than a general adaptive ODE solver interface.

## Variance estimation from paths

[VolatilityEstimators.py](../AnalyticEngines/VolatilityTools/VolatilityEstimators.py) provides empirical squared-increment and Fourier-kernel estimators, plus integration helpers for simulated variance paths.

For log-price observations, the realized quadratic-variation estimator is

$$
\widehat{[\log F]}_T=\sum_j
\left(\log F_{t_j}-\log F_{t_{j-1}}\right)^2.
$$

The empirical function squares increments of exactly the array supplied to it; it does not take logarithms automatically. Pass log prices when estimating log-return quadratic variation, and divide by elapsed time only when an annualized variance is required.

An integral computed from simulated variance is a different object from a realized estimator computed from underlying observations. Compare them while refining the observation mesh to investigate discretization and sampling effects. Fourier estimators introduce frequency and kernel parameters that require their own convergence study.
