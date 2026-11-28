# Numerical methodology

[Documentation index](README.md)

## Define the valuation problem first

Write down the payoff, valuation and observation dates, pricing measure, initial underlying, forward curve, discounting, and parameter units. Distinguish the mathematical model from the numerical approximation used to evaluate it.

For a deterministic discount factor and a forward-measure terminal payoff, the central object is $D(0,T)E[g(F_T)]$. For a diffusion, the corresponding backward PDE contains drift, diffusion, and any reaction/discount term. A characteristic-function method evaluates the same expectation through a transformed distribution. These representations are comparable only when their conventions match.

## Choose an appropriate method

| Method | Suitable use | Main numerical controls |
| --- | --- | --- |
| Closed-form or asymptotic helper | Fast benchmarks or approximations within a specified regime | Formula assumptions, expansion order, maturity/moneyness range |
| Fourier integration or COS | Terminal payoffs with a tractable characteristic function | Integration treatment, truncation range, term count, complex branches |
| Monte Carlo | Path-dependent quantities, stochastic integrals, simulation-based Greeks | Time mesh, path count, randomization, estimator design |
| One-dimensional PDE | Markovian one-state terminal-value problems | Domain, spatial mesh, time mesh, boundary condition, interpolation |
| Surface-based local volatility | Connecting a smooth implied surface to a local diffusion | Quote fit, surface derivatives, interpolation, arbitrage behavior |

The existing PDE solver is one dimensional. A Heston variance factor or a rough-volatility history cannot be added merely by selecting a different one-dimensional coefficient class.

## Separate error sources

A useful bookkeeping identity is

$$
\text{observed discrepancy}
=\text{model/convention mismatch}
+\text{deterministic approximation error}
+\text{sampling error}.
$$

This is a classification of possible contributions, not an assertion that all errors can be measured independently in one run. Investigate them with controlled experiments.

For PDEs, separate domain truncation, boundary approximation, spatial discretization, temporal discretization, and price interpolation. For Monte Carlo, separate time bias from the uncertainty of the sample mean. For COS, vary interval width separately from the number of terms. For surface methods, separate calibration residuals from errors caused by differentiating and interpolating the fit.

## Convergence studies

For a deterministic approximation with error $E(h)\approx Ch^p$, halving $h$ gives $E(h)/E(h/2)\approx2^p$. With an exact reference, estimate

$$
p\approx\frac{\log(E(h)/E(h/2))}{\log2}.
$$

Without an exact reference, compare successive approximations on appropriately matched grids. Keep other error sources smaller than the one being measured. A space-time refinement that changes both resolutions cannot identify which component controls the discrepancy.

For smooth solutions, the current uniform-grid PDE stencils have second-order spatial behavior. Implicit and explicit Euler are first order in time; Crank–Nicolson is second order for smooth problems. The time-dependent reaction regression specifically checks that both coefficient time levels are used.

For independent Monte Carlo observations with finite variance, standard error scales approximately as $P^{-1/2}$. Four times as many paths approximately halves sampling error, but it does not remove time-step bias. Use independent batches when checking this scaling and when assessing variance-reduction claims.

## Independent reference problems

Prefer reference problems whose answer does not reproduce the implementation under test:

- Compare a tridiagonal kernel to a separately assembled dense matrix and residual.
- Check spatial stencils on polynomials with exact derivatives, including a nonuniform mesh.
- Compare the heat equation against a Gaussian solution and compatible Neumann/Robin eigenfunctions.
- Compare constant-volatility option prices against Black–Scholes and Bachelier formulas.
- Test a time-dependent reaction equation with a known exponential solution to isolate temporal order.
- Compare complete boundary-constrained steps against dense systems with independently constructed boundary rows.

The implemented PDE checks follow these patterns; see [Development and validation](development.md).

## Basic invariants

Depending on the model and numerical method, useful diagnostics include finite values, nonnegative simulated variance, increasing dates, consistent array shapes, characteristic-function normalization, and price bounds.

For forward calls and puts under matching assumptions, put-call parity is $C-P=D(0,T)(F_0-K)$. An unconditional martingale diagnostic is useful for a driftless forward model, but its interpretation must include simulation error and the precise underlying discretization. A property of the continuous model is not automatically preserved by every discrete update.

## Reproducibility and performance

Record the source revision, Python and dependency versions, model parameter order, seed, sampling mode, actual returned dates, number of paths, mesh bounds, mesh sizes, scheme weight, boundary choice, and error reference. For market-data experiments, also retain input quotes, curve conventions, fit weights, and any preprocessing.

Measure Numba compilation separately from warm numerical execution. State whether timings include covariance factorization, path generation, payoff evaluation, and data transfer. Dense rough-volatility covariance factorization and full path/grid storage can dominate memory before payoff evaluation becomes expensive.

Use [benchmark_numerics.py](../tests/pde_solver/benchmark_numerics.py) for deterministic accuracy measurements. Its JSON output is an accuracy report, not a hardware performance benchmark.
