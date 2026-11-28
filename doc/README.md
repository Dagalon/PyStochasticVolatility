# Documentation

PyStochasticVolatility contains numerical implementations and experiments accompanying *Malliavin Calculus and Stochastic Volatility*. This documentation describes the code in this repository, including its function-based APIs and implementation-specific conventions.

## Reading guide

| Document | What it covers |
| --- | --- |
| [Installation](installation.md) | Python and dependency requirements, environment setup, and running modules |
| [Architecture and conventions](architecture.md) | Package responsibilities, data flow, array shapes, units, and return values |
| [Models](models.md) | Heston, SABR, local volatility, rough volatility, and additional simulation components |
| [Monte Carlo](monte_carlo.md) | Simulation, payoff evaluation, random numbers, sampling error, and variance reduction |
| [Fourier pricing](fourier_pricing.md) | Characteristic functions, COS expansions, integration, and truncation choices |
| [PDE solver](pde_solver.md) | The backward equation, meshes, difference operators, time schemes, and boundaries |
| [Volatility surfaces](volatility_surfaces.md) | SVI, SABR, total variance interpolation, and Dupire local volatility |
| [Malliavin methods and approximations](malliavin_and_asymptotics.md) | Weighted Greeks, payoff localization, asymptotic expansions, and variance estimators |
| [Numerical methodology](numerical_methodology.md) | Choosing a method, separating error sources, convergence studies, and reproducibility |
| [Examples](examples.md) | A map of the runnable snippets and existing research scripts |
| [Development and validation](development.md) | Test commands, coverage, implementation boundaries, and contribution practices |

For a first calculation, follow the [root README](../README.md), then read the architecture and methodology guides. For the recently revised finite difference implementation, read the PDE guide and run the regression tests described in the development guide.

## Scope

The repository combines reusable numerical functions, instrument wrappers, and exploratory scripts. An implemented model, an enum entry, and an example script do not all imply the same level of API completeness or test coverage. The guides identify these distinctions and link to the relevant source files.

Standalone Python examples in these documents are intended to run from the repository root in the project environment. Mathematical conventions are explained alongside the code that uses them; parameter orders are not interchangeable between modules.
