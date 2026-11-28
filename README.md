# PyStochasticVolatility

PyStochasticVolatility is a Python numerical library accompanying *Malliavin Calculus and Stochastic Volatility*. It combines stochastic-volatility simulation, Fourier pricing, one-dimensional PDE solvers, implied-volatility surfaces, Malliavin estimators, and research examples.

The code exposes model-specific functions and instrument wrappers. The documentation describes their actual parameter orders, return values, mathematical conventions, and current implementation boundaries.

## Contents

- [Capabilities](#capabilities)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Documentation](#documentation)
- [Project structure](#project-structure)
- [Numerical methodology](#numerical-methodology)
- [Tests and examples](#tests-and-examples)
- [Contributing and license](#contributing-and-license)

## Capabilities

| Area | Implemented components |
| --- | --- |
| Simulation | Heston, lognormal and normal SABR, local volatility, rough Bergomi, mixed/rough-volatility variants, and rate-model building blocks |
| Fourier methods | Characteristic functions, COS option pricing and density reconstruction, and selected Heston/Bates integration formulas |
| Finite differences | One-dimensional backward PDEs with explicit, implicit, Crank–Nicolson, and configurable theta schemes |
| Boundaries | Linear extrapolation, zero gradient, homogeneous Robin, and zero endpoint diffusion |
| Volatility surfaces | SVI/SABR formulas, term-structure components, and Dupire local-volatility calculations |
| Sensitivities and approximations | Selected Malliavin Greeks, localized payoff estimators, model expansions, and variance estimators |
| Supporting tools | Random generators, Sobol helpers, fractional Gaussian components, instrument wrappers, and book experiments |

The repository includes both reusable components and historical research code. API completeness and test coverage differ by module; see [development and validation](doc/development.md).

## Installation

The package declares **Python 3.11** (`>=3.11,<3.12`). Use [pyproject.toml](pyproject.toml) for dependency constraints and [uv.lock](uv.lock) for the locked environment.

With uv, from the repository root:

```shell
uv sync --locked --python 3.11
uv run python -m unittest discover -s tests/pde_solver -v
```

Alternatively, on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
```

On Linux or macOS:

```shell
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
```

Imports use the repository's top-level package names, such as `MC_Engines`, `Instruments`, and `Solvers`. There is no common `PyStochasticVolatility` facade. See [installation and execution](doc/installation.md) for environment details and troubleshooting.

## Quick start

The following prices a European call by solving the Black–Scholes PDE in log-space. It uses the current finite difference API and includes rates and dividends.

```python
import numpy as np

from Solvers.PDE_Solver.BoundariesConditions import Zero_Laplacian_BC
from Solvers.PDE_Solver.Meshes import LnUnderlyingMesh, Mesh, uniform_mesh
from Solvers.PDE_Solver.PDEOperators import LinearPDEOperator
from Solvers.PDE_Solver.PDEs import LN_BS_PDE, PDE
from Solvers.PDE_Solver.PDESolvers import FDSolver
from Solvers.PDE_Solver.TerminalConditions import TerminalCondition
from Solvers.PDE_Solver.Types import BoundaryConditionType, SchemeType

spot, strike, maturity = 100.0, 105.0, 1.0
rate, dividend, volatility = 0.05, 0.02, 0.2
mesh_x = LnUnderlyingMesh(
    rate, dividend, volatility, spot, maturity,
    0.99999999, uniform_mesh, 501,
)
mesh_t = Mesh(uniform_mesh, 301, 0.0, maturity)
pde = PDE.from_ipde_terms(LN_BS_PDE(rate, dividend, volatility))
operators = [
    LinearPDEOperator(mesh_x, pde, Zero_Laplacian_BC())
    for _ in range(2)
]
terminal = TerminalCondition(
    lambda mesh: np.maximum(np.exp(mesh.get_points())-strike, 0.0)
)
solver = FDSolver(
    mesh_t, mesh_x, operators, SchemeType.CRANK_NICOLSON,
    BoundaryConditionType.ZERO_LAPLACIAN, terminal,
)
solver.solver()
price = float(np.interp(
    np.log(spot), mesh_x.get_points(), solver.get_solution_grid()[:, 0]
))
print(f"PDE call price: {price:.8f}")
```

This setup gives approximately `6.98735148`; the analytical Black–Scholes value is approximately `6.98691953`. The difference is numerical approximation error. The [PDE guide](doc/pde_solver.md) explains the equation, discretization, boundaries, stability, and convergence checks.

For simulation and characteristic-function examples, see the [Monte Carlo](doc/monte_carlo.md) and [Fourier pricing](doc/fourier_pricing.md) guides.

## Documentation

The [documentation index](doc/README.md) provides a reading guide. The individual documents cover:

- [Installation and execution](doc/installation.md)
- [Architecture, units, arrays, and output conventions](doc/architecture.md)
- [Models and parameter conventions](doc/models.md)
- [Monte Carlo simulation and pricing](doc/monte_carlo.md)
- [Characteristic functions and Fourier pricing](doc/fourier_pricing.md)
- [One-dimensional PDE solver](doc/pde_solver.md)
- [Volatility surfaces and Dupire methodology](doc/volatility_surfaces.md)
- [Malliavin methods, approximations, and variance estimation](doc/malliavin_and_asymptotics.md)
- [Numerical methodology and reproducibility](doc/numerical_methodology.md)
- [Examples and workflows](doc/examples.md)
- [Development, validation, and implementation boundaries](doc/development.md)

## Project structure

```text
PyStochasticVolatility/
|-- AnalyticEngines/     Characteristic functions, pricing, and approximations
|-- Examples/           Book experiments and research scripts
|   |-- Book/           Chapter1 through Chapter11 experiments
|   |-- SVI/            SVI and SSVI calibration research
|   |-- Afi/            Additional research scripts
|   |-- DistributionApproximation/
|   |-- RatesExpansionsExample/
|   `-- RoughLocalVolatility/
|-- FractionalBrownian/ Fractional Gaussian covariance and sampling components
|-- Instruments/        European and forward-start instrument wrappers
|-- MC_Engines/         Model-specific simulation engines
|-- MC_Pricers/         Payoff statistics, control variates, and Greek estimators
|-- Solvers/            PDE components and ODE integration helpers
|-- Tools/              Enums, RNG, and shared mathematical functions
|-- VolatilitySurface/  Parametric smiles, term structures, and related tools
|-- doc/                English user and methodology documentation
|-- tests/              Unit tests and numerical regressions, including PDEs
|-- pyproject.toml      Package metadata and dependency constraints
`-- uv.lock             Locked dependency resolution
```

## Numerical methodology

Match the model, payoff, pricing measure, parameter units, and discounting before comparing methods. Separate simulation sampling error from time-step bias; separate PDE domain, spatial, temporal, boundary, and interpolation errors; and vary COS truncation range independently of term count.

Use independent reference problems and convergence studies rather than a single plausible price. The [methodology guide](doc/numerical_methodology.md) explains these steps, and the [architecture guide](doc/architecture.md) documents conventions that commonly affect comparisons.

## Tests and examples

Run all unit tests and numerical regressions in the project environment:

```shell
python -m unittest discover -s tests -v
```

The expanded suite has **98 test methods**: 86 currently pass, and 12 expose existing defects in pricing, RNG, smile derivatives, and local-volatility outputs. See the [test guide](tests/README.md) for coverage, reproducible commands, and the failing contracts.

Run only the finite difference regressions with:

```shell
python -m unittest discover -s tests/pde_solver -v
```

The PDE subset has **47 passing test methods**, including analytical heat/Black–Scholes/Bachelier comparisons, temporal and spatial convergence, dense matrix references, coupled boundary constraints, and solver reuse. Focused tests in other modules do not constitute a certification of every model or research script.

Print deterministic accuracy measurements with:

```shell
python -m tests.pde_solver.benchmark_numerics
```

An existing PDE example can be run from the repository root:

```shell
python -m Solvers.PDE_Solver.Examples.Example_1
```

Here `python` means the project environment interpreter; prefix commands with `uv run` when using uv. Some research scripts create plots, use large simulations, or expect local inputs. The [examples guide](doc/examples.md) helps select and adapt them.

## Contributing and license

Use the [development guide](doc/development.md) when changing a numerical method or adding a model. Document conventions and validate changes against independent references. Issues and pull requests are welcome in the [GitHub repository](https://github.com/Dagalon/PyStochasticVolatility).

The package metadata declares the Apache-2.0 license, and individual source files contain license notices. If using the library in academic work, reference this repository and the accompanying book *Malliavin Calculus and Stochastic Volatility* with the appropriate publication details.
