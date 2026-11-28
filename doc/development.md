# Development and validation

[Documentation index](README.md)

## Run the regression suite

From the repository root with the project environment selected:

```shell
python -m unittest discover -s tests -v
```

With the checked Windows environment, the equivalent is:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite currently has 98 test methods, with additional cases exercised through subtests. It uses `unittest` and the project's existing numerical dependencies. No pytest dependency or development extra is required.

The checked result is 86 passing methods and 12 methods exposing existing defects. The complete run exits with status 1; the affected contracts are listed in the [test guide](../tests/README.md). There are no skipped or expected-failure markers.

To run the original 47-method PDE subset, which passes completely:

```shell
python -m unittest discover -s tests/pde_solver -v
```

For deterministic accuracy measurements:

```shell
python -m tests.pde_solver.benchmark_numerics
```

This command prints JSON with heat-equation spatial errors, time-dependent reaction errors, Black–Scholes price comparisons, and an implicit-boundary residual. It does not enforce tolerances itself; the test suite supplies acceptance checks.

## Coverage

| Area | Checks |
| --- | --- |
| Random numbers | Seed replay/isolation, NumPy agreement, antithetic centering, inverse-CDF and Sobol transformations |
| Payoffs and instruments | Aggregate statistics, put/call direction, quadratic and digital payoffs, forward-start observations, strike updates |
| Analytical pricing | Bachelier prices/inversion, COS prices and densities, Heston characteristic-function identities |
| Smiles and local volatility | SVI derivatives against finite differences, SABR constant-volatility limits, Dupire flat-surface limits |
| Simulation transitions | CIR moments, QE moment matching, seeded Heston output, exact constant-coefficient paths, variance and observation-date contracts |
| Tridiagonal algebra | Dense-reference products/solves, input preservation, one-node cases, dimension checks, and zero pivots |
| Meshes and operators | Generators, coherent updates, resizing, nonuniform polynomial derivatives, coefficient assembly, and scalar coefficient support |
| Time stepping | Explicit boundary metadata, theta endpoints, both Crank–Nicolson time levels, temporal order, and repeated operator instances |
| Boundaries | Linear extrapolation, Neumann and Robin analytical checks, and full dense reference systems for all four schemes and boundary types |
| State reuse | Read-only terminal data, repeated solves, terminal replacement, mesh refinement, and sharing operators between solvers |
| End-to-end accuracy | Gaussian heat solutions, spatial convergence, Black–Scholes calls/puts, and Bachelier calls/puts |

The numerical reference problems and error-separation practices are explained in [Numerical methodology](numerical_methodology.md). Focused checks of transition formulas and small deterministic paths do not establish accuracy for every simulation configuration, surface wrapper, Malliavin estimator, or example script.

## Existing implementation boundaries

These are relevant when extending or selecting APIs:

- `EuropeanOption.get_analytic_value` contains placeholder Black–Scholes and SABR branches; select an implemented branch or a direct pricing function.
- Several implied-surface derivative/serialization helpers are incomplete or have argument-forwarding dependencies. Use independently checked low-level kernels when appropriate.
- The legacy fractional Brownian spectral function uses the removed `np.float` alias, and the `truncated_fbm` wrapper dispatches to the ordinary Cholesky sampler. Inspect and repair the selected path before claiming a Volterra sample from that wrapper.
- The Cheyette engine references a `BANK_ACCOUNT` output enum member that is absent from the current `CHEYETTE_OUTPUT`. Its implementation needs that contract reconciled before an unmodified end-to-end run.
- Antithetic RNG shape handling, observation-date insertion, and returned statistics differ across engines. The [Monte Carlo guide](monte_carlo.md) describes the consequences.
- The PDE solver has no automatic Rannacher startup, general additive forcing term, general Dirichlet interface, or universal stability validator. Thomas solves do not include pivoting.

These limitations describe the inspected implementation and are not additional capabilities implied by an enum or class name. Documentation examples avoid relying on unfinished paths.

## Making changes

Preserve the repository's public import paths and parameter order unless a deliberate API change is documented. For a numerical correction, first construct a small independent reference problem, then compare residuals or analytical errors. Cover the failure mode without testing an implementation line for line.

When changing a PDE boundary, test the full interior equations together with the boundary constraints. A solution can satisfy the boundary after postprocessing and still fail its interior step equations.

When adding an engine, document its dynamics, measure, parameter order, coordinates, RNG behavior, actual sampling times, output enum and shapes, integrated-versus-spot quantities, and discounting convention. Add limiting-case and uncertainty checks appropriate to the estimator.

Keep examples small enough for a useful first run and mark research-only dependencies or external inputs. Do not introduce a new class name in documentation unless it exists in the code.

## Documentation checks

Keep relative source links valid, execute standalone Python snippets in the project environment, and compare numerical assertions with a suitable tolerance. Update this guide when the test count or coverage changes, and use `pyproject.toml` rather than a copied historical dependency list when updating installation requirements.

The project metadata declares Apache-2.0, and many source files include Apache license headers. Contributions should preserve existing copyright and license notices. Project issues and pull requests are tracked in the [repository](https://github.com/Dagalon/PyStochasticVolatility).
