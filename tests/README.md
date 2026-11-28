# Unit tests and numerical regressions

Run all tests from the repository root in the project environment:

```shell
python -m unittest discover -s tests -v
```

On Windows without activating the environment:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use standard-library `unittest` and the existing project dependencies. No additional test framework or market-data download is required. Numba kernels can compile during import, so the first run includes compilation time.

## Layout and coverage

| Directory | Test methods | Main checks |
| --- | --- | --- |
| [analytic_engines](analytic_engines/) | 6 | COS calls/puts against Black–Scholes, Gaussian densities, normalization, parity, Heston characteristic-function identities |
| [mc_engines](mc_engines/) | 9 | CIR moments against a noncentral chi-square distribution, QE moment matching, seeded Heston outputs, exact constant-coefficient paths, variance fields, observation dates |
| [pde_solver](pde_solver/) | 47 | Difference stencils, tridiagonal algebra, time schemes, coupled boundaries, solver reuse, convergence, analytical option benchmarks |
| [pricers](pricers/) | 12 | Vanilla, quadratic, digital, and forward-start payoff statistics; terminal selection, trade direction, and strike updates |
| [tools](tools/) | 13 | RNG isolation and reproducibility, antithetic and Sobol transforms, Bachelier prices, parity, implied-volatility inversion |
| [volatility_surface](volatility_surface/) | 11 | SVI symmetries and finite-difference derivatives, Dupire flat-surface limits, SABR limits and derivatives |

There are **98 test methods**, including 51 added beyond the original PDE suite. Additional parameter combinations run as subtests.

For a focused run:

```shell
python -m unittest discover -s tests/pde_solver -v
python -m unittest tests.tools.test_rng -v
python -m unittest tests.pricers.test_payoffs_and_instruments -v
python -m unittest tests.volatility_surface.test_smiles_and_dupire -v
```

These tests have no price snapshots from stochastic simulation. Simulation-transition references use prescribed shocks; reproducibility checks compare equal seeds. Distributional and pricing references use analytical formulas, SciPy distributions, Gaussian quadrature, or independent NumPy reductions. Numerical derivative tests use finite differences with explicit tolerances.

## Current results

In the checked Python 3.11 environment, **86 test methods pass and 12 contain failures or errors**. The 47 PDE methods all pass. The complete suite exits with status 1 because the tests expose existing library defects; none are skipped or marked as expected failures.

`unittest` reports **13 assertion failures and 3 runtime errors**, counting failed subtests separately. These are 12 affected methods rather than 16 failed methods.

| Test contract | Existing behavior detected |
| --- | --- |
| Antithetic samples with nonzero mean | Opposite draws are centered at zero instead of the requested mean |
| `norm_inv` location and scale | `mu` and `sigma` are ignored |
| Matrix-valued normal Sobol samples | A two-dimensional array is passed to a Numba kernel compiled only for vectors |
| Quadratic put payoff | The exercise indicator selects values above the strike |
| Black–Scholes put direction | The option-direction argument is ignored and a call is returned |
| Smoothed digital put kernel | It returns negative call-like values instead of the complementary put payoff |
| Digital put instrument | It dispatches to the digital call kernel |
| Strike updates | Vanilla, quadratic, and digital instruments retain payoff closures using the constructor strike |
| SVI parameter gradient | Derivatives with respect to `a` and `m` disagree with finite differences |
| Normal SABR with zero volatility of volatility | Off-ATM evaluation divides by zero instead of returning constant normal volatility |
| Initial local spot variance | Both local-volatility engines store initial volatility instead of its square |
| Additional observation date | The local-volatility engine replaces the requested date when rebuilding a uniform grid |

Library implementations are unchanged by this test addition. The tests state the required numerical behavior, so fixing these contracts should make the same assertions pass. See [development and validation](../doc/development.md) for the broader validation workflow.
