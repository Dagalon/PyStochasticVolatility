# Installation and execution

[Documentation index](README.md)

## Supported environment

The authoritative requirements are in [pyproject.toml](../pyproject.toml). The package currently declares Python `>=3.11,<3.12`, so use Python 3.11. The [uv.lock](../uv.lock) file records a resolved dependency set.

| Dependency | Declared constraint | Main role |
| --- | --- | --- |
| NumPy | `>=1.26,<1.27` | Arrays and linear algebra |
| Numba | `>=0.59,<0.60` | Compiled numerical kernels |
| SciPy | `>=1.10,<1.11` | Integration, distributions, optimization, and special functions |
| numba-scipy | `==0.4.0` | SciPy special functions inside compiled kernels |
| Matplotlib | `>=3.8` | Plots in research scripts |
| pandas | `>=2.1` | Tabular data |
| statsmodels | `>=0.14` | Statistical analysis |
| QuantLib | `>=1.36` | Dates, curves, and rate-model components |
| tabulate, prettytable | `>=0.9`, `>=3.10` | Formatted output |
| SymPy | `>=1.12` | Symbolic calculations |
| sobol-seq | `>=0.2.0` | Sobol sequences |
| py_vollib | `>=1.0.1` | Option formulas and implied volatility |

These are declared constraints, not a claim that every combination has been tested. The PDE regression suite was checked with Python 3.11.13, NumPy 1.26.4, SciPy 1.10.1, and Numba 0.59.1.

## Using uv

Run from the repository root:

```shell
uv sync --locked --python 3.11
uv run python -m unittest discover -s tests/pde_solver -v
```

Alternatively, create an environment and install the checkout in editable mode:

```shell
uv venv --python 3.11
uv pip install -e .
```

Editable installation makes the existing top-level packages importable while retaining the checkout as their source. Imports use names such as `Solvers.PDE_Solver` and `MC_Engines.MC_Heston`; there is no required `import PyStochasticVolatility` facade.

## Using standard venv and pip

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m unittest discover -s tests/pde_solver -v
```

On Linux or macOS, with Python 3.11 installed:

```shell
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s tests/pde_solver -v
```

The project does not currently declare a `dev` extra or provide a `requirements.txt`. The regression tests use the standard-library `unittest` runner, so they do not require pytest.

## Running examples

Use module execution from the repository root so that absolute imports resolve:

```shell
python -m Solvers.PDE_Solver.Examples.Example_1
python -m AnalyticEngines.FourierMethod.Examples.Example_COS_Method
```

Here and in the other guides, `python` means the interpreter from the project environment. With uv, prefix these commands with `uv run`; without activation, use the full environment interpreter path.

For a script that opens Matplotlib figures, a noninteractive run can use:

```powershell
$env:MPLBACKEND = "Agg"
.venv\Scripts\python.exe -m Solvers.PDE_Solver.Examples.Example_1
```

On a Unix shell, the equivalent prefix is `MPLBACKEND=Agg`.

## Import and execution troubleshooting

- A missing top-level package usually means the checkout has not been installed or the wrong interpreter is running. Check `python -c "import sys; print(sys.executable)"`.
- Numba decorators with explicit signatures can compile functions during import. Separate import and compilation time from the timing of numerical work.
- SciPy special functions used inside Numba depend on the compatible Numba, SciPy, and numba-scipy combination. Preserve the project constraints when diagnosing compilation errors.
- Historical research scripts can require local data, filesystem edits, or compatibility fixes beyond installing the package. See [Examples](examples.md) before running a large script.
