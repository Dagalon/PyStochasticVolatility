# Examples and practical workflows

[Documentation index](README.md)

## Start with the documentation snippets

| Goal | Standalone example |
| --- | --- |
| Price a Black–Scholes call using finite differences | [Root quick start](../README.md#quick-start) or [PDE guide](pde_solver.md#complete-blackscholes-example) |
| Generate Heston paths and price a vanilla call | [Monte Carlo guide](monte_carlo.md#a-complete-heston-example) |
| Generate rough-volatility paths | [Rough-volatility example](monte_carlo.md#rough-volatility-simulation-example) |
| Price with a lognormal or Heston characteristic function | [Fourier guide](fourier_pricing.md) |
| Evaluate an SVI slice and recover flat local volatility | [Surface guide](volatility_surfaces.md) |
| Reproduce PDE convergence and residual checks | [Development guide](development.md#run-the-regression-suite) |

These snippets use imports and function signatures from the checkout. Their path counts and mesh sizes are chosen for an accessible first run, not as universal accuracy settings.

## Existing research scripts

| Location | Navigation guide |
| --- | --- |
| [Solvers/PDE_Solver/Examples/Example_1.py](../Solvers/PDE_Solver/Examples/Example_1.py) | Log-space Black–Scholes PDE call compared with an analytical reference |
| [AnalyticEngines/FourierMethod/Examples](../AnalyticEngines/FourierMethod/Examples/) | COS/Heston comparison and jump-model distribution/pricing examples |
| [Examples/Chapter1](../Examples/Chapter1/) | Introductory numbered experiments |
| [Examples/Chapter2](../Examples/Chapter2/) | Local-volatility PDE examples, including CEV-style workflows |
| [Examples/Chapter3](../Examples/Chapter3/), [Chapter4](../Examples/Chapter4/) | Numbered figures and examples from those chapters |
| [Examples/Chapter5](../Examples/Chapter5/) | Fractional Gaussian and memory-related experiments |
| [Examples/Chapter6](../Examples/Chapter6/) | Model approximation experiments |
| [Examples/Chapter7](../Examples/Chapter7/) | Heston, Merton, rough Bergomi, and skew-related figures |
| [Examples/Chapter8](../Examples/Chapter8/) | Smile, skew, and curvature experiments |
| [Examples/Chapter9](../Examples/Chapter9/) | Heston, SABR local volatility, and numbered examples |
| [Examples/Chapter10](../Examples/Chapter10/) | Volatility-index and volatility-product experiments |
| [Examples/Chapter11](../Examples/Chapter11/) | Normal SABR ATM and short-time experiments |
| [Examples/RoughLocalVolatility](../Examples/RoughLocalVolatility/) | Local/rough volatility comparisons and smile derivatives |
| [Examples/RatesExpansionsExample](../Examples/RatesExpansionsExample/) | Rate and CMS-related expansion experiments |
| [Examples/Svi](../Examples/Svi/) | Surface-calibration research, including an SSVI script |
| [Examples/PlotsGenerated](../Examples/PlotsGenerated/) | Scripts organized around generated figures |

Folder descriptions are navigation aids, not claims that every script currently runs unchanged. Read the selected script's model, imports, and input data before treating its output as a reference.

## Running an existing example

From the repository root in the project environment:

```shell
python -m Solvers.PDE_Solver.Examples.Example_1
```

The example prints analytical and PDE values with timing information. Its finite spatial and temporal resolutions produce a numerical approximation, so equality to the printed analytical price is not expected.

The COS comparison can be run with:

```shell
python -m AnalyticEngines.FourierMethod.Examples.Example_COS_Method
```

It creates plots. Set the Matplotlib `Agg` backend for headless execution as described in [Installation](installation.md).

## Adapting a research script

1. Reduce simulation sizes before a first run and inspect external file paths or market-data assumptions.
2. Identify the model parameter order, forward/spot interpretation, and rate convention.
3. Check whether time counts mean nodes or intervals, and inspect the returned dates.
4. Replace plotting-based acceptance with a numerical comparison appropriate to the experiment.
5. Record changed parameters and run convergence checks before interpreting a chart.

Some files under `Old` directories preserve earlier approaches and may use removed APIs. Scripts may execute immediately on import. Import reusable numerical modules for application code instead of importing an experiment for its side effects.
