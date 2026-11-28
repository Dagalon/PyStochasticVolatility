# Models and parameter conventions

[Documentation index](README.md)

## Simulation models

The equations below state the intended dynamics or, where necessary, the explicit formula used by the implementation. They do not imply that a discretized simulation is exact.

### Heston

Under the forward or zero-rate convention used by the simulation engine:

$$
dF_t=F_t\sqrt{V_t}\,dW_t,\qquad
dV_t=\kappa(\theta-V_t)\,dt+\epsilon\sqrt{V_t}\,dB_t,
\qquad d\langle W,B\rangle_t=\rho\,dt.
$$

[Heston_Engine.py](../MC_Engines/MC_Heston/Heston_Engine.py) takes `parameters=[kappa, theta, epsilon, rho]` and a separate initial variance `v0`. It uses the quadratic-exponential variance sampler in [VarianceMC.py](../MC_Engines/MC_Heston/VarianceMC.py), trapezoidal integrated variance, and a correlated log-underlying update. The engine also computes selected Malliavin weights.

The Fourier characteristic functions take named scalar arguments instead of this parameter vector. The additional `b` and `u` arguments belong to the characteristic-function representation; they are not extra entries in the Monte Carlo parameter vector.

### Lognormal and normal SABR

The lognormal branch corresponds to beta equal to one:

$$
dF_t=\alpha_t F_t\,dW_t,\qquad d\alpha_t=\nu\alpha_t\,dB_t.
$$

The normal branch replaces the first equation by $dF_t=\alpha_t\,dW_t$, corresponding to beta equal to zero. Both use correlation $\rho$ between the drivers.

The engines [SABR_Engine.py](../MC_Engines/MC_SABR/SABR_Engine.py) and [SABR_Normal_Engine.py](../MC_Engines/MC_SABR/SABR_Normal_Engine.py) read `parameters=[alpha, nu, rho]`. They contain one-step conditional sampling routines as well as multi-step simulation. These interfaces do not accept a general beta parameter.

Other analytical SABR functions can use `(alpha, rho, nu)` instead. Parameter order must be read from the function signature, even when the mathematical symbols are identical.

### Local volatility

[LocalVolEngine.py](../MC_Engines/MC_LocalVol/LocalVolEngine.py) has separate lognormal and Bachelier-style entry points:

$$
dF_t=F_t\sigma(t,\log F_t)\,dW_t
\quad\text{or}\quad
dF_t=\sigma_N(t,F_t)\,dW_t.
$$

The lognormal callback receives log-underlying coordinates, while the normal callback receives levels. Both receive a vector of states and should return a compatible vector of volatilities. PDE callbacks use the same coordinate distinction for the corresponding local volatility coefficient classes.

### Rough Bergomi components

[RBergomi_Engine.py](../MC_Engines/MC_RBergomi/RBergomi_Engine.py) reads `parameters=[nu, rho, H]` and a separate `sigma_0`. Its main path generator builds a joint covariance matrix for a Brownian driver and a Volterra Gaussian driver, then uses a dense Cholesky factorization.

For the normalized Volterra driver $Y_t$ used by this branch, $\operatorname{Var}(Y_t)=t^{2H}$. The code evolves volatility as

$$
\sigma_t=\sigma_0\exp\left(\nu Y_t-\tfrac12\nu^2t^{2H}\right),
\qquad V_t=\sigma_t^2.
$$

This convention makes the volatility level have constant expectation. It implies $E[V_t]=\sigma_0^2\exp(\nu^2t^{2H})$; it is not the same parameterization as a variance exponential compensated to preserve a flat forward variance curve. Match this normalization before comparing a calibrated parameter to another rough Bergomi implementation.

The underlying uses log increments and numerical integrated variance. Covariance generation can be exact on the selected Gaussian grid while the underlying time discretization still has bias. Dense factorization costs cubic time in the number of time nodes and quadratic storage. Kernel and alternative sampling routines also exist in [ToolsVariance.py](../MC_Engines/MC_RBergomi/ToolsVariance.py), but they are not automatically selected by the main engine.

## Additional components

| Component | Location | Intended use |
| --- | --- | --- |
| Mixed lognormal variance | [MC_MixedLogNormal](../MC_Engines/MC_MixedLogNormal/) | Two volatility-of-volatility scales with a mixing parameter; vector order `[nu_1, nu_2, theta, rho]` |
| Mixed rough volatility | [MixedRBergomi_Engine.py](../MC_Engines/MC_RBergomi/MixedRBergomi_Engine.py) | Multi-component rough-volatility experiments |
| Rough exponential OU | [rExpOU1F_Engine.py](../MC_Engines/MC_RBergomi/rExpOU1F_Engine.py) | One-factor exponential rough-volatility experiments |
| Super-rough volatility | [MC_SRoughVolatility](../MC_Engines/MC_SRoughVolatility/) | Specialized exponential and normal path-generation routines |
| Cheyette rates | [MC_Cheyette](../MC_Engines/MC_Cheyette/) | Curve-driven state and short-rate simulation, including a forward-measure branch |
| Generic SDE helpers | [GenericSDE](../MC_Engines/GenericSDE/) | Euler and lognormal Euler routines and CEV/Black–Scholes coefficient helpers |
| Fractional Gaussian sampling | [FractionalBrownian](../FractionalBrownian/) | Covariance, Cholesky, and spectral building blocks |

The generic standard Euler helper clips the next state at zero. The lognormal helper divides by the current state. Neither should be treated as an unrestricted solver for arbitrary real-valued SDEs.

The fractional Brownian covariance is

$$
\operatorname{Cov}(B_s^H,B_t^H)
=\tfrac12\left(s^{2H}+t^{2H}-|t-s|^{2H}\right).
$$

This differs from the Volterra covariance used by rough-volatility drivers. Choose the covariance appropriate to the model instead of using the labels interchangeably. Some legacy wrappers require compatibility or dispatch repairs; see [Development and validation](development.md).

## Before comparing models

Record the dynamics, volatility-versus-variance convention, parameter order, time origin, correlation definition, and treatment of rates. Compare the same payoff and numeraire with independently controlled simulation or discretization error. The [numerical methodology guide](numerical_methodology.md) describes that workflow.
