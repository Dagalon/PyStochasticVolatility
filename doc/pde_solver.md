# One-dimensional finite difference PDE solver

[Documentation index](README.md)

## Equation and data flow

[Solvers/PDE_Solver](../Solvers/PDE_Solver/) solves the terminal-value problem

$$
u_t+a(t,x)u_{xx}+b(t,x)u_x+c(t,x)u=0,
\qquad u(T,x)=g(x).
$$

The code names these coefficients `diffusion`, `convection`, and `source`. Despite its name, `source` is the reaction coefficient $c$ multiplying $u$; it is not an additive forcing term.

| Component | Responsibility |
| --- | --- |
| [PDEs.py](../Solvers/PDE_Solver/PDEs.py) | Coefficient callbacks and built-in equation terms |
| [Meshes.py](../Solvers/PDE_Solver/Meshes.py) | Spatial and temporal nodes and increments |
| [Operators.py](../Solvers/PDE_Solver/Operators.py) | Nonuniform central gradient and Laplacian coefficients |
| [PDEOperators.py](../Solvers/PDE_Solver/PDEOperators.py) | Assembly of the tridiagonal spatial operator |
| [BoundariesConditions.py](../Solvers/PDE_Solver/BoundariesConditions.py) | Endpoint constraints and elimination |
| [Schemes.py](../Solvers/PDE_Solver/Schemes.py) | Explicit, implicit, and theta time steps |
| [PDESolvers.py](../Solvers/PDE_Solver/PDESolvers.py) | Backward stepping and solution storage |
| [Tools.py](../Solvers/PDE_Solver/Tools.py) | Compiled tridiagonal product and Thomas solve |

## Meshes and spatial discretization

Both time and space nodes must be finite and strictly increasing. `FDSolver` requires at least four spatial nodes and two time nodes. `Mesh.update` and `update_mesh` refresh nodes and increments together; operators and solution storage support mesh refinement between solves.

For an interior node, write $h_L=x_i-x_{i-1}$ and $h_R=x_{i+1}-x_i$. The first derivative uses

$$
u_x(x_i)\approx
-\frac{h_R}{h_L(h_L+h_R)}u_{i-1}
+\frac{h_R-h_L}{h_Lh_R}u_i
+\frac{h_L}{h_R(h_L+h_R)}u_{i+1},
$$

and the second derivative uses

$$
u_{xx}(x_i)\approx
\frac{2}{h_L(h_L+h_R)}u_{i-1}
-\frac{2}{h_Lh_R}u_i
+\frac{2}{h_R(h_L+h_R)}u_{i+1}.
$$

Both stencils reproduce the relevant derivatives of quadratic polynomials. The usual second-order spatial convergence holds on uniform or appropriately smooth graded meshes; an arbitrary irregular sequence of meshes does not automatically retain second-order accuracy for the Laplacian.

`uniform_mesh(n,a,b)` creates `n` nodes. `finite_volume_mesh(n,a,b)` creates `2*n-1` interleaved nodes, which are equally spaced for the current generator. This generator does not change the solver into a conservative finite-volume discretization.

`LnUnderlyingMesh` constructs log-underlying bounds around the drifted lognormal mean. `BachelierUnderlyingMesh` uses normal bounds around the initial level. Their `alpha` is a high normal quantile probability, such as `0.99999999`, rather than a small tail probability. Domain width remains a numerical parameter to vary in a convergence study.

## Time stepping

The library defines theta as the **explicit** weight. With $t_e<t_l$ and $\Delta t=t_l-t_e$, a backward step is

$$
\left[I-\Delta t(1-\theta)L(t_e)\right]u(t_e)
=\left[I+\Delta t\theta L(t_l)\right]u(t_l).
$$

| Scheme | Explicit weight | Coefficient evaluation |
| --- | --- | --- |
| `IMPLICIT` | `0` | Earlier time |
| `EXPLICIT` | `1` | Later time |
| `CRANK_NICOLSON` | `0.5` | Both endpoints |
| `THETA` | User-selected `theta` | Both endpoints |

`FDSolver(..., SchemeType.THETA, ..., tc, theta=0.3)` configures a custom weight. Theta and Crank–Nicolson need two operator entries, ordered explicit then implicit. The same operator instance can occupy both entries: its explicit result is computed before it is updated for the implicit part. The matrices are not multiplied in place by theta.

Crank–Nicolson is second order in time for sufficiently smooth solutions and coefficients. Euler schemes are first order. Nonsmooth terminal payoffs can produce oscillations or reduce observed convergence; no automatic Rannacher startup is implemented.

## Boundary conditions

`bc_type` in `FDSolver` determines the effective boundary. It can be a supported enum or a concrete boundary-condition instance.

| Boundary | Definition and implementation |
| --- | --- |
| `ZERO_LAPLACIAN` | Linear extrapolation from the nearest two interior nodes |
| `ZERO_GRADIENT` | Homogeneous Neumann condition using a quadratic one-sided derivative |
| `RobinCondition(mu)` | Outward normal derivative plus `mu*u` equals zero, using a quadratic one-sided derivative |
| `ZERO_DIFFUSION` | Remove endpoint diffusion while retaining reaction and first-order one-sided convection in the boundary PDE |

For Robin, the outward derivative is $-u_x$ on the left and $+u_x$ on the right. Passing the `ROBIN` enum instead of an instance requires matching `RobinCondition(mu)` objects on the supplied operators.

Linear, Neumann, and Robin relations are substituted into adjacent interior equations **before** the step. The remaining tridiagonal system has dummy endpoint rows; after its interior values are computed, endpoints are reconstructed from the same relations. Consequently, the returned values satisfy both the boundary constraints and the discretized interior equations.

For example, if $h_0=x_1-x_0$ and $h_1=x_2-x_1$, the left linear relation is

$$
u_0=\left(1+\frac{h_0}{h_1}\right)u_1-\frac{h_0}{h_1}u_2.
$$

There is no generic time-dependent or inhomogeneous Dirichlet interface in the current built-in boundaries. A new boundary implementation must provide the corresponding matrix and right-hand-side treatment explicitly.

## Complete Black–Scholes example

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
grid = solver.get_solution_grid()
price = float(np.interp(np.log(spot), mesh_x.get_points(), grid[:, 0]))
assert grid.shape == (501, 301)
assert abs(price-6.986919532055111) < 0.005
print(f"PDE call price: {price:.8f}")
```

The grid is arranged as `(space, time)`. Its last column stores the original terminal payoff; column zero is the solution at the first time node. The payoff callback's array is copied, so precomputed or read-only arrays remain unchanged. `update_terminal_condition` allows reuse of a solver for a new payoff.

## Built-in coefficient choices

| Terms class | State coordinate | Diffusion $a$ | Convection $b$ | Reaction $c$ |
| --- | --- | --- | --- | --- |
| `BS_forward_PDE(sigma)` | Underlying level | $\sigma^2x^2/2$ | $0$ | $0$ |
| `LN_BS_PDE(r,q,sigma)` | Log underlying | $\sigma^2/2$ | $r-q-\sigma^2/2$ | $-r$ |
| `LN_FORWARD_LOCAL_VOL_PDE(callback)` | Log forward | $\sigma(t,x)^2/2$ | $-a$ | $0$ |
| `NORMAL_LOCAL_VOL_PDE(callback)` | Forward level | $\sigma_N(t,x)^2/2$ | $0$ | $0$ |

`PDE(source, convection, diffusion)` also accepts custom callbacks. Source and diffusion receive `(t,x)`, while convection receives `(t,x,diffusion)`. Coefficients can be scalar or have one finite value per spatial node; diffusion must be nonnegative. The class name `BS_forward_PDE` refers to a forward-underlying convention, not a Fokker–Planck density evolution: `FDSolver` still steps backward from a terminal condition.

## Stability, cost, and validation

The explicit scheme is conditionally stable. For the uniform-grid pure diffusion equation, the familiar condition is $a\Delta t/\Delta x^2\leq1/2$. Convection, reaction, irregular spacing, and boundary closures require their own assessment; a universal CFL validator is not supplied.

The implicit stage uses a Thomas tridiagonal solve with linear cost in the number of spatial nodes. It checks dimensions and zero pivots but does not perform pivoting. Storage of the full solution grid costs $O(N_xN_t)$.

Run the [regression suite](development.md) to check analytical benchmarks, coefficient time levels, polynomial stencils, boundary residuals, and reuse behavior. Refine the domain, mesh, time steps, and output interpolation separately when judging pricing accuracy.
