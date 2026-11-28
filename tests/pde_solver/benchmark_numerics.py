"""Print deterministic accuracy/convergence measurements as JSON.

Run from the repository root:
    .venv/Scripts/python.exe -m tests.pde_solver.benchmark_numerics
"""

import json

import numpy as np
from scipy.stats import norm

from .test_numerics import make_pde, solve

from Solvers.PDE_Solver.Meshes import LnUnderlyingMesh, Mesh, uniform_mesh
from Solvers.PDE_Solver.PDEs import LN_BS_PDE, PDE
from Solvers.PDE_Solver.Types import SchemeType


def measurements():
    report = {}
    report['heat_spatial_convergence'] = []
    for size in (41, 81, 161):
        mesh = Mesh(uniform_mesh, size, -6., 6.)
        solver = solve(mesh, Mesh(uniform_mesh, 401, 0., .2), make_pde(.2),
                       lambda m: np.exp(-m.get_points()**2))
        exact = np.exp(-mesh.get_points()**2 / 1.16) / np.sqrt(1.16)
        error = np.max(np.abs(solver.get_solution_grid()[:, 0] - exact))
        report['heat_spatial_convergence'].append({'nodes': size, 'max_abs_error': float(error)})

    report['time_dependent_reaction'] = []
    mesh = Mesh(uniform_mesh, 7, -1., 1.)
    pde = make_pde()
    pde._source = lambda t, x: -(1. + t)*np.ones(x.size)
    for steps in (20, 40, 80):
        solver = solve(mesh, Mesh(uniform_mesh, steps+1, 0., 1.), pde,
                       lambda m: np.ones(m.get_size()))
        value = float(solver.get_solution_grid()[3, 0])
        report['time_dependent_reaction'].append({
            'steps': steps, 'computed': value, 'exact': float(np.exp(-1.5)),
            'abs_error': abs(value-np.exp(-1.5)),
        })

    report['black_scholes'] = []
    spot, strike, maturity, rate, dividend, volatility = 100., 105., 1., .05, .02, .2
    d1 = (np.log(spot/strike) + (rate-dividend+.5*volatility**2)*maturity)/(volatility*np.sqrt(maturity))
    d2 = d1-volatility*np.sqrt(maturity)
    for size in (101, 201, 501):
        mesh = LnUnderlyingMesh(rate, dividend, volatility, spot, maturity,
                                .99999999, uniform_mesh, size)
        for sign in (1, -1):
            exact = sign*(spot*np.exp(-dividend*maturity)*norm.cdf(sign*d1)
                          - strike*np.exp(-rate*maturity)*norm.cdf(sign*d2))
            solver = solve(mesh, Mesh(uniform_mesh, 301, 0., maturity),
                           PDE.from_ipde_terms(LN_BS_PDE(rate, dividend, volatility)),
                           lambda m: np.maximum(sign*(np.exp(m.get_points())-strike), 0.))
            value = float(np.interp(np.log(spot), mesh.get_points(), solver.get_solution_grid()[:, 0]))
            report['black_scholes'].append({
                'nodes': size, 'type': 'call' if sign == 1 else 'put',
                'computed': value, 'exact': float(exact), 'abs_error': abs(value-exact),
            })

    mesh = Mesh(uniform_mesh, 5, 0., 4.)
    terminal = np.array([2., 1., 0., 1., 2.])
    result = solve(mesh, Mesh(uniform_mesh, 2, 0., .5), make_pde(1.),
                   lambda m: terminal.copy(), SchemeType.IMPLICIT).get_solution_grid()[:, 0]
    report['implicit_boundary'] = {
        'computed': result.tolist(),
        'correct_coupled_solution': [1.5, 1., .5, 1., 1.5],
        'interior_residual': (result[1:-1]-.5*(result[:-2]-2*result[1:-1]+result[2:])-terminal[1:-1]).tolist(),
    }
    return report


if __name__ == '__main__':
    print(json.dumps(measurements(), indent=2))
