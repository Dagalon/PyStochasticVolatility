"""Numerical contracts for the current 1D backward PDE solver.

Run from the repository root:
    .venv/Scripts/python.exe -m unittest discover -s tests/pde_solver -v

Regression tests for the numerical defects found in the initial review.
"""

import unittest
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm

from Solvers.PDE_Solver import Tools
from Solvers.PDE_Solver.BoundariesConditions import BoundaryCondition, Zero_Laplacian_BC
from Solvers.PDE_Solver.Meshes import (
    BachelierUnderlyingMesh, LnUnderlyingMesh, Mesh, finite_volume_mesh, uniform_mesh,
)
from Solvers.PDE_Solver.Operators import Gradient, Laplacian
from Solvers.PDE_Solver.PDEOperators import LinearPDEOperator
from Solvers.PDE_Solver.PDEs import (
    BS_forward_PDE, LN_BS_PDE, LN_FORWARD_LOCAL_VOL_PDE, NORMAL_LOCAL_VOL_PDE, PDE,
)
from Solvers.PDE_Solver.PDESolvers import FDSolver
from Solvers.PDE_Solver.Schemes import ExplicitScheme, ThetaScheme
from Solvers.PDE_Solver.TerminalConditions import TerminalCondition
from Solvers.PDE_Solver.Types import BoundaryConditionType, SchemeType


def dense(operator):
    return (np.diag(operator.diagonal())
            + np.diag(operator.diagonal_lower(), -1)
            + np.diag(operator.diagonal_upper(), 1))


def make_pde(diffusion=0.0, convection=0.0, source=0.0):
    return PDE(
        lambda t, x: np.full(x.size, source, dtype=float),
        lambda t, x, v: np.full(x.size, convection, dtype=float),
        lambda t, x: np.full(x.size, diffusion, dtype=float),
    )


def operators(mesh, pde, count=2):
    return [LinearPDEOperator(mesh, pde, Zero_Laplacian_BC()) for _ in range(count)]


def solve(mesh_x, mesh_t, pde, terminal, scheme=SchemeType.CRANK_NICOLSON):
    solver = FDSolver(mesh_t, mesh_x, operators(mesh_x, pde), scheme,
                      BoundaryConditionType.ZERO_LAPLACIAN, TerminalCondition(terminal))
    solver.solver()
    return solver


class TridiagonalTests(unittest.TestCase):
    def test_product_matches_dense_with_nonzero_last_lower_entry(self):
        diagonal = np.array([3., 4., 5., 6.])
        lower = np.array([1., 2., 7.])
        upper = np.array([2., 3., 4.])
        vector = np.array([1., 2., 3., 4.])
        matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
        assert_allclose(Tools.apply_tdr(diagonal, lower, upper, vector), matrix @ vector)

    def test_product_matches_dense_with_pde_boundary_rows(self):
        mesh = Mesh(uniform_mesh, 9, -1., 1.)
        operator = operators(mesh, make_pde(.2, .1, -.05), 1)[0]
        operator.update_operator(0., mesh)
        vector = np.arange(9, dtype=float)
        assert_allclose(operator.apply_explicit_operator(.01, vector),
                        (np.eye(9) + .01 * dense(operator)) @ vector)

    def test_thomas_solver_matches_dense_on_diagonally_dominant_systems(self):
        rng = np.random.default_rng(147)
        for size in (2, 3, 10, 51):
            with self.subTest(size=size):
                lower = rng.uniform(-1., 1., size - 1)
                upper = rng.uniform(-1., 1., size - 1)
                diagonal = np.full(size, 4.)
                rhs = rng.normal(size=size)
                matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
                result = Tools.tdr_system_solver(diagonal, lower, upper, rhs)
                assert_allclose(result, np.linalg.solve(matrix, rhs), atol=1e-14)
                assert_allclose(matrix @ result, rhs, atol=1e-14)

    def test_thomas_solver_does_not_mutate_inputs(self):
        arrays = [np.array([4., 4., 4.]), np.array([1., 1.]),
                  np.array([2., 2.]), np.array([1., 2., 3.])]
        copies = [a.copy() for a in arrays]
        Tools.tdr_system_solver(*arrays)
        for actual, expected in zip(arrays, copies):
            assert_allclose(actual, expected)


class MeshTests(unittest.TestCase):
    def test_uniform_nodes_and_shifts(self):
        mesh = Mesh(uniform_mesh, 5, -1., 1.)
        assert_allclose(mesh.get_points(), [-1., -.5, 0., .5, 1.])
        assert_allclose(mesh.get_shift(), [.5] * 4)

    def test_finite_volume_generator_nodes(self):
        assert_allclose(finite_volume_mesh(4, 0., 3.), np.linspace(0., 3., 7))

    def test_update_refreshes_shifts(self):
        mesh = Mesh(uniform_mesh, 5, 0., 1.)
        mesh.update(9)
        self.assertEqual(mesh.get_size(), 9)
        assert_allclose(mesh.get_shift(), np.diff(mesh.get_points()))

    def test_update_mesh_retains_new_generator_for_later_update(self):
        mesh = Mesh(uniform_mesh, 5, 0., 1.)
        mesh.update_mesh(0., 2., 4, finite_volume_mesh)
        mesh.update(5)
        assert_allclose(mesh.get_points(), finite_volume_mesh(5, 0., 2.))

    def test_underlying_mesh_bounds(self):
        ln = LnUnderlyingMesh(.03, .01, .2, 100., 2., .999, uniform_mesh, 51)
        normal = BachelierUnderlyingMesh(.2, 1., 2., .999, uniform_mesh, 51)
        for mesh, center in ((ln, np.log(100.) + (.03 - .01 - .5 * .2**2) * 2.),
                             (normal, 1.)):
            with self.subTest(mesh=type(mesh).__name__):
                self.assertEqual(mesh.get_size(), 51)
                self.assertTrue(np.all(mesh.get_shift() > 0))
                self.assertAlmostEqual(np.mean(mesh.get_bounds()), center)
                assert_allclose(mesh.get_points()[[0, -1]], mesh.get_bounds())


class SpatialOperatorTests(unittest.TestCase):
    def setUp(self):
        nodes = np.array([-2., -1.7, -.6, .2, .9, 2.])
        self.mesh = Mesh(lambda n, a, b: nodes.copy(), len(nodes), nodes[0], nodes[-1])

    def test_nonuniform_gradient_is_exact_for_quadratics(self):
        gradient = Gradient(self.mesh, BoundaryCondition(BoundaryConditionType.ZERO_GRADIENT))
        gradient.update_operator(0., self.mesh)
        x = self.mesh.get_points()
        assert_allclose((dense(gradient) @ (x*x + 3*x + 2))[1:-1], 2*x[1:-1] + 3,
                        atol=1e-13)

    def test_nonuniform_laplacian_is_exact_for_quadratics(self):
        laplacian = Laplacian(self.mesh, Zero_Laplacian_BC())
        laplacian.update_operator(0., self.mesh)
        x = self.mesh.get_points()
        assert_allclose((dense(laplacian) @ (x*x + 3*x + 2))[1:-1], 2., atol=1e-13)

    def test_linear_pde_combines_diffusion_convection_and_reaction(self):
        operator = operators(self.mesh, make_pde(.7, -.3, -.05), 1)[0]
        operator.update_operator(.4, self.mesh)
        x = self.mesh.get_points()
        value = x*x + 3*x + 2
        expected = .7 * 2 - .3 * (2*x + 3) - .05 * value
        assert_allclose((dense(operator) @ value)[1:-1], expected[1:-1], atol=1e-13)

    def test_implicit_operator_matches_dense_system(self):
        operator = operators(self.mesh, make_pde(.7, -.3, -.05), 1)[0]
        operator.update_operator(.4, self.mesh)
        rhs = np.arange(self.mesh.get_size(), dtype=float)
        assert_allclose(operator.apply_implicit_operator(.1, rhs),
                        np.linalg.solve(np.eye(rhs.size) - .1*dense(operator), rhs))


class BoundaryTests(unittest.TestCase):
    def test_zero_laplacian_preserves_linear_function_on_uniform_mesh(self):
        self.check_linear_boundary(Mesh(uniform_mesh, 6, -2., 2.))

    def test_zero_laplacian_preserves_linear_function_on_nonuniform_mesh(self):
        points = np.array([-2., -1.7, -.6, .2, .9, 2.])
        self.check_linear_boundary(Mesh(lambda n, a, b: points.copy(), 6, -2., 2.))

    def check_linear_boundary(self, mesh):
        operator = operators(mesh, make_pde(), 1)[0]
        expected = 3 * mesh.get_points() + 2
        values = expected.copy()
        values[[0, -1]] = -100.
        operator.apply_boundary_condition_after_update(u_t=values, operator=operator)
        assert_allclose(values, expected, atol=1e-13)

    def test_implicit_solution_satisfies_interior_equations_after_boundary_update(self):
        mesh = Mesh(uniform_mesh, 5, 0., 4.)
        terminal = np.array([2., 1., 0., 1., 2.])  # Both boundary curvatures are zero.
        solver = solve(mesh, Mesh(uniform_mesh, 2, 0., .5), make_pde(1.),
                       lambda m: terminal.copy(), SchemeType.IMPLICIT)
        value = solver.get_solution_grid()[:, 0]
        residual = value[1:-1] - .5 * (value[:-2] - 2*value[1:-1] + value[2:]) - terminal[1:-1]
        assert_allclose(residual, 0., atol=1e-13)

    def test_solver_boundary_type_changes_boundary_behavior(self):
        mesh = Mesh(uniform_mesh, 7, 0., 1.)
        results = []
        for bc_type in (BoundaryConditionType.ZERO_LAPLACIAN, BoundaryConditionType.ZERO_GRADIENT):
            solver = FDSolver(Mesh(uniform_mesh, 2, 0., .1), mesh,
                              operators(mesh, make_pde(.1)), SchemeType.IMPLICIT,
                              bc_type, TerminalCondition(lambda m: m.get_points()**2))
            solver.solver()
            results.append(solver.get_solution_grid()[:, 0].copy())
        self.assertFalse(np.allclose(*results), 'FDSolver ignores bc_type')


class TimeSchemeTests(unittest.TestCase):
    def setUp(self):
        self.mesh = Mesh(uniform_mesh, 7, -1., 1.)

    def test_explicit_passes_explicit_scheme_type_to_boundary(self):
        operator = operators(self.mesh, make_pde(), 1)[0]
        operator.apply_boundary_condition = Mock()
        ExplicitScheme(operator).step_solver(self.mesh, 0., .1, np.empty(7), np.ones(7))
        self.assertEqual(operator.apply_boundary_condition.call_args.kwargs['scheme_type'],
                         SchemeType.EXPLICIT)

    def test_theta_zero_selects_implicit_euler(self):
        # The implementation uses theta as the explicit weight. Either weight
        # convention is valid; test its actual convention without calling it a bug.
        self.check_theta_endpoint(0., 1. / (1. + .2 * .7))

    def test_theta_one_selects_explicit_euler(self):
        self.check_theta_endpoint(1., 1. - .2 * .7)

    def check_theta_endpoint(self, theta, expected):
        result = np.empty(7)
        ThetaScheme(operators(self.mesh, make_pde(source=-.7)), theta).step_solver(
            self.mesh, 0., .2, result, np.ones(7))
        self.assertAlmostEqual(result[3], expected, places=13)

    def test_crank_nicolson_uses_both_time_endpoints(self):
        pde = make_pde()
        pde._source = lambda t, x: -(1. + t) * np.ones(x.size)
        result = np.empty(7)
        ThetaScheme(operators(self.mesh, pde), .5).step_solver(
            self.mesh, .2, .6, result, np.ones(7))
        expected = (1. - .4 * .5 * (1. + .6)) / (1. + .4 * .5 * (1. + .2))
        self.assertAlmostEqual(result[3], expected, places=13)

    def test_crank_nicolson_time_dependent_reaction_converges_at_second_order(self):
        pde = make_pde()
        pde._source = lambda t, x: -(1. + t) * np.ones(x.size)
        errors = []
        for steps in (20, 40, 80):
            result = solve(self.mesh, Mesh(uniform_mesh, steps+1, 0., 1.), pde,
                           lambda m: np.ones(m.get_size())).get_solution_grid()[3, 0]
            errors.append(abs(result - np.exp(-1.5)))
        self.assertGreater(errors[-2] / errors[-1], 3.5, f'errors={errors}')

    def test_crank_nicolson_accepts_repeated_operator_without_changing_result(self):
        operator = operators(self.mesh, make_pde(source=-.7), 1)[0]
        result = np.empty(7)
        try:
            ThetaScheme([operator, operator], .5).step_solver(
                self.mesh, 0., .2, result, np.ones(7))
        except ValueError:
            return  # Explicitly rejecting aliased operators is also safe.
        self.assertAlmostEqual(result[3], (1. - .07) / (1. + .07), places=13)


class PDETermsTests(unittest.TestCase):
    def test_builtin_terms_match_coefficients(self):
        x = np.array([1., 2., 3.])
        cases = [
            (BS_forward_PDE(.3), 0., 0., .5*(.3*x)**2),
            (LN_BS_PDE(.05, .02, .3), -.05, .05-.02-.5*.3**2, np.full(3, .5*.3**2)),
            (LN_FORWARD_LOCAL_VOL_PDE(lambda t, x: .3*np.ones(x.size)),
             0., -.5*.3**2, np.full(3, .5*.3**2)),
            (NORMAL_LOCAL_VOL_PDE(lambda t, x: .3*np.ones(x.size)),
             0., 0., np.full(3, .5*.3**2)),
        ]
        for terms, source, convection, diffusion in cases:
            with self.subTest(terms=type(terms).__name__):
                pde = PDE.from_ipde_terms(terms)
                actual_diffusion = pde.diffusion(.2, x)
                assert_allclose(actual_diffusion, diffusion)
                assert_allclose(pde.source(.2, x), source)
                assert_allclose(pde.convection(.2, x, actual_diffusion), convection)


class EndToEndTests(unittest.TestCase):
    def test_heat_gaussian_solution_all_schemes(self):
        mesh = Mesh(uniform_mesh, 121, -6., 6.)
        t_mesh = Mesh(uniform_mesh, 201, 0., .2)
        exact = np.exp(-mesh.get_points()**2 / 1.16) / np.sqrt(1.16)
        for scheme in (SchemeType.EXPLICIT, SchemeType.IMPLICIT, SchemeType.CRANK_NICOLSON):
            with self.subTest(scheme=scheme):
                value = solve(mesh, t_mesh, make_pde(.2),
                              lambda m: np.exp(-m.get_points()**2), scheme).get_solution_grid()[:, 0]
                assert_allclose(value, exact, atol=4e-4, rtol=0.)

    def test_heat_solution_converges_at_second_order_in_space(self):
        errors = []
        for count in (41, 81, 161):
            mesh = Mesh(uniform_mesh, count, -6., 6.)
            value = solve(mesh, Mesh(uniform_mesh, 401, 0., .2), make_pde(.2),
                          lambda m: np.exp(-m.get_points()**2)).get_solution_grid()[:, 0]
            exact = np.exp(-mesh.get_points()**2 / 1.16) / np.sqrt(1.16)
            errors.append(np.max(np.abs(value-exact)))
        self.assertGreater(errors[-2]/errors[-1], 3.7, f'errors={errors}')

    def test_black_scholes_calls_and_puts_with_rates_and_dividends(self):
        spot, strike, maturity, rate, dividend, volatility = 100., 105., 1., .05, .02, .2
        mesh = LnUnderlyingMesh(rate, dividend, volatility, spot, maturity,
                                .99999999, uniform_mesh, 501)
        time_mesh = Mesh(uniform_mesh, 301, 0., maturity)
        d1 = (np.log(spot/strike) + (rate-dividend+.5*volatility**2)*maturity) / (volatility*np.sqrt(maturity))
        d2 = d1 - volatility*np.sqrt(maturity)
        for sign in (1, -1):
            with self.subTest(sign=sign):
                exact = sign*(spot*np.exp(-dividend*maturity)*norm.cdf(sign*d1)
                              - strike*np.exp(-rate*maturity)*norm.cdf(sign*d2))
                solver = solve(mesh, time_mesh, PDE.from_ipde_terms(LN_BS_PDE(rate, dividend, volatility)),
                               lambda m: np.maximum(sign*(np.exp(m.get_points())-strike), 0.))
                price = np.interp(np.log(spot), mesh.get_points(), solver.get_solution_grid()[:, 0])
                self.assertLess(abs(price-exact), .005, f'PDE={price}, analytical={exact}')

    def test_bachelier_calls_and_puts(self):
        forward, strike, volatility, maturity = 1., 1.05, .3, .7
        mesh = BachelierUnderlyingMesh(volatility, forward, maturity,
                                       .99999999, uniform_mesh, 401)
        standard_deviation = volatility*np.sqrt(maturity)
        d = (forward-strike)/standard_deviation
        for sign in (1, -1):
            with self.subTest(sign=sign):
                exact = (sign*(forward-strike)*norm.cdf(sign*d)
                         + standard_deviation*norm.pdf(d))
                pde = PDE.from_ipde_terms(NORMAL_LOCAL_VOL_PDE(
                    lambda t, x: volatility*np.ones(x.size)))
                solver = solve(mesh, Mesh(uniform_mesh, 201, 0., maturity), pde,
                               lambda m: np.maximum(sign*(m.get_points()-strike), 0.))
                value = np.interp(forward, mesh.get_points(), solver.get_solution_grid()[:, 0])
                self.assertLess(abs(value-exact), 2e-5, f'PDE={value}, analytical={exact}')

    def test_terminal_condition_is_not_modified(self):
        mesh = Mesh(uniform_mesh, 11, -2., 2.)
        terminal = np.exp(-mesh.get_points()**2)
        original = terminal.copy()
        solver = solve(mesh, Mesh(uniform_mesh, 5, 0., .1), make_pde(.2), lambda m: terminal)
        assert_allclose(terminal, original)
        assert_allclose(solver.get_solution_grid()[:, -1], original)

    def test_repeated_solve_and_terminal_update(self):
        mesh = Mesh(uniform_mesh, 21, -2., 2.)
        solver = solve(mesh, Mesh(uniform_mesh, 21, 0., .1), make_pde(.2),
                       lambda m: np.exp(-m.get_points()**2))
        original = solver.get_solution_grid().copy()
        solver.solver()
        assert_allclose(solver.get_solution_grid(), original)
        solver.update_terminal_condition(TerminalCondition(lambda m: 2*np.exp(-m.get_points()**2)))
        solver.solver()
        assert_allclose(solver.get_solution_grid(), 2*original)


if __name__ == '__main__':
    unittest.main()
