"""Independent dense-system references for boundary elimination and reuse."""

import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from Solvers.PDE_Solver import Tools
from Solvers.PDE_Solver.BoundariesConditions import (
    RobinCondition, Zero_Diffusion_BC, Zero_Gradient_BC, Zero_Laplacian_BC,
)
from Solvers.PDE_Solver.Meshes import Mesh, uniform_mesh
from Solvers.PDE_Solver.PDEOperators import LinearPDEOperator
from Solvers.PDE_Solver.PDEs import PDE
from Solvers.PDE_Solver.PDESolvers import FDSolver
from Solvers.PDE_Solver.Schemes import ThetaScheme
from Solvers.PDE_Solver.TerminalConditions import TerminalCondition
from Solvers.PDE_Solver.Types import BoundaryConditionType, SchemeType
from tests.pde_solver.test_numerics import dense, make_pde, operators, solve


def derivative_weights(nodes, endpoint, derivative):
    """Polynomial moment equations, independent of the solver's formulas."""
    matrix = np.vstack([(nodes-endpoint)**k for k in range(nodes.size)])
    rhs = np.zeros(nodes.size)
    rhs[derivative] = math.factorial(derivative)
    return np.linalg.solve(matrix, rhs)


def boundary_rows(mesh, boundary):
    x = mesh.get_points()
    result = np.zeros((2, x.size))
    if isinstance(boundary, Zero_Laplacian_BC):
        result[0, :3] = derivative_weights(x[:3], x[0], 2)
        result[1, -3:] = derivative_weights(x[-3:], x[-1], 2)
    else:
        result[0, :3] = -derivative_weights(x[:3], x[0], 1)
        result[1, -3:] = derivative_weights(x[-3:], x[-1], 1)
        result[0, 0] += boundary.get_mu()
        result[1, -1] += boundary.get_mu()
    return result


def reference_step(mesh, pde, boundary, explicit_weight, terminal, earlier=.2, later=.6):
    operator = LinearPDEOperator(mesh, pde, boundary)
    matrices = []
    for time in (earlier, later):
        operator.update_operator(time, mesh)
        matrix = dense(operator)
        if isinstance(boundary, Zero_Diffusion_BC):
            x = mesh.get_points()
            diffusion = pde.diffusion(time, x)
            convection = np.broadcast_to(pde.convection(time, x, diffusion), x.shape)
            source = np.broadcast_to(pde.source(time, x), x.shape)
            h0, hn = x[1]-x[0], x[-1]-x[-2]
            matrix[0, 0] = source[0]-convection[0]/h0
            matrix[0, 1] = convection[0]/h0
            matrix[-1, -1] = source[-1]+convection[-1]/hn
            matrix[-1, -2] = -convection[-1]/hn
        matrices.append(matrix)
    delta = later-earlier
    lhs = np.eye(mesh.get_size()) - delta*(1-explicit_weight)*matrices[0]
    rhs = (np.eye(mesh.get_size()) + delta*explicit_weight*matrices[1]) @ terminal
    if not isinstance(boundary, Zero_Diffusion_BC):
        lhs[[0, -1], :] = boundary_rows(mesh, boundary)
        rhs[[0, -1]] = 0.
    return np.linalg.solve(lhs, rhs)


class CoupledBoundaryTests(unittest.TestCase):
    def test_all_schemes_match_full_dense_boundary_system_on_nonuniform_meshes(self):
        pde = PDE(lambda t, x: -.2-.1*t+0*x,
                  lambda t, x, v: .1-.05*t+.02*x,
                  lambda t, x: .2+.1*t+.03*x*x)
        for nodes in (np.array([-1., -.5, .3, 1.]),
                      np.array([-1., -.8, -.3, .2, .6, 1.])):
            mesh = Mesh(lambda n, a, b: nodes.copy(), nodes.size, -1., 1.)
            for boundary in (Zero_Laplacian_BC(), Zero_Gradient_BC(),
                             RobinCondition(.7), Zero_Diffusion_BC()):
                terminal = np.exp(-nodes*nodes)
                if not isinstance(boundary, Zero_Diffusion_BC):
                    rows = boundary_rows(mesh, boundary)
                    terminal[0] = -rows[0, 1:] @ terminal[1:] / rows[0, 0]
                    terminal[-1] = -rows[1, :-1] @ terminal[:-1] / rows[1, -1]
                for scheme, weight in ((SchemeType.IMPLICIT, 0.), (SchemeType.EXPLICIT, 1.),
                                       (SchemeType.CRANK_NICOLSON, .5), (SchemeType.THETA, .3)):
                    with self.subTest(size=nodes.size, boundary=boundary.get_type(), scheme=scheme):
                        solver = FDSolver(Mesh(uniform_mesh, 2, .2, .6), mesh,
                                          operators(mesh, pde), scheme, boundary,
                                          TerminalCondition(lambda m: terminal), theta=weight)
                        solver.solver()
                        expected = reference_step(mesh, pde, boundary, weight, terminal)
                        assert_allclose(solver.get_solution_grid()[:, 0], expected, atol=1e-12)

    def test_robin_boundary_preserves_compatible_quadratic(self):
        nodes = np.array([-1., -.8, -.3, .2, .6, 1.])
        mesh = Mesh(lambda n, a, b: nodes.copy(), nodes.size, -1., 1.)
        boundary = RobinCondition(-1.)  # For u=1+x^2: outward derivative - u = 0.
        operator = LinearPDEOperator(mesh, make_pde(), boundary)
        expected = 1+nodes*nodes
        actual = expected.copy()
        actual[[0, -1]] = 0.
        boundary.apply_boundary_condition_after_update(operator=operator, u_t=actual)
        assert_allclose(actual, expected, atol=1e-13)

    def test_zero_gradient_heat_matches_cosine_solution(self):
        mesh = Mesh(uniform_mesh, 101, 0., 1.)
        solver = FDSolver(Mesh(uniform_mesh, 201, 0., .2), mesh,
                          operators(mesh, make_pde(.1)), SchemeType.CRANK_NICOLSON,
                          BoundaryConditionType.ZERO_GRADIENT,
                          TerminalCondition(lambda m: np.cos(np.pi*m.get_points())))
        solver.solver()
        expected = np.exp(-.1*np.pi**2*.2)*np.cos(np.pi*mesh.get_points())
        assert_allclose(solver.get_solution_grid()[:, 0], expected, rtol=0., atol=2e-5)

    def test_robin_heat_matches_analytic_eigenfunction(self):
        mesh = Mesh(uniform_mesh, 101, -1., 1.)
        frequency = .7
        solver = FDSolver(Mesh(uniform_mesh, 101, 0., .2), mesh,
                          operators(mesh, make_pde(.2)), SchemeType.CRANK_NICOLSON,
                          RobinCondition(frequency*np.tan(frequency)),
                          TerminalCondition(lambda m: np.cos(frequency*m.get_points())))
        solver.solver()
        expected = np.exp(-.2*frequency**2*.2)*np.cos(frequency*mesh.get_points())
        assert_allclose(solver.get_solution_grid()[:, 0], expected, rtol=0., atol=1e-5)

    def test_robin_enum_uses_parameters_from_operators(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        pde = make_pde(.2)
        ops = [LinearPDEOperator(mesh, pde, RobinCondition(.5)) for _ in range(2)]
        solver = FDSolver(Mesh(uniform_mesh, 2, 0., .1), mesh, ops,
                          SchemeType.CRANK_NICOLSON, BoundaryConditionType.ROBIN,
                          TerminalCondition(lambda m: np.exp(-m.get_points()**2)))
        solver.solver()
        actual = solver.get_solution_grid()[:, 0]
        assert_allclose(boundary_rows(mesh, RobinCondition(.5)) @ actual, 0., atol=1e-12)

    def test_robin_enum_rejects_missing_or_conflicting_parameters(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        pde = make_pde(.2)
        for ops in (operators(mesh, pde),
                    [LinearPDEOperator(mesh, pde, RobinCondition(mu)) for mu in (.5, .7)]):
            with self.subTest(operators=ops):
                with self.assertRaises(ValueError):
                    FDSolver(Mesh(uniform_mesh, 2, 0., .1), mesh, ops,
                             SchemeType.CRANK_NICOLSON, BoundaryConditionType.ROBIN,
                             TerminalCondition(lambda m: np.ones(m.get_size())))


class ReuseAndValidationTests(unittest.TestCase):
    def test_solver_and_operators_follow_refined_meshes(self):
        mesh = Mesh(uniform_mesh, 11, -2., 2.)
        time = Mesh(uniform_mesh, 11, 0., .2)
        pde = make_pde(.2)
        terminal = lambda m: np.exp(-m.get_points()**2)
        solver = solve(mesh, time, pde, terminal)
        mesh.update(31)
        time.update(21)
        solver.solver()
        expected = solve(mesh, time, pde, terminal).get_solution_grid()
        self.assertEqual(solver.get_solution_grid().shape, (31, 21))
        assert_allclose(solver.get_solution_grid(), expected)

    def test_shared_operators_keep_each_solver_boundary_when_reused(self):
        mesh = Mesh(uniform_mesh, 11, -2., 2.)
        time = Mesh(uniform_mesh, 11, 0., .2)
        ops = operators(mesh, make_pde(.2))
        tc = TerminalCondition(lambda m: np.exp(-m.get_points()**2))
        first = FDSolver(time, mesh, ops, SchemeType.CRANK_NICOLSON,
                         BoundaryConditionType.ZERO_LAPLACIAN, tc)
        second = FDSolver(time, mesh, ops, SchemeType.CRANK_NICOLSON,
                          BoundaryConditionType.ZERO_GRADIENT, tc)
        first.solver()
        expected = first.get_solution_grid().copy()
        second.solver()
        first.solver()
        assert_allclose(first.get_solution_grid(), expected)

    def test_readonly_cached_terminal_is_reusable(self):
        mesh = Mesh(uniform_mesh, 11, -2., 2.)
        terminal = np.exp(-mesh.get_points()**2)
        terminal.flags.writeable = False
        solver = solve(mesh, Mesh(uniform_mesh, 11, 0., .2), make_pde(.2), lambda m: terminal)
        expected = solver.get_solution_grid().copy()
        solver.solver()
        assert_allclose(solver.get_solution_grid(), expected)
        assert_allclose(solver.get_solution_grid()[:, -1], terminal)

    def test_repeated_operator_handles_time_dependent_coefficients(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        pde = PDE(lambda t, x: -(1+t), lambda t, x, v: 0., lambda t, x: 0.)
        operator = LinearPDEOperator(mesh, pde, Zero_Laplacian_BC())
        actual = np.empty(7)
        ThetaScheme([operator, operator], .5).step_solver(mesh, .2, .6, actual, np.ones(7))
        assert_allclose(actual, (1-.2*1.6)/(1+.2*1.2))

    def test_scalar_coefficients_match_vector_coefficients(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        scalar = PDE(lambda t, x: -.05, lambda t, x, v: .1, lambda t, x: .2)
        vector = make_pde(.2, .1, -.05)
        matrices = []
        for pde in (scalar, vector):
            op = operators(mesh, pde, 1)[0]
            op.update_operator(0., mesh)
            matrices.append(dense(op))
        assert_allclose(*matrices)

    def test_invalid_coefficients_are_rejected_before_numba_kernels(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        for diffusion in (lambda t, x: -.1, lambda t, x: np.nan,
                          lambda t, x: np.zeros(x.size-1)):
            with self.subTest(diffusion=diffusion):
                op = operators(mesh, PDE(lambda t, x: 0., lambda t, x, v: 0., diffusion), 1)[0]
                with self.assertRaises(ValueError):
                    op.update_operator(0., mesh)

    def test_invalid_mesh_update_preserves_previous_mesh(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        original = mesh.get_points().copy()
        for generator in (lambda n, a, b: np.zeros(n),
                          lambda n, a, b: np.array([a, np.nan, b])):
            with self.subTest(generator=generator):
                with self.assertRaises(ValueError):
                    mesh.update_mesh(-1., 1., 7, generator)
                assert_allclose(mesh.get_points(), original)
                assert_allclose(mesh.get_shift(), np.diff(original))

    def test_invalid_theta_or_operator_count_is_rejected(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        ops = operators(mesh, make_pde())
        for theta in (-.1, 1.1, np.nan, np.inf):
            with self.subTest(theta=theta):
                with self.assertRaises(ValueError):
                    ThetaScheme(ops, theta)
        for count in (0, 1, 3):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    ThetaScheme(operators(mesh, make_pde(), count), .5)

    def test_terminal_dimensions_and_finiteness_are_checked(self):
        mesh = Mesh(uniform_mesh, 7, -1., 1.)
        for terminal in (lambda m: np.ones(6), lambda m: np.full(7, np.nan)):
            with self.subTest(terminal=terminal):
                with self.assertRaises(ValueError):
                    solve(mesh, Mesh(uniform_mesh, 2, 0., .1), make_pde(), terminal)

    def test_tridiagonal_single_node_system(self):
        diagonal, rhs, empty = np.array([2.]), np.array([3.]), np.empty(0)
        assert_allclose(Tools.tdr_system_solver(diagonal, empty, empty, rhs), [1.5])
        assert_allclose(Tools.apply_tdr(diagonal, empty, empty, rhs), [6.])

    def test_tridiagonal_invalid_dimensions_and_zero_pivots_raise(self):
        for kernel in (Tools.tdr_system_solver, Tools.apply_tdr):
            with self.subTest(kernel=kernel):
                with self.assertRaises(ValueError):
                    kernel(np.ones(3), np.ones(1), np.ones(2), np.ones(3))
        for diagonal in (np.array([0., 2.]), np.array([1., 1.])):
            with self.subTest(diagonal=diagonal):
                with self.assertRaisesRegex(ValueError, 'pivot'):
                    Tools.tdr_system_solver(diagonal, np.ones(1), np.ones(1), np.ones(2))


if __name__ == '__main__':
    unittest.main()
