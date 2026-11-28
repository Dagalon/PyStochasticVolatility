import numpy as np

from Solvers.PDE_Solver.PDEOperators import LinearPDEOperator
from Solvers.PDE_Solver.BoundariesConditions import (
    BoundaryCondition, RobinCondition, boundary_condition_from_type,
)
from Solvers.PDE_Solver.TerminalConditions import TerminalCondition
from Solvers.PDE_Solver.Types import SchemeType, BoundaryConditionType
from Solvers.PDE_Solver.Meshes import Mesh
from Solvers.PDE_Solver import Schemes
from typing import List, Union


class FDSolver(object):
    """Solve u_t + L(t)u = 0 backwards from the supplied terminal values.

    bc_type is authoritative and may be a BoundaryCondition instance.
    ROBIN as an enum takes mu from matching RobinCondition operators.
    THETA uses the optional theta as its explicit weight (default .5).
    Spatial meshes need at least four nodes; time meshes need two.
    Explicit steps retain their usual conditional stability requirement.
    """

    def __init__(self,
                 mesh_t: Mesh,
                 mesh_x: Mesh,
                 operators: List[LinearPDEOperator],
                 scheme_type: SchemeType,
                 bc_type: Union[BoundaryConditionType, BoundaryCondition],
                 tc: TerminalCondition,
                 theta: float = 0.5):

        self._operators = operators
        self._mesh_t = mesh_t
        self._mesh_x = mesh_x
        self._validate_meshes()
        if not operators:
            raise ValueError("FDSolver needs at least one operator")
        self._u_grid = np.zeros(shape=(mesh_x.get_size(), mesh_t.get_size()))

        if scheme_type == SchemeType.EXPLICIT:
            self._scheme = Schemes.ExplicitScheme(operators[0])
        elif scheme_type == SchemeType.IMPLICIT:
            self._scheme = Schemes.ImplicitScheme(operators[0])
        elif scheme_type == SchemeType.CRANK_NICOLSON:
            self._scheme = Schemes.ThetaScheme(operators, 0.5)
        elif scheme_type == SchemeType.THETA:
            self._scheme = Schemes.ThetaScheme(operators, theta)
        else:
            raise ValueError("The operator type " + str(scheme_type))

        if bc_type == BoundaryConditionType.ROBIN:
            # Preserve the existing enum API when operators provide mu.
            boundaries = [op.get_boundary_condition() for op in operators]
            if not all(isinstance(bc, RobinCondition) and bc.get_type() == bc_type
                       for bc in boundaries):
                raise ValueError("ROBIN requires RobinCondition(mu) on each operator")
            if any(bc.get_mu() != boundaries[0].get_mu() for bc in boundaries):
                raise ValueError("All operators must use the same Robin mu")
            self._bc = boundaries[0]
        else:
            self._bc = boundary_condition_from_type(bc_type)
        self._tc = tc

    def _validate_meshes(self):
        for mesh, minimum in ((self._mesh_x, 4), (self._mesh_t, 2)):
            points = mesh.get_points()
            if (points.ndim != 1 or points.size < minimum or not np.all(np.isfinite(points))
                    or not np.all(np.diff(points) > 0)):
                raise ValueError("Solver meshes need finite, increasing nodes and sufficient size")
            if not np.array_equal(mesh.get_shift(), np.diff(points)):
                raise ValueError("Mesh shifts do not match its nodes; use update_mesh to change nodes")

    def get_solution_grid(self):
        return self._u_grid

    def solver(self):
        self._validate_meshes()
        for operator in self._operators:
            operator.set_boundary_condition(self._bc)
        shape = (self._mesh_x.get_size(), self._mesh_t.get_size())
        if self._u_grid.shape != shape:
            self._u_grid = np.zeros(shape)
        u_i_1 = np.zeros(self._mesh_x.get_size())

        u_i = np.array(self._tc.get_value(self._mesh_x), dtype=float, copy=True)
        if u_i.shape != (shape[0],) or not np.all(np.isfinite(u_i)):
            raise ValueError("Terminal values must be finite and match the spatial mesh")
        np.copyto(self._u_grid[:, -1], u_i)
        no_t_i = self._mesh_t.get_size()

        for i in range(no_t_i-2, -1, -1):
            self._scheme.step_solver(self._mesh_x,
                                     self._mesh_t.get_point(i),
                                     self._mesh_t.get_point(i+1),
                                     u_i_1,
                                     u_i)

            np.copyto(u_i, u_i_1)
            np.copyto(self._u_grid[:, i], u_i_1)

    def update_terminal_condition(self, tc: TerminalCondition):
        self._tc = tc








