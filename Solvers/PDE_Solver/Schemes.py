import numpy as np

from Solvers.PDE_Solver.Operators import Operator
from Solvers.PDE_Solver.Types import SchemeType
from Tools.Types import ndarray
from typing import List
from abc import abstractmethod
from Solvers.PDE_Solver.Meshes import Mesh


class Scheme(object):
    def __init__(self, operator: List[Operator]):
        self._operator = operator

    @abstractmethod
    def step_solver(self, mesh: Mesh, t_i_1: float, t_i: float, u_i_1: ndarray, u_i: ndarray):
        pass

    def modify_operators(self, **kwargs):
        pass

    def set_parameters(self, **kwargs):
        pass

    @staticmethod
    def _step_size(mesh, t_i_1, t_i, u_i_1, u_i):
        delta = t_i - t_i_1
        if not np.isfinite(delta) or delta <= 0.:
            raise ValueError("A backward step needs finite, strictly increasing time endpoints")
        if u_i.shape != (mesh.get_size(),) or u_i_1.shape != u_i.shape:
            raise ValueError("Solution vectors must match the spatial mesh")
        return delta

    @staticmethod
    def _update(operator, mesh, t_i_1, t_i, scheme_type):
        time = t_i if scheme_type == SchemeType.EXPLICIT else t_i_1
        operator.update_operator(time, mesh)
        operator.apply_boundary_condition(t_i_1=t_i_1, t_i=t_i, operator=operator,
                                          scheme_type=scheme_type)


class ImplicitScheme(Scheme):
    def __init__(self, operator: Operator):
        Scheme.__init__(self, [operator])

    def step_solver(self, mesh: Mesh, t_i_1: float, t_i: float, u_i_1: ndarray, u_i: ndarray):
        delta = self._step_size(mesh, t_i_1, t_i, u_i_1, u_i)
        operator = self._operator[0]
        self._update(operator, mesh, t_i_1, t_i, SchemeType.IMPLICIT)
        np.copyto(u_i_1, operator.apply_implicit_operator(delta, u_i))
        operator.apply_boundary_condition_after_update(u_t=u_i_1, operator=operator)


class ExplicitScheme(Scheme):
    def __init__(self, operator: Operator):
        Scheme.__init__(self, [operator])

    def step_solver(self, mesh: Mesh, t_i_1: float, t_i: float, u_i_1: ndarray, u_i: ndarray):
        delta = self._step_size(mesh, t_i_1, t_i, u_i_1, u_i)
        operator = self._operator[0]
        self._update(operator, mesh, t_i_1, t_i, SchemeType.EXPLICIT)
        np.copyto(u_i_1, operator.apply_explicit_operator(delta, u_i))
        operator.apply_boundary_condition_after_update(u_t=u_i_1, operator=operator)


class ThetaScheme(Scheme):
    """Backward theta step, with theta as the EXPLICIT weight.

    theta=0 is implicit Euler, theta=1 explicit Euler, theta=.5 Crank-Nicolson.
    Weights enter the step sizes without rescaling shared operators.
    """

    def __init__(self, operator: List[Operator], theta: float):
        if len(operator) != 2:
            raise ValueError("ThetaScheme needs two operators (explicit, implicit)")
        Scheme.__init__(self, operator)
        self.set_parameters(theta=theta)

    def get_theta(self):
        return self._theta

    def set_parameters(self, **kwargs):
        theta = kwargs['theta']
        if not np.isfinite(theta) or not 0. <= theta <= 1.:
            raise ValueError("Theta must be finite and between zero and one")
        self._theta = theta

    def step_solver(self, mesh: Mesh, t_i_1: float, t_i: float, u_i_1: ndarray, u_i: ndarray):
        delta = self._step_size(mesh, t_i_1, t_i, u_i_1, u_i)
        explicit, implicit = self._operator
        self._update(explicit, mesh, t_i_1, t_i, SchemeType.EXPLICIT)
        rhs = explicit.apply_explicit_operator(delta * self._theta, u_i)

        # Update after the explicit product so a repeated operator is also safe.
        self._update(implicit, mesh, t_i_1, t_i, SchemeType.IMPLICIT)
        np.copyto(u_i_1, implicit.apply_implicit_operator(delta * (1. - self._theta), rhs))
        implicit.apply_boundary_condition_after_update(u_t=u_i_1, operator=implicit)
