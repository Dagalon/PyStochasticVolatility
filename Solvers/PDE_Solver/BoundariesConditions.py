from abc import abstractmethod

import numpy as np

from Solvers.PDE_Solver.Types import BoundaryConditionType


class BoundaryCondition(object):
    def __init__(self, bc_type: BoundaryConditionType):
        self._bc_type = bc_type

    def get_type(self):
        return self._bc_type

    @abstractmethod
    def apply_boundary_condition(self, **kwargs):
        raise NotImplementedError("Use a concrete boundary condition")

    @abstractmethod
    def apply_boundary_condition_after_update(self, **kwargs):
        raise NotImplementedError("Use a concrete boundary condition")


class _EliminatedBoundaryCondition(BoundaryCondition):
    """Eliminate endpoints using u0=a*u1+b*u2, uN=c*u(N-1)+d*u(N-2).

    The full arrays retain dummy endpoint rows; their values do not enter
    the interior solve. Reconstruct the endpoints after each step.
    """

    def _weights(self, mesh):
        raise NotImplementedError

    def _checked_weights(self, mesh):
        if mesh.get_size() < 4:
            raise ValueError("This boundary condition needs at least four spatial nodes")
        return self._weights(mesh)

    def apply_boundary_condition(self, **kwargs):
        operator = kwargs['operator']
        a, b, c, d = self._checked_weights(operator.get_mesh())
        diagonal = operator.diagonal()
        lower = operator.diagonal_lower()
        upper = operator.diagonal_upper()
        left, right = lower[0], upper[-1]
        diagonal[1] += left * a
        upper[1] += left * b
        diagonal[-2] += right * c
        lower[-2] += right * d
        lower[0] = upper[-1] = 0.
        diagonal[0] = diagonal[-1] = upper[0] = lower[-1] = 0.

    def apply_boundary_condition_after_update(self, **kwargs):
        a, b, c, d = self._checked_weights(kwargs['operator'].get_mesh())
        value = kwargs['u_t']
        value[0] = a * value[1] + b * value[2]
        value[-1] = c * value[-2] + d * value[-3]


class Zero_Laplacian_BC(_EliminatedBoundaryCondition):
    """Linear extrapolation at both endpoints, also on nonuniform meshes."""

    def __init__(self):
        super().__init__(BoundaryConditionType.ZERO_LAPLACIAN)

    def _weights(self, mesh):
        h0, h1 = mesh.get_shift()[:2]
        hm, hn = mesh.get_shift()[-2:]
        return (1. + h0 / h1, -h0 / h1, 1. + hn / hm, -hn / hm)


class RobinCondition(_EliminatedBoundaryCondition):
    """Homogeneous Robin condition: outward derivative + mu*u = 0.

    Uses a quadratic, three-point one-sided derivative at each endpoint.
    mu=0 gives a zero gradient. The derivative is -u_x on the left and
    +u_x on the right.
    """

    def __init__(self, mu: float):
        super().__init__(BoundaryConditionType.ROBIN)
        if not np.isfinite(mu):
            raise ValueError("Robin mu must be finite")
        self._mu = mu

    def get_mu(self):
        return self._mu

    def _weights(self, mesh):
        h0, h1 = mesh.get_shift()[:2]
        hm, hn = mesh.get_shift()[-2:]
        left = (2*h0+h1) / (h0*(h0+h1)) + self._mu
        right = (2*hn+hm) / (hn*(hm+hn)) + self._mu
        if left == 0. or right == 0.:
            raise ValueError("Robin boundary cannot eliminate its endpoint (zero coefficient)")
        return ((h0+h1)/(h0*h1*left), -h0/(h1*(h0+h1)*left),
                (hm+hn)/(hm*hn*right), -hn/(hm*(hm+hn)*right))


class Zero_Gradient_BC(RobinCondition):
    def __init__(self):
        super().__init__(0.)
        self._bc_type = BoundaryConditionType.ZERO_GRADIENT


class Zero_Diffusion_BC(BoundaryCondition):
    """Suppress endpoint diffusion; keep reaction and one-sided convection."""

    def __init__(self):
        super().__init__(BoundaryConditionType.ZERO_DIFFUSION)

    def apply_boundary_condition(self, **kwargs):
        operator = kwargs['operator']
        convection, source = operator.get_boundary_coefficients()
        h0, hn = operator.get_mesh().get_shift()[[0, -1]]
        operator.diagonal()[0] = source[0] - convection[0]/h0
        operator.diagonal_upper()[0] = convection[0]/h0
        operator.diagonal()[-1] = source[-1] + convection[-1]/hn
        operator.diagonal_lower()[-1] = -convection[-1]/hn

    def apply_boundary_condition_after_update(self, **kwargs):
        # Endpoint values already satisfy the discretized boundary PDE.
        pass


def boundary_condition_from_type(bc_type):
    """Build conditions that need no extra parameters; accept instances too."""
    if isinstance(bc_type, BoundaryCondition):
        if type(bc_type) is BoundaryCondition:
            raise ValueError("Use a concrete boundary condition")
        return bc_type
    factories = {
        BoundaryConditionType.ZERO_LAPLACIAN: Zero_Laplacian_BC,
        BoundaryConditionType.ZERO_GRADIENT: Zero_Gradient_BC,
        BoundaryConditionType.ZERO_DIFFUSION: Zero_Diffusion_BC,
    }
    if bc_type not in factories:
        raise ValueError("Unsupported boundary type; Robin requires RobinCondition(mu)")
    return factories[bc_type]()
