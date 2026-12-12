"""Standard box-constrained linear MPC, in warm and cold implementations."""

import numpy as np
import osqp
from scipy import sparse

from .api import Decision


SOLVER_SETTINGS = {"verbose": False, "adaptive_rho": False,
                   "eps_abs": 1e-6, "eps_rel": 1e-6, "max_iter": 10000}


class QuadraticProgram:
    def __init__(self, m):
        self.model = m
        h, nx, nu = m.horizon, len(m.q), len(m.r)
        # z = (x_0, ..., x_h, u_0, ..., u_{h-1})
        # Preserve the diagonal setup/update path for the original benchmark.
        if m.q_terminal.ndim == 1:
            self.state_weights = np.vstack((np.tile(m.q, (h, 1)), m.q_terminal))
            self.P = sparse.diags(2 * np.r_[self.state_weights.ravel(), np.tile(m.r, h)], format="csc")
        else:
            self.state_cost = sparse.block_diag((sparse.diags(np.tile(m.q, h)), m.q_terminal), format="csc")
            cost = sparse.block_diag((self.state_cost, sparse.diags(np.tile(m.r, h))), format="csc")
            self.P = sparse.triu(2 * cost, format="csc")
        shift = sparse.diags(np.ones(h), -1, shape=(h + 1, h + 1))
        ax = sparse.eye((h + 1) * nx) - sparse.kron(shift, m.A)
        bu = sparse.vstack((sparse.csc_matrix((nx, h * nu)), -sparse.kron(sparse.eye(h), m.B)))
        dynamics = sparse.hstack((ax, bu))
        self.constraint = sparse.vstack((dynamics, sparse.eye(self.P.shape[0])), format="csc")
        x_lower, x_upper = np.full((h + 1, nx), -np.inf), np.full((h + 1, nx), np.inf)
        x_lower[m.bounded_state_nodes], x_upper[m.bounded_state_nodes] = m.x_min, m.x_max
        self.lower = np.r_[np.zeros((h + 1) * nx), x_lower.ravel(), np.tile(m.u_min, h)]
        self.upper = np.r_[np.zeros((h + 1) * nx), x_upper.ravel(), np.tile(m.u_max, h)]
        self.solver = None

    def solve(self, obs, warm):
        m = self.model
        self.lower[:len(m.q)] = obs.state
        self.upper[:len(m.q)] = obs.state
        if m.q_terminal.ndim == 1:
            state_linear = (self.state_weights * obs.reference).ravel()
        else:
            state_linear = self.state_cost @ obs.reference.ravel()
        q = np.r_[-2 * state_linear, np.zeros(m.horizon * len(m.r))]
        if self.solver is None:
            self.solver = osqp.OSQP(algebra="builtin")
            self.solver.setup(P=self.P, q=q, A=self.constraint, l=self.lower, u=self.upper,
                              warm_starting=warm, **SOLVER_SETTINGS)
        else:
            self.solver.update(q=q, l=self.lower, u=self.upper)
        result = self.solver.solve(raise_error=False)
        plan = None
        if result.info.status_val in (1, 2):
            plan = result.x[-m.horizon * len(m.r):].reshape(m.horizon, len(m.r)).copy()
        return Decision(plan[0] if plan is not None else None, plan, 1, int(result.info.iter), result.info.status)


class LinearMPC:
    def __init__(self, model, *, warm=True):
        self.model = model
        self.workspace = QuadraticProgram(model) if warm else None

    def act(self, observation):
        if self.workspace is not None:
            return self.workspace.solve(observation, warm=True)
        return QuadraticProgram(self.model).solve(observation, warm=False)


def warm_mpc(model, rng):
    return LinearMPC(model, warm=True)


def cold_mpc(model, rng):
    return LinearMPC(model, warm=False)


BASELINE = "mpc-warm"
METHODS = {BASELINE: warm_mpc, "mpc-cold": cold_mpc}
