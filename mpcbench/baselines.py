"""Full-horizon MPC with a checked OSQP solve and same-QP recovery."""

import clarabel
import numpy as np
import osqp
from scipy import sparse

from .api import Decision
from .trajectory import BOUND_TOL, plan_excess, rollout


SOLVER_SETTINGS = {"verbose": False, "adaptive_rho": True, "adaptive_rho_interval": 50, "polishing": True,
                   "eps_abs": 1e-8, "eps_rel": 1e-8, "max_iter": 10000}
RECOVERY_SETTINGS = {"verbose": False, "max_threads": 1, "presolve_enable": False,
                     "chordal_decomposition_enable": False, "tol_feas": 1e-9,
                     "tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9}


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
        self.osqp = None
        self.clarabel = None

    def update_vectors(self, obs):
        m = self.model
        self.lower[:len(m.q)] = obs.state
        self.upper[:len(m.q)] = obs.state
        if m.q_terminal.ndim == 1:
            state_linear = (self.state_weights * obs.reference).ravel()
        else:
            state_linear = self.state_cost @ obs.reference.ravel()
        return np.r_[-2 * state_linear, np.zeros(m.horizon * len(m.r))]

    def solve_osqp(self, q, warm):
        if self.osqp is None:
            self.osqp = osqp.OSQP(algebra="builtin")
            self.osqp.setup(P=self.P, q=q, A=self.constraint, l=self.lower, u=self.upper,
                            warm_starting=warm, **SOLVER_SETTINGS)
        else:
            self.osqp.update(q=q, l=self.lower, u=self.upper)
        result = self.osqp.solve(raise_error=False)
        return result.x if result.info.status_val == 1 else None, result.info.status, int(result.info.iter)

    def solve_clarabel(self, q):
        # Identical quadratic cost and bounds. Express l <= Az <= u using
        # equality rows, finite upper rows and negated finite lower rows.
        if self.clarabel is None:
            self.equal = self.lower == self.upper
            self.hi = np.isfinite(self.upper) & ~self.equal
            self.lo = np.isfinite(self.lower) & ~self.equal
        b = np.r_[self.upper[self.equal], self.upper[self.hi], -self.lower[self.lo]]
        if self.clarabel is None:
            a = sparse.vstack((self.constraint[self.equal], self.constraint[self.hi], -self.constraint[self.lo]),
                              format="csc")
            n_eq = int(self.equal.sum())
            cones = [clarabel.ZeroConeT(n_eq)]
            if len(b) > n_eq:
                cones.append(clarabel.NonnegativeConeT(len(b) - n_eq))
            settings = clarabel.DefaultSettings()
            for key, value in RECOVERY_SETTINGS.items():
                setattr(settings, key, value)
            self.clarabel = clarabel.DefaultSolver(self.P, q, a, b, cones, settings)
        else:
            self.clarabel.update(q=q, b=b)
        result = self.clarabel.solve()
        status = str(result.status)
        return result.x if status == "Solved" else None, status, int(result.iterations)


class LinearMPC:
    setup_solver_calls = 0
    setup_iterations = 0

    def __init__(self, model, *, warm=True):
        self.model = model
        self.workspace = QuadraticProgram(model) if warm else None
        self.recovery = False

    def act(self, observation):
        m = self.model
        qp = self.workspace if self.workspace is not None else QuadraticProgram(m)
        q = qp.update_vectors(observation)
        attempts = []
        for backend in (("clarabel",) if self.recovery else ("osqp", "clarabel")):
            try:
                if backend == "osqp":
                    z, status, iterations = qp.solve_osqp(q, self.workspace is not None)
                else:
                    self.recovery = True  # cold still rebuilds the solver on every step
                    z, status, iterations = qp.solve_clarabel(q)
            except Exception as exc:
                z, status, iterations = None, f"{type(exc).__name__}: {exc}", 0
            attempt = {"backend": backend, "status": status, "iterations": iterations}
            if backend == "clarabel":
                attempt["recovery"] = True
            attempts.append(attempt)
            if z is None:
                continue
            plan = np.asarray(z[-m.horizon * len(m.r):]).reshape(m.horizon, len(m.r)).copy()
            excess = plan_excess(m, rollout(m, observation.state, plan), plan)
            attempt["max_plan_excess"] = excess if np.isfinite(excess) else None
            if excess <= BOUND_TOL:
                return Decision(plan[0], plan, len(attempts), sum(a["iterations"] for a in attempts),
                                backend, tuple(attempts))
            attempt["rejected"] = "bound_violation_or_nonfinite"
        reason = " / ".join(a["backend"] + " " + a.get("rejected", a["status"]) for a in attempts)
        return Decision(None, solver_calls=len(attempts), iterations=sum(a["iterations"] for a in attempts),
                        status=reason, attempts=tuple(attempts))


def warm_mpc(model, rng):
    return LinearMPC(model, warm=True)


def cold_mpc(model, rng):
    return LinearMPC(model, warm=False)


BASELINE = "mpc-warm"
METHODS = {BASELINE: warm_mpc, "mpc-cold": cold_mpc}
