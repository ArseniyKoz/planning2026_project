"""Use the exact finite-horizon LQR solution whenever it satisfies the MPC bounds."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mpcbench.api import Decision
from mpcbench.baselines import LinearMPC
from mpcbench.trajectory import plan_excess, rollout


class LQRThenQP:
    setup_solver_calls = 0  # QP solves; preparation includes H dense Riccati factorizations
    setup_iterations = 0

    def __init__(self, model):
        self.m = model
        h, nx, nu = model.horizon, len(model.q), len(model.r)
        q, r = np.diag(model.q), np.diag(model.r)
        self.terminal = np.diag(model.q_terminal) if model.q_terminal.ndim == 1 else model.q_terminal
        self.k = np.empty((h, nu, nx))
        self.feed_gain = np.empty_like(self.k)
        self.closed = np.empty((h, nx, nx))
        p = self.terminal
        for i in reversed(range(h)):
            bt_p = model.B.T @ p
            factor = cho_factor(r + bt_p @ model.B)
            self.k[i] = cho_solve(factor, bt_p @ model.A)
            self.feed_gain[i] = cho_solve(factor, model.B.T)
            self.closed[i] = model.A - model.B @ self.k[i]
            p = q + self.k[i].T @ r @ self.k[i] + self.closed[i].T @ p @ self.closed[i]
            p = (p + p.T) * 0.5

        self.u_gain = np.empty_like(self.k)
        state_gain = np.eye(nx)
        for i in range(h):
            self.u_gain[i] = -self.k[i] @ state_gain
            state_gain = self.closed[i] @ state_gain
        self.last_reference = None
        self.mpc = None

    def update_reference(self, reference):
        """Tracking feedforward. Reuse it only for exactly the same reference window."""
        h = self.m.horizon
        feed = np.empty((h, len(self.m.r)))
        linear = self.terminal @ reference[-1]
        for i in reversed(range(h)):
            feed[i] = self.feed_gain[i] @ linear
            linear = self.m.q * reference[i] + self.closed[i].T @ linear
        state_bias = np.zeros(len(self.m.q))
        self.u_bias = np.empty_like(feed)
        for i in range(h):
            self.u_bias[i] = feed[i] - self.k[i] @ state_bias
            state_bias = self.closed[i] @ state_bias + self.m.B @ feed[i]
        self.last_reference = reference.copy()

    def act(self, obs):
        if not np.array_equal(obs.reference, self.last_reference):
            self.update_reference(obs.reference)
        plan = self.u_gain @ obs.state + self.u_bias
        if np.all(plan >= self.m.u_min - 1e-10) and np.all(plan <= self.m.u_max + 1e-10):
            if plan_excess(self.m, rollout(self.m, obs.state, plan), plan) <= 1e-10:
                return Decision(plan[0], plan, solver_calls=0, iterations=0, status="lqr")
        if self.mpc is None:
            self.mpc = LinearMPC(self.m)
        return self.mpc.act(obs)


def create_controller(model, rng):
    return LQRThenQP(model)
