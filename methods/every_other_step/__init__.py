"""Team example: replan on even steps and use the next planned input on odd steps."""

import numpy as np

from mpcbench.api import Decision
from mpcbench.baselines import LinearMPC
from mpcbench.trajectory import BOUND_TOL, plan_excess, rollout


class EveryOtherStep:
    setup_solver_calls = 0
    setup_iterations = 0

    def __init__(self, model):
        self.model = model
        self.mpc = LinearMPC(model)
        self.plan = None

    def act(self, observation):
        if observation.step % 2 and self.plan is not None and len(self.plan) > 1:
            shifted = np.vstack((self.plan[1:], self.plan[-1]))
            if plan_excess(self.model, rollout(self.model, observation.state, shifted), shifted) <= BOUND_TOL:
                return Decision(shifted[0], shifted, solver_calls=0, iterations=0, status="reused_plan")
        decision = self.mpc.act(observation)
        self.plan = decision.plan
        return decision


def create_controller(model, rng):
    return EveryOtherStep(model)
