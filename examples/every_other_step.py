"""Example plugin: replan on even steps and use the next planned input on odd steps."""

import numpy as np

from mpcbench.api import Decision
from mpcbench.baselines import LinearMPC


class EveryOtherStep:
    def __init__(self, model):
        self.mpc = LinearMPC(model)
        self.plan = None

    def act(self, observation):
        if observation.step % 2 == 0 or self.plan is None:
            decision = self.mpc.act(observation)
            self.plan = decision.plan
            return decision
        self.plan = np.vstack((self.plan[1:], self.plan[-1]))
        return Decision(self.plan[0], self.plan, solver_calls=0, iterations=0, status="reused_plan")


def create_controller(model, rng):
    return EveryOtherStep(model)
