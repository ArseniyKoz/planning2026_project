"""Numerical checks in the plant's original units."""

import numpy as np

from .scenarios import array


BOUND_TOL = 1e-5


def rollout(model, initial, controls):
    states = np.empty((len(controls) + 1, len(initial)))
    states[0] = initial
    for k, u in enumerate(controls):
        states[k + 1] = model.A @ states[k] + model.B @ u
    return states


def plan_excess(model, states, controls):
    """Largest positive bound violation in the actual nominal rollout."""
    x = states[model.bounded_state_nodes]
    if not np.isfinite(states).all() or not np.isfinite(controls).all():
        return float("inf")
    return float(max(0., np.max(model.x_min - x), np.max(x - model.x_max),
                     np.max(model.u_min - controls), np.max(controls - model.u_max)))


def bounds(value, lower, upper):
    excess = np.maximum(0, np.maximum(lower - value, value - upper))
    width = upper - lower
    if not np.isfinite(width).all():
        finite_end = np.where(np.isfinite(lower), lower, np.where(np.isfinite(upper), upper, 0))
        width = np.where(np.isfinite(width), width, np.maximum(1.0, np.abs(finite_end)))
    return bool(np.any(excess > BOUND_TOL)), float(np.max(excess / width))


def squared(value, weights):
    if weights.ndim == 2:
        return float(value @ weights @ value)
    return float(weights @ np.square(value))


def plan_quality(m, obs, decision):
    plan = array(decision.plan, "plan", (m.horizon, len(m.r)))
    if not np.allclose(plan[0], decision.action, atol=1e-9, rtol=0):
        raise ValueError("the first planned input differs from action")
    states = rollout(m, obs.state, plan)
    cost = float(np.sum((states[:-1] - obs.reference[:-1])**2 * m.q) + np.sum(plan**2 * m.r))
    cost += squared(states[-1] - obs.reference[-1], m.q_terminal)
    if not np.isfinite(cost):
        raise ValueError("nonfinite plan cost")
    return cost, plan_excess(m, states, plan) <= BOUND_TOL
