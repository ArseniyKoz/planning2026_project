"""Immutable experiment inputs. Controllers receive only Model and Observation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .api import Model
from .experiments import suite_path


def array(value, name, shape):
    raw = np.asanyarray(value)
    if np.ma.isMaskedArray(raw) and np.ma.getmaskarray(raw).any():
        raise ValueError(f"{name}: masked components")
    if np.iscomplexobj(raw) or (raw.dtype == object and any(np.iscomplexobj(x) for x in raw.flat)):
        raise ValueError(f"{name}: expected real values")
    a = np.asarray(raw, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}")
    return a


@dataclass(frozen=True)
class Scenario:
    id: str
    model: Model
    initial: np.ndarray
    reference: np.ndarray
    disturbances: np.ndarray
    replay_states: np.ndarray | None
    terminal_reference: np.ndarray | None = None
    replay_plan_costs: np.ndarray | None = None

    @property
    def steps(self):
        return len(self.disturbances)

    def preview(self, k):
        indices = np.minimum(k + np.arange(self.model.horizon + 1), self.steps)
        preview = self.reference[indices]
        if self.terminal_reference is not None:
            preview[-1] = self.terminal_reference
        return preview


def bound_vector(raw, name, size):
    if len(raw) != size:
        raise ValueError(f"{name}: expected {size} bound entries")
    values = array([0.0 if v is None else v for v in raw], name, (size,))
    missing = [v is None for v in raw]
    values[missing] = -np.inf if name.endswith("_min") else np.inf
    return values


def terminal_weight(raw, nx):
    if np.ndim(raw) == 1:
        weights = array(raw, "q_terminal", (nx,))
        if np.any(weights < 0):
            raise ValueError("terminal weights must be nonnegative")
        return weights
    weights = array(raw, "q_terminal", (nx, nx))
    tolerance = 1e-12 * max(1.0, np.linalg.norm(weights, ord=np.inf))
    if not np.allclose(weights, weights.T, atol=tolerance, rtol=0):
        raise ValueError("q_terminal must be symmetric")
    symmetric = (weights + weights.T) / 2
    if np.linalg.eigvalsh(symmetric)[0] < -tolerance:
        raise ValueError("q_terminal must be positive semidefinite")
    return symmetric


def parse_model(raw, horizon):
    nx, nu = len(raw["q"]), len(raw["r"])
    if not nx or not nu or type(horizon) is not int or horizon < 1:
        raise ValueError("state, input and horizon dimensions must be positive")
    values = {key: bound_vector(raw[key], key, size) for key, size in
              (("x_min", nx), ("x_max", nx), ("u_min", nu), ("u_max", nu))}
    model = Model(array(raw["A"], "A", (nx, nx)), array(raw["B"], "B", (nx, nu)),
                  q=array(raw["q"], "q", (nx,)), r=array(raw["r"], "r", (nu,)),
                  q_terminal=terminal_weight(raw["q_terminal"], nx), **values, horizon=horizon,
                  dt=float(raw["dt"]), state_bounds_at=raw.get("state_bounds_at", "future"))
    if not np.isfinite(model.dt) or model.dt <= 0:
        raise ValueError("dt must be positive and finite")
    if model.state_bounds_at not in ("future", "all", "stages"):
        raise ValueError("state_bounds_at must be future, all, or stages")
    if (model.q < 0).any() or (model.r <= 0).any():
        raise ValueError("q must be nonnegative and r positive")
    if (model.x_min >= model.x_max).any() or (model.u_min >= model.u_max).any():
        raise ValueError("each bound must have a positive width")
    return model


def _scenario(raw, model):
    nx = len(model.q)
    if "disturbances" in raw:
        steps = len(raw["disturbances"])
        if "steps" in raw and (type(raw["steps"]) is not int or raw["steps"] != steps):
            raise ValueError(f"{raw['id']}: steps and disturbance length differ")
        disturbances = array(raw["disturbances"], "disturbances", (steps, nx))
    else:
        steps = raw.get("steps")
        if type(steps) is not int or steps < 1:
            raise ValueError(f"{raw['id']}: specify positive steps or a disturbance trace")
        disturbances = np.zeros((steps, nx))
    if steps < 1 or not isinstance(raw["id"], str) or not raw["id"]:
        raise ValueError("expected a named scenario with at least one transition")
    if ("reference" in raw) == ("target" in raw):
        raise ValueError(f"{raw['id']}: specify one of reference or constant target")
    if "target" in raw:
        reference = np.tile(array(raw["target"], "target", (nx,)), (steps + 1, 1))
    else:
        reference = array(raw["reference"], "reference", (steps + 1, nx))
    if "replay_plan_costs" in raw and "replay_states" not in raw:
        raise ValueError(f"{raw['id']}: replay costs require recorded replay_states")
    return Scenario(
        raw["id"], model, array(raw["initial"], "initial", (nx,)), reference, disturbances,
        array(raw["replay_states"], "replay_states", (steps, nx)) if "replay_states" in raw else None,
        array(raw["terminal_reference"], "terminal_reference", (nx,)) if "terminal_reference" in raw else None,
        array(raw["replay_plan_costs"], "replay_plan_costs", (steps,)) if "replay_plan_costs" in raw else None,
    )


def read_suite(path: Path):
    doc = json.loads(suite_path(path).read_text(encoding="utf-8"))
    if doc["version"] not in (1, 2):
        raise ValueError("unsupported suite version")
    scenarios = []
    for raw in doc["scenarios"]:
        if doc["version"] == 2 and "origin" in raw:
            origin = raw["origin"]
            if not isinstance(origin, dict) or not all(isinstance(origin.get(k), str) and origin[k]
                                                        for k in ("source", "family")):
                raise ValueError(f"{raw['id']}: origin needs source and family names")
        model = parse_model(doc["models"][raw["model"]], raw["horizon"])
        scenarios.append(_scenario(raw, model))
    if not scenarios or len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("the suite needs scenarios with unique ids")
    return doc, scenarios
