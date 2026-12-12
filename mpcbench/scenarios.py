"""Immutable experiment inputs. Controllers receive only Model and Observation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .api import Model


def array(value, name, shape):
    if np.iscomplexobj(value):
        raise ValueError(f"{name}: expected real values")
    a = np.asarray(value, dtype=float)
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
    replay_states: np.ndarray

    @property
    def steps(self):
        return len(self.disturbances)

    def preview(self, k):
        indices = np.minimum(k + np.arange(self.model.horizon + 1), self.steps)
        return self.reference[indices]


def parse_model(raw, horizon):
    nx, nu = len(raw["q"]), len(raw["r"])
    if not nx or not nu or type(horizon) is not int or horizon < 1:
        raise ValueError("state, input and horizon dimensions must be positive")
    values = {key: array(raw[key], key, (nx,)) for key in ("q", "q_terminal", "x_min", "x_max")}
    values.update({key: array(raw[key], key, (nu,)) for key in ("r", "u_min", "u_max")})
    model = Model(array(raw["A"], "A", (nx, nx)), array(raw["B"], "B", (nx, nu)),
                  **values, horizon=horizon, dt=float(raw["dt"]))
    if not np.isfinite(model.dt) or model.dt <= 0:
        raise ValueError("dt must be positive and finite")
    if (model.q < 0).any() or (model.q_terminal < 0).any() or (model.r <= 0).any():
        raise ValueError("q and q_terminal must be nonnegative and r positive")
    if (model.x_min >= model.x_max).any() or (model.u_min >= model.u_max).any():
        raise ValueError("each bound must have a positive width")
    return model


def read_suite(path: Path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["version"] != 1:
        raise ValueError("unsupported suite version")
    scenarios = []
    for raw in doc["scenarios"]:
        model = parse_model(doc["models"][raw["model"]], raw["horizon"])
        t, nx = len(raw["disturbances"]), len(model.q)
        if t < 1 or not isinstance(raw["id"], str) or not raw["id"]:
            raise ValueError("expected a named scenario with at least one transition")
        scenarios.append(Scenario(
            raw["id"], model, array(raw["initial"], "initial", (nx,)),
            array(raw["reference"], "reference", (t + 1, nx)),
            array(raw["disturbances"], "disturbances", (t, nx)),
            array(raw["replay_states"], "replay_states", (t, nx)),
        ))
    if not scenarios or len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("the suite needs scenarios with unique ids")
    return doc, scenarios
