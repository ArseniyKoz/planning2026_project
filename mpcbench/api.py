"""Interface shared by controller plugins and the benchmark."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    A: np.ndarray
    B: np.ndarray
    q: np.ndarray             # diagonal state weights
    r: np.ndarray             # diagonal input weights
    q_terminal: np.ndarray
    x_min: np.ndarray
    x_max: np.ndarray
    u_min: np.ndarray
    u_max: np.ndarray
    horizon: int
    dt: float


@dataclass(frozen=True)
class Observation:
    step: int
    state: np.ndarray
    reference: np.ndarray    # (horizon + 1, state dimension), starts at this step


@dataclass
class Decision:
    action: np.ndarray | None
    plan: np.ndarray | None = None  # optional nominal input sequence, starting with action
    solver_calls: int | None = None
    iterations: int | None = None
    status: str = "ok"
