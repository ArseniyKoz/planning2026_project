"""Interface shared by controller plugins and the benchmark."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    A: np.ndarray
    B: np.ndarray
    q: np.ndarray             # diagonal state weights
    r: np.ndarray             # diagonal input weights
    q_terminal: np.ndarray    # diagonal as a vector, or a full symmetric PSD matrix
    x_min: np.ndarray
    x_max: np.ndarray
    u_min: np.ndarray
    u_max: np.ndarray
    horizon: int
    dt: float
    state_bounds_at: str = "future"  # future: x1..xH, stages: x0..x(H-1), all: x0..xH

    @property
    def bounded_state_nodes(self):
        return {"future": slice(1, None), "stages": slice(None, -1), "all": slice(None)}[self.state_bounds_at]


@dataclass(frozen=True)
class Observation:
    step: int
    state: np.ndarray
    reference: np.ndarray    # H stage targets followed by the terminal target


@dataclass
class Decision:
    action: np.ndarray | None
    plan: np.ndarray | None = None  # optional nominal input sequence, starting with action
    solver_calls: int | None = None
    iterations: int | None = None
    status: str = "ok"
    attempts: tuple[dict[str, object], ...] = ()  # optional per-solver diagnostics in execution order
