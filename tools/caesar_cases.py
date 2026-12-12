"""Port of selected CAESAR MPC problem definitions, distributed under EPL-1.0.

Upstream authors: Joachim Ferreau, Helfried Peyrl, Dimitris Kouzoupis and
Andrea Zanelli, ABB Corporate Research. See suites/licenses/CAESAR-EPL-1.0.txt.
The numerical plant matrices are read from the pinned upstream sources.
"""

import re

import numpy as np
from scipy import io, linalg, signal


FILES = ("ballOnPlate", "forcesExample", "springMass", "robotArm",
         "doubleInvertedPendulum", "tripleInvertedPendulum", "quadcopter")


def literal(text, field):
    """Read one literal MATLAB matrix assignment (no evaluation of MATLAB code)."""
    match = re.search(r"^\s*" + re.escape(field) + r"\s*=\s*\[([^\]]+)\]\s*;", text, re.MULTILINE)
    if not match:
        raise ValueError(f"missing literal matrix {field}")
    rows = match[1].replace("...", "").split(";")
    return np.asarray([[float(x) for x in row.replace(",", " ").split()] for row in rows])


def discrete_plant(text, dt):
    a, b = literal(text, "Ac"), literal(text, "Bc")
    return signal.cont2discrete((a, b, np.eye(len(a)), np.zeros_like(b)), dt, method="zoh")[:2]


def caesar_cases(checkout):
    folder = checkout / "benchmarks"
    sources = {}
    for family in FILES:
        text = (folder / f"Benchmark_{family}.m").read_text(encoding="latin-1")
        sources[family] = re.sub(r"%[^\n]*", "", text)

    def case(family, variant, model, horizon, initial, target=None):
        target = np.zeros(len(initial)) if target is None else target
        return family, variant, model, horizon, initial, target

    def plant(a, b, q, r, terminal, xmin, xmax, umin, umax, dt):
        return dict(A=a, B=b, q=q, r=r, q_terminal=terminal, x_min=xmin, x_max=xmax,
                    u_min=umin, u_max=umax, dt=dt, state_bounds_at="stages")

    family = "ballOnPlate"
    text = sources[family]
    plate = plant(literal(text, "problem.A"), literal(text, "problem.B"), [100, 10], [1], [100, 10],
                  [-.2, -.1], [.01, .1], [-.0524], [.0524], .01)
    yield case(family, 1, plate, 15, [-.05, .05], [0, .05])
    yield case(family, 2, plate, 15, [-.05, 0], [0, .05])
    yield case(family, 3, dict(plate, u_min=[-.03]), 15, [-.17, 0], [0, .05])
    yield case(family, 4, plate, 25, [-.15, 0])

    family = "forcesExample"
    a, b = (literal(sources[family], field) for field in ("problem.A", "problem.B"))
    terminal = linalg.solve_discrete_are(a, b, np.eye(2), np.eye(1))
    forces = plant(a, b, [1, 1], [1], terminal, [-5, -5], [5, 5], [-.5], [.5], 1)
    yield case(family, 1, forces, 9, [-4, 2])
    yield case(family, 2, dict(forces, q_terminal=np.diag(terminal)), 9, [-4, 2])

    family = "springMass"
    a, b = discrete_plant(sources[family], .01)
    terminal = linalg.solve_discrete_are(a, b, np.eye(6), np.eye(2))
    spring = plant(a, b, np.ones(6), np.ones(2), terminal, [-3.5]*6, [3.5]*6, [-.5]*2, [.5]*2, .01)
    displacement = np.array([0, 0, 3.5, 3.5, 0, 0])
    yield case(family, 1, spring, 200, .88 * displacement)
    yield case(family, 2, spring, 20, .5 * displacement)
    yield case(family, 3, dict(spring, q_terminal=np.diag(terminal)), 20, .5 * displacement)
    yield case(family, 4, spring, 40, .5 * displacement)

    family = "robotArm"
    a, b = discrete_plant(sources[family], .004)
    q = [1.14e4, 22.4, 1.14e4, 29.4]
    arm = plant(a, b, q, [.22, .237], q, [None, -1, None, -1], [None, 1, None, 1],
                [-100, -25], [100, 25], .004)
    yield case(family, 1, arm, 5, [-1, 0, 1, 0])
    yield case(family, 2, arm, 20, [-1, 0, 1, 0])

    for family in ("doubleInvertedPendulum", "tripleInvertedPendulum"):
        a, b = discrete_plant(sources[family], .01)
        c = literal(sources[family], "Cc")
        nx, nu = b.shape
        q = c.T @ (100 * np.eye(nu)) @ c
        assert np.array_equal(q, np.diag(np.diag(q)))
        terminal = linalg.solve_discrete_are(a, b, q, .1 * np.eye(nu))
        pendulum = plant(a, b, np.diag(q), [.1]*nu, terminal, [None]*nx, [None]*nx,
                         [-5]*nu, [5]*nu, .01)
        if nu == 2:
            initial, second_initial, horizon, second_limit = [.1, .05, .1, .05], [0, 0, .1, .5], 10, None
        else:
            initial = second_initial = [.05, .05, .05, .025, .025, .025]
            horizon, second_limit = 30, .15
        for variant, limit in enumerate((None, second_limit, .12), start=1):
            position = np.diag(q) != 0
            lower = [-limit if limited and limit is not None else None for limited in position]
            upper = [limit if limited else None for limited in position]
            yield case(family, variant, dict(pendulum, x_min=lower, x_max=upper), horizon,
                       second_initial if variant == 2 else initial)

    family = "quadcopter"
    data = io.loadmat(folder / "odeFiles" / "quadcopter_abcd.mat")
    assert np.array_equal(data["C"], np.eye(12)) and not data["D"].any()
    quad = plant(data["A"], data["B"], [0, 0, 10, 10, 10, 10, 0, 0, 0, 5, 5, 5], [.1]*4, [0]*12,
                 [-np.pi/6, -np.pi/6, None, None, None, -1] + [None]*6,
                 [np.pi/6, np.pi/6] + [None]*10, [9.6-10.5916]*4, [13-10.5916]*4, .1)
    for variant, horizon in ((2, 20), (3, 50)):
        yield case(family, variant, quad, horizon, [0]*12, [0, 0, 1] + [0]*9)
