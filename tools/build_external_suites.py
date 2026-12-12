"""Rebuild the frozen external suites from two pinned public Git checkouts.

The normal benchmark reads the resulting JSON offline. See suites/EXTERNAL.md
for the optional build environment and the distinction between source instances
and the local 20-step comparison protocol.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import warnings
from importlib.metadata import version
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import cvxpy as cp
import numpy as np

from caesar_cases import FILES, caesar_cases


OSQP_REV = "5c79e870c4bd697383f66f5dff26aea29dc1ebfa"
CAESAR_REV = "5c1e104973a6e19cfc8384665a7eb69f52ee74f7"
STEPS = 20
DIMENSIONS = (10, 16, 20, 26, 34)


def verify_checkout(folder, revision, files):
    head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError(f"{folder}: expected {revision}, found {head}")
    subprocess.run(["git", "-C", str(folder), "diff", "--quiet", revision, "--", *files], check=True)


def caesar_problem(m, target):
    """Independent statement of the source's stage bounds and zero terminal target."""
    h, nx, nu = m["horizon"], len(m["q"]), len(m["r"])
    x, u = cp.Variable((nx, h + 1)), cp.Variable((nu, h))
    initial = cp.Parameter(nx)
    constraints = [x[:, 0] == initial, x[:, 1:] == m["A"] @ x[:, :-1] + m["B"] @ u]
    for z, low, high in ((x[:, :-1], m["x_min"], m["x_max"]), (u, m["u_min"], m["u_max"])):
        for i, (lo, hi) in enumerate(zip(low, high)):
            if lo is not None:
                constraints.append(z[i, :] >= lo)
            if hi is not None:
                constraints.append(z[i, :] <= hi)
    terminal = np.asarray(m["q_terminal"])
    if terminal.ndim == 1:
        terminal = np.diag(terminal)
    cost = (cp.sum(cp.multiply(np.asarray(m["q"])[:, None], cp.square(x[:, :-1] - target[:, None]))) +
            cp.sum(cp.multiply(np.asarray(m["r"])[:, None], cp.square(u))) +
            cp.quad_form(x[:, -1], cp.psd_wrap(terminal)))
    return cp.Problem(cp.Minimize(cost), constraints), u, initial


def freeze(model, horizon, start, target, problem, controls, parameter):
    a, b = np.asarray(model["A"]), np.asarray(model["B"])
    state = np.array(start, dtype=float)
    replay, actions, costs = [], [], []
    for k in range(STEPS):
        parameter.value = state
        problem.solve(solver="CLARABEL", max_threads=1, tol_feas=1e-9, tol_gap_rel=1e-9, tol_gap_abs=1e-9)
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"reference problem at step {k}: {problem.status}")
        costs.append(float(problem.value))
        action = np.asarray(controls.value[:, 0]).ravel()
        replay.append(state.tolist())
        actions.append(action.tolist())
        state = a @ state + b @ action
    return {"horizon": horizon, "initial": np.asarray(start).tolist(), "reference": [target.tolist()] * (STEPS + 1),
            "disturbances": [[0] * len(target)] * STEPS, "replay_states": replay,
            "replay_inputs": actions, "replay_plan_costs": costs}


def render(value, level=0):
    """Keep numeric vectors on one line so a matrix row is readable in Git."""
    if isinstance(value, dict):
        open_char, close_char = "{", "}"
        items = [json.dumps(k) + ": " + render(v, level + 1) for k, v in value.items()]
    elif isinstance(value, list) and value and isinstance(value[0], (dict, list)):
        open_char, close_char = "[", "]"
        items = [render(v, level + 1) for v in value]
    else:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    indent = "  " * level
    return open_char + "\n" + ",\n".join(indent + "  " + item for item in items) + "\n" + indent + close_char


def add_case(suite, name, model, origin, data):
    suite["models"][name] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in model.items()}
    suite["scenarios"].append({"id": name, "model": name, "origin": dict(origin, published_horizon=data["horizon"]), **data})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osqp-source", type=Path, required=True)
    parser.add_argument("--caesar-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "suites")
    args = parser.parse_args()
    control_file = "problem_classes/control.py"
    verify_checkout(args.osqp_source, OSQP_REV, [control_file])
    verify_checkout(args.caesar_source, CAESAR_REV, [f"benchmarks/Benchmark_{f}.m" for f in FILES] +
                    ["benchmarks/odeFiles/quadcopter_abcd.mat", "benchmarks/Benchmark.m"])
    spec = importlib.util.spec_from_file_location("published_osqp_control", args.osqp_source / control_file)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    provenance = {
        "sources": {"osqp-control": {"repository": "https://github.com/osqp/osqp_benchmarks", "revision": OSQP_REV},
                    "caesar": {"repository": "https://github.com/ferreau/mpcBenchmarking", "revision": CAESAR_REV}},
        "replay": "20 nominal MPC steps from the published initial condition, zero disturbance, frozen offline with Clarabel",
        "build_packages": {p: version(p) for p in ("numpy", "scipy", "cvxpy", "clarabel")},
    }
    suites = {split: {"version": 2, "provenance": dict(provenance, split=split), "models": {}, "scenarios": []}
              for split in ("dev", "heldout")}

    for nx in DIMENSIONS:
        for seed in range(10):
            # Use the authors' actual seeded generator and their CVXPY formulation.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"(?s).*use of .* has resulted in matrix multiplication.*")
                source = upstream.ControlExample(nx, seed)
            model = dict(A=source.A.toarray(), B=source.B.toarray(), q=source.Q.diagonal(), r=source.R.diagonal(),
                         q_terminal=source.QN.toarray(), x_min=source.xmin, x_max=source.xmax,
                         u_min=source.umin, u_max=source.umax, dt=1.0, state_bounds_at="all")
            data = freeze(model, source.T, source.x0, np.zeros(nx), source.cvxpy_problem,
                          source.cvxpy_variables[1], source.cvxpy_param)
            origin = {"source": "osqp-control", "family": "Control", "dimension": nx, "instance_seed": seed}
            split = "dev" if seed in (0, 1) else "heldout"
            add_case(suites[split], f"osqp-control-n{nx}-s{seed:02}", model, origin, data)

    for family, variant, model, horizon, initial, target in caesar_cases(args.caesar_source):
        target = np.asarray(target, dtype=float)
        problem, controls, parameter = caesar_problem(dict(model, horizon=horizon), target)
        data = freeze(model, horizon, initial, target, problem, controls, parameter)
        data["terminal_reference"] = [0] * len(initial)  # upstream Benchmark.initTrajectories default xNr
        origin = {"source": "caesar", "family": family, "variant": variant}
        split = "dev" if family in ("ballOnPlate", "forcesExample") else "heldout"
        add_case(suites[split], f"caesar-{family}-v{variant}", model, origin, data)

    args.out.mkdir(parents=True, exist_ok=True)
    for split, suite in suites.items():
        path = args.out / f"external-{split}.json"
        path.write_text(render(suite) + "\n", encoding="utf-8", newline="\n")
        print(f"{path}: {len(suite['scenarios'])} scenarios")


if __name__ == "__main__":
    main()
