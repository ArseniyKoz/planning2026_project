"""Reference implementations using one common numerical backend."""

from functools import partial

import numpy as np

from .model import Model, optimize


_CANDIDATE_STATUSES = {"Solved", "AlmostSolved", "MaxIterations", "MaxTime"}


def emit_solution(solution, case, emit):
    status = str(solution.status)
    if status in {"PrimalInfeasible", "AlmostPrimalInfeasible"}:
        return "infeasible", None
    if status in _CANDIDATE_STATUSES:
        controls = np.asarray(solution.x[: 2 * case.horizon]).reshape(case.horizon, 2)
        if np.isfinite(controls).all():
            return status, emit(controls)
    return status, None


def full_soc(case, emit, rng=None):
    model = Model(case)
    pairs = range(len(model.pairs))
    nominal = optimize(model, model.linear_rows(), exact_pairs=pairs)
    nominal_status, feedback = emit_solution(nominal, case, emit)
    if feedback is None and nominal_status in _CANDIDATE_STATUSES and np.isfinite(nominal.x[:model.dim]).all():
        return nominal_status  # A collector such as list.append supplies no feedback.
    if feedback is not None and feedback.gap_met:
        return nominal_status
    nominal_feasible = feedback is not None and feedback.feasible
    tolerance = case.tolerances

    def relaxed(inset):
        rows = model.linear_rows(accel_tol=max(0., float(tolerance.accel) - inset),
                                 speed_tol=max(0., float(tolerance.speed) - inset))
        return optimize(model, rows, exact_pairs=pairs, clearance_tol=max(0., float(tolerance.clearance) - inset))

    answer = relaxed(0.)
    status, feedback = emit_solution(answer, case, emit)
    if feedback is None or feedback.feasible:
        if status == "infeasible" and nominal_feasible:
            return nominal_status
        return status

    # An active relaxed constraint can round just outside the rational check.
    # Move one numerical residual inside to obtain another primal candidate.
    inset = max(8 * np.finfo(float).eps, answer.r_prim)
    status, feedback = emit_solution(relaxed(inset), case, emit)
    if feedback is not None and feedback.feasible:
        return status
    # Failure of the tightened solve cannot establish infeasibility of the full set.
    return nominal_status if nominal_feasible else "numerical_rejection"


def grid_rows(model, ordinary, pieces, safe):
    samples = [(i, j / pieces) for i in ordinary for j in range(pieces + 1)]
    rows = model.linear_rows(samples)
    if safe and samples:
        # On each subinterval endpoints also need q >= c2 * (1/pieces)^2 / 4.
        curvature = np.stack([model.pairs[i, 2] for i, _ in samples])
        rows = np.vstack((rows, rows[-len(samples):] - curvature / (4 * pieces**2)))
    return rows


def grid_qp(case, emit, rng=None, *, pieces, safe):
    model = Model(case)
    rows = grid_rows(model, range(len(model.pairs)), pieces, safe)
    return emit_solution(optimize(model, rows), case, emit)[0]


def exchange(case, emit, rng=None):
    model = Model(case)
    samples = {(i, t) for i in range(len(model.pairs)) for t in (0.0, 1.0)}
    for _ in range(60):
        answer = optimize(model, model.linear_rows(sorted(samples)))
        status, feedback = emit_solution(answer, case, emit)
        if feedback is None or feedback.feasible:
            return status
        cuts = set(feedback.violations) - samples
        if not cuts:
            return "no_new_cut"
        samples.update(cuts)
    return "iteration_limit"


def promotion(case, emit, rng=None, *, threshold=1, two_sided=False):
    """Batch-promote violated pairs; the optional inner step offers a safe incumbent."""
    model = Model(case)
    pairs = set(range(len(model.pairs)))
    exact, extra, seen = set(), set(), set()
    for _ in range(2 * len(pairs) + 1):
        ordinary = sorted(pairs - exact)
        samples = [(i, t) for i in ordinary for t in (0., 1.)] + sorted(extra)
        answer = optimize(model, model.linear_rows(samples), exact_pairs=exact)
        status, feedback = emit_solution(answer, case, emit)
        if feedback is None or feedback.feasible:
            return status
        violated = {i for i, _ in feedback.violations} - exact
        if not violated:
            return "numerical_rejection"
        if two_sided:
            inner = optimize(model, grid_rows(model, ordinary, 1, True), exact_pairs=exact)
            _, incumbent = emit_solution(inner, case, emit)
            if incumbent is not None and incumbent.gap_met:
                return "inner_gap"
        promote = violated if threshold == 1 else violated & seen
        seen.update(violated)
        exact.update(promote)
        extra.update((i, t) for i, t in feedback.violations if i not in exact)
        extra = {(i, t) for i, t in extra if i not in exact}
    return "iteration_limit"


METHODS = {
    "full-soc": full_soc,
    "safe-1": partial(grid_qp, pieces=1, safe=True),
    "safe-2": partial(grid_qp, pieces=2, safe=True),
    "safe-4": partial(grid_qp, pieces=4, safe=True),
    "exchange": exchange,
    "nodes": partial(grid_qp, pieces=1, safe=False),
    "promote-1": promotion,
    "promote-2": partial(promotion, threshold=2),
}

DEFAULTS = ("full-soc", "safe-2", "exchange", "nodes")
