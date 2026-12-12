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


def _tolerance_bounds(case, inset=0.):
    tolerance = case.tolerances
    return dict(accel_tol=max(0., float(tolerance.accel) - inset),
                speed_tol=max(0., float(tolerance.speed) - inset),
                clearance_tol=max(0., float(tolerance.clearance) - inset))


def _exact_with_tolerances(model, emit, has_incumbent, checked=None):
    case = model.case

    def relaxed(inset):
        bounds = _tolerance_bounds(case, inset)
        return optimize(model, model.linear_rows(**bounds), exact_pairs=range(len(model.pairs)),
                        clearance_tol=bounds["clearance_tol"])

    if checked is None:
        answer = relaxed(0.)
        status, feedback = emit_solution(answer, case, emit)
    else:
        answer, status, feedback = checked
    if feedback is None:
        return "gap_not_certified" if has_incumbent else status
    if feedback.gap_met:
        return status
    has_incumbent |= feedback.feasible

    # An active relaxed constraint can round just outside the rational check.
    # Move one numerical residual inside to obtain another primal candidate.
    inset = max(8 * np.finfo(float).eps, answer.r_prim)
    status, feedback = emit_solution(relaxed(inset), case, emit)
    if feedback is not None and feedback.gap_met:
        return status
    # Failure of the tightened solve cannot establish infeasibility of the full set.
    if feedback is not None:
        has_incumbent |= feedback.feasible
    return "gap_not_certified" if has_incumbent else "numerical_rejection"


def full_soc(case, emit, rng=None):
    model = Model(case)
    nominal = optimize(model, model.linear_rows(), exact_pairs=range(len(model.pairs)))
    status, feedback = emit_solution(nominal, case, emit)
    if feedback is None and status in _CANDIDATE_STATUSES and np.isfinite(nominal.x[:model.dim]).all():
        return status  # A collector such as list.append supplies no feedback.
    if feedback is not None and feedback.gap_met:
        return status
    return _exact_with_tolerances(model, emit, feedback is not None and feedback.feasible)


def grid_rows(model, ordinary, pieces, safe, **bounds):
    samples = [(i, j / pieces) for i in ordinary for j in range(pieces + 1)]
    rows = model.linear_rows(samples, **bounds)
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
    bounds = {}
    has_incumbent = False
    # Each round promotes or marks a new pair, apart from one switch to the declared tolerances.
    for _ in range(2 * len(pairs) + 2):
        ordinary = sorted(pairs - exact)
        samples = [(i, t) for i in ordinary for t in (0., 1.)] + sorted(extra)
        answer = optimize(model, model.linear_rows(samples, **bounds), exact_pairs=exact,
                          clearance_tol=bounds.get("clearance_tol", 0.))
        status, feedback = emit_solution(answer, case, emit)
        violated = set()
        if feedback is not None:
            if feedback.gap_met:
                return status
            has_incumbent |= feedback.feasible
            violated = {i for i, _ in feedback.violations} - exact
        elif status != "infeasible":
            return status
        if not violated:
            if not bounds:
                # A nominal optimum or infeasibility does not settle the tolerance-defined problem.
                bounds = _tolerance_bounds(case)
                continue
            if status == "infeasible" and not has_incumbent:
                return status
            # No new cut is available. Count an exact numerical recovery before reporting a missing gap.
            checked = (answer, status, feedback) if exact == pairs else None
            return _exact_with_tolerances(model, emit, has_incumbent, checked)
        if two_sided:
            inner = optimize(model, grid_rows(model, ordinary, 1, True, **bounds), exact_pairs=exact,
                             clearance_tol=bounds.get("clearance_tol", 0.))
            _, incumbent = emit_solution(inner, case, emit)
            if incumbent is not None:
                has_incumbent |= incumbent.feasible
                if incumbent.gap_met:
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
