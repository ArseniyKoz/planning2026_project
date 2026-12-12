"""Reference implementations using one common numerical backend."""

from functools import partial

import numpy as np

from .model import Model, optimize


def emit_solution(solution, case, emit):
    status = str(solution.status)
    if status in {"PrimalInfeasible", "AlmostPrimalInfeasible"}:
        return "infeasible", None
    if status in {"Solved", "AlmostSolved", "MaxIterations", "MaxTime"}:
        controls = np.asarray(solution.x[: 2 * case.horizon]).reshape(case.horizon, 2)
        if np.isfinite(controls).all():
            return status, emit(controls)
    return status, None


def full_soc(case, emit, rng=None):
    model = Model(case)
    answer = optimize(model, model.linear_rows(), exact_pairs=range(len(model.pairs)))
    return emit_solution(answer, case, emit)[0]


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
