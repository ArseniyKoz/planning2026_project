"""One fixed subproblem. Only independently checked candidates become incumbents."""

import copy
import inspect
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter_ns

import numpy as np

from ..scenarios import array
from .checker import BoundChecker, assess, physical_clearance
from .model import SOLVE_COUNTS


@dataclass(frozen=True)
class Feedback:
    feasible: bool
    gap_met: bool
    violations: tuple  # (index in case.collision_pieces(), normalized time within that piece)


class CertificateError(RuntimeError):
    pass


def outward(value, upper):
    """Keep the direction of a rational bound when writing binary64 results."""
    f = float(value)
    if (upper and Fraction(f) < value) or (not upper and Fraction(f) > value):
        return math.nextafter(f, math.inf if upper else -math.inf)
    return f


def trial(case, exact_case, solve, tol, epsilon, deadline_ms, seed):
    supplied = replace(copy.deepcopy(case), tolerances=tol, epsilon=epsilon, deadline_ms=deadline_ms)
    rng = np.random.default_rng(seed)
    events = []
    upper, best_event, in_time, action = None, None, None, None
    lower, verifier = Fraction(0), None
    first_feasible, first_gap, checking_ns = None, None, 0

    def elapsed():
        return (perf_counter_ns() - start) / 1e6

    def emit(controls):
        nonlocal upper, lower, verifier, best_event, in_time, action, first_feasible, first_gap, checking_ns
        begin = perf_counter_ns()
        try:
            # Keep the submitted values for the certificate, event log and action
            # even if a participant reuses its output buffer while checking runs.
            u = array(controls, "accelerations", (case.horizon, 2)).copy()
            result = assess(exact_case, u, tol)
            checked = elapsed()
            event = dict(feasible=result.feasible, checked_ms=checked, cost=float(result.cost),
                         physical_min_m=result.physical_min,
                         projected_min_m=float(result.projected_min) if result.projected_min is not None else None,
                         endpoint_min_m=float(result.endpoint_min) if result.endpoint_min is not None else None,
                         accel_excess=float(result.accel_excess), speed_excess=float(result.speed_excess),
                         violations=result.violations, controls=u.tolist())
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            events.append({"feasible": False, "error": str(exc), "checked_ms": elapsed()})
            checking_ns += perf_counter_ns() - begin
            return Feedback(False, False, ())

        if result.feasible:
            if first_feasible is None:
                first_feasible = checked
            if checked <= deadline_ms and (in_time is None or result.cost < in_time):
                in_time, action = result.cost, u[0].copy()
            if upper is None or result.cost < upper:
                upper, best_event = result.cost, event
            if upper - lower > epsilon:
                if verifier is None:
                    verifier = BoundChecker(case, exact_case, tol)
                lower = max(lower, verifier.lower(result.worst_times, target=upper-epsilon))
            if lower > upper:
                raise CertificateError("verified lower bound exceeds the verified candidate cost")
            event.update(U=outward(upper, True), L=outward(lower, False), bound_checked_ms=elapsed())
            if first_gap is None and upper - lower <= epsilon:
                first_gap = event["bound_checked_ms"]
        event["miss_between_nodes"] = bool(result.violations and result.endpoint_min >= -tol.clearance
                                           and result.speed_excess <= tol.speed and result.accel_excess <= tol.accel)
        events.append(event)
        checking_ns += perf_counter_ns() - begin
        return Feedback(result.feasible, first_gap is not None, tuple(result.violations))

    work = dict(common_qps=0, common_socps=0, verification_qps=0, max_exact_pairs=0)
    token = SOLVE_COUNTS.set(work)
    start = perf_counter_ns()
    error = error_ms = None
    try:
        result = solve(supplied, emit, rng)
        if result is not None and not isinstance(result, str):
            returned_plan = not events and isinstance(result, (np.ndarray, list, tuple, dict))
            if returned_plan or inspect.isawaitable(result) or inspect.isasyncgen(result) or inspect.isgenerator(result):
                if inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED:
                    result.close()
                raise TypeError(f"solve_collision returned {type(result).__name__}. "
                                "Submit candidates with emit and return a synchronous status or None.")
        status = str(result or "finished")
    except CertificateError:
        raise
    except (Exception, SystemExit) as exc:
        error_ms = elapsed()
        status, error = "exception", f"{type(exc).__name__}: {exc}"
    finally:
        SOLVE_COUNTS.reset(token)
    total_ms = elapsed()
    last = next((e for e in reversed(events) if "controls" in e), {})
    shown = best_event or last
    if events and not last and error is None:
        error = events[-1].get("error") or "invalid submissions"
        # A rejected submission is recoverable while the participant is running.
        error_ms = total_ms
    if error:
        outcome = "error"
    elif first_gap is not None:
        outcome = "certified_gap"
    elif upper is not None:
        outcome = "feasible_only"
    elif status == "infeasible":
        outcome = "reported_infeasible"
    else:
        outcome = "rejected" if events else "no_candidate"
    return {
        "outcome": outcome, "method_status": status, "error": error, "error_ms": error_ms,
        "submissions": len(events), **work,
        "U": outward(upper, True) if upper is not None else None,
        "L": outward(lower, False) if upper is not None else None,
        "gap": outward(upper-lower, True) if upper is not None else None,
        "projected_min_m": shown.get("projected_min_m"), "physical_min_m": shown.get("physical_min_m"),
        "endpoint_min_m": shown.get("endpoint_min_m"),
        "clearance_source": "incumbent" if best_event else "last_rejected" if last else None,
        "miss_between_nodes": any(e.get("miss_between_nodes", False) for e in events),
        "first_violating_pairs": len(events[0].get("violations", ())) if events else None,
        "peak_violating_pairs": max((len(e.get("violations", ())) for e in events), default=None),
        "first_feasible_ms": first_feasible, "first_gap_ms": first_gap,
        "total_ms": total_ms, "checker_ms": checking_ns / 1e6,
        "method_ms_excluding_checker": total_ms - checking_ns / 1e6, "deadline_ms": deadline_ms,
        "miss_feasible_deadline": first_feasible is None or first_feasible > deadline_ms,
        "miss_gap_deadline": first_gap is None or first_gap > deadline_ms,
    }, events, action


def advance(scene, k, case, acceleration):
    """Execute one checked action and measure distance to the source motion through the whole step."""
    h = case.dt
    position = case.p0 + h*case.v0 + .5*h*h*acceleration
    velocity = case.v0 + h*acceleration
    gaps = [physical_clearance(case.p0 - scene.truth[j, k],
                               h*case.v0 - (scene.truth[j, k+1] - scene.truth[j, k]),
                               .5*h*h*acceleration, case.robot_radius + obs.radius)
            for j, obs in enumerate(case.obstacles)]
    return position, velocity, min(gaps, default=None)
