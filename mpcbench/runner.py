"""Time controller code and evaluate the returned actions in a common plant."""

import copy
import json
from dataclasses import replace
from numbers import Integral
from time import perf_counter_ns, process_time_ns

import numpy as np

from .api import Decision, Observation
from .scenarios import array
from .trajectory import BOUND_TOL, bounds, plan_quality, squared


def timed_call(fn, *args):
    cpu = process_time_ns()
    wall = perf_counter_ns()
    value, error = None, None
    try:
        value = fn(*args)
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return value, (perf_counter_ns() - wall) / 1e6, (process_time_ns() - cpu) / 1e6, error


def counter(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("optimization counters must be nonnegative integers or None")
    return int(value)


def prepare(factory, model, rng):
    controller = factory(model, rng)
    if not callable(getattr(controller, "act", None)):
        raise ValueError("controller must define act(observation)")
    counts = {k: counter(getattr(controller, "setup_" + k, None)) for k in ("solver_calls", "iterations")}
    return controller, counts


def ready_decision(controller, obs, model):
    raw = controller.act(obs)
    d = raw if isinstance(raw, Decision) else Decision(raw)
    # A deferred/device array is ready only when its host values are available.
    action = array(d.action, "action", (len(model.r),)) if d.action is not None else None
    plan = array(d.plan, "plan", (model.horizon, len(model.r))) if d.plan is not None else None
    return replace(d, action=action, plan=plan)


def run_episode(scenario, method, factory, mode, seed, deadline_ms):
    if mode not in {"replay", "closed-loop"}:
        raise ValueError(f"unknown mode {mode}")
    if mode == "replay" and scenario.replay_states is None:
        raise ValueError(f"{scenario.id}: replay requires recorded states")
    m = scenario.model
    # Each controller gets private arrays and RNG. It cannot change the judge's inputs.
    prepared, setup_ms, setup_cpu, error = timed_call(prepare, factory, copy.deepcopy(m), np.random.default_rng(seed))
    controller, setup_counts = prepared if prepared is not None else (None, {})
    state = scenario.initial.copy()
    records, errors_squared = [], []
    cost = 0.0
    for k in range(scenario.steps):
        if error is not None:
            break
        if mode == "replay":
            state = scenario.replay_states[k]
        ref = scenario.preview(k)
        obs = Observation(k, state.copy(), ref.copy())
        decision, wall_ms, cpu_ms, error = timed_call(ready_decision, controller, obs, m)
        record = {"step": k, "state": state.tolist(), "reference": ref[0].tolist(),
                  "wall_ms": wall_ms, "cpu_ms": cpu_ms, "solver_calls": None, "iterations": None,
                  "valid_action": False, "violation": False, "max_excess_fraction": None}
        records.append(record)
        if error is not None:
            record["error"] = error
            break
        try:
            record.update(solver_calls=counter(decision.solver_calls), iterations=counter(decision.iterations),
                          method_status=str(decision.status))
            if decision.attempts:
                if not all(isinstance(a, dict) and isinstance(a.get("backend"), str) for a in decision.attempts):
                    raise ValueError("invalid solver attempt diagnostics")
                json.dumps(decision.attempts, allow_nan=False)
                record["attempts"] = list(decision.attempts)
            if decision.action is None:
                raise ValueError(f"controller returned no action ({decision.status})")
            action = decision.action
            with np.errstate(over="raise", invalid="raise"):
                if decision.plan is not None:
                    # Plugins may mutate their copy of the observation. Score on the original.
                    nominal, admissible = plan_quality(m, Observation(k, state, ref), decision)
                    record.update(plan_cost=nominal, plan_within_limits=admissible)
                    if mode == "replay" and scenario.replay_plan_costs is not None:
                        reference_cost = float(scenario.replay_plan_costs[k])
                        record.update(replay_reference_plan_cost=reference_cost,
                                      plan_cost_minus_reference=nominal - reference_cost if admissible else None)
                next_state = m.A @ state + m.B @ action + scenario.disturbances[k]
                dx = next_state - scenario.reference[k + 1]
                # Replay measures one-step outcomes, closed loop measures the full control episode.
                deviation = dx if mode == "replay" else state - ref[0]
                stage = squared(deviation, m.q) + squared(action, m.r)
                new_cost = cost + stage
                if k == scenario.steps - 1 and mode == "closed-loop":
                    terminal_error = dx if scenario.terminal_reference is None else next_state - scenario.terminal_reference
                    new_cost += squared(terminal_error, m.q_terminal)
                if not np.isfinite(new_cost):
                    raise ValueError("nonfinite cost")
                x_bad, x_excess = bounds(next_state, m.x_min, m.x_max)
                u_bad, u_excess = bounds(action, m.u_min, m.u_max)
                errors_squared.append(np.square(dx))
                record.update(valid_action=True, action=action.tolist(), next_state=next_state.tolist(),
                              stage_cost=stage, violation=x_bad or u_bad, state_violation=x_bad,
                              input_violation=u_bad, max_excess_fraction=max(x_excess, u_excess))
                state, cost = next_state, new_cost
        except (Exception, SystemExit) as exc:
            error = f"{type(exc).__name__}: {exc}"
            record["error"] = error

    completed = error is None and len(records) == scenario.steps
    valid = [s for s in records if s["valid_action"]]
    plans = [s for s in valid if "plan_cost" in s]
    reference_errors = [abs(s["plan_cost_minus_reference"]) / max(1., abs(s["replay_reference_plan_cost"]))
                        for s in plans if s.get("plan_cost_minus_reference") is not None]
    total_ms = setup_ms + sum(s["wall_ms"] for s in records)
    summary = {
        "scenario": scenario.id, "method": method, "mode": mode, "seed": seed,
        "status": "complete" if completed else "failed", "error": error, "steps_expected": scenario.steps,
        "steps_completed": len(valid), "setup_ms": setup_ms, "total_controller_ms": total_ms,
        "controller_cpu_ms": (setup_cpu + sum(s["cpu_ms"] for s in records)) or None,
        "failed_step": records[-1]["step"] if error and records else None,
        "recovery_steps": sum(any(a.get("recovery") for a in s.get("attempts", ())) for s in records),
        "deadline_ms": deadline_ms,
        "deadline_misses": scenario.steps - sum(s["wall_ms"] <= deadline_ms for s in valid),
        "violating_steps": sum(s["violation"] for s in valid),
        "within_limits": completed and all(not s["violation"] for s in valid),
        "max_excess_fraction": max((s["max_excess_fraction"] for s in valid), default=None),
        "cost": cost if completed else None,
        "tracking_rmse": np.sqrt(np.mean(errors_squared, axis=0)).tolist() if completed else None,
        "plans": len(plans), "admissible_plans": sum(s["plan_within_limits"] for s in plans),
        "mean_plan_cost": float(np.mean([s["plan_cost"] for s in plans])) if plans else None,
        "reference_comparisons": len(reference_errors),
        "max_scaled_reference_error": max(reference_errors, default=None),
    }
    for name in ("solver_calls", "iterations"):
        counts = [s[name] for s in records]
        summary[name] = sum(counts) if counts and all(v is not None for v in counts) else None
        setup_count = setup_counts.get(name)
        summary["setup_" + name] = setup_count
        summary["total_" + name] = setup_count + summary[name] if setup_count is not None and summary[name] is not None else None
    return summary, records
