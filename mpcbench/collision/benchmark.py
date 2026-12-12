"""Run frozen local problems or paired short rollouts with updated forecasts."""

import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from fractions import Fraction
from itertools import chain

import numpy as np

from ..experiments import ROOT, suite_path
from ..plugins import resolve_methods
from ..report import digest, git_output, machine, source_hash, source_tree_hash, write_csv, write_json
from .checker import BoundChecker, Tolerances
from .model import SOLVER_SETTINGS
from .problem import read_suite
from .statistics import navigation_summary, summarize
from .trial import advance, trial


def fixed_status(trials, scenes, exact, tol):
    """Classify the problem after timing. An optimizer status alone proves neither case."""
    grouped = defaultdict(list)
    for r in trials:
        grouped[r["scenario"]].append(r)
    for scene in scenes:
        rows = grouped[scene.id]
        classify_fixed(rows, scene.windows[0], exact[scene.id], tol)


def classify_fixed(rows, case, exact, tol):
    if any(r["U"] is not None for r in rows):
        label = "witnessed_feasible"
    elif (any(abs(v) > exact.max_speed + tol.speed for v in exact.v0)
          or BoundChecker(case, exact, tol).proves_infeasible()):
        label = "proved_infeasible"
    else:
        label = "unresolved"
    for r in rows:
        r["case_status"] = label
        if label == "witnessed_feasible" and r["method_status"] == "infeasible" and r["U"] is None:
            r["outcome"] = "false_infeasible"


def evaluate_scene(scene, mode, method, solve, tol, epsilon, budget, repeat, seed, exact, stream):
    position, velocity = scene.windows[0].p0, scene.windows[0].v0
    records, actual_gaps = [], []
    moves, realized_cost, outcome = 0, 0., "complete"
    windows = scene.windows[:1] if mode == "replay" else scene.windows
    for k, frozen in enumerate(windows):
        case = replace(frozen, p0=position, v0=velocity)
        rational = exact if k == 0 else case.rational()
        row, events, action = trial(case, rational, solve, tol, epsilon, budget or case.dt*1000, seed + k)
        row.update(scenario=scene.id, group=scene.origin["group"], source=scene.origin["source"],
                   family=scene.origin["family"], interaction=scene.origin["interaction"], forecast=scene.forecast,
                   design_cell=scene.origin.get("design_cell"),
                   exposure=scene.origin["exposure"], nominal_near_pairs=scene.origin["near_pairs"],
                   method=method, mode=mode, repeat=repeat, step=k, seed=seed+k,
                   horizon=case.horizon, dt=case.dt, obstacles=len(case.obstacles), margin_m=case.margin,
                   max_accel_mps2=case.max_accel, robot_radius_m=case.robot_radius)
        record = {"scenario": scene.id, "mode": mode, "method": method, "repeat": repeat, "step": k,
                  "p0": position.tolist(), "v0": velocity.tolist(), "events": events}
        records.append(row)
        if mode == "closed-loop":
            if action is None:
                # The offline deadline sees only submissions and failures already observed.
                failed_by_deadline = row["error_ms"] is not None and row["error_ms"] <= row["deadline_ms"]
                outcome = "method_error" if failed_by_deadline else "no_certified_action_at_deadline"
            else:
                position, velocity, gap = advance(scene, k, case, action)
                dp, da = position - case.reference[0], action - case.accel_reference[0]
                realized_cost += float(case.position_weight * (dp @ dp) + case.accel_weight * (da @ da))
                moves += 1
                record.update(applied=action.tolist(), next_position=position.tolist(), actual_physical_min_m=gap)
                if gap is not None:
                    actual_gaps.append(gap)
                    if gap < -float(tol.clearance):
                        outcome = "physical_collision"
                    elif gap < case.margin - float(tol.clearance):
                        outcome = "safety_margin_breach"
        stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        if outcome != "complete":
            break
    episode = dict(scenario=scene.id, group=scene.origin["group"], source=scene.origin["source"],
                   family=scene.origin["family"], method=method, repeat=repeat, forecast=scene.forecast,
                   design_cell=scene.origin.get("design_cell"),
                   outcome=outcome, planned_moves=len(windows), executed_moves=moves,
                   actual_physical_min_m=min(actual_gaps, default=None),
                   realized_cost=realized_cost if outcome == "complete" else None,
                   local_solves=len(records), method_errors=sum(r["error"] is not None for r in records),
                   total_ms=sum(r["total_ms"] for r in records))
    return records, episode


def run(config, recipe, out, listing, thread_vars):
    if config.horizon is not None:
        raise ValueError("collision horizons and normals are frozen in the scene; select matching scene IDs")
    path = suite_path(config.suite)
    doc, scenes = read_suite(path, sources=config.sources, families=config.families,
                             encounters=config.encounters, scenarios=config.scenarios,
                             first_window_only=listing or config.mode == "replay")
    if listing:
        for scene in scenes:
            c = scene.windows[0]
            print(f"{scene.id:<45} H={c.horizon:<2} dt={c.dt:.2f} discs={len(c.obstacles)} "
                  f"{scene.origin['interaction']} {scene.origin['exposure']} {scene.forecast}")
        return 0
    suite_hash = digest(json.dumps(doc, sort_keys=True, separators=(",", ":")))
    split, revisions = doc["split"], doc["sources"]
    del doc
    methods, plugins = resolve_methods(config)
    now = datetime.now(timezone.utc)
    out = out or ROOT / "results" / now.strftime("%Y%m%dT%H%M%S%fZ")
    if out.exists():
        raise ValueError(f"output directory already exists: {out}")
    tol, epsilon = Tolerances(), Fraction(str(config.epsilon))
    order_seed = config.seed if config.order_seed is None else config.order_seed
    modes = ["replay", "closed-loop"] if config.mode == "both" else [config.mode]
    tracked = git_output("status", "--porcelain")
    manifest = dict(format_version=2, task="collision", state="running", started_utc=now.isoformat(),
                    experiment={"file": recipe.name, "sha256": source_hash(recipe)} if recipe else None,
                    suite=path.name, suite_sha256=suite_hash,
                    split=split, source_revisions=revisions, source_sha256=source_tree_hash(),
                    lock_sha256=source_hash(ROOT / "uv.lock"), git_revision=git_output("rev-parse", "HEAD"),
                    git_dirty=None if tracked is None else bool(tracked), machine=machine(),
                    thread_environment={k: os.environ.get(k) for k in thread_vars}, solver_settings=SOLVER_SETTINGS,
                    modes=modes, methods=list(methods), plugins=plugins, repeat=config.repeat,
                    algorithm_seed=config.seed, order_seed=order_seed, epsilon=str(epsilon),
                    tolerances={k: str(v) for k, v in asdict(tol).items()}, deadline_ms_override=config.deadline_ms,
                    scenarios={s.id: dict(s.origin, horizon=s.windows[0].horizon, dt=s.windows[0].dt,
                                           obstacles=len(s.windows[0].obstacles), forecast=s.forecast) for s in scenes})
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    exact = {s.id: s.windows[0].rational() for s in scenes}
    fixed, local, navigation = [], [], []
    order = random.Random(order_seed)
    with (out / "events.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        for repeat in range(1, config.repeat + 1):
            blocks = [(s, mode) for s in scenes for mode in modes]
            order.shuffle(blocks)
            for scene, mode in blocks:
                names = list(methods)
                order.shuffle(names)
                seed = int(digest(json.dumps([config.seed, scene.id]))[:16], 16)
                for name in names:
                    rows, ep = evaluate_scene(scene, mode, name, methods[name], tol, epsilon, config.deadline_ms,
                                              repeat, seed, exact[scene.id], log)
                    if mode == "replay":
                        fixed.extend(rows)
                    else:
                        local.extend(rows)
                        navigation.append(ep)
                log.flush()
    if fixed:
        fixed_status(fixed, scenes, exact, tol)
        stats = summarize(fixed)
        write_csv(out / "trials.csv", fixed)
        write_csv(out / "summary.csv", stats)
        print("method                 feasible     at epsilon      rejected between nodes (scenes)")
        for r in stats:
            if r["scope"] == "all":
                print(f"{r['method']:<19} {r['feasible']:>6}/{r['trials']:<6} {r['at_gap']:>5}/{r['trials']:<6}"
                      f" {r['rejected_between_node_scenes']:>8}")
    if navigation:
        write_csv(out / "navigation.csv", navigation)
        write_csv(out / "navigation-summary.csv", navigation_summary(navigation))
        write_csv(out / "local-solves.csv", local)
        for name in methods:
            rows = [r for r in navigation if r["method"] == name]
            print(f"{name}: {sum(r['outcome']=='complete' for r in rows)}/{len(rows)} local rollouts complete")
    manifest.update(state="complete", replay_trials=len(fixed), navigation_episodes=len(navigation))
    write_json(out / "manifest.json", manifest)
    failures = {}
    for row in chain(fixed, local):
        if row["error"] is not None:
            failures.setdefault(row["method"], row)
    for method, row in failures.items():
        print(f"{method} failed on {row['scenario']} ({row['mode']}, step {row['step']}): {row['error']}",
              file=sys.stderr)
    print(f"Results: {out.resolve()}")
    return int(bool(failures))
