"""Local benchmark CLI."""

import argparse
import gzip
import json
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREAD_VARS:
    os.environ[key] = "1"  # set before the numerical libraries are imported

from .baselines import BASELINE, METHODS, RECOVERY_SETTINGS, SOLVER_SETTINGS
from .experiments import EXPERIMENTS, ROOT, Experiment, read_experiment, suite_path
from .plugins import default_method_names, plugin_fingerprint, resolve_methods
from .report import digest, git_output, machine, pair_with_baseline, source_hash, source_tree_hash
from .report import summaries, write_csv, write_json
from .runner import BOUND_TOL, run_episode
from .scenarios import read_suite


def parser():
    p = argparse.ArgumentParser(prog="python -m mpcbench", description="Compare MPC computation and control quality.",
                                argument_default=argparse.SUPPRESS)
    p.add_argument("--experiment", help="experiment name or path to a TOML file")
    p.add_argument("--task", choices=("control", "collision", "navigation"), help="task type, normally set in the experiment")
    p.add_argument("--epsilon", type=float, help="absolute objective gap for fixed-normal collision MPC")
    listing = p.add_mutually_exclusive_group()
    listing.add_argument("--list-experiments", action="store_true", help="show the named experiments and exit")
    listing.add_argument("--list-scenarios", action="store_true", help="show matching scenario IDs and sizes and exit")
    listing.add_argument("--list-methods", action="store_true", help="show available methods, the selection and its reference")
    listing.add_argument("--list-egos", action="store_true", help="read the selected recordings and list participants and decision frames")
    p.add_argument("--suite", type=Path, help="override the scenario JSON")
    p.add_argument("--scenario", dest="scenarios", action="append", help="select scenario ID (repeatable)")
    p.add_argument("--source", dest="sources", action="append", help="select dataset source (repeatable)")
    p.add_argument("--family", dest="families", action="append", help="select scenario family (repeatable)")
    p.add_argument("--encounter", dest="encounters", action="append", help="collision interaction label (repeatable)")
    p.add_argument("--mode", choices=("both", "replay", "closed-loop"))
    p.add_argument("--plugin", dest="plugins", type=Path, action="append", help="controller file or package (repeatable)")
    p.add_argument("--methods-dir", type=Path, help="discover controllers in this directory")
    p.add_argument("--method", dest="methods", action="append", help="select method by name; the task reference is included")
    p.add_argument("--repeat", type=int, help="timing repeats on the same inputs and algorithm seed")
    p.add_argument("--seed", type=int, help="algorithm seed")
    p.add_argument("--order-seed", type=int, help="seed for execution order (defaults to --seed)")
    p.add_argument("--horizon", type=int, help="override the MPC prediction horizon")
    p.add_argument("--deadline-ms", type=float, help="decision deadline in ms (default: plant time step)")
    p.add_argument("--out", type=Path, help="new directory for the results")
    full = p.add_argument_group("full navigation recordings")
    full.add_argument("--corpus-dir", type=Path, help="directory for verified full-recording release packs")
    full.add_argument("--prepare", action="store_true", help="download and verify the selected full source packs")
    full.add_argument("--count", action="store_true", help="plan native decisions, replay calls and the closed-loop upper bound")
    full.add_argument("--audit", action="store_true", help="decode every selected recording and verify its timeline")
    full.add_argument("--originals", action="store_true", help="also fetch the verbatim annotations, calibrations and native YAML")
    full.add_argument("--ego", help="select one participant ID; the full experiment uses every participant")
    full.add_argument("--frame", type=int, help="select one native replay decision; the full experiment uses every interval")
    full.add_argument("--calibrations", type=Path, help="JSON of additional pixel-to-metre matrices keyed by view ID")
    full.add_argument("--resume", action="store_true", help="continue completed track blocks in the specified --out")
    full.add_argument("--status", metavar="RESULTS_DIR", type=Path, help="read the status of an existing full-navigation run")
    return p


def select_cases(config):
    suite, cases = read_suite(config.suite)
    origins = {raw["id"]: raw["origin"] for raw in suite["scenarios"] if "origin" in raw and suite["version"] == 2}
    if config.sources:
        available = {origin["source"] for origin in origins.values()}
        if set(config.sources) - available:
            raise ValueError(f"unknown source; available in this suite: {sorted(available)}")
        cases = [s for s in cases if origins.get(s.id, {}).get("source") in config.sources]
    if config.families:
        available = {origins.get(s.id, {}).get("family") for s in cases} - {None}
        if set(config.families) - available:
            raise ValueError(f"unknown family; available: {sorted(available)}")
        cases = [s for s in cases if origins.get(s.id, {}).get("family") in config.families]
    if config.scenarios:
        unknown = set(config.scenarios) - {s.id for s in cases}
        if unknown:
            raise ValueError(f"unknown scenario IDs: {sorted(unknown)}; use --list-scenarios")
        cases = [s for s in cases if s.id in config.scenarios]
    if config.horizon is not None:
        cases = [replace(s, model=replace(s.model, horizon=config.horizon),
                         replay_plan_costs=s.replay_plan_costs if s.model.horizon == config.horizon else None)
                 for s in cases]
    return suite, cases, origins


def default_experiment(options):
    task = options.get("task")
    if task == "navigation":
        return "navigation-full"
    if task == "control":
        return None
    if task == "collision":
        return "collision-smoke"
    if "suite" in options:
        path = suite_path(options["suite"])
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as file:
            suite = json.load(file)
        if not isinstance(suite, dict):
            raise ValueError("the suite must be a JSON object")
        if suite.get("format") == "full-navigation-v1":
            return "navigation-full"
        return "collision-smoke" if suite.get("task") == "collision" else None
    if {"encounters", "epsilon"} & options.keys():
        return "collision-smoke"
    if "horizon" in options or METHODS.keys() & set(options.get("methods", ())):
        return None
    if "methods" in options:
        from .collision.baselines import METHODS as collision_methods
        if collision_methods.keys() & set(options["methods"]):
            return "collision-smoke"
    if "scenarios" in options:
        # Older commands select an ID from the built-in linear suite without naming an experiment.
        with Experiment().suite.open(encoding="utf-8") as file:
            linear_ids = {scene["id"] for scene in json.load(file)["scenarios"]}
        return None if linear_ids.intersection(options["scenarios"]) else "collision-smoke"
    if {"plugins", "methods_dir"} & options.keys():
        return None  # legacy standalone linear controller invocations
    return "collision-smoke"


def print_methods(config):
    methods, plugins = resolve_methods(config, all_methods=True)
    defaults = default_method_names(config)
    baseline = defaults[0]
    selected = set(config.methods) | {baseline} if config.methods else set(defaults) | plugins.keys()
    missing = selected - methods.keys()
    if missing:
        raise ValueError(f"Unknown or incompatible methods {sorted(missing)} for {config.task}. Available: {sorted(methods)}")
    print(f"{'method':22} {'selection':15} implementation")
    for name in sorted(methods):
        role = "reference" if name == baseline else "selected" if name in selected else "available"
        origin = "built-in"
        if name in plugins:
            info = plugins[name]
            origin = f"{info['entry_file']} ({plugin_fingerprint(info)[:12]})"
            if "load_error" in info:
                role = "failed/selected" if name in selected else "failed"
                origin += f"  {info['load_error']}"
        print(f"{name:22} {role:15} {origin}")


def print_results(rows, by_scenario):
    print("mode         method              complete   within bounds   speedup*   cost delta*   recovery steps")
    for mode, name in sorted({(r["mode"], r["method"]) for r in rows}):
        group = [r for r in rows if r["mode"] == mode and r["method"] == name]
        scenarios = [s for s in by_scenario if s["mode"] == mode and s["method"] == name]
        ratios = [s["median_paired_speedup"] for s in scenarios if s["median_paired_speedup"] is not None]
        costs = [s["median_cost_delta_pct"] for s in scenarios if s["median_cost_delta_pct"] is not None]
        speed = f"{median(ratios):.2f}x" if ratios else "-"
        delta = f"{median(costs):+.3f}%" if costs else "-"
        complete = sum(r["status"] == "complete" for r in group)
        print(f"{mode:<12} {name:<18} {complete:>4}/{len(group):<4} {sum(r['within_limits'] for r in group):>9} "
              f"{speed:>11} {delta:>13} {sum(r['recovery_steps'] for r in group):>15}")
    print("* Median of scenario medians on completed, within-limit pairs against mpc-warm.")
    failures = Counter(r["error"] for r in rows if r["error"])
    for reason, count in failures.most_common(5):
        print(f"Failed episodes: {count} | {reason}")


def main(argv=None):
    p = parser()
    options = vars(p.parse_args(argv))
    if "status" in options:
        path = options.pop("status")
        if any(options.get(key) for key in ("prepare", "count", "audit", "originals", "resume",
                                            "list_experiments", "list_scenarios", "list_methods", "list_egos")):
            p.error("--status reads a result directory. Use a separate command for a listing, plan or run.")
        from .collision.full_report import show_status
        try:
            return show_status(path)
        except (OSError, ValueError) as error:
            p.error(str(error))
    if options.pop("list_experiments", False):
        invalid = False
        for path in sorted(EXPERIMENTS.glob("*.toml")):
            try:
                _, _, description = read_experiment(path)
                print(f"{path.stem:12} {description}")
            except (OSError, ValueError, TypeError) as error:
                print(f"{path.name}: {error}", file=sys.stderr)
                invalid = True
        return 2 if invalid else 0
    experiment_name = options.pop("experiment", None)
    list_methods = options.pop("list_methods", False)
    list_scenarios = options.pop("list_scenarios", False)
    out = options.pop("out", None)
    full_options = {
        key: options.pop(key)
        for key in ("corpus_dir", "prepare", "audit", "count", "originals", "list_egos",
                    "ego", "frame", "calibrations", "resume")
        if key in options
    }
    recipe = None
    try:
        if experiment_name is None:
            experiment_name = "navigation-full" if full_options and "task" not in options else default_experiment(options)
        config = Experiment()
        if experiment_name is not None:
            config, recipe, _ = read_experiment(experiment_name)
        config = replace(config, **options)
        config.validate()
        if list_methods:
            if any(full_options.get(key) for key in ("count", "audit", "prepare", "originals", "resume")):
                raise ValueError("--list-methods lists implementations. Use a separate command to count, prepare or run.")
            print_methods(config)
            return 0
        if config.task == "navigation":
            from .collision.full_run import run as run_full_navigation

            full_options["_argv"] = list(sys.argv[1:] if argv is None else argv)
            return run_full_navigation(config, recipe, out, list_scenarios, full_options, THREAD_VARS)
        if full_options:
            raise ValueError("full-recording options require --experiment navigation-full")
        if config.task == "collision":
            from .collision.benchmark import run as run_collision

            return run_collision(config, recipe, out, list_scenarios, THREAD_VARS)
        suite, cases, origins = select_cases(config)
        if list_scenarios:
            for case in cases:
                print(f"{case.id:<40} H={case.model.horizon:<3} steps={case.steps:<4} "
                      f"states={len(case.model.q):<3} inputs={len(case.model.r)} "
                      f"replay={'available' if case.replay_states is not None else 'absent'}")
            return 0
        missing = [case.id for case in cases if case.replay_states is None]
        if config.mode != "closed-loop" and missing:
            raise ValueError(f"missing replay_states for {missing}; use --mode closed-loop or supply a recorded trace")
        methods, plugins = resolve_methods(config)
    except (OSError, KeyError, ValueError, TypeError, ImportError, SyntaxError) as error:
        p.error(str(error))

    modes = ["replay", "closed-loop"] if config.mode == "both" else [config.mode]
    stamp = datetime.now(timezone.utc)
    out = out or ROOT / "results" / stamp.strftime("%Y%m%dT%H%M%S%fZ")
    if out.exists():
        p.error(f"output directory already exists: {out}")
    tracked = git_output("status", "--porcelain")
    order_seed = config.seed if config.order_seed is None else config.order_seed
    manifest = {
        "format_version": 2, "state": "running", "started_utc": stamp.isoformat(),
        "experiment": {"file": recipe.name, "sha256": source_hash(recipe)} if recipe else None,
        "suite": suite_path(config.suite).name, "suite_sha256": digest(json.dumps(suite, sort_keys=True, separators=(",", ":"))),
        "scenarios": {s.id: {"horizon": s.model.horizon, "steps": s.steps, "dt": s.model.dt} for s in cases},
        "modes": modes, "reference_method": BASELINE, "methods": list(methods), "plugins": plugins,
        "source_sha256": source_tree_hash(), "lock_sha256": source_hash(ROOT / "uv.lock"),
        "git_revision": git_output("rev-parse", "HEAD"), "git_dirty": None if tracked is None else bool(tracked),
        "machine": machine(), "thread_environment": {key: os.environ.get(key) for key in THREAD_VARS},
        "baseline_solver": {"name": "OSQP", "algebra": "builtin", "settings": SOLVER_SETTINGS,
                            "recovery": {"name": "Clarabel", "settings": RECOVERY_SETTINGS,
                                         "policy": "same QP after rejected solve; retained until end of episode"}},
        "repeat": config.repeat, "algorithm_seed": config.seed, "order_seed": order_seed,
        "deadline_ms_override": config.deadline_ms, "bound_tolerance": BOUND_TOL,
    }
    if "provenance" in suite:
        manifest["suite_provenance"] = suite["provenance"]
        for case in cases:
            if case.id in origins:
                manifest["scenarios"][case.id]["origin"] = origins[case.id]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    episodes, latencies = [], defaultdict(list)
    order_rng = random.Random(order_seed)
    with (out / "steps.jsonl").open("w", encoding="utf-8", newline="\n") as steps:
        for repeat in range(1, config.repeat + 1):
            blocks = [(s, mode) for s in cases for mode in modes]
            order_rng.shuffle(blocks)
            for case, mode in blocks:
                names = list(methods)
                order_rng.shuffle(names)
                seed = int(digest(json.dumps([config.seed, case.id]))[:16], 16)
                for name in names:
                    summary, actions = run_episode(case, name, methods[name], mode, seed,
                                                   config.deadline_ms or case.model.dt * 1000)
                    summary.update(repeat=repeat, order=len(episodes) + 1, horizon=case.model.horizon)
                    if origins:
                        origin = origins.get(case.id, {})
                        summary.update(source=origin.get("source"), family=origin.get("family"))
                    episodes.append(summary)
                    for action in actions:
                        action.update(scenario=case.id, method=name, mode=mode, repeat=repeat)
                        steps.write(json.dumps(action, ensure_ascii=False, allow_nan=False) + "\n")
                        latencies[case.id, mode, name].append(action["wall_ms"])
                    steps.flush()
    pair_with_baseline(episodes)
    write_csv(out / "episodes.csv", episodes)
    by_scenario = summaries(episodes, latencies)
    write_csv(out / "summary.csv", by_scenario)
    manifest.update(state="complete", episodes=len(episodes))
    write_json(out / "manifest.json", manifest)
    print_results(episodes, by_scenario)
    print(f"Results: {out.resolve()}")
    return int(any(e["status"] != "complete" for e in episodes))


if __name__ == "__main__":
    if os.name == "nt":
        for stream in (sys.stdout, sys.stderr):
            if not stream.isatty():
                stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
