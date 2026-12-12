"""Local command-line entry point. Run from a clone using python -m mpcbench."""

import argparse
import importlib.util
import json
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

# Configure numerical libraries before their first import in this CLI process.
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREAD_VARS:
    os.environ[key] = "1"

from .baselines import BASELINE, METHODS, SOLVER_SETTINGS
from .report import ROOT, digest, git_output, machine, pair_with_baseline, source_hash, source_tree_hash
from .report import summaries, write_csv, write_json
from .runner import BOUND_TOL, run_episode
from .scenarios import read_suite


def load_plugin(path):
    path = path.resolve(strict=True)
    name = "mpcbench_plugin_" + digest(str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"expected a Python file: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # Packages resolve their own relative imports. Keep sibling imports for
    # existing standalone plugins that use the original file-based interface.
    if spec.submodule_search_locations is None:
        sys.path.append(str(path.parent))
    spec.loader.exec_module(module)
    factory = getattr(module, "create_controller", None)
    if not callable(factory):
        raise ValueError(f"{path.name} must export create_controller(model, rng)")
    return factory


def catalog_paths(directory):
    if not directory.is_dir():
        raise ValueError(f"method directory does not exist: {directory}")
    paths = sorted(path for path in directory.iterdir()
                   if not path.name.startswith((".", "_")) and (path.is_dir() or path.suffix == ".py"))
    if not paths:
        raise ValueError(f"no methods in {directory}; add a .py file or a package with __init__.py")
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare MPC computation and control quality with a warm MPC baseline.")
    p.add_argument("--suite", type=Path, default=ROOT / "suites" / "dev.json")
    p.add_argument("--scenario", action="append", help="select scenario ID (repeatable)")
    p.add_argument("--source", action="append", help="select a published source such as osqp-control or caesar (repeatable)")
    p.add_argument("--mode", choices=("both", "replay", "closed-loop"), default="both")
    p.add_argument("--plugin", type=Path, action="append", default=[], help="controller file or package (repeatable)")
    p.add_argument("--methods-dir", type=Path, help="run every controller file and package in this directory")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, help="override the horizon for all methods")
    p.add_argument("--deadline-ms", type=float, help="scoring deadline for act, default is the scenario time step")
    p.add_argument("--out", type=Path, help="new directory for the results")
    args = p.parse_args(argv)
    if args.repeat < 1 or (args.horizon is not None and args.horizon < 1):
        p.error("repeat and horizon must be positive")
    if args.deadline_ms is not None and (not math.isfinite(args.deadline_ms) or args.deadline_ms <= 0):
        p.error("deadline must be positive and finite")
    modes = ["replay", "closed-loop"] if args.mode == "both" else [args.mode]
    methods = METHODS.copy()
    plugins = {}
    try:
        suite, cases = read_suite(args.suite)
        paths = list(args.plugin)
        if args.methods_dir is not None:
            paths.extend(catalog_paths(args.methods_dir))
        for path in paths:
            entry = path / "__init__.py" if path.is_dir() else path
            package = entry.name == "__init__.py"
            name = entry.parent.resolve().name if package else entry.stem
            if name in methods:
                p.error(f"duplicate method name: {name}")
            if package and not entry.is_file():
                p.error(f"missing method entry point: {entry}")
            methods[name] = load_plugin(entry)
            info = {"entry_file": f"{name}/__init__.py" if package else entry.name, "sha256": source_hash(entry)}
            if package:
                info["package_sha256"] = source_tree_hash(entry.parent)
            plugins[name] = info
    except (OSError, KeyError, ValueError, TypeError, ImportError) as error:
        p.error(str(error))
    origins = {}
    if suite["version"] == 2:
        origins = {raw["id"]: raw["origin"] for raw in suite["scenarios"] if "origin" in raw}
    if args.source:
        available = {origin["source"] for origin in origins.values()}
        if set(args.source) - available:
            p.error(f"unknown source; available in this suite: {sorted(available)}")
        cases = [s for s in cases if origins.get(s.id, {}).get("source") in args.source]
    if args.scenario:
        unknown = set(args.scenario) - {s.id for s in cases}
        if unknown:
            p.error(f"unknown scenario IDs: {sorted(unknown)}")
        cases = [s for s in cases if s.id in args.scenario]
    if args.horizon is not None:
        # A frozen optimum belongs to the published horizon.
        cases = [replace(s, model=replace(s.model, horizon=args.horizon),
                         replay_plan_costs=s.replay_plan_costs if s.model.horizon == args.horizon else None)
                 for s in cases]
    stamp = datetime.now(timezone.utc)
    out = args.out or ROOT / "results" / stamp.strftime("%Y%m%dT%H%M%S%fZ")
    if out.exists():
        p.error(f"output directory already exists: {out}")
    tracked = git_output("status", "--porcelain")
    manifest = {
        "format_version": 1, "state": "running", "started_utc": stamp.isoformat(),
        "suite": args.suite.name, "suite_sha256": digest(json.dumps(suite, sort_keys=True, separators=(",", ":"))),
        "scenarios": {s.id: {"horizon": s.model.horizon, "steps": s.steps, "dt": s.model.dt} for s in cases},
        "modes": modes, "reference_method": BASELINE, "methods": list(methods), "plugins": plugins,
        "source_sha256": source_tree_hash(), "lock_sha256": source_hash(ROOT / "uv.lock"),
        "git_revision": git_output("rev-parse", "HEAD"), "git_dirty": None if tracked is None else bool(tracked),
        "machine": machine(), "thread_environment": dict.fromkeys(THREAD_VARS, "1"),
        "baseline_solver": {"name": "OSQP", "algebra": "builtin", "settings": SOLVER_SETTINGS},
        "repeat": args.repeat, "order_seed": args.seed, "deadline_ms_override": args.deadline_ms,
        "bound_tolerance": BOUND_TOL,
    }
    if "provenance" in suite:
        manifest["suite_provenance"] = suite["provenance"]
        for case in cases:
            if case.id in origins:
                manifest["scenarios"][case.id]["origin"] = origins[case.id]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    episodes, latencies = [], defaultdict(list)
    order_rng = random.Random(args.seed)
    with (out / "steps.jsonl").open("w", encoding="utf-8", newline="\n") as steps:
        for repeat in range(1, args.repeat + 1):
            blocks = [(s, mode) for s in cases for mode in modes]
            order_rng.shuffle(blocks)
            for case, mode in blocks:
                names = list(methods)
                order_rng.shuffle(names)
                seed = int(digest(json.dumps([args.seed, case.id, repeat]))[:16], 16)
                for name in names:
                    summary, actions = run_episode(case, name, methods[name], mode, seed,
                                                   args.deadline_ms or case.model.dt * 1000)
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
    write_csv(out / "summary.csv", summaries(episodes, latencies))
    manifest.update(state="complete", episodes=len(episodes))
    write_json(out / "manifest.json", manifest)
    for name in methods:
        group = [e for e in episodes if e["method"] == name]
        print(f"{name:<22} {sum(e['status'] == 'complete' for e in group)}/{len(group)} episodes completed")
    print(f"Results: {out.resolve()}")
    return int(any(e["status"] != "complete" for e in episodes))


if __name__ == "__main__":
    raise SystemExit(main())
