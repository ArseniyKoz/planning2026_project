import csv
import hashlib
import json
import os
import platform
import subprocess
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .baselines import BASELINE
from .experiments import ROOT


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_source_bytes(content):
    return hashlib.sha256(content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def source_hash(path):
    return hash_source_bytes(path.read_bytes())


def source_tree_hash(directory=None):
    directory = ROOT / "mpcbench" if directory is None else directory
    files = sorted(directory.rglob("*.py"), key=lambda p: p.relative_to(directory).as_posix())
    return digest("".join(p.relative_to(directory).as_posix() + ":" + source_hash(p) + "\n" for p in files))


def git_output(*args):
    try:
        p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=5)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def machine():
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Linux" and Path("/proc/cpuinfo").is_file():
        lines = Path("/proc/cpuinfo").read_text(errors="replace").splitlines()
        cpu = next((line.partition(":")[2].strip() for line in lines if line.startswith("model name")), cpu)
    return {"os": platform.platform(), "arch": platform.machine(), "cpu": cpu,
            "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "osqp", "clarabel")}}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_with_baseline(episodes):
    def key(e):
        return e["scenario"], e["mode"], e["repeat"]

    refs = {key(e): e for e in episodes if e["method"] == BASELINE}
    for row in episodes:
        ref = refs[key(row)]
        row.update(paired_speedup=None, cost_delta=None, cost_delta_pct=None,
                   solve_reduction_pct=None, pair_within_limits=None, replay_plan_cost_delta_pct=None)
        if row["status"] != "complete" or ref["status"] != "complete":
            continue
        row["pair_within_limits"] = row["within_limits"] and ref["within_limits"]
        if row["pair_within_limits"] and row["total_controller_ms"] > 0:
            row["paired_speedup"] = ref["total_controller_ms"] / row["total_controller_ms"]
        row["cost_delta"] = row["cost"] - ref["cost"]
        if ref["cost"] != 0:
            row["cost_delta_pct"] = 100 * row["cost_delta"] / abs(ref["cost"])
        ref_calls = ref.get("total_solver_calls", ref["solver_calls"])
        calls = row.get("total_solver_calls", row["solver_calls"])
        if ref_calls and calls is not None:
            row["solve_reduction_pct"] = 100 * (1 - calls / ref_calls)
        if (row["mode"] == "replay" and row["admissible_plans"] == ref["admissible_plans"] == row["steps_expected"]
                and ref["mean_plan_cost"]):
            row["replay_plan_cost_delta_pct"] = 100 * (row["mean_plan_cost"] / ref["mean_plan_cost"] - 1)


def summaries(episodes, latencies):
    groups = defaultdict(list)
    for e in episodes:
        groups[(e["scenario"], e["mode"], e["method"])].append(e)
    result = []
    for key, group in sorted(groups.items()):
        item = dict(zip(("scenario", "mode", "method"), key))
        item["horizon"] = group[0].get("horizon")
        if "source" in group[0]:
            item.update(source=group[0]["source"], family=group[0]["family"])
        item.update(episodes=len(group), complete=sum(r["status"] == "complete" for r in group),
                    within_limits=sum(r["within_limits"] for r in group),
                    paired=sum(r["paired_speedup"] is not None for r in group),
                    pairs_within_limits=sum(r["pair_within_limits"] is True for r in group),
                    deadline_misses=sum(r["deadline_misses"] for r in group),
                    steps_expected=sum(r["steps_expected"] for r in group),
                    violating_steps=sum(r["violating_steps"] for r in group),
                    recovery_steps=sum(r.get("recovery_steps", 0) for r in group))
        item["reference_comparisons"] = sum(r.get("reference_comparisons", 0) for r in group)
        item["max_scaled_reference_error"] = max((r["max_scaled_reference_error"] for r in group
                                                  if r.get("max_scaled_reference_error") is not None), default=None)
        complete_rows = [r for r in group if r["status"] == "complete"]
        qualified_rows = [r for r in complete_rows if r["pair_within_limits"]]
        for field in ("paired_speedup", "cost_delta_pct", "solve_reduction_pct", "replay_plan_cost_delta_pct",
                      "total_controller_ms", "controller_cpu_ms"):
            eligible = qualified_rows if field in ("cost_delta_pct", "solve_reduction_pct") else complete_rows
            values = [r[field] for r in eligible if r[field] is not None]
            item["median_" + field] = float(np.median(values)) if values else None
        for quantile in (50, 95):
            times = latencies.get(key, [])
            item[f"p{quantile}_act_ms"] = float(np.percentile(times, quantile)) if times else None
        result.append(item)
    return result
