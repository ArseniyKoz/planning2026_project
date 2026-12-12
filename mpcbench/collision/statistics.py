"""Paired collision results. The resampling unit is a source world/recording."""

from collections import defaultdict
from statistics import NormalDist, median

import numpy as np


def interval(values, strata, statistic):
    """Stratified percentile bootstrap, retaining the observed family mix."""
    if len(values) < 2 or min(values) == max(values):
        return None, None
    rng = np.random.default_rng(20261212)
    buckets = defaultdict(list)
    for v, label in zip(values, strata, strict=True):
        buckets[label].append(v)
    if any(len(v) < 2 for v in buckets.values()):
        return None, None
    blocks = [rng.choice(v, size=(2000, len(v)), replace=True) for _, v in sorted(buckets.items())]
    estimates = statistic(np.concatenate(blocks, axis=1), axis=1)
    return tuple(map(float, np.percentile(estimates, [2.5, 97.5])))


def rate_interval(values, strata):
    """Weighted stratum Wilson limits, Bonferroni-adjusted across the observed strata."""
    groups = defaultdict(list)
    for v, label in zip(values, strata, strict=True):
        groups[label].append(v)
    z = NormalDist().inv_cdf(1 - .025 / len(groups))
    low, high = 0., 0.
    for v in groups.values():
        n, p = len(v), float(np.mean(v))
        denom = 1 + z*z/n
        center = (p + z*z/(2*n)) / denom
        radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
        low += n * max(0., center-radius)
        high += n * min(1., center+radius)
    return low / len(values), high / len(values)


def summarize(trials):
    refs = {(r["scenario"], r["repeat"]): r for r in trials if r["method"] == "full-soc"}
    groups = defaultdict(list)
    for r in trials:
        ref = refs[r["scenario"], r["repeat"]]
        r["paired_gap_speedup"] = None
        if (not r["error"] and not ref["error"] and r["first_gap_ms"] is not None
                and ref["first_gap_ms"] is not None and r["first_gap_ms"] > 0):
            r["paired_gap_speedup"] = ref["first_gap_ms"] / r["first_gap_ms"]
        views = (("all", "*", "*", "*"), ("source", r["source"], "*", "*"),
                 ("family", r["source"], r["family"], "*"),
                 ("encounter", "*", "*", r["interaction"]), ("exposure", "*", "*", r["exposure"]))
        for view in views:
            groups[*view, r["method"]].append(r)
    out = []
    for (scope, source, family, regime, method), rows in sorted(groups.items()):
        by_scene = defaultdict(list)
        for r in rows:
            by_scene[r["group"]].append(r)
        success, difference, strata, speeds, paired_strata = [], [], [], [], []
        for _, runs in sorted(by_scene.items()):
            label = (runs[0]["source"], runs[0]["family"])
            ok = [r["outcome"] == "certified_gap" for r in runs]
            ref_ok = [refs[r["scenario"], r["repeat"]]["outcome"] == "certified_gap" for r in runs]
            success.append(int(all(ok)))
            difference.append(int(all(ok)) - int(all(ref_ok)))
            strata.append(label)
            ratios = [r["paired_gap_speedup"] for r in runs if r["paired_gap_speedup"] is not None]
            if ratios:
                speeds.append(median(ratios))
                paired_strata.append(label)
        sl, sh = rate_interval(success, strata)
        dl, dh = interval(difference, strata, np.mean)
        rl, rh = interval(speeds, paired_strata, np.median)
        item = dict(scope=scope, source=source, family=family, regime=regime, method=method, scenes=len(by_scene), trials=len(rows),
                    feasible=sum(r["first_feasible_ms"] is not None for r in rows),
                    at_gap=sum(r["outcome"] == "certified_gap" for r in rows),
                    witnessed_feasible_scenes=len({r["group"] for r in rows if r["case_status"] == "witnessed_feasible"}),
                    proved_infeasible_scenes=len({r["group"] for r in rows if r["case_status"] == "proved_infeasible"}),
                    unresolved_scenes=len({r["group"] for r in rows if r["case_status"] == "unresolved"}),
                    false_infeasible=sum(r["outcome"] == "false_infeasible" for r in rows),
                    between_node_scenes=len({r["group"] for r in rows if r["miss_between_nodes"]}),
                    rejected_between_node_scenes=len({r["group"] for r in rows if r["U"] is None and r["miss_between_nodes"]}),
                    errors=sum(r["error"] is not None for r in rows),
                    missed_feasible_deadline=sum(r["miss_feasible_deadline"] for r in rows),
                    missed_gap_deadline=sum(r["miss_gap_deadline"] for r in rows),
                    reproducible_gap_scenes=sum(success), scene_gap_success_fraction=float(np.mean(success)),
                    success_ci_low=sl, success_ci_high=sh,
                    paired_success_delta=float(np.mean(difference)), delta_ci_low=dl, delta_ci_high=dh,
                    paired_scenes=len(speeds), paired_trials=sum(r["paired_gap_speedup"] is not None for r in rows),
                    median_paired_gap_speedup=median(speeds) if speeds else None, speedup_ci_low=rl, speedup_ci_high=rh)
        for field in ("total_ms", "first_feasible_ms", "first_gap_ms", "checker_ms"):
            times = [r[field] for r in rows if r[field] is not None]
            for q in (50, 95):
                item[f"p{q}_{field}"] = float(np.percentile(times, q)) if times else None
        out.append(item)
    return out


def navigation_summary(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["source"], row["family"], row["method"]].append(row)
    refs = {(r["group"], r["repeat"]): r for r in episodes if r["method"] == "full-soc"}
    summary = []
    for (source, family, method), rows in sorted(groups.items()):
        scenes = defaultdict(list)
        for r in rows:
            scenes[r["group"]].append(r)
        success, diff = [], []
        for _, runs in sorted(scenes.items()):
            ok = int(all(r["outcome"] == "complete" for r in runs))
            ref_ok = int(all(refs[r["group"], r["repeat"]]["outcome"] == "complete" for r in runs))
            success.append(ok)
            diff.append(ok - ref_ok)
        strata = [family] * len(scenes)
        low, high = rate_interval(success, strata)
        dl, dh = interval(diff, strata, np.mean)
        summary.append(dict(source=source, family=family, method=method, scenes=len(scenes), episodes=len(rows),
                            completed=sum(r["outcome"] == "complete" for r in rows),
                            no_timely_action=sum(r["outcome"] == "no_certified_action_at_deadline" for r in rows),
                            collisions=sum(r["outcome"] == "physical_collision" for r in rows),
                            margin_breaches=sum(r["outcome"] == "safety_margin_breach" for r in rows),
                            errors=sum(r["outcome"] == "method_error" for r in rows),
                            scene_completion_fraction=float(np.mean(success)), ci_low=low, ci_high=high,
                            paired_completion_delta=float(np.mean(diff)), delta_ci_low=dl, delta_ci_high=dh))
    return summary
