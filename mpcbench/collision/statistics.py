"""Paired collision results. The resampling unit is a source world/recording."""

from collections import defaultdict
from math import exp, expm1, log, sqrt
from statistics import NormalDist, median

import numpy as np
from scipy.optimize import brentq
from scipy.special import rel_entr


_BOOTSTRAP_SAMPLES = 2000
_BATCH_ELEMENTS = 128 * 1024


def interval(values, strata, statistic):
    """Percentile bootstrap of paired timings at the observed stratum sizes."""
    # Even the sample range can cover a continuous population median with
    # probability at most 1 - 2**(1-n) for n independent identically distributed draws.
    if len(values) < 6 or min(values) == max(values):
        return None, None
    buckets = defaultdict(list)
    for v, label in zip(values, strata, strict=True):
        buckets[label].append(v)
    if any(len(v) < 2 for v in buckets.values()):
        return None, None
    populations = [np.asarray(buckets[label]) for label in sorted(buckets)]
    # A separate stream per stratum makes the draws independent of batch size.
    seeds = np.random.SeedSequence(20261212).spawn(len(populations))
    streams = [np.random.default_rng(seed) for seed in seeds]
    batch = min(_BOOTSTRAP_SAMPLES, max(1, _BATCH_ELEMENTS // len(values)))
    samples = np.empty((batch, len(values)))
    estimates = np.empty(_BOOTSTRAP_SAMPLES)
    for start in range(0, _BOOTSTRAP_SAMPLES, batch):
        run = estimates[start:start + batch]
        draw = samples[:len(run)]
        offset = 0
        for population, rng in zip(populations, streams, strict=True):
            end = offset + len(population)
            draw[:, offset:end] = rng.choice(population, size=(len(run), len(population)))
            offset = end
        run[:] = statistic(draw, axis=1)
    low, high = map(float, np.percentile(estimates, [2.5, 97.5]))
    return (low, high) if low < high else (None, None)


def rate_interval(values, strata):
    """Weighted stratum Wilson limits, Bonferroni-adjusted across the observed strata."""
    groups = defaultdict(list)
    for v, label in zip(values, strata, strict=True):
        groups[label].append(v)
    if not groups:
        return None, None
    z = NormalDist().inv_cdf(1 - .025 / len(groups))
    low, high = 0., 0.
    for v in groups.values():
        n, p = len(v), sum(v) / len(v)
        denom = 1 + z*z/n
        center = (p + z*z/(2*n)) / denom
        radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
        low += n * max(0., center-radius) if p else 0.
        high += n * min(1., center+radius) if p < 1 else n
    return low / len(values), high / len(values)


def _discordance_rate_bounds(count, total):
    """Invert the Chernoff tails for the mean of independent Bernoulli indicators."""
    # Four one-sided bounds cover both discordance probabilities simultaneously.
    limit = log(4 / .05) / total
    if count == 0:
        return 0., -expm1(-limit)
    if count == total:
        return exp(-limit), 1.
    observed = count / total

    def excess(probability):
        return rel_entr(observed, probability) + rel_entr(1 - observed, 1 - probability) - limit

    return brentq(excess, 0., observed), brentq(excess, observed, 1.)


def paired_difference(differences, self_comparison):
    """One vote per group, giving every source/design stratum its fixed n_h/N weight."""
    wins, losses = differences.count(1), differences.count(-1)
    total = len(differences)
    if self_comparison:
        low = high = 0.
    else:
        win_low, win_high = _discordance_rate_bounds(wins, total)
        loss_low, loss_high = _discordance_rate_bounds(losses, total)
        low, high = win_low - loss_high, win_high - loss_low
    return dict(paired_wins=wins, paired_losses=losses, paired_ties=total - wins - losses,
                delta_ci_low=low, delta_ci_high=high)


def _references(rows):
    """An incomplete paired table cannot establish success on every scheduled repeat."""
    refs = {}
    observed = defaultdict(set)
    for row in rows:
        method, key = row["method"], (row["group"], row["repeat"])
        if key in observed[method]:
            raise ValueError(f"duplicate collision run for {method} at {key}")
        observed[method].add(key)
        if method == "full-soc":
            refs[key] = row
    groups = {g for g, _ in refs}
    repeats = {r for _, r in refs}
    if len(refs) != len(groups) * len(repeats):
        raise ValueError("incomplete full-soc repeat grid")
    for method, keys in observed.items():
        if keys != refs.keys():
            raise ValueError(f"incomplete pairing for {method}: {len(refs.keys() - keys)} missing runs, "
                             f"{len(keys - refs.keys())} missing full-soc counterparts")
    return refs


def summarize(trials):
    refs = _references(trials)
    groups = defaultdict(list)
    for r in trials:
        ref = refs[r["group"], r["repeat"]]
        gap_ms, ref_gap_ms = r["first_gap_ms"], ref["first_gap_ms"]
        r["paired_gap_speedup"] = None
        if (r["outcome"] == ref["outcome"] == "certified_gap"
                and gap_ms is not None and ref_gap_ms is not None and min(gap_ms, ref_gap_ms) > 0):
            r["paired_gap_speedup"] = ref_gap_ms / gap_ms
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
            first = runs[0]
            label = (first["source"], first["family"])
            ok = all(r["outcome"] == "certified_gap" for r in runs)
            ref_ok = all(refs[r["group"], r["repeat"]]["outcome"] == "certified_gap" for r in runs)
            success.append(int(ok))
            difference.append(int(ok) - int(ref_ok))
            strata.append(label)
            ratios = [r["paired_gap_speedup"] for r in runs if r["paired_gap_speedup"] is not None]
            if ratios:
                speeds.append(median(ratios))
                if first["source"] == "navground" and first.get("design_cell") is not None:
                    label = (*label, first["design_cell"])
                paired_strata.append(label)
        sl, sh = rate_interval(success, strata)
        rl, rh = interval(speeds, paired_strata, np.median)
        valid = [r for r in rows if r["error"] is None]
        errors = [r for r in rows if r["error"] is not None]
        item = dict(scope=scope, source=source, family=family, regime=regime, method=method, scenes=len(by_scene), trials=len(rows),
                    feasible=sum(r["first_feasible_ms"] is not None for r in valid),
                    at_gap=sum(r["outcome"] == "certified_gap" for r in rows),
                    certified_by_deadline=sum(r["outcome"] == "certified_gap" and not r["miss_gap_deadline"]
                                              for r in valid),
                    witnessed_feasible_scenes=len({r["group"] for r in rows if r["case_status"] == "witnessed_feasible"}),
                    proved_infeasible_scenes=len({r["group"] for r in rows if r["case_status"] == "proved_infeasible"}),
                    unresolved_scenes=len({r["group"] for r in rows if r["case_status"] == "unresolved"}),
                    false_infeasible=sum(r["outcome"] == "false_infeasible" for r in valid),
                    between_node_scenes=len({r["group"] for r in rows if r["miss_between_nodes"]}),
                    rejected_between_node_scenes=len({r["group"] for r in rows if r["U"] is None and r["miss_between_nodes"]}),
                    errors=len(errors),
                    errors_after_feasible=sum(r["first_feasible_ms"] is not None for r in errors),
                    errors_after_gap=sum(r["first_gap_ms"] is not None for r in errors),
                    missed_feasible_deadline=sum(r["miss_feasible_deadline"] for r in rows),
                    missed_gap_deadline=sum(r["miss_gap_deadline"] for r in rows),
                    reproducible_gap_scenes=sum(success), scene_gap_success_fraction=float(np.mean(success)),
                    success_ci_low=sl, success_ci_high=sh,
                    paired_success_delta=sum(difference) / len(difference),
                    **paired_difference(difference, method == "full-soc"),
                    paired_scenes=len(speeds), paired_trials=sum(r["paired_gap_speedup"] is not None for r in rows),
                    median_paired_gap_speedup=median(speeds) if speeds else None, speedup_ci_low=rl, speedup_ci_high=rh)
        for field, attempts in (("total_ms", rows), ("first_feasible_ms", valid),
                                ("first_gap_ms", valid), ("checker_ms", rows)):
            times = [r[field] for r in attempts if r[field] is not None]
            quantiles = map(float, np.percentile(times, [50, 95])) if times else (None, None)
            item[f"p50_{field}"], item[f"p95_{field}"] = quantiles
        out.append(item)
    return out


def navigation_summary(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["source"], row["family"], row["method"]].append(row)
    refs = _references(episodes)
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
        error_stops = sum(r["outcome"] == "method_error" for r in rows)
        summary.append(dict(source=source, family=family, method=method, scenes=len(scenes), episodes=len(rows),
                            completed=sum(r["outcome"] == "complete" for r in rows),
                            no_timely_action=sum(r["outcome"] == "no_certified_action_at_deadline" for r in rows),
                            collisions=sum(r["outcome"] == "physical_collision" for r in rows),
                            margin_breaches=sum(r["outcome"] == "safety_margin_breach" for r in rows),
                            errors=sum(r.get("method_errors", int(r["outcome"] == "method_error")) for r in rows),
                            method_error_stops=error_stops,
                            scene_completion_fraction=float(np.mean(success)), ci_low=low, ci_high=high,
                            paired_completion_delta=sum(diff) / len(diff),
                            **paired_difference(diff, method == "full-soc")))
    return summary
