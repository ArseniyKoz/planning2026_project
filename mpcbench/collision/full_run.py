"""Replay complete source timelines, or run one closed loop per continuous ego track."""

import csv
import json
import os
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..experiments import ROOT
from ..plugins import controllers
from ..report import digest, git_output, machine, source_hash, source_tree_hash, write_json
from .baselines import DEFAULTS, METHODS
from .benchmark import classify_fixed
from .model import SOLVER_SETTINGS
from .problem import Tolerances
from .recordings import (
    Recording,
    apply_recorded,
    file_hash,
    load_catalog,
    prepare,
    select_recordings,
    verify_originals,
)
from .trial import trial


SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
 id TEXT PRIMARY KEY, source TEXT, family TEXT, group_id TEXT, units TEXT, tracks INTEGER,
 observations INTEGER, first_frame INTEGER, last_frame INTEGER, native_intervals INTEGER, status TEXT,
 metric_intervals INTEGER, selected_intervals INTEGER);
CREATE TABLE IF NOT EXISTS trials (
 recording TEXT, ego TEXT, segment INTEGER, frame INTEGER, mode TEXT, method TEXT, repeat INTEGER,
 horizon INTEGER, neighbors INTEGER, pairs INTEGER, outcome TEXT, case_status TEXT,
 U REAL, L REAL, gap REAL, first_feasible_ms REAL, first_gap_ms REAL, total_ms REAL,
 projected_min_m REAL, physical_min_m REAL, actual_min_m REAL, error TEXT, data TEXT,
 PRIMARY KEY(recording, ego, segment, mode, repeat, frame, method)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS episodes (
 recording TEXT, ego TEXT, segment INTEGER, mode TEXT, repeat INTEGER, method TEXT, outcome TEXT,
 planned INTEGER, attempted INTEGER, executed INTEGER, realized_cost REAL, errors INTEGER,
 PRIMARY KEY(recording, ego, segment, mode, repeat, method)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS completed (
 recording TEXT, ego TEXT, segment INTEGER, mode TEXT, repeat INTEGER,
 PRIMARY KEY(recording, ego, segment, mode, repeat)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS progress (
 recording TEXT, ego TEXT, segment INTEGER, mode TEXT, repeat INTEGER, next_frame INTEGER, state TEXT,
 PRIMARY KEY(recording,ego,segment,mode,repeat)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS participants (
 recording TEXT, ego TEXT, observations INTEGER, valid_observations INTEGER, segments INTEGER,
 intervals INTEGER, status TEXT, PRIMARY KEY(recording,ego)) WITHOUT ROWID;
"""

CHECKPOINT_FRAMES = 32


def insert_trial(db, key, frame, name, case, row, actual):
    rid, ego, start, mode, rep = key
    neighbors = {o.name for o in case.obstacles if not o.wall}
    pairs = sum(len(o.normals) for o in case.obstacles)
    fields = (
        "outcome",
        "case_status",
        "U",
        "L",
        "gap",
        "first_feasible_ms",
        "first_gap_ms",
        "total_ms",
        "projected_min_m",
        "physical_min_m",
    )
    values = (
        rid,
        ego,
        start,
        frame,
        mode,
        name,
        rep,
        case.horizon,
        len(neighbors),
        pairs,
        *(row.get(f) for f in fields),
        actual,
        row["error"],
    )
    details = {k: v for k, v in row.items() if k not in fields and k != "error"}
    db.execute(
        "INSERT INTO trials VALUES (" + ",".join("?" for _ in range(len(values) + 1)) + ")",
        (*values, json.dumps(details, separators=(",", ":"), allow_nan=False)),
    )


def evaluate_track(
    db, recording, ego, frames, key, methods, horizon, epsilon, budget, algorithm_seed, order_seed
):
    """Checkpoint paired native frames, including individual closed-loop controller states."""
    rid, actor, start, mode, rep = key
    if db.execute(
        "SELECT 1 FROM completed WHERE recording=? AND ego=? AND segment=? AND mode=? AND repeat=?", key
    ).fetchone():
        return
    states = {}
    tol = Tolerances()
    outcomes = dict.fromkeys(methods, "complete" if frames else "single_observation")
    attempted, executed, errors, costs = Counter(), Counter(), Counter(), Counter()
    identity = digest(json.dumps([rid, actor, start, algorithm_seed]))
    seed = int(identity[:16], 16)
    block_seed = int(digest(json.dumps([rid, actor, start, rep, order_seed]))[:16], 16)
    remaining = frames
    progress = db.execute(
        "SELECT next_frame,state FROM progress WHERE recording=? AND ego=? AND segment=? AND mode=? AND repeat=?",
        key,
    ).fetchone()
    if progress:
        snapshot = json.loads(progress[1])
        states = {name: (np.asarray(p), np.asarray(v)) for name, (p, v) in snapshot["states"].items()}
        outcomes = snapshot["outcomes"]
        attempted, executed, errors, costs = (
            Counter(snapshot[k]) for k in ("attempted", "executed", "errors", "costs")
        )
        remaining = range(progress[0], frames.stop)
    for frame in remaining:
        names = [name for name in methods if outcomes[name] == "complete"]
        if not names:
            break
        random.Random(block_seed + frame).shuffle(names)
        replay_case = recording.case(ego, frame, horizon) if mode == "replay" else None
        exact = replay_case.rational() if replay_case else None
        pending = []
        for name in names:
            case = replay_case or recording.case(ego, frame, horizon, states.get(name))
            row, _, action = trial(
                case,
                exact or case.rational(),
                methods[name],
                tol,
                epsilon,
                budget or 1000 * case.dt,
                (seed + frame) % (1 << 64),
            )
            offset = frame - ego.start
            row["source_step_speed_mps"] = float(
                np.linalg.norm(ego.xy[offset + 1] - ego.xy[offset]) / recording.dt
            )
            actual = None
            attempted[name] += 1
            errors[name] += int(row["error"] is not None)
            if mode == "closed-loop":
                if action is None:
                    failed = row["error_ms"] is not None and row["error_ms"] <= row["deadline_ms"]
                    outcomes[name] = "method_error" if failed else "no_certified_action_at_deadline"
                else:
                    p, v, actual = apply_recorded(case, action)
                    states[name] = (p + ego.xy[frame - ego.start], v)
                    dp = p - case.reference[0]
                    # The online objective is averaged over H. Executed stages have equal weight.
                    costs[name] += float(
                        case.horizon
                        * (case.position_weight * (dp @ dp) + case.accel_weight * (action @ action))
                    )
                    row.update(action=action.tolist(), next_position=states[name][0].tolist())
                    executed[name] += 1
                    if actual is not None and actual < -float(tol.clearance):
                        outcomes[name] = "physical_collision"
                    elif actual is not None and actual < case.margin - float(tol.clearance):
                        outcomes[name] = "safety_margin_breach"
            pending.append((name, case, row, actual))
        if replay_case:
            classify_fixed([item[2] for item in pending], replay_case, exact, tol)
        for name, case, row, actual in pending:
            insert_trial(db, key, frame, name, case, row, actual)
        if (frame - frames.start + 1) % CHECKPOINT_FRAMES == 0 and frame + 1 < frames.stop:
            snapshot = dict(
                states={name: (p.tolist(), v.tolist()) for name, (p, v) in states.items()},
                outcomes=outcomes,
                attempted=attempted,
                executed=executed,
                errors=errors,
                costs=costs,
            )
            db.execute(
                "INSERT OR REPLACE INTO progress VALUES (?,?,?,?,?,?,?)",
                (*key, frame + 1, json.dumps(snapshot, allow_nan=False)),
            )
            db.commit()
    for name in methods:
        cost = costs[name] if mode == "closed-loop" and outcomes[name] == "complete" else None
        db.execute(
            "INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (*key, name, outcomes[name], len(frames), attempted[name], executed[name], cost, errors[name]),
        )
    db.execute("INSERT INTO completed VALUES (?,?,?,?,?)", key)
    db.execute(
        "DELETE FROM progress WHERE recording=? AND ego=? AND segment=? AND mode=? AND repeat=?", key
    )


def reconcile_replays(db, rid, actor, start):
    """A witness or proof for one fixed input applies to every method and timing repeat."""
    db.execute(
        """WITH status AS MATERIALIZED (
           SELECT frame,CASE WHEN max(U IS NOT NULL) THEN 'witnessed_feasible'
           WHEN max(case_status='proved_infeasible') THEN 'proved_infeasible' ELSE 'unresolved' END AS label
           FROM trials WHERE recording=? AND ego=? AND segment=? AND mode='replay' GROUP BY frame)
           UPDATE trials AS t SET case_status=s.label, outcome=CASE WHEN s.label='witnessed_feasible'
           AND t.U IS NULL AND t.error IS NULL AND json_extract(t.data,'$.method_status')='infeasible'
           THEN 'false_infeasible' ELSE t.outcome END FROM status AS s
           WHERE t.recording=? AND t.ego=? AND t.segment=? AND t.mode='replay' AND t.frame=s.frame
           AND t.case_status<>s.label""",
        (rid, actor, start, rid, actor, start),
    )


def export_summary(db, path, methods, modes):
    query = """SELECT e.recording,r.source,r.family,r.group_id,e.mode,e.method,
               count(*),sum(e.planned),sum(e.attempted),sum(e.executed),sum(e.errors),sum(e.outcome='complete'),
               sum(e.outcome='physical_collision'),sum(e.outcome='no_certified_action_at_deadline'),
               sum(e.outcome='safety_margin_breach'),sum(e.outcome='method_error'),sum(e.outcome='single_observation')
               FROM episodes e JOIN recordings r ON e.recording=r.id
               GROUP BY e.recording,e.mode,e.method ORDER BY e.recording,e.mode,e.method"""
    times_query = """SELECT t.total_ms,t.first_gap_ms,t.outcome,b.first_gap_ms,b.outcome,t.case_status,t.U
                    FROM trials t LEFT JOIN trials b ON b.recording=t.recording AND b.ego=t.ego AND b.segment=t.segment
                    AND b.frame=t.frame AND b.mode=t.mode AND b.repeat=t.repeat AND b.method='full-soc'
                    WHERE t.recording=? AND t.mode=? AND t.method=?"""
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "recording",
                "source",
                "family",
                "group",
                "mode",
                "method",
                "track_segments",
                "planned",
                "attempted",
                "executed",
                "errors",
                "complete_segments",
                "collisions",
                "no_timely_action",
                "margin_breaches",
                "method_error_stops",
                "single_observation_segments",
                "at_gap",
                "p50_total_ms",
                "p95_total_ms",
                "paired_gap_trials",
                "median_paired_gap_speedup",
                "recording_status",
                "feasible_candidates",
                "witnessed_feasible",
                "proved_infeasible",
                "unresolved",
                "false_infeasible",
            )
        )
        for item in db.execute(query):
            total, ratios, hits = [], [], 0
            labels = Counter()
            for elapsed, gap, outcome, ref, ref_outcome, label, upper in db.execute(
                times_query, (item[0], item[4], item[5])
            ):
                total.append(elapsed)
                hits += int(outcome == "certified_gap")
                labels[label] += 1
                labels["feasible"] += int(upper is not None)
                labels["false_infeasible"] += int(outcome == "false_infeasible")
                if item[4] == "replay" and outcome == ref_outcome == "certified_gap" and gap and ref:
                    ratios.append(ref / gap)
            qs = np.percentile(total, [50, 95]) if total else (None, None)
            status = db.execute("SELECT status FROM recordings WHERE id=?", (item[0],)).fetchone()[0]
            writer.writerow(
                (
                    *item,
                    hits,
                    *qs,
                    len(ratios),
                    float(np.median(ratios)) if ratios else None,
                    status,
                    *(
                        labels[k]
                        for k in (
                            "feasible",
                            "witnessed_feasible",
                            "proved_infeasible",
                            "unresolved",
                            "false_infeasible",
                        )
                    ),
                )
            )
        for (
            rid,
            source,
            family,
            group,
            status,
        ) in db.execute("""SELECT id,source,family,group_id,status FROM recordings AS r
              WHERE NOT EXISTS (SELECT 1 FROM episodes AS e WHERE e.recording=r.id) ORDER BY id"""):
            for mode in modes:
                for method in methods:
                    writer.writerow(
                        (
                            rid,
                            source,
                            family,
                            group,
                            mode,
                            method,
                            *([0] * 12),
                            None,
                            None,
                            0,
                            None,
                            status,
                            0,
                            0,
                            0,
                            0,
                            0,
                        )
                    )
    temp.replace(path)
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            groups[r["source"], r["group"], r["mode"], r["method"]].append(r)
    group_path = path.with_name("groups.csv")
    temp = group_path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "source",
                "group",
                "mode",
                "method",
                "recordings",
                "recordings_with_attempts",
                "attempts",
                "paired_gap_trials",
                "recordings_with_pairs",
                "median_recording_gap_speedup",
                "mean_recording_gap_success_fraction",
            )
        )
        for key, views in sorted(groups.items()):
            eligible = [r for r in views if int(r["attempted"])]
            paired = [
                float(r["median_paired_gap_speedup"]) for r in views if r["median_paired_gap_speedup"]
            ]
            rates = [int(r["at_gap"]) / int(r["attempted"]) for r in eligible]
            writer.writerow(
                (
                    *key,
                    len(views),
                    len(eligible),
                    sum(int(r["attempted"]) for r in eligible),
                    sum(int(r["paired_gap_trials"]) for r in views),
                    len(paired),
                    float(np.median(paired)) if paired else None,
                    float(np.mean(rates)) if rates else None,
                )
            )
    temp.replace(group_path)


def calibrations(path, rows):
    if path is None:
        return {}
    supplied = json.loads(path.read_text(encoding="utf-8"))
    allowed = {r["id"] for r in rows if r["units"] == "pixel"}
    if not isinstance(supplied, dict) or set(supplied) - allowed:
        raise ValueError("calibration keys must name uncalibrated views in this catalogue")
    result = {k: np.asarray(v, dtype=float) for k, v in supplied.items()}
    if any(
        v.shape != (3, 3) or not np.isfinite(v).all() or np.linalg.matrix_rank(v) != 3
        for v in result.values()
    ):
        raise ValueError("each pixel-to-metre homography must be a finite nonsingular 3x3 matrix")
    return result


def coverage(rows, maps, path, inspected=None):
    fields = (
        "id",
        "source",
        "family",
        "group",
        "split",
        "first",
        "last",
        "dt",
        "tracks",
        "observed_tracks",
        "observations",
        "intervals",
        "isolated_points",
        "duplicate_observations",
        "units",
        "source_path",
        "source_sha256",
        "homography_sha256",
        "mismatched_frame_lists",
        "same_view_as",
        "identical_tracks",
    )
    metrics = (
        "observed_positions",
        "usable_metric_positions",
        "usable_metric_intervals",
        "acme_steps_above_5mps",
        "acme_positions_outside_25m_box",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*fields, "calibration_status", *metrics))
        writer.writeheader()
        for r in rows:
            status = (
                "supplied"
                if r["id"] in maps
                else "verified_same_view"
                if "shared_homography" in r
                else "available"
                if r["units"] == "m"
                else "missing"
            )
            writer.writerow(
                {
                    **{k: r.get(k) for k in fields},
                    "calibration_status": status,
                    **((inspected or {}).get(r["id"], {})),
                }
            )


def run(config, recipe, out, listing, options, thread_vars):
    cat = load_catalog(config.suite)
    rows = select_recordings(cat, config)
    if config.encounters:
        raise ValueError(
            "a complete recording can contain many encounters; use --source/--family/--scenario"
        )
    if listing:
        for r in rows:
            print(f"{r['id']}  {r['tracks']} participants  frames {r['first']}..{r['last']}  {r['units']}")
        return 0
    directory = Path(
        options.get("corpus_dir") or os.getenv("MPCBENCH_CORPUS_DIR") or ROOT / "results" / cat["release"]
    )
    maps = calibrations(options.get("calibrations"), cat["recordings"])
    need_records = bool(options.get("ego") or options.get("frame") is not None or maps)
    if options.get("count"):
        if need_records:
            prepare(cat, rows, directory)
        totals = Counter()
        families = defaultdict(Counter)
        for row in rows:
            metric = row["units"] == "m" or row["id"] in maps
            n = row["intervals"] if metric else 0
            if metric and need_records:
                record = Recording.load(row, directory, maps.get(row["id"]))
                frame = options.get("frame")
                n = sum(
                    (s.last - s.start) if frame is None else int(s.start <= frame < s.last)
                    for s in record.segments
                    if options.get("ego") in (None, s.name)
                )
            values = dict(
                recordings=1, metric=int(metric), native_observations=row["observations"], decisions=n
            )
            families[row["source"], row["family"]].update(values)
            totals.update(values)
        print(
            "source/family                   recordings  metric   observations  replay decisions per method/repeat"
        )
        for name, c in [*(("/".join(k), v) for k, v in sorted(families.items())), ("TOTAL", totals)]:
            print(
                f"{name:30} {c['recordings']:>8} {c['metric']:>7} {c['native_observations']:>14} {c['decisions']:>16}"
            )
        return 0
    prepare(cat, rows, directory, options.get("originals", False))
    inspected = {}
    if options.get("prepare") or options.get("audit") or options.get("originals"):
        verified_originals = None
        if options.get("audit"):
            if options.get("originals"):
                verified_originals = verify_originals(cat, directory)
            for row in rows:
                inspected[row["id"]] = Recording.load(row, directory, maps.get(row["id"])).coverage()
        if out is not None:
            out.mkdir(parents=True, exist_ok=False)
            coverage(rows, maps, out / "coverage.csv", inspected)
            write_json(
                out / "manifest.json",
                dict(
                    state="complete",
                    operation="audit" if options.get("audit") else "prepare",
                    suite_sha256=file_hash(config.suite),
                    verified_original_files=verified_originals,
                    sources=cat["sources"],
                    recordings=len(rows),
                    tracks=sum(r["tracks"] for r in rows),
                    observations=sum(r["observations"] for r in rows),
                    calibrations={k: v.tolist() for k, v in maps.items()},
                ),
            )
        print(
            f"Verified {len(rows)} recordings, {sum(r['tracks'] for r in rows)} participant tracks, "
            f"{sum(r['observations'] for r in rows)} observations. "
            f"Metric calibration available for {sum(r['units'] == 'm' or r['id'] in maps for r in rows)} recordings."
        )
        return 0
    frame = options.get("frame")
    if frame is not None and config.mode != "replay":
        raise ValueError("--frame selects a native replay decision; use --mode replay")
    resume = options.get("resume", False)
    if resume and out is None:
        raise ValueError("--resume needs the existing --out directory")
    methods, plugins = controllers(
        config, builtins=METHODS, baseline="full-soc", defaults=DEFAULTS, hook="solve_collision"
    )
    horizon = config.horizon or 32
    epsilon = Fraction(str(config.epsilon))
    order_seed = config.seed if config.order_seed is None else config.order_seed
    modes = ["replay", "closed-loop"] if config.mode == "both" else [config.mode]
    now = datetime.now(timezone.utc)
    out = out or ROOT / "results" / now.strftime("%Y%m%dT%H%M%S%fZ")
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / "manifest.json").is_file() or not (out / "results.sqlite3").is_file():
        raise ValueError("resume requires a full-navigation run with a manifest and database")
    spec = dict(
        task="navigation",
        format_version=1,
        suite_sha256=file_hash(config.suite),
        source_sha256=source_tree_hash(),
        lock_sha256=source_hash(ROOT / "uv.lock"),
        sources=cat["sources"],
        recordings=[r["id"] for r in rows],
        horizon=horizon,
        modes=modes,
        ego=options.get("ego"),
        frame=frame,
        seed=config.seed,
        order_seed=order_seed,
        repeat=config.repeat,
        methods=list(methods),
        plugins=plugins,
        machine=machine(),
        solver_settings=SOLVER_SETTINGS,
        thread_environment={k: os.environ.get(k) for k in thread_vars},
        epsilon=str(epsilon),
        tolerances={k: str(v) for k, v in vars(Tolerances()).items()},
        deadline_ms=config.deadline_ms,
        calibrations={k: v.tolist() for k, v in maps.items()},
        experiment={"file": recipe.name, "sha256": source_hash(recipe)} if recipe else None,
    )
    signature = digest(json.dumps(spec, sort_keys=True, separators=(",", ":")))
    with (
        closing(sqlite3.connect(out / "writer.lock", timeout=0)) as lock,
        closing(sqlite3.connect(out / "results.sqlite3")) as db,
    ):
        try:
            lock.execute("BEGIN EXCLUSIVE")  # OS releases the lock on exit or a crash
        except sqlite3.OperationalError as exc:
            raise ValueError(f"cannot obtain exclusive run lock in {out}: {exc}") from exc
        manifest_path = out / "manifest.json"
        if resume:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["signature"] != signature:
                raise ValueError("resume inputs, code, plugins, parameters or machine differ")
        else:
            tracked = git_output("status", "--porcelain")
            manifest = dict(
                spec,
                signature=signature,
                started_utc=now.isoformat(),
                git_revision=git_output("rev-parse", "HEAD"),
                git_dirty=None if tracked is None else bool(tracked),
            )
        manifest["state"] = "running"
        write_json(manifest_path, manifest)
        coverage(rows, maps, out / "coverage.csv")
        db.executescript(SCHEMA)
        ordered = list(rows)
        random.Random(order_seed).shuffle(ordered)
        matched_ego = False
        matching_decision = False
        for raw in ordered:
            record = Recording.load(raw, directory, maps.get(raw["id"]))
            inspected[raw["id"]] = record.coverage()
            selected = [a for a in record.ids if not options.get("ego") or a == options["ego"]]
            matched_ego |= bool(selected)
            n_metric = sum(s.last - s.start for s in record.segments) if record.metric else 0
            n_selected = (
                sum(
                    s.last - s.start if frame is None else int(s.start <= frame < s.last)
                    for a in selected
                    for s in record.by_actor[a]
                )
                if record.metric
                else 0
            )
            status = (
                "missing_metric_calibration"
                if not record.metric
                else "no_metric_intervals"
                if not n_metric
                else "no_matching_decisions"
                if not n_selected
                else "metric"
            )
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO recordings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        raw["id"],
                        raw["source"],
                        raw["family"],
                        raw["group"],
                        "m" if record.metric else "pixel",
                        raw["tracks"],
                        raw["observations"],
                        raw["first"],
                        raw["last"],
                        raw["intervals"],
                        status,
                        n_metric,
                        n_selected,
                    ),
                )
                for name, count in zip(record.ids, record.observation_counts, strict=True):
                    spans = record.by_actor[name]
                    valid_count = sum(len(s.xy) for s in spans)
                    reason = (
                        "no_observations"
                        if count == 0
                        else "no_unambiguous_position"
                        if not spans
                        else "missing_metric_calibration"
                        if not record.metric
                        else "metric"
                    )
                    db.execute(
                        "INSERT OR REPLACE INTO participants VALUES (?,?,?,?,?,?,?)",
                        (
                            raw["id"],
                            name,
                            int(count),
                            valid_count,
                            len(spans),
                            valid_count - len(spans),
                            reason,
                        ),
                    )
            if not record.metric:
                continue
            for actor in selected:
                for ego in record.by_actor[actor]:
                    if frame is not None and not ego.start <= frame < ego.last:
                        continue
                    frames = range(ego.start, ego.last) if frame is None else range(frame, frame + 1)
                    matching_decision |= bool(frames)
                    for rep in range(1, config.repeat + 1):
                        for mode in modes:
                            key = (raw["id"], actor, ego.start, mode, rep)
                            with db:
                                evaluate_track(
                                    db,
                                    record,
                                    ego,
                                    frames,
                                    key,
                                    methods,
                                    horizon,
                                    epsilon,
                                    config.deadline_ms,
                                    config.seed,
                                    order_seed,
                                )
                    if "replay" in modes and config.repeat > 1:
                        with db:
                            reconcile_replays(db, raw["id"], actor, ego.start)
        if options.get("ego") and not matched_ego:
            raise ValueError("the requested ego is absent from the selected recordings")
        if frame is not None and not matching_decision:
            raise ValueError("no selected metric ego has a consecutive observation at the requested frame")
        export_summary(db, out / "summary.csv", methods, modes)
        coverage(rows, maps, out / "coverage.csv", inspected)
        attempts, errors = db.execute("SELECT count(*),count(error) FROM trials").fetchone()
        missing = db.execute(
            "SELECT count(*) FROM recordings WHERE status='missing_metric_calibration'"
        ).fetchone()[0]
        manifest.update(
            state="complete", attempts=attempts, method_errors=errors, uncalibrated_recordings=missing
        )
        write_json(manifest_path, manifest)
    print(
        f"{attempts} attempted decisions, {errors} method errors, {missing} views without metric calibration. Results: {out.resolve()}"
    )
    return int(bool(errors))
