"""Replay complete source timelines, or run one closed loop per continuous ego track."""

import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..experiments import ROOT
from ..plugins import require_loadable, resolve_methods
from ..report import digest, machine, source_hash, source_tree_hash, write_json
from .benchmark import classify_fixed
from .checkpoints import Progress, decode_checkpoint, encode_checkpoint, report_hashes, run_session
from .full_report import coverage, export_summary, print_results_preview
from .full_selection import (
    check_frame_bounds, list_egos, needs_timeline, plan_schedule, print_schedule, report_preparation,
)
from .model import SOLVER_SETTINGS
from .problem import Tolerances
from .recordings import (
    Recording,
    apply_recorded,
    file_hash,
    load_catalog,
    prepare,
    select_recordings,
)
from .trial import trial


SCHEMA = """
CREATE TABLE IF NOT EXISTS run_info (
 singleton INTEGER PRIMARY KEY CHECK(singleton=1), id TEXT NOT NULL, signature TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS finished_recordings (
 recording TEXT PRIMARY KEY, blocks INTEGER NOT NULL, coverage TEXT NOT NULL) WITHOUT ROWID;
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
    db, recording, ego, frames, key, methods, horizon, epsilon, budget, algorithm_seed, order_seed,
    progress_report, repeats,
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
        snapshot = decode_checkpoint(key, *progress)
        if snapshot["stop_frame"] != frames.stop or not frames.start < progress[0] < frames.stop:
            raise ValueError(f"saved checkpoint frame differs from the selected track for {key}")
        states = {name: (np.asarray(p), np.asarray(v)) for name, (p, v) in snapshot["states"].items()}
        outcomes = snapshot["outcomes"]
        attempted, executed, errors, costs = (
            Counter(snapshot[k]) for k in ("attempted", "executed", "errors", "costs")
        )
        remaining = range(progress[0], frames.stop)
    committed_attempts = sum(attempted.values())
    next_frame = remaining.start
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
            rational = exact if exact is not None else case.rational()
            row, _, action = trial(
                case,
                rational,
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
                # Each method sees its own state. The offline proof belongs to this input alone.
                classify_fixed([row], case, rational, tol)
                if action is None:
                    failed = row["error_ms"] is not None and row["error_ms"] <= row["deadline_ms"]
                    outcomes[name] = "method_error" if failed else "no_certified_action_at_deadline"
                else:
                    p, v, actual = apply_recorded(case, action)
                    states[name] = (p + ego.xy[frame - ego.start], v)
                    costs[name] += case.executed_stage_cost(p, action)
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
        next_frame = frame + 1
        if (frame - frames.start + 1) % CHECKPOINT_FRAMES == 0 and frame + 1 < frames.stop:
            snapshot = dict(
                stop_frame=frames.stop,
                states={name: (p.tolist(), v.tolist()) for name, (p, v) in states.items()},
                outcomes=outcomes,
                attempted=attempted,
                executed=executed,
                errors=errors,
                costs=costs,
            )
            db.execute(
                "INSERT OR REPLACE INTO progress VALUES (?,?,?,?,?,?,?)",
                (*key, next_frame, encode_checkpoint(key, next_frame, snapshot)),
            )
            db.commit()
            total = sum(attempted.values())
            progress_report.committed(key, next_frame, total - committed_attempts)
            committed_attempts = total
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
    if mode == "replay" and rep == repeats and repeats > 1:
        # Publish cross-repeat evidence in the same transaction as the final completion marker.
        reconcile_replays(db, rid, actor, start)
    db.commit()
    progress_report.committed(key, next_frame, sum(attempted.values()) - committed_attempts)


def reconcile_replays(db, rid, actor, start):
    """A witness or proof for one fixed input applies to every method and timing repeat."""
    db.execute(
        """WITH status AS MATERIALIZED (
           SELECT frame,CASE WHEN max(U IS NOT NULL) THEN 'witnessed_feasible'
           WHEN max(case_status='proved_infeasible') THEN 'proved_infeasible' ELSE 'unresolved' END AS label
           FROM trials WHERE recording=? AND ego=? AND segment=? AND mode='replay' GROUP BY frame)
           UPDATE trials AS t SET case_status=s.label, outcome=CASE WHEN s.label='witnessed_feasible'
           AND t.outcome='reported_infeasible' AND t.error IS NULL
           THEN 'false_infeasible' ELSE t.outcome END FROM status AS s
           WHERE t.recording=? AND t.ego=? AND t.segment=? AND t.mode='replay' AND t.frame=s.frame
           AND t.case_status<>s.label""",
        (rid, actor, start, rid, actor, start),
    )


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


def register_recording(db, record, selected_ego, frame, metric_intervals):
    """Commit the complete participant inventory, then return the requested metric segments."""
    raw = record.row
    segments = [
        segment for segment in record.segments
        if record.metric and (selected_ego is None or segment.name == selected_ego)
        and (frame is None or segment.start <= frame < segment.last)
    ]
    selected_intervals = sum(s.last - s.start for s in segments) if frame is None else len(segments)
    if not record.metric:
        status = "missing_metric_calibration"
    elif not metric_intervals:
        status = "no_metric_intervals"
    elif not selected_intervals:
        status = "no_matching_decisions"
    else:
        status = "metric"
    with db:
        db.execute(
            "INSERT OR REPLACE INTO recordings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (raw["id"], raw["source"], raw["family"], raw["group"], "m" if record.metric else "pixel",
             raw["tracks"], raw["observations"], raw["first"], raw["last"], raw["intervals"], status,
             metric_intervals, selected_intervals),
        )
        for name, count in zip(record.ids, record.observation_counts, strict=True):
            spans = record.by_actor[name]
            valid = sum(len(s.xy) for s in spans)
            if count == 0:
                reason = "no_observations"
            elif not spans:
                reason = "no_unambiguous_position"
            else:
                reason = "metric" if record.metric else "missing_metric_calibration"
            db.execute(
                "INSERT OR REPLACE INTO participants VALUES (?,?,?,?,?,?,?)",
                (raw["id"], name, int(count), valid, len(spans), valid - len(spans), reason),
            )
    return segments


def run(config, recipe, out, listing, options, thread_vars):

    cat = load_catalog(config.suite)
    rows = select_recordings(cat, config)
    if config.encounters:
        raise ValueError("a complete recording can contain many encounters; use --source/--family/--scenario")
    count = options.get("count", False)
    egos = options.get("list_egos", False)
    resume = options.get("resume", False)
    audit = options.get("audit", False)
    originals = options.get("originals", False)
    source_operation = options.get("prepare", False) or audit or originals
    ego, frame = options.get("ego"), options.get("frame")
    if resume and (listing or egos or count or source_operation):
        raise ValueError("--resume continues a run. Use the original run options and --out without a listing, --count or --prepare/--audit.")
    if (egos or listing) and (count or source_operation):
        raise ValueError("Choose a listing, --count or --prepare/--audit in separate commands.")
    if count and source_operation:
        raise ValueError("Choose --count to plan a run or --prepare/--audit to verify its source files.")
    if frame is not None and config.mode != "replay" and not egos:
        raise ValueError("--frame selects a native replay decision; use --mode replay")
    if source_operation and (frame is not None or ego is not None):
        raise ValueError("--prepare/--audit selects whole recordings. Use --scenario, --family or --source.")
    if listing:
        for r in rows:
            print(f"{r['id']}  {r['tracks']} participants  observation frames {r['first']}..{r['last']}  {r['units']}")
        return 0
    directory = Path(
        options.get("corpus_dir") or os.getenv("MPCBENCH_CORPUS_DIR") or ROOT / "results" / cat["release"]
    )
    if resume:
        if out is None:
            raise ValueError("--resume needs the existing --out directory")
        if not (out / "manifest.json").is_file() or not (out / "results.sqlite3").is_file():
            raise ValueError(f"--resume needs a full-navigation manifest.json and results.sqlite3 in {out}")
    elif out is not None and not count and not egos:
        if out.exists():
            hint = "Use a new --out directory." if source_operation else "Use a new --out or repeat the original run with --resume."
            raise ValueError(f"Output directory already exists: {out}. {hint}")
        if out.resolve() in (directory.resolve(), *directory.resolve().parents):
            raise ValueError(f"--out {out} would contain the corpus cache. Use a separate result directory.")

    maps = calibrations(options.get("calibrations"), cat["recordings"])
    check_frame_bounds(rows, maps, frame)
    if egos:
        prepare(cat, rows, directory)
        list_egos(rows, maps, directory, ego, frame)
        return 0
    if source_operation:
        prepare(cat, rows, directory, originals)
        report_preparation(cat, config.suite, rows, maps, directory, out, audit=audit, originals=originals)
        return 0
    # A caller may put the run or its corpus cache inside a method package.
    # Both are benchmark artifacts; the release packs have their own digest in the catalogue.
    excluded = {(directory / pack["name"]).resolve() for pack in cat["packs"]}
    if "originals" in cat:
        excluded.add((directory / cat["originals"]["name"]).resolve())
    if out is not None:
        excluded.add(out.resolve())
    methods, plugins = resolve_methods(config, excluded=excluded)
    require_loadable(plugins)
    if resume:
        # run_session checks the original schedule against the manifest and SQLite identity.
        saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid navigation manifest in {out}")
        schedule = saved.get("schedule", {})
    else:
        needed = [r for r in rows if needs_timeline(r, maps, ego, frame)] if count else rows
        if needed:
            prepare(cat, needed, directory)
        families, schedule = plan_schedule(rows, maps, directory, ego, frame, config, methods)
        if count:
            print_schedule(families, schedule, methods, config.repeat)
            return 0
    inspected = {}
    horizon = config.horizon or 32
    epsilon = Fraction(str(config.epsilon))
    order_seed = config.seed if config.order_seed is None else config.order_seed
    modes = ["replay", "closed-loop"] if config.mode == "both" else [config.mode]
    now = datetime.now(timezone.utc)
    out = out or ROOT / "results" / now.strftime("%Y%m%dT%H%M%S%fZ")
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    spec = dict(
        task="navigation",
        format_version=2,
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
        schedule=schedule,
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
    with run_session(out, spec, resume, SCHEMA, options.get("_argv")) as (db, manifest, cached):
        if cached:
            print(f"Verified completed run. Results: {out.resolve()}")
            print_results_preview(out)
            return int(bool(manifest["method_errors"]))
        progress_report = Progress(out, manifest["attempts"], schedule)
        if not resume:
            coverage(rows, maps, out / "coverage.csv")
        finished = {rid: json.loads(data) for rid, data in db.execute(
            "SELECT recording,coverage FROM finished_recordings"
        )}
        ordered = list(rows)
        random.Random(order_seed).shuffle(ordered)
        unfinished = [row for row in ordered if row["id"] not in finished]
        if resume and unfinished:
            prepare(cat, unfinished, directory)
        inspected.update(finished)
        for raw in unfinished:
            record = Recording.load(raw, directory, maps.get(raw["id"]))
            inspected[raw["id"]] = record.coverage()
            segments = register_recording(db, record, options.get("ego"), frame,
                                          inspected[raw["id"]]["usable_metric_intervals"])
            for ego in segments:
                frames = range(ego.start, ego.last) if frame is None else range(frame, frame + 1)
                for rep in range(1, config.repeat + 1):
                    for mode in modes:
                        key = (raw["id"], ego.name, ego.start, mode, rep)
                        evaluate_track(db, record, ego, frames, key, methods, horizon, epsilon,
                                       config.deadline_ms, config.seed, order_seed, progress_report,
                                       config.repeat)
            with db:
                db.execute(
                    "INSERT INTO finished_recordings VALUES (?,?,?)",
                    (raw["id"], len(segments) * config.repeat * len(modes),
                     json.dumps(inspected[raw["id"]], allow_nan=False)),
                )
        totals = {mode: (planned, tried) for mode, planned, tried in db.execute(
            "SELECT mode,sum(planned),sum(attempted) FROM episodes GROUP BY mode"
        )}
        replay_planned, replay_tried = totals.get("replay", (0, 0))
        closed_planned, closed_tried = totals.get("closed-loop", (0, 0))
        if (replay_planned != schedule["replay_trials"] or replay_tried != replay_planned
                or closed_planned != schedule["closed_loop_max_trials"] or closed_tried > closed_planned):
            raise ValueError(f"committed episode totals {totals} differ from planned schedule {schedule}")
        export_summary(db, out / "summary.csv", methods, modes)
        coverage(rows, maps, out / "coverage.csv", inspected)
        attempts = replay_tried + closed_tried
        errors = db.execute("SELECT coalesce(sum(errors),0) FROM episodes").fetchone()[0]
        missing = db.execute(
            "SELECT count(*) FROM recordings WHERE status='missing_metric_calibration'"
        ).fetchone()[0]
        manifest.update(
            state="complete", attempts=attempts, method_errors=errors, uncalibrated_recordings=missing,
            replay_attempts=replay_tried, closed_loop_attempts=closed_tried, reports_sha256=report_hashes(out),
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(out / "manifest.json", manifest)
    print(
        f"{attempts} attempted decisions, {errors} method errors, {missing} views without metric calibration. Results: {out.resolve()}"
    )
    print_results_preview(out)
    return int(bool(errors))
