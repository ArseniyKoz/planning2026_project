"""Read and export navigation results, independently of the solver and corpus cache."""

import csv
import json
import sqlite3
from array import array
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import median

import numpy as np


EPISODE_COUNTS = (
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
)
CASE_COUNTS = ("witnessed_feasible", "proved_infeasible", "unresolved", "false_infeasible")
WORK_COUNTS = ("common_qps", "common_socps", "verification_qps")
DEADLINE_COUNTS = ("missed_feasible_deadline", "missed_gap_deadline")
SUMMARY_FIELDS = (
    "recording",
    "source",
    "family",
    "group",
    "mode",
    "method",
    *EPISODE_COUNTS,
    "at_gap",
    "certified_by_deadline",
    "p50_total_ms",
    "p95_total_ms",
    "paired_gap_trials",
    "median_paired_gap_speedup",
    "recording_status",
    "feasible_candidates",
    *CASE_COUNTS,
    "timed_feasible_trials",
    "p50_first_feasible_ms",
    "p95_first_feasible_ms",
    "p50_first_gap_ms",
    "p95_first_gap_ms",
    *DEADLINE_COUNTS,
    *WORK_COUNTS,
    "max_exact_pairs",
    "first_error",
)
GROUP_FIELDS = (
    "source",
    "group",
    "mode",
    "method",
    "recordings",
    "recordings_with_attempts",
    "attempts",
    "certified_by_deadline",
    "paired_gap_trials",
    "recordings_with_pairs",
    "median_recording_gap_speedup",
    "mean_recording_gap_success_fraction",
)

EPISODES = """
SELECT recording,mode,method,count(*) AS track_segments,sum(planned) AS planned,sum(attempted) AS attempted,
       sum(executed) AS executed,sum(errors) AS errors,sum(outcome='complete') AS complete_segments,
       sum(outcome='physical_collision') AS collisions,sum(outcome='no_certified_action_at_deadline') AS no_timely_action,
       sum(outcome='safety_margin_breach') AS margin_breaches,sum(outcome='method_error') AS method_error_stops,
       sum(outcome='single_observation') AS single_observation_segments
FROM episodes GROUP BY recording,mode,method
"""

# The primary key already orders each frame's methods together. One sequential
# pass reads all methods in a recording, including steps after a closed-loop peer stopped.
TRIALS = """
SELECT ego,segment,mode,repeat,frame,method,outcome,case_status,U,error,total_ms,first_feasible_ms,first_gap_ms,
       json_extract(data,'$.common_qps') AS common_qps, json_extract(data,'$.common_socps') AS common_socps,
       json_extract(data,'$.verification_qps') AS verification_qps, json_extract(data,'$.max_exact_pairs') AS max_exact_pairs,
       json_extract(data,'$.miss_feasible_deadline') AS missed_feasible_deadline,
       coalesce(json_extract(data,'$.miss_gap_deadline'),
                first_gap_ms IS NULL OR first_gap_ms > json_extract(data,'$.deadline_ms')) AS missed_gap_deadline
FROM trials WHERE recording=? ORDER BY ego,segment,mode,repeat,frame,method
"""


def percentiles(samples):
    if not samples:
        return None, None
    # The per-recording sample buffers are no longer used after this call.
    values = np.frombuffer(samples, dtype=np.float64)
    return tuple(map(float, np.percentile(values, [50, 95], overwrite_input=True)))


class RecordingTotals:
    def __init__(self):
        self.total = array("d")
        self.feasible = array("d")
        self.gap = array("d")
        self.ratios = array("d")
        self.counts = Counter()
        self.max_exact_pairs = 0
        self.first_error = None

    def observe(self, row, reference_ms):
        self.total.append(row["total_ms"])
        self.counts["feasible_candidates"] += row["U"] is not None
        # v1 closed-loop rows did not store a case_status. Their saved U is still a witness.
        label = row["case_status"] or ("witnessed_feasible" if row["U"] is not None else "unresolved")
        self.counts[label] += 1
        for key in (*WORK_COUNTS, *DEADLINE_COUNTS):
            self.counts[key] += row[key] or 0
        self.max_exact_pairs = max(self.max_exact_pairs, row["max_exact_pairs"] or 0)
        if row["error"] is not None:
            if self.first_error is None:
                self.first_error = f"{row['ego']} / frame {row['frame']}: {row['error']}"
            return
        self.counts["false_infeasible"] += row["outcome"] == "false_infeasible"
        if row["first_feasible_ms"] is not None:
            self.feasible.append(row["first_feasible_ms"])
        if row["outcome"] == "certified_gap":
            time = row["first_gap_ms"]
            self.gap.append(time)
            self.counts["certified_by_deadline"] += row["missed_gap_deadline"] == 0
            if reference_ms is not None and reference_ms > 0 and time > 0:
                self.ratios.append(reference_ms / time)

    def fields(self):
        result = {
            k: self.counts[k] for k in ("feasible_candidates", *CASE_COUNTS, *WORK_COUNTS, *DEADLINE_COUNTS)
        }
        result.update(
            timed_feasible_trials=len(self.feasible),
            at_gap=len(self.gap),
            certified_by_deadline=self.counts["certified_by_deadline"],
            paired_gap_trials=len(self.ratios),
            median_paired_gap_speedup=float(np.median(np.frombuffer(self.ratios, dtype=np.float64)))
            if self.ratios
            else None,
            max_exact_pairs=self.max_exact_pairs,
            first_error=self.first_error,
        )
        for field, samples in (
            ("total_ms", self.total),
            ("first_feasible_ms", self.feasible),
            ("first_gap_ms", self.gap),
        ):
            result["p50_" + field], result["p95_" + field] = percentiles(samples)
        return result


def recording_rows(db, methods, modes):
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    episodes = {(r["recording"], r["mode"], r["method"]): dict(r) for r in cursor.execute(EPISODES)}
    recordings = list(cursor.execute("SELECT id,source,family,group_id,status FROM recordings ORDER BY id"))
    for recording in recordings:
        rid = recording["id"]
        totals = defaultdict(RecordingTotals)
        rows = cursor.execute(TRIALS, (rid,))
        for key, block in groupby(rows, key=itemgetter("ego", "segment", "mode", "repeat", "frame")):
            mode = key[2]
            paired = list(block)
            reference_ms = None
            if mode == "replay":
                reference_ms = next(
                    (
                        r["first_gap_ms"]
                        for r in paired
                        if r["method"] == "full-soc"
                        and r["outcome"] == "certified_gap"
                        and r["error"] is None
                    ),
                    None,
                )
            for row in paired:
                totals[mode, row["method"]].observe(row, reference_ms)
        for mode in sorted(modes):
            for method in sorted(methods):
                episode = episodes.get((rid, mode, method), {})
                yield {
                    "recording": rid,
                    "source": recording["source"],
                    "family": recording["family"],
                    "group": recording["group_id"],
                    "recording_status": recording["status"],
                    "mode": mode,
                    "method": method,
                    **{k: episode.get(k, 0) for k in EPISODE_COUNTS},
                    **totals[mode, method].fields(),
                }


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"], row["group"], row["mode"], row["method"]].append(row)
    for (source, group, mode, method), views in sorted(groups.items()):
        eligible = [r for r in views if r["attempted"]]
        paired = [
            r["median_paired_gap_speedup"] for r in views if r["median_paired_gap_speedup"] is not None
        ]
        rates = [r["at_gap"] / r["attempted"] for r in eligible]
        yield dict(
            source=source,
            group=group,
            mode=mode,
            method=method,
            recordings=len(views),
            recordings_with_attempts=len(eligible),
            attempts=sum(r["attempted"] for r in eligible),
            certified_by_deadline=sum(r["certified_by_deadline"] for r in eligible),
            paired_gap_trials=sum(r["paired_gap_trials"] for r in views),
            recordings_with_pairs=len(paired),
            median_recording_gap_speedup=median(paired) if paired else None,
            mean_recording_gap_success_fraction=float(np.mean(rates)) if rates else None,
        )


def write_rows(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def export_summary(db, path, methods, modes):
    # Only small recording summaries are kept across recordings.
    rows = list(recording_rows(db, methods, modes))
    write_rows(path, SUMMARY_FIELDS, rows)
    write_rows(path.with_name("groups.csv"), GROUP_FIELDS, group_rows(rows))


def print_results_preview(out):
    path = out / "summary.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["mode"], row["method"]].append(row)
    single = len({r["recording"] for r in rows}) == 1
    has_gap_times = single and "p95_first_gap_ms" in rows[0]
    has_deadline_count = "certified_by_deadline" in rows[0]
    print(
        "mode         method                 at epsilon / attempted"
        + ("   by deadline" if has_deadline_count else "") + "   paired trials"
        + ("   p95 to epsilon (ms)" if has_gap_times else "")
        + ("   paired speedup" if single else "")
    )
    for (mode, method), values in sorted(grouped.items()):
        hits = sum(int(r["at_gap"]) for r in values)
        attempts = sum(int(r["attempted"]) for r in values)
        pairs = sum(int(r["paired_gap_trials"]) for r in values)
        deadline = ""
        if has_deadline_count:
            timely = sum(int(r["certified_by_deadline"]) for r in values)
            deadline = f" {timely:>12}"
        measurements = ""
        if single:
            row = values[0]
            p95 = f"{float(row['p95_first_gap_ms']):.2f}" if row.get("p95_first_gap_ms") else "-"
            speed = (
                f"{float(row['median_paired_gap_speedup']):.2f}x"
                if row["median_paired_gap_speedup"]
                else "-"
            )
            measurements = (f"   {p95:>19}" if has_gap_times else "") + f"   {speed:>14}"
        print(f"{mode:<12} {method:<21} {hits:>8} / {attempts:<11}{deadline} {pairs:>10}{measurements}")
        if mode == "closed-loop":
            finished = sum(int(r["complete_segments"]) for r in values)
            segments = sum(int(r["track_segments"]) for r in values)
            reasons = []
            for key in (
                "collisions",
                "no_timely_action",
                "margin_breaches",
                "method_error_stops",
                "single_observation_segments",
            ):
                count = sum(int(r.get(key) or 0) for r in values)
                if count:
                    reasons.append(f"{key}={count}")
            print(
                f"  Complete track segments: {finished}/{segments}"
                + (f" ({', '.join(reasons)})" if reasons else "")
            )
        first_error = next((r for r in values if r.get("first_error")), None)
        if first_error:
            print(f"  {first_error['recording']} / {first_error['first_error']}")
    print(f"Per-recording report: {path.resolve()}")


def _read_only(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)


def _writer_active(out):
    path = out / "writer.lock"
    if not path.is_file():
        return False
    with closing(_read_only(path)) as lock:
        try:
            lock.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
        except sqlite3.OperationalError as exc:
            if (getattr(exc, "sqlite_errorcode", 0) & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                return True
            raise
    return False


def _committed_counts(db, tables):
    counts = Counter()
    if "episodes" in tables:
        for mode, method, count in db.execute(
            "SELECT mode,method,sum(attempted) FROM episodes GROUP BY mode,method"
        ):
            counts[mode, method] = count
    if "progress" in tables:
        for mode, state in db.execute("SELECT mode,state FROM progress"):
            for name, count in json.loads(state)["attempted"].items():
                counts[mode, name] += count
    return counts


def _print_resume(manifest, out):
    command = manifest.get("resume_command") or f'use the original options with --out "{out}" --resume'
    if manifest.get("resume_cwd"):
        print(f"Working directory: {manifest['resume_cwd']}")
    print(f"Resume: {command}")


def show_status(path):
    """Inspect an existing output without preparing data, loading methods or taking the writer lock."""
    out = Path(path)
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"No manifest.json in {out}. Pass the result directory printed by mpcbench.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("state"), str):
        raise ValueError(f"{manifest_path} is not a benchmark run manifest (missing state)")
    db_path = out / "results.sqlite3"
    print(f"Results: {out.resolve()}")
    if not db_path.is_file():
        if manifest.get("task") == "navigation" and "signature" in manifest:
            raise ValueError("the navigation results.sqlite3 file is missing")
        print(f"State: {manifest['state']}")
        for key in (
            "operation",
            "replay_trials",
            "navigation_episodes",
            "episodes",
            "recordings",
            "observations",
        ):
            value = manifest.get(key)
            if isinstance(value, (int, str)):
                print(f"{key}: {value}")
        for name in ("summary.csv", "navigation-summary.csv", "coverage.csv"):
            if (out / name).is_file():
                print(f"Report: {(out / name).resolve()}")
        return 0

    active = False
    try:
        active = _writer_active(out)
        # Completion is published before the writer releases its lock.
        if not active and manifest["state"] == "running":
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with closing(_read_only(db_path)) as db:
            # A completed checkpoint moves between progress and episodes in one writer transaction.
            db.execute("BEGIN")
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "run_info" in tables or ("run_id" in manifest and not active):
                from .checkpoints import read_run_identity

                if read_run_identity(db) != (manifest.get("run_id"), manifest.get("signature")):
                    raise ValueError("the SQLite database and manifest identify different runs")
            counts = _committed_counts(db, tables)
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, "sqlite_errorcode", 0)
        if active and (code & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            print("State: running (writer active)")
            print("Committed counters are temporarily unavailable during a write. Retry --status shortly.")
            return 0
        if code == getattr(sqlite3, "SQLITE_READONLY_ROLLBACK", 776):
            if active:
                print("State: running (writer recovering SQLite)")
            else:
                print("State: interrupted (SQLite recovery pending)")
                print("Committed counters will be readable after recovery.")
                _print_resume(manifest, out)
            return 0
        raise ValueError(f"could not read navigation status in {out}: {exc}") from exc

    state = manifest["state"]
    if active and state != "running":
        state = "running (checking or finalizing saved results)"
    elif state == "running" and not active:
        state = "interrupted (writer inactive)"
    print(f"State: {state}")
    print(f"Committed method calls: {sum(counts.values())}")
    if state == "complete":
        print(f"Method errors: {manifest.get('method_errors', 0)}")
        if manifest.get("uncalibrated_recordings"):
            print(f"Recordings without metric calibration: {manifest['uncalibrated_recordings']}")
    schedule = manifest.get("schedule", {})
    if "replay" in manifest.get("modes", ()) and "replay_trials" in schedule:
        print(f"Planned replay calls: {schedule['replay_trials']}")
    if "closed-loop" in manifest.get("modes", ()) and "closed_loop_max_trials" in schedule:
        print(f"Closed-loop call upper bound: {schedule['closed_loop_max_trials']}")
    if state == "complete" and (out / "summary.csv").is_file():
        print_results_preview(out)
    else:
        for (mode, method), n in sorted(counts.items()):
            print(f"{mode:<12} {method:<21} {n} committed")
        if state.startswith("interrupted") or state == "failed":
            _print_resume(manifest, out)
        if manifest.get("last_error") and not active:
            print(f"Last error: {manifest['last_error']}")
    return 0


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

    def entries():
        for r in rows:
            status = "available" if r["units"] == "m" else "missing"
            if "shared_homography" in r:
                status = "verified_same_view"
            if r["id"] in maps:
                status = "supplied"
            yield {
                **{k: r.get(k) for k in fields},
                "calibration_status": status,
                **((inspected or {}).get(r["id"], {})),
            }

    write_rows(path, (*fields, "calibration_status", *metrics), entries())
