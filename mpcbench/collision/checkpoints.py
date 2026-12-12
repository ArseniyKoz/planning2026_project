"""Durable identities, checkpoints and accounting for full navigation runs."""

import hashlib
import json
import math
import os
import shlex
import sqlite3
import sys
import time
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone

from ..report import digest, git_output, write_json


KEY = "recording=? AND ego=? AND segment=? AND mode=? AND repeat=?"
REPORTS = ("summary.csv", "groups.csv", "coverage.csv")


def _signature(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def encode_checkpoint(key, next_frame, snapshot):
    checksum = _signature([key, next_frame, snapshot])
    return json.dumps(dict(snapshot, checksum=checksum), separators=(",", ":"), allow_nan=False)


def decode_checkpoint(key, next_frame, data):
    state = json.loads(data)
    checksum = state.pop("checksum", None) if isinstance(state, dict) else None
    if checksum is None or checksum != _signature([key, next_frame, state]):
        raise ValueError(f"checkpoint state differs from its committed checksum for {key}")
    return state


def read_run_identity(db):
    """Return the SQLite run ID and input signature, or None for a legacy database."""
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='run_info'").fetchone():
        return None
    return db.execute("SELECT id,signature FROM run_info WHERE singleton=1").fetchone()


def _valid_counts(mode, outcome, planned, attempted, executed, errors):
    if not (0 <= errors <= attempted <= planned and 0 <= executed <= attempted):
        return False
    if outcome == "single_observation":
        return planned == 0
    if outcome == "complete":
        return planned > 0 and attempted == planned and executed == (0 if mode == "replay" else attempted)
    if mode != "closed-loop" or attempted == 0:
        return False
    if outcome in ("physical_collision", "safety_margin_breach"):
        return executed == attempted
    return outcome in ("method_error", "no_certified_action_at_deadline") and executed == attempted - 1


def _check_trials(db, key, first_frame, expected):
    """Read each block through its primary-key prefix. Distinct integer frames must fill a prefix."""
    actual = {
        name: (n, errors, first, last)
        for name, n, errors, first, last in db.execute(
            f"SELECT method,count(*),count(error),min(frame),max(frame) FROM trials WHERE {KEY} GROUP BY method",
            key,
        )
    }
    for name, (attempted, errors) in expected.items():
        summary = (attempted, errors, first_frame, first_frame + attempted - 1) if attempted else None
        if actual.pop(name, None) != summary:
            raise ValueError(f"trials disagree with committed frames or error counts for {key}, method {name}")
    if actual:
        raise ValueError(f"unexpected methods in committed trials for {key}")
    return sum(attempted for attempted, _ in expected.values())


def _completed_counts(db, key, methods):
    expected, plans = {}, set()
    for name, outcome, planned, tried, moves, errors in db.execute(
        f"SELECT method,outcome,planned,attempted,executed,errors FROM episodes WHERE {KEY}", key
    ):
        if not _valid_counts(key[3], outcome, planned, tried, moves, errors):
            raise ValueError(f"inconsistent completed episode for {key}, method {name}")
        plans.add(planned)
        expected[name] = (tried, errors)
    if expected.keys() != methods or len(plans) != 1:
        raise ValueError(f"incomplete paired episodes or differing schedules for {key}")
    return expected


def _partial_counts(db, key, methods, first, next_frame, data):
    if db.execute(f"SELECT 1 FROM completed WHERE {KEY}", key).fetchone():
        raise ValueError(f"block is both complete and in progress for {key}")
    state = decode_checkpoint(key, next_frame, data)
    covered = next_frame - first
    if covered <= 0 or next_frame >= state["stop_frame"] or state["outcomes"].keys() != methods:
        raise ValueError(f"invalid checkpoint frame or method set for {key}")
    expected = {}
    for name in methods:
        tried, moves, errors = (state[field].get(name, 0) for field in ("attempted", "executed", "errors"))
        if not _valid_counts(key[3], state["outcomes"][name], covered, tried, moves, errors):
            raise ValueError(f"inconsistent checkpoint counters for {key}, method {name}")
        if (name in state["states"]) != bool(moves):
            raise ValueError(f"missing or unexpected controller state for {key}, method {name}")
        if moves:
            vectors = state["states"][name]
            if len(vectors) != 2 or not all(len(v) == 2 and all(map(math.isfinite, v)) for v in vectors):
                raise ValueError(f"invalid controller state for {key}, method {name}")
        expected[name] = (tried, errors)
    return expected


def validate_blocks(db, spec):
    """Verify all saved prefixes once before using any completion marker."""
    methods = set(spec["methods"])
    selected_recordings = set(spec["recordings"])
    recordings = set()
    for rid, tracks, observations, participants, samples in db.execute(
        """SELECT r.id,r.tracks,r.observations,count(p.ego),coalesce(sum(p.observations),0)
           FROM recordings r LEFT JOIN participants p ON p.recording=r.id GROUP BY r.id"""
    ):
        if rid not in selected_recordings or (tracks, observations) != (participants, samples):
            raise ValueError(f"saved participant inventory disagrees with recording {rid}")
        recordings.add(rid)
    selected_frame = spec["frame"]
    completed, attempts = Counter(), 0
    last_message = time.monotonic()
    for table in ("completed", "progress"):
        columns = ",next_frame,state" if table == "progress" else ""
        blocks = db.execute(f"SELECT recording,ego,segment,mode,repeat{columns} FROM {table}")
        for row in blocks:
            key = row[:5]
            rid, actor, start, mode, repeat = key
            if (rid not in recordings or mode not in spec["modes"] or not 1 <= repeat <= spec["repeat"]
                    or spec["ego"] is not None and actor != spec["ego"]):
                raise ValueError(f"unexpected saved block {key}")
            first = start if selected_frame is None else selected_frame
            if table == "completed":
                completed[rid] += 1
                expected = _completed_counts(db, key, methods)
            else:
                expected = _partial_counts(db, key, methods, first, row[5], row[6])
            attempts += _check_trials(db, key, first, expected)
            now = time.monotonic()
            if now - last_message >= 30:
                print(f"Resume verification: {attempts:,} saved attempts checked", file=sys.stderr, flush=True)
                last_message = now
    # These use SQLite's bare count(*) fast path. Extra rows with no marker cannot pass.
    if attempts != db.execute("SELECT count(*) FROM trials").fetchone()[0]:
        raise ValueError("the database contains trials without a committed block")
    if sum(completed.values()) * len(methods) != db.execute("SELECT count(*) FROM episodes").fetchone()[0]:
        raise ValueError("the database contains episodes without a completed block")
    for rid, blocks in db.execute("SELECT recording,blocks FROM finished_recordings"):
        if rid not in recordings or blocks != completed[rid]:
            raise ValueError(f"completed recording {rid} disagrees with its saved track blocks")


def committed_totals(db):
    attempts, errors = db.execute(
        "SELECT coalesce(sum(attempted),0),coalesce(sum(errors),0) FROM episodes"
    ).fetchone()
    for (data,) in db.execute("SELECT state FROM progress"):
        state = json.loads(data)
        attempts += sum(state["attempted"].values())
        errors += sum(state["errors"].values())
    return attempts, errors


def report_hashes(out):
    hashes = {}
    for name in REPORTS:
        path = out / name
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def resume_command(out, argv):
    if argv is None:
        return f'Repeat the original command with --resume --out "{out.resolve()}"'
    clean = []
    args = iter(argv)
    for arg in args:
        if arg == "--out":
            next(args)
        elif arg != "--resume" and not arg.startswith("--out="):
            clean.append(arg)
    command = [sys.executable, "-m", "mpcbench", *clean, "--out", str(out.resolve()), "--resume"]
    if os.name == "nt":
        # PowerShell accepts single-quoted arguments and uses & to invoke a quoted path.
        return "& " + " ".join("'" + part.replace("'", "''") + "'" for part in command)
    return shlex.join(command)


@contextmanager
def run_session(out, spec, resume, schema, argv):
    path = out / "manifest.json"
    signature = _signature(spec)
    command = resume_command(out, argv)
    with closing(sqlite3.connect(out / "writer.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(f"cannot obtain exclusive run lock in {out}: {exc}") from exc
        database = out / "results.sqlite3"
        target = database.resolve().as_uri() + "?mode=rw" if resume else database
        with closing(sqlite3.connect(target, uri=resume)) as db:
            if resume:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if manifest.get("format_version") == 1:
                    revision = manifest.get("git_revision") or "the original revision"
                    raise ValueError(f"legacy results are readable; resume with {revision} or start a new output directory")
                if (manifest.get("signature") != signature
                        or _signature({key: manifest.get(key) for key in spec}) != signature):
                    raise ValueError("resume inputs, code, plugins, parameters or machine differ")
                try:
                    if read_run_identity(db) != (manifest["run_id"], signature):
                        raise ValueError("manifest and results.sqlite3 belong to different runs")
                    validate_blocks(db, spec)
                except KeyboardInterrupt:
                    print(f"Resume verification interrupted. Results: {out.resolve()}\nResume with {command}",
                          file=sys.stderr, flush=True)
                    raise
                except (KeyError, TypeError, sqlite3.DatabaseError) as exc:
                    raise ValueError(f"invalid saved run in {out}: {exc}") from exc
            else:
                tracked = git_output("status", "--porcelain")
                manifest = dict(spec, run_id=uuid.uuid4().hex, signature=signature,
                                started_utc=datetime.now(timezone.utc).isoformat(),
                                git_revision=git_output("rev-parse", "HEAD"),
                                git_dirty=None if tracked is None else bool(tracked))
                db.executescript(schema)
                with db:
                    db.execute("INSERT INTO run_info VALUES (1,?,?)", (manifest["run_id"], signature))
            attempts, errors = committed_totals(db)
            cached = (
                manifest.get("state") == "complete" and manifest.get("reports_sha256") is not None
                and (manifest.get("attempts"), manifest.get("method_errors")) == (attempts, errors)
                and db.execute("SELECT count(*) FROM finished_recordings").fetchone()[0] == len(spec["recordings"])
                and not db.execute("SELECT 1 FROM progress LIMIT 1").fetchone()
                and manifest["reports_sha256"] == report_hashes(out)
            )
            if not cached:
                manifest.update(state="running", resume_command=command, resume_cwd=os.getcwd(),
                                attempts=attempts, method_errors=errors)
                for field in ("last_error", "finished_utc", "reports_sha256"):
                    manifest.pop(field, None)
                write_json(path, manifest)
            try:
                yield db, manifest, cached
            except (KeyboardInterrupt, Exception) as exc:
                db.rollback()
                state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                if not cached:
                    manifest.update(state=state, last_error=f"{type(exc).__name__}: {exc}".rstrip(": "))
                    try:
                        manifest["attempts"], manifest["method_errors"] = committed_totals(db)
                        write_json(path, manifest)
                    except (OSError, sqlite3.DatabaseError) as save_error:
                        print(f"Could not save final progress in {out}: {save_error}", file=sys.stderr)
                print(f"Run {state}. Results: {out.resolve()}\nResume from {os.getcwd()} with\n{command}",
                      file=sys.stderr, flush=True)
                raise


class Progress:
    def __init__(self, out, attempts, schedule):
        self.attempts = attempts
        self.total = schedule["replay_trials"] + schedule["closed_loop_max_trials"]
        self.last = time.monotonic()
        print(f"Results: {out.resolve()} | {self.attempts:,} committed attempts, "
              f"up to {self.total:,} scheduled", file=sys.stderr, flush=True)

    def committed(self, key, next_frame, delta):
        self.attempts += delta
        now = time.monotonic()
        if now - self.last >= 30:
            self.last = now
            rid, ego, _, mode, repeat = key
            print(f"{self.attempts:,} committed attempts of up to {self.total:,} | "
                  f"{rid}, ego {ego}, {mode}, repeat {repeat}, next frame {next_frame}",
                  file=sys.stderr, flush=True)
