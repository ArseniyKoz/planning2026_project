import csv
import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mpcbench.__main__ import main
from mpcbench.collision import full_report
from mpcbench.collision.full_report import export_summary, show_status
from mpcbench.collision.full_run import SCHEMA
from mpcbench.collision.recordings import Recording, load_catalog, verify_pack_inventory
from tests.test_full_navigation import write_suite


class NavigationReportsTests(unittest.TestCase):
    def test_asset_metadata_and_pack_members_are_independently_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            catalog = load_catalog(write_suite(root))
            row = catalog["recordings"][0]
            for key, wrong in (
                ("tracks", 99),
                ("observations", 999),
                ("first", -204),
                ("last", 309),
                ("observed_tracks", 5),
                ("isolated_points", 0),
                ("duplicate_observations", 2),
            ):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "catalogue " + key):
                    Recording.load(dict(row, **{key: wrong}), root)
            with zipfile.ZipFile(root / "unit.zip", "a") as archive:
                archive.writestr("unlisted.npz", b"unlisted")
            with self.assertRaisesRegex(ValueError, "archive members"):
                verify_pack_inventory(catalog, [row], root)

    def test_summary_matches_frames_and_exposes_time_to_certificate_and_work(self):
        with tempfile.TemporaryDirectory() as temp, closing(sqlite3.connect(":memory:")) as db:
            root = Path(temp)
            db.executescript(SCHEMA)
            for rid, state in (("view", "metric"), ("raw", "missing_metric_calibration")):
                db.execute(
                    "INSERT INTO recordings (id,source,family,group_id,status) VALUES (?,?,?,?,?)",
                    (rid, "acme", "lab", "lab", state),
                )

            def insert(method, mode, frame, total, feasible, gap, outcome, error=None):
                stats = dict(
                    common_qps=2,
                    common_socps=1,
                    verification_qps=3,
                    max_exact_pairs=7,
                    miss_feasible_deadline=feasible is None,
                    miss_gap_deadline=gap is None or gap > 6.,
                    deadline_ms=6.,
                )
                sql = """INSERT INTO trials (recording,ego,segment,frame,mode,method,repeat,horizon,
                         neighbors,pairs,outcome,case_status,U,first_feasible_ms,first_gap_ms,total_ms,error,data)
                         VALUES ('view','robot',0,?,?,?,1,1,1,1,?,?,?,?,?,?,?,?)"""
                db.execute(
                    sql,
                    (
                        frame,
                        mode,
                        method,
                        outcome,
                        None if mode == "closed-loop" else "witnessed_feasible",
                        2.0 if feasible else None,
                        feasible,
                        gap,
                        total,
                        error,
                        json.dumps(stats),
                    ),
                )

            methods = ("full-soc", "candidate")
            for method in methods:
                db.execute(
                    "INSERT INTO episodes VALUES ('view','robot',0,'replay',1,?,'complete',4,4,0,NULL,?)",
                    (method, int(method == "candidate")),
                )
            for f, elapsed in enumerate((10.0, 6.0, 6.0, 4.0)):
                insert("full-soc", "replay", f, elapsed + 1, 1.0, elapsed, "certified_gap")
            insert("candidate", "replay", 0, 5.0, 1.0, 2.0, "certified_gap")
            insert("candidate", "replay", 1, 20.0, 2.0, 4.0, "error", "RuntimeError: late failure")
            insert("candidate", "replay", 2, 3.0, None, None, "rejected")
            insert("candidate", "replay", 3, 8.0, 3.0, None, "feasible_only")
            # The candidate survived one step beyond the baseline in closed loop.
            for method, steps in (("full-soc", 1), ("candidate", 2)):
                db.execute(
                    "INSERT INTO episodes VALUES ('view','robot',0,'closed-loop',1,?,'complete',?,?,?,0.,0)",
                    (method, steps, steps, steps),
                )
                for f in range(steps):
                    insert(method, "closed-loop", f, 10.0 + f, 1.0, 2.0, "certified_gap")
            export_summary(db, root / "summary.csv", methods, ("replay", "closed-loop"))
            with (root / "summary.csv").open(newline="", encoding="utf-8") as file:
                by_key = {(r["recording"], r["mode"], r["method"]): r for r in csv.DictReader(file)}
            candidate = by_key["view", "replay", "candidate"]
            self.assertEqual(
                (candidate["at_gap"], candidate["errors"], candidate["feasible_candidates"]),
                ("1", "1", "3"),
            )
            self.assertEqual(
                (candidate["timed_feasible_trials"], candidate["paired_gap_trials"]), ("2", "1")
            )
            self.assertEqual(float(candidate["median_paired_gap_speedup"]), 5.0)
            self.assertAlmostEqual(float(candidate["p95_first_feasible_ms"]), 2.9)
            self.assertEqual(float(candidate["p95_first_gap_ms"]), 2.0)
            self.assertEqual(candidate["certified_by_deadline"], "1")
            # The reference reaches epsilon at 10, 6, 6 and 4 ms with a 6 ms deadline.
            self.assertEqual(by_key["view", "replay", "full-soc"]["certified_by_deadline"], "3")
            self.assertEqual(
                (candidate["common_qps"], candidate["verification_qps"], candidate["max_exact_pairs"]),
                ("8", "12", "7"),
            )
            self.assertEqual(
                (candidate["missed_feasible_deadline"], candidate["missed_gap_deadline"]), ("1", "2")
            )
            self.assertIn("robot / frame 1: RuntimeError", candidate["first_error"])
            closed = by_key["view", "closed-loop", "candidate"]
            self.assertEqual((closed["at_gap"], closed["paired_gap_trials"]), ("2", "0"))
            self.assertEqual(closed["witnessed_feasible"], "2")
            self.assertAlmostEqual(float(closed["p50_total_ms"]), 10.5)
            raw = by_key["raw", "replay", "candidate"]
            self.assertEqual(
                (raw["attempted"], raw["p95_first_gap_ms"], raw["recording_status"]),
                ("0", "", "missing_metric_calibration"),
            )

    def test_status_uses_one_snapshot_while_a_checkpoint_is_completed(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            db_path = out / "results.sqlite3"
            (out / "manifest.json").write_text(json.dumps(dict(task="navigation", state="running",
                run_id="run", signature="sig")), encoding="utf-8")
            with closing(sqlite3.connect(out / "writer.lock")) as lock, closing(sqlite3.connect(db_path)) as writer:
                lock.execute("BEGIN EXCLUSIVE")
                writer.execute("PRAGMA journal_mode=WAL")
                writer.executescript(SCHEMA)
                key = ("view", "ego", 0, "replay", 1)
                with writer:
                    writer.execute("INSERT INTO run_info VALUES (1,'run','sig')")
                    writer.execute("INSERT INTO progress VALUES (?,?,?,?,?,?,?)",
                                   (*key, 32, json.dumps({"attempted": {"full-soc": 32}})))
                original_reader = full_report._read_only

                def complete_on_second_read(sql):
                    if sql.startswith("SELECT mode,state FROM progress"):
                        with writer:
                            writer.execute("INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                           (*key, "full-soc", "complete", 33, 33, 0, None, 0))
                            writer.execute("DELETE FROM progress")

                def reader(path):
                    db = original_reader(path)
                    db.set_trace_callback(complete_on_second_read)
                    return db

                first, second = io.StringIO(), io.StringIO()
                with patch.object(full_report, "_read_only", reader), redirect_stdout(first):
                    self.assertEqual(main(["--status", str(out)]), 0)
                with redirect_stdout(second):
                    self.assertEqual(main(["--status", str(out)]), 0)
                self.assertIn("State: running", first.getvalue())
                self.assertIn("Committed method calls: 32", first.getvalue())
                self.assertIn("Committed method calls: 33", second.getvalue())

    def test_status_distinguishes_active_writer_from_an_orphan_without_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            # An original-format run is still inspectable.
            manifest = dict(task="navigation", format_version=1, state="running", modes=["replay"])
            (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with closing(sqlite3.connect(out / "results.sqlite3")) as db:
                db.executescript(SCHEMA)
                # The legacy format predates run_info.
                db.execute("DROP TABLE IF EXISTS run_info")
                db.execute(
                    "INSERT INTO progress VALUES ('view','ego',0,'replay',1,32,?)",
                    (json.dumps({"attempted": {"full-soc": 32, "candidate": 32}}),),
                )
                db.commit()
            with closing(sqlite3.connect(out / "writer.lock")) as lock:
                lock.execute("BEGIN EXCLUSIVE")
                text = io.StringIO()
                with redirect_stdout(text):
                    self.assertEqual(show_status(out), 0)
                self.assertIn("State: running", text.getvalue())
                self.assertIn("Committed method calls: 64", text.getvalue())
            before = {
                p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
                for p in out.iterdir()
            }
            text = io.StringIO()
            with redirect_stdout(text):
                show_status(out)
            self.assertIn("interrupted", text.getvalue())
            self.assertIn("--resume", text.getvalue())
            after = {
                p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
                for p in out.iterdir()
            }
            self.assertEqual(before, after)

    def test_status_diagnoses_a_non_benchmark_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            for value in ([], {}):
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    show_status(path.parent)

    def test_status_can_read_a_hot_journal_without_recovering_it(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            path = out / "results.sqlite3"
            command = "original-navigation-command --resume"
            (out / "manifest.json").write_text(
                json.dumps(dict(task="navigation", state="running", resume_command=command)),
                encoding="utf-8",
            )
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE payload (data BLOB)")
                db.executemany("INSERT INTO payload VALUES (zeroblob(4096))", [()] * 100)
                db.commit()
            crash = """import os, sqlite3, sys
db=sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=3')
db.execute('BEGIN IMMEDIATE')
db.execute('UPDATE payload SET data=randomblob(4096)')
os._exit(17)
"""
            self.assertEqual(subprocess.run([sys.executable, "-c", crash, str(path)]).returncode, 17)
            journal = out / "results.sqlite3-journal"
            self.assertTrue(journal.is_file())
            text = io.StringIO()
            with redirect_stdout(text):
                self.assertEqual(show_status(out), 0)
            self.assertIn("recovery pending", text.getvalue())
            self.assertIn(command, text.getvalue())
            self.assertTrue(journal.is_file())
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM payload WHERE data=zeroblob(4096)").fetchone()[0], 100
                )

    def test_status_sees_writer_during_resume_verification_and_write(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "manifest.json").write_text(
                json.dumps(dict(task="navigation", state="interrupted")), encoding="utf-8"
            )
            with (
                closing(sqlite3.connect(out / "writer.lock")) as lock,
                closing(sqlite3.connect(out / "results.sqlite3")) as db,
            ):
                db.executescript("CREATE TABLE episodes(mode TEXT, method TEXT, attempted INTEGER);")
                lock.execute("BEGIN EXCLUSIVE")
                for writing in (False, True):
                    if writing:
                        db.execute("BEGIN EXCLUSIVE")
                    text = io.StringIO()
                    with redirect_stdout(text):
                        self.assertEqual(show_status(out), 0)
                    self.assertIn("State: running", text.getvalue())
                    self.assertNotIn("Resume:", text.getvalue())
                    if writing:
                        self.assertIn("temporarily unavailable", text.getvalue())
