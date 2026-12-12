import csv
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mpcbench.__main__ import main
from mpcbench.collision import full_run
from mpcbench.collision.checkpoints import read_run_identity
from test_full_navigation import fixture, write_suite


class NavigationResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Move the singleton obstacles away so both methods execute the whole test track.
        def clear_path(*args):
            row, data = fixture(*args)
            data["xy"][[5, -1], 0] = 15
            return row, data

        with patch("test_full_navigation.fixture", clear_path):
            self.suite = write_suite(self.root)
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def args(self, dest, *extra):
        return ["--suite", str(self.suite), "--corpus-dir", str(self.root), "--scenario", "view",
                "--method", "full-soc", "--horizon", "1", "--out", str(dest), *extra]

    @staticmethod
    def manifest(dest):
        return json.loads((dest / "manifest.json").read_bytes())

    def test_same_configuration_cannot_resume_a_different_run(self):
        first, second = self.root / "first", self.root / "second"
        for dest in (first, second):
            self.assertEqual(main(self.args(dest)), 0)
        left, right = self.manifest(first), self.manifest(second)
        self.assertEqual(left["signature"], right["signature"])
        self.assertNotEqual(left["run_id"], right["run_id"])
        shutil.copyfile(second / "results.sqlite3", first / "results.sqlite3")
        with self.assertRaises(SystemExit) as failure:
            main(self.args(first, "--resume"))
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("different runs", self.stderr.getvalue())
        self.assertEqual(self.manifest(first), left)
        with closing(sqlite3.connect(first / "results.sqlite3")) as db:
            self.assertEqual(read_run_identity(db), (right["run_id"], right["signature"]))

    def test_resume_rejects_changed_method_parameters_and_weights(self):
        package = self.root / "tuned"
        assets = package / "data"
        assets.mkdir(parents=True)
        (package / "__init__.py").write_text(
            "import json\nfrom pathlib import Path\nimport numpy as np\n"
            "data = Path(__file__).parent / 'data'\n"
            "gain = json.loads((data / 'gain.json').read_text()) * len((data / 'weights.bin').read_bytes())\n"
            "def solve_collision(case, emit, rng):\n    emit(np.full((case.horizon, 2), gain))\n",
            encoding="utf-8",
        )
        gain, weights = assets / "gain.json", assets / "weights.bin"
        gain.write_bytes(b"0.0")
        weights.write_bytes(b"\r\n")
        out = package / "run"
        args = self.args(out, "--ego", "ego", "--plugin", str(package), "--method", "tuned")
        solve, calls = full_run.trial, 0

        def interrupt(*args):
            nonlocal calls
            calls += 1
            if calls == 5:
                raise KeyboardInterrupt
            return solve(*args)

        with patch.object(full_run, "CHECKPOINT_FRAMES", 2), patch.object(full_run, "trial", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                main(args)
        before = self.manifest(out)
        self.assertEqual(before["attempts"], 4)
        for path, changed in ((gain, b"0.5"), (weights, b"\n")):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(changed)
                with self.assertRaises(SystemExit):
                    main([*args, "--resume"])
                self.assertIn("plugins", self.stderr.getvalue())
                self.assertEqual(self.manifest(out), before)
                path.write_bytes(original)
        cache = package / "__pycache__"
        cache.mkdir(exist_ok=True)
        (cache / "helper.pyc").write_bytes(b"generated")
        self.assertEqual(main([*args, "--resume"]), 0)
        self.assertEqual(self.manifest(out)["attempts"], 8)

    def test_missing_trial_blocks_a_completed_resume(self):
        dest = self.root / "run"
        args = self.args(dest)
        self.assertEqual(main(args), 0)
        before = self.manifest(dest)
        with closing(sqlite3.connect(dest / "results.sqlite3")) as db, db:
            db.execute("DELETE FROM trials WHERE ego='ego' AND frame=0")
        with self.assertRaises(SystemExit):
            main([*args, "--resume"])
        self.assertIn("trials disagree", self.stderr.getvalue())
        self.assertEqual(self.manifest(dest), before)

    def test_writer_lock_and_legacy_results_are_left_intact(self):
        dest = self.root / "run"
        args = self.args(dest)
        self.assertEqual(main(args), 0)
        path = dest / "manifest.json"
        original = path.read_bytes()
        with closing(sqlite3.connect(dest / "writer.lock")) as writer:
            writer.execute("BEGIN EXCLUSIVE")
            with self.assertRaises(SystemExit):
                main([*args, "--resume"])
        self.assertIn("exclusive run lock", self.stderr.getvalue())
        self.assertEqual(path.read_bytes(), original)
        legacy = {"format_version": 1, "state": "running", "git_revision": "70338db"}
        path.write_text(json.dumps(legacy), encoding="utf-8")
        with self.assertRaises(SystemExit):
            main([*args, "--resume"])
        self.assertIn("resume with 70338db", self.stderr.getvalue())
        self.assertEqual(self.manifest(dest), legacy)

    def test_interrupted_closed_loop_keeps_both_methods_states_and_actions(self):
        dest, reference = self.root / "resumed", self.root / "reference"
        plugin = self.root / "constant.py"
        plugin.write_text("import numpy as np\n\ndef solve_collision(case, emit, rng):\n"
                          "    emit(np.full((case.horizon, 2), 0.1))\n", encoding="utf-8")
        opts = ("--ego", "ego", "--mode", "closed-loop", "--plugin", str(plugin),
                "--method", "constant", "--deadline-ms", "10000")
        args = self.args(dest, *opts)
        solve = full_run.trial
        calls = 0

        def interrupt(*values, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 6:
                raise KeyboardInterrupt
            return solve(*values, **kwargs)

        with patch.object(full_run, "CHECKPOINT_FRAMES", 2), patch.object(full_run, "trial", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                main(args)
        info = self.manifest(dest)
        self.assertEqual((info["state"], info["attempts"]), ("interrupted", 4))
        self.assertIn("--resume", info["resume_command"])
        self.assertIn(str(dest), self.stderr.getvalue())
        with closing(sqlite3.connect(dest / "results.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM trials").fetchone()[0], 4)
            self.assertEqual(db.execute("SELECT count(*) FROM episodes").fetchone()[0], 0)
            state = json.loads(db.execute("SELECT state FROM progress").fetchone()[0])
            self.assertNotEqual(state["states"]["constant"], state["states"]["full-soc"])
        self.assertEqual(main([*args, "--resume"]), 0)
        self.assertEqual(main(self.args(reference, *opts)), 0)
        query = """SELECT method, frame, U, actual_min_m,
                   json_extract(data,'$.action'), json_extract(data,'$.next_position')
                   FROM trials ORDER BY method, frame"""
        with (closing(sqlite3.connect(dest / "results.sqlite3")) as resumed,
              closing(sqlite3.connect(reference / "results.sqlite3")) as uninterrupted):
            self.assertEqual(list(resumed.execute(query)), list(uninterrupted.execute(query)))
            self.assertEqual(list(resumed.execute("SELECT * FROM episodes")),
                             list(uninterrupted.execute("SELECT * FROM episodes")))
            self.assertEqual(resumed.execute("SELECT count(*) FROM progress").fetchone()[0], 0)
        self.assertEqual((self.manifest(dest)["attempts"], self.manifest(dest)["closed_loop_attempts"]), (8, 8))

    def test_closed_loop_trials_and_summary_have_local_feasibility_labels(self):
        dest = self.root / "run"
        self.assertEqual(main(self.args(dest, "--mode", "closed-loop", "--deadline-ms", "10000")), 0)
        with closing(sqlite3.connect(dest / "results.sqlite3")) as db:
            labels = dict(db.execute("SELECT case_status,count(*) FROM trials GROUP BY case_status"))
        # The stationary ego has four witnesses. The gapped track starts above the speed limit.
        self.assertEqual(labels, {"witnessed_feasible": 4, "proved_infeasible": 1})
        with (dest / "summary.csv").open(newline="", encoding="utf-8") as file:
            row = next(csv.DictReader(file))
            for label, count in labels.items():
                self.assertEqual(int(row[label]), count)
            self.assertEqual(int(row["unresolved"]), 0)

    def test_missing_paired_checkpoint_and_changed_state_are_rejected(self):
        dest = self.root / "run"
        args = self.args(dest, "--ego", "ego", "--method", "adaptive_intervals")
        original = full_run.trial
        calls = 0

        def interrupt(*values):
            nonlocal calls
            calls += 1
            if calls == 5:
                raise KeyboardInterrupt
            return original(*values)

        with patch.object(full_run, "CHECKPOINT_FRAMES", 2), patch.object(full_run, "trial", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                main(args)
        snapshot = self.manifest(dest)
        with closing(sqlite3.connect(dest / "results.sqlite3")) as db:
            original_state = db.execute("SELECT state FROM progress").fetchone()[0]
            with db:
                db.execute("UPDATE progress SET state=json_set(state,'$.attempted.full-soc',0)")
            with self.assertRaises(SystemExit):
                main([*args, "--resume"])
            self.assertIn("checksum", self.stderr.getvalue())
            with db:
                db.execute("UPDATE progress SET state=?", (original_state,))
                db.execute("DELETE FROM trials WHERE frame=-1 AND method='full-soc'")
            with self.assertRaises(SystemExit):
                main([*args, "--resume"])
        self.assertIn("trials disagree", self.stderr.getvalue())
        self.assertEqual(self.manifest(dest), snapshot)

    def test_export_failure_can_resume_without_replaying_finished_recordings(self):
        dest = self.root / "run"
        args = self.args(dest)
        with patch.object(full_run, "export_summary", side_effect=OSError("test export failure")):
            with self.assertRaises(SystemExit):
                main(args)
        info = self.manifest(dest)
        self.assertEqual((info["state"], info["attempts"]), ("failed", 5))
        self.assertIn("test export failure", info["last_error"])
        with patch.object(full_run.Recording, "load") as load, patch.object(full_run, "trial") as trial:
            self.assertEqual(main([*args, "--resume"]), 0)
            load.assert_not_called()
            trial.assert_not_called()
        with (dest / "coverage.csv").open(newline="", encoding="utf-8") as file:
            self.assertEqual(next(csv.DictReader(file))["observed_positions"], "10")
        self.assertEqual(self.manifest(dest)["state"], "complete")
        # Re-export a missing artifact from the database, then reuse the verified complete result.
        (dest / "groups.csv").unlink()
        self.assertEqual(main([*args, "--resume"]), 0)
        self.assertTrue((dest / "groups.csv").is_file())
        with patch.object(full_run, "export_summary") as export:
            self.assertEqual(main([*args, "--resume"]), 0)
            export.assert_not_called()
