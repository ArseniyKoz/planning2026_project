import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mpcbench.__main__ import main
from tests.test_full_navigation import write_suite


class NavigationCliTests(unittest.TestCase):
    def rejected(self, args):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as exc:
            main(args)
        self.assertEqual(exc.exception.code, 2)
        return error.getvalue()

    def test_listing_shows_compatible_available_selected_and_reference_without_corpus(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--experiment", "navigation-full", "--suite", "absent.json.gz",
                                   "--list-methods", "--method", "adaptive_intervals"]), 0)
        roles = {line.split()[0]: line.split()[1] for line in output.getvalue().splitlines()[1:]}
        self.assertEqual(roles["adaptive_intervals"], "selected")
        self.assertEqual(roles["full-soc"], "reference")
        self.assertEqual(roles["safe-4"], "available")
        self.assertNotIn("mpc-warm", roles)

    def test_catalogue_count_includes_reference_repeats_and_mode(self):
        with tempfile.TemporaryDirectory() as tmp, patch("mpcbench.collision.full_run.prepare") as download:
            root = Path(tmp)
            suite = write_suite(root)
            for mode, replay, closed in (("replay", 30, 0), ("both", 30, 30), ("closed-loop", 0, 30)):
                with self.subTest(mode=mode), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(["--suite", str(suite), "--corpus-dir", str(root / "empty"),
                                           "--count", "--method", "nodes", "--repeat", "3", "--mode", mode]), 0)
                    result = output.getvalue()
                    self.assertRegex(result, r"TOTAL\s+2\s+1\s+20\s+5")
                    self.assertIn("Selected methods (2): full-soc, nodes", result)
                    self.assertIn("Repeats: 3", result)
                    self.assertIn(f"Planned replay calls: {replay}", result)
                    self.assertIn(f"Closed-loop calls (upper bound): {closed}", result)
            download.assert_not_called()
            self.assertFalse((root / "empty").exists())

    def test_invalid_run_options_and_existing_output_fail_before_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch("mpcbench.collision.full_run.prepare") as download:
            root = Path(tmp)
            base = ["--suite", str(write_suite(root)), "--corpus-dir", str(root / "empty")]
            broken = root / "broken.py"
            broken.write_text("raise RuntimeError('missing solver library')\n", encoding="utf-8")
            for args, message in (
                (["--method", "typo"], "unknown methods"),
                (["--count", "--method", "typo"], "unknown methods"),
                (["--plugin", str(broken), "--method", "broken"], "missing solver library"),
                (["--resume"], "--resume needs the existing --out"),
                (["--mode", "both", "--frame", "0"], "--mode replay"),
                (["--scenario", "view", "--frame", "3"], "view -1..3"),
                (["--out", str(root)], "already exists"),
                (["--prepare", "--out", str(root)], "already exists"),
            ):
                with self.subTest(args=args):
                    self.assertIn(message, self.rejected([*base, *args]))
            download.assert_not_called()
            self.assertFalse((root / "empty").exists())

    def test_missing_ego_and_gap_show_valid_example_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            base = ["--suite", str(write_suite(root)), "--scenario", "view", "--corpus-dir", str(root),
                    "--out", str(out), "--method", "full-soc"]
            self.assertIn("Available IDs include view: ego", self.rejected([*base, "--ego", "typo"]))
            self.assertIn("view / gapped 2..2", self.rejected([*base, "--ego", "gapped", "--frame", "1"]))
            self.assertFalse(out.exists())
            valid = [*base, "--ego", "gapped", "--frame", "2"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(valid), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["attempts"], 1)
            self.assertEqual(manifest["schedule"], {"replay_trials": 1, "closed_loop_max_trials": 0})
            with patch("mpcbench.collision.full_run.prepare") as download, redirect_stdout(io.StringIO()):
                self.assertEqual(main([*valid, "--resume"]), 0)
                download.assert_not_called()

    def test_list_egos_shows_gaps_single_observations_and_only_eligible_ids_at_a_frame(self):
        with tempfile.TemporaryDirectory() as tmp, patch("mpcbench.plugins.resolve_methods") as methods:
            root = Path(tmp)
            base = ["--suite", str(write_suite(root)), "--list-egos", "--corpus-dir", str(root)]
            self.assertIn("not allowed with argument", self.rejected([*base, "--list-scenarios"]))
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main([*base, "--source", "acme", "--family", "unit"]), 0)
            self.assertIn("raw-view", output.getvalue())
            self.assertIn("missing metric calibration", output.getvalue())
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main([*base, "--scenario", "view"]), 0)
            self.assertRegex(output.getvalue(), r"ego\s+5\s+-1\.\.2")
            self.assertRegex(output.getvalue(), r"gapped\s+3\s+2\.\.2\s+\| isolated observation frames: 0")
            self.assertRegex(output.getvalue(), r"empty\s+0\s+no observations")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main([*base, "--scenario", "view", "--frame", "2"]), 0)
            self.assertEqual([line.split()[0] for line in output.getvalue().splitlines()[2:]], ["ego", "gapped"])
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main([*base, "--scenario", "view", "--ego", "single", "--frame", "0"]), 0)
            self.assertIn("No matching participant", output.getvalue())
            methods.assert_not_called()

    def test_prepare_and_audit_work_before_a_configured_solver_is_installed(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            suite = write_suite(root)
            config = root / "team.toml"
            config.write_text(f'task="navigation"\nsuite="{suite.name}"\nplugins=["not_installed.py"]\n',
                              encoding="utf-8")
            for action in ("--prepare", "--audit", "--list-egos"):
                with self.subTest(action=action):
                    self.assertEqual(main(["--experiment", str(config), "--corpus-dir", str(root), action]), 0)
            self.assertIn("missing method entry", self.rejected(["--experiment", str(config), "--count"]))

    def test_status_uses_only_the_output_path(self):
        with patch("mpcbench.collision.full_report.show_status", return_value=0) as show:
            self.assertEqual(main(["--status", "existing-run", "--experiment", "nonexistent",
                                   "--corpus-dir", "unused"]), 0)
            show.assert_called_once_with(Path("existing-run"))
