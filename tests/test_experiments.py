import csv
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mpcbench.experiments import DATA, ROOT, Experiment, read_experiment
from mpcbench.plugins import controllers


def cli(*args):
    return subprocess.run([sys.executable, "-m", "mpcbench", *map(str, args)], cwd=ROOT,
                          capture_output=True, encoding="utf-8", timeout=60)


class ExperimentTests(unittest.TestCase):
    def test_discovery_and_invalid_configuration(self):
        names = cli("--list-experiments")
        self.assertEqual(names.returncode, 0)
        self.assertTrue({"smoke", "dev", "heldout"}.issubset(line.split()[0] for line in names.stdout.splitlines()))
        cases = cli("--experiment", "heldout", "--source", "caesar", "--list-scenarios")
        self.assertEqual(cases.returncode, 0)
        self.assertEqual(len(cases.stdout.splitlines()), 14)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.toml"
            for content, diagnostic in (('suite="x.json"\nrepet=4', "unknown"), ('suite="x.json"\nrepeat=false', "integer")):
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, diagnostic):
                    read_experiment(path)

    def test_external_toml_relative_paths_and_repeatable_algorithm_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "fixture.json").write_bytes((DATA / "dev.json").read_bytes())
            (root / "jitter.py").write_text(
                "class Controller:\n    def __init__(self, rng): self.rng=rng\n"
                "    def act(self, obs): return [self.rng.random()/10]\n"
                "def create_controller(model, rng): return Controller(rng)\n", encoding="utf-8")
            spec = root / "trial.toml"
            spec.write_text('suite="fixture.json"\nplugins=["jitter.py"]\nmethods=["jitter"]\n'
                            'scenarios=["cart-step-h8"]\nmode="replay"\nrepeat=1\nseed=23\n', encoding="utf-8")
            out = root / "result"
            result = cli("--experiment", spec, "--repeat", 2, "--order-seed", 755, "--out", out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["methods"], ["mpc-warm", "jitter"])
            self.assertEqual(manifest["experiment"]["file"], "trial.toml")
            self.assertEqual((manifest["repeat"], manifest["order_seed"], manifest["algorithm_seed"]), (2, 755, 23))
            with (out / "episodes.csv").open(newline="", encoding="utf-8") as f:
                episodes = list(csv.DictReader(f))
            self.assertEqual(len({s["seed"] for s in episodes}), 1)
            steps = [json.loads(s) for s in (out / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
            actions = [[s["action"] for s in steps if s["repeat"] == n and s["method"] == "jitter"] for n in (1, 2)]
            self.assertEqual(len(actions[0]), 32)
            self.assertEqual(*actions)

    def test_broken_import_is_exported_without_losing_other_methods(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.py"
            path.write_text("raise SystemExit(0)\n", encoding="utf-8")
            out = Path(folder) / "out"
            result = cli("--scenario", "thermal-load", "--mode", "replay", "--repeat", 1, "--plugin", path, "--out", out)
            self.assertEqual(result.returncode, 1)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["state"], "complete")
            self.assertIn("SystemExit", manifest["plugins"]["invalid"]["load_error"])
            with (out / "episodes.csv").open(newline="", encoding="utf-8") as f:
                states = {x["method"]: x["status"] for x in csv.DictReader(f)}
            self.assertEqual(states, {"mpc-warm": "complete", "mpc-cold": "complete", "invalid": "failed"})

    def test_documented_closed_loop_fixture_needs_no_invented_replay_trace(self):
        manual = (ROOT / "experiments" / "README.md").read_text(encoding="utf-8")
        dataset = manual.split("```json\n", 1)[1].split("\n```", 1)[0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "axis.json").write_text(dataset, encoding="utf-8")
            spec = root / "axis.toml"
            spec.write_text('suite="axis.json"\nmode="closed-loop"\nrepeat=1\n', encoding="utf-8")
            result = cli("--experiment", spec, "--out", root / "ok")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (root / "ok" / "episodes.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual([r["steps_completed"] for r in csv.DictReader(f)], ["20", "20"])
            invalid = cli("--experiment", spec, "--mode", "replay", "--out", root / "bad")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("missing replay_states", invalid.stderr)
            self.assertFalse((root / "bad").exists())

    def test_fast_edits_to_package_helpers_execute_the_fingerprinted_code(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "entry"
            package.mkdir()
            (package / "__init__.py").write_text("from .solver import create_controller\n", encoding="utf-8")
            helper = package / "solver.py"
            helper.write_text("def create_controller(m,r): return 1\n", encoding="utf-8")
            stamp = helper.stat().st_mtime_ns
            py_compile.compile(str(helper), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
            spec = Experiment(plugins=(package,))
            old, before = controllers(spec)
            helper.write_text("def create_controller(m,r): return 2\n", encoding="utf-8")
            os.utime(helper, ns=(stamp, stamp))
            new, after = controllers(spec)
            self.assertEqual((old["entry"](None, None), new["entry"](None, None)), (1, 2))
            self.assertNotEqual(before["entry"]["package_sha256"], after["entry"]["package_sha256"])
