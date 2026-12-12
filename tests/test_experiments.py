import csv
import importlib
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mpcbench.experiments import DATA, ROOT, Experiment, read_experiment
from mpcbench.plugins import controllers


def cli(*args):
    return subprocess.run([sys.executable, "-m", "mpcbench", *map(str, args)], cwd=ROOT,
                          capture_output=True, encoding="utf-8", timeout=60)


class ExperimentTests(unittest.TestCase):
    def test_default_track_and_neutral_overrides_use_collision_smoke(self):
        for args in (("--list-scenarios",), ("--task", "collision", "--repeat", "2", "--list-scenarios"),
                     ("--scenario", "analytic-midstep", "--list-scenarios")):
            with self.subTest(args=args):
                result = cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("analytic-midstep", result.stdout)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            result = cli("--out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["task"], manifest["experiment"]["file"]), ("collision", "collision-smoke.toml"))
            selected = Path(folder) / "selected"
            result = cli("--method", "full-soc", "--methods-dir", ROOT / "methods", "--out", selected)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((selected / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["task"], manifest["methods"]), ("collision", ["full-soc"]))
        legacy = cli("--scenario", "thermal-load", "--list-scenarios")
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        self.assertIn("thermal-load", legacy.stdout)
        self.assertNotIn("analytic-midstep", legacy.stdout)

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

    def test_standalone_helpers_preserve_the_snapshot_across_lazy_imports_and_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entry = root / "participant.py"
            entry.write_text("def create_controller(m,r):\n    from .solver import value\n    return value()\n")
            (root / "solver.py").write_text("def value():\n    import local_coeff\n    return local_coeff.SCALE\n")
            helper = root / "local_coeff.py"
            helper.write_text("SCALE = 1\n")
            spec = Experiment(plugins=(entry,))
            first, before = controllers(spec)
            helper.write_text("SCALE = 2\n")
            second, after = controllers(spec)
            helper.unlink()
            self.assertEqual((first["participant"](None, None), second["participant"](None, None)), (1, 2))
            self.assertEqual(before["participant"]["sha256"], after["participant"]["sha256"])
            self.assertNotEqual(before["participant"]["source_tree_sha256"], after["participant"]["source_tree_sha256"])

    def test_standalone_bare_package_import_is_local_to_each_method(self):
        with tempfile.TemporaryDirectory() as folder:
            entries = []
            for name, value in (("alpha", 1), ("beta", 2)):
                root = Path(folder) / name
                helper = root / "private_solver"
                helper.mkdir(parents=True)
                (helper / "__init__.py").write_text("")
                (helper / "plan.py").write_text(f"VALUE = {value}\n")
                entry = root / (name + ".py")
                entry.write_text("import private_solver.plan\ndef create_controller(m,r): return private_solver.plan.VALUE\n")
                entries.append(entry)
            methods, info = controllers(Experiment(plugins=tuple(entries)))
            self.assertEqual([methods[name](None, None) for name in ("alpha", "beta")], [1, 2])
            self.assertNotEqual(info["alpha"]["source_tree_sha256"], info["beta"]["source_tree_sha256"])

    def test_catalog_ignores_asset_folders_and_keeps_failures_of_requested_methods(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "fixtures").mkdir()
            (root / "helper.py").write_text("VALUE = 1\n")
            (root / "working.py").write_text("from helper import VALUE\ndef create_controller(m,r): return VALUE\n")
            (root / "other.py").write_text("import absent_optional_backend\ndef solve_collision(c,e,r): pass\n")
            (root / "broken.py").write_text("import absent_optional_backend\ndef create_controller(m,r): pass\n")
            selected, _ = controllers(Experiment(methods_dir=root, methods=("working",)))
            self.assertEqual(set(selected), {"mpc-warm", "working"})
            methods, info = controllers(Experiment(methods_dir=root))
            self.assertNotIn("other", methods)
            self.assertNotIn("helper", methods)
            self.assertEqual(methods["working"](None, None), 1)
            self.assertIn("ModuleNotFoundError", info["broken"]["load_error"])
            _, info = controllers(Experiment(methods_dir=root, methods=("helper",)))
            self.assertIn("must export create_controller", info["helper"]["load_error"])
            explicit, info = controllers(Experiment(methods_dir=root, methods=("other",)))
            self.assertIn("ModuleNotFoundError", info["other"]["load_error"])
            with self.assertRaisesRegex(RuntimeError, "absent_optional_backend"):
                explicit["other"](None, None)
            with self.assertRaisesRegex(ValueError, "missing method entry"):
                controllers(Experiment(plugins=(root / "fixtures",)))

    def test_plugin_import_finder_leaves_unrelated_packages_to_python(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entry = root / "method.py"
            entry.write_text("def create_controller(m,r): pass\n")
            controllers(Experiment(plugins=(entry,)))
            external = root / "mpcbench_plugin_thirdparty"
            external.mkdir()
            (external / "__init__.py").write_text("")
            (external / "normal.py").write_text("VALUE = 3\n")
            with patch.object(sys, "path", [str(root), *sys.path]):
                module = importlib.import_module("mpcbench_plugin_thirdparty.normal")
                self.assertEqual(module.VALUE, 3)
            for name in ("mpcbench_plugin_thirdparty.normal", "mpcbench_plugin_thirdparty"):
                sys.modules.pop(name)
