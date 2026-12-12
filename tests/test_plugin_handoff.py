import csv
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from mpcbench.experiments import ROOT, Experiment
from mpcbench.plugins import default_method_names, plugin_fingerprint, require_loadable, resolve_methods


class PluginHandoffTests(unittest.TestCase):
    def test_listing_selection_and_preflight_use_the_same_methods(self):
        with TemporaryDirectory() as folder:
            catalog = Path(folder)
            (catalog / "bad_nav.py").write_text(
                "import missing_handoff_solver\ndef solve_collision(*args): pass\n", encoding="utf-8"
            )
            (catalog / "bad_linear.py").write_text(
                "import missing_handoff_solver\ndef create_controller(model, rng):\n"
                "    from private_backend import solve_collision\n    return solve_collision\n", encoding="utf-8"
            )
            (catalog / "team.py").write_text("def solve_collision(case, emit, rng): pass\n", encoding="utf-8")
            spec = Experiment(task="navigation", methods_dir=catalog, methods=("team",))
            selected, info = resolve_methods(spec)
            self.assertEqual(list(selected), ["full-soc", "team"])
            require_loadable(info)

            methods, info = resolve_methods(replace(spec, methods=()))
            self.assertEqual(set(methods), set(default_method_names(spec)) | {"team", "bad_nav"})
            with self.assertRaisesRegex(ValueError, "bad_nav: .*ModuleNotFoundError.*missing_handoff_solver"):
                require_loadable(info)
            available, listed = resolve_methods(spec, all_methods=True)
            self.assertEqual(listed, info)
            self.assertTrue(set(methods) < set(available))
            self.assertIn("safe-4", available)
            self.assertNotIn("bad_linear", available)
            explicitly_requested = replace(spec, methods=("bad_linear",))
            _, selected_errors = resolve_methods(explicitly_requested)
            _, listed_errors = resolve_methods(explicitly_requested, all_methods=True)
            self.assertEqual(listed_errors["bad_linear"]["load_error"],
                             selected_errors["bad_linear"]["load_error"])

    def test_catalogue_fingerprint_identifies_the_executed_package(self):
        with TemporaryDirectory() as folder:
            pkg = Path(folder) / "team"
            pkg.mkdir()
            (pkg / "__init__.py").write_text(
                "import numpy as np\n"
                "def solve_collision(case, emit, rng):\n"
                "    from .settings import GAIN\n"
                "    emit(np.full((1, 2), GAIN))\n", encoding="utf-8"
            )
            (pkg / "numpy.py").write_text("raise RuntimeError('use the installed NumPy')\n", encoding="utf-8")
            settings = pkg / "settings.py"
            settings.write_text("GAIN = 1\n", encoding="utf-8")
            spec = Experiment(task="navigation", plugins=(pkg,), methods=("team",))
            original, before = resolve_methods(spec)
            settings.write_text("GAIN = 2\n", encoding="utf-8")
            changed, after = resolve_methods(spec)
            self.assertEqual(before["team"]["sha256"], after["team"]["sha256"])
            self.assertNotEqual(plugin_fingerprint(before["team"]), plugin_fingerprint(after["team"]))
            plans = []
            for methods in (original, changed):
                methods["team"](None, plans.append, None)
            self.assertEqual([u.tolist() for u in plans], [[[1, 1]], [[2, 2]]])

    def test_collision_smoke_prints_each_failed_method_and_exports_the_attempts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "shape.py").write_text("def solve_collision(c,e,r): e([0, 0])\n", encoding="utf-8")
            (root / "missing.py").write_text("from .missing_handoff_solver import solve\n", encoding="utf-8")
            (root / "crash.py").write_text("def solve_collision(c,e,r): raise ValueError('bad solve')\n",
                                          encoding="utf-8")
            out = root / "out"
            run = subprocess.run(
                [sys.executable, "-m", "mpcbench", "--experiment", "collision-smoke",
                 "--scenario", "analytic-midstep", "--methods-dir", str(root), "--method", "shape",
                 "--method", "missing", "--method", "crash", "--out", str(out)],
                cwd=ROOT, text=True, capture_output=True, timeout=60,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertNotIn("mpcbench_plugin_", run.stderr)
            with (out / "trials.csv").open(newline="", encoding="utf-8") as file:
                rows = {r["method"]: r for r in csv.DictReader(file)}
            self.assertEqual(rows["full-soc"]["outcome"], "certified_gap")
            for name, reason in (("shape", "shape (1, 2)"), ("missing", "missing_handoff_solver"),
                                 ("crash", "bad solve")):
                self.assertIn(f"{name} failed on analytic-midstep", run.stderr)
                self.assertIn(reason, run.stderr)
                self.assertIn(reason, rows[name]["error"])
