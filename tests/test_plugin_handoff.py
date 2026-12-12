import csv
import inspect
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from fractions import Fraction
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mpcbench.__main__ import main
from mpcbench.collision.problem import Tolerances, read_suite
from mpcbench.collision.trial import trial
from mpcbench.experiments import DATA, ROOT, Experiment
from mpcbench.plugins import default_method_names, plugin_fingerprint, require_loadable, resolve_methods


class PluginHandoffTests(unittest.TestCase):
    def test_count_rejects_incompatible_hooks_before_preparing_recordings(self):
        broken = {
            "wrong_arity": "def solve_collision(case): pass",
            "keyword_only": "def solve_collision(case, emit, *, rng): pass",
            "coroutine": "async def solve_collision(*args): pass",
            "generator": "def solve_collision(*args): yield 0",
            "async_generator": "async def solve_collision(*args): yield 0",
            "callable_partial": ("from functools import partial\nclass Solver:\n"
                                 "    async def __call__(self, team, *args): pass\n"
                                 "solve_collision = partial(Solver(), 'team')"),
            "decorated": ("from functools import wraps\ndef inner(*args): pass\n"
                          "@wraps(inner)\nasync def solve_collision(*args): return inner(*args)"),
        }
        valid = {
            "variadic": "def solve_collision(*args): return len(args)",
            "configured": ("from functools import partial\ndef solver(label, case, emit, rng): return label\n"
                           "solve_collision = partial(solver, 3)"),
            "native": "import numpy as np\nsolve_collision = np.frompyfunc(lambda x, y, z: 3, 3, 1)",
            "sync_adapter": ("import asyncio\nfrom functools import wraps\nasync def inner(case): return 3\n"
                             "@wraps(inner)\ndef solve_collision(*args): return asyncio.run(inner(args[0]))"),
            "consumes_generator": ("from functools import wraps\ndef inner(case): yield 3\n"
                                   "@wraps(inner)\ndef solve_collision(case, emit, rng): return next(inner(case))"),
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, source in {**broken, **valid}.items():
                (root / f"{name}.py").write_text(source, encoding="utf-8")
            spec = Experiment(task="navigation", methods_dir=root, methods=tuple(valid))
            methods, info = resolve_methods(spec)
            require_loadable(info)
            for name in valid:
                self.assertEqual(methods[name](None, None, None), 3, name)
            _, catalog = resolve_methods(spec, all_methods=True)
            with patch("mpcbench.collision.full_run.prepare") as prepare, redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as failure:
                    main(["--experiment", "navigation-full", "--methods-dir", str(root), "--count",
                          "--scenario", "navground-cross-00000", "--ego", "0", "--frame", "100"])
            self.assertEqual(failure.exception.code, 2)
            prepare.assert_not_called()
            for name in broken:
                self.assertIn(f"{name}: {catalog[name]['load_error']}", errors.getvalue())

    def test_dynamically_returned_coroutines_and_generators_are_method_errors(self):
        async def deferred():
            return "finished"

        async def stream():
            yield "finished"

        _, scenes = read_suite(DATA / "collision" / "smoke.json.gz")
        case = scenes[0].windows[0]
        coroutine = deferred()
        for value in (coroutine, stream(), (n for n in range(1))):
            @wraps(deferred)
            def wrapper(*args):
                return value

            row, _, _ = trial(case, case.rational(), wrapper, Tolerances(), Fraction(".001"), 100, 1)
            self.assertEqual(row["outcome"], "error")
            self.assertIn(f"solve_collision returned {type(value).__name__}", row["error"])
        self.assertEqual(inspect.getcoroutinestate(coroutine), inspect.CORO_CLOSED)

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
            (root / "returned_plan.py").write_text("def solve_collision(c,e,r): return [[4., 0.]]\n", encoding="utf-8")
            (root / "missing.py").write_text("from .missing_handoff_solver import solve\n", encoding="utf-8")
            (root / "crash.py").write_text("def solve_collision(c,e,r): raise ValueError('bad solve')\n",
                                          encoding="utf-8")
            out = root / "out"
            run = subprocess.run(
                [sys.executable, "-m", "mpcbench", "--experiment", "collision-smoke",
                 "--scenario", "analytic-midstep", "--methods-dir", str(root), "--method", "shape",
                 "--method", "missing", "--method", "crash", "--method", "returned_plan", "--out", str(out)],
                cwd=ROOT, text=True, capture_output=True, timeout=60,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertNotIn("mpcbench_plugin_", run.stderr)
            with (out / "trials.csv").open(newline="", encoding="utf-8") as file:
                rows = {r["method"]: r for r in csv.DictReader(file)}
            self.assertEqual(rows["full-soc"]["outcome"], "certified_gap")
            for name, reason in (("shape", "shape (1, 2)"), ("missing", "missing_handoff_solver"),
                                 ("crash", "bad solve"), ("returned_plan", "Submit candidates with emit")):
                self.assertIn(f"{name} failed on analytic-midstep", run.stderr)
                self.assertIn(reason, run.stderr)
                self.assertIn(reason, rows[name]["error"])
