import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mpcbench.plugins import catalog_paths
from mpcbench.api import Decision, Observation
from mpcbench.baselines import LinearMPC
from mpcbench.experiments import DATA
from mpcbench.report import ROOT, pair_with_baseline
from mpcbench.runner import run_episode
from mpcbench.scenarios import Scenario, parse_model, read_suite


def small_scenario():
    model = parse_model(dict(A=[[1]], B=[[1]], q=[1], r=[1], q_terminal=[1],
                             x_min=[-3], x_max=[3], u_min=[-.5], u_max=[.5], dt=.1), 1)
    return Scenario("small", model, np.array([0.]), np.array([[0.], [1.], [1.]]),
                    np.array([[.1], [0.]]), np.array([[0.], [.2]]))


def fixed_action(action):
    class Controller:
        def act(self, obs):
            return action
    return lambda model, rng: Controller()


def episode(factory, mode="closed-loop"):
    return run_episode(small_scenario(), "test", factory, mode, 11, 1000)


class BenchmarkTests(unittest.TestCase):
    def test_baselines_match_scalar_analytic_solution(self):
        case = small_scenario()
        for warm in (True, False):
            controller = LinearMPC(case.model, warm=warm)
            for x, target in ((.1, .6), (-.2, 2.), (.3, -1.5)):
                decision = controller.act(Observation(0, np.array([x]), np.array([[0.], [target]])))
                expected = np.clip((target - x) / 2, -.5, .5)
                self.assertAlmostEqual(decision.action[0], expected, places=5)
                self.assertEqual(decision.solver_calls, 1)

    def test_paired_inputs_in_replay_and_common_disturbances_in_closed_loop(self):
        for mode in ("replay", "closed-loop"):
            _, a = episode(fixed_action([0]), mode)
            _, b = episode(fixed_action([.4]), mode)
            np.testing.assert_array_equal(a[0]["state"], b[0]["state"])
            if mode == "replay":
                self.assertEqual(a[1]["state"], b[1]["state"])
                self.assertEqual(a[1]["state"], [.2])
            else:
                np.testing.assert_allclose(a[1]["state"], [.1])
                np.testing.assert_allclose(b[1]["state"], [.5])

    def test_common_evaluator_and_optional_work_counts(self):
        row, actions = episode(fixed_action([0]))
        self.assertAlmostEqual(row["cost"], 1.62)
        np.testing.assert_allclose(row["tracking_rmse"], [.9])
        self.assertIsNone(row["solver_calls"])
        self.assertEqual(row["plans"], 0)
        row, actions = episode(fixed_action(Decision(np.array([.5]), np.array([[.5]]), 0, 0)), "replay")
        # Fixed-state one-step costs: (.6-1)^2+.25 and (.7-1)^2+.25.
        self.assertAlmostEqual(row["cost"], .75)
        self.assertAlmostEqual(actions[0]["plan_cost"], .5)
        self.assertEqual(row["admissible_plans"], 2)
        self.assertEqual(row["solver_calls"], 0)

    def test_invalid_and_partial_episodes_remain_failures(self):
        for value in ([np.nan], [1, 2], [1j], Decision(None, status="infeasible"),
                      Decision(np.array([.1]), np.array([[.3]]))):
            row, _ = episode(fixed_action(value))
            self.assertEqual(row["status"], "failed")
            self.assertIsNone(row["cost"])
            self.assertEqual(row["deadline_misses"], 2)

        class Breaks:
            def act(self, obs):
                if obs.step == 1:
                    raise RuntimeError("interrupted")
                return [.1]
        row, records = episode(lambda model, rng: Breaks())
        self.assertEqual(row["steps_completed"], 1)
        self.assertEqual(len(records), 2)
        self.assertIn("interrupted", row["error"])
        self.assertIsNone(row["cost"])

    def test_violations_are_recorded_on_the_actual_action(self):
        row, actions = episode(fixed_action([5.]))
        self.assertEqual(row["violating_steps"], 2)
        self.assertFalse(row["within_limits"])
        self.assertTrue(actions[0]["state_violation"])
        self.assertTrue(actions[0]["input_violation"])
        self.assertEqual(actions[0]["next_state"], [5.1])

    def test_controller_cannot_mutate_scoring_inputs(self):
        class Mutates:
            def act(self, obs):
                obs.state[:] = 99
                obs.reference[:] = 99
                return [0.]

        def factory(model, rng):
            model.A[:] = 99
            return Mutates()

        row, _ = episode(factory)
        self.assertAlmostEqual(row["cost"], 1.62)

    def test_paired_ratios_and_failed_comparison(self):
        row, _ = episode(fixed_action(Decision(np.array([0.]), solver_calls=1)))
        ref = dict(row, method="mpc-warm", repeat=1, total_controller_ms=20, total_solver_calls=2)
        good = dict(row, repeat=1, total_controller_ms=10, solver_calls=1, total_solver_calls=1, cost=row["cost"] * 1.1)
        failed = dict(row, repeat=1, status="failed", cost=None)
        pair_with_baseline([ref, good, failed])
        self.assertEqual(good["paired_speedup"], 2)
        self.assertAlmostEqual(good["cost_delta_pct"], 10)
        self.assertEqual(good["solve_reduction_pct"], 50)
        self.assertIsNone(failed["paired_speedup"])

    def test_suites_and_horizon_pair(self):
        _, cases = read_suite(DATA / "dev.json")
        a, b = [s for s in cases if s.id.startswith("cart-step")]
        self.assertNotEqual(a.model.horizon, b.model.horizon)
        for field in ("replay_states", "reference", "disturbances", "initial"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        _, heldout = read_suite(DATA / "heldout.json")
        self.assertFalse({s.id for s in cases} & {s.id for s in heldout})

    def test_cli_with_external_controller_and_files(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            command = [sys.executable, "-m", "mpcbench", "--scenario", "cart-step-h8",
                       "--horizon", "7", "--repeat", "1", "--plugin", "examples/every_other_step.py", "--out", str(output)]
            subprocess.run(command, cwd=ROOT, capture_output=True, check=True, timeout=60)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["state"], "complete")
            self.assertEqual(manifest["episodes"], 6)
            self.assertEqual(manifest["scenarios"]["cart-step-h8"]["horizon"], 7)
            self.assertIn("sha256", manifest["plugins"]["every_other_step"])
            with (output / "episodes.csv").open(encoding="utf-8", newline="") as stream:
                episodes = list(csv.DictReader(stream))
            for row in episodes:
                self.assertEqual(row["status"], "complete")
                if row["method"] == "every_other_step":
                    self.assertEqual(int(row["solver_calls"]), 16)
                    self.assertEqual(float(row["solve_reduction_pct"]), 50)
            steps = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines()]
            self.assertEqual(len(steps), 6 * 32)
            duplicate = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=60)
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertTrue((output / "summary.csv").is_file())

    def test_cli_exports_failed_plugin_alongside_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            plugin = path / "broken.py"
            plugin.write_text("def create_controller(model, rng):\n    raise ValueError('bad setup')\n", encoding="utf-8")
            output = path / "export"
            p = subprocess.run([sys.executable, "-m", "mpcbench", "--scenario", "thermal-load",
                                "--mode", "replay", "--repeat", "1", "--plugin", str(plugin),
                                "--out", str(output)], cwd=ROOT, capture_output=True, timeout=60)
            self.assertEqual(p.returncode, 1)
            with (output / "episodes.csv").open(encoding="utf-8", newline="") as stream:
                rows = {r["method"]: r for r in csv.DictReader(stream)}
            self.assertEqual(rows["mpc-warm"]["status"], "complete")
            self.assertEqual(rows["broken"]["status"], "failed")
            self.assertIn("bad setup", rows["broken"]["error"])
            self.assertEqual(rows["broken"]["paired_speedup"], "")

    def test_empty_catalog_cannot_silently_run_just_the_baselines(self):
        with tempfile.TemporaryDirectory() as folder:
            catalog = Path(folder) / "methods"
            with self.assertRaisesRegex(ValueError, "does not exist"):
                catalog_paths(catalog)
            catalog.mkdir()
            (catalog / "README.md").touch()
            (catalog / "__init__.py").touch()
            with self.assertRaisesRegex(ValueError, "no methods"):
                catalog_paths(catalog)

    def test_catalog_loads_each_teams_private_solver(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog = root / "methods"
            for name, value in (("alpha", .1), ("beta", .2)):
                package = catalog / name
                package.mkdir(parents=True)
                (package / "__init__.py").write_text("from .solver import create_controller\n", encoding="utf-8")
                (package / "solver.py").write_text(
                    "# coding: cp1251\n# Управление\n"
                    f"class Controller:\n    def act(self, obs):\n        return [{value}]\n"
                    "def create_controller(model, rng):\n    return Controller()\n", encoding="cp1251")
            (catalog / "gamma.py").write_text(
                "class Controller:\n    def act(self, obs):\n        return [.3]\n"
                "def create_controller(model, rng):\n    return Controller()\n", encoding="utf-8")
            command = [sys.executable, "-m", "mpcbench", "--scenario", "thermal-load", "--mode", "replay",
                       "--repeat", "1", "--methods-dir", str(catalog)]
            out = root / "run"
            subprocess.run([*command, "--out", str(out)], cwd=ROOT, capture_output=True, check=True, timeout=60)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["methods"], ["mpc-warm", "mpc-cold", "alpha", "beta", "gamma"])
            alpha, beta = (manifest["plugins"][name] for name in ("alpha", "beta"))
            self.assertEqual(alpha["sha256"], beta["sha256"])
            self.assertNotEqual(alpha["package_sha256"], beta["package_sha256"])
            steps = (json.loads(line) for line in (out / "steps.jsonl").read_text(encoding="utf-8").splitlines())
            actions = {s["method"]: s["action"] for s in steps if s["step"] == 0}
            for name, value in (("alpha", .1), ("beta", .2), ("gamma", .3)):
                self.assertEqual(actions[name], [value])
            same = root / "explicit"
            subprocess.run([*command, "--plugin", str(catalog / "beta"), "--out", str(same)],
                           cwd=ROOT, capture_output=True, check=True, timeout=60)
            same_manifest = json.loads((same / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(same_manifest["methods"], manifest["methods"])
            self.assertEqual(same_manifest["plugins"], manifest["plugins"])
            other_alpha = root / "alpha.py"
            other_alpha.write_bytes((catalog / "gamma.py").read_bytes())
            duplicate = subprocess.run([*command, "--plugin", str(other_alpha), "--out", str(root / "bad")],
                                       cwd=ROOT, text=True, capture_output=True, timeout=60)
            self.assertEqual(duplicate.returncode, 2)
            self.assertIn("duplicate method name: alpha", duplicate.stderr)


if __name__ == "__main__":
    unittest.main()
