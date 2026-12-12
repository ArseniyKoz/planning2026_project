import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from mpcbench.api import Decision, Observation
from mpcbench.baselines import LinearMPC
from mpcbench.experiments import DATA
from mpcbench.report import ROOT
from mpcbench.runner import bounds, plan_quality, run_episode
from mpcbench.scenarios import Scenario, parse_model, read_suite


class ExternalSuiteTests(unittest.TestCase):
    def test_published_parameter_anchors(self):
        _, cases = read_suite(DATA / "external-dev.json")
        by_id = {s.id: s for s in cases}
        # Directly from Benchmark_ballOnPlate.m, variant 3.
        plate = by_id["caesar-ballOnPlate-v3"]
        np.testing.assert_array_equal(plate.model.B, [[-.0004], [-.0701]])
        np.testing.assert_array_equal(plate.model.u_min, [-.03])
        np.testing.assert_array_equal(plate.initial, [-.17, 0])
        np.testing.assert_array_equal(plate.preview(0)[[0, -1]], [[0, .05], [0, 0]])
        # Independently read from the pinned ControlExample(10, 0).
        control = by_id["osqp-control-n10-s00"]
        np.testing.assert_allclose(control.initial[:3], [-.40277426, -.20737146, -.40504283], atol=1e-8)
        np.testing.assert_allclose(control.model.q_terminal[0, :4], [.09258446, -.08910158, .00982523, .05074946],
                                   atol=1e-8)

    def test_inventory_and_replay_dynamics(self):
        names, seeds, families = set(), {}, {}
        for split, expected in (("dev", {"osqp-control": 10, "caesar": 6}),
                                ("heldout", {"osqp-control": 40, "caesar": 14})):
            doc, cases = read_suite(DATA / f"external-{split}.json")
            origins = [raw["origin"] for raw in doc["scenarios"]]
            self.assertEqual(Counter(o["source"] for o in origins), expected)
            self.assertEqual(doc["provenance"]["split"], split)
            seeds[split] = {(o["dimension"], o["instance_seed"]) for o in origins if o["source"] == "osqp-control"}
            families[split] = {o["family"] for o in origins if o["source"] == "caesar"}
            for case, raw in zip(cases, doc["scenarios"], strict=True):
                with self.subTest(case=case.id):
                    self.assertNotIn(case.id, names)
                    names.add(case.id)
                    self.assertEqual(case.steps, 20)
                    np.testing.assert_array_equal(case.initial, case.replay_states[0])
                    controls = np.asarray(raw["replay_inputs"])
                    expected_states = case.replay_states[:-1] @ case.model.A.T + controls[:-1] @ case.model.B.T
                    np.testing.assert_allclose(expected_states, case.replay_states[1:], rtol=2e-12, atol=2e-12)
                    self.assertTrue(np.all(controls >= case.model.u_min - 1e-6))
                    self.assertTrue(np.all(controls <= case.model.u_max + 1e-6))
        sizes = (10, 16, 20, 26, 34)
        self.assertEqual(seeds["dev"], {(n, s) for n in sizes for s in (0, 1)})
        self.assertEqual(seeds["heldout"], {(n, s) for n in sizes for s in range(2, 10)})
        self.assertFalse(families["dev"] & families["heldout"])
        self.assertEqual(len(families["dev"] | families["heldout"]), 7)

    def test_first_actions_and_cost_against_offline_oracle(self):
        selected = {"caesar-ballOnPlate-v1", "caesar-forcesExample-v1", "caesar-doubleInvertedPendulum-v1",
                    "osqp-control-n10-s00", "osqp-control-n34-s09"}
        seen = set()
        for split in ("dev", "heldout"):
            doc, cases = read_suite(DATA / f"external-{split}.json")
            for raw, case in zip(doc["scenarios"], cases, strict=True):
                if case.id in selected:
                    with self.subTest(case=case.id):
                        obs = Observation(0, case.initial, case.preview(0))
                        decision = LinearMPC(case.model).act(obs)
                        cost, _ = plan_quality(case.model, obs, decision)
                        np.testing.assert_allclose(decision.action, raw["replay_inputs"][0], rtol=2e-4, atol=2e-5)
                        np.testing.assert_allclose(cost, raw["replay_plan_costs"][0], rtol=1e-4, atol=1e-6)
                        seen.add(case.id)
        self.assertEqual(seen, selected)

    def test_dense_terminal_cost_and_distinct_tracking_target(self):
        raw = dict(A=[[1, 0], [0, 1]], B=[[1], [0]], q=[1, 1], r=[1], q_terminal=[[2, -1], [-1, 2]],
                   x_min=[None, None], x_max=[None, 2], u_min=[-3], u_max=[3], dt=1)
        model = parse_model(raw, 1)
        state = np.array([0., 1.])
        case = Scenario("terminal", model, state, np.array([[0., 1.], [2., 1.]]), np.zeros((1, 2)),
                        state[None, :], np.zeros(2))
        obs = Observation(0, state, case.preview(0))
        decision = LinearMPC(model).act(obs)
        self.assertAlmostEqual(decision.action[0], 1/3, places=5)
        cost, within = plan_quality(model, obs, decision)
        self.assertTrue(within)
        self.assertAlmostEqual(cost, 5/3, places=5)
        row, _ = run_episode(case, "full", lambda m, rng: LinearMPC(m), "closed-loop", 1, 1000)
        self.assertAlmostEqual(row["cost"], 5/3, places=5)
        np.testing.assert_allclose(row["tracking_rmse"], [5/3, 0], atol=1e-6)
        for invalid in ([[1, 3], [3, 1]], [[2, 0], [1, 2]]):
            with self.assertRaises(ValueError):
                parse_model(dict(raw, q_terminal=invalid), 1)
        self.assertEqual(bounds(np.array([3.]), np.array([-np.inf]), np.array([2.])), (True, .5))

    def test_nominal_state_bounds_apply_at_the_selected_nodes(self):
        base = dict(A=[[1]], B=[[1]], q=[0], r=[1], q_terminal=[1],
                    x_min=[None], x_max=[.1], u_min=[-2], u_max=[2], dt=1)
        obs = Observation(0, np.zeros(1), np.array([[0.], [2.]]))
        trial = Decision(np.ones(1), np.ones((1, 1)))
        for nodes, optimum in (("stages", 1), ("all", .1), ("future", .1)):
            m = parse_model(dict(base, state_bounds_at=nodes), 1)
            self.assertAlmostEqual(LinearMPC(m).act(obs).action[0], optimum, places=5)
            self.assertEqual(plan_quality(m, obs, trial)[1], nodes == "stages")

    def test_cli_exports_origin_and_compares_only_matching_horizons(self):
        case_id = "osqp-control-n10-s00"
        with tempfile.TemporaryDirectory() as folder:
            for h in (10, 3):
                out = Path(folder) / str(h)
                subprocess.run([sys.executable, "-m", "mpcbench", "--suite", "suites/external-dev.json",
                                "--source", "osqp-control", "--scenario", case_id, "--mode", "replay",
                                "--repeat", "1", "--horizon", str(h), "--out", str(out)],
                               cwd=ROOT, check=True, capture_output=True, timeout=60)
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(list(manifest["scenarios"]), [case_id])
                self.assertEqual(manifest["scenarios"][case_id]["origin"]["published_horizon"], 10)
                with (out / "summary.csv").open(newline="", encoding="utf-8") as f:
                    summary = next(csv.DictReader(f))
                self.assertEqual((summary["source"], int(summary["horizon"])), ("osqp-control", h))
                first = json.loads((out / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual("replay_reference_plan_cost" in first, h == 10)
                if h == 10:
                    self.assertAlmostEqual(first["plan_cost_minus_reference"],
                                           first["plan_cost"] - first["replay_reference_plan_cost"])
