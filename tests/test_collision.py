import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mpcbench.collision.baselines import METHODS, full_soc
from mpcbench.collision.benchmark import classify_fixed, evaluate_scene
from mpcbench.collision.checker import BoundChecker, Tolerances, assess, minimum_quadratic, physical_clearance
from mpcbench.collision.problem import read_scene, read_suite
from mpcbench.collision.statistics import rate_interval
from mpcbench.collision.trial import trial
from mpcbench.experiments import DATA, ROOT


def suite(split):
    return read_suite(DATA / "collision" / (split + ".json.gz"))


class CollisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.smoke = suite("smoke")
        cls.golden = cls.smoke[0].windows[0]
        cls.tol = Tolerances()

    def test_midstep_physical_and_projected_minima(self):
        result = assess(self.golden.rational(), [[1.6, 0]], self.tol)
        self.assertFalse(result.feasible)
        self.assertAlmostEqual(float(result.endpoint_min), .02)
        self.assertAlmostEqual(float(result.projected_min), -.03)
        self.assertAlmostEqual(result.physical_min, -.03)
        self.assertAlmostEqual(result.violations[0][1], .5)
        self.assertEqual(minimum_quadratic(Fraction(1), Fraction(-1), Fraction(2)), (Fraction(7, 8), Fraction(1, 4)))
        self.assertEqual(minimum_quadratic(Fraction(1), Fraction(-3), Fraction(0)), (-2, 1))
        # A tangential separation can keep surfaces clear when the projection fails.
        self.assertGreater(physical_clearance([1.02, .5], [-.2, 0], [.2, 0], 1), 0)

    def test_plugin_error_and_genuine_false_infeasibility_remain_distinct(self):
        def malformed(case, emit, rng):
            emit([0, 0])
            return "infeasible"

        def no_solution(case, emit, rng):
            return "infeasible"

        case = self.golden
        exact = case.rational()
        rows = [trial(case, exact, method, self.tol, Fraction(".001"), 10000, 1)[0]
                for method in (malformed, no_solution, full_soc)]
        classify_fixed(rows, case, exact, self.tol)
        self.assertEqual([r["outcome"] for r in rows], ["error", "false_infeasible", "certified_gap"])
        self.assertIn("shape", rows[0]["error"])
        self.assertTrue(all(r["case_status"] == "witnessed_feasible" for r in rows))

    def test_full_exchange_and_adaptive_certify_known_optimum(self):
        c = self.golden
        for name in ("full-soc", "exchange", "promote-1", "promote-2", "adaptive"):
            from methods.adaptive_intervals import solve_collision
            solve = solve_collision if name == "adaptive" else METHODS[name]
            row, _, _ = trial(c, c.rational(), solve, self.tol, Fraction("0.001"), 10000, 1)
            self.assertEqual(row["outcome"], "certified_gap", name)
            self.assertLessEqual(row["L"], 5.76)
            self.assertAlmostEqual(row["U"], 5.76, places=4)
            self.assertLessEqual(row["gap"], .001)
            self.assertLessEqual(row["first_feasible_ms"], row["first_gap_ms"])
        row, _, _ = trial(c, c.rational(), METHODS["safe-1"], self.tol, Fraction(".001"), 10000, 1)
        self.assertEqual(row["outcome"], "reported_infeasible")
        self.assertFalse(BoundChecker(c, c.rational(), self.tol).proves_infeasible())

    def test_deadline_and_state_are_enforced_on_executed_actions(self):
        import io
        scene = self.smoke[1]
        rows, ep = evaluate_scene(scene, "closed-loop", "full-soc", full_soc, self.tol, Fraction(".001"),
                                  1e-12, 1, 2, scene.windows[0].rational(), io.StringIO())
        self.assertEqual(ep["outcome"], "no_certified_action_at_deadline")
        self.assertEqual(ep["executed_moves"], 0)
        log = io.StringIO()
        rows, ep = evaluate_scene(scene, "closed-loop", "full-soc", full_soc, self.tol, Fraction(".001"),
                                  10000, 1, 2, scene.windows[0].rational(), log)
        self.assertGreaterEqual(ep["executed_moves"], 2)
        records = [json.loads(x) for x in log.getvalue().splitlines()]
        np.testing.assert_array_equal(records[0]["next_position"], records[1]["p0"])

    def test_corpus_split_units_factorial_and_provenance(self):
        groups, ids = set(), set()
        for split, nsim, real in (("dev", 32, {"umich": 6}), ("heldout", 256, {"bonn": 23, "gmu": 20})):
            doc, scenes = suite(split)
            families = Counter(s.origin["family"] for s in scenes)
            self.assertEqual(families, {"cross": nsim, "antipodal": nsim, **real})
            self.assertEqual(doc["sources"]["navground"], "3d3e30bbb0a0a01df20ae471a7d49b23a5f1b953")
            for family in ("cross", "antipodal"):
                cells = Counter(s.origin["design_cell"] for s in scenes if s.origin["family"] == family)
                self.assertEqual(cells, {i: nsim//32 for i in range(32)})
            for s in scenes:
                self.assertNotIn(s.id, ids)
                self.assertNotIn(s.origin["group"], groups)
                ids.add(s.id)
                groups.add(s.origin["group"])
                self.assertEqual(len(s.windows), 3)
                for k, case in enumerate(s.windows):
                    self.assertIn(case.horizon, (4, 8))
                    self.assertTrue(1 <= len(case.obstacles) <= 5)
                    for j, o in enumerate(case.obstacles):
                        np.testing.assert_array_equal(o.centers[0], s.truth[j, k])
                        self.assertTrue(np.all(np.linalg.norm(o.normals, axis=1) <= 1))
                        if s.forecast == "recorded":
                            np.testing.assert_array_equal(o.centers, s.truth[j, k:k+case.horizon+1])
                if s.origin["source"] == "acme":
                    self.assertEqual(len(s.origin["track_sha256"]), 64)
                    self.assertEqual(len(s.origin["homography_sha256"]), 64)
        self.assertEqual(len(groups), 625)

    def test_custom_normals_cannot_overstate_euclidean_clearance(self):
        raw = suite("smoke")[0]["scenes"][0]
        raw["updates"][0]["normals"][0][0] = [.6, .8]
        unit = read_scene(raw).windows[0].rational().obstacles[0].normals[0]
        self.assertLessEqual(unit @ unit, 1)
        np.testing.assert_allclose(np.asarray(unit, float), [.6, .8], atol=2e-15, rtol=0)
        raw["truth"][0][-1] = [1., 0.]
        with self.assertRaisesRegex(ValueError, "recorded forecast"):
            read_scene(raw)

    def test_positions_against_pinned_native_and_bev_frames(self):
        _, heldout = suite("heldout")
        for sid, frame, neighbor, xy in (
            ("navground-cross-01000", 605, "9", [.5085864365100861, .2291984260082245]),
            ("acme-gmu-engr_elev_1", 3695, "human83", [2.7789252845668653, .5186419659041948]),
        ):
            scene = next(s for s in heldout if s.id == sid)
            self.assertEqual((scene.origin["frame"], scene.origin["neighbors"][0]), (frame, neighbor))
            np.testing.assert_allclose(scene.truth[0, 0], xy, rtol=0, atol=6e-9)

    def test_revised_forecast_is_judged_against_actual_motion(self):
        scene = read_scene(dict(id="crosses", horizon=1, dt=.5, p0=[0, 0], v0=[0, 0], reference=[[0, 0]],
                                robot_radius=.2, radii=[.2], margin=0, max_accel=2, max_speed=2,
                                position_weight=1, accel_weight=1, forecast="updated-velocity",
                                origin=dict(group="crosses", source="test", family="test", interaction="crossing"),
                                updates=[dict(centers=[[[-1, 0], [-1, 0]]], normals=[[[1, 0]]])],
                                truth=[[[-1, 0], [1, 0]]]))
        def coast(case, emit, rng):
            emit([[0., 0.]])
        rows, ep = evaluate_scene(scene, "closed-loop", "coast", coast, self.tol, Fraction(".001"),
                                  10000, 1, 0, scene.windows[0].rational(), io.StringIO())
        self.assertEqual(rows[0]["outcome"], "certified_gap")
        self.assertEqual(ep["outcome"], "physical_collision")
        self.assertAlmostEqual(ep["actual_physical_min_m"], -.4)

    def test_deadline_uses_published_actions_and_preserves_plugin_errors(self):
        scene = read_scene(dict(id="deadline", horizon=1, dt=1., p0=[0, 0], v0=[0, 0], reference=[[0, 0]],
                                robot_radius=.1, radii=[], margin=0, max_accel=1, max_speed=1, truth=[],
                                position_weight=1, accel_weight=1, forecast="recorded",
                                origin=dict(group="deadline", source="test", family="test", interaction="clear"),
                                updates=[dict(centers=[], normals=[])]))
        exact = scene.windows[0].rational()
        for submit, failure_ms, expected in ((True, 101, "complete"), (True, 5, "complete"),
                                             (False, 101, "no_certified_action_at_deadline"),
                                             (False, 5, "method_error")):
            now = 0

            def failing_plugin(case, emit, rng):
                nonlocal now
                now = 1_000_000
                if submit:
                    emit([[0., 0.]])
                now = failure_ms * 1_000_000
                raise RuntimeError("participant failed")

            with self.subTest(submit=submit, failure_ms=failure_ms), patch(
                "mpcbench.collision.trial.perf_counter_ns", side_effect=lambda: now
            ):
                rows, ep = evaluate_scene(scene, "closed-loop", "participant", failing_plugin, self.tol,
                                          Fraction(".001"), 100, 1, 0, exact, io.StringIO())
                self.assertEqual(ep["outcome"], expected)
                self.assertEqual(ep["executed_moves"], int(submit))
                self.assertEqual(ep["method_errors"], 1)
                self.assertEqual(rows[0]["error_ms"], failure_ms)
                self.assertEqual(rows[0]["miss_feasible_deadline"], not submit)

        for submit_again in (False, True):
            now = 0

            def malformed_plugin(case, emit, rng):
                nonlocal now
                now = 5_000_000
                emit([0.])
                now = 110_000_000
                if submit_again:
                    emit([0.])

            with self.subTest(submit_again=submit_again), patch(
                "mpcbench.collision.trial.perf_counter_ns", side_effect=lambda: now
            ):
                rows, ep = evaluate_scene(scene, "closed-loop", "participant", malformed_plugin, self.tol,
                                          Fraction(".001"), 100, 1, 0, exact, io.StringIO())
                self.assertEqual(rows[0]["error_ms"], 110)
                self.assertEqual(ep["outcome"], "no_certified_action_at_deadline")

    def test_reused_plugin_buffer_cannot_change_a_checked_action(self):
        case = self.golden
        buffer = np.array([[4., 0.]])

        def verify_while_participant_reuses_buffer(exact, controls, tol):
            assessment = assess(exact, controls, tol)
            buffer[:] = 0.
            return assessment

        def participant(case, emit, rng):
            emit(buffer)

        with patch("mpcbench.collision.trial.assess", side_effect=verify_while_participant_reuses_buffer):
            row, events, action = trial(case, case.rational(), participant, self.tol, Fraction(".001"), 10000, 0)
        self.assertEqual(row["outcome"], "certified_gap")
        self.assertEqual(events[0]["controls"], [[4., 0.]])
        np.testing.assert_array_equal(action, [4., 0.])

    def test_participant_receives_current_accuracy_and_deadline(self):
        tol = Tolerances(Fraction(1, 200), Fraction(1, 1000), Fraction(1, 128))
        received = []

        def participant(case, emit, rng):
            received.append((case.tolerances, case.epsilon, case.deadline_ms))

        trial(self.golden, self.golden.rational(), participant, tol, Fraction(1, 16), 17.5, 0)
        self.assertEqual(received, [(tol, Fraction(1, 16), 17.5)])
        self.assertIsNone(self.golden.epsilon)

    def test_actual_reference_and_infeasibility_witness(self):
        _, hold = suite("heldout")
        impossible = next(s.windows[0] for s in hold if s.id == "navground-cross-01106")
        self.assertTrue(BoundChecker(impossible, impossible.rational(), self.tol).proves_infeasible())
        # A first relaxation can have a different worst time to the full SOC optimizer.
        c = next(s.windows[0] for s in hold if s.id == "navground-cross-01219")
        row, _, _ = trial(c, c.rational(), full_soc, self.tol, Fraction(".001"), 10000, 1)
        self.assertEqual(row["outcome"], "certified_gap")
        self.assertGreaterEqual(row["verification_qps"], 2)
        for scene in (self.smoke[1], self.smoke[2], self.smoke[3]):
            c = scene.windows[0]
            buf = []
            full_soc(c, buf.append)
            a = assess(c.rational(), buf[0], self.tol)
            self.assertTrue(a.feasible)
            self.assertGreaterEqual(a.physical_min + 1e-7, float(a.projected_min) + c.margin)
            self.assertLessEqual(BoundChecker(c, c.rational(), self.tol).lower(a.worst_times), a.cost)

    def test_cli_plugin_and_matched_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "participant.py"
            path.write_text("from mpcbench.collision.baselines import exchange as solve_collision\n", encoding="utf-8")
            out = Path(tmp) / "run"
            cmd = [sys.executable, "-m", "mpcbench", "--experiment", "collision-smoke", "--scenario",
                   "analytic-midstep", "--plugin", str(path), "--method", "participant", "--method", "nodes",
                   "--method", "safe-1", "--repeat", "2", "--out", str(out)]
            subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT, timeout=60)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["replay_trials"], 8)
            with (out / "trials.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                self.assertEqual(row["case_status"], "witnessed_feasible")
                if row["method"] == "nodes":
                    self.assertEqual(row["miss_between_nodes"], "True")
                    self.assertEqual(row["paired_gap_speedup"], "")
                elif row["method"] == "safe-1":
                    self.assertEqual(row["outcome"], "false_infeasible")
                else:
                    self.assertGreater(float(row["paired_gap_speedup"]), 0)
            with (out / "summary.csv").open(newline="", encoding="utf-8") as f:
                summary = next(r for r in csv.DictReader(f) if r["scope"] == "all" and r["method"] == "participant")
            self.assertEqual((summary["scenes"], summary["paired_trials"]), ("1", "2"))
            self.assertEqual(summary["speedup_ci_low"], "")
        low, high = rate_interval([1]*20, ["family"]*20)
        self.assertLess(low, .9)
        self.assertAlmostEqual(high, 1)
