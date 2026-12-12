import unittest
from unittest.mock import patch

import numpy as np

from methods.every_other_step import EveryOtherStep
from methods.lqr_then_qp import LQRThenQP
from mpcbench.api import Decision, Observation
from mpcbench.baselines import LinearMPC, QuadraticProgram
from mpcbench.experiments import DATA
from mpcbench.report import pair_with_baseline, summaries
from mpcbench.runner import run_episode
from mpcbench.scenarios import Scenario, parse_model, read_suite
from mpcbench.trajectory import plan_quality


def scalar_case(initial=0., nodes="future"):
    model = parse_model(dict(A=[[1]], B=[[1]], q=[1], r=[1], q_terminal=[1],
                             x_min=[-1], x_max=[1], u_min=[-2], u_max=[2],
                             dt=.1, state_bounds_at=nodes), 1)
    return Scenario("scalar", model, np.array([initial]), np.array([[0.], [1.], [1.]]),
                    np.zeros((2, 1)), np.full((2, 1), initial))


class ReliableMPCTests(unittest.TestCase):
    def test_lqr_matches_full_mpc_with_changing_preview_and_dense_terminal_cost(self):
        m = parse_model(dict(A=[[1, .2], [0, .9]], B=[[.02], [.2]], q=[2, .5], r=[.4],
                             q_terminal=[[3, -.75], [-.75, 2]], x_min=[-10, None], x_max=[10, 10],
                             u_min=[-10], u_max=[10], dt=.2), 5)
        fast, full = LQRThenQP(m), LinearMPC(m)
        rng = np.random.default_rng(7)
        refs = rng.normal(0, .2, (6, 2))
        for i, target in enumerate((refs, refs, -refs)):
            obs = Observation(i, np.array([.15 * i, -.1]), target)
            actual, baseline = fast.act(obs), full.act(obs)
            self.assertEqual((actual.status, actual.solver_calls), ("lqr", 0))
            np.testing.assert_allclose(actual.plan, baseline.plan, atol=1e-7)
            self.assertAlmostEqual(plan_quality(m, obs, actual)[0], plan_quality(m, obs, baseline)[0])

    def test_state_constraint_requires_qp_and_horizon_one_replans(self):
        m = scalar_case().model
        ref = np.array([[0.], [6.]])
        fast, alternate = LQRThenQP(m), EveryOtherStep(m)
        for k, target in enumerate((ref, -ref)):
            obs = Observation(k, np.zeros(1), target)
            for method in (fast, alternate):
                result = method.act(obs)
                self.assertGreaterEqual(result.solver_calls, 1)
                self.assertAlmostEqual(result.action[0], 1 if k == 0 else -1, places=6)

    def test_failed_optimizer_and_inadmissible_plan_trigger_counted_same_qp_recovery(self):
        case = scalar_case()
        obs = Observation(0, case.initial, case.preview(0))
        for primary in ((None, "maximum iterations reached", 17), ([0, 3, 3], "solved", 8)):
            method = LinearMPC(case.model)
            with patch.object(QuadraticProgram, "solve_osqp", return_value=primary):
                first, second = method.act(obs), method.act(obs)
            self.assertAlmostEqual(first.action[0], .5, places=6)
            self.assertEqual([a["backend"] for a in first.attempts], ["osqp", "clarabel"])
            self.assertEqual(first.solver_calls, 2)
            self.assertEqual(first.iterations, sum(a["iterations"] for a in first.attempts))
            self.assertEqual([a["backend"] for a in second.attempts], ["clarabel"])
            if primary[0] is not None:
                self.assertIn("rejected", first.attempts[0])

    def test_truly_infeasible_episode_retains_both_solver_statuses(self):
        case = scalar_case(initial=3., nodes="all")
        row, events = run_episode(case, "full", lambda m, r: LinearMPC(m), "closed-loop", 0, 1e4)
        self.assertEqual((row["status"], row["steps_completed"], row["failed_step"]), ("failed", 0, 0))
        self.assertIsNone(row["cost"])
        self.assertEqual(row["total_solver_calls"], 2)
        self.assertEqual([a["backend"] for a in events[0]["attempts"]], ["osqp", "clarabel"])
        self.assertIn("infeasible", row["error"].lower())

    def test_previously_failing_cases_against_independent_reference(self):
        _, cases = read_suite(DATA / "external-heldout.json")
        ids = {"caesar-springMass-v1", "caesar-doubleInvertedPendulum-v3", "caesar-robotArm-v2",
               "caesar-tripleInvertedPendulum-v1", "caesar-tripleInvertedPendulum-v2", "caesar-tripleInvertedPendulum-v3"}
        self.assertEqual({s.id for s in cases} & ids, ids)
        for case in (c for c in cases if c.id in ids):
            with self.subTest(case=case.id):
                obs = Observation(0, case.initial, case.preview(0))
                decision = LinearMPC(case.model).act(obs)
                value, admissible = plan_quality(case.model, obs, decision)
                self.assertTrue(admissible)
                np.testing.assert_allclose(value, case.replay_plan_costs[0], rtol=2e-6, atol=1e-6)

    def test_device_conversion_errors_system_exit_and_masked_actions_are_episode_failures(self):
        class InvalidArray:
            def __array__(self, dtype=None, copy=None):
                raise RuntimeError("device unavailable")

        class Quits:
            def act(self, obs):
                raise SystemExit(0)

        for action in (InvalidArray(), np.ma.array([1.], mask=[True]), np.array([np.complex128(1+2j)], dtype=object)):
            class Returns:
                def act(self, obs):
                    return action

            row, _ = run_episode(scalar_case(), "invalid", lambda m, r: Returns(), "replay", 1, 200)
            self.assertEqual(row["status"], "failed")
        row, _ = run_episode(scalar_case(), "quits", lambda m, r: Quits(), "replay", 1, 200)
        self.assertIn("SystemExit", row["error"])

    def test_account_for_offline_qp_work(self):
        class Precomputed:
            setup_solver_calls = 2
            setup_iterations = 12

            def act(self, obs):
                return Decision(np.zeros(1), solver_calls=0, iterations=0)

        row, _ = run_episode(scalar_case(), "pre", lambda m, rng: Precomputed(), "closed-loop", 1, 1000)
        self.assertEqual((row["solver_calls"], row["setup_solver_calls"], row["total_solver_calls"]), (0, 2, 2))
        self.assertEqual(row["total_iterations"], 12)

    def test_deadline_includes_materialization_of_a_deferred_action(self):
        clock = [0]

        class Deferred:
            def __array__(self, dtype=None, copy=None):
                clock[0] += 7_000_000
                return np.zeros(1, dtype=dtype)

        class Controller:
            def act(self, obs):
                return Deferred()

        with patch("mpcbench.runner.perf_counter_ns", side_effect=lambda: clock[0]):
            row, steps = run_episode(scalar_case(), "lazy", lambda m, r: Controller(), "replay", 1, 1)
        self.assertEqual([s["wall_ms"] for s in steps], [7, 7])
        self.assertEqual(row["deadline_misses"], 2)

    def test_failed_or_constraint_violating_experiments_cannot_win_timing_comparison(self):
        template, _ = run_episode(scalar_case(), "ref", lambda m, r: LinearMPC(m), "closed-loop", 5, 1000)
        rows = []
        for repeat, duration, status, within in [(1, .1, "failed", False), (2, 1., "complete", False),
                                                  (3, 10., "complete", True)]:
            rows.append(dict(template, repeat=repeat, method="mpc-warm", total_controller_ms=20.))
            rows.append(dict(template, repeat=repeat, method="candidate", status=status, within_limits=within,
                             total_controller_ms=duration))
        pair_with_baseline(rows)
        self.assertEqual([r["paired_speedup"] for r in rows if r["method"] == "candidate"], [None, None, 2.])
        summary = next(s for s in summaries(rows, {}) if s["method"] == "candidate")
        self.assertEqual((summary["paired"], summary["median_total_controller_ms"]), (1, 5.5))
