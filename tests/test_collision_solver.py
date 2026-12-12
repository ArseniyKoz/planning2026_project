import unittest
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

from methods.adaptive_intervals import solve_collision
from mpcbench.collision.baselines import full_soc
from mpcbench.collision.checker import Tolerances, assess
from mpcbench.collision.model import Model, optimize
from mpcbench.collision.problem import read_case, read_suite
from mpcbench.collision.trial import Feedback, trial
from mpcbench.experiments import DATA


class CollisionSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, scenes = read_suite(DATA / "collision" / "smoke.json.gz")
        cls.analytic = next(s.windows[0] for s in scenes if s.id == "analytic-midstep")

    def evaluate(self, case, epsilon=".001", tol=Tolerances()):
        row, events, _ = trial(case, case.rational(), full_soc, tol, Fraction(epsilon), 10000, 1)
        return row, events

    def test_adaptive_checks_the_requested_gap_after_finding_a_feasible_plan(self):
        epsilon = Fraction("1e-5")
        row, events, _ = trial(self.analytic, self.analytic.rational(), solve_collision,
                               Tolerances(), epsilon, 10000, 1)
        feasible = [event for event in events if event["feasible"]]
        self.assertGreater(feasible[0]["U"] - feasible[0]["L"], float(epsilon))
        self.assertEqual(row["outcome"], "certified_gap")
        self.assertLessEqual(row["gap"], float(epsilon))
        self.assertGreaterEqual(len(feasible), 2)

    def test_adaptive_uses_all_three_declared_tolerances(self):
        tol = Tolerances(clearance=Fraction("1e-7"), speed=Fraction("2e-6"), accel=Fraction("3e-6"))
        for overlap, expected in ((5e-8, "certified_gap"), (5e-7, "reported_infeasible")):
            with self.subTest(overlap=overlap):
                position = [1. - overlap, 0.]
                case = read_case(dict(
                    id="contact", dt=1, p0=position, v0=[0, 0], reference=[position],
                    position_weight=1, accel_weight=1, max_speed=1, max_accel=1, robot_radius=.25, margin=0,
                    obstacles=[dict(radius=.75, centers=[[0, 0], [0, 0]], normals=[[1, 0]])],
                ))
                row, _, _ = trial(case, case.rational(), solve_collision, tol, Fraction(".001"), 10000, 1)
                self.assertEqual(row["outcome"], expected)

        # Both speed and acceleration bounds are active. A nominal optimum misses this objective gap.
        case = read_case(dict(
            id="active-box", dt=1, p0=[0, 0], v0=[0, 0], reference=[[0, 0]], accel_reference=[[2, 0]],
            position_weight=0, accel_weight=10000, max_speed=1.0000005, max_accel=1, robot_radius=0,
            margin=0, obstacles=[],
        ))
        row, events, _ = trial(case, case.rational(), solve_collision, tol, Fraction(".001"), 10000, 1)
        self.assertEqual(row["outcome"], "certified_gap")
        best = min((event for event in events if event["feasible"]), key=lambda event: event["cost"])
        self.assertGreater(best["accel_excess"], 0)
        self.assertLessEqual(best["accel_excess"], float(tol.accel))
        self.assertGreater(best["speed_excess"], 0)
        self.assertLessEqual(best["speed_excess"], float(tol.speed))

    def test_reference_preserves_nominal_certificates_and_reaches_tighter_gap(self):
        nominal, events = self.evaluate(self.analytic)
        self.assertEqual(nominal["outcome"], "certified_gap")
        self.assertEqual((nominal["common_socps"], len(events)), (1, 1))
        collected = []
        full_soc(self.analytic, collected.append)
        self.assertEqual(len(collected), 1)
        np.testing.assert_array_equal(collected[0], events[0]["controls"])

        tight, events = self.evaluate(self.analytic, ".00001")
        self.assertEqual(tight["outcome"], "certified_gap")
        self.assertLessEqual(tight["gap"], 1e-5)
        self.assertLess(tight["U"], nominal["U"] - 8e-5)
        self.assertGreaterEqual(tight["common_socps"], 2)
        self.assertEqual(tight["common_socps"], len(events))
        self.assertTrue(events[-1]["feasible"])

    def test_relaxed_clearance_rescues_an_initial_contact_within_tolerance(self):
        custom = Tolerances(clearance=Fraction(".0002"))
        for overlap, tol, expected in ((5e-8, Tolerances(), "certified_gap"),
                                       (1e-4, Tolerances(), "reported_infeasible"),
                                       (1e-4, custom, "certified_gap")):
            with self.subTest(overlap=overlap, clearance=tol.clearance):
                position = [1. - overlap, 0.]
                case = read_case(dict(
                    id="contact", dt=1, p0=position, v0=[0, 0], reference=[position],
                    position_weight=1, accel_weight=1, max_speed=1, max_accel=1, robot_radius=.25, margin=0,
                    obstacles=[dict(radius=.75, centers=[[0, 0], [0, 0]], normals=[[1, 0]])],
                ))
                row, events = self.evaluate(case, tol=tol)
                self.assertEqual(row["outcome"], expected)
                self.assertEqual(row["common_socps"], 2)
                self.assertEqual(assess(case.rational(), [[0, 0]], tol).feasible, any(e["feasible"] for e in events))

    def test_relaxed_reference_uses_both_speed_and_acceleration_tolerances(self):
        case = read_case(dict(
            id="active-box", dt=1, p0=[0, 0], v0=[0, 0], reference=[[0, 0]], accel_reference=[[2, 0]],
            position_weight=0, accel_weight=10000, max_speed=1, max_accel=1, robot_radius=0, margin=0, obstacles=[],
        ))
        row, events = self.evaluate(case)
        self.assertEqual(row["outcome"], "certified_gap")
        self.assertEqual(row["common_qps"], 2)
        self.assertGreater(events[-1]["accel_excess"], 0)
        self.assertGreater(events[-1]["speed_excess"], 0)
        self.assertLessEqual(row["gap"], .001)

    def test_infeasible_interior_attempt_cannot_establish_infeasibility(self):
        infeasible = SimpleNamespace(status="PrimalInfeasible")
        rejected = SimpleNamespace(status="Solved", x=[0., 0.], r_prim=1e-10)
        with patch("mpcbench.collision.baselines.optimize", side_effect=[infeasible, rejected, infeasible]):
            status = full_soc(self.analytic, lambda _: Feedback(False, False, ()))
        self.assertEqual(status, "numerical_rejection")

    def test_dynamics_cost_and_separation_are_invariant_to_a_large_map_origin(self):
        case = read_case(dict(
            id="translate", dt=1, p0=[0, 0], v0=[1, 0], reference=[[0, 0]], position_weight=1, accel_weight=.01,
            max_speed=5, max_accel=5, robot_radius=.25, margin=.03125,
            obstacles=[dict(radius=.25, centers=[[-4, 2], [-2, 2]], normals=[[1, 0]])],
        ))
        shift = np.array([2.**53, -(2.**53)])
        translated = replace(case, p0=case.p0 + shift, reference=case.reference + shift,
                             obstacles=tuple(replace(o, centers=o.centers + shift) for o in case.obstacles))
        local, distant = Model(case), Model(translated)
        np.testing.assert_array_equal(local.error, distant.error)
        np.testing.assert_array_equal(local.pairs, distant.pairs)
        for c in (case, translated):
            row, events = self.evaluate(c)
            self.assertEqual(row["outcome"], "certified_gap")
            self.assertAlmostEqual(events[0]["controls"][0][0], -1 / .52, places=7)
            self.assertAlmostEqual(row["U"], 1 / 26, places=12)

    def test_sparse_slacks_match_scalar_and_lorentz_constraints_and_reuse_objective(self):
        model = Model(replace(self.analytic, obstacles=self.analytic.obstacles * 3))
        samples = model.linear_rows([(1, .25)])
        original_pairs = model.pairs.copy()
        pairs = (0, 2)
        with patch("mpcbench.collision.model.clarabel.DefaultSolver") as solver, \
                patch.object(model, "objective_matrices", wraps=model.objective_matrices) as objective:
            optimize(model, samples)
            optimize(model, samples, exact_pairs=reversed(pairs))
            optimize(model, samples, exact_pairs=pairs, clearance_tol=.125)
        self.assertEqual(objective.call_count, 1)
        hessian, cost, matrix, rhs, cones, _ = solver.call_args.args
        self.assertIs(solver.call_args_list[1].args[0], hessian)
        np.testing.assert_array_equal(model.pairs, original_pairs)
        self.assertTrue(sparse.isspmatrix_csc(matrix))
        self.assertEqual(matrix[:, model.dim:].nnz, 3 * len(pairs))
        self.assertEqual(len(cones), 1 + len(pairs))
        u, z = np.array([2., -.5]), np.array([.25, .75])
        affine = np.r_[u, 1.]
        scalars = list(samples @ affine)
        lorentz = []
        for pair, aux in zip(pairs, z):
            q0, q1, q2 = model.pairs[pair] @ affine
            start = q0 + .125
            middle = start + q1 / 2
            end = start + q1 + q2
            scalars.extend((aux, aux + middle))
            lorentz.extend((start + end, 2 * aux, start - end))
        np.testing.assert_allclose(rhs - matrix @ np.r_[u, z], scalars + lorentz)
        self.assertEqual(cost.shape, (model.dim + len(pairs),))
