import io
import unittest
from dataclasses import replace
from fractions import Fraction
from heapq import heappop, heappush
from math import comb, sqrt
from unittest.mock import patch

import numpy as np

from mpcbench.collision.benchmark import evaluate_scene
from mpcbench.collision.checker import BoundChecker, Tolerances, assess, physical_clearance
from mpcbench.collision.model import Model, optimize
from mpcbench.collision.problem import rational_array, read_case, read_scene


def distance_bounds(a, b, c):
    """Bound min |a + bs + cs²| by subdividing its squared Bernstein polynomial."""
    a, b, c = (rational_array(v) for v in (a, b, c))
    control_points = (a, a + b / 2, a + b + c)
    coefficients = tuple(
        sum(comb(2, i) * comb(2, k - i) * (control_points[i] @ control_points[k - i])
            for i in range(3) if 0 <= k - i <= 2) / comb(4, k)
        for k in range(5)
    )
    best = min(coefficients[0], coefficients[-1])  # exact squared distance at a sampled point
    queue = [(min(coefficients), coefficients)]
    while True:
        lower, row = heappop(queue)
        lo, hi = sqrt(max(0, lower)), sqrt(best)
        if hi - lo <= 2e-8:
            return lo, hi
        left, right = [row[0]], [row[-1]]
        while len(row) > 1:
            row = tuple((x + y) / 2 for x, y in zip(row, row[1:]))
            left.append(row[0])
            right.append(row[-1])
        best = min(best, row[0])
        for half in (tuple(left), tuple(reversed(right))):
            heappush(queue, (min(half), half))


class CollisionCertificateTests(unittest.TestCase):
    def test_physical_minimum_against_independent_bernstein_bounds(self):
        rng = np.random.default_rng(20261212)
        for i in range(1200):
            a, b, c = rng.normal(size=(3, 2))
            if i % 3 == 0:
                c *= 10. ** -rng.integers(1, 270)
            if i % 12 == 0:
                a = -rng.uniform(.01, .99) * b
            radius = rng.uniform(0, .8)
            low, high = distance_bounds(a, b, c)
            actual = physical_clearance(a, b, c, radius) + radius
            with self.subTest(path=i):
                self.assertGreaterEqual(actual, low - 5e-14)
                self.assertLessEqual(actual, high + 5e-14)

    def test_almost_straight_crossing(self):
        for curvature in (0., 1e-32, -1e-32, 1e-155):
            with self.subTest(curvature=curvature):
                gap = physical_clearance([-.5, 0], [1, 0], [curvature, 0], .2)
                self.assertAlmostEqual(gap, -.2, places=14)

        scene = read_scene(dict(
            id="crossing", horizon=1, dt=.5, p0=[0, 0], v0=[0, 0], reference=[[0, 0]],
            robot_radius=.2, radii=[.2], margin=0, max_accel=2, max_speed=2,
            position_weight=1, accel_weight=1, forecast="updated-velocity",
            origin=dict(source="test", group="one", family="test", interaction="crossing"),
            updates=[dict(centers=[[[-1, 0], [-1, 0]]], normals=[[[1, 0]]])],
            truth=[[[-1, 0], [1, 0]]],
        ))

        def coast(case, emit, rng):
            emit([[1e-31, 0]])

        rows, episode = evaluate_scene(scene, "closed-loop", "coast", coast, Tolerances(), Fraction(".001"),
                                       10000, 1, 1, scene.windows[0].rational(), io.StringIO())
        self.assertEqual(rows[0]["outcome"], "certified_gap")
        self.assertEqual(episode["outcome"], "physical_collision")
        self.assertAlmostEqual(episode["actual_physical_min_m"], -.4)

    def test_tangency_and_multiple_extrema(self):
        # x=(s-.5)^2 gives a triple stationary root and a tangency at s=.5.
        self.assertAlmostEqual(physical_clearance([.25, .25], [-1, 0], [1, 0], .25), 0.)
        # x=(s-.25)(s-.75), y=.1(s-t). Only one of the two valleys reaches zero.
        for t in (.25, .75):
            self.assertAlmostEqual(physical_clearance([.1875, -.1*t], [-1, .1], [1, 0], .4), -.4)
        self.assertEqual(physical_clearance([0, 0], [0, 0], [0, 0], .4), -.4)

    def test_exact_cost_and_three_admission_boundaries(self):
        case = read_case(dict(
            id="boundary", dt=1, p0=[0, 0], v0=[0, 0], reference=[[0, 0]],
            position_weight=2, accel_weight=3, max_speed=1, max_accel=1,
            robot_radius=.25, margin=0,
            obstacles=[dict(radius=.75, centers=[[-.875, 0], [-.875, 0]], normals=[[1, 0]])],
        )).rational()
        limit = Fraction(1, 8)
        tol = Tolerances(clearance=limit, speed=limit, accel=limit)
        accepted = assess(case, [[1.125, 0]], tol)
        self.assertTrue(accepted.feasible)
        self.assertEqual(accepted.projected_min, -tol.clearance)
        self.assertEqual(accepted.speed_excess, tol.speed)
        self.assertEqual(accepted.accel_excess, tol.accel)
        self.assertEqual(accepted.cost, 2 * Fraction(9, 16)**2 + 3 * Fraction(9, 8)**2)
        over_limit = [[np.nextafter(1.125, np.inf), 0]]
        self.assertFalse(assess(replace(case, max_speed=2), over_limit, tol).feasible)
        self.assertFalse(assess(replace(case, max_accel=2), over_limit, tol).feasible)
        outside = replace(case, p0=rational_array([np.nextafter(0., -np.inf), 0]))
        self.assertFalse(assess(outside, [[1.125, 0]], tol).feasible)

    def test_local_dual_accumulation_matches_exact_condensed_matrices(self):
        case = read_case(dict(
            id="affine", dt=.3, p0=[.5, -.2], v0=[.4, .15], reference=[[.3, .7], [.8, -.1]],
            accel_reference=[[.2, -.1], [.1, -.3]], position_weight=2, accel_weight=3,
            max_speed=2, max_accel=1.5, robot_radius=.2, margin=.02,
            obstacles=[
                dict(radius=.4, centers=[[-1, .3], [-.8, .2], [-.9, -.1]], normals=[[.6, .8], [0, 1]]),
                dict(radius=.25, centers=[[1, -.4], [.9, -.3], [.8, .1]], normals=[[-1, 0], [-.8, .6]]),
            ],
        ))
        exact = case.rational()
        tol = Tolerances(Fraction(1, 997), Fraction(7, 1019), Fraction(2, 701))
        checker = BoundChecker(case, exact, tol)
        dense = Model(exact)
        samples = [(i, s) for i in range(len(dense.pairs)) for s in (0, Fraction(3, 8), 1)]
        rows = dense.linear_rows(samples, accel_tol=tol.accel, speed_tol=tol.speed, clearance_tol=tol.clearance)
        rng = np.random.default_rng(42)
        raw_weights = rng.normal(size=len(rows))
        weights = rational_array(np.maximum(raw_weights, 0))
        for anchor in (None, rng.normal(size=dense.dim)):
            constant, slope = -(weights @ rows[:, -1]), -(rows[:, :-1].T @ weights)
            if anchor is not None:
                x = rational_array(anchor)
                value, gradient = dense.cost_and_gradient(x)
                constant += value - gradient @ x
                slope += gradient
            expected = constant - (exact.max_accel + tol.accel) * sum(abs(slope))
            self.assertEqual(checker._affine_minimum(samples, raw_weights, anchor), expected)

    def test_same_support_is_verified_once_per_checker(self):
        case = read_case(dict(
            id="midstep", dt=.5, p0=[1.02, 0], v0=[-.4, 0], reference=[[1.02, 0]], accel_reference=[[1.6, 0]],
            position_weight=0, accel_weight=1, max_speed=3, max_accel=6, robot_radius=.25, margin=0,
            obstacles=[dict(radius=.75, centers=[[0, 0], [0, 0]], normals=[[1, 0]])],
        ))
        exact, tol = case.rational(), Tolerances()
        suboptimal = assess(exact, [[4.2, 0]], tol)
        cheaper = assess(exact, [[3.99999, 0]], tol)
        self.assertTrue(cheaper.feasible)
        target = suboptimal.cost - Fraction(".001")
        checker = BoundChecker(case, exact, tol)
        with patch("mpcbench.collision.checker.optimize", wraps=optimize) as guide:
            bound = checker.lower(suboptimal.worst_times, target)
            calls = guide.call_count
            self.assertGreater(calls, 0)
            self.assertGreater(bound, Fraction("5.7598"))
            self.assertLessEqual(bound, cheaper.cost)
            self.assertEqual(checker.lower(suboptimal.worst_times, target), bound)
            self.assertEqual(guide.call_count, calls)
            fresh = BoundChecker(case, exact, tol)
            self.assertEqual(fresh.lower(suboptimal.worst_times, target), bound)
            self.assertEqual(guide.call_count, 2 * calls)
