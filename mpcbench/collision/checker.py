"""Independent rollout and continuous-time checks for submitted accelerations."""

from dataclasses import dataclass
from fractions import Fraction
from math import copysign, hypot, sqrt, ulp

import numpy as np
from scipy.optimize import brentq

from .model import Model, optimize
from .problem import Tolerances, rational_array
from ..scenarios import array


def minimum_quadratic(q0, q1, q2):
    """Return (value, normalized time); works with rational coefficients."""
    if q2 > 0 and -2 * q2 < q1 < 0:
        s = -q1 / (2 * q2)
        return q0 + q1 * s / 2, s
    return min((q0, 0), (q0 + q1 + q2, 1))


def physical_clearance(r0, r1, r2, radii):
    """Minimum surface gap of a quadratic relative trajectory on [0, 1]."""
    ax, ay = map(float, r0)
    bx, by = map(float, r1)
    cx, cy = map(float, r2)
    scale = max(abs(ax), abs(ay), abs(bx), abs(by), abs(cx), abs(cy))
    if not scale:
        return -float(radii)
    ax, ay, bx, by, cx, cy = (v / scale for v in (ax, ay, bx, by, cx, cy))

    def distance(s):
        return hypot(ax + s * (bx + s * cx), ay + s * (by + s * cy))

    # Half the derivative of squared distance. Work on the time interval
    # directly: an almost straight trajectory can have enormous exterior roots.
    d0 = ax * bx + ay * by
    d1 = bx * bx + by * by + 2 * (ax * cx + ay * cy)
    d2 = 3 * (bx * cx + by * cy)
    d3 = 2 * (cx * cx + cy * cy)
    if d2 == d3 == 0:
        s = min(1., max(0., -d0 / d1)) if d1 > 0 else 0.
        return scale * min(distance(s), distance(1.)) - float(radii)

    def derivative(s):
        # Evaluating r·r' also avoids cancellation of the cubic coefficients
        # close to a tangency or a centre crossing.
        return ((ax + s * (bx + s * cx)) * (bx + 2 * s * cx)
                + (ay + s * (by + s * cy)) * (by + 2 * s * cy))

    # Extrema partition the cubic into monotone pieces. The quadratic formula
    # below obtains the smaller root from the product of the two roots.
    a, b, c = 3 * d3, 2 * d2, d1
    largest = max(abs(a), abs(b), abs(c))
    a, b, c = a / largest, b / largest, c / largest
    cuts = [0., 1.]
    if a == 0:
        if b:
            cuts.append(-c / b)
    else:
        discriminant = b * b - 4 * a * c
        if discriminant >= 0:
            q = -.5 * (b + copysign(sqrt(discriminant), b))
            if q:
                cuts.extend((q / a, c / q))
    cuts = sorted(s for s in cuts if 0 <= s <= 1)
    best = min(distance(s) for s in cuts)
    lo, left = cuts[0], derivative(cuts[0])
    for hi in cuts[1:]:
        right = derivative(hi)
        if left < 0 < right:
            root = brentq(derivative, lo, hi, xtol=ulp(0.), maxiter=1100)
            best = min(best, distance(root))
        lo, left = hi, right
    return scale * best - float(radii)


def _rollout(case, u):
    """Exact state and interval displacements for a binary64 control sequence."""
    h = case.dt
    p = np.empty((len(u) + 1, 2), dtype=object)
    v = np.empty_like(p)
    p[0], v[0] = case.p0, case.v0
    linear = np.empty_like(u)
    quadratic = (h * h / 2) * u
    for k in range(len(u)):
        linear[k] = h * v[k]
        p[k + 1] = p[k] + linear[k] + quadratic[k]
        v[k + 1] = v[k] + h * u[k]
    return p, v, linear, quadratic


@dataclass
class Assessment:
    feasible: bool
    cost: Fraction
    projected_min: Fraction | None
    physical_min: float | None
    accel_excess: Fraction
    speed_excess: Fraction
    worst_times: list
    violations: list
    endpoint_min: Fraction | None


def assess(case, controls, tol):
    """case is rational. Integrate the controls directly, independent of the solvers' matrices."""
    raw = array(controls, "accelerations", (case.horizon, 2))
    u = rational_array(raw)
    positions, speeds, linear, quadratic = _rollout(case, u)
    du = (u - case.accel_reference).ravel()
    cost = case.accel_weight * (du @ du)
    if case.position_weight:
        dp = (positions[1:] - case.reference).ravel()
        cost += case.position_weight * (dp @ dp)

    projected, physical, worst_times, violations, endpoints = [], [], [], [], []
    for obstacle in case.obstacles:
        radii = case.robot_radius + obstacle.radius
        for k, normal, start, end in obstacle.pieces():
            r0 = positions[k] - start
            q0 = normal @ r0 - radii - case.margin
            if end is None:
                q1 = q2 = 0
                distance = hypot(*r0) - float(radii)
            else:
                r1, r2 = linear[k] - (end - start), quadratic[k]
                q1, q2 = normal @ r1, normal @ r2
                distance = None if obstacle.wall else physical_clearance(r0, r1, r2, radii)
            qmin, time = minimum_quadratic(q0, q1, q2)
            endpoints.append(min(q0, q0 + q1 + q2))
            pair = len(worst_times)
            worst_times.append(time)
            projected.append(qmin)
            physical.append(float(qmin + case.margin) if obstacle.wall else distance)
            if qmin < -tol.clearance:
                violations.append((pair, float(time)))

    accel_excess = max(Fraction(0), max(abs(u).flat) - case.max_accel)
    speed_excess = max(Fraction(0), np.max(np.abs(speeds)) - case.max_speed)
    feasible = not violations and accel_excess <= tol.accel and speed_excess <= tol.speed
    return Assessment(feasible, cost, min(projected, default=None), min(physical, default=None),
                      accel_excess, speed_excess, worst_times, violations, min(endpoints, default=None))


class BoundChecker:
    """Lower bound for the full, tolerance-defined problem from a supporting QP.

    The QP supplies approximate multipliers. Weak duality and the finite
    control box turn any nonnegative multipliers into a valid lower bound.
    All arithmetic deciding the bound is rational, including stationarity error.
    """

    def __init__(self, case, exact_case, tolerances):
        self.numeric = Model(case)
        self.case = exact_case
        self.tol = tolerances
        self.radius = exact_case.max_accel + tolerances.accel
        self.speed_limit = exact_case.max_speed + tolerances.speed
        self._support_cache = {}
        self._best = Fraction(0)
        ref, aref = exact_case.reference.ravel(), exact_case.accel_reference.ravel()
        self._reference_cost = exact_case.position_weight * (ref @ ref) + exact_case.accel_weight * (aref @ aref)
        self._pairs = []
        for obstacle in exact_case.obstacles:
            separation = exact_case.robot_radius + obstacle.radius + exact_case.margin - tolerances.clearance
            for k, normal, first, last in obstacle.pieces():
                start = normal @ first + separation
                motion = normal @ (last - first) if last is not None else 0
                self._pairs.append((k, normal, start, motion, last is not None))

    def lower(self, worst_times, target=None):
        # Any sample gives a valid relaxation. Dyadic samples avoid growing
        # denominators when unrelated recorded directions are combined.
        if target is not None and self._best >= target:
            return self._best
        samples = set()
        for i, time in enumerate(worst_times):
            s = Fraction(float(time))
            if not 0 <= s <= 1:
                raise ValueError("the time of a necessary cut must be in [0, 1]")
            samples.update(((i, 0), (i, s), (i, 1)))
        for _ in range(5):
            key = tuple(sorted(samples))
            proof = self._support_cache.get(key)
            if proof is None:
                bound, anchor = self._support_bound(key)
                if anchor is not None:
                    self._support_cache[key] = (bound, anchor)
            else:
                bound, anchor = proof
            self._best = max(self._best, bound)
            if target is None or self._best >= target or anchor is None:
                break
            # The relaxation can have a different worst time to the incumbent.
            # Add only necessary cuts; a primal relaxation value is never used as L.
            coefficients = self.numeric.pairs @ np.r_[anchor, 1.]
            cuts = set()
            for i, (q0, q1, q2) in enumerate(coefficients):
                value, time = minimum_quadratic(q0, q1, q2)
                if value < -float(self.tol.clearance) - 1e-10:
                    cuts.add((i, Fraction(float(time))))
            if not cuts - samples:
                break
            samples.update(cuts)
        return self._best

    def _guide(self, samples):
        rows = self.numeric.linear_rows([(i, float(s)) for i, s in samples], accel_tol=float(self.tol.accel),
                                        speed_tol=float(self.tol.speed), clearance_tol=float(self.tol.clearance))
        return optimize(self.numeric, rows, verification=True)

    def _affine_minimum(self, samples, raw_weights, anchor=None):
        """Minimize the objective tangent minus the weighted cuts on the control box.

        Accumulate affine coefficients on each local position, speed and control.
        Substitute the dynamics backwards once, without dense rational Jacobians.
        Omitting the tangent computes min(-sum(weight * cut)) for infeasibility.
        """
        case = self.case
        n, h = case.horizon, case.dt
        half_h2 = h * h / 2
        weights = rational_array(np.maximum(raw_weights, 0))
        # Model.linear_rows orders each box as all positive then all negative rows.
        speed_start = 4 * n
        samples_start = speed_start + 4 * (n + 1)
        accel_weights = weights[:speed_start].reshape(2, n, 2)
        speed_weights = weights[speed_start:samples_start].reshape(2, n + 1, 2)
        accel = accel_weights[1] - accel_weights[0]
        speed = speed_weights[1] - speed_weights[0]
        position = np.zeros_like(speed)
        constant = -self.radius * sum(accel_weights.flat) - self.speed_limit * sum(speed_weights.flat)

        if anchor is not None:
            u = rational_array(anchor).reshape(n, 2)
            p = _rollout(case, u)[0][1:]
            # Tangent to |z-r|² at y is 2(y-r)·z + |r|² - |y|².
            constant += self._reference_cost - case.accel_weight * (u.ravel() @ u.ravel())
            accel += (2 * case.accel_weight) * (u - case.accel_reference)
            if case.position_weight:
                constant -= case.position_weight * (p.ravel() @ p.ravel())
                position[1:] = (2 * case.position_weight) * (p - case.reference)

        # Each pair has one normal and a quadratic in time. Its weighted sum
        # uses only the zeroth, first and second time moments of the multipliers.
        moments = {}
        for (pair, s), w in zip(samples, weights[samples_start:], strict=True):
            if w:
                sums = moments.setdefault(pair, [0, 0, 0])
                sums[0] += w
                if s:
                    ws = w * s
                    sums[1] += ws
                    sums[2] += ws * s
        for pair, (w0, w1, w2) in moments.items():
            k, normal, start, motion, interval = self._pairs[pair]
            constant += w0 * start + w1 * motion
            position[k] -= w0 * normal
            if interval:
                speed[k] -= (h * w1) * normal
                accel[k] -= (half_h2 * w2) * normal

        for k in reversed(range(n)):
            p_next, v_next = position[k + 1], speed[k + 1]
            accel[k] += half_h2 * p_next + h * v_next
            speed[k] += h * p_next + v_next
            position[k] += p_next
        constant += position[0] @ case.p0 + speed[0] @ case.v0
        return constant - self.radius * sum(abs(accel).flat)

    def _support_bound(self, samples):
        guide = self._guide(samples)
        # The cost is a sum of squares. Zero remains valid if the QP gives no usable guide.
        if str(guide.status) not in {"Solved", "AlmostSolved"}:
            return Fraction(0), None
        if not np.isfinite(guide.x).all() or not np.isfinite(guide.z).all():
            return Fraction(0), None
        return self._affine_minimum(samples, guide.z, guide.x), np.asarray(guide.x)

    def proves_infeasible(self):
        """A nonnegative combination of necessary cuts is negative on the entire control box."""
        samples = [(i, Fraction(j, 4)) for i in range(len(self._pairs)) for j in range(5)]
        guide = self._guide(samples)
        if str(guide.status) not in {"PrimalInfeasible", "AlmostPrimalInfeasible"} or not np.isfinite(guide.z).all():
            return False
        return self._affine_minimum(samples, guide.z) > 0
