"""Independent rollout and continuous-time checks for submitted accelerations."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .model import Model, optimize
from .problem import rational_array
from ..scenarios import array


@dataclass(frozen=True)
class Tolerances:
    clearance: Fraction = Fraction("1e-7")  # metres
    speed: Fraction = Fraction("1e-7")      # m/s, per coordinate
    accel: Fraction = Fraction("1e-7")      # m/s², per coordinate


def minimum_quadratic(q0, q1, q2):
    """Return (value, normalized time); works with rational coefficients."""
    best = min((q0, 0), (q0 + q1 + q2, 1))
    if q2 > 0 and -2 * q2 < q1 < 0:
        s = -q1 / (2 * q2)
        best = min(best, (q0 + s * (q1 + s * q2), s))
    return best


def physical_clearance(r0, r1, r2, radii):
    # Squared centre distance is quartic. Its stationary times solve a cubic.
    a, b, c = np.asarray([r0, r1, r2], dtype=float)
    derivative = np.trim_zeros([2 * (c @ c), 3 * (b @ c), b @ b + 2 * (a @ c), a @ b], "f")
    times = [0.0, 1.0]
    if len(derivative) > 1:
        # Evaluating extra real abscissae is harmless near multiple roots.
        times.extend(z.real for z in np.roots(derivative) if 0 < z.real < 1)
    return min(np.linalg.norm(a + s * (b + s * c)) for s in times) - float(radii)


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
    h = case.dt
    positions, speeds = [case.p0], [case.v0]
    cost = Fraction(0)
    for k, acceleration in enumerate(u):
        p = positions[-1] + speeds[-1] * h + acceleration * (h * h / 2)
        speeds.append(speeds[-1] + h * acceleration)
        positions.append(p)
        dp, du = p - case.reference[k], acceleration - case.accel_reference[k]
        cost += case.position_weight * (dp @ dp) + case.accel_weight * (du @ du)

    projected, physical, worst_times, violations, endpoints = [], [], [], [], []
    for obstacle in case.obstacles:
        radii = case.robot_radius + obstacle.radius
        for k, normal in enumerate(obstacle.normals):
            r0 = positions[k] - obstacle.centers[k]
            r1 = h * speeds[k] - (obstacle.centers[k + 1] - obstacle.centers[k])
            r2 = (h * h / 2) * u[k]
            q0, q1, q2 = normal @ r0 - radii - case.margin, normal @ r1, normal @ r2
            qmin, time = minimum_quadratic(q0, q1, q2)
            endpoints.append(min(q0, q0 + q1 + q2))
            pair = len(worst_times)
            worst_times.append(time)
            projected.append(qmin)
            physical.append(physical_clearance(r0, r1, r2, radii))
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
        self.exact = Model(exact_case)
        self.tol = tolerances

    def lower(self, worst_times, target=None):
        # Any sample gives a valid relaxation. Dyadic samples avoid growing
        # denominators when unrelated recorded directions are combined.
        samples = {(i, s) for i, t in enumerate(worst_times) for s in (0, Fraction(float(t)), 1)}
        best = Fraction(0)
        for _ in range(5):
            bound, anchor = self._support_bound(samples)
            best = max(best, bound)
            if target is None or best >= target or anchor is None:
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
        return best

    def _support_bound(self, samples):
        rows = self.exact.linear_rows(sorted(samples), accel_tol=self.tol.accel, speed_tol=self.tol.speed,
                                     clearance_tol=self.tol.clearance)
        guide = optimize(self.numeric, rows, verification=True)
        # The cost is a sum of squares. Zero remains valid if the QP gives no usable guide.
        if str(guide.status) not in {"Solved", "AlmostSolved"}:
            return Fraction(0), None
        if not np.isfinite(guide.x).all() or not np.isfinite(guide.z).all():
            return Fraction(0), None
        anchor = rational_array(guide.x)
        weights = rational_array(np.maximum(guide.z, 0))
        value, gradient = self.exact.cost_and_gradient(anchor)
        constraint_at_anchor = rows[:, :-1] @ anchor + rows[:, -1]
        slope = gradient - rows[:, :-1].T @ weights
        radius = self.exact.case.max_accel + self.tol.accel
        bound = value - weights @ constraint_at_anchor - slope @ anchor - radius * sum(abs(slope))
        return bound, np.asarray(guide.x)

    def proves_infeasible(self):
        """A nonnegative combination of necessary cuts is negative on the entire control box."""
        samples = [(i, Fraction(j, 4)) for i in range(len(self.exact.pairs)) for j in range(5)]
        rows = self.exact.linear_rows(samples, accel_tol=self.tol.accel, speed_tol=self.tol.speed,
                                     clearance_tol=self.tol.clearance)
        guide = optimize(self.numeric, rows, verification=True)
        if str(guide.status) not in {"PrimalInfeasible", "AlmostPrimalInfeasible"} or not np.isfinite(guide.z).all():
            return False
        weights = rational_array(np.maximum(guide.z, 0))
        radius = self.exact.case.max_accel + self.tol.accel
        return weights @ rows[:, -1] + radius * sum(abs(rows[:, :-1].T @ weights)) < 0
