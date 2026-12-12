"""Condense the double integrator onto the 2N acceleration variables.

An affine row stores its constant in the last column. A linear constraint
requires the row's value to be nonnegative.
"""

from contextvars import ContextVar

import clarabel
import numpy as np
from scipy import sparse


SOLVER_SETTINGS = {"verbose": False, "max_threads": 1, "tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
SOLVE_COUNTS = ContextVar("collision_solve_counts", default=None)


class Model:
    def __init__(self, case):
        self.case = case
        n = case.horizon
        self.dim = 2 * n
        dtype = case.p0.dtype
        u = np.eye(self.dim, self.dim + 1, dtype=dtype).reshape(n, 2, self.dim + 1)
        p = np.zeros((n + 1, 2, self.dim + 1), dtype=dtype)
        v = np.zeros_like(p)
        p[0, :, -1], v[0, :, -1] = case.p0, case.v0
        h = case.dt
        for k in range(n):
            p[k + 1] = p[k] + h * v[k] + (h * h / 2) * u[k]
            v[k + 1] = v[k] + h * u[k]
        self.error = p[1:].reshape(self.dim, -1).copy()
        self.error[:, -1] -= case.reference.ravel()
        self.acceleration_bounds = self.box_rows(u, case.max_accel)
        self.speed_bounds = self.box_rows(v, case.max_speed)

        coefficients = []
        for obstacle in case.obstacles:
            radius = case.robot_radius + obstacle.radius + case.margin
            for k, normal in enumerate(obstacle.normals):
                q0 = normal @ p[k]
                q0[-1] -= normal @ obstacle.centers[k] + radius
                q1 = h * (normal @ v[k])
                q1[-1] -= normal @ (obstacle.centers[k + 1] - obstacle.centers[k])
                q2 = (h * h / 2) * (normal @ u[k])
                coefficients.append((q0, q1, q2))
        self.pairs = np.asarray(coefficients, dtype=dtype).reshape(-1, 3, self.dim + 1)

    def box_rows(self, series, limit):
        flat = series.reshape(-1, self.dim + 1)
        rows = np.vstack((flat, -flat))
        rows[:, -1] += limit
        return rows

    def linear_rows(self, samples=(), *, accel_tol=0, speed_tol=0, clearance_tol=0):
        accel = self.acceleration_bounds.copy()
        speed = self.speed_bounds.copy()
        accel[:, -1] += accel_tol
        speed[:, -1] += speed_tol
        rows = [accel, speed]
        for pair, s in samples:
            q0, q1, q2 = self.pairs[pair]
            row = q0 + s * (q1 + s * q2)
            row[-1] += clearance_tol
            rows.append(row)
        return np.vstack(rows)

    def cost_and_gradient(self, x):
        c = self.case
        position_error = self.error[:, :-1] @ x + self.error[:, -1]
        accel_error = x - c.accel_reference.ravel()
        cost = c.position_weight * (position_error @ position_error) + c.accel_weight * (accel_error @ accel_error)
        gradient = 2 * (c.position_weight * (self.error[:, :-1].T @ position_error) + c.accel_weight * accel_error)
        return cost, gradient

    def objective_matrices(self):
        c = self.case
        e = self.error[:, :-1]
        hessian = 2 * (c.position_weight * (e.T @ e) + c.accel_weight * np.eye(self.dim))
        linear = 2 * (c.position_weight * (e.T @ self.error[:, -1]) - c.accel_weight * c.accel_reference.ravel())
        return hessian, linear


def optimize(model, linear_rows, *, exact_pairs=(), verification=False):
    """Solve with a small exact cone for every selected obstacle–interval pair."""
    hessian, cost = model.objective_matrices()
    exact_pairs = tuple(sorted(exact_pairs))
    aux = len(exact_pairs)
    work = SOLVE_COUNTS.get()
    if work is not None:
        if verification:
            work["verification_qps"] += 1
        else:
            work["common_socps" if aux else "common_qps"] += 1
            work["max_exact_pairs"] = max(work["max_exact_pairs"], aux)
    linear_rows = np.asarray(linear_rows, dtype=float)
    if aux:
        # Insert one auxiliary z per pair immediately before the constant.
        linear_rows = np.hstack((linear_rows[:, :-1], np.zeros((len(linear_rows), aux)), linear_rows[:, -1:]))
    scalar_rows = [linear_rows]
    soc_blocks = []
    for i, pair in enumerate(exact_pairs):
        q0, q1, q2 = model.pairs[pair]
        # b0, b1, b2 are the quadratic Bernstein coefficients.
        bernstein = np.stack((q0, q0 + q1 / 2, q0 + q1 + q2))
        b0, b1, b2 = np.hstack((bernstein[:, :-1], np.zeros((3, aux)), bernstein[:, -1:]))
        z = np.zeros(model.dim + aux + 1)
        z[model.dim + i] = 1
        scalar_rows.extend((z, z + b1))
        soc_blocks.append(np.stack((b0 + b2, 2 * z, b0 - b2)))

    positive = np.vstack(scalar_rows)
    rows = np.vstack([positive, *soc_blocks])
    cones = [clarabel.NonnegativeConeT(len(positive)), *[clarabel.SecondOrderConeT(3) for _ in soc_blocks]]
    objective = sparse.block_diag((hessian, sparse.csc_matrix((aux, aux))), format="csc")
    settings = clarabel.DefaultSettings()
    for key, value in SOLVER_SETTINGS.items():
        setattr(settings, key, value)
    solver = clarabel.DefaultSolver(
        sparse.triu(objective, format="csc"), np.pad(cost, (0, aux)),
        sparse.csc_matrix(-rows[:, :-1]), rows[:, -1].copy(), cones, settings,
    )
    return solver.solve()
