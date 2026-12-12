"""Condense the double integrator onto the 2N acceleration variables.

An affine row stores its constant in the last column. A linear constraint
requires the row's value to be nonnegative.
"""

from contextvars import ContextVar
from functools import cached_property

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
        # Condense displacements from p0 so a large map origin cannot round
        # away a small displacement before the reference or centre is subtracted.
        v[0, :, -1] = case.v0
        h = case.dt
        for k in range(n):
            p[k + 1] = p[k] + h * v[k] + (h * h / 2) * u[k]
            v[k + 1] = v[k] + h * u[k]
        self.error = p[1:].reshape(self.dim, -1).copy()
        self.error[:, -1] -= (case.reference - case.p0).ravel()
        self.acceleration_bounds = self.box_rows(u, case.max_accel)
        self.speed_bounds = self.box_rows(v, case.max_speed)

        coefficients = []
        for obstacle in case.obstacles:
            radius = case.robot_radius + obstacle.radius + case.margin
            for k, normal, start, end in obstacle.pieces():
                q0 = normal @ p[k]
                q0[-1] = normal @ (p[k, :, -1] - (start - case.p0)) - radius
                if end is None:
                    q1, q2 = np.zeros_like(q0), np.zeros_like(q0)
                else:
                    q1 = h * (normal @ v[k])
                    q1[-1] -= normal @ (end - start)
                    q2 = (h * h / 2) * (normal @ u[k])
                coefficients.append((q0, q1, q2))
        self.pairs = np.asarray(coefficients, dtype=dtype).reshape(-1, 3, self.dim + 1)
        self._padded_objective = None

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

    @cached_property
    def _solver_objective(self):
        hessian, cost = self.objective_matrices()
        return sparse.csc_matrix(np.triu(hessian)), cost

    def solver_objective(self, aux):
        hessian, cost = self._solver_objective
        if not aux:
            return hessian, cost
        # Retain only the current cone count during interval promotion.
        objective = self._padded_objective
        if objective is None or len(objective[1]) != self.dim + aux:
            padded = sparse.block_diag((hessian, sparse.csc_matrix((aux, aux))), format="csc")
            objective = padded, np.pad(cost, (0, aux))
            self._padded_objective = objective
        return objective


def optimize(model, linear_rows, *, exact_pairs=(), clearance_tol=0., verification=False):
    """Solve with q(s) + clearance_tol >= 0 on each selected exact interval."""
    exact_pairs = sorted(exact_pairs)
    aux = len(exact_pairs)
    work = SOLVE_COUNTS.get()
    if work is not None:
        if verification:
            work["verification_qps"] += 1
        else:
            work["common_socps" if aux else "common_qps"] += 1
            work["max_exact_pairs"] = max(work["max_exact_pairs"], aux)
    rows = np.asarray(linear_rows, dtype=float)
    scalar_count = len(rows)
    if aux:
        nlinear = len(rows)
        scalar_count += 2 * aux
        controls = np.zeros((scalar_count + 3 * aux, model.dim + 1))
        controls[:nlinear] = rows
        b0, q1, q2 = model.pairs[exact_pairs].transpose(1, 0, 2)
        if clearance_tol:
            b0[:, -1] += clearance_tol
        b1 = b0 + q1 / 2
        b2 = b0 + q1 + q2
        # Scalar rows: z >= 0, z + b1 >= 0. SOC: (b0 + b2, 2z, b0 - b2).
        controls[nlinear + 1:scalar_count:2] = b1
        controls[scalar_count::3] = b0 + b2
        controls[scalar_count + 2::3] = b0 - b2
        rows = controls
        # Clarabel uses slack = b - A*x. Each z column has just three entries.
        pair = np.arange(aux)
        first = nlinear + 2 * pair
        middle = scalar_count + 3 * pair + 1
        indices = np.column_stack((first, first + 1, middle)).ravel()
        indptr = np.arange(0, 3 * aux + 1, 3)
        z_columns = sparse.csc_matrix((np.tile([-1., -1., -2.], aux), indices, indptr), shape=(len(rows), aux))
        constraints = sparse.hstack((sparse.csc_matrix(-rows[:, :-1]), z_columns), format="csc")
    else:
        constraints = sparse.csc_matrix(-rows[:, :-1])
    cones = [clarabel.NonnegativeConeT(scalar_count), *(clarabel.SecondOrderConeT(3) for _ in exact_pairs)]
    objective, cost = model.solver_objective(aux)
    settings = clarabel.DefaultSettings()
    for key, value in SOLVER_SETTINGS.items():
        setattr(settings, key, value)
    solver = clarabel.DefaultSolver(objective, cost, constraints, rows[:, -1].copy(), cones, settings)
    return solver.solve()
