import csv
import gzip
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing, redirect_stdout
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mpcbench.__main__ import main
from mpcbench.collision import full_run
from mpcbench.collision.benchmark import evaluate_scene
from mpcbench.collision.checker import BoundChecker, Tolerances, assess
from mpcbench.collision.model import Model
from mpcbench.collision.problem import Scene, nominal_encounters, rational_array
from mpcbench.collision.recordings import Recording, apply_recorded, load_catalog, periodic_shifts
from mpcbench.experiments import DATA


def fixture(name="view", calibrated=True):
    frames = np.array([-1, 0, 1, 2, 3, 0, 0, 2, 3, 3])
    data = dict(
        ids=np.array(["ego", "single", "gapped", "arrives", "empty"]),
        offsets=np.array([0, 5, 6, 9, 10, 10]),
        frames=frames,
        xy=np.array([[0.0, 0.0]] * 5 + [[0.0, 0.0], [8.0, 1.0], [8.0, 2.0], [8.0, 3.0], [0.0, 0.0]]),
        radii=np.full(5, 0.25),
        period=np.zeros(2),
        walls=np.empty((0, 3)),
        homography=np.empty((0, 3)),
    )
    row = dict(
        id=name,
        source="acme",
        family="unit",
        group="acme-site-unit",
        split="recorded",
        dt=0.1,
        units="m" if calibrated else "pixel",
        tracks=5,
        observed_tracks=4,
        observations=10,
        first=-1,
        last=3,
        intervals=5,
        isolated_points=3,
        duplicate_observations=0,
        pack="unit.zip",
    )
    return row, data


def write_suite(root):
    rows = []
    with zipfile.ZipFile(root / "unit.zip", "w") as archive:
        for name, metric in (("view", True), ("raw-view", False)):
            row, data = fixture(name, metric)
            buf = io.BytesIO()
            np.savez_compressed(buf, **data)
            raw = buf.getvalue()
            row.update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
            archive.writestr(name + ".npz", raw)
            rows.append(row)
    pack = (root / "unit.zip").read_bytes()
    catalog = dict(
        format="full-navigation-v1",
        repository="unused",
        release="test",
        sources={"acme": "test"},
        packs=[dict(name="unit.zip", bytes=len(pack), sha256=hashlib.sha256(pack).hexdigest())],
        recordings=rows,
    )
    path = root / "custom.json.gz"
    path.write_bytes(gzip.compress(json.dumps(catalog).encode()))
    return path


class FullNavigationTests(unittest.TestCase):
    def test_executed_stage_cost_agrees_across_runners_and_horizons(self):
        def accelerate(case, emit, rng):
            emit(np.tile([1., 0.], (case.horizon, 1)))

        for horizon in (4, 8):
            with self.subTest(horizon=horizon), closing(sqlite3.connect(":memory:")) as db:
                row, data = fixture()
                row.update(intervals=horizon)
                data.update(ids=["ego"], offsets=[0, horizon + 1], frames=np.arange(horizon + 1),
                            xy=np.zeros((horizon + 1, 2)), radii=[.5])
                rec = Recording(row, data)
                ego = rec.segments[0]
                case = rec.case(ego, 0, horizon)
                origin = dict(group="unit", source="acme", family="unit", interaction="none",
                              exposure="clear", near_pairs=0)
                scene = Scene("view", origin, "recorded", (case,), np.empty((0, horizon + 1, 2)))
                _, episode = evaluate_scene(scene, "closed-loop", "test", accelerate, Tolerances(),
                                            Fraction(100), 10000, 1, 42, case.rational(), io.StringIO())
                db.executescript(full_run.SCHEMA)
                full_run.evaluate_track(db, rec, ego, range(1), ("view", "ego", 0, "closed-loop", 1),
                                        {"test": accelerate}, horizon, Fraction(100), 10000, 42, 42,
                                        SimpleNamespace(committed=lambda *args: None), 1)
                cost, executed = db.execute("SELECT realized_cost,executed FROM episodes").fetchone()
                self.assertEqual((episode["executed_moves"], executed), (1, 1))
                # Unit diameter, one metre/s², native ACME acceleration limit of 2.5.
                expected = (.5 * rec.dt**2)**2 + .02 / 2.5**2
                self.assertAlmostEqual(cost, expected)
                self.assertAlmostEqual(episode["realized_cost"], expected)

    def test_published_complete_inventory(self):
        catalog = load_catalog(DATA / "navigation-full.json.gz")
        worlds = [r for r in catalog["recordings"] if r["source"] == "navground"]
        views = [r for r in catalog["recordings"] if r["source"] == "acme"]
        self.assertEqual(len(worlds), 1152)
        self.assertEqual({r["family"] for r in worlds}, {"cross", "antipodal", "cross_torus", "corridor"})
        self.assertTrue(
            all(
                r["tracks"] == 20
                and r["first"] == 0
                and r["observations"] == 20 * (r["native_steps"] + 1)
                and r["intervals"] == 20 * r["native_steps"]
                for r in worlds
            )
        )
        self.assertEqual((len(views), len({r["family"] for r in views})), (127, 7))
        self.assertEqual(sum(r["observations"] for r in views), 18253612)
        self.assertEqual(sum(r["observed_tracks"] for r in views), 90999)
        self.assertEqual(sum(r["units"] == "m" for r in views), 123)
        shared = [r for r in views if "same_view_as" in r]
        self.assertEqual(sorted(r["identical_tracks"] for r in shared), [216, 512, 5701])
        self.assertEqual(sum(r["intervals"] for r in [*worlds, *views] if r["units"] == "m"), 38284375)

    def test_partial_dual_bound_matches_dense_rational_problem(self):
        row, data = fixture()
        rec = Recording(row, data)
        case = rec.case(rec.by_actor["ego"][0], -1, 4)
        exact, tol = case.rational(), Tolerances()
        checker, dense = BoundChecker(case, exact, tol), Model(exact)
        samples = [(i, s) for i in range(len(dense.pairs)) for s in (0, Fraction(2, 7), 1)]
        rows = dense.linear_rows(
            samples, accel_tol=tol.accel, speed_tol=tol.speed, clearance_tol=tol.clearance
        )
        rng = np.random.default_rng(42)
        x, z = rng.normal(size=dense.dim), rng.normal(size=len(rows))
        weights = rational_array(np.maximum(z, 0))
        cost, grad = dense.cost_and_gradient(rational_array(x))
        slope = grad - rows[:, :-1].T @ weights
        expected = (
            cost
            - grad @ rational_array(x)
            - rows[:, -1] @ weights
            - (exact.max_accel + tol.accel) * sum(abs(slope))
        )
        self.assertEqual(checker._affine_minimum(samples, z, x), expected)

    def test_partial_lifetimes_and_final_knot(self):
        row, data = fixture()
        rec = Recording(row, data)
        ego = rec.by_actor["ego"][0]
        case = rec.case(ego, -1, 32)
        self.assertEqual(case.horizon, 4)
        self.assertEqual(
            [(o.name, o.start, len(o.centers)) for o in case.obstacles],
            [("single", 1, 1), ("gapped", 1, 1), ("gapped", 3, 2), ("arrives", 4, 1)],
        )
        self.assertEqual(case.id, "view:ego:-1")
        u = np.zeros((4, 2))
        tol = Tolerances()
        result = assess(case.rational(), u, tol)
        self.assertFalse(result.feasible)
        self.assertEqual(result.violations, [(0, 0.0), (3, 0.0)])
        self.assertEqual([k for _, k, _, _, _ in case.collision_pieces()], [1, 1, 3, 4])
        self.assertEqual(nominal_encounters(case)["near_neighbors"], 2)
        self.assertAlmostEqual(apply_recorded(case, u[0])[2], -0.5)
        # A terminal-only obstacle still affects the solver and dual verifier.
        terminal = replace(case, obstacles=(case.obstacles[-1],))
        self.assertTrue(BoundChecker(terminal, terminal.rational(), tol).proves_infeasible())
        coeff = Model(terminal).pairs @ np.r_[u.ravel(), 1.0]
        np.testing.assert_array_equal(coeff, [[-0.5, 0.0, 0.0]])

    def test_periodic_space_wall_and_updated_initial_state(self):
        row, data = fixture()
        row.update(source="navground", intervals=2, tracks=2)
        data.update(
            ids=np.array(["r", "other"]),
            offsets=np.array([0, 2, 4]),
            frames=np.array([0, 1, 0, 1]),
            xy=np.array([[3.99, 0.2], [0.005, 0.2], [0.01, 0.2], [0.02, 0.2]]),
            radii=np.array([0.08, 0.08]),
            period=np.array([4.0, 0.0]),
            walls=np.array([[0.0, 1.0, 0.0], [0.0, -1.0, -0.6]]),
        )
        recording = Recording(row, data)
        ego = recording.by_actor["r"][0]
        self.assertAlmostEqual(ego.xy[1, 0], 4.005)
        case = recording.case(ego, 0, 1)
        self.assertEqual(sum(ob.wall for ob in case.obstacles), 2)
        self.assertLess(apply_recorded(case, np.zeros(2))[2], -0.13)
        self.assertLess(assess(case.rational(), np.zeros((1, 2)), Tolerances()).physical_min, -0.13)
        wall_case = replace(
            case, obstacles=tuple(o for o in case.obstacles if o.wall), v0=np.array([0.0, -1.0])
        )
        self.assertAlmostEqual(apply_recorded(wall_case, np.zeros(2))[2], 0.02)
        self.assertAlmostEqual(
            assess(wall_case.rational(), np.zeros((1, 2)), Tolerances()).physical_min, 0.02
        )
        shifts = list(
            periodic_shifts([4.0, 0.0], np.array([[2.0, 0.0], [2.0, 0.0]]), np.zeros(2), 0.2, 0.16)
        )
        self.assertEqual(shifts, [(-4.0, 0.0), (0.0, 0.0)])

    def test_complete_replay_and_unavailable_records_exported(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            suite = write_suite(root)
            self.assertEqual(main(["--suite", str(suite), "--list-scenarios"]), 0)
            args = [
                "--suite",
                str(suite),
                "--corpus-dir",
                str(root),
                "--horizon",
                "3",
                "--method",
                "full-soc",
                "--out",
                str(root / "run"),
            ]
            self.assertEqual(main(args), 0)
            db = sqlite3.connect(root / "run/results.sqlite3")
            try:
                self.assertEqual(db.execute("SELECT count(*) FROM trials").fetchone()[0], 5)
                self.assertEqual(db.execute("SELECT count(*) FROM participants").fetchone()[0], 10)
                self.assertEqual(
                    db.execute("SELECT status FROM recordings WHERE id='raw-view'").fetchone()[0],
                    "missing_metric_calibration",
                )
                self.assertEqual(
                    list(db.execute("SELECT frame FROM trials WHERE ego='ego' ORDER BY frame")),
                    [(-1,), (0,), (1,), (2,)],
                )
            finally:
                db.close()
            with (root / "run/summary.csv").open(newline="", encoding="utf-8") as file:
                summary = list(csv.DictReader(file))
            self.assertEqual(len(summary), 2)
            self.assertTrue(all(None not in r and all(v is not None for v in r.values()) for r in summary))
            self.assertEqual(
                next(r for r in summary if r["recording"] == "raw-view")["recording_status"],
                "missing_metric_calibration",
            )
            self.assertEqual(main([*args, "--resume"]), 0)

    def test_checkpoint_retains_paired_prefix_through_interruption(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            suite = write_suite(root)
            args = [
                "--suite",
                str(suite),
                "--corpus-dir",
                str(root),
                "--scenario",
                "view",
                "--ego",
                "ego",
                "--horizon",
                "1",
                "--method",
                "full-soc",
                "--out",
                str(root / "run"),
            ]
            original = full_run.trial
            calls = 0

            def stop(*values, **options):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise KeyboardInterrupt
                return original(*values, **options)

            with (
                patch.object(full_run, "CHECKPOINT_FRAMES", 2),
                patch.object(full_run, "trial", side_effect=stop),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    main(args)
            self.assertEqual(main([*args, "--resume"]), 0)
            with closing(sqlite3.connect(root / "run/results.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM trials").fetchone()[0], 4)
                self.assertEqual(db.execute("SELECT count(*) FROM progress").fetchone()[0], 0)

    def test_external_calibration_is_explicit(self):
        row, data = fixture(calibrated=False)
        self.assertFalse(Recording(row, data).metric)
        with self.assertRaisesRegex(ValueError, "pixel"):
            rec = Recording(row, data)
            rec.case(rec.by_actor["ego"][0], -1, 2)
        rec = Recording(row, data, np.diag([2.0, 2.0, 1.0]))
        np.testing.assert_array_equal(rec.by_actor["gapped"][0].xy, [[16.0, 2.0]])

    def test_partial_calibration_cannot_create_metric_intervals(self):
        row, data = fixture(calibrated=False)
        # At x=0 the denominator is zero. Keep the original data and report unprojectable poses.
        h = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        rec = Recording(row, data, h)
        self.assertEqual(rec.by_actor["ego"], [])
        self.assertEqual(rec.coverage()["usable_metric_intervals"], 1)
        self.assertEqual(rec.coverage()["observed_positions"], 10)

    def test_witness_is_shared_across_timing_repeats(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(full_run.SCHEMA)
            for rep, method, upper, outcome in (
                (1, "full-soc", None, "reported_infeasible"),
                (2, "candidate", 0.0, "certified_gap"),
            ):
                status = "witnessed_feasible" if upper is not None else "unresolved"
                db.execute(
                    """INSERT INTO trials (recording,ego,segment,frame,mode,method,repeat,U,outcome,case_status,data)
                              VALUES ('r','a',0,3,'replay',?,?,?,?,?,?)""",
                    (
                        method,
                        rep,
                        upper,
                        outcome,
                        status,
                        json.dumps({"method_status": "infeasible" if upper is None else "Solved"}),
                    ),
                )
            full_run.reconcile_replays(db, "r", "a", 0)
            self.assertEqual(
                db.execute("SELECT outcome,case_status FROM trials WHERE method='full-soc'").fetchone(),
                ("false_infeasible", "witnessed_feasible"),
            )
