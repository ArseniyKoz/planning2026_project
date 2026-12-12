import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mpcbench.__main__ import main
from mpcbench.collision import problem
from mpcbench.experiments import DATA


class CollisionWorkflowTests(unittest.TestCase):
    def setUp(self):
        with gzip.open(DATA / "collision" / "smoke.json.gz", "rt", encoding="utf-8") as file:
            self.suite = json.load(file)

    def test_select_one_scene_before_building_cases_and_hash_the_entire_suite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, out = root / "suite.json", root / "out"
            path.write_text(json.dumps(self.suite), encoding="utf-8")
            with patch.object(problem, "read_scene", wraps=problem.read_scene) as load:
                status = main(["--suite", str(path), "--scenario", "analytic-midstep", "--source", "analytic",
                               "--family", "midstep", "--method", "full-soc", "--out", str(out)])
            self.assertEqual(status, 0)
            self.assertEqual([call.args[0]["id"] for call in load.call_args_list], ["analytic-midstep"])
            self.assertTrue(load.call_args.kwargs["first_window_only"])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            canonical = json.dumps(self.suite, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(manifest["suite_sha256"], hashlib.sha256(canonical).hexdigest())
            self.assertEqual(list(manifest["scenarios"]), ["analytic-midstep"])

    def test_replay_and_listing_only_need_the_first_update(self):
        raw = self.suite["scenes"][1]
        self.assertGreater(len(raw["updates"]), 1)
        with patch.object(problem, "read_case", wraps=problem.read_case) as build:
            replay = problem.read_scene(raw, first_window_only=True)
            self.assertEqual(build.call_count, 1)
        full = problem.read_scene(raw)
        self.assertEqual(len(full.windows), len(raw["updates"]))
        self.assertEqual((len(replay.windows), replay.origin), (1, full.origin))
        self.assertEqual(replay.windows[0].reference.tolist(), full.windows[0].reference.tolist())

    def test_filter_still_checks_all_ids_and_source_groups_and_full_read_checks_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "suite.json"
            selected, skipped = self.suite["scenes"][:2]
            skipped["updates"] = []
            path.write_text(json.dumps(self.suite), encoding="utf-8")
            _, scenes = problem.read_suite(path, scenarios=(selected["id"],))
            self.assertEqual([s.id for s in scenes], [selected["id"]])
            with self.assertRaisesRegex(ValueError, "decision window"):
                problem.read_suite(path)
            for container, key, value in ((skipped, "id", selected["id"]),
                                          (skipped["origin"], "group", selected["origin"]["group"])):
                previous = container[key]
                container[key] = value
                path.write_text(json.dumps(self.suite), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "uniquely named"):
                    problem.read_suite(path, scenarios=(selected["id"],))
                container[key] = previous
