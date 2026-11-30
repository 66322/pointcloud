import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pointcloud_lab.artifact_cleanup import apply_cleanup, plan_cleanup
from pointcloud_lab.calibration import check_partition, run
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.experiment_registry import EXPERIMENT_REGISTRY, PHASE4_ORIGINAL_REVIEW
from pointcloud_lab.phase4_campaign import expand
from pointcloud_lab.phase4_data import previous_in_scene
from pointcloud_lab.phase4_methods import BLOCKED_METHODS, EXTERNAL_METHODS, PHASE4_METHODS

ROOT = Path(__file__).resolve().parents[1]


class Phase4ExecutionTests(unittest.TestCase):
    def test_suite_deduplication_controls_and_external_resources(self):
        suite = read_json(ROOT / "configs/training/phase4_b1_b25_suite.json")
        _, jobs, _ = expand(suite, ROOT, ROOT / "example_run")
        self.assertEqual(len(PHASE4_ORIGINAL_REVIEW), 43)
        self.assertEqual(set(PHASE4_METHODS) - BLOCKED_METHODS.keys(),
                         {j["method"] for j in jobs if j["kind"] == "train"} & set(PHASE4_METHODS))
        self.assertTrue(all(m in EXPERIMENT_REGISTRY for m in PHASE4_METHODS))
        common_controls = [j for j in jobs if j["kind"] == "train" and j["method"] == "control"
                           and {"EXP-B-POINT/screen", "EXP-B-IMG/screen", "EXP-B-QUALITY/screen"} <= set(j["groups"])]
        self.assertEqual(len(common_controls), 1)
        self.assertEqual(sum(j["kind"] == "cpu_diag" for j in jobs), 2)
        _, eligible, pending = expand(suite, ROOT, ROOT / "example_run", resources={})
        self.assertTrue({"EXP-B-BACKBONE", "EXP-B-VFM"}.issubset(pending))
        self.assertFalse({j["method"] for j in eligible} & EXTERNAL_METHODS.keys())
        _, match, _ = expand(suite, ROOT, ROOT / "example_run", ["EXP-B-POINT"], method="b14_null")
        self.assertEqual({j["method"] for j in match}, {"control", "b14_null", "b14_softmax"})

    def test_temporal_pairs_require_an_earlier_keyframe_in_the_same_scene(self):
        prior = {"token": "a", "timestamp": .5}
        current = {"token": "b", "timestamp": 1.}
        meta = {"a": {"scene_token": "s", "prev": ""}, "b": {"scene_token": "s", "prev": "a"}}
        self.assertEqual(previous_in_scene(current, {"a": prior}, meta), prior)
        self.assertIsNone(previous_in_scene(prior, {"a": prior}, meta))
        with self.assertRaisesRegex(ValueError, "earlier"):
            previous_in_scene(current, {"a": dict(prior, timestamp=2.)}, meta)
        meta["a"]["scene_token"] = "different"
        with self.assertRaisesRegex(ValueError, "same scene"):
            previous_in_scene(current, {"a": prior}, meta)

    def test_calibration_uses_disjoint_scenes_and_reports_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = []
            for name in ("fit", "test"):
                path = root / name
                path.mkdir()
                np.savez(path / "000000.npz", logits=np.array([[3., -1.], [-2., 4.], [4., 0.]]),
                         targets=np.array([0, 1, 1]))
                manifest = {"checkpoint": "same", "frames": [{"id": name, "file": "000000.npz", "points": 3}],
                            "condition": {"camera_count": 3, "camera_indices": [0, 2, 4]}}
                write_json(path / "manifest.json", manifest)
                data.append(manifest)
            with self.assertRaisesRegex(ValueError, "disjoint scenes"):
                check_partition(data[:1], data[1:], {"fit": "s", "test": "s"})
            result = run([root / "fit"], [root / "test"], {"fit": "a", "test": "b"}, epochs=2)
            group = result["metrics_by_camera_count"]["3"]
            self.assertEqual(set(group), {"raw", "global", "local", "missing_aware"})
            self.assertEqual(group["raw"]["points"], 3)
            self.assertGreater(group["raw"]["nll"], 0)

    def test_cleanup_preserves_lightweight_evidence_and_declared_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            run_dir, record = base / "run", base / "record"
            run_dir.mkdir()
            record.mkdir()
            for directory in (run_dir, record):
                write_json(directory / "status.json", {"status": "completed"})
                write_json(directory / "summary.json", {"miou_pct": 72})
            write_json(record / "artifact_manifest.json", {"summary.json": {}, "status.json": {}})
            item = {"file": "temporary.npy", "class": "D", "type": "predictions",
                    "experiment": "screen_run", "reason": "diagnostics complete"}
            policy = {"schema": 1, "dependency_review": "complete", "keep": [],
                      "dependencies": ["dependent.pth"], "artifacts": [
                          item, dict(item, file="dependent.pth", type="checkpoint")]}
            (run_dir / "temporary.npy").write_bytes(b"sample")
            (run_dir / "dependent.pth").write_bytes(b"checkpoint")
            self.assertEqual([j["file"] for j in plan_cleanup(run_dir, record, policy)], ["temporary.npy"])
            apply_cleanup(run_dir, record, policy)
            self.assertFalse((run_dir / "temporary.npy").exists())
            self.assertTrue((run_dir / "dependent.pth").exists())
            self.assertEqual(read_json(run_dir / "summary.json")["miou_pct"], 72)
            self.assertEqual(read_json(run_dir / "artifact_state.json")["experiment_status"], "completed")
            lines = [json.loads(line) for line in (run_dir / "artifact_cleanup.jsonl").read_text().splitlines()]
            self.assertEqual([line["action"] for line in lines], ["planned", "removed"])
