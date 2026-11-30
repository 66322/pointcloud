import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pointcloud_lab.artifact_cleanup import apply_cleanup, finalize_queue, plan_cleanup
from pointcloud_lab.calibration import check_partition, run
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.experiment_registry import EXPERIMENT_REGISTRY, PHASE4_ORIGINAL_REVIEW
from pointcloud_lab.phase4_campaign import expand
from pointcloud_lab.extensions_b23_b25 import semantic_boundary
from pointcloud_lab.phase4_data import BuildRawDepthBuffer, SemanticInterventionReader, previous_images, previous_in_scene
from pointcloud_lab.diagnostic_campaign import split_scenes
from pointcloud_lab.diagnostics_suite import visual_patch_diagnostics
from pointcloud_lab.point_branch import exact_neighbors, surface_descriptors
from pointcloud_lab.run_diagnostics import raw_occlusion_strata
from pointcloud_lab.phase4_sampling import CorrespondenceAssignment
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
        diagnostic = [j for j in jobs if "diagnostic" in j]
        self.assertEqual(sum(j["kind"] == "cpu_diag" for j in diagnostic), 20)
        self.assertEqual(sum(j["kind"] == "diag_eval" for j in diagnostic), 22)
        self.assertEqual(sum(j["kind"] == "gpu_diag" for j in diagnostic), 1)
        seen = set()
        for job in diagnostic:
            self.assertTrue(set(job["dependencies"]) <= seen)
            seen.add(job["id"])
        _, eligible, pending = expand(suite, ROOT, ROOT / "example_run", resources={})
        self.assertTrue({"EXP-B-BACKBONE", "EXP-B-VFM"}.issubset(pending))
        self.assertFalse({j["method"] for j in eligible} & EXTERNAL_METHODS.keys())
        _, match, _ = expand(suite, ROOT, ROOT / "example_run", ["EXP-B-POINT"], method="b14_null")
        self.assertEqual({j["method"] for j in match}, {"control", "b14_null", "b14_softmax"})

    def test_scene_calibration_is_deterministic_and_disjoint(self):
        infos = [{"token": f"{s}-{f}", "lidar_token": f"lidar-{s}-{f}", "timestamp": f}
                 for s in range(6) for f in range(4)]
        samples = [{"token": row["token"], "scene_token": row["token"].split("-")[0]} for row in infos]
        config = {"fit_scenes": 3, "evaluation_scenes": 2, "frames_per_scene": 2}
        first = split_scenes(infos, samples, config, 20261101)
        self.assertEqual(first, split_scenes(list(reversed(infos)), samples, config, 20261101))
        scene = first["frame_scenes"]
        self.assertFalse({scene[x] for x in first["fit"]} & {scene[x] for x in first["evaluation"]})
        self.assertEqual([len(first[key]) for key in ("fit", "evaluation")], [6, 4])

    def test_exact_lookup_and_planar_descriptors(self):
        keys = torch.zeros(9000, 3)
        keys[:, 0] = torch.arange(len(keys))
        distance, candidate = exact_neighbors(keys[[8193]], keys, 1)
        self.assertEqual(distance.item(), 0)
        self.assertEqual(candidate.item(), 8193)
        grid = torch.cartesian_prod(torch.arange(4.), torch.arange(4.), torch.tensor([2.]))
        descriptors = surface_descriptors(grid)
        torch.testing.assert_close(descriptors[:, 2], -torch.ones(16))
        torch.testing.assert_close(descriptors[:, 3], torch.zeros(16))

    def test_full_raw_buffer_covers_occluders_discarded_by_voxelization(self):
        geom = {"image_coord": np.array([[[1., 1.]], [[2., 1.]]]),
                "image_mask": np.ones((2, 1), dtype=bool), "lab_depth": np.array([[2.], [5.]])}
        self.assertEqual(raw_occlusion_strata(geom, (4, 4))["raw_occlusion_all_visible"].tolist(), [False, True])
        raw = BuildRawDepthBuffer()(dict(geom, image=np.zeros((1, 4, 4, 3))))
        self.assertEqual(raw["lab_raw_depth_buffer"][0, 0, 1, 2], 2.)

    def test_patch_diagnostics_tracks_unique_visible_labels_per_camera(self):
        feat = torch.ones(1, 2, 4, 4)
        feat[:, :, 0, 0] = 100
        uv = torch.tensor([[[.5, .5]], [[.6, .6]], [[1.5, 1.5]], [[.5, .5]]])
        labels = torch.tensor([3, 6, 3, 7])
        valid = torch.tensor([[True], [True], [True], [False]])
        stats, masks = visual_patch_diagnostics(feat, uv, valid, labels, patch_size=1, degraded=-feat)
        self.assertEqual((stats["active_patches"], stats["aliased_multi_class_patches"]), (2, 1))
        self.assertEqual(masks["patch_high_norm"].tolist(), [True, True, False, False])
        self.assertEqual(masks["patch_mixed_labels"].tolist(), [True, True, False, False])

    def test_queue_artifact_finalization_retains_shared_and_unclassified_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp).resolve()
            run = runs / "queue"
            model = run / "jobs/source/model"
            result = run / "jobs/source/result"
            consumer = run / "jobs/consumer"
            model.mkdir(parents=True)
            result.mkdir()
            consumer.mkdir()
            jobs = [{"id": key, "output": str(run / "jobs" / key), "status": "completed", "dependencies": deps}
                    for key, deps in (("source", []), ("consumer", ["source"]))]
            jobs[0].update(diagnostic="pretrained_eval", disposable=True)
            for root in (run, result.parent, consumer):
                write_json(root / "summary.json", {"counts": {"frames": 2}})
                write_json(root / "status.json", {"status": "completed"})
            write_json(run / "queue.json", {"jobs": jobs})
            throwaway, shared = result / "a_pred.npy", result / "b_pred.npy"
            weight, unknown = model / "model_last.pth", result / "new_type.npy"
            for file in (throwaway, shared, weight, unknown):
                file.write_bytes(b"data")
            foreign = runs / "another_run"
            foreign.mkdir()
            write_json(foreign / "paths.json", {"input": str(shared)})
            first = finalize_queue(run, jobs, runs)
            self.assertEqual(first["removed"], 1)
            self.assertFalse(throwaway.exists())
            self.assertTrue(all(f.is_file() for f in (shared, weight, unknown)))
            evidence = run / "evidence"
            self.assertTrue((evidence / "jobs/consumer/summary.json").exists())
            self.assertIn("artifact_cleanup.jsonl", read_json(evidence / "artifact_manifest.json"))
            self.assertEqual(finalize_queue(run, jobs, runs)["removed"], 0)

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

    def test_previous_images_align_pose_and_skip_future_exposures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "raw").mkdir()
            Image.new("RGB", (8, 8), (128, 64, 32)).save(root / "raw/prior.png")
            eye = np.eye(4)
            current_pose = eye.copy()
            current_pose[0, 3] = -1.
            current = dict(timestamp=1., ref_from_car=eye, car_from_global=current_pose,
                           cams={"a": {}, "b": {}})
            calibrated = dict(sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=np.zeros(3),
                              camera_intrinsics=np.eye(3))
            previous = dict(timestamp=.5, ref_from_car=eye, car_from_global=eye,
                            cams={"a": dict(calibrated, timestamp=500_000, data_path="prior.png"),
                                  "b": dict(calibrated, timestamp=1_000_000, data_path="must-not-open.png")})
            data = previous_images(np.array([[2., 2., 1.]]), current, previous, root, (8, 8))
            np.testing.assert_allclose(data["lab_past_coord"][0, 0], [3., 2.])
            self.assertEqual(data["lab_past_mask"].tolist(), [[True, False]])
            self.assertEqual(data["lab_past_age"].tolist(), [[.5, 0.]])
            self.assertEqual(data["lab_past_image"].shape, (1, 2, 3, 8, 8))

    def test_view_quality_and_boundaries_use_actual_observations(self):
        maps = torch.tensor([1., 5.]).reshape(1, 2, 1, 1, 1)
        rgb = torch.zeros(1, 2, 3, 1, 1)
        rgb[:, 1] = -10.
        data = dict(coord=torch.zeros(1, 3), feat=torch.zeros(1, 4), offset=torch.tensor([1]),
                    image_coord=torch.zeros(1, 2, 2), image_mask=torch.ones(1, 2, dtype=torch.bool),
                    image=rgb)
        mean = CorrespondenceAssignment("b23_valid_mean", 1, 4, 16)(dict(data), maps, 1)
        quality = CorrespondenceAssignment("b23_quality_weighted", 1, 4, 16)(dict(data), maps, 1)
        self.assertEqual(mean.item(), 3.)
        self.assertLess(quality.item(), 1.2)
        # A shared Mix3D voxel contains two original scans. Only the first has a label transition.
        mask = semantic_boundary(dict(coord=torch.zeros(5, 3), offset=torch.tensor([5]),
                                      unmix3d_offset=torch.tensor([2, 5]),
                                      segment=torch.tensor([1, 2, 3, 3, -1])))
        self.assertEqual(mask.tolist(), [True, True, False, False, False])

    def test_semantic_intervention_only_modifies_target_neighborhood(self):
        image = np.full((1, 24, 24, 3), 20, dtype=np.uint8)
        image[0, 3, 3] = 200
        image[0, 20, 20] = 200
        raw = {"image": image, "image_coord": np.array([[[3., 3.]], [[20., 20.]]]),
               "image_mask": np.ones((2, 1), dtype=bool), "segment": np.array([3, 15])}
        result = SemanticInterventionReader(None, "class_erase", [3], lambda _: raw)(0)
        self.assertLess(result["image"][0, 3, 3, 0], 200)
        self.assertEqual(result["image"][0, 20, 20, 0], 200)
        self.assertEqual(raw["image"][0, 3, 3, 0], 200)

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
