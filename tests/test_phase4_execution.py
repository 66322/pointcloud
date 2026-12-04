import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from pointcloud_lab.artifact_cleanup import apply_cleanup, finalize_queue, plan_cleanup
from pointcloud_lab.calibration import check_partition, run, stream_tta_metrics
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.experiment_registry import EXPERIMENT_REGISTRY, PHASE4_ORIGINAL_REVIEW
from pointcloud_lab.phase4_campaign import expand
from pointcloud_lab.extensions_b23_b25 import semantic_boundary
from pointcloud_lab.phase4_data import (BuildRawDepthBuffer, SemanticInterventionReader, configure_point_backbone,
                                        previous_images, previous_in_scene)
from pointcloud_lab.diagnostic_campaign import split_scenes
from pointcloud_lab.diagnostics_suite import visual_patch_diagnostics
from pointcloud_lab.point_branch import exact_neighbors, surface_descriptors
from pointcloud_lab.run_diagnostics import raw_occlusion_strata
from pointcloud_lab.ordered_memory import OrderedScoreMemory, ordered_scene_tokens
from pointcloud_lab.phase4_multimodal import local_image_condition
from pointcloud_lab.image_branch import local_hires_tokens
from pointcloud_lab.instance_audit import assign_boxes
from pointcloud_lab.quality_missing import dirichlet_uncertainty
from pointcloud_lab.training_models import mmpareto_weights
from pointcloud_lab.tracked_motion import read_tracking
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
        diagnostic = [j for j in jobs if j["id"].startswith("EXP-D")]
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
        _, memory, _ = expand(suite, ROOT, ROOT / "example_run", ["EXP-B-TIME-ONLINE"])
        self.assertEqual([j["kind"] for j in memory], ["cpu_diag", "gpu_diag", "gpu_diag", "gpu_diag", "gpu_diag"])
        _, local, _ = expand(suite, ROOT, ROOT / "example_run", ["EXP-B-QUALITY"], method="b18_local_rgb_occlusion")
        self.assertEqual({j["method"] for j in local if "local_pattern" in j},
                         {"control", "b18_paired_ce", "b18_local_projected_mask", "b18_local_rgb_occlusion"})

    def test_window_and_order_use_the_native_architecture_config(self):
        backbone = {"enc_patch_size": [1024] * 5, "dec_patch_size": [1024] * 4,
                    "order": ("z", "hilbert"), "shuffle_orders": True}
        configure_point_backbone(backbone, "b6_window_256")
        self.assertEqual(backbone["enc_patch_size"], (256,) * 5)
        self.assertEqual(backbone["dec_patch_size"], (256,) * 4)
        self.assertTrue(backbone["shuffle_orders"])
        configure_point_backbone(backbone, "b6_hilbert_fixed")
        self.assertEqual(backbone["order"], ("hilbert",))
        self.assertFalse(backbone["shuffle_orders"])

    def test_local_mask_rgb_match_and_leave_other_points_visible(self):
        coords = torch.cartesian_prod(torch.arange(12), torch.arange(12)).float()
        data = dict(image=torch.ones(1, 2, 3, 12, 12), coord=torch.zeros(144, 3),
                    offset=torch.tensor([144]), image_coord=coords[:, None].expand(-1, 2, -1),
                    image_mask=torch.ones(144, 2, dtype=torch.bool))
        for pattern in ("box", "stripe"):
            result = local_image_condition(data, torch.Generator().manual_seed(2), pattern, .25)
            mask = local_image_condition(data, torch.Generator().manual_seed(2), pattern, .25, remove_rgb=False)
            self.assertEqual(int((~result["image_mask"]).sum()), 72)
            torch.testing.assert_close(mask["image_mask"], result["image_mask"])
            self.assertTrue(mask["image"].eq(1).all())
            x, y = coords.long().unbind(1)
            torch.testing.assert_close(result["image"][0, :, 0, y, x].T.bool(), result["image_mask"])

    def test_local_dino_extracts_a_second_crop_from_the_high_resolution_input(self):
        class Encoder:
            patch_size = 4
            sizes = []

            def __call__(self, image):
                self.sizes.append(tuple(image.shape[-2:]))
                return image[:, :1, ::4, ::4], image[:, :1, 0, 0]

        model = Encoder()

        def original(encoder, data):
            maps, cls = encoder(data["image"].flatten(0, 1))
            return maps.reshape(1, 2, *maps.shape[1:]), cls.reshape(1, 2, -1), 4

        image = torch.arange(1 * 2 * 3 * 40 * 40).reshape(1, 2, 3, 40, 40).float()
        data = dict(image=image, coord=torch.zeros(1, 3), offset=torch.tensor([1]),
                    image_coord=torch.tensor([[[39., 39.], [39., 39.]]]),
                    image_mask=torch.tensor([[True, False]]))
        base, _, _ = local_hires_tokens(model, original, data, refine=False)
        output, _, patch = local_hires_tokens(model, original, data, refine=True)
        self.assertEqual(model.sizes, [(20, 20), (20, 20), (32, 32)])
        self.assertEqual(patch, 4)
        self.assertEqual(output[0, 0, 0, 9, 9], image[0, 0, 0, 36, 36])
        torch.testing.assert_close(output[0, 1], base[0, 1])

    def test_online_memory_resumes_and_is_label_free_within_each_scene(self):
        config = read_json(ROOT / "configs/training/phase4_ordered_memory.json")
        mem, changed_labels = OrderedScoreMemory(config, 16), OrderedScoreMemory(config, 16)
        xyz = np.asarray([[0., 0., 0.], [5., 0., 0.]], dtype=np.float32)
        first = np.eye(16, dtype=np.float32)[[3, 10]]
        second = .52 * np.eye(16, dtype=np.float32)[[6, 11]] + .48 * first
        frame = {"scene": "a", "sample": "A", "prev": "", "time": .5}
        mem.update(xyz, first, frame, np.array([3, 10]))
        changed_labels.update(xyz, first, frame, np.array([6, 11]))
        later = dict(frame, sample="B", prev="A", time=1.)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "memory.npz"
            mem.save(snapshot, "sig")
            resumed = OrderedScoreMemory(config, 16)
            resumed.restore(snapshot, "sig")
            with self.assertRaisesRegex(ValueError, "same checkpoint"):
                resumed.restore(snapshot, "other")
            for instance, labels in ((mem, [3, 10]), (resumed, [3, 10]), (changed_labels, [5, 12])):
                instance.update(xyz, second, later, np.asarray(labels))
            self.assertEqual(mem.summary(), resumed.summary())
            self.assertEqual(mem.summary()["results"]["ema"]["count"]["matched"], 2)
            self.assertEqual(mem.summary()["results"]["ema"]["count"]["changed"], 2)
            self.assertEqual(mem.summary()["results"]["static_gated_ema"]["count"]["changed"], 1)
            for field in ("ema", "gated", "base"):
                np.testing.assert_array_equal(mem.history[-1][field], changed_labels.history[-1][field])
            with self.assertRaisesRegex(ValueError, "unique next keyframe"):
                mem.update(xyz, second, later, np.array([3, 10]))
            mem.update(xyz, second, dict(frame, scene="b", sample="C"), np.array([3, 10]))
            np.testing.assert_array_equal(mem.history[0]["ema"], second)
        rows = [{"token": token, "lidar_token": token.lower(), "timestamp": time}
                for token, time in (("B", 1.), ("A", .5))]
        samples = [{"token": "A", "scene_token": "a", "prev": ""},
                   {"token": "B", "scene_token": "a", "prev": "A"}]
        self.assertEqual(ordered_scene_tokens(rows, samples, {"scenes": 1}), ["a", "b"])

    def test_motion_memory_matches_displaced_object_and_rejects_vacated_evidence(self):
        config = read_json(ROOT / "configs/training/phase4_motion_memory.json")
        old = {"sample_token": "A", "tracking_id": "car-1", "tracking_name": "car", "tracking_score": .9,
               "translation": [0., 0., 0.], "size": [1., 1., 1.], "rotation": [1., 0., 0., 0.]}
        new = dict(old, sample_token="B", translation=[2., 0., 0.])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracking.json"
            write_json(path, {"meta": {"use_lidar": True}, "results": {"A": [old], "B": [new]}})
            tracks = read_tracking(path, (x for x in ("A", "B")), .25)
        prob = np.eye(16, dtype=np.float32)
        memory = OrderedScoreMemory(config, 16)
        memory.update(np.array([[0., 0., 0.], [5., 0., 0.]]), prob[[3, 15]],
                      {"scene": "a", "sample": "A", "prev": "", "time": .5, "tracks": tracks["A"]}, np.array([3, 15]))
        memory.update(np.array([[2., 0., 0.], [0., 0., 0.], [5., 0., 0.]]),
                      .52 * prob[[6, 15, 15]] + .48 * prob[[3, 3, 15]],
                      {"scene": "a", "sample": "B", "prev": "A", "time": 1., "tracks": tracks["B"]}, np.array([3, 15, 15]))
        scores = memory.summary()["results"]
        self.assertEqual(scores["ema"]["tracking_strata"]["vacated_tracked_region"]["introduced_error"], 1)
        self.assertEqual(scores["motion_ema"]["tracking_strata"]["vacated_tracked_region"]["introduced_error"], 0)
        self.assertEqual(scores["motion_ema"]["tracking_strata"]["tracked_moving"]["recovered"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "motion_state.npz"
            memory.save(state, "track-resource")
            restored = OrderedScoreMemory(config, 16)
            restored.restore(state, "track-resource")
            self.assertEqual(restored.previous["tracks"], tracks["B"])
            self.assertEqual(restored.summary(), memory.summary())
            np.testing.assert_array_equal(restored.history[-1]["motion_ema"], memory.history[-1]["motion_ema"])

    def test_process_liveness_is_read_only_and_rejects_group_pids(self):
        import os
        from pointcloud_lab.campaign import process_alive

        self.assertFalse(process_alive(None))
        self.assertFalse(process_alive(-1))
        self.assertFalse(process_alive(0))
        self.assertTrue(process_alive(os.getpid()))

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

    def test_object_sizes_are_oriented_and_match_semantic_class(self):
        corners = np.array([[0., 0., 0.], [1.5, 0., 0.], [0., 1.5, 0.], [0., 0., .2]])
        targets = np.array([3, 3, 3, 6])
        first = {"token": "a", "translation": [0., 0., 0.], "size": [1., 4., 1.], "rotation": [1., 0., 0., 0.],
                 "train_id": 3}
        rotated = dict(first, token="b", size=[1., 4., .5],
                       rotation=[np.sqrt(.5), 0., 0., np.sqrt(.5)])
        index, volume = assign_boxes(corners, targets, [first, rotated])
        self.assertEqual(index.tolist(), [1, 0, 1, -1])
        np.testing.assert_allclose(volume, [4., 2.])

    def test_mmpareto_magnitude_and_direction_with_conflicting_losses(self):
        main = torch.tensor([2., 0.])
        auxiliary = torch.tensor([-1., 2.])
        (a, b), cosine = mmpareto_weights(main.square().sum(), auxiliary.square().sum(), main @ auxiliary)
        aligned = a * main + b * auxiliary
        self.assertLess(cosine.item(), 0.)
        self.assertGreater((aligned @ main).item(), 0.)
        self.assertGreater((aligned @ auxiliary).item(), 0.)
        torch.testing.assert_close(aligned.norm(), 1.5 * (main + auxiliary).norm())
        (a, b), _ = mmpareto_weights(main.square().sum(), main.square().sum(), -(main @ main))
        torch.testing.assert_close(a * main - b * main, torch.zeros(2))

    def test_dirichlet_concentration_separates_mutual_information_at_fixed_prediction(self):
        weak = torch.zeros(1, 16)
        strong = torch.full_like(weak, 20.)
        a, e = dirichlet_uncertainty(weak)
        b, f = dirichlet_uncertainty(strong)
        torch.testing.assert_close(a + e, b + f)
        self.assertGreater(b.item(), a.item())
        self.assertLess(f.item(), e.item())

    def test_streaming_tta_preserves_per_class_counts_and_checks_frame_order(self):
        probabilities = torch.eye(16)[[3, 6, 3]]
        records = [(0, "alpha", probabilities, np.array([3, 3, -1]))]
        with patch("pointcloud_lab.calibration.original_point_scores", return_value=records):
            result = stream_tta_metrics(None, ["alpha"])
            self.assertEqual(result["frames"], 1)
            self.assertEqual(result["oa_pct"], 50)
            self.assertEqual(result["per_class"]["car"]["iou_pct"], 50)
            self.assertEqual(result["confusion"][3][6], 1)
            with self.assertRaisesRegex(ValueError, "every registered point frame"):
                stream_tta_metrics(None, ["beta"])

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
