from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointcloud_lab import campaign
from pointcloud_lab.common import read_json
from pointcloud_lab.eval_conditions import RING, SE3_CONDITIONS
from pointcloud_lab.extrinsic_calibration import project, reproject_frame
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.proposal_data import CalibratedImageTransform, camera_geometry, prepare_frame
from pointcloud_lab.proposal_metrics import stream_extrinsic_scores
from pointcloud_lab.training_models import install_treatment, load_full_state
from pointcloud_lab.unified_runner import mock_ditr, predictions, read_protocol, verify_update


ROOT = campaign.ROOT
PLAN = ROOT / "configs/training/proposal_camera_calibration_2ep.json"


def camera():
    return {"sensor2lidar_rotation": np.eye(3), "sensor2lidar_translation": np.array([.05, -.06, .03]),
            "camera_intrinsics": np.array([[14., 0, 7.5], [0, 13., 7.5], [0, 0, 1]])}


def raw_frame():
    rng = np.random.default_rng(20261101)
    coords = rng.uniform((-.9, -.9, 3.), (.9, .9, 11.), size=(64, 3)).astype(np.float32)
    rgb = rng.normal(size=(len(RING), 16, 16, 3)).astype(np.float32)
    return {"coord": coords, "image": rgb, "name": "frame",
            "strength": np.ones((len(coords), 1), np.float32),
            "segment": np.arange(len(coords), dtype=np.int64) % 16}


class ExtrinsicTest(unittest.TestCase):
    def test_physical_inverse_restores_all_named_cases_and_zero_twist_gradients(self):
        raw = raw_frame()
        single_camera = {RING[0]: camera()}
        expected = camera_geometry(raw["coord"], single_camera, (16, 16), "clean")
        for condition in SE3_CONDITIONS:
            with self.subTest(condition=condition):
                fields = camera_geometry(raw["coord"], single_camera, (16, 16), condition, calibration=True)
                points = torch.from_numpy(fields["lab_camera_xyz"])
                values = torch.from_numpy(fields["lab_calib_target"][0])
                xy, support, depth, _ = reproject_frame(points, torch.from_numpy(fields["lab_camera_intrinsics"][0]),
                                                       values, 16, 16)
                torch.testing.assert_close(xy, torch.from_numpy(expected["image_coord"]), atol=2e-6, rtol=1e-6)
                torch.testing.assert_close(depth, torch.from_numpy(expected["lab_depth"]))
                self.assertTrue(torch.equal(support, torch.from_numpy(expected["image_mask"])))
        twist = torch.zeros(6, requires_grad=True)
        uv, depth = project(points[:, 0], torch.from_numpy(fields["lab_camera_intrinsics"][0, 0]), twist)
        (uv.square().mean() + depth.mean()).backward()
        self.assertTrue(twist.grad.isfinite().all() and twist.grad.abs().sum() > 0)

    def test_image_geometry_transforms_update_lens_projection_for_outside_points(self):
        raw = raw_frame()
        raw["image"] = raw["image"][:1]
        frame = prepare_frame(raw, {RING[0]: camera()}, "se3_joint", calibration=True)
        frame["image_mask"][0, 0] = False
        affine = CalibratedImageTransform.__new__(CalibratedImageTransform)

        def resize_and_flip(image, keypoints):
            xy = np.asarray(keypoints).copy()
            xy[:, 0] = 31 - 2 * xy[:, 0]
            xy[:, 1] *= 2
            return {"image": np.repeat(np.repeat(image, 2, axis=0), 2, axis=1), "keypoints": xy}

        expected = frame["image_coord"].copy()
        expected[..., 0] = 31 - 2 * expected[..., 0]
        expected[..., 1] *= 2
        affine.transform = resize_and_flip
        frame = affine(frame)
        recomputed, _, _, _ = reproject_frame(
            torch.from_numpy(frame["lab_camera_xyz"]), torch.from_numpy(frame["lab_camera_intrinsics"][0]),
            torch.zeros(1, 6), 32, 32)
        torch.testing.assert_close(recomputed, torch.from_numpy(expected), atol=2e-6, rtol=1e-6)
        self.assertFalse(frame["image_mask"][0, 0])
        torch.testing.assert_close(torch.from_numpy(frame["image_coord"][1:]), recomputed[1:], atol=2e-6, rtol=1e-6)

    def test_training_reload_and_no_inference_access_to_calibration_targets(self):
        method = "p_calib_se3"
        frame = prepare_frame(raw_frame(), {name: camera() for name in RING}, "se3_joint", calibration=True)
        data = {key: torch.from_numpy(value) for key, value in frame.items() if isinstance(value, np.ndarray)}
        data["image"] = data["image"].permute(0, 3, 1, 2)[None]
        data["offset"] = torch.tensor([len(data["coord"])])
        data["feat"] = torch.cat((data["coord"], data["strength"]), 1)
        data["grid_coord"] = ((data["coord"] - data["coord"].amin(0)) / .05).long()
        protocol = read_protocol(PLAN)
        build, api = mock_ditr()
        torch.manual_seed(20261101)
        model = build()
        install_treatment(model, api, method, protocol)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.01)
        updates = verify_update(model.train(), data, optimizer, steps=2)
        self.assertGreater(updates["updated_tensors"], 0)
        self.assertGreater(model.lab_fusion.calibrator.head[-1].weight.detach().abs().sum(), 0.)
        expected = predictions(model, data)
        altered = predictions(model, dict(data, lab_calib_target=data["lab_calib_target"] + .7))
        torch.testing.assert_close(expected, altered, atol=0, rtol=0)
        no_target = dict(data)
        no_target.pop("lab_calib_target")
        torch.testing.assert_close(expected, predictions(model, no_target), atol=0, rtol=0)
        stats = model.lab_fusion.diagnostics()["calibration"]
        self.assertGreater(stats["camera_visits"], 0)
        self.assertGreater(stats["point_camera_visits"], 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            torch.save({"state_dict": model.state_dict()}, path)
            reloaded = build()
            install_treatment(reloaded, api, method, protocol)
            load_full_state(reloaded, path)
            torch.testing.assert_close(predictions(reloaded, data), expected, atol=0, rtol=0)

    def test_queue_schedules_calibration_and_direct_controls_without_dense_predictions(self):
        suite = read_json(ROOT / "configs/training/phase4_b1_b25_suite.json")
        _, jobs, pending = expand(suite, ROOT, ROOT / "not_created", ("EXP-B-SE3",),
                                  resources={}, method="p_calib_se3")
        self.assertFalse(pending)
        self.assertEqual({job["method"] for job in jobs if job["kind"] == "train"},
                         {"control", "p_center", "p_calib_aux", "p_calib_se3"})
        evals = [job for job in jobs if job["kind"] == "eval"]
        self.assertEqual(len(evals), 36)
        by_id = {job["id"]: job for job in jobs}
        self.assertTrue(all("--metrics-only" in command(dict(job, gpu="0"), ROOT, by_id, 6019) for job in evals))

    def test_validation_scores_distance_using_original_points(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            np.asarray([[2, 0, 0, 0, 0], [15, 0, 0, 0, 0], [35, 0, 0, 0, 0]],
                       dtype=np.float32).tofile(root / "raw/points.bin")
            (root / "infos.pkl").write_bytes(pickle.dumps([{"lidar_token": "one", "lidar_path": "points.bin"}]))
            probabilities = torch.eye(16)[:3]
            labels = np.array([0, 9, 2])
            with patch("pointcloud_lab.calibration.original_point_scores",
                       return_value=iter([(0, "one", probabilities, labels)])):
                result = stream_extrinsic_scores(None, {"info": str(root / "infos.pkl"), "data_root": str(root)}, ["one"])
            self.assertAlmostEqual(result["oa_pct"], 200. / 3.)
            self.assertEqual([result["groups"][key]["oa_pct"]
                              for key in ("range_lt15", "range_15_35", "range_ge35")], [100., 0., 100.])
