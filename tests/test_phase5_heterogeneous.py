import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from pointcloud_lab import semantic_kitti as sk
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.eval_conditions import RING
from pointcloud_lab.het_coverage import Coverage, NamedCameraReader, selected_views
from pointcloud_lab.phase4_audit import audit
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.phase4_multimodal import partial_camera_data
from pointcloud_lab.point_branch import PointVoxelRangeInteraction
from pointcloud_lab.proposal_data import camera_geometry, prepare_frame, route_groups
from pointcloud_lab.proposal_model import ProposalFusion, encode_views
from pointcloud_lab.semantic_kitti_benchmark import inspect

ROOT = Path(__file__).resolve().parents[1]


def camera():
    return {"sensor2lidar_rotation": np.eye(3), "sensor2lidar_translation": np.zeros(3),
            "camera_intrinsics": np.eye(3)}


class Phase5Tests(unittest.TestCase):
    def test_named_selection_respects_storage_order_and_epoch(self):
        names = tuple(reversed(RING))
        raw = {"name": "lidar-token", "image_mask": np.ones((3, 6), dtype=bool)}
        dataset = SimpleNamespace(data_list=[{"cams": dict.fromkeys(names)}])
        front = NamedCameraReader(dataset, lambda _: raw, "only_front")(0)
        np.testing.assert_array_equal(front["image_mask"].sum(0), [0, 0, 0, 0, 0, 3])
        self.assertTrue(raw["image_mask"].all())
        a = selected_views(names, "random_one", raw["name"])
        self.assertEqual(a, selected_views(RING, "random_one", raw["name"]))
        self.assertGreater(len({selected_views(names, "random_one", raw["name"], n) for n in range(30)}), 1)

    def test_single_zero_and_multiple_camera_geometry_and_fusion(self):
        points = np.array([[1, 1, 1], [5, 1, 1], [0, 1, -1]], dtype=np.float32)
        names = ("front", "side", "rear", "high", "low")
        for count in (0, 1, 5, 6):
            with self.subTest(cameras=count):
                order = RING if count == 6 else names[:count]
                cameras = {name: camera() for name in order}
                sizes = [(8, 4), (8, 8), (8, 16), (8, 4), (8, 8), (8, 16)][:count] or (8, 4)
                geo = camera_geometry(points, cameras, sizes, "clean",
                                      neighbors=None if count == 6 else [("front", "side")])
                if count > 1:
                    self.assertFalse(geo["image_mask"][1, 0])
                    self.assertTrue(geo["image_mask"][1, 1])
                    self.assertTrue(geo["lab_pose"][0, 0, 1, 0])
                self.assertEqual(route_groups(geo)["no_current_view"].sum(), 1 if count > 1 else 2 if count else 3)
                data = {k: torch.as_tensor(v) for k, v in geo.items()}
                data.update(coord=torch.from_numpy(points), offset=torch.tensor([3]),
                            image=torch.ones(1, count, 3, 16, 16), lab_depth_ok=torch.tensor([True]))
                encoder = SimpleNamespace(output_channels=2, patch_size=4)
                maps, patch = encode_views(encoder, lambda *_: (torch.ones(1, count, 2, 4, 4), None, 4),
                                           data, False)
                fusion = ProposalFusion("p_center", 2, 4, 8)
                base = torch.ones(3, 4, requires_grad=True)
                fused, missing, _ = fusion(base, data, maps, patch)
                fused.square().mean().backward()
                self.assertTrue(base.grad.isfinite().all())
                self.assertEqual(int(missing.sum()), 1 if count > 1 else 2 if count else 3)
                clone = ProposalFusion("p_center", 2, 4, 8)
                clone.load_state_dict(fusion.state_dict(), strict=True)
                torch.testing.assert_close(clone(base, data, maps, patch)[0], fused)

    def test_fixed_reference_does_not_change_with_conditions(self):
        xyz = np.array([[1., 0, 1], [-1., 0, 1], [0, 1., 1]])
        cams = {name: camera() for name in ("front", "back")}
        names = tuple(cams)
        visible = np.array([[1, 0], [0, 1], [0, 0]], dtype=bool)
        target, pred = np.array([0, 1, -1]), np.array([0, 0, 0])
        for chosen in ((), ("front",), ("back",)):
            acc = Coverage(("a", "b"))
            acc.add(xyz, cams, "front", visible, names, chosen, target, pred)
            report = acc.result()
            self.assertEqual(report["all"]["all_points"]["points"], 3)
            self.assertEqual(report["reference_front_invisible"]["segmentation"]["confusion"], [[0, 0], [1, 0]])
            self.assertEqual(report["all"]["all_points"]["covered"], len(chosen))

    def test_heterogeneous_rgb_resize_scales_pixels_and_intrinsics(self):
        cams = {name: camera() for name in ("front", "back")}
        raw = {"name": "frame", "coord": np.array([[3, 2, 1], [5, 2, 1]], dtype=np.float32),
               "strength": np.ones((2, 1)), "segment": np.array([0, 1]),
               "image": [np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.uint8)]}
        out = prepare_frame(raw, cams, "clean", output_hw=(8, 8), calibration=True)
        self.assertEqual(out["image"].shape, (2, 8, 8, 3))
        np.testing.assert_array_equal(out["image_mask"], [[True, True], [False, True]])
        np.testing.assert_allclose(out["image_coord"][0], [[6, 4], [3, 2]])
        np.testing.assert_allclose(out["lab_camera_intrinsics"][0, 0].diagonal(), [2, 2, 1])

    def test_partial_training_and_native_64_ring_range(self):
        for count in (0, 1, 5):
            data = {"offset": torch.tensor([2, 5]), "coord": torch.zeros(5, 3),
                    "image_mask": torch.ones(5, count, dtype=torch.bool)}
            result = partial_camera_data(data, torch.Generator().manual_seed(5), switched=False, available_views=count)
            self.assertEqual(result["image_mask"].shape, (5, count))
            self.assertTrue((result["image_mask"].sum(1) < count).all() if count else True)
        layer = PointVoxelRangeInteraction(3, bins=8, ring_count=64)
        feat = torch.ones(2, 3)
        torch.testing.assert_close(layer(feat, torch.ones(2, 3), torch.tensor([32, 63])), feat)

    def test_native_kitti_reads_packed_labels_projection_and_real_times(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seq = root / "dataset/sequences/08"
            for part in ("velodyne", "labels", "image_2"):
                (seq / part).mkdir(parents=True)
            (seq / "calib.txt").write_text("P2: 2 0 0 2 0 2 0 0 0 0 1 0\nTr: 1 0 0 0 0 1 0 0 0 0 1 0\n")
            (seq / "times.txt").write_text("0\n0.095\n")
            xyz = np.array([[1, 1, 1, .2], [1, 0, -1, .4], [8, 1, 1, .6]], dtype="<f4")
            for i in range(2):
                name = f"{i:06d}"
                xyz.tofile(seq / f"velodyne/{name}.bin")
                np.array([(42 << 16) | 252, 40, 0], dtype="<u4").tofile(seq / f"labels/{name}.label")
                Image.new("RGB", (12 + i, 8)).save(seq / f"image_2/{name}.png")
            scan = sk.scans(root, "val")[0]
            data = sk.read_frame(scan)
            np.testing.assert_array_equal(data["segment"], [0, 8, -1])
            np.testing.assert_array_equal(data["image_mask"][:, 0], [True, False, False])
            np.testing.assert_allclose(data["image_coord"][0, 0], [4, 2])
            self.assertFalse(sk.read_frame(scan, image_off=True)["image_mask"].any())
            self.assertNotIn("image", sk.read_frame(scan, with_images=False))
            report = inspect(root, None, None)
            self.assertEqual(report["actual_previous_scan_gap_seconds_range"], [.095, .095])
            self.assertEqual(report["native_image_hw"], [(8, 12), (8, 13)])

    def test_queue_common_matrix_and_protected_controller_paths(self):
        suite = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        out = Path("preview")
        _, diag, _ = expand(suite, ROOT, out)
        self.assertEqual(Counter(job["kind"] for job in diag), {"cpu_diag": 2, "diag_eval": 6})
        _, remaining, _ = expand(suite, ROOT, out, ["EXP-HET-D2"], method="only_back")
        self.assertEqual([j["het_condition"] for j in remaining], ["only_back"])
        protocols, jobs, _ = expand(suite, ROOT, out, ["EXP-HET-P1-A"])
        by_id = {job["id"]: dict(job, gpu="0") for job in jobs}
        self.assertEqual(Counter(job["kind"] for job in jobs), {"train": 4, "eval": 22})
        self.assertEqual(len({p["epochs"] for p in protocols.values()}), 1)
        longer, verification, _ = expand(suite, ROOT, out, ["EXP-HET-P1-A-10EP"])
        self.assertEqual({p["epochs"] for p in longer.values()}, {10})
        self.assertEqual(Counter(job["kind"] for job in verification), {"train": 4, "eval": 22})
        for job in by_id.values():
            argv = command(job, out, by_id, 6019)
            if job["kind"] == "eval":
                self.assertIn("--het-condition", argv)
                self.assertIn("--metrics-only", argv)
            else:
                self.assertIn("--split-checkpoint", argv)

    def test_frozen_receipt_keeps_missing_ids_unclassified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = read_json(ROOT / "configs/training/phase4_b1_b25_suite.json")
            _, static, _ = expand(spec, ROOT, root, ["EXP-D4"])
            job = dict(static[0], status="completed")
            directory = Path(job["output"])
            directory.mkdir(parents=True)
            write_json(directory / "status.json", {"status": "completed"})
            write_json(directory / "summary.json", {"counts": {}})
            write_json(root / "queue.json", {"jobs": [job]})
            receipt = audit(root, ROOT, spec)
            self.assertEqual(receipt["frozen_counts"], {"cpu_diag": 1})
            self.assertEqual(receipt["diagnostics_with_completed_artifacts"], 1)
            self.assertIn(static[1]["id"], receipt["current_only"])
            self.assertIsNone(receipt["recorded_reused_ids"])
            self.assertTrue(receipt["queue_unchanged_during_read"])
