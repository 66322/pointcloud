import ast
import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import default_collate

from pointcloud_lab.autonomous import UnifiedSample
from pointcloud_lab.camera_layout import CameraLayout, CollectCameraMetadata, camera_asset, projected_feature_maps
from pointcloud_lab.eval_conditions import RING
from pointcloud_lab.het_coverage import NamedCameraReader
from pointcloud_lab.interventions import assign_variant
from pointcloud_lab.sensor_profile import NUSCENES, SEMANTICKITTI, SEMANTICSTF
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr
from test_upstream_optimizer import upstream_root


def sample(views, frames=1):
    n = frames * 3
    return {"coord": torch.arange(n * 3).reshape(n, 3).float(), "feat": torch.ones(n, 4),
            "grid_coord": torch.zeros(n, 3, dtype=torch.int), "offset": torch.arange(1, frames + 1) * 3,
            "index": torch.arange(n - 1, -1, -1),
            "image": torch.arange(1, frames * views + 1).float().reshape(frames, views, 1, 1, 1)
                          .expand(frames, views, 3, 8, 12).clone(),
            "image_mask": torch.ones(n, views, dtype=torch.bool), "image_coord": torch.full((n, views, 2), 3.)}


def prepare(batch, patch_size=4):
    return UnifiedSample.from_pointcept(batch).projected_inputs(batch, patch_size)


class CameraLayoutTest(unittest.TestCase):
    def test_native_profiles_and_named_conditions(self):
        six = NUSCENES.camera_layout.frame()
        self.assertEqual(six.names, ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
                                     "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"))
        one_remaining = six.select({NUSCENES.front})
        self.assertEqual(sum(one_remaining.available), 1)
        self.assertEqual(one_remaining.layout.native_count, 6)
        self.assertEqual(NUSCENES.neighbors, tuple(zip(RING, (*RING[1:], RING[0]))))
        self.assertNotEqual(six.names, RING)
        for profile, native in ((SEMANTICKITTI, "image_2"), (SEMANTICSTF, "CAM_FRONT")):
            with self.subTest(dataset=profile.name):
                refs = {native: Path("calibration.json")}
                single = profile.camera_layout.frame(sizes_hw={native: (375, 1242)}, calibration_refs=refs)
                self.assertEqual(single.layout.native_count, 1)
                self.assertEqual(single.names, (native,))
                self.assertEqual(single.front_index, 0)
                self.assertEqual(single.sizes_hw, ((375, 1242),))
                self.assertEqual(single.calibration_refs, (refs[native],))
                self.assertEqual(single.select({native}), single)
                self.assertEqual(single.select(()).available, (False,))
                self.assertTrue(single.select(()).image_present)
                self.assertFalse(profile.camera_layout.frame(image_present=False).image_present)

    def test_camera_reorder_keeps_names_sizes_masks_and_projected_values_aligned(self):
        layout = CameraLayout("fixture", ("left", "front", "right"), "front", "frame calibration")
        sizes = {"front": (7, 10), "left": (8, 12), "right": (6, 12)}
        original = layout.frame(sizes_hw=sizes, available=("front", "left"))
        rotated = layout.frame(order=("right", "left", "front"), sizes_hw=sizes, available=("front", "left"))
        self.assertEqual(rotated.front_index, 2)
        self.assertEqual(rotated.sizes_hw, ((6, 12), (8, 12), (7, 10)))
        self.assertEqual(rotated.available, (False, True, True))
        with self.assertRaisesRegex(ValueError, "permutation"):
            layout.frame(order=("front", "left"))
        build, api = mock_ditr()
        batch = sample(3)
        # Give each point only one surviving view so last-camera precedence stays unambiguous.
        batch["image_mask"][0, :2] = torch.tensor([True, False])
        batch["image_mask"][1:, :2] = torch.tensor([False, True])
        order = [2, 0, 1]
        other = dict(batch, image=batch["image"][:, order], image_coord=batch["image_coord"][:, order],
                     image_mask=batch["image_mask"][:, order])
        results = []
        model = build()
        for data, cameras in ((batch, original), (other, rotated)):
            inputs = prepare(dict(data, cam_valid_mask=torch.tensor([cameras.available]),
                                  lab_image_sizes=torch.tensor([cameras.sizes_hw])))
            maps, patch_size = projected_feature_maps(model.backbone.img_enc, inputs, api.get_image_feat)
            results.append(api.assign_image_feat(inputs, maps, patch_size, None))
        torch.testing.assert_close(*results)

    def test_old_nuscenes_input_has_identical_features_assignment_and_contract(self):
        for views in (1, 6):
            with self.subTest(views=views):
                batch = sample(views, frames=2)
                batch["unmix3d_offset"], batch["offset"] = batch["offset"], torch.tensor([6])
                batch["image_mask"][1, 0] = False
                build, api = mock_ditr()
                encoder = build().backbone.img_enc
                legacy_maps, _, legacy_patch = api.get_image_feat(encoder, batch)
                legacy = api.assign_image_feat(batch, legacy_maps, legacy_patch, None)
                inputs = prepare(batch)
                maps, patch_size = projected_feature_maps(encoder, inputs, api.get_image_feat)
                torch.testing.assert_close(api.assign_image_feat(inputs, maps, patch_size, None), legacy, rtol=0, atol=0)
                for key in ("coord", "feat", "grid_coord", "offset", "index", "unmix3d_offset"):
                    self.assertIs(inputs[key], batch[key])

    def test_overlapping_camera_order_distinguishes_last_and_mean(self):
        batch = sample(2)
        maps = batch["image"][:, :, :1, :1, :1]
        reordered = dict(batch, image=batch["image"].flip(1), image_mask=batch["image_mask"].flip(1),
                         image_coord=batch["image_coord"].flip(1))
        expected = {"last": (2., 1.), "mean": (1.5, 1.5)}
        for mode, (before, after) in expected.items():
            original = assign_variant(prepare(batch), maps, 16, mode=mode)
            reversed_order = assign_variant(prepare(reordered), maps.flip(1), 16, mode=mode)
            torch.testing.assert_close(original, torch.full_like(original, before))
            torch.testing.assert_close(reversed_order, torch.full_like(reversed_order, after))

    def test_reader_and_transformed_camera_metadata_distinguish_file_errors(self):
        import numpy as np

        with TemporaryDirectory() as root:
            cameras = {name: {"data_path": f"samples/{name}.jpg"} for name in reversed(RING)}
            dataset = SimpleNamespace(data_root=root, data_list=[{"cams": cameras}])
            raw = dict(name="frame", image_mask=np.ones((2, 6), dtype=bool))
            missing = NamedCameraReader(dataset, lambda _: raw, "none", camera_metadata=True)(0)
            self.assertFalse(missing["cam_valid_mask"].any())
            front = NamedCameraReader(dataset, lambda _: raw, "only_front", camera_metadata=True)(0)
            self.assertEqual(front["cam_valid_mask"].nonzero()[1].tolist(), [5])
            sample_fields = dict(sample(6), image=torch.ones(1, 6, 3, 7, 9),
                                 cam_valid_mask=torch.from_numpy(front["cam_valid_mask"]))
            transformed = CollectCameraMetadata()(sample_fields)
            self.assertEqual(transformed["lab_image_sizes"].tolist(), [[[7, 9]] * 6])
            self.assertEqual(prepare(transformed)["lab_projected_camera_indices"].tolist(), [5])
            self.assertIsNone(prepare(dict(transformed, cam_valid_mask=torch.from_numpy(missing["cam_valid_mask"]))))
            with self.assertRaises(FileNotFoundError):
                NamedCameraReader(dataset, lambda _: camera_asset(root, "missing.png").read_bytes(),
                                  "none", camera_metadata=True)(0)
            cameras[RING[0]]["data_path"] = "../outside.png"
            with self.assertRaisesRegex(ValueError, "relative path"):
                NamedCameraReader(dataset, lambda _: self.fail("unsafe path reached reader"),
                                  "clean", camera_metadata=True)(0)

    def test_pinned_pointcept_collect_and_mix3d_preserve_frame_camera_metadata(self):
        root = upstream_root()
        if root is None:
            self.skipTest("Needs pinned Pointcept Collect and collate source")
        namespace = dict(torch=torch, Mapping=Mapping, Sequence=Sequence, random=SimpleNamespace(random=lambda: 0.),
                         default_collate=default_collate)
        for relative, names in (("transform.py", {"Collect"}), ("utils.py", {"collate_fn", "point_collate_fn"})):
            path = root / "pointcept/datasets" / relative
            nodes = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
            self.assertEqual({node.name for node in nodes}, names)
            for node in nodes:
                node.decorator_list = []
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        frames = []
        for mask in ([True, False], [False, True]):
            fields = dict(sample(2), cam_valid_mask=torch.tensor([mask]))
            del fields["offset"]
            collect = namespace["Collect"](keys=tuple(fields) + ("lab_image_sizes",))
            frames.append(collect(CollectCameraMetadata()(fields)))
        batch = namespace["point_collate_fn"](frames, mix_prob=1.)
        self.assertEqual(batch["offset"].tolist(), [6])
        self.assertEqual(batch["unmix3d_offset"].tolist(), [3, 6])
        self.assertEqual(batch["lab_image_sizes"].shape, (2, 2, 2))
        self.assertEqual(prepare(batch)["lab_projected_camera_indices"].tolist(), [0, 3])

    def test_pinned_ditr_extraction_and_last_camera_assignment(self):
        root = upstream_root()
        path = root / "pointcept/models/point_transformer_v3/utils.py" if root else None
        if path is None or not path.is_file() or importlib.util.find_spec("einops") is None:
            self.skipTest("Needs the pinned DITR image utilities and einops")
        spec = importlib.util.spec_from_file_location("ditr_camera_utils", path)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        build, _ = mock_ditr()
        encoder = build().backbone.img_enc
        batch = sample(6, frames=2)
        batch["image_mask"][:3, (1, 3, 5)] = False
        batch["image_mask"][3:, (0, 2, 4)] = False
        original_maps, _, patch_size = api.get_image_feat(encoder, batch)
        inputs = prepare(batch)
        maps, new_patch = projected_feature_maps(encoder, inputs, api.get_image_feat)
        expected = api.assign_image_feat(batch, original_maps, patch_size)
        torch.testing.assert_close(api.assign_image_feat(inputs, maps, new_patch), expected)

    def test_all_missing_and_absent_images_take_exact_point_fallback(self):
        build, api = mock_ditr()
        model = build()
        install_treatment(model, api, "autonomy_c", {"seed": 20261101, "camera_dropout": .2}, reloading=True)
        model.eval()
        with patch.object(model.backbone.img_enc, "forward", wraps=model.backbone.img_enc.forward) as forward:
            for views in (1, 6):
                with self.subTest(views=views):
                    batch = sample(views)
                    batch["image"][:] = torch.nan
                    missing = dict(batch, cam_valid_mask=torch.zeros((1, views), dtype=torch.bool))
                    absent = {k: v for k, v in batch.items() if not k.startswith("image")}
                    self.assertIsNone(prepare(missing))
                    self.assertIsNone(prepare(absent))
                    torch.testing.assert_close(model(missing)["seg_logits"], model(absent)["seg_logits"], rtol=0, atol=0)
            self.assertEqual(forward.call_count, 0)

    def test_per_frame_camera_masks_nonfinite_pixels_and_gradient_isolation(self):
        batch = sample(6, frames=2)
        available = torch.tensor([[False, True, False, False, False, False],
                                  [True, False, False, False, False, False]])
        batch["image"][~available] = torch.nan
        batch["image"].requires_grad_()
        batch["cam_valid_mask"] = available
        inputs = prepare(batch)
        self.assertEqual(inputs["lab_projected_camera_indices"].tolist(), [1, 6])
        self.assertTrue(torch.equal(inputs["image_mask"], available.repeat_interleave(3, dim=0)))
        encoder = nn.Conv2d(3, 1, kernel_size=4, stride=4, bias=False)

        def extract(model, inputs):
            rgb = inputs["image"]
            self.assertEqual(rgb.shape[:2], (1, 2))
            self.assertTrue(torch.isfinite(rgb).all())
            maps = model(rgb.flatten(0, 1)).unsqueeze(0)
            return maps, None, 4

        maps, patch_size = projected_feature_maps(encoder, inputs, extract)
        self.assertTrue(torch.isfinite(maps).all())
        self.assertTrue(torch.equal(maps[~available], torch.zeros_like(maps[~available])))
        _, api = mock_ditr()
        fused = api.assign_image_feat(inputs, maps, patch_size, None)
        fused.sum().backward()
        self.assertTrue(torch.isfinite(encoder.weight.grad).all())
        grad = batch["image"].grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(float(grad[~available].abs().sum()), 0.)
        self.assertGreater(float(grad[available].abs().sum()), 0.)

    def test_rejects_nonfinite_values_from_active_rgb_and_encoder_before_fusion(self):
        batch = sample(1)
        for value in (torch.nan, torch.inf, -torch.inf):
            with self.subTest(value=value):
                current = dict(batch, image=batch["image"].clone())
                current["image"][0, 0, 0, 0, 0] = value
                with self.assertRaisesRegex(FloatingPointError, "RGB pixels"):
                    projected_feature_maps(None, prepare(current), lambda *_: self.fail("invalid RGB reached encoder"))
                with self.assertRaisesRegex(FloatingPointError, "visual features"):
                    projected_feature_maps(None, prepare(batch), lambda *_: (torch.full((1, 1, 2, 2, 3), value), None, 4))

    def test_invalid_coordinates_geometric_mask_and_per_view_resolution(self):
        batch = sample(3)
        batch["lab_image_sizes"] = torch.tensor([[[8, 12], [4, 6], [8, 9]]])
        batch["lab_geometric_mask"] = batch["image_mask"].clone()
        batch["lab_geometric_mask"][2, 2] = False
        batch["image_coord"][:] = torch.tensor([[[float("nan"), 0], [6, 0], [8, 7]],
                                                [[0, float("inf")], [5, 3], [9, 0]],
                                                [[-1, 0], [0, 4], [1, 1]]])
        inputs = prepare(batch, patch_size=5)
        expected = torch.tensor([[False, False, True], [False, True, False], [False, False, False]])
        self.assertTrue(torch.equal(inputs["image_mask"], expected))
        self.assertEqual(inputs["image"].shape[-2:], (10, 15))
        self.assertTrue(torch.isfinite(inputs["image_coord"]).all())
        self.assertTrue(batch["image_mask"].all())
        self.assertTrue(torch.isnan(batch["image_coord"][0, 0, 0]))

    def test_rejects_mismatched_point_counts_offsets_and_camera_shapes(self):
        batch = sample(1, frames=2)
        for fields, message in (({"image_coord": batch["image_coord"][:-1]}, "point and camera axes"),
                                ({"image_mask": batch["image_mask"][:-1]}, "point and camera axes"),
                                ({"offset": torch.tensor([5, 4])}, "nondecreasing"),
                                ({"offset": torch.tensor([2, 5])}, "point count"),
                                ({"offset": torch.tensor([6])}, "per image frame"),
                                ({"cam_valid_mask": torch.ones(2, 2, dtype=torch.bool)}, "availability"),
                                ({"lab_image_sizes": torch.ones(2, 1)}, "height-width"),
                                ({"lab_image_sizes": torch.tensor([[[9, 12]], [[8, 12]]])}, "batch canvas")):
            with self.subTest(fields=list(fields)), self.assertRaisesRegex(ValueError, message):
                prepare(dict(batch, **fields))
