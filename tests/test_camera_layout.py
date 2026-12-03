import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from pointcloud_lab.autonomous import UnifiedSample
from pointcloud_lab.camera_layout import CameraLayout, projected_feature_maps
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
        batch["image"][0, 1, 0, 0, 0] = torch.inf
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
            # Guard encoded nonfinite data as well as invalid input RGB.
            bad_token = torch.zeros_like(maps, dtype=torch.bool)
            bad_token[..., -1, -1] = True
            return maps.masked_fill(bad_token, torch.nan), None, 4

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
