"""V3 view and visual wiring regressions at the real trainer-facing boundaries."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiments.fusion._ditr_base import pipeline
from experiments.fusion.scale_division import model as scale_model
from experiments.v3.conditions.point_conditions import sample_camera_keep
from experiments.v3.data_wiring import configure_dataset, configure_evaluation_dataset, set_epoch
from experiments.v3.host_conditions import HostConditions, choose_visual
from experiments.v3.masks import CAMERA_ORDER, keep_camera_mask


class CameraDataset(Dataset):
    """Use a noncanonical raw camera order and different pixels in every view."""

    names = tuple(reversed(CAMERA_ORDER))

    def __init__(self):
        self.data_list = [{"cams": self.names, "token": "sample", "lidar_token": "lidar"}]

    def get_data(self, index):
        return {"name": "lidar", "coord": np.ones((2, 3), np.float32),
                "segment": np.zeros(2, np.int64), "image_coord": np.ones((2, 6, 2), np.float32),
                "image_mask": np.ones((2, 6), bool),
                "image": np.tile(np.arange(1, 7, dtype=np.uint8)[:, None, None, None], (1, 4, 5, 3))}

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self.get_data(index)["image_mask"]


def protocol(view, *conditions):
    return {"v3": {"enabled": True, "train_view": view, "seed": 24549500,
                   "conditions": list(conditions)}}


class TestViewWiring(unittest.TestCase):
    def test_front_training_and_eval_use_same_pixels_and_mask(self):
        spec = protocol("only_front")
        train = configure_dataset(CameraDataset(), spec, training=True)
        validation = configure_dataset(CameraDataset(), spec, training=False)
        evaluation = configure_evaluation_dataset(CameraDataset(), spec, "only_front", pipeline=pipeline)
        items = [dataset.get_data(0) for dataset in (train, validation, evaluation)]
        expected = [False] * 5 + [True]
        for item in items:
            self.assertEqual(item["image_mask"][0].tolist(), expected)
            self.assertTrue(np.array_equal(item["image"][:5], np.zeros_like(item["image"][:5])))
            self.assertTrue((item["image"][-1] == 6).all())
        self.assertTrue(evaluation.get_data.raw6.all(), "Blanking may not change raw6")
        none = configure_evaluation_dataset(CameraDataset(), spec, "none", pipeline=pipeline)
        self.assertFalse(none.get_data(0)["image_mask"].any())
        self.assertFalse(none.get_data(0)["image"].any())
        with self.assertRaisesRegex(ValueError, "Permanent front"):
            configure_evaluation_dataset(CameraDataset(), spec, "clean", pipeline=pipeline)
        with self.assertRaisesRegex(ValueError, "TTA10"):
            configure_evaluation_dataset(CameraDataset(), spec, "none", pipeline=pipeline, tta=10)

    def test_dropout_is_per_original_frame_and_epoch_visible_to_spawn_worker(self):
        spec = protocol("six", "F07a")
        dataset = configure_dataset(CameraDataset(), spec, training=True)
        key = ("sample", "lidar")
        expected = [sample_camera_keep(spec["v3"]["seed"], epoch, [key])[0].flip(0) for epoch in range(10)]
        second = next(epoch for epoch in range(1, 10) if not torch.equal(expected[epoch], expected[0]))
        loader = DataLoader(dataset, num_workers=1, persistent_workers=True, multiprocessing_context="spawn")
        try:
            for epoch in (0, second, 0):
                set_epoch(dataset, epoch)
                actual = next(iter(loader))[0, 0]
                self.assertTrue(torch.equal(actual, expected[epoch]))
                raw = dataset.get_data(0)
                self.assertEqual(raw["image"].any(axis=(1, 2, 3)).tolist(), actual.tolist())
        finally:
            del loader
        validation = configure_dataset(CameraDataset(), spec, training=False)
        self.assertTrue(validation.get_data(0)["image_mask"].all())
        front_dropout = configure_dataset(CameraDataset(), protocol("only_front", "F07a"), training=True)
        for epoch in (0, second):
            set_epoch(front_dropout, epoch)
            actual = front_dropout.get_data(0)["image_mask"][0].tolist()
            self.assertEqual(actual, [False] * 5 + [bool(expected[epoch][-1])])

    def test_numpy_view_vector_is_valid(self):
        keep = np.array([True, False, False, False, False, False])
        self.assertTrue(np.array_equal(keep_camera_mask(keep), keep))


class AmpVisual(nn.Module):
    condition = "shallow_rgb"

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, image, uv):
        return (self.weight * image[:, :1, :1, :1].reshape(1, 1, 1)).expand(1, uv.shape[1], 2).half()


class Point(dict):
    def __getattr__(self, name):
        return self[name]

    def __setattr__(self, name, value):
        self[name] = value


class TestVisualHostWiring(unittest.TestCase):
    def test_amp_visual_rows_scatter_by_original_frame_and_last_camera(self):
        runtime = SimpleNamespace(visual=AmpVisual(), _tap_maps=None)
        # Mix3D combines the point offsets, but images retain the two original frame slots.
        data = {"coord": torch.zeros(4, 3), "offset": torch.tensor([4]),
                "unmix3d_offset": torch.tensor([2, 4]), "image_coord": torch.zeros(4, 6, 2),
                "image": torch.arange(12.).reshape(2, 6, 1, 1, 1)}
        views = torch.tensor([[True, True, False, False, False, False], [False]*6,
                              [False, False, True, False, False, False], [True]*6])
        output = HostConditions.visual_increments(runtime, data, views, torch.zeros(4, 2))["5cm"]
        self.assertEqual(output.dtype, torch.float32)
        torch.testing.assert_close(output[:, 0], torch.tensor([1., 0., 8., 11.]))
        output.sum().backward()
        torch.testing.assert_close(runtime.visual.weight.grad, torch.tensor(40.))

    def test_depth_rejection_respects_unknown_and_alternate_views(self):
        runtime = SimpleNamespace(names={"F05a-Z"})
        views = torch.tensor([[True, True, True], [False, True, True]])
        data = {"v3_known": torch.tensor([[True, False, True], [True, True, False]]),
                "v3_reject": torch.tensor([[True, True, False], [True, True, True]])}
        result = HostConditions.filter_views(runtime, data, views)
        self.assertEqual(result.tolist(), [[False, True, True], [False, False, True]])

    def test_first_control_variants_are_capacity_matched(self):
        for name, variant in (("I-continuous", "copy"), ("I08a", "rr"), ("I-layer", "both24")):
            self.assertEqual(choose_visual({"I-control", name}, {})[1], variant)
        with self.assertRaisesRegex(ValueError, "capacity-matched"):
            choose_visual({"I-control", "I08a"}, {"visual_variant": "split"})

    def test_f04b_adds_fine_increment_after_difference_and_only_target_rows(self):
        parent = Point(feat=torch.zeros(3, 1), image_feat=torch.tensor([[2.], [4.], [100.]]),
                       lab_image_valid=torch.ones(3, dtype=torch.bool), lab_frame_group=torch.zeros(3, dtype=torch.long),
                       lab_own_camera=torch.zeros(3, dtype=torch.long), lab_block=torch.tensor([0, 1, 0]),
                       v3_visual_fine=torch.tensor([[5.], [7.], [999.]]))
        inverse = torch.tensor([0, 0, 1])
        point = Point(feat=torch.zeros(2, 1), pooling_parent=parent, pooling_inverse=inverse)
        layer = SimpleNamespace(proj=lambda p: p, proj_skip=lambda p: p, proj_image_feat=nn.Identity(),
                                training=False, traceable=False, lab_stats=None,
                                lab_state={"inverses": {0: inverse, 1: torch.arange(2), 2: torch.arange(2)},
                                           "sizes": {0: 2, 1: 2, 2: 2}})
        actual = scale_model.detail_unpool_forward(layer, point).feat[:, 0]
        # Baseline difference = -1,+1; the third point is alone in its 40cm group.
        torch.testing.assert_close(actual, torch.tensor([4., 8., 0.]))


if __name__ == "__main__":
    unittest.main()
