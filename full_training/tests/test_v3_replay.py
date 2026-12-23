import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.v3 import replay


class RoutingReplayTests(unittest.TestCase):
    def test_cross_block_uses_actual_last_writing_camera(self):
        coords = np.zeros((3, 6, 2), dtype=np.float32)
        coords[:, 0, 0] = [1, 15, 29]
        coords[:, 1, 0] = [1, 1, 1]
        views = np.zeros((3, 6), dtype=bool)
        views[:2, :2] = True
        frame = {"segment": np.array([0, 1, 1]), "fragment_list": [
            {"index": np.arange(3), "image_coord": coords, "image_mask": views}]}
        chain = [[np.array([0, 0, 1]), np.array([0, 0]), np.array([0]), np.array([0])]]
        mixed, isolation, cross, seen = replay.geometry_facts(frame, chain)
        self.assertTrue(mixed.all())
        self.assertEqual(isolation.tolist(), [True, True, False])
        self.assertFalse(cross.any())
        self.assertTrue(seen.all())

    def test_real_pool_difference_detects_invalid_max_contamination(self):
        source = {"image_feat": torch.tensor([[1., 2.], [9., 0.], [3., 4.]])}
        output = {"feat": torch.zeros(2, 1), "pooling_inverse": torch.tensor([0, 0, 1]),
                  "image_feat": torch.tensor([[9., 2.], [3., 4.]])}
        valid, changed = replay.projection_pool_difference(source, output, torch.tensor([True, False, True]))
        self.assertTrue(changed)
        self.assertTrue(valid.all())
        _, unchanged = replay.projection_pool_difference(source, output, torch.tensor([True, True, True]))
        self.assertFalse(unchanged)

    def test_visible_fragmentation_checks_same_class_depth_and_cross_block(self):
        uv = np.zeros((4, 6, 2), dtype=np.float64)
        uv[:, 0, 0] = [13, 15, 16, 16]
        legal = np.zeros((4, 6), dtype=bool)
        legal[:, 0] = True
        depth = np.ones((4, 6)) * 10
        depth[2, 0] = 12
        attributes = {"v3_known": legal.copy(), "v3_reject": np.zeros_like(legal), "v3_depth": depth}
        reader = SimpleNamespace(scaled_uv=uv, raw_legal=legal, attributes=attributes)
        hit, known = replay.visible_fragmentation(reader, np.array([1, 1, 1, 2]), np.array([1, 0, 0, 0]))
        self.assertEqual(hit.tolist(), [False, True, False, False])
        self.assertTrue(known.all())


if __name__ == "__main__":
    unittest.main()
