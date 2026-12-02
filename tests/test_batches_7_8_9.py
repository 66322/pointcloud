import unittest
from pathlib import Path

import torch

from pointcloud_lab.campaign import make_jobs, validate_plan
from pointcloud_lab.common import read_json
from pointcloud_lab.extensions_b23_b25 import InvalidFeatureIsolator, LongTailSmallObjectLoss, MultiViewAggregator
from pointcloud_lab.phase4_methods import BLOCKED_METHODS, EXTERNAL_METHODS, PHASE4_METHODS
from pointcloud_lab.phase4_sampling import CorrespondenceAssignment
from pointcloud_lab.temporal_memory import CausalTemporalMemory, ego_motion_align
from pointcloud_lab.unified_runner import verify_mock_ditr_method

ROOT = Path(__file__).resolve().parents[1]


class Batches7To9Tests(unittest.TestCase):
    def test_causal_temporal_memory_and_scene_reset(self):
        n, c = 16, 12
        xyz = torch.randn(n, 3)
        t_eye = torch.eye(4)
        aligned = ego_motion_align(xyz, t_eye)
        self.assertTrue(torch.allclose(aligned, xyz))

        for mode in CausalTemporalMemory.MODES:
            mem = CausalTemporalMemory(c, mode=mode, hidden=8)
            f1 = torch.randn(n, c, requires_grad=True)
            out1 = mem(f1, xyz, scene_token="s1", T_prev_to_curr=t_eye, write_quality=torch.ones(n, 1))
            _ = mem(f1.detach(), xyz, scene_token="s1", T_prev_to_curr=t_eye, write_quality=torch.zeros(n, 1))
            _ = mem(f1.detach(), xyz, scene_token="s2", T_prev_to_curr=t_eye)
            self.assertEqual(mem.scene_token, "s2")
            out1.sum().backward()

    def test_extensions_b23_b25(self):
        n, v, c = 10, 6, 8
        vf = torch.randn(n, v, c, requires_grad=True)
        vm = torch.zeros(n, v, dtype=torch.bool)
        vm[:, 0] = True
        vm[:5, 2] = True
        for mode in MultiViewAggregator.MODES:
            agg = MultiViewAggregator(c, mode=mode)
            out = agg(vf, vm)
            self.assertEqual(out.shape, (n, c))

        logits = torch.randn(n, 16, requires_grad=True)
        targets = torch.arange(n) % 16
        for mode in LongTailSmallObjectLoss.MODES:
            loss = LongTailSmallObjectLoss(mode=mode)(logits, targets, boundary_mask=torch.ones(n, dtype=torch.bool))
            self.assertGreater(float(loss.detach()), 0.0)

        pf = torch.randn(n, c)
        imf = torch.randn(n, c)
        for mode in InvalidFeatureIsolator.MODES:
            iso = InvalidFeatureIsolator(c, mode=mode)
            out = iso(pf, imf, vm.any(1))
            self.assertEqual(out.shape, (n, c))

    def test_invalid_views_do_not_enter_predictions_or_scorer_gradients(self):
        invalid = float("nan")
        valid = torch.tensor([[True, False], [False, False]])
        for mode in MultiViewAggregator.MODES:
            with self.subTest(mode=mode):
                views = torch.tensor([[[2., 3.], [invalid, invalid]],
                                      [[invalid, invalid], [invalid, invalid]]], requires_grad=True)
                distances = torch.tensor([[.2, invalid], [invalid, invalid]], requires_grad=True)
                model = MultiViewAggregator(2, mode, topk=None)
                output = model(views, valid, center_dist=distances)
                torch.testing.assert_close(output, torch.tensor([[2., 3.], [0., 0.]]))
                output.sum().backward()
                self.assertTrue(torch.isfinite(views.grad).all())
                self.assertTrue((views.grad[~valid] == 0).all())
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                if distances.grad is not None:
                    self.assertTrue(torch.isfinite(distances.grad).all())

    def test_projection_masks_invalid_samples_before_view_fusion(self):
        maps = torch.tensor([[[[[2.]]], [[[float("nan")]]]]], requires_grad=True)
        data = dict(coord=torch.zeros(2, 3), feat=torch.ones(2, 4), offset=torch.tensor([2]),
                    image_coord=torch.zeros(2, 2, 2), image_mask=torch.tensor([[True, False], [False, False]]))
        model = CorrespondenceAssignment("b23_attn", 1, 4, 16)
        output = model(data, maps, 1, missing=torch.tensor([-3.]))
        torch.testing.assert_close(output, torch.tensor([[2.], [-3.]]))
        output.sum().backward()
        self.assertTrue(torch.isfinite(maps.grad).all())
        self.assertEqual(float(maps.grad[0, 1].sum()), 0.)
        self.assertTrue(torch.isfinite(model.views.scorer.weight.grad).all())

    def test_all_phase4_methods_mock_ditr_e2e_and_b_suite_configs(self):
        for method in PHASE4_METHODS:
            with self.subTest(method=method):
                if method in BLOCKED_METHODS:
                    with self.assertRaisesRegex(ValueError, "Blocked training treatments"):
                        verify_mock_ditr_method(method)
                    continue
                if method in EXTERNAL_METHODS:
                    with self.assertRaisesRegex(ValueError, "local official git checkout"):
                        verify_mock_ditr_method(method)
                    continue
                res = verify_mock_ditr_method(method)
                self.assertTrue(res["strict_reload"])
                if res["new_trainable_tensors"]:
                    self.assertGreater(res["updated_tensors"], 0)

        # Verify all b_suite campaign configs pass validate_plan & make_jobs
        for cfg_path in sorted((ROOT / "configs/training/b_suite").glob("*.json")):
            plan = validate_plan(read_json(cfg_path))
            jobs = make_jobs(plan, ROOT / "tmp_out")
            self.assertGreater(len(jobs), 0)
            self.assertFalse({j["method"] for j in jobs} & BLOCKED_METHODS.keys())

    def test_search_and_occlusion_use_pixel_positions_and_actual_depth(self):
        maps = torch.arange(16.).reshape(1, 1, 1, 4, 4)
        data = dict(coord=torch.zeros(4, 3), feat=torch.ones(4, 4), offset=torch.tensor([4]),
                    image_coord=torch.tensor([[[1.0, 1.0]], [[2.0, 1.0]], [[3.0, 1.0]], [[0.0, 0.0]]]),
                    image_mask=torch.tensor([[True], [True], [True], [False]]),
                    lab_depth=torch.tensor([[4.], [18.], [18.], [0.]]))
        masks = {}
        for method in ("b13_single_pixel", "b13_min_pool_3x3", "b13_depth_splat"):
            work = dict(data)
            CorrespondenceAssignment(method, 1, 4, 16)(work, maps, 1)
            masks[method] = work["lab_image_valid"].tolist()
        self.assertEqual(masks["b13_single_pixel"], [True, True, True, False])
        self.assertEqual(masks["b13_min_pool_3x3"], [True, False, True, False])
        self.assertEqual(masks["b13_depth_splat"], [True, False, False, False])
        ring = CorrespondenceAssignment("b12_anchors_ring9", 1, 4, 16)
        self.assertEqual(ring.anchors.shape, (9, 2))
        out = ring(dict(data), maps, 1)
        self.assertFalse(torch.equal(out, CorrespondenceAssignment("b12_center", 1, 4, 16)(dict(data), maps, 1)))


if __name__ == "__main__":
    unittest.main()
