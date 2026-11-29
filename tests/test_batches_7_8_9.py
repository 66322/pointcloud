import unittest
from pathlib import Path

import torch

from pointcloud_lab.campaign import make_jobs, validate_plan
from pointcloud_lab.common import read_json
from pointcloud_lab.extensions_b23_b25 import InvalidFeatureIsolator, LongTailSmallObjectLoss, MultiViewAggregator
from pointcloud_lab.phase4_hooks import PHASE4_METHODS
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
            self.assertGreater(float(loss), 0.0)

        pf = torch.randn(n, c)
        imf = torch.randn(n, c)
        for mode in InvalidFeatureIsolator.MODES:
            iso = InvalidFeatureIsolator(c, mode=mode)
            out = iso(pf, imf, vm.any(1))
            self.assertEqual(out.shape, (n, c))

    def test_all_phase4_methods_mock_ditr_e2e_and_b_suite_configs(self):
        # Verify EVERY single Phase 4 method through install_treatment -> forward -> backward -> step -> save/reload
        for method in PHASE4_METHODS:
            res = verify_mock_ditr_method(method, device="cpu")
            self.assertGreater(res["updated_tensors"], 0, f"{method} updated 0 tensors")

        # Verify all b_suite campaign configs pass validate_plan & make_jobs
        for cfg_path in sorted((ROOT / "configs/training/b_suite").glob("*.json")):
            plan = validate_plan(read_json(cfg_path))
            jobs = make_jobs(plan, ROOT / "tmp_out")
            self.assertGreater(len(jobs), 0)


if __name__ == "__main__":
    unittest.main()
