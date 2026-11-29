import unittest
from pathlib import Path

import torch

from pointcloud_lab.common import read_json
from pointcloud_lab.extensions_b23_b25 import InvalidFeatureIsolator, LongTailSmallObjectLoss, MultiViewAggregator
from pointcloud_lab.temporal_memory import CausalTemporalMemory, ego_motion_align
from pointcloud_lab.unified_runner import run_server_smoke_check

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
            out2 = mem(f1.detach(), xyz, scene_token="s1", T_prev_to_curr=t_eye, write_quality=torch.zeros(n, 1))
            # Scene switch must reset fast_w / mem_xyz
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

    def test_unified_smoke_and_suite_config(self):
        res = run_server_smoke_check(device="cpu", use_amp=False)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["trainable_tensors"], res["tensors_with_grad"])

        suite = read_json(ROOT / "configs/training/phase4_b1_b25_suite.json")
        self.assertEqual(suite["seed"], 20261101)
        self.assertEqual(suite["gpus"], [0, 1])


if __name__ == "__main__":
    unittest.main()
