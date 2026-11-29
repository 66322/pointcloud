import unittest
from pathlib import Path

import numpy as np
import torch

from pointcloud_lab.common import read_json
from pointcloud_lab.diagnostics_suite import (
    apply_counterfactual_2d,
    compute_ece_nll,
    compute_strata_masks,
    dino_norm_and_patch_aliasing_stats,
    feature_drift_stats,
    fusion_oracle_and_intervention_stats,
    stratified_eval,
)
from pointcloud_lab.experiment_registry import EXPERIMENT_REGISTRY, validate_registry
from pointcloud_lab.proposal_queue import schedule

ROOT = Path(__file__).resolve().parents[1]


class Batch1DiagnosticsAndRegistryTests(unittest.TestCase):
    def test_strata_and_oracle_stats(self):
        rng = np.random.default_rng(7)
        n = 40
        xyz = rng.uniform(-30, 30, size=(n, 3)).astype(np.float32)
        image_mask = np.zeros((n, 6), dtype=bool)
        image_mask[:20, 0] = True
        image_mask[:5, 1] = True
        depth = np.full((n, 6), 10.0, dtype=np.float32)
        depth[0, 0] = 3.0
        label = (np.arange(n) % 16).astype(np.int64)
        pred_lidar = label.copy()
        pred_lidar[10] = (label[10] + 1) % 16
        pred_fusion = label.copy()
        pred_fusion[2] = (label[2] + 1) % 16

        masks = compute_strata_masks(xyz, image_mask, depth=depth, label=label)
        self.assertEqual(int(masks["visible"].sum()), 20)
        self.assertEqual(int(masks["invisible"].sum()), 20)
        self.assertEqual(int(masks["cam_multi"].sum()), 5)

        res = stratified_eval(pred_fusion, label, masks)
        self.assertIsNotNone(res["overall"]["miou_pct"])
        self.assertIn("visible", res["strata"])

        oracle = fusion_oracle_and_intervention_stats(pred_lidar, pred_fusion, label, masks)
        self.assertEqual(oracle["overall"]["negative_fusion_cr"], 1)
        self.assertEqual(oracle["overall"]["positive_fusion_cr_rec"], 1)

    def test_ece_dino_aliasing_and_counterfactual(self):
        probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
        labels = np.array([0, 1, 1])
        cal = compute_ece_nll(probs, labels, n_bins=5)
        self.assertGreater(cal["ece_pct"], 0.0)
        self.assertGreater(cal["nll"], 0.0)

        feats = torch.ones(2, 8, 4, 4)
        feats[0, :, 1, 1] = 20.0  # High-norm artifact
        coord = torch.tensor([[[16.0, 16.0], [0.0, 0.0]], [[16.0, 16.0], [0.0, 0.0]]])
        mask = torch.tensor([[True, False], [True, False]])
        lbl = torch.tensor([1, 2])
        stats = dino_norm_and_patch_aliasing_stats(feats, coord, mask, lbl, patch_size=14, norm_sigma=2.0)
        self.assertEqual(stats["points_in_high_norm"], 2)
        self.assertEqual(stats["aliased_multi_class_patches"], 1)

        imgs = torch.ones(2, 3, 56, 56)
        cf = apply_counterfactual_2d(imgs, coord, mask, torch.tensor([True, False]), mode="zero")
        self.assertEqual(float(cf[0, :, 16, 16].sum()), 0.0)

        drift = feature_drift_stats(feats, feats * 0.5)
        self.assertGreater(drift["mean_l2_drift"], 0.0)

    def test_proposal_mixed_14_schedule_and_registry(self):
        plan = read_json(ROOT / "configs/training/proposal_mixed_14.json")
        protocols, jobs = schedule(plan, ROOT / "tmp_out")
        self.assertEqual(len(protocols["seed_20261101"]["methods"]), 14)
        # 14 train + 14 clean + 6*5 align + 6*4 quality + 5*9 missing = 127 jobs
        self.assertEqual(len(jobs), 127)
        self.assertTrue(validate_registry())
        self.assertIn("EXP-L2", EXPERIMENT_REGISTRY)


if __name__ == "__main__":
    unittest.main()
