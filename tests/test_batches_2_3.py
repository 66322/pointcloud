import unittest

import torch

from pointcloud_lab.image_branch import (
    FrequencyDetailEnhancer,
    ImageFeatureUpsampler,
    VisualAdapterSuite,
    VisualFeatureDenoiser,
)
from pointcloud_lab.point_branch import (
    BlindZonePropagator,
    LitePTBlock,
    SparseGeometryEnhancer,
    check_cross_backbone_pair,
)


class Batches2And3Tests(unittest.TestCase):
    def test_image_branch_upsamplers_denoiser_freq_and_adapters(self):
        feat = torch.randn(2, 16, 6, 8, requires_grad=True)
        rgb = torch.randn(2, 3, 24, 32)
        for mode in ImageFeatureUpsampler.MODES:
            up = ImageFeatureUpsampler(16, mode=mode, scale=4, guide_channels=8)
            out = up(feat, rgb)
            self.assertEqual(out.shape, (2, 16, 24, 32))
            out.sum().backward()

        for mode in VisualFeatureDenoiser.MODES:
            den = VisualFeatureDenoiser(16, mode=mode)
            inp = [feat.detach(), feat.detach()] if mode == "multilayer_agg" else feat.detach()
            out = den(inp)
            self.assertEqual(out.shape, (2, 16, 6, 8))

        for mode in FrequencyDetailEnhancer.MODES:
            fe = FrequencyDetailEnhancer(16, mode=mode)
            out = fe(feat.detach(), quality_weight=0.5)
            self.assertEqual(out.shape, (2, 16, 6, 8))

        for mode in VisualAdapterSuite.MODES:
            ad = VisualAdapterSuite(16, 12, mode=mode, rank=4)
            out = ad(feat.detach())
            self.assertEqual(out.shape, (2, 12, 6, 8))

    def test_point_branch_propagator_geometry_and_backbones(self):
        n, c = 20, 24
        feat = torch.randn(n, c, requires_grad=True)
        xyz = torch.randn(n, 3) * 10
        vis = torch.zeros(n, dtype=torch.bool)
        vis[:10] = True

        for mode in BlindZonePropagator.MODES:
            prop = BlindZonePropagator(c, mode=mode, hidden=12)
            out = prop(feat, xyz, vis)
            self.assertEqual(out.shape, (n, c))
            if mode == "lact_fast_weight":
                # Zero-init identity guarantee at initialization
                self.assertTrue(torch.allclose(out, feat))
            out.sum().backward()

        for mode in SparseGeometryEnhancer.MODES:
            enh = SparseGeometryEnhancer(c, mode=mode)
            out = enh(feat.detach(), xyz, torch.arange(n) % 4, torch.arange(n))
            self.assertEqual(out.shape, (n, c))

        blk = LitePTBlock(c, use_attention=True)
        out_lite = blk(feat.detach(), xyz)
        self.assertEqual(out_lite.shape, (n, c))

        self.assertTrue(check_cross_backbone_pair("ptv3_m1_image", "dinov2_vitl14")["compatible_with_ditr_ckpt"])
        self.assertTrue(check_cross_backbone_pair("litept_s", "dinov3_vitl16")["requires_full_retrain"])


if __name__ == "__main__":
    unittest.main()
