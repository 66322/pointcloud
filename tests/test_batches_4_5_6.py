import unittest

import torch

from pointcloud_lab.fusion_correspondence import (
    MSCRSynergyLoss,
    PathConsistencyLoss,
    SEARAFTOutlierRejector,
    get_anchors,
    occlusion_rejection_mask,
    splat_depth_buffer,
)
from pointcloud_lab.quality_missing import (
    DynamicEvidentialFusion,
    MMALTSCalibrator,
    SimMLMMoFeLoss,
    TrueBidirectionalInteraction,
    UPFuseDriftHead,
    UnsharedMissingDecoder,
    mmpareto_grad_balance,
)


class Batches4To6Tests(unittest.TestCase):
    def test_correspondence_splat_and_losses(self):
        anchors = get_anchors("horizontal_5")
        self.assertEqual(anchors.shape, (5, 2))

        xy = torch.tensor([[5.0, 5.0], [5.5, 5.5], [10.0, 10.0]])
        z = torch.tensor([3.0, 20.0, 15.0])
        valid = torch.tensor([True, True, True])
        buf = splat_depth_buffer(xy, z, valid, 16, 16, mode="depth_splat", radius_scale=10.0, max_radius=2)
        occ = occlusion_rejection_mask(xy, z, valid, buf, margin=0.8)
        self.assertTrue(bool(occ[1]))  # Background point occluded by splat of z=3.0

        lf = torch.randn(10, 16, requires_grad=True)
        ll = torch.randn(10, 16)
        li = torch.randn(10, 16)
        y = torch.arange(10) % 16
        loss_p = PathConsistencyLoss()(lf, ll, torch.ones(10, dtype=torch.bool))
        loss_m = MSCRSynergyLoss()(lf, ll, li, y)
        (loss_p + loss_m).backward()

        rej = SEARAFTOutlierRejector(8)
        alpha, log_b2 = rej(torch.randn(10, 8), torch.rand(10), torch.rand(10), torch.ones(10) * 3)
        nll = rej.mixture_nll(torch.rand(10, 1), alpha, log_b2)
        nll.backward()

    def test_quality_missing_and_calibration(self):
        feat = torch.randn(2, 16, 6, 8)
        u_head = UPFuseDriftHead(16)
        u = u_head(feat)
        u_head.drift_loss(u, feat, feat * 0.7).backward()

        ev = DynamicEvidentialFusion(16, dynamic=True)
        probs, unc, beta = ev(torch.rand(10, 16), torch.rand(10, 16), torch.rand(10, 1))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(10), atol=1e-4))

        g_bal = mmpareto_grad_balance(torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0]))
        self.assertGreaterEqual(float((g_bal * torch.tensor([1.0, 0.0])).sum()), 0.0)

        bi = TrueBidirectionalInteraction(8)
        p_out, i_out = bi(torch.randn(6, 8), torch.randn(8, 4, 4), torch.rand(6, 2) * 3, torch.ones(6, dtype=torch.bool))
        self.assertEqual(p_out.shape, (6, 8))
        self.assertEqual(i_out.shape, (8, 4, 4))

        mofe = SimMLMMoFeLoss()(torch.randn(10, 16, requires_grad=True), torch.randn(10, 16), torch.arange(10) % 16)
        mofe.backward()

        dec = UnsharedMissingDecoder(8, 16)
        s_log = dec(torch.randn(10, 8), is_missing_frame=True)
        t_log = dec(torch.randn(10, 8), is_missing_frame=False)
        dec.slkd_loss(s_log, t_log).backward()

        cal = MMALTSCalibrator(6)
        logits = torch.randn(12, 16)
        cal_logits = cal(logits, torch.rand(12, 1), torch.ones(1, 6))
        # Argmax prediction must be 100% identical!
        self.assertTrue(torch.equal(logits.argmax(dim=-1), cal_logits.argmax(dim=-1)))


if __name__ == "__main__":
    unittest.main()
