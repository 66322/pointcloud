from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from pointcloud_lab.image_branch import PyramidalImageFusion, depth_boundary_gate
from pointcloud_lab.training_checkpoint import restore_training_checkpoint, save_training_checkpoint
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr
from test_r02_pmm import multimodal
from test_r02_points import PROTOCOL


class FrequencyInterfaceStandIn(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.2))

    def forward(self, high, low, use_checkpoint):
        return None, self.gain * high, F.interpolate(low, scale_factor=2, mode="nearest")


class FrequencyProjectionTests(unittest.TestCase):
    def test_depth_guard_rejects_author_residual_at_projected_discontinuity(self):
        features = torch.randn(1, 1, 4, 5, 5)
        rgb = torch.randn(1, 3, 20, 20)
        data = dict(image_coord=torch.tensor([[[1., 1]], [[1., 1]], [[17., 17]], [[1., 1]]]),
                    image_mask=torch.tensor([[True], [True], [True], [False]]),
                    lab_depth=torch.tensor([[10.], [30.], [5.], [1e9]]), offset=torch.tensor([4]))
        guard = depth_boundary_gate(data, features, 4, scale=2, suppress=True)
        self.assertEqual(guard.shape, (1, 1, 10, 10))
        self.assertEqual(float(guard[0, 0, 0, 0]), 0.)
        self.assertEqual(float(guard[0, 0, 8, 8]), 1.)
        module = PyramidalImageFusion(4, FrequencyInterfaceStandIn())
        unguarded = module(features[0], rgb)
        guarded = module(features[0], rgb, guard)
        bilinear = F.interpolate(features[0], scale_factor=2, mode="bilinear", align_corners=False)
        torch.testing.assert_close(guarded[..., 0, 0], bilinear[..., 0, 0])
        torch.testing.assert_close(guarded[..., 8, 8], unguarded[..., 8, 8])
        guarded.square().mean().backward()
        self.assertGreater(float(module.frequency.gain.grad.abs()), 0.)

    def test_registered_guard_keeps_author_architecture_and_restores_strict_checkpoint(self):
        method = "b3_freqfusion_projection_guard"
        data = multimodal()
        data["lab_depth"] = torch.tensor([[10., 15.], [30., 20.], [12., 6.], [10., 35.], [5., 10.], [15., 20.]])

        def build_arm(name):
            build, api = mock_ditr()
            torch.manual_seed(21)
            network = build()
            policy = install_treatment(network, api, name, PROTOCOL, reloading=True)
            optimizer = torch.optim.SGD(network.parameters(), lr=.01, momentum=.9)
            return network, policy, optimizer, torch.optim.lr_scheduler.StepLR(optimizer, 1)

        with patch("pointcloud_lab.image_branch.load_freqfusion", side_effect=lambda *_: (FrequencyInterfaceStandIn(), False)):
            model, policy, optimizer, scheduler = build_arm(method)
            control, *_ = build_arm("b3_official_freqfusion")
            self.assertEqual(model.state_dict().keys(), control.state_dict().keys())
            self.assertFalse(model.eval()(data)["seg_logits"].equal(control.eval()(data)["seg_logits"]))
            first = model.train()(data)
            first["loss"].backward()
            self.assertGreater(float(model.lab_phase4.frequency.gain.grad.abs()), 0.)
            optimizer.step()
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "resume.pth"
                save_training_checkpoint(path, model, optimizer, scheduler, None, policy, method=method,
                                         protocol=PROTOCOL, epoch=0, next_batch=1, attempts=1, updates=1)
                restored, policy, optimizer, scheduler = build_arm(method)
                restore_training_checkpoint(path, restored, optimizer, scheduler, None, policy, method=method,
                                            protocol=PROTOCOL)
                torch.testing.assert_close(model.eval()(data)["seg_logits"], restored.eval()(data)["seg_logits"])
