from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from pointcloud_lab.anchorup import anchorup_grid
from pointcloud_lab.training_checkpoint import restore_training_checkpoint, save_training_checkpoint
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr
from test_r02_pmm import multimodal
from test_r02_points import PROTOCOL


class AuthorInterfaceStandIn(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.75), requires_grad=False)

    def forward(self, image, values, output_size):
        assert not self.training and not torch.is_grad_enabled()
        return F.interpolate(values, size=output_size, mode="bilinear", align_corners=False) + self.scale * image.mean()


class AnchorUpTests(unittest.TestCase):
    def test_author_adapter_has_same_channels_and_grid_as_bilinear(self):
        rgb, values = torch.ones(2, 3, 140, 154), torch.randn(2, 1024, 10, 11, requires_grad=True)
        result = anchorup_grid(AuthorInterfaceStandIn().eval(), values, rgb)
        reference = F.interpolate(values, scale_factor=2, mode="bilinear", align_corners=False)
        torch.testing.assert_close(result, reference + .75)
        self.assertFalse(result.requires_grad)
        with self.assertRaisesRegex(ValueError, "patch-14"):
            anchorup_grid(AuthorInterfaceStandIn().eval(), values, rgb[..., :-1])

    def test_install_anchorup_changes_projection_and_restores_frozen_state(self):
        method = "b1_anchorup_l14_official"
        data = multimodal()
        data["image"] = data["image"].repeat(1, 1, 1, 18, 18)[..., :140, :140].contiguous()

        def build_arm(name, reloading=False):
            build, api = mock_ditr()
            torch.manual_seed(13)
            network = build()
            network.backbone.img_enc.patch_size = 14
            network.backbone.img_enc.vit.patch = nn.Conv2d(3, 16, 14, stride=14)
            policy = install_treatment(network, api, name, PROTOCOL, reloading=reloading)
            return network, policy

        with patch("pointcloud_lab.anchorup.load_anchorup", side_effect=lambda *_, **__: AuthorInterfaceStandIn().eval()):
            candidate, policy = build_arm(method)
            baseline, _ = build_arm("b1_grid_2x_linear")
            self.assertFalse(candidate.train().lab_phase4.training)
            candidate_logits = candidate.eval()(data)["seg_logits"]
            self.assertFalse(candidate_logits.equal(baseline.eval()(data)["seg_logits"]))
            candidate.train()
            optimizer = torch.optim.SGD(candidate.parameters(), lr=.01, momentum=.9)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
            candidate(data)["loss"].backward()
            self.assertIsNone(candidate.lab_phase4.scale.grad)
            optimizer.step()
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "resume.pth"
                save_training_checkpoint(path, candidate, optimizer, scheduler, None, policy, method=method,
                                         protocol=PROTOCOL, epoch=0, next_batch=1, attempts=1, updates=1)
                restored, policy = build_arm(method, reloading=True)
                optimizer = torch.optim.SGD(restored.parameters(), lr=.01, momentum=.9)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
                restore_training_checkpoint(path, restored, optimizer, scheduler, None, policy, method=method,
                                            protocol=PROTOCOL)
                torch.testing.assert_close(restored.eval()(data)["seg_logits"], candidate.eval()(data)["seg_logits"])
