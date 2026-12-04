from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from pointcloud_lab.phase4_methods import FRESH_POINT_METHODS, POINT_ONLY_METHODS
from pointcloud_lab.point_branch import exact_neighbors
from pointcloud_lab.training_checkpoint import restore_training_checkpoint, save_training_checkpoint
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr
from pointcloud_lab.unimodal import ContinuousDetail, boundary_contrast


PROTOCOL = {"seed": 20261101, "camera_dropout": .2}


def batch():
    coord = torch.tensor([[0., 0, 0], [.1, 0, 0], [.3, 0, 0], [.4, 0, 0], [0., 0, 0], [.15, 0, 0]])
    return dict(coord=coord, grid_coord=(coord * 100).int(), feat=torch.cat((coord, torch.linspace(0, 1, 6)[:, None]), 1),
                offset=torch.tensor([6]), unmix3d_offset=torch.tensor([4, 6]),
                index=torch.tensor([12, 2, 6, 0, 18, 4]), segment=torch.tensor([1, 1, 2, -1, 2, 2]))


def model(method):
    build, api = mock_ditr()
    torch.manual_seed(42)
    network = build()
    policy = install_treatment(network, api, method, PROTOCOL)
    return network, policy


class BoundaryPTv3Tests(unittest.TestCase):
    def test_boundary_loss_is_the_only_training_change_and_is_skipped_at_eval(self):
        data = batch()
        baseline, _ = model("b9_fresh_lidar")
        enhanced, _ = model("ptv3_b34_boundary")
        self.assertIn("ptv3_b34_boundary", FRESH_POINT_METHODS & POINT_ONLY_METHODS)
        self.assertEqual(enhanced.state_dict().keys(), baseline.state_dict().keys())
        result = enhanced(data)
        self.assertGreater(float(result["lab_boundary_loss"]), 0)
        torch.testing.assert_close(result["loss"] - result["lab_boundary_loss"], baseline(data)["loss"])
        enhanced.eval()
        with patch("pointcloud_lab.unimodal.exact_neighbors", side_effect=AssertionError("eval searched neighbors")):
            torch.testing.assert_close(enhanced(data)["seg_logits"], baseline.eval()(data)["seg_logits"])
        enhanced.train()
        result["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in enhanced.backbone.parameters()))

    def test_boundary_neighbors_skip_ignored_and_do_not_cross_mix3d_frames(self):
        data = batch()
        features = torch.randn(6, 4, requires_grad=True)
        same_in_frame = torch.tensor([1, 1, 1, -1, 2, 2])
        isolated = boundary_contrast(features, data["coord"], same_in_frame, data["unmix3d_offset"])
        self.assertEqual(float(isolated), 0.)
        self.assertGreater(float(boundary_contrast(features, data["coord"], same_in_frame, data["offset"])), 0.)
        empty = boundary_contrast(features[:0], data["coord"][:0], same_in_frame[:0], torch.tensor([0]))
        single = boundary_contrast(features[:1], data["coord"][:1], same_in_frame[:1], torch.tensor([1]))
        self.assertEqual(float(empty + single), 0.)
        (empty + single + isolated).backward()
        self.assertEqual(float(features.grad.abs().sum()), 0.)
        xyz = torch.tensor([[0., 0, 0], [.2, 0, 0], [.7, 0, 0], [1.8, 0, 0]])
        d, idx = exact_neighbors(xyz, xyz, 3)
        ref_d, ref_idx = torch.cdist(xyz, xyz).topk(3, largest=False)
        torch.testing.assert_close(d, ref_d)
        self.assertTrue(idx.equal(ref_idx))

    def test_pure_point_boundary_checkpoint_continues_same_optimizer_step(self):
        check_resume(self, "ptv3_b34_boundary")


class ContinuousPTv3Tests(unittest.TestCase):
    def test_detail_modes_preserve_base_order_and_affect_trained_logits(self):
        data = batch()
        baseline, _ = model("b9_fresh_lidar")
        outputs = []
        for method in ("ptv3_b33_absolute", "ptv3_b33_relative"):
            with self.subTest(method=method):
                network, _ = model(method)
                hook = network.lab_phase4["point_detail"]
                self.assertIn(method, FRESH_POINT_METHODS & POINT_ONLY_METHODS)
                before = network.eval()(data)["seg_logits"].detach()
                torch.testing.assert_close(before, baseline.eval()(data)["seg_logits"])
                optimizer = torch.optim.SGD(hook.parameters(), lr=.1)
                network.train()(dict(data, image=torch.full((1, 1, 3, 2, 2), torch.nan)))["loss"].backward()
                self.assertGreater(float(hook.mlp[-1].weight.grad.abs().sum()), 0.)
                optimizer.step()
                after = network.eval()(data)["seg_logits"].detach()
                self.assertFalse(after.equal(before))
                order = torch.tensor([2, 1, 0, 3, 5, 4])
                expected = hook(data["coord"], data["feat"], data["unmix3d_offset"])
                reordered = hook(data["coord"][order], data["feat"][order], data["unmix3d_offset"])
                torch.testing.assert_close(reordered, expected[order])
                outputs.append(after)
        self.assertFalse(outputs[0].equal(outputs[1]))

    def test_relative_detail_centroid_isolated_by_original_frame(self):
        module = ContinuousDetail(4, relative=True)
        module.mlp = torch.nn.Identity()
        data = batch()
        offsets = data["unmix3d_offset"]
        actual = module(data["coord"], data["feat"], offsets)
        expected = torch.cat([module(data["coord"][row], data["feat"][row], torch.tensor([len(data["coord"][row])]))
                              for row in (slice(0, 4), slice(4, 6))])
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.equal(module(data["coord"], data["feat"], data["offset"])))

    def test_pure_point_detail_checkpoints_continue_same_optimizer_step(self):
        for method in ("ptv3_b33_absolute", "ptv3_b33_relative"):
            with self.subTest(method=method):
                check_resume(self, method)


def check_resume(test, method):
    def build_run():
        network, policy = model(method)
        optim = torch.optim.AdamW(network.parameters(), lr=.01)
        return network, policy, optim, torch.optim.lr_scheduler.StepLR(optim, 1)

    def step(network, optim, schedule):
        optim.zero_grad()
        data = batch()
        data["feat"] += .01 * torch.randn_like(data["feat"])
        loss = network(data)["loss"]
        loss.backward()
        optim.step()
        schedule.step()
        return loss.detach()

    network, policy, optim, schedule = build_run()
    step(network, optim, schedule)
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / "model_resume.pth"
        save_training_checkpoint(dst, network, optim, schedule, None, policy, method=method,
                                 protocol=PROTOCOL, epoch=0, next_batch=1, attempts=1, updates=1)
        expected = step(network, optim, schedule)
        new, policy, optim, schedule = build_run()
        cursor = restore_training_checkpoint(dst, new, optim, schedule, None, policy, method=method, protocol=PROTOCOL)
        test.assertEqual(cursor, (0, 1, 1, 1))
        torch.testing.assert_close(step(new, optim, schedule), expected, rtol=0, atol=0)
        for key, value in new.state_dict().items():
            torch.testing.assert_close(value, network.state_dict()[key], rtol=0, atol=0)
