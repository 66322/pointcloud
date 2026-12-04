from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from pointcloud_lab.training_checkpoint import restore_training_checkpoint, save_training_checkpoint
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr
from test_r02_points import PROTOCOL, batch


def multimodal():
    data = batch()
    data["image"] = torch.tensor([1., 8.]).reshape(1, 2, 1, 1, 1).expand(2, 2, 3, 8, 8).clone()
    data["image_coord"] = torch.full((6, 2, 2), 2.)
    data["image_mask"] = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [0, 1]], dtype=torch.bool)
    return data


def hide_second(data, *_, **__):
    kept = data["image_mask"].clone()
    kept[:, 1] = False
    return dict(data, image_mask=kept)


def build_method(method, extract=None):
    build, api = mock_ditr()
    torch.manual_seed(55)
    network = build()
    policy = install_treatment(network, api, method, PROTOCOL, reloading=True, extract=extract)
    return network, policy


class PMMTests(unittest.TestCase):
    def test_pmm_teacher_is_detached_and_student_encodes_only_retained_cameras(self):
        _, api = mock_ditr()
        calls = []

        def trace(encoder, data):
            calls.append((torch.is_grad_enabled(), data["image"][..., 0, 0, 0].unique().tolist()))
            return api.get_image_feat(encoder, data)

        network, _ = build_method("autonomy_c_pmm", trace)
        control, _ = build_method("autonomy_c_pmm_zero")
        with patch("pointcloud_lab.autonomous.partial_camera_data", side_effect=hide_second):
            data = multimodal()
            # Point 3 has no physically usable teacher image reference.
            data["image_coord"][3, 1] = torch.tensor([-1., 0.])
            output, zero = network(data), control(data)
        self.assertEqual(calls, [(False, [1., 8.]), (True, [1.])])
        self.assertEqual(int(output["lab_pmm_points"]), 2)
        self.assertGreater(float(output["lab_pmm_loss"]), 0.)
        self.assertEqual(float(zero["lab_pmm_loss"]), 0.)
        torch.testing.assert_close(output["seg_logits"], zero["seg_logits"])
        torch.testing.assert_close(output["loss"] - zero["loss"], output["lab_pmm_loss"])
        output["loss"].backward()
        self.assertGreater(float(network.lab_pmm[-1].weight.grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in network.backbone.img_enc.parameters()))

    def test_all_hidden_teacher_targets_and_modality_absence_eval_fallback(self):
        network, _ = build_method("autonomy_c_pmm")
        data = multimodal()
        zero = torch.zeros_like(data["image_mask"])
        with patch("pointcloud_lab.autonomous.partial_camera_data", return_value=dict(data, image_mask=zero)):
            train = network(data)
            self.assertEqual(int(train["lab_pmm_points"]), 6)
        with patch("pointcloud_lab.autonomous.partial_camera_data", return_value=dict(data, image_mask=zero)):
            missing = network(dict(data, image_mask=zero))
            self.assertNotIn("lab_pmm_loss", missing)
        with (patch.object(network.backbone.img_enc, "forward", side_effect=AssertionError("unexpected RGB")),
              patch.object(network.lab_pmm, "forward", side_effect=AssertionError("inference used PMM"))):
            fallback = network.eval()(dict(data, image_mask=zero, lab_capture_point_reference=True))
            absent = network(dict(batch(), lab_capture_point_reference=True))
            torch.testing.assert_close(fallback["seg_logits"], absent["seg_logits"], rtol=0, atol=0)
            torch.testing.assert_close(fallback["seg_logits"], fallback["point_reference_logits"], rtol=0, atol=0)

    def test_pmm_restore_includes_auxiliary_parameters_rng_and_optimizer(self):
        def setup():
            model, policy = build_method("autonomy_c_pmm")
            optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
            return model, policy, optimizer, scheduler

        def step(model, optimizer, scheduler):
            optimizer.zero_grad()
            loss = model(multimodal())["loss"]
            loss.backward()
            optimizer.step()
            scheduler.step()
            return loss.detach()

        method = "autonomy_c_pmm"
        model, policy, optimizer, scheduler = setup()
        step(model, optimizer, scheduler)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pth"
            save_training_checkpoint(path, model, optimizer, scheduler, None, policy, method=method,
                                     protocol=PROTOCOL, epoch=0, next_batch=1, attempts=1, updates=1)
            expected = step(model, optimizer, scheduler)
            restored, policy, optimizer, scheduler = setup()
            cursor = restore_training_checkpoint(path, restored, optimizer, scheduler, None, policy,
                                                 method=method, protocol=PROTOCOL)
            self.assertEqual(cursor, (0, 1, 1, 1))
            torch.testing.assert_close(step(restored, optimizer, scheduler), expected, rtol=0, atol=0)
            for key, tensor in restored.state_dict().items():
                torch.testing.assert_close(tensor, model.state_dict()[key], rtol=0, atol=0)
