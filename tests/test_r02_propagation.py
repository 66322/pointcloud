import unittest

import torch

from pointcloud_lab.propagation import VisualEvidencePropagation
from test_r02_pmm import build_method, multimodal


class VisualPropagationTests(unittest.TestCase):
    def test_fixed_and_selective_rules_only_use_projected_local_sources(self):
        xyz = torch.tensor([[1., 0, 0], [1.2, 0, 0], [2., 0, 0], [10., 0, 0],
                            [1.1, 0, 0], [1.2, 0, 0], [1.1, 0, 0]])
        visible = torch.tensor([True, False, False, False, False, False, False])
        point = torch.tensor([[1., 0], [1., 0], [1., 0], [1., 0], [1., 0], [1., 0], [-1., 0]])
        visual = torch.tensor([[5.], [float("nan")], [float("inf")], [0.], [0.], [0.], [0.]], requires_grad=True)
        # Last point is in a separate frame. The middle frames include coincident blind points.
        offsets = torch.tensor([4, 6, 7])
        results = {}
        for mode in ("off", "fixed", "reliable"):
            module = VisualEvidencePropagation(1, 1, mode)
            with torch.no_grad():
                module.project.weight.fill_(1.)
            output, support = module(visual, point, xyz, visible, offsets)
            self.assertTrue(torch.isfinite(output).all())
            results[mode] = support.nonzero().flatten().tolist()
        self.assertEqual(results, {"off": [0], "fixed": [0, 1, 2], "reliable": [0, 1]})
        output.sum().backward()
        self.assertEqual(float(visual.grad[0]), 2.)
        self.assertEqual(float(visual.grad[1:].abs().sum()), 0.)
        all_missing, support = module(visual, point, xyz, torch.zeros_like(visible), offsets)
        self.assertFalse(support.any())
        self.assertEqual(float(all_missing.abs().sum()), 0.)

    def test_same_capacity_single_and_multi_camera_models_strict_reload_and_no_labels(self):
        modes = ("off", "fixed", "reliable")
        models = [build_method(f"autonomy_c_prop_{mode}")[0].eval() for mode in modes]
        shared = models[0].state_dict()
        for model in models:
            model.load_state_dict(shared, strict=True)
            with torch.no_grad():
                model.lab_phase4[-1].weight.fill_(.03)
        single = multimodal()
        single["image"] = single["image"][:, :1]
        single["image_mask"] = single["image_mask"][:, :1]
        single["image_coord"] = single["image_coord"][:, :1]
        single["image_mask"][1:4] = False
        two = dict(single, image=single["image"].repeat(1, 2, 1, 1, 1),
                   image_mask=torch.cat((single["image_mask"], torch.zeros_like(single["image_mask"])), 1),
                   image_coord=single["image_coord"].repeat(1, 2, 1))
        self.assertFalse(models[0](single)["seg_logits"].equal(models[1](single)["seg_logits"]))
        for model in models:
            normal = model(single)["seg_logits"]
            torch.testing.assert_close(model(two)["seg_logits"], normal)
            torch.testing.assert_close(model(dict(single, segment=(single["segment"] + 5) % 16))["seg_logits"], normal)
            missing = dict(single, image_mask=torch.zeros_like(single["image_mask"]), lab_capture_point_reference=True)
            result = model(missing)
            torch.testing.assert_close(result["seg_logits"], result["point_reference_logits"], rtol=0, atol=0)
