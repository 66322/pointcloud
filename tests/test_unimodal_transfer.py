from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

from pointcloud_lab.common import read_json
from pointcloud_lab.ordered_memory import OrderedScoreMemory, UNIMODAL_MODES
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.propagation import PrototypeCandidatePropagation
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr, verify_mock_ditr_method
from pointcloud_lab.unimodal import StageClassifier
from pointcloud_lab.validity import visual_mean
from pointcloud_lab.visual_restoration import darken_center, install_dino_skip, projected_range_keep, rgb_squared_error

ROOT = Path(__file__).resolve().parents[1]


class UnimodalTests(unittest.TestCase):
    def test_visual_means_separate_zero_missing_and_original_support(self):
        values = torch.tensor([[-6., 1.], [-2., 3.], [0., 0.], [-1., 6.], [0., 0.]])
        mapping = torch.tensor([0, 0, 0, 1, 2])
        support = torch.tensor([1, 1, 0, 1, 0])
        ordinary = visual_mean(values, mapping, 3, support, "mean")
        masked = visual_mean(values, mapping, 3, support, "masked_mean")
        torch.testing.assert_close(ordinary[0], torch.tensor([-8 / 3, 4 / 3]))
        torch.testing.assert_close(masked, torch.tensor([[-4., 2.], [-1., 6.], [0., 0.]]))
        second = torch.tensor([0, 0, 0])
        counts = torch.tensor([2, 1, 0])
        result = visual_mean(masked, second, 1, counts, "support_mean")
        torch.testing.assert_close(result, values[support.bool()].mean(0, keepdim=True))
        torch.testing.assert_close(visual_mean(values, mapping, 3, torch.ones_like(support), "masked_mean"), ordinary)
        torch.testing.assert_close(masked[2], torch.zeros(2))

    def test_two_fusion_banks_use_one_encoder_pass_and_matched_gate_starts_identical(self):
        n = 9
        image = torch.randn(1, 2, 3, 16, 24)
        data = {"coord": torch.randn(n, 3), "feat": torch.rand(n, 4), "grid_coord": torch.zeros(n, 3, dtype=torch.int),
                "offset": torch.tensor([n]), "image": image, "image_coord": torch.full((n, 2, 2), 6.),
                "image_mask": torch.ones(n, 2, dtype=torch.bool), "segment": torch.arange(n) % 16}
        initial, _ = mock_ditr()
        state = initial().state_dict()
        models = []
        for method in ("b32_static_mix", "b32_cond_layer"):
            build, api = mock_ditr()
            model = build()
            protocol = {"seed": 20261101, "camera_dropout": .2}
            install_treatment(model, api, method, protocol)
            model.load_state_dict(state, strict=False)
            models.append(model.eval())
        torch.testing.assert_close(models[0](data)["seg_logits"], models[1](data)["seg_logits"])
        audit = models[1].backbone.img_enc.lab_layer_audit
        self.assertEqual(audit["map_shapes"], [[1, 2, 16, 4, 6]] * 2)
        self.assertEqual((audit["encoder_passes_per_extraction"], audit["extractions"]), (1, 1))
        models[1].train()(data)["loss"].backward()
        gates = [p.grad for n, p in models[1].named_parameters() if "lab_layer_gate.weight" in n]
        self.assertEqual(len(gates), 4)
        self.assertTrue(any(g is not None and g.abs().sum() for g in gates))

    def test_residual_head_maps_each_scale_to_original_point_order(self):
        model = StageClassifier([1, 1, 1], 1, "b32_fdr")
        for head in model.heads:
            nn.init.ones_(head.weight)
        feat = [torch.tensor([[1.], [2.]]), torch.tensor([[10.], [20.], [30.]]),
                torch.tensor([[100.], [200.], [300.]])]
        inverse = [torch.arange(2), torch.tensor([1, 0, 1]), torch.tensor([2, 1, 0]),
                   torch.tensor([2, 0, 1, 0])]
        result, extra = model(feat, inverse, torch.zeros(4, 1))
        torch.testing.assert_close(result[:, 0], torch.tensor([312., 132., 221., 132.]))
        self.assertIsNone(extra)
        for method in ("b32_deep_ce", "b32_self_kd", "b32_selective_kd"):
            self.assertTrue(verify_mock_ditr_method(method)["strict_reload"])

    def test_restoration_and_geometry_filter_are_separate(self):
        clean = torch.ones(1, 1, 3, 8, 8)
        corrupt = darken_center(clean)
        self.assertGreater(float(rgb_squared_error(corrupt, clean)), 0)
        torch.testing.assert_close(corrupt[..., 0, :], clean[..., 0, :])
        coords = {"coord": torch.tensor([[1., 0, 0], [4., 0, 0]]), "offset": torch.tensor([2]),
                  "image_coord": torch.full((2, 1, 2), 2.), "image_mask": torch.ones(2, 1, dtype=torch.bool)}
        keep = projected_range_keep(coords, torch.zeros(1, 1, 4, 2, 2), 4)
        torch.testing.assert_close(keep[:, 0], torch.tensor([True, False]))
        for name in ("b35_rgb_restore", "b35_feature_restore"):
            self.assertGreater(verify_mock_ditr_method(name)["updated_tensors"], 0)
        build, api = mock_ditr()
        base = build()
        install_treatment(base, api, "b15_corrupt_control", {"seed": 20261101, "camera_dropout": .2})
        base.eval()
        calls = []
        base.backbone.img_enc.register_forward_pre_hook(lambda *_: calls.append(1))
        data = dict(coords, feat=torch.rand(2, 4), grid_coord=torch.zeros(2, 3, dtype=torch.int), image=clean)
        base(data)
        install_dino_skip(base, api)
        result = base(data)["seg_logits"]
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(result, base(dict(data, image=corrupt))["seg_logits"])

    def test_causal_gates_are_independent_and_reject_future_order(self):
        config = read_json(ROOT / "configs/training/phase5_unimodal_memory.json")
        memory = OrderedScoreMemory(config, 16)
        xyz = np.array([[0., 0, 0], [1., 0, 0]], dtype=np.float32)
        prior = np.zeros((2, 16), dtype=np.float32)
        prior[:, 0] = 1.
        current = prior[:, ::-1].copy()
        memory.update(xyz, prior, dict(scene="s", time=1., sample="a", prev=""), np.zeros(2, dtype=np.int64))
        out, masks = memory.unimodal_updates(xyz, current, .8, .4)
        self.assertTrue(masks[0].all())
        self.assertFalse(masks[1].any())
        self.assertTrue(masks[2].all())
        np.testing.assert_array_equal(out[1], current)
        np.testing.assert_array_equal(out[-1], out[-2])
        self.assertEqual(memory.modes[-len(UNIMODAL_MODES):], UNIMODAL_MODES)
        with self.assertRaisesRegex(ValueError, "unique next keyframe"):
            memory.update(xyz, current, dict(scene="s", time=.5, sample="b", prev="a"), np.zeros(2, dtype=np.int64))

    def test_prototype_region_and_negative_preserve_no_source_identity(self):
        xyz = torch.tensor([[0., 0, 0], [0, .1, 0], [0, 1, 0], [0, 1.1, 0], [16., 0, 0]])
        features = torch.tensor([[1., 0], [1, 0], [1., .01], [1., .01], [1., 0]])
        visibility = torch.tensor([True, True, True, True, False])
        logits = torch.tensor([[8., 0, 0], [8, 0, 0], [0, 8, 0], [0, 8, 0], [8, 4, 1]])
        native = PrototypeCandidatePropagation(2, 3, "online", 3, 2, True).eval()
        nn.init.eye_(native.projection.weight)
        self.assertGreater(float(native(features, visibility, logits)[-1, 0]), 1.)
        for rule in ("negative", "distance", "region", "reliable"):
            arm = PrototypeCandidatePropagation(2, 3, "online", 3, 2, True, source_rule=rule).eval()
            arm.load_state_dict(native.state_dict(), strict=True)
            torch.testing.assert_close(arm(features, ~torch.ones_like(visibility), logits, xyz), features)
            result = arm(features, visibility, logits, xyz)
            torch.testing.assert_close(result[visibility], features[visibility])
            if rule == "region":
                torch.testing.assert_close(result, features)

    def test_planned_controls_reuse_forward_conditions_and_weather_has_own_tokens(self):
        spec = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        run = ROOT / "runs/unimodal_preview"
        _, jobs, waits = expand(spec, ROOT, run, ["EXP-UNI-1", "EXP-UNI-2", "EXP-UNI-3", "EXP-UNI-4",
                                                  "EXP-UNI-2-WEIGHTS", "EXP-UNI-5", "EXP-UNI-6"])
        self.assertEqual(waits, {})
        records = {job["id"]: job for job in jobs}
        self.assertEqual(len(records), len(jobs))
        control = [job for job in jobs if job["kind"] == "train" and job["method"] == "control"]
        self.assertEqual(len(control), 1)
        self.assertIn("EXP-UNI-3", control[0]["groups"])
        raw = next(job for job in jobs if job.get("condition") == "stf_val")
        args = command(dict(raw, gpu="0"), run, records, 6019)
        self.assertIn(str(run / "stf_tokens.json"), args)
        self.assertIn("250", args)
        self.assertNotIn("--instance-strata", args)
        small = next(job for job in jobs if job.get("instance_strata"))
        self.assertIn("--instance-strata", command(dict(small, gpu="0"), run, records, 6019))
        self.assertTrue(any(job.get("pool_intervention") == "b33_support_mean" for job in jobs))
        old = read_json(ROOT / "configs/training/phase4_b1_b25_suite.json")
        self.assertEqual(len(expand(old, ROOT, run)[1]), 797)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
