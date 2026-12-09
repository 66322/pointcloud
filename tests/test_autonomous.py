import ast
from collections import Counter, OrderedDict
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from pointcloud_lab.autonomous import DualExpert, UnifiedSample, install_sparse_unpool_sync, query_tokens
from pointcloud_lab.common import read_json
from pointcloud_lab.phase4_campaign import command, expand, het_variants
from pointcloud_lab.core_pool import direct_control_dependencies
from pointcloud_lab.region_correspondence import RegionalVisualFusion, local_visual_detail, sibling_mean
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr, verify_update
from test_validity import SOURCE, upstream_classes

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = {"seed": 20261101, "camera_dropout": .2}


def data(views=2):
    return {"coord": torch.randn(8, 3), "feat": torch.randn(8, 4),
            "grid_coord": torch.zeros(8, 3, dtype=torch.int), "offset": torch.tensor([8]),
            "index": torch.tensor([5, 0, 7, 1, 6, 2, 4, 3]), "segment": torch.arange(8) % 16,
            "image": torch.randn(1, views, 3, 15, 23), "image_coord": torch.full((8, views, 2), 5.),
            "image_mask": torch.ones(8, views, dtype=torch.bool)}


class AutonomousTest(unittest.TestCase):
    def test_camera_masks_padding_and_index(self):
        inputs = data(3)
        inputs["cam_valid_mask"] = torch.tensor([[True, False, True]])
        inputs["lab_image_sizes"] = torch.tensor([[[15, 23], [15, 23], [5, 10]]])
        inputs["image_coord"][0, 0] = torch.tensor([24., 8.])  # Would be outside the original canvas.
        sample = UnifiedSample.from_pointcept(inputs)
        prepared = sample.projected_inputs(inputs, 16)
        self.assertEqual(prepared["image"].shape, (1, 3, 3, 16, 32))
        self.assertEqual(int(prepared["image_mask"].sum()), 7)
        self.assertEqual(sample.original_index.tolist(), [5, 0, 7, 1, 6, 2, 4, 3])
        self.assertTrue(inputs["image_mask"].all())
        self.assertIsNone(UnifiedSample.from_pointcept(data(0)).projected_inputs(data(0), 14))

    def test_c_visual_head_updates_and_missing_path_matches_independent_ptv3(self):
        torch.manual_seed(23)
        build, api = mock_ditr()
        fresh = build()
        shared = fresh.state_dict()
        with_image, pure = build(), build()
        for model, method in ((with_image, "autonomy_c"), (pure, "b9_fresh_lidar")):
            model.load_state_dict(shared, strict=True)
            install_treatment(model, api, method, PROTOCOL, reloading=True)
        inputs = data(1)
        with_image.train()(inputs)["loss"].backward()
        self.assertGreater(float(with_image.lab_phase4[-1].weight.grad.abs().sum()), 0)
        torch.optim.SGD(with_image.lab_phase4.parameters(), lr=.1).step()
        with_image.eval()
        pure.eval()
        pure.load_state_dict({key: with_image.state_dict()[key] for key in pure.state_dict()}, strict=True)
        encoder = with_image.backbone.img_enc
        with patch.object(encoder, "forward", wraps=encoder.forward) as observed:
            for absent in (data(0), dict(inputs, image_mask=torch.zeros_like(inputs["image_mask"]))):
                torch.testing.assert_close(with_image(absent)["seg_logits"], pure(absent)["seg_logits"], rtol=0, atol=0)
            self.assertEqual(observed.call_count, 0)
            full = with_image(inputs)["seg_logits"]
            self.assertEqual(observed.call_count, 1)
        self.assertFalse(torch.equal(full, pure(inputs)["seg_logits"]))
        point_reference = with_image(dict(inputs, lab_capture_point_reference=True))["point_reference_logits"]
        torch.testing.assert_close(point_reference, pure(inputs)["seg_logits"], rtol=0, atol=0)
        restored = build()
        install_treatment(restored, api, "autonomy_c", PROTOCOL, reloading=True)
        restored.load_state_dict(with_image.state_dict(), strict=True)
        torch.testing.assert_close(restored.eval()(inputs)["seg_logits"], full)

    def test_regional_mean_excludes_self_blind_points_and_other_frames(self):
        features = torch.tensor([[1.], [3.], [50.], [100.]])
        xyz = torch.zeros(4, 3)
        frames = torch.tensor([0, 0, 0, 1])
        visible = torch.tensor([True, True, False, True])
        mean, valid = sibling_mean(features, xyz, frames, visible, .4)
        torch.testing.assert_close(mean[:, 0], torch.tensor([3., 1., 0., 0.]))
        self.assertEqual(valid.tolist(), [True, True, False, False])

        maps = torch.tensor([[[[[1., 3., 500.]]]]])
        detail = local_visual_detail(maps, 1, torch.tensor([[[1, 2]]]))
        torch.testing.assert_close(detail[..., :2].flatten(), torch.tensor([-1., 1.]))

    def test_regional_model_updates_and_reloads_with_exact_blind_fallback(self):
        torch.manual_seed(23)
        build, api = mock_ditr()
        method = "autonomy_region_affinity_aux"
        model, restored = build(), build()
        for network in (model, restored):
            install_treatment(network, api, method, PROTOCOL, reloading=True)
        inputs = data(2)
        inputs["coord"].fill_(.1)
        inputs["image_coord"][:, :, 0] = 18.
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.05)
        evidence = verify_update(model.train(), inputs, optimizer, mechanism=method,
                                 parameter_target="lab_phase4.detail")
        self.assertEqual(evidence["mechanism"]["region_fine_points"], 8)
        self.assertEqual(evidence["mechanism"]["region_coarse_points"], 8)
        self.assertEqual(evidence["mechanism"]["region_supervised_points"], 8)
        restored.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        restored.eval()
        with torch.no_grad():
            for views in ([True, True], [True, False], [False, False]):
                mask = torch.tensor(views).expand(8, 2).clone()
                mask[-1] = False
                case = dict(inputs, image_mask=mask, lab_capture_point_reference=True)
                prediction = model(case)
                torch.testing.assert_close(restored(case)["seg_logits"], prediction["seg_logits"], rtol=0, atol=0)
                missing = ~mask.any(1)
                torch.testing.assert_close(prediction["seg_logits"][missing],
                                           prediction["point_reference_logits"][missing], rtol=0, atol=0)

    def test_regional_auxiliary_head_uses_visual_inputs_and_suite_closes_controls(self):
        torch.manual_seed(104)
        head = RegionalVisualFusion(3, 4, 2)
        point = torch.randn(4, 3, requires_grad=True)
        semantic = torch.randn(4, 4, requires_grad=True)
        detail = torch.randn(4, 4)
        inputs = (semantic, detail, torch.zeros(4, 3), torch.tensor([4]), torch.ones(4, dtype=torch.bool))
        equal, _ = head(point, *inputs, "mean")
        affinity, visual = head(point, *inputs, "affinity")
        self.assertFalse(torch.equal(equal, affinity))
        point_grad, image_grad = torch.autograd.grad(visual.square().sum(), (point, semantic), allow_unused=True)
        self.assertIsNone(point_grad)
        self.assertGreater(image_grad.norm().item(), 0)
        plan = read_json(ROOT / "configs/training/research_region_fusion.json")
        _, jobs, missing = expand(plan, ROOT, ROOT / "unused")
        self.assertFalse(missing)
        self.assertEqual(Counter(j["kind"] for j in jobs), {"train": 5, "eval": 15})
        self.assertEqual(direct_control_dependencies(jobs), plan["review_controls"])

    def test_expert_gradients_isolate_cross_interaction_without_changing_values(self):
        head = DualExpert(5, 7, 4)
        point, visual = torch.rand(3, 5), torch.rand(3, 7, requires_grad=True)
        captured = []
        hook = head.point_interaction.register_forward_hook(lambda mod, args, result: captured.append(result))
        normal = head(point, visual, "autonomy_b_bidirectional")[0]
        to_visual = torch.autograd.grad(captured[-1].sum(), visual)[0]
        detached = head(point, visual, "autonomy_b_detach")[0]
        zero = torch.autograd.grad(captured[-1].sum(), visual, allow_unused=True)[0]
        hook.remove()
        self.assertGreater(float(to_visual.abs().sum()), 0)
        self.assertIsNone(zero)
        torch.testing.assert_close(normal, detached, rtol=0, atol=0)

    def test_litept_native_interface_keeps_pure_point_fallback(self):
        class LiteStub(nn.Module):
            def __init__(self):
                super().__init__()
                self.decode = nn.Linear(4, 72)

            def forward(self, data):
                self.assert_point_fields(data)
                return SimpleNamespace(feat=self.decode(data["feat"]))

            @staticmethod
            def assert_point_fields(data):
                if data.keys() - {"feat", "coord", "grid_coord", "offset"}:
                    raise AssertionError("Unexpected metadata enters LitePT")
        build, api = mock_ditr()
        torch.manual_seed(81)
        with patch("pointcloud_lab.point_backbones.load_litept", side_effect=lambda *_, **__: LiteStub()):
            models = [build(), build()]
            for model, method in zip(models, ("autonomy_lite_only", "autonomy_c_fast"), strict=True):
                install_treatment(model, api, method, PROTOCOL, reloading=True)
                model.eval()
        inputs = data(0)
        torch.testing.assert_close(models[0](inputs)["seg_logits"], models[1](inputs)["seg_logits"], rtol=0, atol=0)
        self.assertEqual(models[1](data(2))["seg_logits"].shape, (8, 16))
        point_only = models[0].train()
        self.assertFalse(point_only.backbone.img_enc.training)
        self.assertEqual(list(point_only.backbone.img_enc.parameters()), [])
        optimizer = torch.optim.SGD(point_only.parameters(), lr=.01)
        result = verify_update(point_only, inputs, optimizer, require_point_update=True)
        self.assertTrue(result["point_head_updated"])
        self.assertTrue(result["point_backbone_gradient_nonzero"])
        frozen_step = torch.optim.SGD(point_only.parameters(), lr=0.)
        with self.assertRaisesRegex(RuntimeError, "did not receive nonzero gradients and update|did not update the semantic head"):
            verify_update(point_only, inputs, frozen_step, require_point_update=True)

    def test_fresh_ptv3_filters_visual_fields_before_point_backbone(self):
        build, api = mock_ditr()
        model = build()
        install_treatment(model, api, "b9_fresh_lidar", PROTOCOL, reloading=True)
        model.train()
        seen = []
        embed = model.backbone.embedding

        def observe(points):
            seen.append(set(points))
            return embed(points)

        batch = dict(data(1), image_feat=torch.full((8, 8), float("nan")))
        with patch.object(model.backbone, "embedding", side_effect=observe):
            model(batch)["loss"].backward()
        self.assertFalse(model.backbone.img_enc.training)
        self.assertTrue(seen)
        self.assertFalse(any(key.startswith("image") for key in seen[0]))
        self.assertTrue(torch.isfinite(model.seg_head.weight.grad).all())

    def test_full_pure_point_queue_requires_both_arms_and_registers_original_point_tta(self):
        suite = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        group = "STAGE2-PT-01-FULL"
        protocols, jobs, pending = expand(suite, ROOT, ROOT / "unused", [group], method="autonomy_lite_only")
        self.assertEqual(pending, {})
        self.assertEqual(Counter(job["kind"] for job in jobs), {"train": 2, "eval": 2})
        self.assertEqual({(p["epochs"], p["batch_size"], p["seed"]) for p in protocols.values()},
                         {(50, 6, 20261101)})
        self.assertTrue(all(job["condition"] == "point_only" and not job.get("single_augmentation")
                            for job in jobs if job["kind"] == "eval"))
        with patch("pointcloud_lab.phase4_campaign.missing_het_inputs", return_value=[]):
            _, blocked, pending = expand(suite, ROOT, ROOT / "unused", [group], resources={}, allow_blocked=True)
        self.assertEqual(blocked, [])
        self.assertIn("autonomy_lite_only", pending[group])

    def test_query_sparse_matches_dense_and_geometry_rejects_far_returns(self):
        _, api = mock_ditr()
        maps = torch.randn(1, 2, 5, 4, 6)
        sample = data()
        sample["coord"][:2] = torch.tensor([[1., 0, 0], [4., 0, 0]])
        sample["image_coord"][0, 1] = torch.tensor([23., 15.])
        sample["image_coord"][5, 1] = torch.tensor([-2., 8.])
        dense, valid, allocated = query_tokens(sample, maps, 4, api, "autonomy_dense_query")
        sparse, keep, extra = query_tokens(sample, maps, 4, api, "autonomy_sparse_query")
        torch.testing.assert_close(sparse, dense, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(valid, keep)
        self.assertGreater(allocated, 0)
        self.assertEqual(extra, 0)
        _, geometry, _ = query_tokens(sample, maps, 4, api, "autonomy_geometric_query")
        self.assertTrue(geometry[0, 0])
        self.assertFalse(geometry[1, 0])

    def test_queue_reuses_training_but_keeps_tta_and_dependencies(self):
        suite = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        groups = ("STAGE1-DIAG-04", "STAGE2-PT-01", "STAGE2-FUS-01", "STAGE4-ARCH-MVP", "STAGE4-ARCH-TTA")
        _, jobs, pending = expand(suite, ROOT, ROOT / "unused", groups)
        self.assertEqual(pending, {})
        self.assertEqual(len({job["id"] for job in jobs}), len(jobs))
        by_id = {job["id"]: dict(job, gpu="0") for job in jobs}
        variants = [j for j in by_id.values() if j.get("het_model") == "autonomy_c" and j["condition"] == "clean"]
        self.assertEqual(len(variants), 2)
        self.assertEqual(len({j["train_job"] for j in variants}), 1)
        self.assertEqual(sum("--single-augmentation" in command(j, ROOT, by_id, 6019) for j in variants), 1)
        self.assertEqual(Counter(j["kind"] for j in jobs)["diag_eval"], 2)
        for j in by_id.values():
            self.assertTrue(all(dep in by_id for dep in j["dependencies"]))

    def test_external_resources_are_blocked_without_substitution(self):
        suite = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        by_id = {stage["id"]: stage for stage in suite["stages"]}
        variants, missing = het_variants(by_id["STAGE2-IMG-01"], None, {})
        self.assertEqual([candidate[0] for candidate in variants], ["autonomy_b_shared"])
        self.assertEqual(set(missing), {"autonomy_dinov2_g", "autonomy_dinov3_l"})
        variants, missing = het_variants(by_id["STAGE2-C-TRANSFER"], None, {})
        self.assertEqual(variants, [])
        self.assertEqual(set(missing), {"autonomy_c_frozen", "autonomy_c_transfer"})

    @unittest.skipUnless(SOURCE.is_file() and (ROOT.parent / "ditr_f66d1da_cpu_contract").is_dir(),
                         "Needs the cached pinned DITR source checkout")
    def test_actual_unpooling_and_point_sequential_cpe_gradient(self):
        class Sparse:
            def __init__(self, features):
                self.features = features

            def replace_feature(self, features):
                return Sparse(features)

        class CPE(nn.Module):
            def forward(self, sparse):
                self.input = sparse.features
                return sparse.replace_feature(2 * sparse.features)

        source = ROOT.parent / "ditr_f66d1da_cpu_contract/pointcept/models/modules.py"
        ns = upstream_classes()
        point_type, original_up = ns["Point"], ns["SerializedUnpooling"]
        nodes = ast.parse(source.read_text(encoding="utf-8")).body
        selected = [node for node in nodes if isinstance(node, ast.ClassDef)
                    and node.name in {"PointModule", "PointSequential"}]
        ns.update(sys=sys, OrderedDict=OrderedDict, spconv=SimpleNamespace(SparseConvTensor=Sparse,
                  modules=SimpleNamespace(is_spconv_module=lambda module: isinstance(module, CPE))))
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), ns)
        model = nn.Module()
        model.backbone = nn.Module()
        sequence = ns["PointSequential"]
        model.backbone.dec = nn.ModuleList(original_up(3, 3, 2, 3, traceable=True) for _ in range(4))
        for up in model.backbone.dec:
            up.proj = sequence(*up.proj.children())
            up.proj_skip = sequence(*up.proj_skip.children())
        stage = model.backbone.dec[0].eval()
        cpe, mapping = CPE(), torch.tensor([1, 0, 1])
        state = model.state_dict()

        def observe():
            x = torch.tensor([[1., 1., 1.], [4., 4., 4.]], requires_grad=True)
            skip = torch.zeros(3, 3, requires_grad=True)
            parent = point_type(feat=skip, image_feat=torch.zeros(3, 2), sparse_conv_feat=Sparse(skip),
                                index=torch.tensor([11, 3, 7]))
            fine = stage(point_type(feat=x, sparse_conv_feat=Sparse(x), pooling_parent=parent,
                                    pooling_inverse=mapping))
            saved = fine.feat
            sequence(cpe)(fine)
            grad = torch.autograd.grad(cpe.input.sum(), x, allow_unused=True)[0]
            return saved, cpe.input, grad, fine.index, fine.unpooling_parent.feat

        original, stale, old_grad, _, _ = observe()
        install_sparse_unpool_sync(model, SimpleNamespace(SerializedUnpooling=original_up))
        model.load_state_dict(state, strict=True)
        synchronized, effective, grad, index, coarse = observe()
        torch.testing.assert_close(synchronized, original)
        torch.testing.assert_close(effective, synchronized)
        self.assertFalse(torch.equal(stale, effective))
        self.assertIsNone(old_grad)
        self.assertGreater(float(grad.abs().sum()), 0)
        self.assertEqual(index.tolist(), [11, 3, 7])
        torch.testing.assert_close(synchronized[0], synchronized[2])
        self.assertEqual(coarse.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
