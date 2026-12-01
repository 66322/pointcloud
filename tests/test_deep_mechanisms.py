"""CPU behavior checks for the registered propagation, cache and deployment paths."""
from pathlib import Path
import unittest

import numpy as np
import torch

from pointcloud_lab.common import read_json
from pointcloud_lab.het_coverage import propagation_masks
from pointcloud_lab.inference_profile import (
    PROJECTED_MODE, DeploymentDataset, deploy_path, latency_summary, projection_occupancy,
)
from pointcloud_lab.official_upsamplers import diveup_grid
from pointcloud_lab.phase4_campaign import expand
from pointcloud_lab.propagation import BoundaryPropagation, PrototypePropagation, RegionPropagation, propagate_frames
from pointcloud_lab.temporal_memory import CausalSpatialCache
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr, verify_mock_ditr_method

ROOT = Path(__file__).resolve().parents[1]


def sample():
    rand = torch.Generator().manual_seed(614)
    count = 12
    mask = torch.zeros(count, 6, dtype=torch.bool)
    mask[::2, 0] = True
    return {"coord": torch.randn(count, 3, generator=rand), "feat": torch.rand(count, 4, generator=rand),
            "grid_coord": torch.arange(count)[:, None].expand(-1, 3).int(), "offset": torch.tensor([count]),
            "image": torch.rand(1, 6, 3, 16, 16, generator=rand), "image_mask": mask,
            "image_coord": torch.full((count, 6, 2), 6.), "segment": torch.arange(count) % 16}


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def test_boundary_gate_suppresses_cross_edge_and_zero_source(self):
        feat = torch.tensor([[1., 2], [0., 0], [0., 0]])
        xyz = torch.tensor([[2., 0, 0], [2.1, 0, 0], [2.9, 0, 0]])
        visible = torch.tensor([True, False, False])
        soft, hard = (BoundaryPropagation(2, mode) for mode in ("geo_soft", "geo_hard"))
        with torch.no_grad():
            soft.proj.weight.copy_(torch.eye(2))
            hard.load_state_dict(soft.state_dict(), strict=True)
        out_soft, _ = soft(feat, xyz, visible)
        out_hard, _ = hard(feat, xyz, visible)
        self.assertGreater(out_soft[2].abs().sum(), 0)
        self.assertGreater(out_hard[1].abs().sum(), 0)
        torch.testing.assert_close(out_hard[2], feat[2])
        torch.testing.assert_close(hard(feat, xyz, ~torch.ones_like(visible))[0], feat)

    def test_boundary_decoded_features_logits_gradient_update_and_no_eval_labels(self):
        build, api = mock_ditr()
        data = sample()
        model = build()
        protocol = read_json(ROOT / "configs/training/phase5_view_training.json")
        method = "b30_sem_soft"
        install_treatment(model, api, method, dict(protocol, methods=["control", method]))
        module = model.lab_phase4
        before = model.lab_phase4.edge[-1].weight.detach().clone()
        optimizer = torch.optim.SGD(module.parameters(), lr=.3)
        model.train()
        result = model(data)
        result["loss"].backward()
        self.assertTrue(module.edge[-1].weight.grad.abs().sum() > 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.lab_phase4.edge[-1].weight))
        seen = []
        module.register_forward_hook(lambda *args: seen.append(args[-1][0].detach().clone()))
        model.eval()
        with torch.inference_mode():
            observed = model(data)["seg_logits"]
            self.assertIsNone(module(data["feat"], data["coord"], torch.zeros(12, dtype=torch.bool))[1])
            torch.testing.assert_close(observed, model(dict(data, segment=15 - data["segment"]))["seg_logits"])
            module.boundary_mode = "sem_control"
            control = model(data)["seg_logits"]
        blind = ~data["image_mask"].any(1)
        self.assertFalse(torch.equal(seen[0][blind], seen[-1][blind]))
        self.assertFalse(torch.equal(observed[blind], control[blind]))
        other = build()
        install_treatment(other, api, method, dict(protocol, methods=["control", method]))
        other.load_state_dict(model.state_dict(), strict=True)

    def test_prototypes_reject_absent_and_low_similarity_without_cross_scan_pooling(self):
        model = PrototypePropagation(2, 3, "online", minimum=2, similarity=.25).eval()
        with torch.no_grad():
            model.projection.weight.copy_(torch.eye(2))
        feat = torch.tensor([[1., 0], [2., 0], [1., 0], [0., 1], [1., 0]])
        visible = torch.tensor([True, True, False, False, False])
        logits = torch.tensor([[10., 0, 0], [10., 0, 0], [10., 0, 0], [10., 0, 0], [0., 10, 0]])
        out = model(feat, visible, logits)
        self.assertGreater(out[2, 0], feat[2, 0])
        torch.testing.assert_close(out[3:], feat[3:])
        self.assertEqual(model.statistics()["accepted"], 1)
        self.assertEqual(model.statistics()["supported"], 2)
        dropped = PrototypePropagation(2, 3, "online_no_reject", minimum=2).eval()
        dropped.load_state_dict(model.state_dict())
        self.assertFalse(torch.equal(dropped(feat, visible, logits)[3], feat[3]))
        second = model(feat[2:], visible[2:], logits[2:])
        torch.testing.assert_close(second, feat[2:])
        # Independent global bank learns through its residual projection.
        global_bank = PrototypePropagation(2, 3, "global", similarity=-1)
        global_bank(feat, visible, logits).sum().backward()
        self.assertGreater(global_bank.projection.weight.grad.abs().sum(), 0)

    def test_all_prototype_arms_update_in_the_registered_mock_forward(self):
        for name in ("b31_global", "b31_online", "b31_online_no_reject"):
            with self.subTest(method=name):
                result = verify_mock_ditr_method(name)
                self.assertTrue(result["strict_reload"])
                self.assertGreater(result["updated_tensors"], 0)

    def test_region_propagates_only_inside_supported_cells_and_scan(self):
        layer = RegionPropagation(2)
        feat = torch.tensor([[1., 2.], [0., 0.], [1., 0.], [9., 9.], [2., 1.]])
        xyz = torch.tensor([[.1, .1, 0], [.2, .1, 0], [2., 0, 0], [2., 0, 0], [.1, .1, 0]])
        visible = torch.tensor([True, False, False, True, False])
        first, _ = propagate_frames(layer, feat, xyz, visible, torch.tensor([3, 5]))
        torch.testing.assert_close(first, feat)
        first.sum().backward()
        self.assertGreater(layer.projection.weight.grad.abs().sum(), 0)
        with torch.no_grad():
            layer.projection.weight.copy_(torch.eye(2))
        after, _ = propagate_frames(layer, feat, xyz, visible, torch.tensor([3, 5]))
        torch.testing.assert_close(after[1], feat[0])
        torch.testing.assert_close(after[2], feat[2])
        torch.testing.assert_close(after[4], feat[4])
        self.assertTrue(verify_mock_ditr_method("b27_cross_ptv3_dinov2")["strict_reload"])

    def test_world_cache_enforces_scene_age_motion_and_confidence(self):
        cache = CausalSpatialCache(cell_size=.5, max_age=1., confidence=.7, max_cells=2)
        eye = torch.eye(4)
        xyz = torch.tensor([[2., 0, 0], [3., 0, 0], [4., 0, 0]])
        hit, _ = cache.lookup(xyz, eye, scene="a", timestamp=1.)
        self.assertFalse(hit.any())
        cache.commit(torch.arange(6.).reshape(3, 2), confidence=torch.tensor([.8, .6, .9]))
        pose = eye.clone()
        pose[0, -1] = 1.
        match, vals = cache.lookup(xyz - torch.tensor([1., 0, 0]), pose, scene="a", timestamp=1.5,
                                  dynamic=torch.tensor([False, False, True]))
        self.assertEqual(match.tolist(), [True, False, False])
        torch.testing.assert_close(vals[0], torch.tensor([0., 1.]))
        cache.discard()
        with self.assertRaises(ValueError):
            cache.lookup(xyz, eye, scene="a", timestamp=1.1)
        self.assertFalse(cache.lookup(xyz, eye, scene="a", timestamp=2.5)[0].any())
        cache.discard()
        self.assertFalse(cache.lookup(xyz, eye, scene="b", timestamp=.1)[0].any())

    def test_same_checkpoint_paths_match_mask_and_skip_encoder(self):
        torch.manual_seed(4)
        build, _ = mock_ditr()
        weights = build().state_dict()
        data = sample()
        result = {}
        for mode in ("fusion_full", "fusion_mask", "fusion_skip_encoder", "fusion_no_rgb", PROJECTED_MODE):
            build, api = mock_ditr()
            model = build()
            model.load_state_dict(weights, strict=True)
            if mode in {"fusion_mask", PROJECTED_MODE}:
                deploy_path(model, api, mode)
            install_treatment(model, api, "control", {"camera_dropout": .2, "seed": 1})
            if mode in {"fusion_skip_encoder", "fusion_no_rgb"}:
                deploy_path(model, api, mode)
            call_sizes = []
            model.backbone.img_enc.register_forward_pre_hook(lambda m, args: call_sizes.append(len(args[0])))
            payload = data if mode != "fusion_no_rgb" else {k: v for k, v in data.items() if not k.startswith("image")}
            model.eval()
            with torch.inference_mode():
                result[mode] = model(payload)["seg_logits"]
            want = [1] if mode == PROJECTED_MODE else [6] if mode in {"fusion_mask", "fusion_full"} else []
            self.assertEqual(call_sizes, want)
        torch.testing.assert_close(result["fusion_mask"], result["fusion_skip_encoder"])
        torch.testing.assert_close(result["fusion_mask"], result["fusion_no_rgb"])
        torch.testing.assert_close(result["fusion_full"], result[PROJECTED_MODE])
        self.assertFalse(torch.equal(result["fusion_full"], result["fusion_mask"]))

    def test_deployment_restores_voxel_representatives_to_original_order(self):
        class GridSample:
            grid_size, keys, return_grid_coord, return_min_coord, return_displacement = 1., ("coord",), True, False, False

        class Fixture:
            test_voxelize, test_crop = GridSample(), None
            transform, post_transform = staticmethod(dict), staticmethod(dict)

            def get_data(self, index):
                return {"name": "frame", "coord": np.array([[2.1, 0, 0], [.1, 0, 0], [2.8, 0, 0]]),
                        "segment": np.array([3, 1, 4])}

        sample = DeploymentDataset(Fixture())[0]
        np.testing.assert_array_equal(np.array([1, 3])[sample["inverse"]], [3, 1, 3])
        np.testing.assert_array_equal(sample["labels"], [3, 1, 4])
        mask = np.ones((3, 1), dtype=bool)
        bins = projection_occupancy(mask, np.array([[[2.1, 0]], [[2.5, 0]], [[5., 1.]]]), 4, 4, 2)
        self.assertEqual((bins["prepared_covered_points"], bins["occupied_pixels"], bins["occupied_patches"]), (2, 1, 1))
        self.assertEqual(latency_summary([1, 2, 3])["median"], 2)

    def test_depth_jump_and_semantic_boundary_are_independent_masks(self):
        xyz = np.array([[1., 0, 0], [1.1, 0, 0], [2., 0, 0], [2.1, 0, 0]])
        named = ("CAM_FRONT",)
        cameras = {"CAM_FRONT": {"sensor2lidar_rotation": np.eye(3)}}
        groups = propagation_masks(xyz, cameras, named, np.ones((4, 1), bool), np.array([1, 2, 2, 2]),
                                   np.array([[1.], [1.1], [1.], [4.]]))
        np.testing.assert_array_equal(groups["semantic_boundary"], [True, True, False, False])
        np.testing.assert_array_equal(groups["depth_jump"], [False, False, True, True])

    def test_diveup_wrapper_preserves_s_and_l_feature_channels(self):
        class Sampler(torch.nn.Module):
            def forward(self, image, maps, target):
                self.asserted_target = target
                return torch.nn.functional.interpolate(maps, size=target, mode="nearest")

        fixture = Sampler()
        for channels in (384, 1024):
            values = torch.randn(2, channels, 2, 3)
            with torch.inference_mode():
                output = diveup_grid(fixture, values, torch.randn(2, 3, 28, 42))
            self.assertEqual(output.shape, (2, channels, 4, 6))
        self.assertEqual(fixture.asserted_target, (4, 6))

    def test_phase5_queue_merges_direct_controls_and_preserves_original_suite(self):
        suite = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        groups = ["EXP-P2-BoundaryProp", "EXP-P2-ProtoMatch", "EXP-P2-RegionProp"]
        protocols, jobs, pending = expand(suite, ROOT, Path("stage"), groups)
        self.assertEqual(len(jobs), 120)
        self.assertEqual(len(protocols), 15)
        self.assertFalse(pending)
        self.assertTrue(all(j["propagation_strata"] for j in jobs if j["kind"] == "eval"))
        _, factorial, _ = expand(suite, ROOT, Path("stage"), ["EXP-EFF-5"])
        self.assertEqual(len(factorial), 8)
        _, selected, _ = expand(suite, ROOT, Path("stage"), groups, method="b30_sem_hard")
        self.assertEqual({j["method"] for j in selected if j["kind"] == "train"},
                         {"control", "b6_knn_prop", "b30_sem_aux_control", "b30_sem_hard"})
