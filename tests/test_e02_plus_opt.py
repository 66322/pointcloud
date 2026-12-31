"""Offline physics & algorithmic unit tests for E02+ Deep Harmonized & Geometry-Guided Architecture."""
from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "full_training") not in sys.path:
    sys.path.insert(0, str(ROOT / "full_training"))

from experiments.next_stage.common.litept_backbone import encode_morton_3d, frame_windows  # noqa: E402
from experiments.next_stage.e02_plus_opt.models import (  # noqa: E402
    E02PlusMultiViewBoundaryModel,
    compute_virtual_multiview_boundary_cues,
    geo_superpoint_uncertainty_denoise,
    propagate_surface_bounded_reachability_40cm,
)
from experiments.next_stage.e02_plus_opt.train import build_e02_plus_model  # noqa: E402
from experiments.next_stage.runtime import fast_data as data, fast_eval, gpu_env, trainer  # noqa: E402
from experiments.next_stage.stage2_backbones.train_litept_variants import (  # noqa: E402
    PurePointLitePTSegmentor,
)

CONFIG_DIR = ROOT / "full_training" / "experiments" / "next_stage" / "e02_plus_opt" / "configs"


def _make_mini_nuscenes_fixture(root: Path) -> Path:
    (root / "raw").mkdir(parents=True)
    (root / "info").mkdir(parents=True)
    rng = np.random.default_rng(42)
    pts = rng.uniform(-15.0, 15.0, size=(96, 5)).astype(np.float32)
    pts[:, 3] = rng.uniform(0.0, 255.0, size=(96,)).astype(np.float32)
    pts[:, 4] = 0.0
    pts.tofile(root / "raw" / "k.bin")
    raw_lbl = np.array([17, 24, 23, 26] * 24, dtype=np.uint8)
    raw_lbl.tofile(root / "raw" / "k.seg")

    cam = dict(
        camera_intrinsics=np.array([[500.0, 0.0, 800.0], [0.0, 500.0, 450.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        sensor2lidar_rotation=np.eye(3, dtype=np.float32),
        sensor2lidar_translation=np.zeros(3, dtype=np.float32),
        data_path="fake.jpg",
    )
    entry = dict(
        lidar_path="k.bin",
        gt_segment_path="k.seg",
        token="tok_0",
        scene_token="scene_0",
        cams={name: cam for name in data.RING_CAMERAS},
        sweeps=[],
    )
    for sp in ("train", "val"):
        rows = [dict(entry, lidar_token=f"{sp}_{i}", token=f"tok_{i}") for i in range(4)]
        with (root / "info" / f"nuscenes_infos_10sweeps_{sp}.pkl").open("wb") as f:
            pickle.dump(rows, f)
    return root


class TestE02PlusOptimization(unittest.TestCase):
    def test_morton_3d_locality_fixes_100m_raster_curtain_bug(self) -> None:
        """Verify true 3D Morton Z-order groups compact 3D cubes instead of 100m 1D street curtains."""
        # Build a 2D/3D outdoor grid: 16 X-slices x 64 Y-positions spanning [-48m, +48m]
        xs = torch.arange(16)
        ys = torch.arange(64)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        grid = torch.stack((gx.reshape(-1), gy.reshape(-1), torch.zeros(16 * 64, dtype=torch.long)), dim=-1)
        coord_m = grid.float() * 1.5  # 1.5m spacing -> Y spans 96 meters!
        bids = torch.zeros((grid.shape[0],), dtype=torch.long)

        # Legacy 1D raster key: `(gx * 4096 + gy) * 4096 + gz`
        legacy_key = (grid[:, 0] * 4096 + grid[:, 1]) * 4096 + grid[:, 2]
        perm_leg, _, _ = frame_windows(legacy_key, bids, 64)
        w_leg = coord_m[perm_leg].reshape(-1, 64, 3)
        legacy_diam = (w_leg.max(dim=1).values - w_leg.min(dim=1).values).norm(dim=-1).mean().item()

        # True 3D Morton Z-order key
        morton_key = encode_morton_3d(grid, bids, axis_order=0, shift_cells=0)
        perm_mor, _, _ = frame_windows(morton_key, bids, 64)
        w_mor = coord_m[perm_mor].reshape(-1, 64, 3)
        morton_diam = (w_mor.max(dim=1).values - w_mor.min(dim=1).values).norm(dim=-1).mean().item()

        # Legacy 64-point window spans the full 94.5m Y-street; 3D Morton 8x8 square spans only ~14.8m!
        self.assertGreater(legacy_diam, 85.0)
        self.assertLess(morton_diam, 20.0)

        # Verify shifted serialization (`shift_cells=4`) changes octree boundaries across consecutive blocks
        morton_shifted = encode_morton_3d(grid, bids, axis_order=1, shift_cells=4)
        self.assertFalse(torch.equal(torch.argsort(morton_key), torch.argsort(morton_shifted)))

    def test_piemix_cross_modal_azimuth_synchronization(self) -> None:
        """Verify IAL-inspired PieMix mixes disjoint azimuth wedges while preserving exact frame camera IDs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_mini_nuscenes_fixture(Path(tmp))
            fake_rgb = np.full((84, 140, 3), 120, dtype=np.uint8)
            with mock.patch.object(data, "_fast_imread_and_resize", return_value=(fake_rgb, (900, 1600))):
                ds = data.FastNuScenesDataset(
                    root,
                    split="train",
                    image_hw=(84, 140),
                    intra_spin_sync=True,
                    perturb_projection=True,
                    ipc_uint8_images=True,
                    keep_raw_in_train=False,
                )
                s0, s1 = ds[0], ds[1]
                s0["mix_draw"] = 0.15
                s1["mix_draw"] = 0.25

            collated = data.fast_mix3d_collate_fn([s0, s1], mix_prob=1.0, mix_mode="pie_sync")
            self.assertEqual(collated.get("mix_mode_applied"), "pie_sync")
            self.assertEqual(len(collated["offset"]), 2)
            n_scene0 = int(collated["offset"][0].item())
            fids_s0 = collated["orig_frame_id"][:n_scene0]
            # Harmonized Scene 0 contains disjoint pie sectors from BOTH Frame 0 and Frame 1
            self.assertTrue(bool((fids_s0 == 0).any()))
            self.assertTrue(bool((fids_s0 == 1).any()))
            # Intra-spin laser firing offset `delta_t` is populated within [-0.025, +0.025] sec
            self.assertGreater(float(collated["delta_t"].abs().max().item()), 1e-4)
            self.assertLessEqual(float(collated["delta_t"].abs().max().item()), 0.026)

    def test_geoguide_superpoint_denoising_overrules_2d_outliers_without_road_bleed(self) -> None:
        """Verify GeoGuide Level-1 purifies car-window 2D reflection outliers while isolating adjacent road."""
        v_car = F.normalize(torch.randn(1, 64), dim=-1).squeeze(0)
        v_sky_outlier = F.normalize(torch.randn(1, 64), dim=-1).squeeze(0)
        # Make outlier orthogonal to clean car visual token
        v_sky_outlier = F.normalize(v_sky_outlier - (v_sky_outlier * v_car).sum() * v_car, dim=-1)
        d_car = torch.ones((16,), dtype=torch.float32)

        # 6 points in Superpoint 0 (car door): 5 clean `v_car` (r=0.92) + 1 corrupted reflection `v_sky_outlier` (r=0.22)
        # 2 points in Superpoint 1 (adjacent road): `v_road` (r=0.90) -> must NEVER mix with Superpoint 0!
        v_road = -v_car
        vis_sem = torch.stack([v_car] * 5 + [v_sky_outlier] + [v_road] * 2, dim=0)
        vis_det = torch.stack([d_car] * 5 + [-d_car] + [-d_car] * 2, dim=0)
        rel = torch.tensor([0.92, 0.90, 0.91, 0.89, 0.93, 0.22, 0.90, 0.91], dtype=torch.float32)
        sp_id = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.long)

        p_sem, _, p_rel, cons = geo_superpoint_uncertainty_denoise(vis_sem, vis_det, rel, sp_id)
        # Outlier idx=5 originally had ~0.0 cosine similarity to v_car; after 3D superpoint denoising > 0.95!
        cos_before = float(F.cosine_similarity(vis_sem[5:6], v_car[None, :]).item())
        cos_after = float(F.cosine_similarity(p_sem[5:6], v_car[None, :]).item())
        self.assertLess(abs(cos_before), 0.05)
        self.assertGreater(cos_after, 0.95)
        self.assertGreater(float(p_rel[5].item()), 0.55)
        self.assertLess(float(cons[5].item()), 0.30)
        # Road superpoint (idx=6,7) remains 100% pure `v_road` (`cos == 1.0`)
        self.assertGreater(float(F.cosine_similarity(p_sem[6:7], v_road[None, :]).item()), 0.999)

    def test_all_four_configs_pass_self_check(self) -> None:
        cfg_files = sorted(CONFIG_DIR.glob("e02p_*.json"))
        self.assertEqual(len(cfg_files), 4)
        for cfg_path in cfg_files:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            job = trainer.UnifiedGPU0Trainer(
                cfg["id"],
                cfg,
                build_e02_plus_model,
                require_dino=True,
                require_sam2_cache=False,
                pure_point_inference=False,
            )
            report = job.run_self_check()
            self.assertEqual(report["status"], "self_check_passed")
            self.assertEqual(report["step0_0cam_max_logit_diff"], 0.0)
            groups = {g["name"]: g for g in report["param_groups"]}
            self.assertAlmostEqual(groups["main_and_fusion"]["configured_max_lr"], 0.002)
            self.assertAlmostEqual(groups["backbone_blocks"]["configured_max_lr"], 0.0002)

    def test_zero_cam_short_circuit_and_gradient_isolation_and_sge_alignment(self) -> None:
        cfg = json.loads((CONFIG_DIR / "e02p_full_multiview_50ep.json").read_text(encoding="utf-8"))
        cfg_iso = json.loads(json.dumps(cfg))
        cfg_iso["loss_weights"]["point"] = 0.0
        cfg_iso["model"]["enable_v2p_distill"] = False

        model = E02PlusMultiViewBoundaryModel(cfg_iso, {}, self_check=True)
        batch = data.make_synthetic_batch(
            batch_size=2,
            raw_points_per_frame=180,
            with_images=True,
            image_hw=(84, 140),
            with_sam2=False,
            mix_prob=0.0,
        )
        # Inject synthetic calibration perturbation so ground-truth displacement loss fires too
        batch["clean_image_coord"] = (batch["image_coord"] + 6.0).clamp(0.0, 83.0)

        # 1. Strict 0-Cam test: bit-exact equality + 0 DINOv2 calls
        model.eval()
        model.vision_backbone.reset_counters()
        zero_batch = dict(batch)
        zero_batch["cam_alive"] = torch.zeros_like(batch["cam_alive"])
        with torch.no_grad():
            out0 = model(zero_batch)
        self.assertTrue(torch.equal(out0["seg_logits"], out0["point_logits"]))
        self.assertEqual(model.vision_backbone.image_encode_calls, 0)

        # 2. Strict Stop-Grad isolation + SGE & Pure-2D gradient flow verification
        model.train()
        model.zero_grad(set_to_none=True)
        out = model(batch)
        out["loss"].backward()

        backbone_grad = sum(
            float(p.grad.abs().max().item())
            for p in list(model.backbone.parameters()) + list(model.point_head.parameters())
            if p.grad is not None
        )
        self.assertEqual(backbone_grad, 0.0)

        sge_grad = sum(
            float(p.grad.norm().item())
            for p in list(model.region_matcher.img_sge_trunk.parameters())
            + list(model.region_matcher.pt_sge_net.parameters())
            + list(model.pure_2d_sem_head.parameters())
            if p.grad is not None
        )
        self.assertGreater(sge_grad, 0.0)

    def test_ab1_untrained_pure_2d_head_cannot_change_fusion(self) -> None:
        """AB1 must be independent of the random pure-2D reliability head."""
        cfg = json.loads((CONFIG_DIR / "e02p_ab1_grad_isolation_50ep.json").read_text(encoding="utf-8"))
        self.assertFalse(cfg["model"]["use_pure_2d_reliability"])
        model = E02PlusMultiViewBoundaryModel(cfg, {}, self_check=True).eval()
        batch = data.make_synthetic_batch(
            batch_size=1,
            raw_points_per_frame=150,
            with_images=True,
            image_hw=(84, 140),
            with_sam2=False,
            mix_prob=0.0,
        )
        with torch.no_grad():
            before = model(batch)["seg_logits"].clone()
            for parameter in model.pure_2d_sem_head.parameters():
                parameter.add_(torch.randn_like(parameter) * 10.0)
            after = model(batch)["seg_logits"]
        self.assertTrue(torch.equal(before, after))

    def test_virtual_bev_boundary_blocks_vehicle_to_road_bleed_while_diffusing_blind_car_roof(self) -> None:
        road_xyz = torch.tensor([[0.4 * i, 0.0, 0.0] for i in range(12)], dtype=torch.float32)
        car_xyz = torch.tensor(
            [
                [1.0, 0.15, 0.85],  # visible car door
                [1.2, 0.15, 1.05],  # visible car pillar
                [1.8, 0.15, 1.35],  # blind car roof (0.8m away)
                [2.2, 0.15, 1.35],  # blind car roof (1.2m away)
                [2.6, 0.15, 1.10],  # blind car rear (1.6m away)
                [1.0, 0.10, 0.02],  # road contact point directly under visible car door!
            ],
            dtype=torch.float32,
        )
        xyz = torch.cat((road_xyz, car_xyz), dim=0)
        n_tot = xyz.shape[0]
        aniso = torch.zeros((n_tot, 9), dtype=torch.float32)
        aniso[:12, 4] = 0.90
        aniso[:12, 8] = 1.00  # unit normal (0, 0, 1)
        aniso[12:17, 4] = 0.70
        aniso[12:17, 6] = 1.00  # unit normal (1, 0, 0)
        aniso[17, 4] = 0.90
        aniso[17, 8] = 1.00  # unit normal (0, 0, 1)

        fids = torch.zeros((n_tot,), dtype=torch.long)
        cues = compute_virtual_multiview_boundary_cues(xyz, xyz, aniso, fids)

        self.assertGreater(float(cues["ground_prob"][:12].mean().item()), 0.75)
        self.assertLess(float(cues["ground_prob"][12:17].max().item()), 0.15)
        self.assertGreater(float(cues["virtual_occ_jump"][17].item()), 0.45)
        # Road point right under car door MUST have a distinct superpoint_id from the car door!
        self.assertNotEqual(int(cues["superpoint_id"][12].item()), int(cues["superpoint_id"][17].item()))

        init_conf = torch.zeros((n_tot,), dtype=torch.float32)
        init_conf[12] = 0.92
        init_conf[13] = 0.90
        grid_40 = torch.floor((xyz + 10.0) / 0.40).long()

        reach = propagate_surface_bounded_reachability_40cm(
            init_conf,
            xyz,
            grid_40,
            fids,
            cues["ground_prob"],
            cues["normal_sensor"],
            window_size=64,
            num_hops=2,
        )
        self.assertGreater(float(reach[14:17].min().item()), 0.45)
        self.assertLess(float(reach[17].item()), 0.05)
        self.assertLess(float(reach[:12].max().item()), 0.05)

    def test_uint8_ipc_ram_cache_warmstart_and_unified_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_mini_nuscenes_fixture(Path(tmp))
            fake_rgb = np.full((84, 140, 3), 128, dtype=np.uint8)

            with mock.patch.object(data, "_fast_imread_and_resize", return_value=(fake_rgb, (900, 1600))):
                ds_u8 = data.FastNuScenesDataset(
                    root,
                    split="train",
                    image_hw=(84, 140),
                    ipc_uint8_images=True,
                    keep_raw_in_train=False,
                    lidar_ram_cache="on",
                    camera_failure_aug="single_drop",
                )
                ds_f32 = data.FastNuScenesDataset(
                    root,
                    split="train",
                    image_hw=(84, 140),
                    ipc_uint8_images=False,
                    keep_raw_in_train=True,
                    lidar_ram_cache="off",
                    camera_failure_aug="single_drop",
                )
                self.assertIsNotNone(ds_u8._shared_lidar_pack)
                s_u8 = ds_u8[0]
                s_f32 = ds_f32[0]

            self.assertEqual(int(s_u8["raw_coord"].shape[0]), 1)
            self.assertGreater(int(s_f32["raw_coord"].shape[0]), 10)
            self.assertTrue(torch.equal(s_u8["coord"], s_f32["coord"]))
            self.assertTrue(torch.equal(s_u8["feat"], s_f32["feat"]))
            self.assertTrue(torch.equal(s_u8["voxel_intensity_stats"], s_f32["voxel_intensity_stats"]))
            self.assertTrue(torch.equal(s_u8["segment"], s_f32["segment"]))
            self.assertEqual(s_u8["image_u8"].dtype, torch.uint8)

            b_u8 = data.fast_mix3d_collate_fn([s_u8], mix_prob=0.0)
            b_f32 = data.fast_mix3d_collate_fn([s_f32], mix_prob=0.0)
            moved = next(iter(gpu_env.CUDAPrefetcher([b_u8], torch.device("cpu"))))
            self.assertIn("image", moved)
            self.assertNotIn("image_u8", moved)
            self.assertLess(float((moved["image"] - b_f32["image"]).abs().max().item()), 1e-5)

        s2_cfg = json.loads(
            (ROOT / "full_training/experiments/next_stage/stage2_backbones/configs/s2_litept_star_50ep.json").read_text(
                encoding="utf-8"
            )
        )
        e02p_cfg = json.loads((CONFIG_DIR / "e02p_full_multiview_50ep.json").read_text(encoding="utf-8"))
        s2_model = PurePointLitePTSegmentor(s2_cfg)
        with torch.no_grad():
            s2_model.seg_head.bias.fill_(0.1234)
        e02p_model = E02PlusMultiViewBoundaryModel(e02p_cfg, {}, self_check=True)
        trainer.load_backbone(e02p_model, {"state_dict": s2_model.state_dict()})
        self.assertTrue(torch.allclose(e02p_model.point_head.bias, s2_model.seg_head.bias))

        val_batch = data.make_synthetic_batch(batch_size=2, raw_points_per_frame=150, with_sam2=False)
        e02p_model.eval()
        ev = fast_eval.GPUBincountSliceEvaluator(num_scenes=3, device=torch.device("cpu"))
        with torch.no_grad():
            ev.update(val_batch, e02p_model(val_batch))
        rep = ev.finalize()
        uc = rep["unified_coverage"]
        self.assertEqual(
            uc["visible_points"]["labelled_points"] + uc["invisible_points"]["labelled_points"],
            uc["all_points"]["labelled_points"],
        )
        self.assertEqual(
            uc["visible_points"]["wrong_to_right"] + uc["invisible_points"]["wrong_to_right"],
            uc["all_points"]["wrong_to_right"],
        )

    def test_bfloat16_autocast_and_piemix_checkpoint_roundtrip(self) -> None:
        """Verify H800 bf16 autocast dtype safety, PieMix forward/backward, and strict state_dict roundtrip."""
        cfg = json.loads((CONFIG_DIR / "e02p_full_multiview_50ep.json").read_text(encoding="utf-8"))
        model = E02PlusMultiViewBoundaryModel(cfg, {}, self_check=True)

        with tempfile.TemporaryDirectory() as tmp:
            root = _make_mini_nuscenes_fixture(Path(tmp))
            fake_rgb = np.full((84, 140, 3), 135, dtype=np.uint8)
            with mock.patch.object(data, "_fast_imread_and_resize", return_value=(fake_rgb, (900, 1600))):
                ds = data.FastNuScenesDataset(
                    root,
                    split="train",
                    image_hw=(84, 140),
                    intra_spin_sync=True,
                    perturb_projection=True,
                    camera_failure_aug="single_drop",
                    ipc_uint8_images=True,
                    keep_raw_in_train=False,
                )
                s0, s1 = ds[0], ds[1]
                s0["mix_draw"] = 0.10
                s1["mix_draw"] = 0.20

            pie_batch = data.fast_mix3d_collate_fn([s0, s1], mix_prob=1.0, mix_mode="pie_sync")
            moved_batch = next(iter(gpu_env.CUDAPrefetcher([pie_batch], torch.device("cpu"))))

        model.train()
        opt, _, _ = trainer.build_grouped_optimizer_and_scheduler(model, cfg["protocol"], total_steps=5)
        opt.zero_grad(set_to_none=True)
        # Execute under bfloat16 autocast to catch any grid_sample / index_add_ / matmul dtype mismatch!
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = model(moved_batch)
            loss = out["loss"]
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        opt.step()

        # Verify strict state_dict roundtrip for evaluation & checkpoint resume
        ckpt_state = {k: v.clone() for k, v in model.state_dict().items()}
        reloaded = E02PlusMultiViewBoundaryModel(cfg, {}, self_check=True)
        reloaded.load_state_dict(ckpt_state, strict=True)
        reloaded.eval()
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_eval = reloaded(moved_batch)
        self.assertTrue(bool(torch.isfinite(out_eval["seg_logits"]).all()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
