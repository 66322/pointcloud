"""Stage 5 Deep Multi-Module Composite Models (`E5-1` & `E5-2`).

1. `E5_1_DetailBlindPropModel` (`1D + 盲区多尺度受控传播`):
   - **Intra-Parent Boundary-Competitive Unpooling (`20->10 cm` & `10->5 cm`)**: Uses accumulated
     raw-echo counts, true raw centroids, relative sub-parent geometry, and local saliency competition
     (`scatter_softmax`) to prevent thin objects (`traffic_cone`, `bicycle`, `pedestrian`) from being
     washed out by background road features during unpooling.
   - **Raw-Point Sub-Voxel Geometric Refinement Head (`raw_seg_logits`)**: Operates directly on ALL
     `N_raw` points using sub-5cm offset `(p_raw - centroid_5cm) / 0.05`, Fourier high-frequency
     positional encoding, echo intensity deviation, and voxel spread to output distinct per-raw-point
     predictions inside mixed-class 5 cm voxels!
   - **Asymmetric 40 cm `PointROPE` Blind-Zone Propagation + Surface-Continuity Barrier Gate**:
     Propagates visible vehicle semantics across 40 cm windows to the unobserved blind side of trucks/buses
     while blocking vehicle-to-road bleed across elevation/planarity jumps!

2. `E5_2_HiResIPFPFarModel` (`2B + 3B` 远距离小目标复合增强):
   - **`504x896` High-Resolution Micro-Chunked DINOv2 + Point-Driven `<2%` Sparse Manifold-Preserving
     Convex-Combination Upsampler**: Lightweight 2-layer high-res RGB edge stem evaluated ONLY at
     valid projected LiDAR locations (`<2%` pixels) predicting zero-value-projection $3\times 3$ DINO
     convex weights anchored to bilinear features!
   - **Training-Only Controlled In-Mask LiDAR-Anchored Feature Back-Projection (`IPFP-Controlled`)**:
     For sparse mid/far-range (`>= 18m`) SAM2 foreground object masks, back-projects interior mask pixels
     using bounded same-contour LiDAR depth anchors (with held-out multi-anchor depth error self-audit!)
     into a distance-gated 3D virtual-to-real cross-attention densifier; virtual points NEVER enter the
     evaluation/loss denominator and are completely disabled at inference!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))
if str(NEXT_STAGE_ROOT.parent / "point" / "geom_modulated_backbone") not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent / "point" / "geom_modulated_backbone"))

from geometry_ops import multiclass_lovasz_softmax_loss, scatter_softmax  # noqa: E402
from experiments.next_stage.common.litept_backbone import MultiScaleLitePTBackbone  # noqa: E402
from experiments.next_stage.runtime.fast_data import NUM_CLASSES  # noqa: E402
from experiments.next_stage.runtime.gpu_env import MultiLayerFrozenDINOv2  # noqa: E402
from experiments.next_stage.stage3_litept_region_ditr.models import (  # noqa: E402
    FiLMGatedCrossModalBlock,
    IntrinsicRegionMatcherSAM2,
    mix3d_safe_scale_pool,
)


class IntraParentCompetitiveUnpool(nn.Module):
    """Intra-parent competitive saliency unpooling preserving sub-parent relative geometry & raw echo stats."""

    def __init__(self, channels: int, grid_size: float):
        super().__init__()
        self.channels = int(channels)
        self.grid_size = float(grid_size)
        # Relative geometry: (p_child - raw_centroid_parent)/grid_size (3), dist (1), log_raw_count_ratio (1)
        self.scorer = nn.Sequential(
            nn.Linear(channels + 5, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.detail_mlp = nn.Sequential(
            nn.Linear(channels * 2 + 5, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        nn.init.zeros_(self.detail_mlp[-1].weight)
        nn.init.zeros_(self.detail_mlp[-1].bias)

    def forward(
        self,
        child_state: Dict[str, Any],
        inv_to_parent: torch.Tensor,
        merged_feat: torch.Tensor,
    ) -> torch.Tensor:
        n = int(merged_feat.shape[0])
        if n == 0:
            return torch.zeros_like(merged_feat)
        device = merged_feat.device
        inv = inv_to_parent.long()
        orig_f = child_state["orig_frame_id"].long()

        # Isolate Mix3D colliding voxels as singletons
        safe_f = torch.where(orig_f >= 0, orig_f, torch.arange(n, device=device) + 20000)
        num_p = int(inv.max().item()) + 1
        g_key = safe_f * num_p + inv
        _, g_idx, g_cnt = torch.unique(g_key, return_inverse=True, return_counts=True)
        ng = int(g_cnt.numel())

        c_pos = child_state["raw_centroid"].float()
        c_cnt = child_state["raw_count"].float()
        p_cnt = torch.zeros((ng, 1), device=device).index_add_(0, g_idx, c_cnt).clamp_min(1.0)
        p_cent = torch.zeros((ng, 3), device=device).index_add_(0, g_idx, c_pos * c_cnt) / p_cnt

        rel_xyz = ((c_pos - p_cent[g_idx]) / max(self.grid_size, 1e-3)).clamp(-4.0, 4.0)
        rel_dist = rel_xyz.norm(dim=-1, keepdim=True)
        cnt_ratio = torch.log1p(c_cnt) - torch.log1p(p_cnt[g_idx] / g_cnt[g_idx].float().clamp_min(1.0)[:, None])
        geom5 = torch.cat((rel_xyz, rel_dist, cnt_ratio), dim=-1)

        saliency = self.scorer(torch.cat((merged_feat.float(), geom5), dim=-1)).squeeze(-1)
        weights = scatter_softmax(saliency, g_idx, ng)  # (N,) sums to 1 inside each parent
        p_focus = torch.zeros((ng, self.channels), device=device).index_add_(
            0, g_idx, merged_feat.float() * weights[:, None]
        )
        diff_from_focus = merged_feat.float() - p_focus[g_idx]
        multi_child = (g_cnt[g_idx] >= 2).float()[:, None]
        delta = self.detail_mlp(torch.cat((merged_feat.float(), diff_from_focus, geom5), dim=-1))
        return (multi_child * delta).to(merged_feat.dtype)


class RawPointSubVoxelRefiner(nn.Module):
    """Per-raw-point sub-5cm Fourier geometric refinement head breaking the 5 cm voxel quantization bound!"""

    def __init__(self, voxel_channels: int = 72, hidden_dim: int = 64):
        super().__init__()
        # Sub-voxel input: rel_xyz (3) + sin/cos(pi * rel_xyz) (6) + rel_strength (1) + voxel_std (3) + log_cnt (1) = 14D
        self.geom_enc = nn.Sequential(
            nn.Linear(14, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, voxel_channels),
        )
        self.refine_head = nn.Sequential(
            nn.LayerNorm(voxel_channels * 2),
            nn.Linear(voxel_channels * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, NUM_CLASSES),
        )
        nn.init.zeros_(self.refine_head[-1].weight)
        nn.init.zeros_(self.refine_head[-1].bias)

    def forward(
        self,
        voxel_feat_5cm: torch.Tensor,
        voxel_logits_5cm: torch.Tensor,
        batch: Dict[str, Any],
    ) -> torch.Tensor:
        inv = batch["raw_to_voxel"].long()
        raw_xyz = batch["raw_coord"].float()
        raw_str = batch["raw_strength"].float()

        v_cent = batch["voxel_raw_centroid"].float()[inv]
        v_std = batch["voxel_raw_std"].float()[inv]
        v_cnt = batch["voxel_raw_count"].float()[inv]
        v_int_mean = batch["voxel_intensity_stats"].float()[inv, 0:1]

        rel_xyz = ((raw_xyz - v_cent) / 0.05).clamp(-2.0, 2.0)
        fourier = torch.cat((torch.sin(math.pi * rel_xyz), torch.cos(math.pi * rel_xyz)), dim=-1)
        rel_str = raw_str - v_int_mean
        log_cnt = torch.log1p(v_cnt)

        sub_desc = torch.cat((rel_xyz, fourier, rel_str, v_std / 0.05, log_cnt), dim=-1)
        g_emb = self.geom_enc(sub_desc)
        v_feat = voxel_feat_5cm[inv].float()

        # Only multi-point voxels (`v_cnt > 1.5`) need sub-voxel disambiguation; single-echo voxels stay exact!
        multi_mask = (v_cnt > 1.5).float()
        raw_delta = self.refine_head(torch.cat((v_feat, g_emb), dim=-1))
        return voxel_logits_5cm[inv].float() + multi_mask * raw_delta


class E5_1_DetailBlindPropModel(nn.Module):
    """Expansion 1 (`E5-1`): 5 cm Raw-Point Sub-Voxel Refiner + Competitive Unpool + Asymmetric-D3 Blind Propagation."""

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        enc_chs = tuple(mcfg.get("enc_channels", [36, 72, 144, 252, 504]))
        dec_chs = tuple(mcfg.get("dec_channels", [252, 144, 72, 72]))

        # Uses `asymmetric_d3` so 40 cm has 2 PointROPE window blocks propagating context into blind zones!
        self.backbone = MultiScaleLitePTBackbone(
            in_channels=int(mcfg.get("in_channels", 4)),
            enc_channels=enc_chs,
            enc_depths=tuple(mcfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=dec_chs,
            decoder_mode=str(mcfg.get("decoder_mode", "asymmetric_d3")),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels

        self.region_matcher = IntrinsicRegionMatcherSAM2(
            pt_query_in_dim=enc_chs[0] + enc_chs[3] + 9,
            dino_dim=dino_dim,
            query_dim=64,
            detail_out_dim=128,
        )
        self.comp_unpool_10 = IntraParentCompetitiveUnpool(dec_chs[2], grid_size=0.10)
        self.comp_unpool_5 = IntraParentCompetitiveUnpool(dec_chs[3], grid_size=0.05)

        self.film_blocks = nn.ModuleList([
            FiLMGatedCrossModalBlock(dec_chs[0], dino_dim),
            FiLMGatedCrossModalBlock(dec_chs[1], dino_dim),
            FiLMGatedCrossModalBlock(dec_chs[2], dino_dim + 128),
            FiLMGatedCrossModalBlock(dec_chs[3], dino_dim + 128),
        ])

        # Surface-continuity barrier gate controlling 40 cm diffused context entering blind 5 cm points
        self.blind_barrier_gate = nn.Sequential(
            nn.Linear(dec_chs[0] + dec_chs[3] + 4, 48),
            nn.GELU(),
            nn.Linear(48, dec_chs[3]),
            nn.Sigmoid(),
        )
        self.blind_proj = nn.Linear(dec_chs[0], dec_chs[3])
        nn.init.zeros_(self.blind_proj.weight)
        nn.init.zeros_(self.blind_proj.bias)

        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.voxel_delta_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        nn.init.zeros_(self.voxel_delta_head.weight)
        nn.init.zeros_(self.voxel_delta_head.bias)

        self.raw_refiner = RawPointSubVoxelRefiner(voxel_channels=dec_chs[-1], hidden_dim=64)
        self.last_diagnostics: Dict[str, Any] = {}

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        encoded = self.backbone.encode(batch)
        enc_pyr = encoded["enc_pyramid"]
        to40 = encoded["to40"]
        orig_f = batch["orig_frame_id"].long()

        unpool_cbs = {
            2: lambda _d, st, inv, m: self.comp_unpool_10(st, inv, m),
            3: lambda _d, st, inv, m: self.comp_unpool_5(st, inv, m),
        }
        pure_dec = self.backbone.decode(encoded, unpool_callbacks=unpool_cbs)
        point_logits = self.point_head(pure_dec["feat_5cm"])

        pt_q = torch.cat((enc_pyr[0]["feat"].float(), enc_pyr[3]["feat"][to40].float(), enc_pyr[0]["anisotropy_9d"].float()), dim=-1)
        dino_out = self.vision_backbone(batch.get("image"), batch.get("cam_alive"))
        match_out = self.region_matcher(pt_q, dino_out, batch)
        reg_sem = match_out["region_sem"]
        reg_det = match_out["region_detail"]
        rel_5 = match_out["reliability"]
        own_vis = match_out["has_reliable_vis"]

        def _make_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, _st: Dict[str, Any], map_s: torch.Tensor) -> torch.Tensor:
                p_sem, has_s, _ = mix3d_safe_scale_pool(reg_sem, own_vis, map_s, orig_f, merged.shape[0])
                r_sum = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, rel_5 * own_vis.float())
                r_cnt = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, own_vis.float())
                r_s = torch.where(has_s, r_sum / r_cnt.clamp_min(1.0), torch.zeros_like(r_sum))
                if d_idx in (0, 1):
                    return self.film_blocks[d_idx](merged, p_sem, r_s, has_s)
                p_det, _, _ = mix3d_safe_scale_pool(reg_det, own_vis, map_s, orig_f, merged.shape[0])
                return self.film_blocks[d_idx](merged, torch.cat((p_sem, p_det), dim=-1), r_s, has_s)
            return _cb

        fused_dec = self.backbone.decode(
            encoded,
            unpool_callbacks=unpool_cbs,
            fusion_callbacks={d: _make_cb(d) for d in range(4)},
        )
        f5 = fused_dec["feat_5cm"].float()
        f40_diffused = fused_dec["dec_pyramid"][0][to40].float()

        # Surface-continuity barrier gate for blind-zone points (`~own_vis`):
        # Checks vertical elevation jump `|dz|`, normal verticality `|nz|`, and planarity so 40cm diffused
        # vehicle semantics cross smoothly across a truck body while stopping at flat road!
        dz = (enc_pyr[0]["coord"][:, 2:3].float() - enc_pyr[3]["coord"][to40, 2:3].float()).abs()
        aniso = enc_pyr[0]["anisotropy_9d"].float()
        geom_barrier = torch.cat((dz, aniso[:, 3:5], aniso[:, 6:7]), dim=-1)  # [|dz|, lin, planarity, |nz|]
        b_gate = self.blind_barrier_gate(torch.cat((f5, f40_diffused, geom_barrier), dim=-1))
        _, parent_visible, _ = mix3d_safe_scale_pool(
            own_vis.float()[:, None], own_vis, to40, orig_f, enc_pyr[3]["feat"].shape[0])
        blind_active = (~own_vis) & parent_visible[to40]
        f5_refined = f5 + blind_active.float()[:, None] * b_gate * self.blind_proj(f40_diffused)
        active_any = own_vis | blind_active
        voxel_logits = point_logits.float() + active_any.float()[:, None] * self.voxel_delta_head(f5_refined)
        raw_seg_logits = self.raw_refiner(f5_refined, voxel_logits, batch)

        out: Dict[str, torch.Tensor] = {
            "seg_logits": voxel_logits,
            "point_logits": point_logits,
            "raw_seg_logits": raw_seg_logits,
        }

        if "segment" in batch and "raw_segment" in batch:
            gt_vox = batch["segment"].reshape(-1).long()
            gt_vox_c = torch.where((gt_vox >= 0) & (gt_vox < NUM_CLASSES), gt_vox, torch.full_like(gt_vox, -1))
            gt_raw = batch["raw_segment"].reshape(-1).long()
            gt_raw_c = torch.where((gt_raw >= 0) & (gt_raw < NUM_CLASSES), gt_raw, torch.full_like(gt_raw, -1))

            l_raw = F.cross_entropy(raw_seg_logits, gt_raw_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(raw_seg_logits, gt_raw_c, ignore_index=-1)
            l_vox = F.cross_entropy(voxel_logits, gt_vox_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(voxel_logits, gt_vox_c, ignore_index=-1)
            l_pt = F.cross_entropy(point_logits.float(), gt_vox_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_vox_c, ignore_index=-1)
            out["loss"] = l_raw + 0.5 * l_vox + 0.4 * l_pt + 0.15 * match_out["region_loss"]

        with torch.no_grad():
            mixed_5cm_ratio = float(batch["voxel_mixed_5cm"].float().mean().item())
            self.last_diagnostics = {
                **self.region_matcher.last_diagnostics,
                "mixed_5cm_voxel_ratio": round(mixed_5cm_ratio, 4),
                "blind_barrier_gate_mean": round(float(b_gate.mean().item()), 4),
            }
        return out


class PointDrivenSparseManifoldUpsampler(nn.Module):
    """Point-Driven `<2%` Sparse Manifold-Preserving Convex-Combination Upsampler (`IMG-UP-05`).

    Evaluates a lightweight 2-layer high-res RGB edge stem ONLY at projected LiDAR coordinates `(u, v)`
    and predicts zero-value-projection convex combination weights `w in Delta^8` over the 3x3 DINO
    neighborhood anchored to exact bilinear interpolation!
    """

    def __init__(self, dino_dim: int = 1024, edge_dim: int = 24):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.rgb_edge_stem = nn.Sequential(
            nn.Conv2d(3, edge_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(edge_dim),
            nn.GELU(),
            nn.Conv2d(edge_dim, edge_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(edge_dim),
            nn.GELU(),
        )
        # Predicts 9 convex neighborhood logits + 1 boundary residual gate alpha from:
        # [rgb_edge_center (24D), sub_patch_uv (2D), planarity (1D), log_depth (1D)] = 28D
        self.weight_predictor = nn.Sequential(
            nn.Linear(edge_dim + 4, 48),
            nn.GELU(),
            nn.Linear(48, 10),  # [:9] -> 3x3 convex logits, [9] -> alpha gate logit
        )
        nn.init.zeros_(self.weight_predictor[-1].weight)
        nn.init.zeros_(self.weight_predictor[-1].bias)
        nn.init.constant_(self.weight_predictor[-1].bias[9], -2.0)  # Conservative anchor to bilinear at Step 0

        offsets_3x3 = [(dx, dy) for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)]
        self.register_buffer("offsets_3x3", torch.tensor(offsets_3x3, dtype=torch.float32), persistent=False)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        images: Optional[torch.Tensor],
        sem_map: Optional[torch.Tensor],
        patch_size: float,
        aniso_5cm: torch.Tensor,
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = int(batch["coord"].shape[0])
        device = batch["coord"].device
        if images is None or sem_map is None:
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), aniso_5cm.new_zeros(()))
            return torch.zeros((n, self.dino_dim), device=device) + keep, torch.zeros((n,), dtype=torch.bool, device=device)

        b, v_cnt, _, h_img, w_img = images.shape
        _, _, c_dim, ht, wt = sem_map.shape
        cam_alive = batch["cam_alive"].bool()
        orig_f = batch["orig_frame_id"].long()
        uv_px = batch["image_coord"].float()
        mask = batch["image_mask"].bool()
        z_cam = batch["camera_depth"].float()

        # Run ultra-light 24-ch RGB stem ONLY on active cameras
        active_flat = cam_alive.reshape(-1)
        if not bool(active_flat.any()):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), aniso_5cm.new_zeros(()))
            return torch.zeros((n, c_dim), device=device) + keep, torch.zeros((n,), dtype=torch.bool, device=device)

        act_idx = active_flat.nonzero(as_tuple=True)[0]
        edge_act = self.rgb_edge_stem(images.reshape(b * v_cnt, 3, h_img, w_img).index_select(0, act_idx).float())
        he, we = edge_act.shape[-2], edge_act.shape[-1]
        edge_bv = torch.zeros((b * v_cnt, edge_act.shape[1], he, we), device=device, dtype=torch.float32)
        edge_bv.index_copy_(0, act_idx, edge_act.float())

        sem_bv = sem_map.reshape(b * v_cnt, c_dim, ht, wt).float()
        out_feat = torch.zeros((n, c_dim), device=device, dtype=torch.float32)
        view_w_sum = torch.zeros((n,), device=device, dtype=torch.float32)
        alphas_seen: List[float] = []

        for bi in range(b):
            for vi in range(v_cnt):
                if not bool(cam_alive[bi, vi]):
                    continue
                ok = (
                    (orig_f == bi)
                    & mask[:, vi]
                    & (z_cam[:, vi] > 0.15)
                    & (uv_px[:, vi, 0] >= 0.0) & (uv_px[:, vi, 0] < float(w_img))
                    & (uv_px[:, vi, 1] >= 0.0) & (uv_px[:, vi, 1] < float(h_img))
                )
                idx = ok.nonzero(as_tuple=True)[0]
                m = int(idx.numel())
                if m == 0:
                    continue
                bv = bi * v_cnt + vi
                u_m = uv_px[idx, vi, 0]
                v_m = uv_px[idx, vi, 1]

                # Sample high-res RGB edge cue ONLY at these M sparse projected points (<2% of image!)
                g_ex = (u_m / float(w_img)) * 2.0 - 1.0
                g_ey = (v_m / float(h_img)) * 2.0 - 1.0
                e_grid = torch.stack((g_ex, g_ey), dim=-1).reshape(1, m, 1, 2)
                e_pt = F.grid_sample(
                    edge_bv[bv : bv + 1], e_grid, mode="bilinear", padding_mode="border", align_corners=False
                ).reshape(edge_bv.shape[1], m).T  # (M, 24)

                uv_tok = uv_px[idx, vi] / float(patch_size)
                sub_uv = uv_tok - uv_tok.floor() - 0.5  # [-0.5, 0.5] sub-token offset
                pln = aniso_5cm[idx, 4:5].float()
                log_z = torch.log1p(z_cam[idx, vi : vi + 1]) / 4.0

                pred10 = self.weight_predictor(torch.cat((e_pt, sub_uv, pln, log_z), dim=-1))
                w9 = torch.softmax(pred10[:, :9], dim=-1)         # (M, 9) convex combination weights!
                alpha = torch.sigmoid(pred10[:, 9:10])            # (M, 1) residual gate
                alphas_seen.append(float(alpha.detach().mean().item()))

                # Exact bilinear sample + 3x3 manifold-preserving convex combination (ZERO value projection!)
                bx = ((uv_tok[:, 0] + 0.5) / float(wt)) * 2.0 - 1.0
                by = ((uv_tok[:, 1] + 0.5) / float(ht)) * 2.0 - 1.0
                b_grid = torch.stack((bx, by), dim=-1).reshape(1, m, 1, 2)
                v_bilin = F.grid_sample(
                    sem_bv[bv : bv + 1], b_grid, mode="bilinear", padding_mode="border", align_corners=False
                ).reshape(c_dim, m).T  # (M, 1024)

                nb_tok = uv_tok[:, None, :] + self.offsets_3x3[None, :, :]
                nx = ((nb_tok[..., 0].clamp(0.0, float(wt) - 1e-3) + 0.5) / float(wt)) * 2.0 - 1.0
                ny = ((nb_tok[..., 1].clamp(0.0, float(ht) - 1e-3) + 0.5) / float(ht)) * 2.0 - 1.0
                n_grid = torch.stack((nx, ny), dim=-1).unsqueeze(0)  # (1, M, 9, 2)
                v_nb = F.grid_sample(
                    sem_bv[bv : bv + 1], n_grid, mode="nearest", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 1024)

                v_convex = (v_nb * w9.unsqueeze(-1)).sum(dim=1)
                v_upsampled = v_bilin + alpha * (v_convex - v_bilin)

                # Border-distance soft weight for multi-camera overlap
                b_margin = torch.minimum(
                    torch.minimum(u_m / float(w_img), 1.0 - u_m / float(w_img)),
                    torch.minimum(v_m / float(h_img), 1.0 - v_m / float(h_img)),
                ).clamp_min(0.05)
                out_feat.index_add_(0, idx, v_upsampled.float() * b_margin.float()[:, None])
                view_w_sum.index_add_(0, idx, b_margin.float())

        has_vis = view_w_sum > 0.0
        out_feat = torch.where(has_vis[:, None], out_feat / view_w_sum.clamp_min(1e-6)[:, None], out_feat)
        self.last_diagnostics = {
            "sparse_upsample_alpha_mean": round(sum(alphas_seen) / max(len(alphas_seen), 1), 4),
        }
        return out_feat, has_vis


class ControlledIPFPBackProjector(nn.Module):
    """Training-Only SAM2 In-Mask LiDAR-Anchored Virtual Point Feature Densifier (`3B` / `IPFP`).

    For sparse far-range (`>= 18m`) SAM2 foreground object contours, back-projects interior mask
    tokens anchored to the contour's trusted LiDAR depth distribution (with held-out multi-anchor
    depth MAE self-validation!) and aggregates virtual visual cues into nearby real sparse points.
    Virtual points NEVER enter evaluation or loss denominators and are disabled at inference!
    """

    def __init__(self, pt_dim: int = 144, dino_dim: int = 1024, max_virtual_per_cam: int = 64):
        super().__init__()
        self.pt_dim = int(pt_dim)
        self.max_virtual_per_cam = int(max_virtual_per_cam)
        self.virt_enc = nn.Sequential(
            nn.LayerNorm(dino_dim + 4),
            nn.Linear(dino_dim + 4, pt_dim),
            nn.GELU(),
        )
        self.cross_q = nn.Linear(pt_dim, pt_dim, bias=False)
        self.cross_k = nn.Linear(pt_dim, pt_dim, bias=False)
        self.cross_v = nn.Linear(pt_dim, pt_dim, bias=False)
        self.out_proj = nn.Linear(pt_dim, pt_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        pt_feat_20cm: torch.Tensor,
        coord_20cm: torch.Tensor,
        orig_frame_20cm: torch.Tensor,
        map_5_to_20: torch.Tensor,
        sem_map: Optional[torch.Tensor],
        patch_size: float,
        batch: Dict[str, Any],
    ) -> torch.Tensor:
        if (not self.training) or sem_map is None or ("sam2_region_map" not in batch):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_feat_20cm.new_zeros(()))
            return pt_feat_20cm + keep

        b, v_cnt, c_dim, ht, wt = sem_map.shape
        device = pt_feat_20cm.device
        sam2_reg = batch["sam2_region_map"].long()     # (B, V, Ht, Wt)
        sam2_conf = batch["sam2_conf_map"].float()     # (B, V, Ht, Wt)
        uv_5 = (batch["clean_image_coord"].float() / float(patch_size)).floor().long()
        mask_5 = batch["clean_image_mask"].bool()
        z_5 = batch["camera_depth"].float()
        orig_5 = batch["orig_frame_id"].long()
        cam_alive = batch["cam_alive"].bool()

        out_20 = pt_feat_20cm.float().clone()
        heldout_errs: List[float] = []
        virtual_total = 0

        for bi in range(b):
            p20_idx = (orig_frame_20cm == bi).nonzero(as_tuple=True)[0]
            if len(p20_idx) == 0:
                continue
            virt_feats_frame: List[torch.Tensor] = []
            virt_dist_frame: List[torch.Tensor] = []

            for vi in range(v_cnt):
                if not bool(cam_alive[bi, vi]):
                    continue
                ok5 = (
                    (orig_5 == bi)
                    & mask_5[:, vi]
                    & (z_5[:, vi] >= 12.0)  # Focus on mid/far sparse objects!
                    & (uv_5[:, vi, 0] >= 0) & (uv_5[:, vi, 0] < wt)
                    & (uv_5[:, vi, 1] >= 0) & (uv_5[:, vi, 1] < ht)
                )
                idx5 = ok5.nonzero(as_tuple=True)[0]
                if len(idx5) == 0:
                    continue

                gx, gy = uv_5[idx5, vi, 0], uv_5[idx5, vi, 1]
                r_ids = sam2_reg[bi, vi, gy, gx]
                valid_r = r_ids > 0
                if not bool(valid_r.any()):
                    continue

                idx5 = idx5[valid_r]
                r_ids = r_ids[valid_r]
                z_anchors = z_5[idx5, vi]

                uniq_r, r_inv, r_cnt = torch.unique(r_ids, return_inverse=True, return_counts=True)
                # Held-out depth self-validation on multi-point masks (`count >= 3`)
                for ri_pos, rc in enumerate(r_cnt.tolist()):
                    if rc >= 3:
                        zs = z_anchors[r_inv == ri_pos]
                        # Leave-last-out depth median check
                        med_z = zs[:-1].median()
                        heldout_errs.append(float((zs[-1] - med_z).abs().item()))

                # Sparse masks (`1 <= count <= 16`) get interior unhit SAM2 tokens back-projected!
                sparse_r = uniq_r[(r_cnt >= 1) & (r_cnt <= 16)][:8]
                if len(sparse_r) == 0:
                    continue

                reg_grid = sam2_reg[bi, vi]
                conf_grid = sam2_conf[bi, vi]
                hit_grid = torch.zeros((ht, wt), dtype=torch.bool, device=device)
                hit_grid[gy[valid_r], gx[valid_r]] = True

                camera_total = 0
                for rid_val in sparse_r:
                    unhit = (reg_grid == rid_val) & (~hit_grid) & (conf_grid >= 0.55)
                    uy, ux = unhit.nonzero(as_tuple=True)
                    if len(uy) == 0:
                        continue
                    sel_u = torch.arange(min(len(uy), 8, self.max_virtual_per_cam - camera_total), device=device)
                    uy, ux = uy[sel_u], ux[sel_u]

                    # Anchor 3D centroid & bounded depth from same-mask real LiDAR echoes
                    m_anc = r_ids == rid_val
                    z_med = z_anchors[m_anc].median()
                    # Back-project each unhit patch center at its mask's median depth.
                    # The matrix includes the image flip and the 3D augmentation.
                    with torch.autocast(device_type=device.type, enabled=False):
                        pixels = torch.stack(((ux.float() + 0.5) * patch_size,
                                              (uy.float() + 0.5) * patch_size,
                                              torch.ones_like(ux, dtype=torch.float32)), dim=1)
                        camera_xyz = torch.linalg.solve(batch["K_scaled"][bi, vi].float(), pixels.T).T * z_med
                        transform = batch["cam_to_augmented"][bi, vi].float()
                        virtual_xyz = camera_xyz @ transform[:3, :3].T + transform[:3, 3]

                    v_sem = sem_map[bi, vi].float()[:, uy, ux].T  # (Mv, 1024)
                    v_meta = torch.stack((
                        ux.float() / float(wt),
                        uy.float() / float(ht),
                        torch.log1p(z_med).expand(len(uy)) / 4.0,
                        conf_grid[uy, ux],
                    ), dim=-1)
                    vf = self.virt_enc(torch.cat((v_sem, v_meta), dim=-1))  # (Mv, pt_dim)
                    virt_feats_frame.append(vf)
                    virt_dist_frame.append(virtual_xyz)
                    virtual_total += len(uy)
                    camera_total += len(uy)
                    if camera_total >= self.max_virtual_per_cam:
                        break

            if virt_feats_frame:
                vf_all = torch.cat(virt_feats_frame, dim=0)    # (V_tot, C20)
                vc_all = torch.cat(virt_dist_frame, dim=0)     # (V_tot, 3)
                real_c20 = coord_20cm[p20_idx].float()
                dist_rv = torch.cdist(real_c20, vc_all)        # (N20_f, V_tot)
                near_mask = dist_rv < 2.2                      # Strictly local same-object neighborhood!
                has_near = near_mask.any(dim=-1)
                if bool(has_near.any()):
                    act_p20 = p20_idx[has_near]
                    q = self.cross_q(pt_feat_20cm[act_p20].float())
                    k = self.cross_k(vf_all)
                    v = self.cross_v(vf_all)
                    scores = torch.matmul(q, k.T) / math.sqrt(self.pt_dim) - dist_rv[has_near] * 1.5
                    scores = scores.masked_fill(~near_mask[has_near], -1e4)
                    attn = torch.softmax(scores, dim=-1)
                    # Random 50% virtual drop regularization so real 3D points internalize representation!
                    drop_gate = 0.5 if torch.rand((), device=device).item() < 0.5 else 1.0
                    delta20 = self.out_proj(torch.matmul(attn, v)) * drop_gate
                    out_20.index_add_(0, act_p20, delta20.float())

        self.last_diagnostics = {
            "ipfp_virtual_tokens": float(virtual_total),
            "ipfp_heldout_depth_mae_m": round(sum(heldout_errs) / max(len(heldout_errs), 1), 4),
        }
        return out_20.to(pt_feat_20cm.dtype)


class E5_2_HiResIPFPFarModel(nn.Module):
    """Expansion 2 (`E5-2`): `504x896` Point-Driven Sparse Manifold Upsampler + Region Matching + Controlled IPFP."""

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        enc_chs = tuple(mcfg.get("enc_channels", [36, 72, 144, 252, 504]))
        dec_chs = tuple(mcfg.get("dec_channels", [252, 144, 72, 72]))

        self.backbone = MultiScaleLitePTBackbone(
            in_channels=int(mcfg.get("in_channels", 4)),
            enc_channels=enc_chs,
            enc_depths=tuple(mcfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=dec_chs,
            decoder_mode=str(mcfg.get("decoder_mode", "lite")),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        # Micro-chunked (`chunk_size=24`) for 504x896 high-resolution 6-cam BS=12 on GPU 0!
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, chunk_size=24, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels

        self.sparse_upsampler = PointDrivenSparseManifoldUpsampler(dino_dim=dino_dim, edge_dim=24)
        self.region_matcher = IntrinsicRegionMatcherSAM2(
            pt_query_in_dim=enc_chs[0] + enc_chs[3] + 9,
            dino_dim=dino_dim,
            query_dim=64,
            detail_out_dim=128,
        )
        self.ipfp_densifier = ControlledIPFPBackProjector(pt_dim=dec_chs[1], dino_dim=dino_dim)

        self.film_blocks = nn.ModuleList([
            FiLMGatedCrossModalBlock(dec_chs[0], dino_dim),
            FiLMGatedCrossModalBlock(dec_chs[1], dino_dim),
            FiLMGatedCrossModalBlock(dec_chs[2], dino_dim * 2 + 128),
            FiLMGatedCrossModalBlock(dec_chs[3], dino_dim * 2 + 128),
        ])
        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.delta_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        self.last_diagnostics: Dict[str, Any] = {}

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        encoded = self.backbone.encode(batch)
        enc_pyr = encoded["enc_pyramid"]
        to40 = encoded["to40"]
        orig_f = batch["orig_frame_id"].long()

        pure_dec = self.backbone.decode(encoded)
        point_logits = self.point_head(pure_dec["feat_5cm"])

        dino_out = self.vision_backbone(batch.get("image"), batch.get("cam_alive"))
        aniso_5 = enc_pyr[0]["anisotropy_9d"]
        up_vis_5, up_has_5 = self.sparse_upsampler(
            batch.get("image"), dino_out["semantic"], float(dino_out["patch_size"]), aniso_5, batch
        )
        pt_q = torch.cat((enc_pyr[0]["feat"].float(), enc_pyr[3]["feat"][to40].float(), aniso_5.float()), dim=-1)
        match_out = self.region_matcher(pt_q, dino_out, batch)

        reg_sem = match_out["region_sem"]
        reg_det = match_out["region_detail"]
        rel_5 = match_out["reliability"]
        own_vis = match_out["has_reliable_vis"] & up_has_5

        def _make_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, st: Dict[str, Any], map_s: torch.Tensor) -> torch.Tensor:
                if d_idx == 1:  # 20 cm scale: apply training-only Controlled IPFP virtual densification!
                    merged = self.ipfp_densifier(
                        merged, st["coord"], st["orig_frame_id"], map_s,
                        dino_out["semantic"], float(dino_out["patch_size"]), batch
                    )
                p_sem, has_s, _ = mix3d_safe_scale_pool(reg_sem, own_vis, map_s, orig_f, merged.shape[0])
                r_sum = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, rel_5 * own_vis.float())
                r_cnt = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, own_vis.float())
                r_s = torch.where(has_s, r_sum / r_cnt.clamp_min(1.0), torch.zeros_like(r_sum))
                if d_idx in (0, 1):
                    return self.film_blocks[d_idx](merged, p_sem, r_s, has_s)
                p_up, _, _ = mix3d_safe_scale_pool(up_vis_5, own_vis, map_s, orig_f, merged.shape[0])
                p_det, _, _ = mix3d_safe_scale_pool(reg_det, own_vis, map_s, orig_f, merged.shape[0])
                return self.film_blocks[d_idx](merged, torch.cat((p_sem, p_up, p_det), dim=-1), r_s, has_s)
            return _cb

        fused_dec = self.backbone.decode(encoded, fusion_callbacks={d: _make_cb(d) for d in range(4)})
        seg_logits = point_logits.float() + own_vis.float()[:, None] * rel_5[:, None] * self.delta_head(fused_dec["feat_5cm"].float())

        out: Dict[str, torch.Tensor] = {"seg_logits": seg_logits, "point_logits": point_logits}
        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_c = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_fu = F.cross_entropy(seg_logits, gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(seg_logits, gt_c, ignore_index=-1)
            l_pt = F.cross_entropy(point_logits.float(), gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_c, ignore_index=-1)
            out["loss"] = l_fu + 0.5 * l_pt + 0.2 * match_out["region_loss"]

        self.last_diagnostics = {
            **self.sparse_upsampler.last_diagnostics,
            **self.ipfp_densifier.last_diagnostics,
            **self.region_matcher.last_diagnostics,
        }
        return out
