"""Stage 3 Core Innovation 1: LitePT + DITR + Point-to-Region Matching + SAM2 Contour Guidance.

Contains two deeply designed models:
1. `LitePTDITRBaseModel` (`S3-Base`):
   Replaces PTv3 in DITR with `MultiScaleLitePTBackbone` (`LitePT-S` or `S*`), inserting a
   16-neighbor distance-biased `LocalNeighborhoodFusionAdapter` with zero-initialized residual
   scaling at each of the 4 fusion stages (`40, 20, 10, 5 cm`) while keeping frozen DINOv2-L
   and standard single-patch point-to-image assignment.
2. `LitePTDITRRegionSAM2Model` (`S3-Region-SAM2-Full` — Flagship Model 1):
   - Shallow (5 cm `36-D`) + Deep (40 cm `252-D`) + 9-D Anisotropy pure-point query (`64-D`);
   - Multi-layer DINOv2-L (`12, 18, 24`) semantic + `3x3` high-frequency edge detail keys/values;
   - Camera-intrinsic (`fx, fy`) & true camera-depth (`Z_cam`) adaptive 9-candidate regional search
     with strict out-of-bounds masking;
   - Slope-safe Z-buffer occlusion prior (`1x3` horizontal + `3x3` depth support, distinguishing
     occluded vs unknown/empty support) + decoupled Top-3 intra-view soft aggregation + cross-camera
     arbitration & learnable `Null` rejection;
   - 4-stage coarse-to-fine point-conditioned `FiLM` gated fusion + pure-point safety path (`z_point`)
     + geometry-barrier blind-zone propagation gate (`g_prop`, supporting scale-cut propagation audit);
   - Non-contradictory 5-term training objective (`L_fused + 0.5 L_point + 0.2 L_sam2_region +
     0.1 L_3d_boundary + 0.05 L_region_consistency`).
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

from geometry_ops import gpu_multiscale_boundary_loss, multiclass_lovasz_softmax_loss  # noqa: E402
from experiments.next_stage.common.litept_backbone import MultiScaleLitePTBackbone, frame_windows  # noqa: E402
from experiments.next_stage.runtime.fast_data import NUM_CLASSES  # noqa: E402
from experiments.next_stage.runtime.gpu_env import MultiLayerFrozenDINOv2  # noqa: E402

CANDIDATE_DIRS_9 = (
    (0.0, 0.0),
    (-1.0, 0.0),
    (1.0, 0.0),
    (0.0, -1.0),
    (0.0, 1.0),
    (-1.0, -1.0),
    (1.0, -1.0),
    (-1.0, 1.0),
    (1.0, 1.0),
)


@torch.no_grad()
def build_slope_safe_depth_buffers(
    camera_depth: torch.Tensor,
    image_coord: torch.Tensor,
    image_mask: torch.Tensor,
    orig_frame_id: torch.Tensor,
    batch_size: int,
    grid_hw: Tuple[int, int],
    patch_size: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize per-(frame, view) sparse LiDAR depth buffers on GPU with slope-safe 1x3 horizontal min.

    Returns:
        z_horiz_1x3: `(B*V, 1, Ht, Wt)` horizontal 1x3 min depth (immune to pitched road slope gradients!)
        z_local_3x3: `(B*V, 1, Ht, Wt)` 3x3 local min depth
        support_cnt: `(B*V, 1, Ht, Wt)` supporting LiDAR echo count per patch
    """
    n_pts, v_cnt = image_mask.shape
    ht, wt = int(grid_hw[0]), int(grid_hw[1])
    device = image_mask.device

    uv = image_coord.float() / float(patch_size)
    gx = uv[..., 0].floor().long()
    gy = uv[..., 1].floor().long()
    valid = (
        image_mask.bool()
        & (orig_frame_id[:, None] >= 0)
        & (camera_depth > 0.1)
        & (gx >= 0) & (gx < wt)
        & (gy >= 0) & (gy < ht)
    )

    cam_ids = torch.arange(v_cnt, device=device)[None, :].expand(n_pts, v_cnt)
    cell_idx = ((orig_frame_id.clamp_min(0)[:, None] * v_cnt + cam_ids) * ht + gy.clamp(0, ht - 1)) * wt + gx.clamp(0, wt - 1)
    total = batch_size * v_cnt * ht * wt

    z_min = torch.full((total,), float("inf"), device=device, dtype=torch.float32)
    cnt = torch.zeros((total,), device=device, dtype=torch.float32)
    if bool(valid.any()):
        z_min.scatter_reduce_(0, cell_idx[valid], camera_depth[valid].float(), reduce="amin")
        cnt.index_add_(0, cell_idx[valid], torch.ones_like(camera_depth[valid], dtype=torch.float32))

    z_raw = z_min.reshape(batch_size * v_cnt, 1, ht, wt)
    z_neg = torch.where(torch.isfinite(z_raw), -z_raw, torch.full_like(z_raw, -1e9))

    # 1x3 horizontal min depth: road surface slope varies vertically with row v, NOT horizontally!
    z_1x3_neg = F.max_pool2d(z_neg, kernel_size=(1, 3), stride=1, padding=(0, 1))
    z_3x3_neg = F.max_pool2d(z_neg, kernel_size=3, stride=1, padding=1)
    cnt_3x3 = F.avg_pool2d(cnt.reshape(batch_size * v_cnt, 1, ht, wt), kernel_size=3, stride=1, padding=1) * 9.0

    z_1x3 = torch.where(z_1x3_neg > -1e8, -z_1x3_neg, torch.zeros_like(z_1x3_neg))
    z_3x3 = torch.where(z_3x3_neg > -1e8, -z_3x3_neg, torch.zeros_like(z_3x3_neg))
    return z_1x3, z_3x3, cnt_3x3


def mix3d_safe_scale_pool(
    vis_5cm: torch.Tensor,
    valid_5cm: torch.Tensor,
    map_5_to_scale: torch.Tensor,
    orig_frame_5cm: torch.Tensor,
    num_scale_points: int,
    *,
    mode: str = "mean",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool 5 cm visual features to a coarser scale `(40/20/10 cm)` while isolating Mix3D cross-frame voxels!

    Returns:
        pooled_vis: `(N_scale, C)` pooled visual feature (0 on unobserved or Mix3D-colliding voxels)
        scale_has_vis: `(N_scale,)` bool whether scale voxel has pure-frame valid visual support
        fine_residual_5cm: `(N_5cm, C)` `vis_5cm - parent_mean` on valid 5 cm points
    """
    n5, c = vis_5cm.shape
    device = vis_5cm.device
    vf = vis_5cm.float()
    val_b = valid_5cm.bool() & (orig_frame_5cm >= 0)
    val_f = val_b.float()
    idx_s = map_5_to_scale.long()

    cnt = torch.zeros((num_scale_points,), device=device, dtype=torch.float32).index_add_(0, idx_s, val_f)
    vsum = torch.zeros((num_scale_points, c), device=device, dtype=torch.float32).index_add_(
        0, idx_s, vf * val_f[:, None]
    )
    vmean = vsum / cnt.clamp_min(1.0)[:, None]

    # Isolate any coarse voxel that merged valid visual points from >= 2 different Mix3D frames
    fmin = torch.full((num_scale_points,), 10**9, device=device, dtype=torch.long)
    fmax = torch.full((num_scale_points,), -10**9, device=device, dtype=torch.long)
    # Include blind children. A visible point cannot give its camera to another frame.
    fmin.scatter_reduce_(0, idx_s, orig_frame_5cm.long(), reduce="amin")
    fmax.scatter_reduce_(0, idx_s, orig_frame_5cm.long(), reduce="amax")
    pure_frame = (fmin == fmax) & (fmin >= 0)
    has_vis = (cnt > 0.5) & pure_frame

    if mode == "max" and bool(val_b.any()):
        masked = vf.masked_fill(~val_b[:, None], float("-inf"))
        vmax = torch.full((num_scale_points, c), float("-inf"), device=device, dtype=torch.float32)
        vmax.scatter_reduce_(0, idx_s[:, None].expand_as(masked), masked, reduce="amax")
        pooled = torch.where(has_vis[:, None], vmax, torch.zeros_like(vmax))
    else:
        pooled = torch.where(has_vis[:, None], vmean, torch.zeros_like(vmean))

    fine_diff = torch.where(val_b[:, None] & has_vis[idx_s, None], vf - vmean[idx_s], torch.zeros_like(vf))
    return pooled, has_vis, fine_diff


class LocalNeighborhoodFusionAdapter(nn.Module):
    """16-neighbor distance-biased local geometry adapter aligning LitePT stages to 4-level visual fusion.

    Used in `S3-Base` (`N1` bridge) & `S3-Region-SAM2`: aggregates serialized local `K=16` neighbors
    with relative `(dx, dy, dz, dist, intensity_diff)` distance-biased attention -> `LayerNorm ->
    2-layer MLP -> zero-initialized residual scale`.
    """

    def __init__(self, pt_channels: int, vis_channels: int, *, k_neighbors: int = 16, num_heads: int = 4):
        super().__init__()
        self.pt_channels = int(pt_channels)
        self.vis_channels = int(vis_channels)
        self.k_neighbors = int(k_neighbors)
        while pt_channels % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.num_heads = int(num_heads)
        self.head_dim = pt_channels // num_heads

        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_channels),
            nn.Linear(vis_channels, pt_channels),
            nn.GELU(),
        )
        self.q_proj = nn.Linear(pt_channels, pt_channels, bias=False)
        self.kv_proj = nn.Linear(pt_channels, pt_channels * 2, bias=False)
        self.rel_bias = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, self.num_heads),
        )
        self.post_mlp = nn.Sequential(
            nn.LayerNorm(pt_channels),
            nn.Linear(pt_channels, pt_channels * 2),
            nn.GELU(),
            nn.Linear(pt_channels * 2, pt_channels),
        )
        # Zero-initialized residual scale ensures Step-0 does not shock LitePT's pure-point features!
        self.res_scale = nn.Parameter(torch.zeros(1, pt_channels))

    def forward(
        self,
        pt_feat: torch.Tensor,
        vis_feat: torch.Tensor,
        has_vis: torch.Tensor,
        state: Dict[str, Any],
    ) -> torch.Tensor:
        if not bool(has_vis.any()):
            keepalive = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_feat.new_zeros(()))
            return pt_feat + keepalive.to(pt_feat.dtype)

        n, c = pt_feat.shape
        v_aligned = torch.zeros((n, c), device=pt_feat.device, dtype=torch.float32)
        vis_idx = has_vis.nonzero(as_tuple=True)[0]
        v_aligned.index_copy_(0, vis_idx, self.vis_proj(vis_feat[vis_idx].float()).float())

        # Local K=16 serialized neighborhood distance-biased aggregation
        grid = state["grid_coord"].long()
        b_ids = state["batch_ids"].long()
        g_shift = grid - grid.min(dim=0, keepdim=True).values
        key = b_ids * (4096 ** 3) + (g_shift[:, 0] * 4096 + g_shift[:, 1]) * 4096 + g_shift[:, 2]
        k = min(self.k_neighbors, n)
        perm, inv_perm, valid = frame_windows(key, b_ids, k)
        x_mix = (pt_feat.float() + v_aligned)[perm]
        coord_ord = state["coord"].float()[perm]
        nw = x_mix.shape[0] // k
        xw = x_mix.reshape(nw, k, c)
        cw = coord_ord.reshape(nw, k, 3)

        rel_xyz = cw.unsqueeze(2) - cw.unsqueeze(1)  # (W, k, k, 3)
        rel_dist = rel_xyz.norm(dim=-1, keepdim=True)
        bias = self.rel_bias(torch.cat((rel_xyz, rel_dist), dim=-1)).permute(0, 3, 1, 2)  # (W, H, k, k)

        q = self.q_proj(xw).reshape(nw, k, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(xw).reshape(nw, k, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k_t, v_t = kv[0], kv[1]

        scores = torch.matmul(q, k_t.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        scores = scores.masked_fill(~valid[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        agg = torch.matmul(attn, v_t).transpose(1, 2).reshape(nw * k, c)[inv_perm]

        adapted = self.post_mlp(agg)
        # Apply residual strictly on voxels with visual support so blind voxels aren't shifted by bias
        out = pt_feat.float() + has_vis.float()[:, None] * (self.res_scale * adapted)
        return out.to(pt_feat.dtype)


class FiLMGatedCrossModalBlock(nn.Module):
    """Point-conditioned FiLM `(1 + tanh(gamma)) * vis + beta` gated residual block for Stage 3 `S3-Region`."""

    def __init__(self, pt_channels: int, vis_channels: int):
        super().__init__()
        self.pt_channels = int(pt_channels)
        self.vis_norm = nn.Sequential(
            nn.LayerNorm(vis_channels),
            nn.Linear(vis_channels, pt_channels),
            nn.GELU(),
        )
        self.film_gen = nn.Sequential(
            nn.LayerNorm(pt_channels),
            nn.Linear(pt_channels, pt_channels * 2),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(pt_channels * 2 + 1, pt_channels),
            nn.GELU(),
            nn.Linear(pt_channels, pt_channels),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(pt_channels, pt_channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        pt_feat: torch.Tensor,
        vis_feat: torch.Tensor,
        reliability: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(active_mask.any()):
            keepalive = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_feat.new_zeros(()))
            return pt_feat + keepalive.to(pt_feat.dtype)

        idx = active_mask.nonzero(as_tuple=True)[0]
        p_sub = pt_feat[idx].float()
        v_sub = self.vis_norm(vis_feat[idx].float())
        r_sub = reliability[idx].float().reshape(-1, 1)

        gamma, beta = self.film_gen(p_sub).chunk(2, dim=-1)
        modulated = v_sub * (1.0 + torch.tanh(gamma)) + beta
        gate = self.gate_mlp(torch.cat((p_sub, modulated, r_sub), dim=-1))
        delta = self.out_proj(gate * modulated * r_sub)

        out = pt_feat.float().clone()
        out.index_add_(0, idx, delta.float())
        return out.to(pt_feat.dtype)


class IntrinsicRegionMatcherSAM2(nn.Module):
    """Intrinsic- & Depth-Adaptive 9-Candidate Point-to-Region Matcher with Slope-Safe Occlusion,
    Decoupled Intra-View Soft Selection, Cross-View Arbitration, Learnable `Null` Rejection,
    and Non-Contradictory SAM2 Contour + Geometric Recovery Supervision!
    """

    def __init__(
        self,
        pt_query_in_dim: int = 36 + 252 + 9,
        dino_dim: int = 1024,
        *,
        query_dim: int = 64,
        detail_out_dim: int = 128,
        num_heads: int = 4,
        sigma_angle_rad: float = 0.026,   # ~1.5 deg nominal angular tolerance
        sigma_trans_m: float = 0.25,      # ~0.25 m lateral tolerance
        top_k_agg: int = 3,
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.query_dim = int(query_dim)
        self.detail_out_dim = int(detail_out_dim)
        self.num_heads = int(num_heads)
        self.head_dim = query_dim // num_heads
        self.sigma_angle_rad = float(sigma_angle_rad)
        self.sigma_trans_m = float(sigma_trans_m)
        self.top_k_agg = int(top_k_agg)

        self.register_buffer("cand_dirs", torch.tensor(CANDIDATE_DIRS_9, dtype=torch.float32), persistent=False)

        # Shallow + Deep + Anisotropy pure-point query projection
        self.q_net = nn.Sequential(
            nn.LayerNorm(pt_query_in_dim),
            nn.Linear(pt_query_in_dim, 128),
            nn.GELU(),
            nn.Linear(128, query_dim),
        )

        # Multi-layer DINO key: 16D from layer12 edge diff + 16D from layer18 edge diff + 32D from layer24 semantic
        self.k_mid12 = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 16, bias=False))
        self.k_mid18 = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 16, bias=False))
        self.k_sem24 = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 32, bias=False))

        # High-frequency detail value compressor (fed into 10 cm & 5 cm fine fusion stages!)
        self.v_detail_proj = nn.Sequential(
            nn.LayerNorm(dino_dim * 2 + 4),
            nn.Linear(dino_dim * 2 + 4, detail_out_dim),
            nn.GELU(),
        )

        # 8-D candidate geometric/occlusion/vitality prior scorer
        # [dx_norm, dy_norm, occ_slope_safe, occ_3x3, unknown_depth, log_support, border_margin, vitality_sharp]
        self.geom_scorer = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Camera-level view reliability + explicit `Null` rejection scorer
        self.view_arbiter = nn.Sequential(
            nn.Linear(query_dim + 6, 48),
            nn.GELU(),
            nn.Linear(48, 2),  # [view_logit, null_evidence_logit]
        )
        nn.init.constant_(self.view_arbiter[-1].bias[1], -1.8)  # Start conservatively trusting clean views

        self.temperature = nn.Parameter(torch.tensor(0.7))
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        pt_query_raw: torch.Tensor,
        dino_out: Dict[str, Any],
        batch: Dict[str, Any],
    ) -> Dict[str, Any]:
        sem_map = dino_out["semantic"]
        patch_size = float(dino_out["patch_size"])
        n_pts = int(pt_query_raw.shape[0])
        device = pt_query_raw.device

        if sem_map is None or int(dino_out["active_cameras"]) == 0:
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_query_raw.new_zeros(()))
            z_sem = torch.zeros((n_pts, self.dino_dim), device=device, dtype=torch.float32) + keep
            z_det = torch.zeros((n_pts, self.detail_out_dim), device=device, dtype=torch.float32)
            z_rel = torch.zeros((n_pts,), device=device, dtype=torch.float32)
            z_mask = torch.zeros((n_pts,), device=device, dtype=torch.bool)
            self.last_diagnostics = {
                "active_pairs": 0.0, "mean_shift_px": 0.0, "null_accept_rate": 1.0,
                "occluded_reject_rate": 0.0, "candidate_entropy": 0.0,
            }
            return {
                "region_sem": z_sem,
                "region_detail": z_det,
                "reliability": z_rel,
                "has_reliable_vis": z_mask,
                "region_loss": pt_query_raw.sum() * 0.0,
            }

        b, v_cnt, _, ht, wt = sem_map.shape
        mid12 = dino_out["mid12_diff"]
        mid18 = dino_out["mid18_diff"]
        vit_map = batch.get("image_vitality")
        if vit_map is None:
            vit_map = torch.ones((b, v_cnt, 4, ht, wt), device=device, dtype=torch.float32) * 0.7

        orig_frame = batch["orig_frame_id"].long()
        cam_alive = batch["cam_alive"].bool()  # (B, V)
        uv_in = batch["image_coord"].float()   # (N, V, 2)
        mask_in = batch["image_mask"].bool()   # (N, V)
        z_cam = batch["camera_depth"].float()  # (N, V)
        K_scaled = batch["K_scaled"].float()   # (B, V, 3, 3)

        valid_frame = orig_frame >= 0
        f_clamped = orig_frame.clamp(0, b - 1)
        alive_per_pt = cam_alive[f_clamped] & valid_frame[:, None]
        uv_patch = uv_in / patch_size

        valid_pv = (
            mask_in
            & alive_per_pt
            & (z_cam > 0.15)
            & (uv_patch[..., 0] >= 0.0) & (uv_patch[..., 0] < float(wt))
            & (uv_patch[..., 1] >= 0.0) & (uv_patch[..., 1] < float(ht))
        )

        if not bool(valid_pv.any()):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_query_raw.new_zeros(()))
            return {
                "region_sem": torch.zeros((n_pts, self.dino_dim), device=device) + keep,
                "region_detail": torch.zeros((n_pts, self.detail_out_dim), device=device),
                "reliability": torch.zeros((n_pts,), device=device),
                "has_reliable_vis": torch.zeros((n_pts,), device=device, dtype=torch.bool),
                "region_loss": pt_query_raw.sum() * 0.0,
            }

        z_1x3, z_3x3, cnt_3x3 = build_slope_safe_depth_buffers(
            z_cam, uv_in, valid_pv, orig_frame, b, (ht, wt), patch_size
        )

        # Precompute compact 64-D key map `(B*V, 64, Ht, Wt)` ONCE across all image patches!
        sem_bv = sem_map.reshape(b * v_cnt, self.dino_dim, ht, wt).float()
        m12_bv = mid12.reshape(b * v_cnt, self.dino_dim, ht, wt).float()
        m18_bv = mid18.reshape(b * v_cnt, self.dino_dim, ht, wt).float()
        vit_bv = vit_map.reshape(b * v_cnt, 4, ht, wt).float()

        key_hw = torch.cat((
            self.k_mid12(m12_bv.permute(0, 2, 3, 1)),
            self.k_mid18(m18_bv.permute(0, 2, 3, 1)),
            self.k_sem24(sem_bv.permute(0, 2, 3, 1)),
        ), dim=-1).permute(0, 3, 1, 2).contiguous()  # (B*V, 64, Ht, Wt)

        q_pts = self.q_net(pt_query_raw.float())  # (N, 64)

        sam2_reg_bv = (
            batch["sam2_region_map"].reshape(b * v_cnt, 1, ht, wt).float()
            if "sam2_region_map" in batch
            else None
        )
        sam2_conf_bv = (
            batch["sam2_conf_map"].reshape(b * v_cnt, 1, ht, wt).float()
            if "sam2_conf_map" in batch
            else None
        )
        clean_uv_patch = batch["clean_image_coord"].float() / patch_size
        clean_mask = batch["clean_image_mask"].bool()

        # Accumulators over `(point, camera)` pairs
        acc_sem = torch.zeros((n_pts, self.dino_dim), device=device, dtype=torch.float32)
        acc_det = torch.zeros((n_pts, self.detail_out_dim), device=device, dtype=torch.float32)
        acc_view_exp = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        acc_null_exp = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        has_pair = torch.zeros((n_pts,), device=device, dtype=torch.bool)

        reg_losses: List[torch.Tensor] = []
        diag_shifts: List[float] = []
        diag_entropies: List[float] = []
        diag_occ_null: List[float] = []
        active_pair_count = 0

        temp = self.temperature.clamp(0.15, 2.0)
        k_cand = self.cand_dirs.shape[0]

        for bi in range(b):
            for vi in range(v_cnt):
                if not bool(cam_alive[bi, vi]):
                    continue
                sel = (orig_frame == bi) & valid_pv[:, vi]
                pt_idx = sel.nonzero(as_tuple=True)[0]
                m = int(pt_idx.numel())
                if m == 0:
                    continue
                active_pair_count += m
                has_pair[pt_idx] = True
                bv = bi * v_cnt + vi

                uv_m = uv_patch[pt_idx, vi]  # (M, 2)
                z_m = z_cam[pt_idx, vi]      # (M,)
                fx = K_scaled[bi, vi, 0, 0].clamp_min(100.0)
                fy = K_scaled[bi, vi, 1, 1].clamp_min(100.0)

                # Metric-depth & true-intrinsic adaptive search radius in patch units
                rx = ((fx * (self.sigma_angle_rad + self.sigma_trans_m / z_m.clamp_min(1.5))) / patch_size).clamp(0.6, 2.8)
                ry = ((fy * (self.sigma_angle_rad * 0.7 + 0.5 * self.sigma_trans_m / z_m.clamp_min(1.5))) / patch_size).clamp(0.5, 2.0)
                radii = torch.stack((rx, ry), dim=-1)[:, None, :]  # (M, 1, 2)
                offsets = self.cand_dirs[None, :, :] * radii       # (M, 9, 2)
                cand_uv = uv_m[:, None, :] + offsets               # (M, 9, 2)

                in_b = (
                    (cand_uv[..., 0] >= 0.0) & (cand_uv[..., 0] < float(wt))
                    & (cand_uv[..., 1] >= 0.0) & (cand_uv[..., 1] < float(ht))
                )
                in_b[:, 0] = True

                gx = ((cand_uv[..., 0].clamp(0.0, float(wt) - 1e-3) + 0.5) / float(wt)) * 2.0 - 1.0
                gy = ((cand_uv[..., 1].clamp(0.0, float(ht) - 1e-3) + 0.5) / float(ht)) * 2.0 - 1.0
                grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)  # (1, M, 9, 2)

                # Sample compact 64-D keys + depth buffers + vitality first!
                k_cand_feat = F.grid_sample(
                    key_hw[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 64)
                z13_nb = F.grid_sample(
                    z_1x3[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(m, k_cand)
                z33_nb = F.grid_sample(
                    z_3x3[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(m, k_cand)
                cnt_nb = F.grid_sample(
                    cnt_3x3[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(m, k_cand)
                vit_nb = F.grid_sample(
                    vit_bv[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 4)

                unknown_depth = (cnt_nb < 0.5).float()
                tol = 0.30 + 0.01 * z_m[:, None].clamp_min(0.5)
                occ_1x3 = torch.where(cnt_nb >= 0.5, ((z_m[:, None] - z13_nb) / tol).clamp(-1.0, 4.0), torch.zeros_like(z13_nb))
                occ_3x3 = torch.where(cnt_nb >= 0.5, ((z_m[:, None] - z33_nb) / tol).clamp(-1.0, 4.0), torch.zeros_like(z33_nb))
                border_dist = torch.minimum(
                    torch.minimum(cand_uv[..., 0] / float(wt), (float(wt) - cand_uv[..., 0]) / float(wt)),
                    torch.minimum(cand_uv[..., 1] / float(ht), (float(ht) - cand_uv[..., 1]) / float(ht)),
                ).clamp(0.0, 0.5) * 2.0

                geom_in = torch.stack((
                    offsets[..., 0] / 3.0,
                    offsets[..., 1] / 2.0,
                    occ_1x3,
                    occ_3x3,
                    unknown_depth,
                    torch.log1p(cnt_nb.clamp_min(0.0)) / 3.0,
                    border_dist,
                    vit_nb[..., 3],  # raw Laplacian sharpness
                ), dim=-1)

                # Multi-head query-key dot-product + geometry/occlusion score
                qm = q_pts[pt_idx].reshape(m, 1, self.num_heads, self.head_dim)
                km = k_cand_feat.reshape(m, k_cand, self.num_heads, self.head_dim)
                content_logit = (qm * km).sum(dim=-1).mean(dim=-1) / math.sqrt(self.head_dim)
                cand_logits = (content_logit + self.geom_scorer(geom_in).squeeze(-1)) / temp
                # Mild center prior (+0.35, NOT +3.0 so candidates actually move off-center!)
                cand_logits[:, 0] = cand_logits[:, 0] + 0.35
                cand_logits = cand_logits.masked_fill(~in_b, -1e4)

                cand_probs = torch.softmax(cand_logits, dim=-1)  # (M, 9)

                # Top-3 soft temperature-weighted region aggregation (differentiable at train & inference!)
                top_vals, top_idx = torch.topk(cand_probs, k=min(self.top_k_agg, k_cand), dim=-1)
                top_weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (M, 3)
                top_grid = torch.gather(
                    grid.squeeze(0), 1, top_idx.unsqueeze(-1).expand(-1, -1, 2)
                ).unsqueeze(0)  # (1, M, 3, 2)

                # Sample heavy 1024-D semantic & mid-layer details ONLY at the Top-3 winning positions (~3x VRAM save!)
                sem_top = F.grid_sample(
                    sem_bv[bv : bv + 1], top_grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 3, 1024)
                m12_top = F.grid_sample(
                    m12_bv[bv : bv + 1], top_grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)
                m18_top = F.grid_sample(
                    m18_bv[bv : bv + 1], top_grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)
                vit_top = F.grid_sample(
                    vit_bv[bv : bv + 1], top_grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)

                reg_sem_m = (sem_top * top_weights.unsqueeze(-1)).sum(dim=1)  # (M, 1024)
                det_cat = torch.cat((m12_top, m18_top, vit_top), dim=-1)
                reg_det_m = self.v_detail_proj((det_cat * top_weights.unsqueeze(-1)).sum(dim=1))  # (M, 128)

                # View trustworthiness & `Null` rejection arbitration
                best_occ = torch.gather(occ_1x3, 1, top_idx[:, :1]).squeeze(-1)
                best_unk = torch.gather(unknown_depth, 1, top_idx[:, :1]).squeeze(-1)
                best_bdr = torch.gather(border_dist, 1, top_idx[:, :1]).squeeze(-1)
                best_vit = torch.gather(vit_nb[..., 0], 1, top_idx[:, :1]).squeeze(-1)
                ent = -(cand_probs * cand_probs.clamp_min(1e-7).log()).sum(dim=-1) / math.log(k_cand)
                max_score = cand_logits.max(dim=-1).values.detach().clamp(-5.0, 5.0)

                arb_in = torch.cat((
                    q_pts[pt_idx],
                    best_occ[:, None],
                    best_unk[:, None],
                    best_bdr[:, None],
                    best_vit[:, None],
                    ent[:, None],
                    max_score[:, None],
                ), dim=-1)
                arb_out = self.view_arbiter(arb_in)  # (M, 2): [view_logit, null_logit]
                w_view = torch.exp(arb_out[:, 0].clamp(-8.0, 8.0))
                w_null = torch.exp(arb_out[:, 1].clamp(-8.0, 8.0))

                acc_sem.index_add_(0, pt_idx, reg_sem_m.float() * w_view.float()[:, None])
                acc_det.index_add_(0, pt_idx, reg_det_m.float() * w_view.float()[:, None])
                acc_view_exp.index_add_(0, pt_idx, w_view.float())
                acc_null_exp.index_add_(0, pt_idx, w_null.float())

                # Non-contradictory SAM2 Contour + Geometric Perturbation Recovery Supervision (train-only)
                if self.training:
                    c_uv_m = clean_uv_patch[pt_idx, vi]
                    c_ok = clean_mask[pt_idx, vi]
                    perturbed = ((uv_m - c_uv_m).norm(dim=-1) > 0.15) & c_ok

                    if sam2_reg_bv is not None and sam2_conf_bv is not None:
                        # Sample SAM2 region IDs & confidence at clean reference AND all 9 candidates
                        ref_gx = ((c_uv_m[:, 0].clamp(0.0, float(wt) - 1e-3) + 0.5) / float(wt)) * 2.0 - 1.0
                        ref_gy = ((c_uv_m[:, 1].clamp(0.0, float(ht) - 1e-3) + 0.5) / float(ht)) * 2.0 - 1.0
                        ref_grid = torch.stack((ref_gx, ref_gy), dim=-1).reshape(1, m, 1, 2)
                        ref_reg = F.grid_sample(
                            sam2_reg_bv[bv : bv + 1], ref_grid, mode="nearest", padding_mode="zeros", align_corners=False
                        ).reshape(m)
                        ref_conf = F.grid_sample(
                            sam2_conf_bv[bv : bv + 1], ref_grid, mode="nearest", padding_mode="zeros", align_corners=False
                        ).reshape(m)
                        cand_reg = F.grid_sample(
                            sam2_reg_bv[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                        ).reshape(m, k_cand)

                        has_trusted_mask = c_ok & (ref_reg > 0.5) & (ref_conf >= 0.45)
                        same_obj_depth_ok = (
                            in_b
                            & (cand_reg == ref_reg[:, None])
                            & (occ_1x3 < 1.0)
                        )
                        has_pos_cand = has_trusted_mask & same_obj_depth_ok.any(dim=-1)
                        if bool(has_pos_cand.any()):
                            pos_mass = (cand_probs[has_pos_cand] * same_obj_depth_ok[has_pos_cand].float()).sum(dim=-1)
                            reg_losses.append(-torch.log(pos_mass.clamp_min(1e-5)).mean())

                        # Teach `Null` rejection ONLY when all 9 candidates are verified occluded!
                        all_occluded = (occ_1x3 > 1.25).all(dim=-1) & (unknown_depth < 0.5).all(dim=-1)
                        if bool(all_occluded.any()):
                            p_null_pair = w_null / (w_view + w_null).clamp_min(1e-6)
                            reg_losses.append(-torch.log(p_null_pair[all_occluded].clamp_min(1e-5)).mean() * 0.5)

                    # On synthetically perturbed unoccluded points, softly guide expected candidate toward clean target
                    unocc_pert = perturbed & (occ_1x3[:, 0] < 0.6)
                    if bool(unocc_pert.any()):
                        dist_to_clean = (cand_uv[unocc_pert] - c_uv_m[unocc_pert, None, :]).norm(dim=-1)
                        exp_err = (cand_probs[unocc_pert] * dist_to_clean).sum(dim=-1)
                        reg_losses.append(F.smooth_l1_loss(exp_err, torch.zeros_like(exp_err), beta=0.5) * 0.5)

                with torch.no_grad():
                    exp_off_px = ((cand_probs.unsqueeze(-1) * offsets).sum(dim=1).norm(dim=-1) * patch_size).mean()
                    diag_shifts.append(float(exp_off_px.item()))
                    diag_entropies.append(float(ent.mean().item()))
                    occ_mask = occ_1x3[:, 0] > 1.0
                    if bool(occ_mask.any()):
                        p_n = (w_null / (w_view + w_null).clamp_min(1e-6))[occ_mask]
                        diag_occ_null.append(float(p_n.mean().item()))

        total_denom = (acc_view_exp + acc_null_exp).clamp_min(1e-6)
        accept_prob = torch.where(has_pair, acc_view_exp / total_denom, torch.zeros_like(acc_view_exp))
        view_norm = acc_view_exp.clamp_min(1e-6)[:, None]
        region_sem = torch.where(has_pair[:, None], acc_sem / view_norm, torch.zeros_like(acc_sem))
        region_det = torch.where(has_pair[:, None], acc_det / view_norm, torch.zeros_like(acc_det))

        region_loss = torch.stack(reg_losses).mean() if reg_losses else (pt_query_raw.sum() * 0.0)
        with torch.no_grad():
            null_rate = float((1.0 - accept_prob[has_pair]).mean().item()) if bool(has_pair.any()) else 1.0
            self.last_diagnostics = {
                "active_pairs": float(active_pair_count),
                "mean_shift_px": round(sum(diag_shifts) / max(len(diag_shifts), 1), 4),
                "null_accept_rate": round(null_rate, 4),
                "occluded_reject_rate": round(sum(diag_occ_null) / max(len(diag_occ_null), 1), 4),
                "candidate_entropy": round(sum(diag_entropies) / max(len(diag_entropies), 1), 4),
            }

        return {
            "region_sem": region_sem,
            "region_detail": region_det,
            "reliability": accept_prob,
            "has_reliable_vis": has_pair & (accept_prob > 0.05),
            "region_loss": region_loss,
        }


class LitePTDITRBaseModel(nn.Module):
    """Stage 3 Step 1 Bridge (`S3-Base` / `N1`): LitePT-S + 4-Level Local Neighborhood Adapter + DITR 4-Stage Fusion."""

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        dec_chs = tuple(mcfg.get("dec_channels", [252, 144, 72, 72]))
        self.backbone = MultiScaleLitePTBackbone(
            in_channels=int(mcfg.get("in_channels", 4)),
            enc_channels=tuple(mcfg.get("enc_channels", [36, 72, 144, 252, 504])),
            enc_depths=tuple(mcfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=dec_chs,
            decoder_mode=str(mcfg.get("decoder_mode", "lite")),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        vis_dim = self.vision_backbone.output_channels

        self.adapters = nn.ModuleList([
            LocalNeighborhoodFusionAdapter(dec_chs[d], vis_dim, k_neighbors=16)
            for d in range(4)
        ])
        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.seg_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.last_diagnostics: Dict[str, Any] = {}

    def _assign_single_patch_ditr(self, sem_map: Optional[torch.Tensor], patch_size: int, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        n = int(batch["coord"].shape[0])
        device = batch["coord"].device
        if sem_map is None:
            return torch.zeros((n, self.vision_backbone.output_channels), device=device), torch.zeros((n,), dtype=torch.bool, device=device)

        b, v_cnt, c, ht, wt = sem_map.shape
        out = torch.zeros((n, c), device=device, dtype=torch.float32)
        has_v = torch.zeros((n,), device=device, dtype=torch.bool)
        orig_f = batch["orig_frame_id"].long()
        cam_alive = batch["cam_alive"].bool()
        uv = (batch["image_coord"].float() / float(patch_size)).floor().long()
        mask = batch["image_mask"].bool()

        # Standard DITR rule: last valid camera overwrites
        for bi in range(b):
            for vi in range(v_cnt):
                if not bool(cam_alive[bi, vi]):
                    continue
                ok = (
                    (orig_f == bi)
                    & mask[:, vi]
                    & (uv[:, vi, 0] >= 0) & (uv[:, vi, 0] < wt)
                    & (uv[:, vi, 1] >= 0) & (uv[:, vi, 1] < ht)
                )
                idx = ok.nonzero(as_tuple=True)[0]
                if len(idx) > 0:
                    fmap = sem_map[bi, vi].float()  # (C, Ht, Wt)
                    out[idx] = fmap[:, uv[idx, vi, 1], uv[idx, vi, 0]].T
                    has_v[idx] = True
        return out, has_v

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        encoded = self.backbone.encode(batch)
        # Pure-point decode reference
        pure_dec = self.backbone.decode(encoded)
        point_logits = self.point_head(pure_dec["feat_5cm"])

        dino_out = self.vision_backbone(batch.get("image"), batch.get("cam_alive"))
        vis_5cm, valid_5cm = self._assign_single_patch_ditr(dino_out["semantic"], dino_out["patch_size"], batch)
        orig_f = batch["orig_frame_id"].long()

        def _make_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, target_state: Dict[str, Any], map_5_to_s: torch.Tensor) -> torch.Tensor:
                pooled_v, has_v, _ = mix3d_safe_scale_pool(
                    vis_5cm, valid_5cm, map_5_to_s, orig_f, merged.shape[0], mode="max"
                )
                return self.adapters[d_idx](merged, pooled_v, has_v, target_state)
            return _cb

        callbacks = {d: _make_cb(d) for d in range(4)}
        fused_dec = self.backbone.decode(encoded, fusion_callbacks=callbacks)
        seg_logits = self.seg_head(fused_dec["feat_5cm"])

        out: Dict[str, torch.Tensor] = {"seg_logits": seg_logits, "point_logits": point_logits}
        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_clean = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_fu = F.cross_entropy(seg_logits.float(), gt_clean, ignore_index=-1) + multiclass_lovasz_softmax_loss(seg_logits.float(), gt_clean, ignore_index=-1)
            l_pt = F.cross_entropy(point_logits.float(), gt_clean, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_clean, ignore_index=-1)
            out["loss"] = l_fu + 0.3 * l_pt

        self.last_diagnostics = {
            "valid_vis_5cm_ratio": round(float(valid_5cm.float().mean().item()), 4),
            "active_cameras_encoded": int(dino_out["active_cameras"]),
        }
        return out


class LitePTDITRRegionSAM2Model(nn.Module):
    """Stage 3 Flagship (`S3-Region-SAM2-Full` / `2A + 3C + 5B`):
    LitePT-S + Multi-Layer DINOv2 + Intrinsic/Depth-Adaptive 9-Candidate Region Matching +
    Slope-Safe Occlusion & Null Rejection + SAM2 Contour Supervision + Safe Protected Path & Propagation Control!
    """

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        lw = cfg.get("loss_weights", {})
        self.w_point = float(lw.get("point", 0.5))
        self.w_region = float(lw.get("region", 0.2))
        self.w_boundary = float(lw.get("boundary", 0.1))
        self.w_consistency = float(lw.get("consistency", 0.05))

        # Scale-cut mask for Step 4 propagation intervention audit (`None` = all 4 scales active)
        self.enabled_fusion_scales = set(mcfg.get("enabled_fusion_scales", [0, 1, 2, 3]))
        self.allow_blind_parent_propagation = bool(mcfg.get("allow_blind_parent_propagation", True))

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
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels
        detail_dim = 128

        self.region_matcher = IntrinsicRegionMatcherSAM2(
            pt_query_in_dim=enc_chs[0] + enc_chs[3] + 9,
            dino_dim=dino_dim,
            query_dim=64,
            detail_out_dim=detail_dim,
        )

        # 4-stage FiLM gated blocks:
        # d=0 (40cm) & d=1 (20cm) take regional semantics (1024D)
        # d=2 (10cm) & d=3 (5cm) take regional semantics + fine intra-parent diff + local detail (1024 + 1024 + 128)
        self.film_blocks = nn.ModuleList([
            FiLMGatedCrossModalBlock(dec_chs[0], dino_dim),
            FiLMGatedCrossModalBlock(dec_chs[1], dino_dim),
            FiLMGatedCrossModalBlock(dec_chs[2], dino_dim * 2 + detail_dim),
            FiLMGatedCrossModalBlock(dec_chs[3], dino_dim * 2 + detail_dim),
        ])

        # Pure-point classification head & protected safety residual delta head
        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.own_delta_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.own_gate = nn.Sequential(nn.Linear(dec_chs[-1] + 2, 32), nn.GELU(), nn.Linear(32, 1), nn.Sigmoid())
        nn.init.zeros_(self.own_delta_head.weight)
        nn.init.zeros_(self.own_delta_head.bias)

        # Controlled blind-side vehicle propagation head (only for blind points sharing an observed 40cm parent
        # with geometric continuity, preventing car-to-road bleed!)
        self.blind_prop_delta = nn.Linear(dec_chs[-1] + dec_chs[0], NUM_CLASSES)
        self.blind_prop_gate = nn.Sequential(
            nn.Linear(dec_chs[-1] + dec_chs[0] + 3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.blind_prop_delta.weight)
        nn.init.zeros_(self.blind_prop_delta.bias)

        # Training-only 5 cm 3D semantic boundary auxiliary head
        self.boundary_aux_head = nn.Sequential(
            nn.LayerNorm(dec_chs[-1]),
            nn.Linear(dec_chs[-1], 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.last_diagnostics: Dict[str, Any] = {}

    def _compute_3d_boundary_and_consistency_loss(
        self,
        feat_5cm: torch.Tensor,
        gt_clean: torch.Tensor,
        to10: torch.Tensor,
        orig_frame: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 5 cm 3D label-transition boundary BCE + intra-region feature consistency loss."""
        valid = (gt_clean >= 0) & (gt_clean < NUM_CLASSES) & (orig_frame >= 0)
        if int(valid.sum().item()) < 4:
            zero = feat_5cm.sum() * 0.0
            return zero, zero

        # Identify 10 cm cells containing >= 2 distinct GT semantic classes -> 3D boundary target!
        y_v = gt_clean[valid]
        p_v = to10[valid].long()
        f_v = orig_frame[valid].long()
        n_p = int(p_v.max().item()) + 1
        key = f_v * n_p + p_v
        _, g_inv = torch.unique(key, return_inverse=True)
        ng = int(g_inv.max().item()) + 1

        cmin = torch.full((ng,), 999, device=feat_5cm.device, dtype=torch.long)
        cmax = torch.full((ng,), -1, device=feat_5cm.device, dtype=torch.long)
        cmin.scatter_reduce_(0, g_inv, y_v, reduce="amin")
        cmax.scatter_reduce_(0, g_inv, y_v, reduce="amax")
        bnd_target = (cmin < cmax).float()[g_inv]

        bnd_logits = self.boundary_aux_head(feat_5cm[valid].float()).squeeze(-1)
        pos_weight = ((1.0 - bnd_target.mean()) / bnd_target.mean().clamp_min(0.05)).clamp(1.0, 8.0)
        l_bnd = F.binary_cross_entropy_with_logits(bnd_logits, bnd_target, pos_weight=pos_weight)

        l_cons, _ = gpu_multiscale_boundary_loss(feat_5cm, gt_clean, to10, orig_frame.clamp_min(0))
        return l_bnd, l_cons

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        encoded = self.backbone.encode(batch)
        enc_pyr = encoded["enc_pyramid"]
        to40 = encoded["to40"]
        to20 = encoded["to20"]
        to10 = encoded["to10"]
        orig_f = batch["orig_frame_id"].long()

        # 1. Pure-point decode path (`z_point` is 100% protected when 0-Cam or all views rejected!)
        pure_dec = self.backbone.decode(encoded)
        pure_feat_5cm = pure_dec["feat_5cm"]
        point_logits = self.point_head(pure_feat_5cm)

        # 2. Pre-fusion shallow (5cm 36D) + deep (40cm 252D) + 9D anisotropy query
        f5_pre = enc_pyr[0]["feat"]
        f40_pre = enc_pyr[3]["feat"][to40]
        aniso_5 = enc_pyr[0]["anisotropy_9d"]
        pt_query_raw = torch.cat((f5_pre.float(), f40_pre.float(), aniso_5.float()), dim=-1)

        # 3. Active-camera DINOv2 multi-layer extraction & 9-candidate region matching
        dino_out = self.vision_backbone(batch.get("image"), batch.get("cam_alive"))
        match_out = self.region_matcher(pt_query_raw, dino_out, batch)

        reg_sem_5 = match_out["region_sem"]          # (N, 1024)
        reg_det_5 = match_out["region_detail"]       # (N, 128)
        rel_5 = match_out["reliability"]             # (N,) in [0, 1]
        own_vis_5 = match_out["has_reliable_vis"]    # (N,) bool

        if not bool(own_vis_5.any()):
            keep = (
                sum((p.reshape(-1)[0] * 0.0 for p in self.film_blocks.parameters()), point_logits.new_zeros(()))
                + self.own_delta_head.weight.sum() * 0.0
                + self.blind_prop_delta.weight.sum() * 0.0
                + self.boundary_aux_head[1].weight.sum() * 0.0
            )
            seg_logits = point_logits + keep
            out0: Dict[str, torch.Tensor] = {"seg_logits": seg_logits, "point_logits": point_logits}
            if "segment" in batch:
                gt = batch["segment"].reshape(-1).long()
                gt_clean = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
                l_pt = F.cross_entropy(point_logits.float(), gt_clean, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_clean, ignore_index=-1)
                out0["loss"] = l_pt + keep
            return out0

        # 4. 4-Stage Coarse-to-Fine FiLM Gated Fusion
        def _make_film_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, _state: Dict[str, Any], map_5_to_s: torch.Tensor) -> torch.Tensor:
                if d_idx not in self.enabled_fusion_scales:
                    return merged
                n_s = merged.shape[0]
                pooled_sem, has_s, _ = mix3d_safe_scale_pool(
                    reg_sem_5, own_vis_5, map_5_to_s, orig_f, n_s, mode="mean"
                )
                rel_sum = torch.zeros((n_s,), device=merged.device, dtype=torch.float32).index_add_(
                    0, map_5_to_s, rel_5 * own_vis_5.float()
                )
                rel_cnt = torch.zeros((n_s,), device=merged.device, dtype=torch.float32).index_add_(
                    0, map_5_to_s, own_vis_5.float()
                )
                rel_s = torch.where(has_s, rel_sum / rel_cnt.clamp_min(1.0), torch.zeros_like(rel_sum))

                if d_idx in (0, 1):
                    # 40 cm & 20 cm inject regional object semantics
                    return self.film_blocks[d_idx](merged, pooled_sem, rel_s, has_s)

                # 10 cm & 5 cm inject regional semantics + intra-parent fine visual diff + high-freq edge detail
                # Compare siblings to the next coarser parent. Averaging residuals
                # against this same cell's mean would identically cancel.
                parent_map = to20 if d_idx == 2 else to10
                _, _, fine_sem_diff_5 = mix3d_safe_scale_pool(
                    reg_sem_5, own_vis_5, parent_map, orig_f, enc_pyr[4 - d_idx]["feat"].shape[0]
                )
                pooled_diff, _, _ = mix3d_safe_scale_pool(
                    fine_sem_diff_5, own_vis_5, map_5_to_s, orig_f, n_s, mode="mean"
                )
                pooled_det, _, _ = mix3d_safe_scale_pool(
                    reg_det_5, own_vis_5, map_5_to_s, orig_f, n_s, mode="mean"
                )
                rich_vis = torch.cat((pooled_sem, pooled_diff, pooled_det), dim=-1)
                return self.film_blocks[d_idx](merged, rich_vis, rel_s, has_s)

            return _cb

        fused_dec = self.backbone.decode(encoded, fusion_callbacks={d: _make_film_cb(d) for d in range(4)})
        fused_feat_5cm = fused_dec["feat_5cm"]
        fused_feat_40cm = fused_dec["dec_pyramid"][0]

        # 5. Point Cloud Safety Path:
        # `z_fused = z_point + m_own * rel * g_own * delta_own + (1 - m_own) * m_parent40 * g_prop * delta_prop`
        pt_probs = F.softmax(point_logits.detach().float(), dim=-1)
        pt_entropy = -(pt_probs * pt_probs.clamp_min(1e-7).log()).sum(dim=-1, keepdim=True) / math.log(NUM_CLASSES)

        g_own = self.own_gate(torch.cat((fused_feat_5cm.float(), rel_5[:, None], pt_entropy), dim=-1))
        delta_own = self.own_delta_head(fused_feat_5cm.float())
        own_term = own_vis_5.float()[:, None] * rel_5[:, None] * g_own * delta_own

        # Controlled blind-zone propagation (e.g., unobserved side of a truck sharing a 40 cm parent cell,
        # gated by height/planarity difference so vehicle semantics do NOT bleed onto flat road!)
        _, parent40_has_vis, _ = mix3d_safe_scale_pool(
            reg_sem_5, own_vis_5, to40, orig_f, fused_feat_40cm.shape[0], mode="mean"
        )
        blind_shared_40 = (~own_vis_5) & parent40_has_vis[to40] & (orig_f >= 0)
        if self.allow_blind_parent_propagation and bool(blind_shared_40.any()):
            p40_up = fused_feat_40cm[to40].float()
            dz_to_parent = (enc_pyr[0]["coord"][:, 2:3].float() - enc_pyr[3]["coord"][to40, 2:3].float()).abs()
            planarity = aniso_5[:, 4:5].float()
            prop_in = torch.cat((fused_feat_5cm.float(), p40_up), dim=-1)
            g_prop = self.blind_prop_gate(torch.cat((prop_in, dz_to_parent, planarity, pt_entropy), dim=-1))
            delta_prop = self.blind_prop_delta(prop_in)
            prop_term = blind_shared_40.float()[:, None] * g_prop * delta_prop
        else:
            keep_prop = self.blind_prop_delta.weight.sum() * 0.0 + self.blind_prop_gate[0].weight.sum() * 0.0
            prop_term = torch.zeros_like(own_term) + keep_prop

        seg_logits = point_logits.float() + own_term + prop_term

        out: Dict[str, torch.Tensor] = {
            "seg_logits": seg_logits,
            "point_logits": point_logits,
        }

        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_clean = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_fused = (
                F.cross_entropy(seg_logits, gt_clean, ignore_index=-1)
                + multiclass_lovasz_softmax_loss(seg_logits, gt_clean, ignore_index=-1)
            )
            l_point = (
                F.cross_entropy(point_logits.float(), gt_clean, ignore_index=-1)
                + multiclass_lovasz_softmax_loss(point_logits.float(), gt_clean, ignore_index=-1)
            )
            if self.training:
                l_bnd, l_cons = self._compute_3d_boundary_and_consistency_loss(
                    fused_feat_5cm, gt_clean, to10, orig_f
                )
            else:
                l_bnd = seg_logits.sum() * 0.0
                l_cons = seg_logits.sum() * 0.0

            l_reg = match_out["region_loss"]
            total_loss = (
                l_fused
                + self.w_point * l_point
                + self.w_region * l_reg
                + self.w_boundary * l_bnd
                + self.w_consistency * l_cons
            )
            out["loss"] = total_loss
            out["loss_fused"] = l_fused.detach()
            out["loss_point"] = l_point.detach()
            out["loss_region"] = l_reg.detach()
            out["loss_boundary"] = l_bnd.detach()
            out["loss_consistency"] = l_cons.detach()

        with torch.no_grad():
            pred_pt = point_logits.argmax(dim=-1)
            pred_fu = seg_logits.argmax(dim=-1)
            unshared_blind = (~own_vis_5) & (~parent40_has_vis[to40])
            self.last_diagnostics = {
                **self.region_matcher.last_diagnostics,
                "own_reliable_vis_ratio": round(float(own_vis_5.float().mean().item()), 4),
                "blind_shared40_ratio": round(float(blind_shared_40.float().mean().item()), 4),
                "unshared_blind_changed_pts": int((pred_pt[unshared_blind] != pred_fu[unshared_blind]).sum().item()),
                "own_gate_mean": round(float(g_own[own_vis_5].mean().item()) if bool(own_vis_5.any()) else 0.0, 4),
            }
        return out
