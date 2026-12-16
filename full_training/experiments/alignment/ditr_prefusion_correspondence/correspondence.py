"""ALIGN-CORR-01 & ALIGN-CORR-02: Pre-Fusion Physical-Scale Regional Correspondence & Multi-View Aggregation.

Fills the §5.3 implementation gap noted in ``RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md``:
- Queries candidate image features using **pre-fusion 5 cm pure-point geometric features**
  (output of ``backbone.embedding + backbone.enc[0]`` BEFORE any visual feature enters the
  point decoder -> strictly zero circular dependency!).
- **Preserves ALL 4 stages of DITR decoder injection** (fixes historical EXP-L2 amputation).
- Uses 9 physical-scale anchors (horizontal +-3 + vertical +-1 patches + depth-inverse metric
  dilation for near-range lateral translation), strict out-of-bounds masking (no border clamping),
  3x3 LiDAR depth-buffer occlusion competition (distinguishing foreground occlusion from empty
  unknown support), center logit bias +3.0 (preventing dead-gate saddle), and an explicit 10th
  null-class rejection slot.
- ``MultiViewReliabilityAggregator`` replaces DITR's fixed last-valid-camera overwrite in the
  6.52% multi-camera overlap zone using reliability, image border margin, occlusion cue, and
  cross-view semantic cosine agreement.
"""
from __future__ import annotations

import math
from types import MethodType
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

CORR_MODES = (
    "regional_content_only",
    "regional_geom",
    "regional_geom_reject",
    "regional_geom_reject_multiview",
)

# 9 canonical patch offsets: center + horizontal +-1,+-2,+-3 + vertical +-1
BASE_OFFSETS = (
    (0.0, 0.0),
    (-1.0, 0.0),
    (1.0, 0.0),
    (-2.0, 0.0),
    (2.0, 0.0),
    (-3.0, 0.0),
    (3.0, 0.0),
    (0.0, -1.0),
    (0.0, 1.0),
)
# Inner offsets receive depth-inverse physical-metric dilation for near-range lateral shift
INNER_MASK = (0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)


@torch.no_grad()
def build_depth_support_buffer(
    depths: torch.Tensor,
    image_coord: torch.Tensor,
    image_mask: torch.Tensor,
    frame_ids: torch.Tensor,
    batch_size: int,
    grid_hw: Tuple[int, int],
    patch_size: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize per-(frame, view) 2D sparse LiDAR depth buffer purely on GPU/CPU tensors.

    Returns:
        z_cell_min: ``(B*V, 1, H, W)`` minimum depth per token (0 where empty)
        z_3x3_min:  ``(B*V, 1, H, W)`` minimum depth over 3x3 token neighborhood (0 where empty)
        cell_cnt:   ``(B*V, 1, H, W)`` number of valid projected points per token
    """
    n_pts, views = image_mask.shape
    h, w = int(grid_hw[0]), int(grid_hw[1])
    device = image_mask.device

    uv = image_coord.float() / float(patch_size)
    x = uv[..., 0].floor().long()
    y = uv[..., 1].floor().long()
    valid = (
        image_mask.bool()
        & torch.isfinite(uv).all(dim=-1)
        & torch.isfinite(depths)
        & (depths > 0.05)
        & (x >= 0) & (x < w)
        & (y >= 0) & (y < h)
    )

    cam_idx = torch.arange(views, device=device)[None, :].expand(n_pts, views)
    cell_idx = ((frame_ids[:, None] * views + cam_idx) * h + y.clamp(0, h - 1)) * w + x.clamp(0, w - 1)
    total = batch_size * views * h * w

    z_inf = torch.full((total,), float("inf"), device=device, dtype=torch.float32)
    cnt = torch.zeros((total,), device=device, dtype=torch.float32)
    if bool(valid.any()):
        z_inf.scatter_reduce_(0, cell_idx[valid], depths[valid].float(), reduce="amin")
        cnt.index_add_(0, cell_idx[valid], torch.ones_like(depths[valid], dtype=torch.float32))

    z_cell_raw = z_inf.reshape(batch_size * views, 1, h, w)
    # 3x3 min pooling via -max_pool2d(-z) (inf -> -inf ignored by max_pool2d)
    z_neg = torch.where(torch.isfinite(z_cell_raw), -z_cell_raw, torch.full_like(z_cell_raw, -1e9))
    z_3x3_neg = F.max_pool2d(z_neg, kernel_size=3, stride=1, padding=1)
    z_3x3_valid = z_3x3_neg > -1e8
    z_3x3_min = torch.where(z_3x3_valid, -z_3x3_neg, torch.zeros_like(z_3x3_neg))
    z_cell_min = torch.where(torch.isfinite(z_cell_raw), z_cell_raw, torch.zeros_like(z_cell_raw))
    cell_cnt = cnt.reshape(batch_size * views, 1, h, w)
    return z_cell_min, z_3x3_min, cell_cnt


class PreFusionRegionalMatcher(nn.Module):
    """ALIGN-CORR-01: Pre-fusion 5 cm pure-point query over 9 physical-scale visual candidates."""

    def __init__(
        self,
        point_channels: int = 32,
        image_channels: int = 1024,
        *,
        query_dim: int = 32,
        mode: str = "regional_geom_reject_multiview",
        center_bias: float = 3.0,
        null_init_bias: float = -3.0,
        nominal_focal_px: float = 530.0,
        metric_dilation_m: float = 0.25,
    ):
        super().__init__()
        if mode not in CORR_MODES:
            raise ValueError(f"Unknown correspondence mode {mode!r}; expected {CORR_MODES}")
        self.mode = mode
        self.point_channels = int(point_channels)
        self.image_channels = int(image_channels)
        self.query_dim = int(query_dim)
        self.center_bias = float(center_bias)
        self.nominal_focal_px = float(nominal_focal_px)
        self.metric_dilation_m = float(metric_dilation_m)
        self.use_geom = mode in ("regional_geom", "regional_geom_reject", "regional_geom_reject_multiview")
        self.use_reject = mode in ("regional_geom_reject", "regional_geom_reject_multiview")
        self.use_multiview = mode == "regional_geom_reject_multiview"

        self.register_buffer("base_offsets", torch.tensor(BASE_OFFSETS, dtype=torch.float32))
        self.register_buffer("inner_mask", torch.tensor(INNER_MASK, dtype=torch.float32))

        self.q_proj = nn.Sequential(nn.LayerNorm(point_channels), nn.Linear(point_channels, query_dim, bias=False))
        self.k_proj = nn.Sequential(nn.LayerNorm(image_channels), nn.Linear(image_channels, query_dim, bias=False))

        if self.use_geom:
            # 5 geometric cues: [du/3, dv, empty_flag, occ_depth_diff, log1p(cnt)]
            self.geom_mlp = nn.Sequential(
                nn.Linear(5, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.geom_mlp[-1].weight)
            nn.init.zeros_(self.geom_mlp[-1].bias)
            self.dist_penalty = nn.Parameter(torch.tensor(0.1))
        else:
            self.geom_mlp = None
            self.register_parameter("dist_penalty", None)

        if self.use_reject:
            # Input: [q_proj (32), max_content_score (1), center_occ_diff (1), center_empty (1)]
            self.null_mlp = nn.Sequential(
                nn.Linear(query_dim + 3, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.null_mlp[-1].weight)
            nn.init.constant_(self.null_mlp[-1].bias, float(null_init_bias))
        else:
            self.null_mlp = None

        if self.use_multiview:
            # ALIGN-CORR-02: [reliability r_v, border_margin, occ_depth_diff, cross_view_cos] -> weight logit
            self.view_scorer = nn.Sequential(
                nn.Linear(4, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.view_scorer[-1].weight)
            nn.init.zeros_(self.view_scorer[-1].bias)
        else:
            self.view_scorer = None

        self.last_diagnostics: Dict[str, float] = {}

    def _sample_candidates_in_view(
        self,
        fmap_bv: torch.Tensor,
        z3x3_bv: torch.Tensor,
        cnt_bv: torch.Tensor,
        uv_patch: torch.Tensor,
        z_pt: torch.Tensor,
        patch_size: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample visual features & depth buffer at 9 physical-scale candidates for one (frame, view).

        Args:
            fmap_bv: ``(1, C, H, W)``
            z3x3_bv: ``(1, 1, H, W)``
            cnt_bv:  ``(1, 1, H, W)``
            uv_patch: ``(M, 2)`` continuous coordinates in patch units ``(x_p, y_p)``
            z_pt:     ``(M,)`` point depth in meters
        """
        m = int(uv_patch.shape[0])
        _, _, h, w = fmap_bv.shape
        k = self.base_offsets.shape[0]

        # Depth-inverse physical-metric dilation on inner offsets
        if self.use_geom:
            dilation = 1.0 + (
                self.nominal_focal_px * self.metric_dilation_m / (float(patch_size) * z_pt.clamp_min(2.0))
            ).clamp(0.0, 1.0)
            scale = 1.0 + (dilation[:, None] - 1.0) * self.inner_mask[None, :]  # (M, K)
        else:
            scale = uv_patch.new_ones((m, k))

        offsets = self.base_offsets[None, :, :] * scale[:, :, None]  # (M, K, 2)
        cand_xy = uv_patch[:, None, :] + offsets  # (M, K, 2) in patch units [0, W) x [0, H)

        # Strict out-of-bounds mask (NEVER clamp border duplicates!)
        in_bounds = (
            (cand_xy[..., 0] >= 0.0) & (cand_xy[..., 0] < float(w))
            & (cand_xy[..., 1] >= 0.0) & (cand_xy[..., 1] < float(h))
        )
        # Always guarantee center candidate (k=0) is valid for already-valid points
        in_bounds[:, 0] = True

        # Convert patch units -> grid_sample [-1, 1] (align_corners=False)
        gx = ((cand_xy[..., 0].clamp(0.0, float(w) - 1e-3) + 0.5) / float(w)) * 2.0 - 1.0
        gy = ((cand_xy[..., 1].clamp(0.0, float(h) - 1e-3) + 0.5) / float(h)) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1).reshape(1, m, k, 2)

        vis = F.grid_sample(
            fmap_bv.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(0).permute(1, 2, 0)  # (M, K, C)

        z_nb = F.grid_sample(
            z3x3_bv.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
        ).reshape(m, k)
        c_nb = F.grid_sample(
            cnt_bv.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
        ).reshape(m, k)

        empty_flag = (c_nb < 0.5).float()
        rel_occ = (z_pt[:, None] - z_nb) / (0.30 + 0.01 * z_pt[:, None].clamp_min(0.5))
        occ_diff = torch.where(c_nb >= 0.5, rel_occ.clamp(-2.0, 4.0), torch.zeros_like(rel_occ))
        log_cnt = torch.log1p(c_nb.clamp_min(0.0))

        geom_feat = torch.stack(
            (offsets[..., 0] / 3.0, offsets[..., 1], empty_flag, occ_diff, log_cnt), dim=-1
        )  # (M, K, 5)
        return vis, geom_feat, offsets, in_bounds, occ_diff

    def forward(
        self,
        point_feat_5cm: torch.Tensor,
        maps: torch.Tensor,
        coord: torch.Tensor,
        image_coord: torch.Tensor,
        image_mask: torch.Tensor,
        offsets: torch.Tensor,
        patch_size: float,
        *,
        lab_depth: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run pre-fusion physical-scale regional matching + optional multi-view aggregation.

        Returns:
            matched_feat: ``(N, C_img)`` visual feature tensor ready for DITR 4-stage pooling/decoding.
            valid_any:    ``(N,)`` boolean mask of points with >= 1 valid camera.
            reliability:  ``(N,)`` soft reliability score in ``[0, 1]`` (0 where invalid).
        """
        b, v, c_img, h, w = maps.shape
        n_pts = int(point_feat_5cm.shape[0])
        device = point_feat_5cm.device
        dtype = maps.dtype

        sizes = torch.diff(offsets.long(), prepend=offsets.new_zeros(1, dtype=torch.long))
        frame_ids = torch.arange(b, device=device).repeat_interleave(sizes, output_size=n_pts)
        depths = lab_depth.float() if lab_depth is not None else coord.float().norm(dim=-1, keepdim=True).expand(n_pts, v)

        uv_patch = image_coord.float() / float(patch_size)
        valid_views = (
            image_mask.bool()
            & torch.isfinite(uv_patch).all(dim=-1)
            & torch.isfinite(depths)
            & (depths > 0.05)
            & (uv_patch[..., 0] >= 0.0) & (uv_patch[..., 0] < float(w))
            & (uv_patch[..., 1] >= 0.0) & (uv_patch[..., 1] < float(h))
        )

        _, z3x3_buf, cnt_buf = build_depth_support_buffer(
            depths, image_coord, valid_views, frame_ids, b, (h, w), patch_size
        )

        q_all = self.q_proj(point_feat_5cm.float())  # (N, Q)
        maps_bv = maps.reshape(b * v, c_img, h, w)

        per_view_feat = torch.zeros((n_pts, v, c_img), device=device, dtype=torch.float32)
        per_view_rel = torch.zeros((n_pts, v), device=device, dtype=torch.float32)
        per_view_occ0 = torch.zeros((n_pts, v), device=device, dtype=torch.float32)
        per_view_margin = torch.zeros((n_pts, v), device=device, dtype=torch.float32)

        center_weights_list = []
        offset_px_list = []
        null_prob_list = []
        occ_null_list = []
        clear_null_list = []
        ent_list = []

        # Process valid points per (frame, view) — fast vectorized GPU kernels, zero empty work
        for bi in range(b):
            f_mask = frame_ids == bi
            for vi in range(v):
                sel = f_mask & valid_views[:, vi]
                idx = sel.nonzero(as_tuple=True)[0]
                if len(idx) == 0:
                    continue
                bv = bi * v + vi
                uv_m = uv_patch[idx, vi]
                z_m = depths[idx, vi]
                vis_k, geom_k, off_k, in_b, occ_k = self._sample_candidates_in_view(
                    maps_bv[bv : bv + 1], z3x3_buf[bv : bv + 1], cnt_buf[bv : bv + 1],
                    uv_m, z_m, patch_size,
                )  # vis_k: (M, K, C_img)

                q_m = q_all[idx]  # (M, Q)
                k_m = self.k_proj(vis_k)  # (M, K, Q)
                content_s = (k_m * q_m[:, None, :]).sum(dim=-1) / math.sqrt(self.query_dim)  # (M, K)

                scores = content_s
                if self.geom_mlp is not None:
                    dist_k = off_k.norm(dim=-1)
                    geom_s = self.geom_mlp(geom_k).squeeze(-1) - F.softplus(self.dist_penalty) * dist_k
                    scores = scores + geom_s

                # Center bias +3.0 avoids dead-gate saddle while initializing center-dominant
                scores = scores.clone()
                scores[:, 0] = scores[:, 0] + self.center_bias
                scores = scores.masked_fill(~in_b, -1e4)

                if self.null_mlp is not None:
                    max_c = content_s.masked_fill(~in_b, -1e4).max(dim=-1, keepdim=True).values
                    null_in = torch.cat((q_m, max_c, occ_k[:, 0:1], geom_k[:, 0, 2:3]), dim=-1)
                    null_s = self.null_mlp(null_in)  # (M, 1)
                    joint_w = torch.softmax(torch.cat((scores, null_s), dim=-1), dim=-1)
                    cand_w = joint_w[:, :-1]
                    p_null = joint_w[:, -1]
                else:
                    cand_w = torch.softmax(scores, dim=-1)
                    p_null = torch.zeros((len(idx),), device=device, dtype=torch.float32)

                matched = (cand_w.unsqueeze(-1) * vis_k).sum(dim=1)  # (M, C_img)
                rel = 1.0 - p_null

                per_view_feat[idx, vi] = matched
                per_view_rel[idx, vi] = rel
                per_view_occ0[idx, vi] = occ_k[:, 0]
                mx = torch.minimum(uv_m[:, 0] / float(w), 1.0 - uv_m[:, 0] / float(w)).clamp(0.0, 0.5)
                my = torch.minimum(uv_m[:, 1] / float(h), 1.0 - uv_m[:, 1] / float(h)).clamp(0.0, 0.5)
                per_view_margin[idx, vi] = torch.minimum(mx, my)

                with torch.no_grad():
                    w_norm = cand_w / cand_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    center_weights_list.append(float(w_norm[:, 0].mean()))
                    mean_off = (w_norm.unsqueeze(-1) * off_k).sum(dim=1).norm(dim=-1) * float(patch_size)
                    offset_px_list.append(float(mean_off.mean()))
                    null_prob_list.append(float(p_null.mean()))
                    occ_m = occ_k[:, 0] > 1.0
                    if bool(occ_m.any()):
                        occ_null_list.append(float(p_null[occ_m].mean()))
                    if bool((~occ_m).any()):
                        clear_null_list.append(float(p_null[~occ_m].mean()))
                    ent = -(w_norm * w_norm.clamp_min(1e-8).log()).sum(dim=-1).mean() / math.log(9.0)
                    ent_list.append(float(ent))

        # Camera aggregation across views
        valid_any = valid_views.any(dim=-1)
        overlap_mask = valid_views.sum(dim=-1) >= 2
        if self.view_scorer is not None:
            # ALIGN-CORR-02: Reliability-weighted soft multi-view aggregation
            v_cnt = valid_views.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            mean_v = (per_view_feat * valid_views.float().unsqueeze(-1)).sum(dim=1) / v_cnt  # (N, C)
            cos_agree = F.cosine_similarity(per_view_feat, mean_v[:, None, :], dim=-1)
            cos_agree = torch.where(valid_views, cos_agree, torch.zeros_like(cos_agree))
            mv_in = torch.stack((per_view_rel, per_view_margin * 2.0, per_view_occ0, cos_agree), dim=-1)  # (N, V, 4)
            v_logits = self.view_scorer(mv_in).squeeze(-1) + torch.log(per_view_rel.clamp_min(1e-4))
            v_logits = v_logits.masked_fill(~valid_views, -1e4)
            v_weights = torch.softmax(v_logits, dim=-1) * valid_views.float()
            v_weights = v_weights / v_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            matched_feat = (v_weights.unsqueeze(-1) * per_view_feat).sum(dim=1)
            reliability = (v_weights * per_view_rel).sum(dim=-1)
            with torch.no_grad():
                ov_ent = 0.0
                if bool(overlap_mask.any()):
                    ov_w = v_weights[overlap_mask]
                    ov_ent = float(-(ov_w * ov_w.clamp_min(1e-8).log()).sum(dim=-1).mean())
        else:
            # Exact DITR last-valid-camera overwrite semantics for controlled single-variable ablation
            matched_feat = torch.zeros((n_pts, c_img), device=device, dtype=torch.float32)
            reliability = torch.zeros((n_pts,), device=device, dtype=torch.float32)
            for vi in range(v):
                m_v = valid_views[:, vi]
                if bool(m_v.any()):
                    matched_feat[m_v] = per_view_feat[m_v, vi]
                    reliability[m_v] = per_view_rel[m_v, vi]
            ov_ent = 0.0

        self.last_diagnostics = {
            "center_weight_mean": sum(center_weights_list) / max(len(center_weights_list), 1),
            "mean_shift_px": sum(offset_px_list) / max(len(offset_px_list), 1),
            "null_rejection_rate": sum(null_prob_list) / max(len(null_prob_list), 1),
            "occluded_null_rate": sum(occ_null_list) / max(len(occ_null_list), 1) if occ_null_list else 0.0,
            "clear_null_rate": sum(clear_null_list) / max(len(clear_null_list), 1) if clear_null_list else 0.0,
            "candidate_norm_entropy": sum(ent_list) / max(len(ent_list), 1),
            "overlap_point_ratio": float(overlap_mask.float().mean()),
            "overlap_view_entropy": ov_ent,
        }
        return matched_feat.to(dtype), valid_any, reliability


def install_ditr_prefusion_correspondence(
    model: nn.Module,
    api,
    *,
    mode: str = "regional_geom_reject_multiview",
    query_dim: int = 32,
) -> PreFusionRegionalMatcher:
    """Install ALIGN-CORR-01/02 into real DITR preserving ALL 4 decoder injection stages.

    Runs ``backbone.embedding + backbone.enc[0]`` (5 cm pure point features, zero vision!)
    to produce the semantic Query, executes ``PreFusionRegionalMatcher``, attaches the
    matched ``image_feat`` to ``point`` before ``enc[1..4]`` pooling, and then executes the
    intact 4-stage DITR decoder ``dec[0..3]``.
    """
    backbone = model.backbone
    img_ch = int(backbone.img_enc.output_channels)
    # Infer stage-0 output channels from embedding or enc[0]
    pt_ch = int(getattr(backbone, "enc_channels", (32,))[0])
    matcher = PreFusionRegionalMatcher(
        point_channels=pt_ch, image_channels=img_ch, query_dim=query_dim, mode=mode
    )
    model.add_module("lab_prefusion_correspondence", matcher)

    def forward_backbone(self, data_dict):
        point = api.Point(data_dict)
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()
        point = self.embedding(point)
        # Stage 0 (5 cm): PURE point geometry — sees ZERO image features!
        point = self.enc[0](point)

        # Pre-fusion physical-scale correspondence + optional multi-view aggregation
        maps, _, patch_size = api.get_image_feat(self.img_enc, data_dict)
        offsets = data_dict.get("unmix3d_offset", data_dict["offset"]).long()
        matched_feat, valid_any, reliability = model.lab_prefusion_correspondence(
            point["feat"], maps, data_dict["coord"], data_dict["image_coord"],
            data_dict["image_mask"], offsets, patch_size, lab_depth=data_dict.get("lab_depth"),
        )
        point["image_feat"] = matched_feat
        point["lab_image_valid"] = valid_any
        point["lab_corr_reliability"] = reliability

        # Continue ALL remaining encoder pooling stages (enc[1..4]) and FULL 4-stage decoder!
        for stage in self.enc[1:]:
            point = stage(point)
        point = self.dec(point)
        return point

    backbone.forward = MethodType(forward_backbone, backbone)
    return matcher
