"""ALIGN-CORR-01 & ALIGN-CORR-02: Pre-Fusion Physical-Scale Regional Correspondence & Multi-View Aggregation.

Fills the §5.3 implementation gap noted in ``RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md``:
- Queries candidate image features using **pre-fusion 5 cm pure-point geometric features**
  (output of ``backbone.embedding + enc0`` BEFORE any visual feature enters the point decoder
  -> strictly zero circular dependency!).
- **Preserves ALL 4 stages of DITR decoder injection** AND wires **masked pooling + valid-row
  injection** via ``lab_image_valid`` across ``enc[1..4]`` and ``dec[0..3]`` (matching design doc §2.2).
- **Memory-safe multi-view buffer (~15x VRAM reduction)**: Single-view points (~93.5%) never
  materialize a 6-camera tensor; only the ~6.5% multi-camera overlap subset materializes
  ``(N_overlap, V, C)`` for ``MultiViewReliabilityAggregator``.
- Uses 9 physical-scale anchors (horizontal +-3 + vertical +-1 patches + depth-inverse metric
  dilation for near-range lateral translation), strict out-of-bounds masking (no border clamping),
  3x3 LiDAR depth-buffer occlusion competition, center logit bias +3.0, and explicit 10th
  null-class rejection slot.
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
INNER_MASK = (0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
_BATCH_NORMS = (nn.BatchNorm1d, nn.SyncBatchNorm)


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
    """Rasterize per-(frame, view) 2D sparse LiDAR depth buffer purely on GPU/CPU tensors."""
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
    z_neg = torch.where(torch.isfinite(z_cell_raw), -z_cell_raw, torch.full_like(z_cell_raw, -1e9))
    z_3x3_neg = F.max_pool2d(z_neg, kernel_size=3, stride=1, padding=1)
    z_3x3_valid = z_3x3_neg > -1e8
    z_3x3_min = torch.where(z_3x3_valid, -z_3x3_neg, torch.zeros_like(z_3x3_neg))
    z_cell_min = torch.where(torch.isfinite(z_cell_raw), z_cell_raw, torch.zeros_like(z_cell_raw))
    cell_cnt = cnt.reshape(batch_size * views, 1, h, w)
    return z_cell_min, z_3x3_min, cell_cnt


class PreFusionRegionalMatcher(nn.Module):
    """ALIGN-CORR-01 & ALIGN-CORR-02: Pre-fusion 5 cm pure-point query over 9 physical-scale candidates."""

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
            self.geom_mlp = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.geom_mlp[-1].weight)
            nn.init.zeros_(self.geom_mlp[-1].bias)
            self.dist_penalty = nn.Parameter(torch.tensor(0.1))
        else:
            self.geom_mlp = None
            self.register_parameter("dist_penalty", None)

        if self.use_reject:
            self.null_mlp = nn.Sequential(nn.Linear(query_dim + 3, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.null_mlp[-1].weight)
            nn.init.constant_(self.null_mlp[-1].bias, float(null_init_bias))
        else:
            self.null_mlp = None

        if self.use_multiview:
            self.view_scorer = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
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
        m = int(uv_patch.shape[0])
        _, _, h, w = fmap_bv.shape
        k = self.base_offsets.shape[0]

        if self.use_geom:
            dilation = 1.0 + (
                self.nominal_focal_px * self.metric_dilation_m / (float(patch_size) * z_pt.clamp_min(2.0))
            ).clamp(0.0, 1.0)
            scale = 1.0 + (dilation[:, None] - 1.0) * self.inner_mask[None, :]
        else:
            scale = uv_patch.new_ones((m, k))

        offsets = self.base_offsets[None, :, :] * scale[:, :, None]
        cand_xy = uv_patch[:, None, :] + offsets

        in_bounds = (
            (cand_xy[..., 0] >= 0.0) & (cand_xy[..., 0] < float(w))
            & (cand_xy[..., 1] >= 0.0) & (cand_xy[..., 1] < float(h))
        )
        in_bounds[:, 0] = True

        gx = ((cand_xy[..., 0].clamp(0.0, float(w) - 1e-3) + 0.5) / float(w)) * 2.0 - 1.0
        gy = ((cand_xy[..., 1].clamp(0.0, float(h) - 1e-3) + 0.5) / float(h)) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1).reshape(1, m, k, 2)

        vis = F.grid_sample(
            fmap_bv.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(0).permute(1, 2, 0)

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
        )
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
        """Run memory-safe pre-fusion physical-scale regional matching + overlap multi-view aggregation."""
        b, v, c_img, h, w = maps.shape
        n_pts = int(point_feat_5cm.shape[0])
        device = point_feat_5cm.device
        dtype = maps.dtype

        sizes = torch.diff(offsets.long(), prepend=offsets.new_zeros(1, dtype=torch.long))
        frame_ids = torch.arange(b, device=device).repeat_interleave(sizes, output_size=n_pts)
        depths = (
            lab_depth.float()
            if lab_depth is not None
            else coord.float().norm(dim=-1, keepdim=True).expand(n_pts, v)
        )

        uv_patch = image_coord.float() / float(patch_size)
        valid_views = (
            image_mask.bool()
            & torch.isfinite(uv_patch).all(dim=-1)
            & torch.isfinite(depths)
            & (depths > 0.05)
            & (uv_patch[..., 0] >= 0.0) & (uv_patch[..., 0] < float(w))
            & (uv_patch[..., 1] >= 0.0) & (uv_patch[..., 1] < float(h))
        )
        valid_any = valid_views.any(dim=-1)
        overlap_mask = valid_views.sum(dim=-1) >= 2

        if not bool(valid_any.any()):
            keepalive = point_feat_5cm.new_zeros(())
            if self.training:
                keepalive = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), keepalive)
            zero_feat = torch.zeros((n_pts, c_img), device=device, dtype=dtype) + keepalive.to(dtype)
            zero_rel = torch.zeros((n_pts,), device=device, dtype=torch.float32)
            self.last_diagnostics = {
                "center_weight_mean": 0.0, "mean_shift_px": 0.0, "null_rejection_rate": 0.0,
                "occluded_null_rate": 0.0, "clear_null_rate": 0.0, "candidate_norm_entropy": 0.0,
                "overlap_point_ratio": 0.0, "overlap_view_entropy": 0.0,
            }
            return zero_feat, valid_any, zero_rel

        _, z3x3_buf, cnt_buf = build_depth_support_buffer(
            depths, image_coord, valid_views, frame_ids, b, (h, w), patch_size
        )

        q_all = self.q_proj(point_feat_5cm.float())
        maps_bv = maps.reshape(b * v, c_img, h, w)

        # Compact overlap indexing (~6.52% of points): avoids 8.85 GB (N, V, 1024) allocation!
        overlap_idx = overlap_mask.nonzero(as_tuple=True)[0]
        n_ov = int(overlap_idx.numel())
        pt_to_ov = torch.full((n_pts,), -1, device=device, dtype=torch.long)
        if n_ov > 0:
            pt_to_ov[overlap_idx] = torch.arange(n_ov, device=device, dtype=torch.long)

        matched_feat = torch.zeros((n_pts, c_img), device=device, dtype=torch.float32)
        reliability = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        if self.view_scorer is not None and n_ov > 0:
            ov_feat_views = [torch.zeros((n_ov, c_img), device=device, dtype=torch.float32) for _ in range(v)]
            ov_rel_views = [torch.zeros((n_ov,), device=device, dtype=torch.float32) for _ in range(v)]
            ov_occ_views = [torch.zeros((n_ov,), device=device, dtype=torch.float32) for _ in range(v)]
            ov_mar_views = [torch.zeros((n_ov,), device=device, dtype=torch.float32) for _ in range(v)]
        else:
            ov_feat_views = ov_rel_views = ov_occ_views = ov_mar_views = None

        center_weights_list, offset_px_list, null_prob_list = [], [], []
        occ_null_list, clear_null_list, ent_list = [], [], []

        for vi in range(v):
            for bi in range(b):
                sel = (frame_ids == bi) & valid_views[:, vi]
                idx = sel.nonzero(as_tuple=True)[0]
                if len(idx) == 0:
                    continue
                bv = bi * v + vi
                uv_m = uv_patch[idx, vi]
                z_m = depths[idx, vi]
                vis_k, geom_k, off_k, in_b, occ_k = self._sample_candidates_in_view(
                    maps_bv[bv : bv + 1], z3x3_buf[bv : bv + 1], cnt_buf[bv : bv + 1],
                    uv_m, z_m, patch_size,
                )

                q_m = q_all[idx]
                k_m = self.k_proj(vis_k)
                content_s = (k_m * q_m[:, None, :]).sum(dim=-1) / math.sqrt(self.query_dim)

                scores = content_s
                if self.geom_mlp is not None:
                    dist_k = off_k.norm(dim=-1)
                    geom_s = self.geom_mlp(geom_k).squeeze(-1) - F.softplus(self.dist_penalty) * dist_k
                    scores = scores + geom_s

                scores = scores.clone()
                scores[:, 0] = scores[:, 0] + self.center_bias
                scores = scores.masked_fill(~in_b, -1e4)

                if self.null_mlp is not None:
                    max_c = content_s.masked_fill(~in_b, -1e4).max(dim=-1, keepdim=True).values
                    null_in = torch.cat((q_m, max_c, occ_k[:, 0:1], geom_k[:, 0, 2:3]), dim=-1)
                    null_s = self.null_mlp(null_in)
                    joint_w = torch.softmax(torch.cat((scores, null_s), dim=-1), dim=-1)
                    cand_w = joint_w[:, :-1]
                    p_null = joint_w[:, -1]
                else:
                    cand_w = torch.softmax(scores, dim=-1)
                    p_null = torch.zeros((len(idx),), device=device, dtype=torch.float32)

                matched = (cand_w.unsqueeze(-1) * vis_k).sum(dim=1)
                rel = 1.0 - p_null

                # Out-of-place scatter (safe for autograd & preserves last-valid order in non-multiview mode)
                if self.view_scorer is not None and n_ov > 0:
                    ov_pos = pt_to_ov[idx]
                    is_ov = ov_pos >= 0
                    non_ov = ~is_ov
                    if bool(non_ov.any()):
                        matched_feat = matched_feat.index_copy(0, idx[non_ov], matched[non_ov])
                        reliability = reliability.index_copy(0, idx[non_ov], rel[non_ov])
                    if bool(is_ov.any()):
                        ov_rows = ov_pos[is_ov]
                        ov_feat_views[vi] = ov_feat_views[vi].index_copy(0, ov_rows, matched[is_ov])
                        ov_rel_views[vi] = ov_rel_views[vi].index_copy(0, ov_rows, rel[is_ov])
                        ov_occ_views[vi] = ov_occ_views[vi].index_copy(0, ov_rows, occ_k[is_ov, 0])
                        uv_ov = uv_m[is_ov]
                        mx = torch.minimum(uv_ov[:, 0] / float(w), 1.0 - uv_ov[:, 0] / float(w)).clamp(0.0, 0.5)
                        my = torch.minimum(uv_ov[:, 1] / float(h), 1.0 - uv_ov[:, 1] / float(h)).clamp(0.0, 0.5)
                        ov_mar_views[vi] = ov_mar_views[vi].index_copy(0, ov_rows, torch.minimum(mx, my))
                else:
                    matched_feat = matched_feat.index_copy(0, idx, matched)
                    reliability = reliability.index_copy(0, idx, rel)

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

        ov_ent = 0.0
        if self.view_scorer is not None:
            if n_ov > 0:
                ov_valid = valid_views[overlap_idx]  # (N_ov, V)
                ov_feat = torch.stack(ov_feat_views, dim=1)  # (N_ov, V, C)
                ov_rel = torch.stack(ov_rel_views, dim=1)    # (N_ov, V)
                ov_occ = torch.stack(ov_occ_views, dim=1)
                ov_mar = torch.stack(ov_mar_views, dim=1)

                v_cnt = ov_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_v = (ov_feat * ov_valid.float().unsqueeze(-1)).sum(dim=1) / v_cnt
                cos_agree = F.cosine_similarity(ov_feat, mean_v[:, None, :], dim=-1)
                cos_agree = torch.where(ov_valid, cos_agree, torch.zeros_like(cos_agree))
                mv_in = torch.stack((ov_rel, ov_mar * 2.0, ov_occ, cos_agree), dim=-1)
                v_logits = self.view_scorer(mv_in).squeeze(-1) + torch.log(ov_rel.clamp_min(1e-4))
                v_logits = v_logits.masked_fill(~ov_valid, -1e4)
                v_weights = torch.softmax(v_logits, dim=-1) * ov_valid.float()
                v_weights = v_weights / v_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

                ov_agg_feat = (v_weights.unsqueeze(-1) * ov_feat).sum(dim=1)
                ov_agg_rel = (v_weights * ov_rel).sum(dim=-1)
                matched_feat = matched_feat.index_copy(0, overlap_idx, ov_agg_feat)
                reliability = reliability.index_copy(0, overlap_idx, ov_agg_rel)
                with torch.no_grad():
                    ov_ent = float(-(v_weights * v_weights.clamp_min(1e-8).log()).sum(dim=-1).mean())
            elif self.training:
                # DDP keepalive when batch has 0 overlap points (e.g. only_front)
                ka = sum((p.reshape(-1)[0] * 0.0 for p in self.view_scorer.parameters()), matched_feat.new_zeros(()))
                matched_feat = matched_feat + ka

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


def _infer_stage0_channels(backbone: nn.Module) -> int:
    """Dynamically determine stage-0 output channels without guessing hardcoded 32."""
    enc_ch = getattr(backbone, "enc_channels", None)
    if enc_ch is not None and len(enc_ch) > 0:
        return int(enc_ch[0])
    emb = getattr(backbone, "embedding", None)
    if isinstance(emb, nn.Module):
        for mod in reversed(list(emb.modules())):
            if isinstance(mod, (nn.BatchNorm1d, nn.LayerNorm)):
                return int(mod.num_features if isinstance(mod, nn.BatchNorm1d) else mod.normalized_shape[0])
            if isinstance(mod, nn.Linear):
                return int(mod.out_features)
    for mod in list(backbone.enc)[0].modules():
        if isinstance(mod, nn.LayerNorm):
            return int(mod.normalized_shape[0])
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    raise RuntimeError("Cannot infer stage-0 point channel width from DITR backbone")


def _masked_pool_forward(self, point):
    """Masked max-pooling for ``image_feat`` using ``lab_image_valid`` (empty clusters -> 0)."""
    if "image_feat" not in point or "lab_image_valid" not in point:
        return self.lab_corr_orig_forward(point)
    valid = point["lab_image_valid"]
    saved = point["image_feat"]
    point.pop("image_feat")
    try:
        result = self.lab_corr_orig_forward(point)
    finally:
        point["image_feat"] = saved
    if "pooling_parent" in result:
        result["pooling_parent"]["image_feat"] = saved
    inverse = result["pooling_inverse"].long()
    size = int(result["feat"].shape[0])
    observed = torch.zeros(size, dtype=torch.int32, device=valid.device)
    observed.scatter_reduce_(0, inverse, valid.to(torch.int32), reduce="amax", include_self=True)
    observed = observed.bool()
    vals = saved.masked_fill(~valid[:, None], float("-inf"))
    pooled = saved.new_full((size, saved.shape[1]), float("-inf"))
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(vals), vals, reduce="amax")
    result["lab_image_valid"] = observed
    result["image_feat"] = pooled.masked_fill(~observed[:, None], 0.0)
    return result


def _project_valid_rows(layer, rows: torch.Tensor) -> torch.Tensor:
    mod = layer.proj_image_feat
    sub_layers = list(mod) if isinstance(mod, nn.Sequential) else [mod]
    if rows.shape[0] == 1 and layer.training and any(isinstance(item, _BATCH_NORMS) for item in sub_layers):
        val = rows
        for item in sub_layers:
            if isinstance(item, _BATCH_NORMS):
                val = F.batch_norm(val, item.running_mean, item.running_var,
                                   item.weight, item.bias, False, 0.0, item.eps)
            else:
                val = item(val)
        return val
    return mod(rows)


def _valid_rows_unpool_forward(self, point):
    """Valid-row-only image projection across all 4 DITR decoder stages (invalid rows -> 0)."""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent["feat"] + point["feat"][inverse]
    valid = parent.get("lab_image_valid")
    if valid is None:
        image_res = self.proj_image_feat(parent["image_feat"])
    else:
        rows = parent["image_feat"][valid]
        image_res = torch.zeros_like(base)
        if rows.shape[0] > 0:
            image_res = image_res.index_copy(
                0, valid.nonzero(as_tuple=True)[0], _project_valid_rows(self, rows).to(base.dtype)
            )
        elif self.training:
            ka = sum((p.reshape(-1)[0] * 0.0 for p in self.proj_image_feat.parameters()), base.new_zeros(()))
            image_res = image_res + ka
    parent["feat"] = base + image_res
    if getattr(self, "traceable", False):
        parent["unpooling_parent"] = point
    return parent


def install_ditr_prefusion_correspondence(
    model: nn.Module,
    api,
    *,
    mode: str = "regional_geom_reject_multiview",
    query_dim: int = 32,
    center_bias: float = 3.0,
    null_init_bias: float = -3.0,
    nominal_focal_px: float = 530.0,
    metric_dilation_m: float = 0.25,
    masked_pooling_and_valid_rows: bool = True,
) -> PreFusionRegionalMatcher:
    """Install ALIGN-CORR-01/02 into real DITR preserving ALL 4 decoder injection stages.

    - Iterates ``for idx, stage in enumerate(self.enc):`` (PointSequential-safe, no slicing!).
    - Runs ``embedding + enc0`` pure-point geometry, executes ``PreFusionRegionalMatcher``,
      attaches ``image_feat`` + ``lab_image_valid`` + ``lab_corr_reliability``, then executes
      ``enc1..enc4`` (with masked pooling!) and all 4 ``dec`` stages (with valid-row projection!).
    """
    if getattr(model, "lab_prefusion_correspondence", None) is not None:
        raise RuntimeError("install_ditr_prefusion_correspondence already installed on this model")
    backbone = model.backbone
    img_ch = int(backbone.img_enc.output_channels)
    pt_ch = _infer_stage0_channels(backbone)
    matcher = PreFusionRegionalMatcher(
        point_channels=pt_ch,
        image_channels=img_ch,
        query_dim=int(query_dim),
        mode=mode,
        center_bias=float(center_bias),
        null_init_bias=float(null_init_bias),
        nominal_focal_px=float(nominal_focal_px),
        metric_dilation_m=float(metric_dilation_m),
    )
    model.add_module("lab_prefusion_correspondence", matcher)

    if masked_pooling_and_valid_rows:
        pool_cls = getattr(api, "SerializedPooling", None)
        unpool_cls = getattr(api, "SerializedUnpooling", None)
        for layer in backbone.modules():
            if pool_cls is not None and isinstance(layer, pool_cls):
                layer.lab_corr_orig_forward = layer.forward
                layer.forward = MethodType(_masked_pool_forward, layer)
            elif unpool_cls is not None and isinstance(layer, unpool_cls) and hasattr(layer, "proj_image_feat"):
                layer.lab_corr_orig_forward = layer.forward
                layer.forward = MethodType(_valid_rows_unpool_forward, layer)

    def forward_backbone(self, data_dict):
        point = api.Point(data_dict)
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()
        point = self.embedding(point)

        maps = patch_size = None
        for idx, stage in enumerate(self.enc):
            point = stage(point)
            if idx == 0:
                # Stage 0 (5 cm): PURE point geometry — sees ZERO image features!
                maps, _, patch_size = api.get_image_feat(self.img_enc, data_dict)
                offsets = data_dict.get("unmix3d_offset", data_dict["offset"]).long()
                matched_feat, valid_any, reliability = model.lab_prefusion_correspondence(
                    point["feat"], maps, data_dict["coord"], data_dict["image_coord"],
                    data_dict["image_mask"], offsets, patch_size,
                    lab_depth=data_dict.get("lab_depth"),
                )
                point["image_feat"] = matched_feat
                point["lab_image_valid"] = valid_any
                point["lab_corr_reliability"] = reliability

        if hasattr(self.dec, "__iter__"):
            for stage in self.dec:
                point = stage(point)
        else:
            point = self.dec(point)
        return point

    backbone.forward = MethodType(forward_backbone, backbone)
    return matcher
