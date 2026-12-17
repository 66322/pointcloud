"""FUSE-SPATIAL-01 & FUSE-QUAL-02: Protected Dual-Path 3D Spatial Residual Fusion (`F-Spatial` & `DS-QGate`).

Addresses the exact structural bottleneck identified in historical reviews and consistency audits:
- Preserves a 100% independent pure-point prediction path ``z_pt`` (zero-vision fast path under 0-cam!).
- Fixes Mix3D cross-frame visual pooling contamination by grouping 40 cm parent visual pooling and
  5 cm fine visual differences strictly by ``(orig_frame, parent_cell)``.
- Isolates invalid visual rows completely (valid-only slicing + per-row LayerNorm, eliminating F0 BN contamination).
- Provides four cleanly nested, single-variable comparable arms:
  1. ``arm_pointwise_mlp``: Matched-capacity pointwise control (zero 3D cross-point propagation).
  2. ``arm_spatial_strict_cone`` (``F-Spatial-Strict``): Adds genuine 3D spatial refinement at 40 cm
     and 5 cm on the parallel visual branch, strictly masked by ``m_own`` so outside-cone points
     are BITWISE identical to ``z_pt``.
  3. ``arm_spatial_controlled_prop`` (``F-Spatial-Prop``): Adds an independent zero-initialized
     blind-zone propagation gate ``g_prop`` restricted strictly to unobserved 5 cm children sharing
     an observed 40 cm same-frame parent cell.
  4. ``arm_dual_quality_amd`` (``DS-QGate``): Equips ``F-Spatial-Strict`` with observable 9-D
     dual-sided quality cues (camera sharpness/luminance/contrast + cross-modal JS divergence
     against a detached auxiliary visual head + LiDAR range/density/entropy) for calibrated
     degradation/drift/sparsity gating.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import MethodType
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LOCAL_GLOBAL = HERE.parents[1] / "point" / "local_global_encoder"
if str(LOCAL_GLOBAL) not in sys.path:
    sys.path.insert(0, str(LOCAL_GLOBAL))


def _load_local_global_model():
    name = "_fuse_spatial_local_global_model"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, LOCAL_GLOBAL / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e_model = _load_local_global_model()

from quality import (  # noqa: E402
    compute_cross_modal_js,
    extract_camera_quality_maps,
    normalized_entropy,
)

FUSION_ARMS = (
    "arm_pointwise_mlp",
    "arm_spatial_strict_cone",
    "arm_spatial_controlled_prop",
    "arm_dual_quality_amd",
)


def project_valid_rows_ln(module: nn.Module, values: torch.Tensor, valid: torch.Tensor, width: int) -> torch.Tensor:
    """Strictly project ONLY valid rows via LayerNorm+Linear; invalid rows remain exact 0."""
    out = torch.zeros((values.shape[0], width), device=values.device, dtype=torch.float32)
    idx = valid.nonzero(as_tuple=True)[0]
    if len(idx):
        out = out.index_copy(0, idx, module(values[idx]).float())
    elif values.shape[0] > 0:
        # Keepalive term with exact 0 value prevents DDP unused-parameter errors on 0-cam batches
        out = out + module(values[:1] * 0.0).float().sum() * 0.0
    return out


def frame_safe_parent_pool(
    visual: torch.Tensor,
    own_valid: torch.Tensor,
    cell40: torch.Tensor,
    orig_frame: torch.Tensor,
    num_cells40: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix3D frame-safe 40 cm visual max-pooling & per-point fine visual difference.

    Groups strictly by ``(orig_frame, cell40)`` so Mix3D frames NEVER mix camera features!
    Returns:
        pooled40_max:  ``(num_cells40, C)`` masked max visual feature per 40 cm cell
        observed40:    ``(num_cells40,)`` bool whether cell has >=1 valid child
        fine_diff:     ``(N, C)`` ``visual_i - mean_{(orig_frame, cell40)}`` on valid points (0 elsewhere)
        cell40_counts: ``(N,)`` number of points in each point's same-frame 40 cm parent group
    """
    n, c = visual.shape
    device = visual.device
    cell40 = cell40.long()
    orig_frame = orig_frame.long()

    # Composite key (orig_frame, cell40) for frame-safe mean difference & density
    comp_key = orig_frame * int(num_cells40) + cell40
    _, g_idx, g_total_cnt = torch.unique(comp_key, return_inverse=True, return_counts=True)
    num_g = int(g_total_cnt.numel())
    cell40_counts = g_total_cnt[g_idx]

    v_f = visual.float()
    own_f = own_valid.float()
    val_cnt = torch.zeros((num_g,), device=device, dtype=torch.float32).index_add_(0, g_idx, own_f)
    val_sum = torch.zeros((num_g, c), device=device, dtype=torch.float32).index_add_(
        0, g_idx, v_f * own_f[:, None]
    )
    val_mean = val_sum / val_cnt.clamp_min(1.0)[:, None]
    fine_diff = torch.where(own_valid[:, None], v_f - val_mean[g_idx], torch.zeros_like(v_f))

    # Masked max pooling to 40 cm cells (strictly ignoring invalid points & Mix3D cross-frame collisions)
    masked = v_f.masked_fill(~own_valid[:, None], float("-inf"))
    pooled_max = torch.full((num_cells40, c), float("-inf"), device=device, dtype=torch.float32)
    pooled_max.scatter_reduce_(0, cell40[:, None].expand_as(masked), masked, reduce="amax")
    obs_int = torch.zeros((num_cells40,), device=device, dtype=torch.int32)
    obs_int.scatter_reduce_(0, cell40, own_valid.to(torch.int32), reduce="amax")
    observed40 = obs_int.bool()

    # Check if any 40 cm cell received valid points from >=2 distinct Mix3D original frames -> isolate!
    inf_f = torch.full((num_cells40,), 10**9, device=device, dtype=torch.long)
    neg_f = torch.full((num_cells40,), -10**9, device=device, dtype=torch.long)
    if bool(own_valid.any()):
        inf_f.scatter_reduce_(0, cell40[own_valid], orig_frame[own_valid], reduce="amin")
        neg_f.scatter_reduce_(0, cell40[own_valid], orig_frame[own_valid], reduce="amax")
        mixed_frame_40 = observed40 & (inf_f != neg_f)
        if bool(mixed_frame_40.any()):
            observed40 = observed40 & (~mixed_frame_40)

    pooled_max = pooled_max.masked_fill(~observed40[:, None], 0.0)
    return pooled_max, observed40, fine_diff, cell40_counts


class Spatial3DResidualBlock(nn.Module):
    """Lightweight 3D spatial context block with matched-capacity pointwise (`spatial=False`) mode."""

    def __init__(self, channels: int, *, spatial: bool = True, backend: str = "torch", indice_key: str = "fsp"):
        super().__init__()
        self.channels = int(channels)
        self.spatial = bool(spatial)
        self.norm = nn.LayerNorm(channels)
        if self.spatial:
            self.mixer = e_model.build_submanifold(channels, backend, indice_key)
        else:
            # Matched-capacity pointwise fallback (zero cross-point spatial communication!)
            self.mixer = nn.Sequential(
                nn.Linear(channels, channels),
                nn.GELU(),
                nn.Linear(channels, channels),
            )
        self.out_proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat: torch.Tensor, grid_coord: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        h = self.norm(feat)
        if self.spatial:
            h = F.gelu(self.mixer(h, grid_coord, offset))
        else:
            h = F.gelu(self.mixer(h))
        return feat + self.out_proj(h)


class ProtectedSpatialFusionModule(nn.Module):
    """Protected Dual-Path 3D Spatial Residual Fusion (`F-Spatial` + `DS-QGate`)."""

    def __init__(
        self,
        pt_ch_40: int = 256,
        pt_ch_5: int = 64,
        image_channels: int = 1024,
        num_classes: int = 16,
        *,
        arm: str = "arm_spatial_strict_cone",
        width: int = 64,
        backend: str = "torch",
        views: int = 6,
    ):
        super().__init__()
        if arm not in FUSION_ARMS:
            raise ValueError(f"Unknown fusion arm {arm!r}; expected {FUSION_ARMS}")
        self.arm = arm
        self.width = int(width)
        self.num_classes = int(num_classes)
        self.views = int(views)
        self.is_spatial = arm != "arm_pointwise_mlp"
        self.allow_blind_prop = arm == "arm_spatial_controlled_prop"
        self.use_dual_quality = arm == "arm_dual_quality_amd"

        # 40 cm coarse semantic fusion branch (valid-only LN projection!)
        self.pt40_proj = nn.Sequential(nn.LayerNorm(pt_ch_40), nn.Linear(pt_ch_40, width))
        self.vis40_proj = nn.Sequential(nn.LayerNorm(image_channels), nn.Linear(image_channels, width))
        self.fuse40 = nn.Sequential(nn.Linear(width * 2, width), nn.LayerNorm(width), nn.GELU())
        self.block40 = Spatial3DResidualBlock(width, spatial=self.is_spatial, backend=backend, indice_key="fsp40")

        # 5 cm fine difference fusion branch (valid-only LN projection!)
        self.pt5_proj = nn.Sequential(nn.LayerNorm(pt_ch_5), nn.Linear(pt_ch_5, width))
        self.vis5_diff_proj = nn.Sequential(nn.LayerNorm(image_channels), nn.Linear(image_channels, width))
        self.fuse5 = nn.Sequential(nn.Linear(width * 3, width), nn.LayerNorm(width), nn.GELU())
        self.block5 = Spatial3DResidualBlock(width, spatial=self.is_spatial, backend=backend, indice_key="fsp5")

        # Zero-initialized primary visual correction delta
        self.delta_head = nn.Linear(width, num_classes)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        if self.use_dual_quality:
            # Independent detached visual auxiliary head for cross-modal JS divergence cue
            self.aux_vis_head = nn.Sequential(
                nn.LayerNorm(image_channels),
                nn.Linear(image_channels, width),
                nn.GELU(),
                nn.Linear(width, num_classes),
            )
            # 9-D dual-sided quality cues + width hidden features
            self.gate_mlp = nn.Sequential(
                nn.Linear(width + 9, width // 2),
                nn.GELU(),
                nn.Linear(width // 2, 1),
            )
            nn.init.zeros_(self.gate_mlp[-1].bias)
        else:
            self.aux_vis_head = None
            self.gate_mlp = nn.Linear(width + 2, 1)  # [hidden, pt_entropy, view_ratio]
            nn.init.zeros_(self.gate_mlp.bias)

        if self.allow_blind_prop:
            # Independent zero-init blind-zone propagation delta & gate for unobserved 5 cm children of observed 40 cm parents
            self.prop_delta = nn.Linear(width, num_classes)
            self.prop_gate = nn.Linear(width + 1, 1)
            nn.init.zeros_(self.prop_delta.weight)
            nn.init.zeros_(self.prop_delta.bias)
            nn.init.constant_(self.prop_gate.bias, -2.0)  # conservative opening
        else:
            self.prop_delta = None
            self.prop_gate = None

        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        pt_feat_40: torch.Tensor,
        grid_40: torch.Tensor,
        offset_40: torch.Tensor,
        pt_feat_5: torch.Tensor,
        grid_5: torch.Tensor,
        offset_5: torch.Tensor,
        coord_5: torch.Tensor,
        to40: torch.Tensor,
        orig_frame_5: torch.Tensor,
        point_logits: torch.Tensor,
        visual_5: Optional[torch.Tensor],
        own_valid: Optional[torch.Tensor],
        view_counts: Optional[torch.Tensor],
        *,
        cam_quality_5: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute protected fused logits ``z_pt + m_eff * g * delta`` with 0-cam zero-vision fast path."""
        # STRICT 0-CAM ZERO-VISION FAST PATH!
        if visual_5 is None or own_valid is None or not bool(own_valid.any()):
            # Still include zero-value keepalive in training mode for DDP safety
            zero_keep = point_logits.new_zeros(())
            if self.training:
                zero_keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), zero_keep)
            fused = point_logits + zero_keep
            self.last_diagnostics = {
                "valid_point_ratio": 0.0,
                "gate_mean_valid": 0.0,
                "outside_cone_changes": 0.0,
                "blind_prop_points": 0.0,
            }
            return {
                "seg_logits": fused,
                "point_logits": point_logits,
                "gate": point_logits.new_zeros((len(point_logits), 1)),
                "aux_vis_logits": None,
            }

        num_40 = int(pt_feat_40.shape[0])
        with torch.autocast(device_type=point_logits.device.type, enabled=False):
            pooled40_max, obs40, fine_diff, cnt40_per_pt = frame_safe_parent_pool(
                visual_5, own_valid, to40, orig_frame_5, num_40
            )
            # 1. Coarse 40 cm protected spatial branch
            p40 = self.pt40_proj(pt_feat_40.float())
            v40 = project_valid_rows_ln(self.vis40_proj, pooled40_max, obs40, self.width)
            h40 = self.fuse40(torch.cat((p40, v40), dim=-1))
            # Zero out completely unobserved 40 cm cells before/after if strict isolation
            h40 = self.block40(h40, grid_40, offset_40)

            # 2. Fine 5 cm spatial branch combining coarse 3D context + fine visual difference
            p5 = self.pt5_proj(pt_feat_5.float())
            v5_diff = project_valid_rows_ln(self.vis5_diff_proj, fine_diff, own_valid, self.width)
            h5 = self.fuse5(torch.cat((p5, h40[to40], v5_diff), dim=-1))
            h5 = self.block5(h5, grid_5, offset_5)

            delta = self.delta_head(h5)  # (N, C) zero-initialized
            pt_ent = normalized_entropy(point_logits.detach())
            v_ratio = (
                view_counts.float().clamp(0.0, float(self.views)) / float(self.views)
            ).unsqueeze(-1)

            aux_vis_logits = None
            js_mean = 0.0
            if self.use_dual_quality:
                # Auxiliary visual head sees ONLY valid visual vectors (never backprops into point backbone!)
                aux_vis_logits = torch.zeros_like(point_logits, dtype=torch.float32)
                idx_v = own_valid.nonzero(as_tuple=True)[0]
                if len(idx_v):
                    aux_vis_logits = aux_vis_logits.index_copy(0, idx_v, self.aux_vis_head(visual_5[idx_v].float()))
                js_div, vis_ent = compute_cross_modal_js(point_logits, aux_vis_logits)
                cam_q = (
                    cam_quality_5.float()
                    if cam_quality_5 is not None
                    else torch.zeros((len(point_logits), 3), device=point_logits.device)
                )
                log_r = (torch.log1p(coord_5.float().norm(dim=-1, keepdim=True)) / 4.0).detach()
                log_d = (torch.log1p(cnt40_per_pt.float().unsqueeze(-1)) / 5.0).detach()
                qual_9d = torch.cat((cam_q, js_div, vis_ent, v_ratio, log_r, log_d, pt_ent), dim=-1)
                gate = torch.sigmoid(self.gate_mlp(torch.cat((h5, qual_9d), dim=-1)))
                js_mean = float(js_div[own_valid].mean())
            else:
                gate = torch.sigmoid(self.gate_mlp(torch.cat((h5, pt_ent, v_ratio), dim=-1)))

            corr_own = delta * gate * own_valid.float().unsqueeze(-1)
            corr_total = corr_own
            blind_prop_pts = 0
            if self.allow_blind_prop:
                parent_obs_5 = obs40[to40]
                prop_mask = parent_obs_5 & (~own_valid)
                g_prop = torch.sigmoid(self.prop_gate(torch.cat((h5, pt_ent), dim=-1)))
                d_prop = self.prop_delta(h5)
                corr_total = corr_total + d_prop * g_prop * prop_mask.float().unsqueeze(-1)
                blind_prop_pts = int(prop_mask.sum())

            fused_logits = point_logits + corr_total.to(point_logits.dtype)

        with torch.no_grad():
            changed = fused_logits.detach().argmax(-1) != point_logits.detach().argmax(-1)
            outside_chg = int((changed & (~own_valid)).sum())
            if not self.allow_blind_prop and outside_chg > 0:
                raise RuntimeError(f"Strict cone protection violated: {outside_chg} outside-cone points changed!")
            self.last_diagnostics = {
                "valid_point_ratio": float(own_valid.float().mean()),
                "gate_mean_valid": float(gate[own_valid].detach().mean()),
                "js_div_mean_valid": js_mean,
                "inside_cone_changes": float((changed & own_valid).sum()),
                "outside_cone_changes": float(outside_chg),
                "blind_prop_points": float(blind_prop_pts),
            }

        return {
            "seg_logits": fused_logits,
            "point_logits": point_logits,
            "gate": gate.detach(),
            "aux_vis_logits": aux_vis_logits,
            "own_valid": own_valid.detach(),
        }
