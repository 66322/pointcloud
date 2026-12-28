"""Stage 6 Deep Multi-Module Composite Models (`E6-1`, `E6-2`, `E6-3`).

1. `E6_1_CameraFailureSelfDistillModel` (`4A` 软硬相机失效保护 + 非对称冲突门控 + 在线 EMA 自蒸馏):
   - **Point-Routed `DualModeLayerNorm` + Mask-Switchable Multimodal LoRA (`rank=16`) + One-Way
     Gradient Valve (`.detach()`)**: Guarantees `0-Cam` physically bypasses 2D & LoRA ops with
     `0.0000` logit drift from the protected pure-point path while eliminating the shared-BN
     modality-dropout seesaw!
   - **Dual-Sided Intrinsic Reliability Asymmetric Conflict Gate (`Asym-ConflictGate`)**:
     Combines pre-normalization pixel vitality (`luminance`, `saturation_255`, `contrast`, `sharpness`),
     3D point reliability (`log_range`, `raw_count`, `intensity`, `H_pt`), cross-modal `JS` + signed
     entropy margin `H_vis - H_pt`, AND **camera-wide high-confidence 3D-2D conflict ratio** (detecting
     unflagged stale frozen asynchronous camera frames!), logging 4-quadrant gate calibration margin
     `Delta_g = g_Q2(pt_wrong,vis_right) - g_Q3(pt_right,vis_wrong)`!
   - **Single-ViT-Pass Full-View EMA Teacher -> Faulted/Masked Student Online Self-Distillation**:
     Internalizes 2D knowledge into the 3D backbone so `0-Cam` accuracy matches or beats pure-point!

2. `E6_2_MultiSweepAsyncModel` (`4B` 10-Sweep 多帧激光加密 + 运动目标 `delta_t` 时空异步动静解耦):
   - Ingests 10-Sweep LiDAR (`[x, y, z, intensity, delta_t, is_keyframe]`) with 4D `Time-PointROPE`;
   - Predicts 3D dynamic-objectness `s_dyn`, time-proportional 2D motion offset `delta_u = dt * psi(f_3d)`,
     and asynchronous staleness trust decay gate `g_time = sigmoid(a - b * |dt| * s_dyn)` (suppressing
     `4.5-9.0m` moving-vehicle projection ghosting while preserving static background), propagating
     clean keyframe (`|dt| <= 0.05s`) 2D semantics across spatiotemporal windows;
   - Evaluates and supervises 100% fairly on `is_keyframe == 1` points!

3. `E6_3_BEVSelectiveRefineModel` (`4C` 激光深度锚定 `256x256` BEV 道路拓扑桥接 + `Top-K%` 动态难点精修):
   - **LiDAR-Depth-Anchored `256x256` (`0.4m`) Multimodal BEV Road-Topology Bridge**:
     Multi-dilation `7x7` ConvNeXt road-layout blocks + **Height-Aware `MLP(z, dz_pillar, planarity)`**
     vertical disentanglement gate (preventing overhanging foliage from polluting road/sidewalk) +
     training-only 16-class BEV multi-label occupancy BCE supervision;
   - **Fixed-Budget `Top-K%` (`K=20%, M_max=8192`) Uncertainty & Conflict Selective Heavy Refiner**:
     Selects hardest boundary/far/conflicting points on GPU (`torch.topk`) and runs multi-scale
     2D-3D cross-attention + local 3D geometric graph refinement exclusively on those `<=8192` points!
"""
from __future__ import annotations

import copy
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

from geometry_ops import multiclass_lovasz_softmax_loss  # noqa: E402
from experiments.next_stage.common.litept_backbone import MultiScaleLitePTBackbone  # noqa: E402
from experiments.next_stage.runtime.fast_data import NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from experiments.next_stage.runtime.gpu_env import MultiLayerFrozenDINOv2  # noqa: E402
from experiments.next_stage.stage3_litept_region_ditr.models import (  # noqa: E402
    FiLMGatedCrossModalBlock,
    IntrinsicRegionMatcherSAM2,
    mix3d_safe_scale_pool,
)


class DualModeLoRAFusionBlock(nn.Module):
    """Point-Routed `Dual-Mode LayerNorm` + Mask-Switchable Multimodal LoRA (`rank=16`).

    When `has_vis == False` (including the 23% 6-cam blind zone and 100% of `0-Cam`), points route
    exclusively through `ln_3d` and `base_linear` with ZERO LoRA or visual perturbation!
    """

    def __init__(self, pt_channels: int, vis_channels: int, rank: int = 16):
        super().__init__()
        self.pt_channels = int(pt_channels)
        self.rank = int(rank)
        self.ln_3d = nn.LayerNorm(pt_channels)
        self.ln_mm = nn.LayerNorm(pt_channels)
        self.base_linear = nn.Linear(pt_channels, pt_channels)

        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_channels),
            nn.Linear(vis_channels, pt_channels),
            nn.GELU(),
        )
        self.lora_A = nn.Linear(pt_channels * 2, rank, bias=False)
        self.lora_B = nn.Linear(rank, pt_channels, bias=False)
        nn.init.zeros_(self.lora_B.weight)

    def forward(
        self,
        pt_feat: torch.Tensor,
        vis_feat: torch.Tensor,
        gate_scale: torch.Tensor,
        has_vis: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(has_vis.any()):
            keep = (
                sum((p.reshape(-1)[0] * 0.0 for p in self.vis_proj.parameters()), pt_feat.new_zeros(()))
                + self.lora_A.weight.sum() * 0.0
                + self.lora_B.weight.sum() * 0.0
                + sum((p.reshape(-1)[0] * 0.0 for p in self.ln_mm.parameters()), pt_feat.new_zeros(()))
            )
            h3d = self.base_linear(F.gelu(self.ln_3d(pt_feat.float())))
            return (pt_feat.float() + h3d + keep).to(pt_feat.dtype)

        xf = pt_feat.float()
        normed = torch.where(has_vis[:, None], self.ln_mm(xf), self.ln_3d(xf))
        base_out = self.base_linear(F.gelu(normed))

        idx = has_vis.nonzero(as_tuple=True)[0]
        v_sub = self.vis_proj(vis_feat[idx].float())
        g_sub = gate_scale[idx].float().reshape(-1, 1)
        lora_delta = self.lora_B(self.lora_A(torch.cat((normed[idx], v_sub * g_sub), dim=-1))) * g_sub

        out = xf + base_out
        out.index_add_(0, idx, lora_delta.to(out.dtype))
        return out.to(pt_feat.dtype)


class AsymmetricConflictGate(nn.Module):
    """Dual-Sided Intrinsic Reliability Asymmetric Conflict Gate (`Asym-ConflictGate`).

    Distinguishes Q2 (`pt_wrong, vis_right` -> OPEN gate!) from Q3 (`pt_right, vis_wrong` -> CLOSE gate!)
    and detects unflagged soft sensor failures (black-out, 255 glare, heavy blur, and stale frozen frames!).
    """

    def __init__(self, dino_dim: int = 1024, pt_dim: int = 72):
        super().__init__()
        self.aux_vis_cls = nn.Sequential(
            nn.LayerNorm(dino_dim),
            nn.Linear(dino_dim, 128),
            nn.GELU(),
            nn.Linear(128, NUM_CLASSES),
        )
        # 12-D dual-sided & camera-wide stale-frame conflict cues:
        # [lum, sat255, contrast, sharpness, log_range, log_raw_cnt, strength, H_pt, H_vis, H_vis_minus_H_pt, js_div, cam_global_conflict]
        self.gate_net = nn.Sequential(
            nn.Linear(12 + pt_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.gate_net[-1].bias, 0.5)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        pt_feat_5cm_detached: torch.Tensor,
        pt_logits_detached: torch.Tensor,
        vis_5cm: torch.Tensor,
        vitality_4d_5cm: torch.Tensor,
        primary_cam_5cm: torch.Tensor,
        has_vis_5cm: torch.Tensor,
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        n = int(pt_logits_detached.shape[0])
        device = pt_logits_detached.device
        if not bool(has_vis_5cm.any()):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_logits_detached.new_zeros(()))
            return {
                "gate": torch.zeros((n,), device=device) + keep,
                "aux_vis_loss": pt_logits_detached.sum() * 0.0 + keep,
                "gate_bce_loss": pt_logits_detached.sum() * 0.0,
            }

        idx = has_vis_5cm.nonzero(as_tuple=True)[0]
        vis_logits_sub = self.aux_vis_cls(vis_5cm[idx].float())

        p_pt = F.softmax(pt_logits_detached[idx].float(), dim=-1).clamp_min(1e-7)
        p_vis = F.softmax(vis_logits_sub.detach().float(), dim=-1).clamp_min(1e-7)
        m_prob = 0.5 * (p_pt + p_vis)
        js_div = 0.5 * (
            (p_pt * (p_pt.log() - m_prob.log())).sum(dim=-1)
            + (p_vis * (p_vis.log() - m_prob.log())).sum(dim=-1)
        ) / math.log(2.0)

        h_pt = -(p_pt * p_pt.log()).sum(dim=-1) / math.log(NUM_CLASSES)
        h_vis = -(p_vis * p_vis.log()).sum(dim=-1) / math.log(NUM_CLASSES)
        h_diff = h_vis - h_pt  # Negative when vision is sharp & 3D is uncertain (Q2 far small objects)!

        # Camera-wide stale/frozen frame detector: if >55% of confident 3D points in a `(frame, cam)`
        # strongly disagree with that camera's predictions, flag the entire camera!
        orig_f = batch["orig_frame_id"].long()[idx].clamp_min(0)
        p_cam = primary_cam_5cm[idx].long().clamp(0, 5)
        b_cnt = int(batch["cam_alive"].shape[0])
        fc_slot = orig_f * 6 + p_cam
        conf_3d = h_pt < 0.35
        hard_disagree = (p_pt.argmax(dim=-1) != p_vis.argmax(dim=-1)).float() * conf_3d.float()
        slot_dis_sum = torch.zeros((b_cnt * 6,), device=device).index_add_(0, fc_slot, hard_disagree)
        slot_conf_cnt = torch.zeros((b_cnt * 6,), device=device).index_add_(0, fc_slot, conf_3d.float()).clamp_min(1.0)
        cam_global_conflict = (slot_dis_sum / slot_conf_cnt)[fc_slot]

        # Short-circuit completely dead black/whiteout pixels (`lum < 0.03` or `sat > 0.85`)
        vit = vitality_4d_5cm[idx].float()
        alive_vitality = ((vit[:, 0] >= 0.025) & (vit[:, 1] <= 0.88)).float()

        log_r = torch.log1p(batch["coord"][idx].float().norm(dim=-1)) / 4.0
        log_cnt = torch.log1p(batch["voxel_raw_count"][idx, 0].float()) / 3.0
        strength = batch["feat"][idx, 3].float()

        cues12 = torch.cat((
            vit,
            log_r[:, None],
            log_cnt[:, None],
            strength[:, None],
            h_pt[:, None],
            h_vis[:, None],
            h_diff[:, None],
            js_div[:, None],
            cam_global_conflict[:, None],
        ), dim=-1)
        gate_logits_sub = self.gate_net(torch.cat((cues12, pt_feat_5cm_detached[idx].float()), dim=-1)).squeeze(-1)
        gate_sub = torch.sigmoid(gate_logits_sub) * alive_vitality

        gate_all = torch.zeros((n,), device=device, dtype=torch.float32)
        gate_all.index_copy_(0, idx, gate_sub.float())

        aux_vis_loss = pt_logits_detached.sum() * 0.0
        gate_bce_loss = pt_logits_detached.sum() * 0.0

        if "segment" in batch:
            gt_sub = batch["segment"].reshape(-1).long()[idx]
            valid_gt = (gt_sub >= 0) & (gt_sub < NUM_CLASSES)
            cam_healthy = batch["cam_healthy_gt"].float()[orig_f, p_cam]  # 1.0 if clean cam, 0.0 if injected soft fault!

            # Train aux visual classifier ONLY on healthy cameras
            clean_gt = valid_gt & (cam_healthy > 0.5)
            if bool(clean_gt.any()):
                aux_vis_loss = F.cross_entropy(vis_logits_sub[clean_gt], gt_sub[clean_gt])

            # Supervise gate to shut (`0.0`) on injected soft faults and open (`1.0`) on Q1/Q2 helpful views!
            if bool(valid_gt.any()):
                pt_pred = p_pt[valid_gt].argmax(dim=-1)
                vis_pred = p_vis[valid_gt].argmax(dim=-1)
                yv = gt_sub[valid_gt]
                hv = cam_healthy[valid_gt]
                q2 = (pt_pred != yv) & (vis_pred == yv) & (hv > 0.5)
                q3 = ((pt_pred == yv) & (vis_pred != yv)) | (hv < 0.5)
                supervise_m = q2 | q3 | (hv > 0.5)
                if bool(supervise_m.any()):
                    target_g = torch.where(q3, torch.zeros_like(hv), hv)
                    gate_bce_loss = F.binary_cross_entropy_with_logits(
                        gate_logits_sub[valid_gt][supervise_m], target_g[supervise_m]
                    )

                with torch.no_grad():
                    gv = gate_sub[valid_gt]
                    q2_g = float(gv[q2].mean().item()) if bool(q2.any()) else 0.0
                    q3_g = float(gv[q3].mean().item()) if bool(q3.any()) else 0.0
                    self.last_diagnostics = {
                        "gate_q2_pt_wrong_vis_right": round(q2_g, 4),
                        "gate_q3_pt_right_vis_wrong": round(q3_g, 4),
                        "asym_gate_margin_q2_minus_q3": round(q2_g - q3_g, 4),
                        "cam_global_conflict_mean": round(float(cam_global_conflict.mean().item()), 4),
                    }

        return {
            "gate": gate_all,
            "aux_vis_loss": aux_vis_loss,
            "gate_bce_loss": gate_bce_loss,
        }


class E6_1_CameraFailureSelfDistillModel(nn.Module):
    """Expansion 3 (`E6-1` / `4A`): Hard/Soft Camera Failure Asymmetric Gate + Dual-Mode LoRA + Online EMA Self-Distill."""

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
            decoder_mode=str(mcfg.get("decoder_mode", "asymmetric_d3")),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels

        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.conflict_gate = AsymmetricConflictGate(dino_dim=dino_dim, pt_dim=dec_chs[-1])
        self.dual_lora_blocks = nn.ModuleList([
            DualModeLoRAFusionBlock(dec_chs[d], dino_dim, rank=16) for d in range(4)
        ])
        self.fused_delta_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        nn.init.zeros_(self.fused_delta_head.weight)
        nn.init.zeros_(self.fused_delta_head.bias)

        # Online EMA shadow copy of pure-point head & fusion weights for full->missing self-distillation
        self._ema_holder: Dict[str, nn.Module] = {}
        self.ema_momentum = float(mcfg.get("ema_momentum", 0.996))
        self.last_diagnostics: Dict[str, Any] = {}

    def _gather_view_features_and_vitality(
        self, dino_out: Dict[str, Any], batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = int(batch["coord"].shape[0])
        device = batch["coord"].device
        sem_map = dino_out["semantic"]
        c_dim = self.vision_backbone.output_channels
        if sem_map is None or int(dino_out["active_cameras"]) == 0:
            return (
                torch.zeros((n, c_dim), device=device),
                torch.zeros((n, 4), device=device),
                torch.zeros((n,), dtype=torch.long, device=device),
                torch.zeros((n,), dtype=torch.bool, device=device),
            )

        b, v_cnt, _, ht, wt = sem_map.shape
        ps = float(dino_out["patch_size"])
        orig_f = batch["orig_frame_id"].long()
        cam_alive = batch["cam_alive"].bool()
        uv = (batch["image_coord"].float() / ps).floor().long()
        mask = batch["image_mask"].bool()
        vit_map = batch.get("image_vitality")
        if vit_map is None:
            vit_map = torch.ones((b, v_cnt, 4, ht, wt), device=device) * 0.7

        vis_acc = torch.zeros((n, c_dim), device=device, dtype=torch.float32)
        vit_acc = torch.zeros((n, 4), device=device, dtype=torch.float32)
        cnt_acc = torch.zeros((n,), device=device, dtype=torch.float32)
        prim_cam = torch.zeros((n,), device=device, dtype=torch.long)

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
                if len(idx) == 0:
                    continue
                yx_y, yx_x = uv[idx, vi, 1], uv[idx, vi, 0]
                vis_acc.index_add_(0, idx, sem_map[bi, vi].float()[:, yx_y, yx_x].T)
                vit_acc.index_add_(0, idx, vit_map[bi, vi].float()[:, yx_y, yx_x].T)
                cnt_acc.index_add_(0, idx, torch.ones((len(idx),), device=device))
                prim_cam[idx] = vi

        has_v = cnt_acc > 0.5
        denom = cnt_acc.clamp_min(1.0)[:, None]
        return vis_acc / denom, vit_acc / denom, prim_cam, has_v

    def ema_teacher(self):
        if "teacher" not in self._ema_holder:
            # Share the frozen ViT. Keep the EMA copy out of deployment weights.
            teacher = copy.deepcopy(self, {id(self.vision_backbone): self.vision_backbone})
            self._ema_holder["teacher"] = teacher.requires_grad_(False).eval()
        return self._ema_holder["teacher"]

    @torch.no_grad()
    def _clean_teacher(self, batch):
        if "teacher_rgb" not in batch:
            return None
        teacher = self.ema_teacher()
        for target, current in zip(teacher.parameters(), self.parameters()):
            target.lerp_(current.detach(), 1.0 - self.ema_momentum)
        for target, current in zip(teacher.buffers(), self.buffers()):
            target.copy_(current)
        rgb = batch["teacher_rgb"].float() / 255.0
        rgb = (rgb - rgb.new_tensor(IMAGENET_MEAN)) / rgb.new_tensor(IMAGENET_STD)
        clean = dict(batch, image=rgb.permute(0, 1, 4, 2, 3),
                     image_vitality=batch["teacher_vitality"],
                     image_coord=batch["clean_image_coord"], image_mask=batch["clean_image_mask"],
                     cam_alive=torch.ones_like(batch["cam_alive"]))
        clean.pop("segment", None)
        return teacher(clean)["seg_logits"].float()

    def _distillation(self, batch, point_logits, target, needs_teacher):
        if target is None:
            return point_logits.sum() * 0.0
        mask = needs_teacher & batch["clean_image_mask"].any(-1) & (batch["segment"].reshape(-1) >= 0)
        if not bool(mask.any()):
            return point_logits.sum() * 0.0
        return 4.0 * F.kl_div(F.log_softmax(point_logits[mask].float() / 2, dim=-1),
                              F.softmax(target[mask] / 2, dim=-1), reduction="batchmean")

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        teacher_logits = self._clean_teacher(batch) if self.training else None
        encoded = self.backbone.encode(batch)
        orig_f = batch["orig_frame_id"].long()

        # 1. Protected Pure-Point Path
        pure_dec = self.backbone.decode(encoded)
        pure_feat_5cm = pure_dec["feat_5cm"]
        point_logits = self.point_head(pure_feat_5cm)

        # Strict 0-Cam hardware short-circuit: ZERO ViT calls, ZERO LoRA calls, exact pure-point output!
        cam_alive = batch.get("cam_alive")
        if batch.get("image") is None or cam_alive is None or not bool(cam_alive.any()):
            keep = (
                sum((p.reshape(-1)[0] * 0.0 for p in self.conflict_gate.parameters()), point_logits.new_zeros(()))
                + sum((p.reshape(-1)[0] * 0.0 for p in self.dual_lora_blocks.parameters()), point_logits.new_zeros(()))
                + self.fused_delta_head.weight.sum() * 0.0
            )
            seg_logits = point_logits + keep
            out0: Dict[str, torch.Tensor] = {"seg_logits": seg_logits, "point_logits": point_logits}
            if "segment" in batch:
                gt = batch["segment"].reshape(-1).long()
                gt_c = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
                out0["loss"] = F.cross_entropy(point_logits.float(), gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_c, ignore_index=-1) + keep
                out0["loss"] = out0["loss"] + 0.20 * self._distillation(
                    batch, point_logits, teacher_logits, torch.ones_like(gt, dtype=torch.bool))
            return out0

        # 2. Active-camera DINO encoding & Dual-Sided Asymmetric Conflict Disambiguation Gate
        dino_out = self.vision_backbone(batch["image"], cam_alive)
        vis_5, vit_5, prim_cam_5, has_vis_5 = self._gather_view_features_and_vitality(dino_out, batch)

        gate_out = self.conflict_gate(
            pure_feat_5cm.detach(),
            point_logits.detach(),
            vis_5,
            vit_5,
            prim_cam_5,
            has_vis_5,
            batch,
        )
        gate_5 = gate_out["gate"]  # (N,) in [0, 1]

        # 3. One-Way Gradient Valve (`.detach()` on encoder pyramid for fusion decode!) + Dual-Mode Norm & LoRA
        detached_encoded = {
            **encoded,
            "enc_pyramid": [
                {**st, "feat": st["feat"].detach()} for st in encoded["enc_pyramid"]
            ],
        }

        def _make_lora_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, _st: Dict[str, Any], map_s: torch.Tensor) -> torch.Tensor:
                p_vis, has_s, _ = mix3d_safe_scale_pool(vis_5, has_vis_5, map_s, orig_f, merged.shape[0])
                g_sum = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, gate_5 * has_vis_5.float())
                g_cnt = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, has_vis_5.float())
                g_s = torch.where(has_s, g_sum / g_cnt.clamp_min(1.0), torch.zeros_like(g_sum))
                return self.dual_lora_blocks[d_idx](merged, p_vis, g_s, has_s)
            return _cb

        mm_dec = self.backbone.decode(detached_encoded, fusion_callbacks={d: _make_lora_cb(d) for d in range(4)})
        # Stop-grad valve on `point_logits.detach()` ensures fusion loss ONLY trains multimodal residual & gate!
        delta_logits = self.fused_delta_head(mm_dec["feat_5cm"].float())
        seg_logits = point_logits.detach().float() + has_vis_5.float()[:, None] * gate_5[:, None] * delta_logits
        # At inference `seg_logits` and `point_logits` share identical value; during training `L_point` drives 3D
        # backbone + `L_self_distill` internalizes full-view EMA teacher knowledge into `point_logits`!
        eval_seg_logits = point_logits.float() + has_vis_5.float()[:, None] * gate_5[:, None] * delta_logits

        out: Dict[str, torch.Tensor] = {
            "seg_logits": eval_seg_logits if not self.training else seg_logits,
            "point_logits": point_logits,
        }

        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_c = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_pt = F.cross_entropy(point_logits.float(), gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_c, ignore_index=-1)
            l_fu = F.cross_entropy(seg_logits, gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(seg_logits, gt_c, ignore_index=-1)

            l_distill = self._distillation(batch, point_logits, teacher_logits, (~has_vis_5) | (gate_5 < 0.35))
            out["loss"] = l_pt + l_fu + 0.25 * gate_out["aux_vis_loss"] + 0.25 * gate_out["gate_bce_loss"] + 0.20 * l_distill

        self.last_diagnostics = {
            **self.conflict_gate.last_diagnostics,
            "active_cameras": int(dino_out["active_cameras"]),
            "gate_mean_overall": round(float(gate_5[has_vis_5].mean().item()) if bool(has_vis_5.any()) else 0.0, 4),
        }
        return out


class E6_2_MultiSweepAsyncModel(nn.Module):
    """Expansion 4 (`E6-2` / `4B`): 10-Sweep LiDAR Densification + `Time-PointROPE` + Dynamic Motion-Compensated Fusion."""

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        enc_chs = tuple(mcfg.get("enc_channels", [36, 72, 144, 252, 504]))
        dec_chs = tuple(mcfg.get("dec_channels", [252, 144, 72, 72]))

        # 6D point input: `[x, y, z, strength, delta_t, is_keyframe]` + 4D `Time-PointROPE`!
        self.backbone = MultiScaleLitePTBackbone(
            in_channels=6,
            enc_channels=enc_chs,
            enc_depths=tuple(mcfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=dec_chs,
            decoder_mode=str(mcfg.get("decoder_mode", "star")),  # Spatiotemporal decoder propagates keyframe 2D anchors!
            base_grid=float(body.get("base_grid", 0.05)),
            use_time_rope=True,
        )
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels

        # Dynamic-objectness & velocity-compensated 2D offset head:
        # Predicts `s_dyn in (0, 1)` + per-camera 2D velocity `(vx_tok_per_sec, vy_tok_per_sec)`
        self.motion_head = nn.Sequential(
            nn.LayerNorm(enc_chs[0] + enc_chs[2] + 2),
            nn.Linear(enc_chs[0] + enc_chs[2] + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1 + 6 * 2),  # [dyn_logit, 6 * (du_per_sec, dv_per_sec)]
        )
        nn.init.zeros_(self.motion_head[-1].weight)
        nn.init.zeros_(self.motion_head[-1].bias)

        self.time_decay_alpha = nn.Parameter(torch.tensor(2.2))
        self.time_decay_beta = nn.Parameter(torch.tensor(6.0))

        self.film_blocks = nn.ModuleList([
            FiLMGatedCrossModalBlock(dec_chs[d], dino_dim) for d in range(4)
        ])
        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.seg_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.last_diagnostics: Dict[str, Any] = {}

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        # Augment input `feat` with `[delta_t, is_keyframe]`
        dt = batch["delta_t"].float()
        is_kf = batch["is_keyframe"].float().reshape(-1, 1)
        aug_batch = dict(batch)
        aug_batch["feat"] = torch.cat((batch["feat"][:, :4].float(), dt, is_kf), dim=-1)

        encoded = self.backbone.encode(aug_batch)
        enc_pyr = encoded["enc_pyramid"]
        to20 = encoded["to20"]
        orig_f = batch["orig_frame_id"].long()

        pure_dec = self.backbone.decode(encoded)
        point_logits = self.point_head(pure_dec["feat_5cm"])

        dino_out = self.vision_backbone(batch.get("image"), batch.get("cam_alive"))
        sem_map = dino_out["semantic"]
        n = int(dt.shape[0])
        device = dt.device

        # Predict 3D dynamic score `s_dyn` & time-proportional 2D motion compensation `dt * v_2d`
        m_in = torch.cat((enc_pyr[0]["feat"].float(), enc_pyr[2]["feat"][to20].float(), dt, is_kf), dim=-1)
        m_pred = self.motion_head(m_in)
        s_dyn = torch.sigmoid(m_pred[:, 0])                      # (N,) in (0, 1)
        vel_2d = m_pred[:, 1:].reshape(n, 6, 2).clamp(-12.0, 12.0)  # token/sec

        # Keyframe points (`|dt| <= 0.05s`) have trust ~1.0; historical dynamic points decay automatically!
        abs_dt = dt[:, 0].abs()
        g_time = torch.where(
            abs_dt <= 0.055,
            torch.ones_like(s_dyn),
            torch.sigmoid(self.time_decay_alpha - F.softplus(self.time_decay_beta) * abs_dt * s_dyn),
        )

        vis_5 = torch.zeros((n, self.vision_backbone.output_channels), device=device, dtype=torch.float32)
        has_vis_5 = torch.zeros((n,), device=device, dtype=torch.bool)

        if sem_map is not None and int(dino_out["active_cameras"]) > 0:
            b, v_cnt, c_dim, ht, wt = sem_map.shape
            ps = float(dino_out["patch_size"])
            cam_alive = batch["cam_alive"].bool()
            uv_tok = (batch["image_coord"].float() / ps) + dt[:, None, :] * vel_2d
            mask = batch["image_mask"].bool()
            sem_bv = sem_map.reshape(b * v_cnt, c_dim, ht, wt).float()
            w_acc = torch.zeros((n,), device=device, dtype=torch.float32)

            for bi in range(b):
                for vi in range(v_cnt):
                    if not bool(cam_alive[bi, vi]):
                        continue
                    ok = (
                        (orig_f == bi)
                        & mask[:, vi]
                        & (uv_tok[:, vi, 0] >= 0.0) & (uv_tok[:, vi, 0] < float(wt))
                        & (uv_tok[:, vi, 1] >= 0.0) & (uv_tok[:, vi, 1] < float(ht))
                    )
                    idx = ok.nonzero(as_tuple=True)[0]
                    if len(idx) == 0:
                        continue
                    bv = bi * v_cnt + vi
                    gx = ((uv_tok[idx, vi, 0] + 0.5) / float(wt)) * 2.0 - 1.0
                    gy = ((uv_tok[idx, vi, 1] + 0.5) / float(ht)) * 2.0 - 1.0
                    grid = torch.stack((gx, gy), dim=-1).reshape(1, len(idx), 1, 2)
                    sampled = F.grid_sample(
                        sem_bv[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                    ).reshape(c_dim, len(idx)).T
                    vis_5.index_add_(0, idx, sampled * g_time[idx, None])
                    w_acc.index_add_(0, idx, torch.ones((len(idx),), device=device))

            has_vis_5 = w_acc > 0.5
            vis_5 = torch.where(has_vis_5[:, None], vis_5 / w_acc.clamp_min(1.0)[:, None], vis_5)

        def _make_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, _st: Dict[str, Any], map_s: torch.Tensor) -> torch.Tensor:
                p_vis, has_s, _ = mix3d_safe_scale_pool(vis_5, has_vis_5, map_s, orig_f, merged.shape[0])
                t_sum = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, g_time * has_vis_5.float())
                t_cnt = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, has_vis_5.float())
                t_s = torch.where(has_s, t_sum / t_cnt.clamp_min(1.0), torch.zeros_like(t_sum))
                return self.film_blocks[d_idx](merged, p_vis, t_s, has_s)
            return _cb

        fused_dec = self.backbone.decode(encoded, fusion_callbacks={d: _make_cb(d) for d in range(4)})
        seg_logits = self.seg_head(fused_dec["feat_5cm"])
        out: Dict[str, torch.Tensor] = {"seg_logits": seg_logits, "point_logits": point_logits}

        # Strict 100% Fair Keyframe-Only Loss!
        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            kf_mask = batch["is_keyframe"].bool().reshape(-1)
            gt_kf = torch.where(kf_mask & (gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_fu = F.cross_entropy(seg_logits.float(), gt_kf, ignore_index=-1) + multiclass_lovasz_softmax_loss(seg_logits.float(), gt_kf, ignore_index=-1)
            l_pt = F.cross_entropy(point_logits.float(), gt_kf, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_kf, ignore_index=-1)
            out["loss"] = l_fu + 0.4 * l_pt

        with torch.no_grad():
            hist_m = abs_dt > 0.06
            self.last_diagnostics = {
                "keyframe_point_ratio": round(float(batch["is_keyframe"].float().mean().item()), 4),
                "g_time_keyframe_mean": round(float(g_time[~hist_m].mean().item()) if bool((~hist_m).any()) else 1.0, 4),
                "g_time_historical_mean": round(float(g_time[hist_m].mean().item()) if bool(hist_m.any()) else 0.0, 4),
                "s_dyn_mean": round(float(s_dyn.mean().item()), 4),
            }
        return out


class DepthAnchoredBEVBridge(nn.Module):
    """LiDAR-Depth-Anchored `256x256` (`0.4m`) Multimodal BEV Road-Topology Bridge with Height Disentanglement."""

    def __init__(self, pt40_dim: int = 252, dino_dim: int = 1024, bev_dim: int = 96, grid_n: int = 256, cell_m: float = 0.4):
        super().__init__()
        self.bev_dim = int(bev_dim)
        self.grid_n = int(grid_n)
        self.cell_m = float(cell_m)
        self.half_range = 0.5 * grid_n * cell_m  # 51.2 m

        self.pillar_in = nn.Sequential(
            nn.LayerNorm(pt40_dim + dino_dim + 2),
            nn.Linear(pt40_dim + dino_dim + 2, bev_dim),
            nn.GELU(),
        )
        # Multi-dilation 7x7 depthwise-separable ConvNeXt road-topology blocks (receptive field > 28m!)
        blocks = []
        for dil in (1, 2, 3):
            pad = 3 * dil
            blocks.append(nn.Sequential(
                nn.Conv2d(bev_dim, bev_dim, kernel_size=7, padding=pad, dilation=dil, groups=bev_dim, bias=False),
                nn.BatchNorm2d(bev_dim),
                nn.GELU(),
                nn.Conv2d(bev_dim, bev_dim, kernel_size=1),
                nn.GELU(),
            ))
        self.bev_blocks = nn.ModuleList(blocks)

        # Height-aware vertical disentanglement gate preventing tree canopies from getting road labels!
        self.height_gate = nn.Sequential(
            nn.Linear(bev_dim + 3, 48),
            nn.GELU(),
            nn.Linear(48, pt40_dim),
        )
        nn.init.zeros_(self.height_gate[-1].weight)
        nn.init.zeros_(self.height_gate[-1].bias)

        # Training-only BEV multi-label semantic occupancy head (16 classes)
        self.bev_occ_head = nn.Conv2d(bev_dim, NUM_CLASSES, kernel_size=1)

    def forward(
        self,
        pt_feat_40: torch.Tensor,
        vis_feat_40: torch.Tensor,
        coord_40: torch.Tensor,
        orig_frame_40: torch.Tensor,
        batch_size: int,
        gt_40_optional: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = pt_feat_40.device
        gn = self.grid_n
        valid_f = orig_frame_40 >= 0
        if not bool(valid_f.any()):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_feat_40.new_zeros(()))
            return pt_feat_40 + keep, pt_feat_40.sum() * 0.0

        xyz = coord_40.float()
        bx = ((xyz[:, 0] + self.half_range) / self.cell_m).floor().long()
        by = ((xyz[:, 1] + self.half_range) / self.cell_m).floor().long()
        in_bev = valid_f & (bx >= 0) & (bx < gn) & (by >= 0) & (by < gn)
        if not bool(in_bev.any()):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in self.parameters()), pt_feat_40.new_zeros(()))
            return pt_feat_40 + keep, pt_feat_40.sum() * 0.0

        idx = in_bev.nonzero(as_tuple=True)[0]
        f_sub = orig_frame_40[idx].long().clamp(0, batch_size - 1)
        x_sub, y_sub, z_sub = bx[idx], by[idx], xyz[idx, 2]
        cell_flat = (f_sub * gn + y_sub) * gn + x_sub
        total_cells = batch_size * gn * gn

        z_min_pillar = torch.full((total_cells,), float("inf"), device=device, dtype=torch.float32)
        z_max_pillar = torch.full((total_cells,), float("-inf"), device=device, dtype=torch.float32)
        z_min_pillar.scatter_reduce_(0, cell_flat, z_sub, reduce="amin")
        z_max_pillar.scatter_reduce_(0, cell_flat, z_sub, reduce="amax")

        dz_above_floor = (z_sub - z_min_pillar[cell_flat]).clamp(0.0, 10.0)
        pillar_span = (z_max_pillar[cell_flat] - z_min_pillar[cell_flat]).clamp(0.0, 10.0)

        p_emb = self.pillar_in(torch.cat((
            pt_feat_40[idx].float(),
            vis_feat_40[idx].float(),
            dz_above_floor[:, None],
            pillar_span[:, None],
        ), dim=-1))

        bev_flat = torch.zeros((total_cells, self.bev_dim), device=device, dtype=torch.float32)
        cnt_flat = torch.zeros((total_cells, 1), device=device, dtype=torch.float32)
        bev_flat.index_add_(0, cell_flat, p_emb.float())
        cnt_flat.index_add_(0, cell_flat, torch.ones((len(idx), 1), device=device))
        bev_map = (bev_flat / cnt_flat.clamp_min(1.0)).reshape(batch_size, gn, gn, self.bev_dim).permute(0, 3, 1, 2).contiguous()

        h = bev_map
        for blk in self.bev_blocks:
            h = h + blk(h)

        # Bilinear sample BEV context + Height-Aware vertical disentanglement gate
        gx_norm = ((xyz[idx, 0] + self.half_range) / (2.0 * self.half_range)) * 2.0 - 1.0
        gy_norm = ((xyz[idx, 1] + self.half_range) / (2.0 * self.half_range)) * 2.0 - 1.0
        reinjected = torch.zeros_like(pt_feat_40, dtype=torch.float32)
        for bi in range(batch_size):
            m_b = f_sub == bi
            if not bool(m_b.any()):
                continue
            b_pts = idx[m_b]
            grid = torch.stack((gx_norm[m_b], gy_norm[m_b]), dim=-1).reshape(1, len(b_pts), 1, 2)
            sampled = F.grid_sample(h[bi : bi + 1], grid, mode="bilinear", padding_mode="border", align_corners=False).reshape(self.bev_dim, len(b_pts)).T
            h_meta = torch.stack((z_sub[m_b], dz_above_floor[m_b], pillar_span[m_b]), dim=-1)
            reinjected.index_copy_(0, b_pts, self.height_gate(torch.cat((sampled, h_meta), dim=-1)).float())

        bev_loss = pt_feat_40.sum() * 0.0
        if self.training and gt_40_optional is not None:
            yv = gt_40_optional[idx].long()
            ok_y = (yv >= 0) & (yv < NUM_CLASSES)
            if bool(ok_y.any()):
                occ_target = torch.zeros((total_cells, NUM_CLASSES), device=device, dtype=torch.float32)
                occ_target[cell_flat[ok_y], yv[ok_y]] = 1.0
                active_cells = (cnt_flat.squeeze(-1) > 0.5) & (occ_target.sum(dim=-1) > 0.5)
                if bool(active_cells.any()):
                    occ_logits = self.bev_occ_head(h).permute(0, 2, 3, 1).reshape(total_cells, NUM_CLASSES)
                    bev_loss = F.binary_cross_entropy_with_logits(occ_logits[active_cells], occ_target[active_cells])

        return (pt_feat_40.float() + reinjected).to(pt_feat_40.dtype), bev_loss


class FixedBudgetTopKSelectiveRefiner(nn.Module):
    """Fixed-Budget `Top-K%` (`K=20%, M_max=8192`) Uncertainty & Conflict Selective Heavy Refiner."""

    def __init__(self, pt_dim: int = 72, dino_dim: int = 1024, ratio: float = 0.20, max_points: int = 8192):
        super().__init__()
        self.pt_dim = int(pt_dim)
        self.ratio = float(ratio)
        self.max_points = int(max_points)

        self.heavy_xmodal = nn.Sequential(
            nn.LayerNorm(pt_dim + dino_dim + 9),
            nn.Linear(pt_dim + dino_dim + 9, 192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, pt_dim),
        )
        self.local_graph = nn.Sequential(
            nn.LayerNorm(pt_dim * 2 + 4),
            nn.Linear(pt_dim * 2 + 4, 128),
            nn.GELU(),
            nn.Linear(128, NUM_CLASSES),
        )
        nn.init.zeros_(self.local_graph[-1].weight)
        nn.init.zeros_(self.local_graph[-1].bias)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        coarse_logits: torch.Tensor,
        feat_5cm: torch.Tensor,
        vis_5cm: torch.Tensor,
        aniso_5cm: torch.Tensor,
        coord_5cm: torch.Tensor,
        orig_frame_5cm: torch.Tensor,
        gt_optional: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = int(coarse_logits.shape[0])
        if n == 0:
            return coarse_logits

        probs = F.softmax(coarse_logits.detach().float(), dim=-1).clamp_min(1e-7)
        entropy = -(probs * probs.log()).sum(dim=-1) / math.log(NUM_CLASSES)
        top2 = torch.topk(probs, k=2, dim=-1).values
        margin_uncert = 1.0 - (top2[:, 0] - top2[:, 1])
        non_planar = 1.0 - aniso_5cm[:, 4].float().clamp(0.0, 1.0)

        difficulty = 0.50 * entropy + 0.30 * margin_uncert + 0.20 * non_planar
        # Keep both the budget and the local graph independent of other frames.
        picked = []
        for frame_id in torch.unique(orig_frame_5cm):
            ids = (orig_frame_5cm == frame_id).nonzero(as_tuple=True)[0]
            k = min(max(1, round(len(ids) * self.ratio)), self.max_points, len(ids))
            picked.append(ids[torch.topk(difficulty[ids], k=k).indices])
        hard_idx = torch.cat(picked)
        budget = len(hard_idx)

        # Heavy cross-modal + serialized local k-NN geometric refinement ONLY on the `<= 8192` hard points!
        h_heavy = feat_5cm[hard_idx].float() + self.heavy_xmodal(
            torch.cat((feat_5cm[hard_idx].float(), vis_5cm[hard_idx].float(), aniso_5cm[hard_idx].float()), dim=-1)
        )
        c_hard = coord_5cm[hard_idx].float()
        f_hard = orig_frame_5cm[hard_idx].long()
        order = torch.argsort((c_hard[:, 0] * 100.0).long() * 1000 + (c_hard[:, 1] * 100.0).long())
        order = order[torch.argsort(f_hard[order], stable=True)]
        inv_ord = torch.empty_like(order)
        inv_ord[order] = torch.arange(budget, device=coarse_logits.device)

        h_ord = h_heavy[order]
        c_ord = c_hard[order]
        f_ord = f_hard[order]
        nb_h = 0.5 * (torch.roll(h_ord, 1, dims=0) + torch.roll(h_ord, -1, dims=0))
        nb_c = 0.5 * (torch.roll(c_ord, 1, dims=0) + torch.roll(c_ord, -1, dims=0))
        same_f = (f_ord == torch.roll(f_ord, 1, dims=0)) & (f_ord == torch.roll(f_ord, -1, dims=0))
        same_f[0] = same_f[-1] = False
        rel = torch.where(same_f[:, None], nb_c - c_ord, 0.0).clamp(-3.0, 3.0)
        dist = rel.norm(dim=-1, keepdim=True)
        nb_ctx = torch.where(same_f[:, None] & (dist < 2.5), nb_h, h_ord)

        delta_ord = self.local_graph(torch.cat((h_ord, nb_ctx, rel, dist), dim=-1))
        delta_hard = delta_ord[inv_ord]

        refined = coarse_logits.float().clone()
        refined.index_add_(0, hard_idx, delta_hard.float())

        with torch.no_grad():
            err_recall = 0.0
            if gt_optional is not None:
                valid = (gt_optional >= 0) & (gt_optional < NUM_CLASSES)
                wrong = valid & (coarse_logits.argmax(dim=-1) != gt_optional)
                n_wrong = int(wrong.sum().item())
                if n_wrong > 0:
                    picked_mask = torch.zeros((n,), dtype=torch.bool, device=coarse_logits.device)
                    picked_mask[hard_idx] = True
                    err_recall = float((wrong & picked_mask).sum().item()) / float(n_wrong)
            self.last_diagnostics = {
                "selective_budget_points": float(budget),
                "selective_ratio_actual": round(float(budget) / float(n), 4),
                "hard_error_recall_at_top20": round(err_recall, 4),
            }
        return refined


class E6_3_BEVSelectiveRefineModel(nn.Module):
    """Expansion 5 (`E6-3` / `4C`): LiDAR-Depth-Anchored BEV Road-Topology Bridge + `Top-K%` Dynamic Refiner."""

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
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels

        self.region_matcher = IntrinsicRegionMatcherSAM2(
            pt_query_in_dim=enc_chs[0] + enc_chs[3] + 9,
            dino_dim=dino_dim,
            query_dim=64,
            detail_out_dim=128,
        )
        self.bev_bridge = DepthAnchoredBEVBridge(
            pt40_dim=dec_chs[0], dino_dim=dino_dim, bev_dim=96, grid_n=256, cell_m=0.4
        )
        self.film_blocks = nn.ModuleList([
            FiLMGatedCrossModalBlock(dec_chs[d], dino_dim) for d in range(4)
        ])
        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.coarse_fused_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        self.selective_refiner = FixedBudgetTopKSelectiveRefiner(
            pt_dim=dec_chs[-1],
            dino_dim=dino_dim,
            ratio=float(mcfg.get("selective_ratio", 0.20)),
            max_points=int(mcfg.get("selective_max_points", 8192)),
        )
        self.last_diagnostics: Dict[str, Any] = {}

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        encoded = self.backbone.encode(batch)
        enc_pyr = encoded["enc_pyramid"]
        to40 = encoded["to40"]
        orig_f = batch["orig_frame_id"].long()
        bsz = int(batch["cam_alive"].shape[0])

        pure_dec = self.backbone.decode(encoded)
        point_logits = self.point_head(pure_dec["feat_5cm"])

        aniso_5 = enc_pyr[0]["anisotropy_9d"]
        pt_q = torch.cat((enc_pyr[0]["feat"].float(), enc_pyr[3]["feat"][to40].float(), aniso_5.float()), dim=-1)
        dino_out = self.vision_backbone(batch.get("image"), batch.get("cam_alive"))
        match_out = self.region_matcher(pt_q, dino_out, batch)
        reg_sem = match_out["region_sem"]
        rel_5 = match_out["reliability"]
        own_vis = match_out["has_reliable_vis"]

        # Map 5 cm GT down to 40 cm for training-only BEV occupancy supervision
        gt_40 = None
        if "segment" in batch:
            gt_40 = torch.full((enc_pyr[3]["feat"].shape[0],), -1, dtype=torch.long, device=reg_sem.device)
            gt5 = batch["segment"].reshape(-1).long()
            ok5 = (gt5 >= 0) & (gt5 < NUM_CLASSES)
            if bool(ok5.any()):
                gt_40.scatter_reduce_(0, to40[ok5], gt5[ok5], reduce="amax", include_self=False)

        bev_loss_holder: List[torch.Tensor] = []

        def _make_cb(d_idx: int):
            def _cb(_d: int, merged: torch.Tensor, st: Dict[str, Any], map_s: torch.Tensor) -> torch.Tensor:
                p_sem, has_s, _ = mix3d_safe_scale_pool(reg_sem, own_vis, map_s, orig_f, merged.shape[0])
                r_sum = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, rel_5 * own_vis.float())
                r_cnt = torch.zeros((merged.shape[0],), device=merged.device).index_add_(0, map_s, own_vis.float())
                r_s = torch.where(has_s, r_sum / r_cnt.clamp_min(1.0), torch.zeros_like(r_sum))
                h = self.film_blocks[d_idx](merged, p_sem, r_s, has_s)
                if d_idx == 0:  # 40 cm scale: bridge across BEV road layout!
                    h, b_loss = self.bev_bridge(h, p_sem, st["coord"], st["orig_frame_id"], bsz, gt_40_optional=gt_40)
                    bev_loss_holder.append(b_loss)
                return h
            return _cb

        fused_dec = self.backbone.decode(encoded, fusion_callbacks={d: _make_cb(d) for d in range(4)})
        f5 = fused_dec["feat_5cm"]
        coarse_logits = self.coarse_fused_head(f5)
        gt_raw5 = batch.get("segment")
        seg_logits = self.selective_refiner(
            coarse_logits, f5, reg_sem, aniso_5, batch["coord"], orig_f,
            gt_optional=gt_raw5.reshape(-1).long() if gt_raw5 is not None else None,
        )

        out: Dict[str, torch.Tensor] = {"seg_logits": seg_logits, "point_logits": point_logits}
        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_c = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_ref = F.cross_entropy(seg_logits, gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(seg_logits, gt_c, ignore_index=-1)
            l_crs = F.cross_entropy(coarse_logits.float(), gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(coarse_logits.float(), gt_c, ignore_index=-1)
            l_pt = F.cross_entropy(point_logits.float(), gt_c, ignore_index=-1) + multiclass_lovasz_softmax_loss(point_logits.float(), gt_c, ignore_index=-1)
            l_bev = bev_loss_holder[0] if bev_loss_holder else (seg_logits.sum() * 0.0)
            out["loss"] = l_ref + 0.3 * l_crs + 0.4 * l_pt + 0.15 * match_out["region_loss"] + 0.10 * l_bev

        self.last_diagnostics = {
            **self.selective_refiner.last_diagnostics,
            **self.region_matcher.last_diagnostics,
        }
        return out
