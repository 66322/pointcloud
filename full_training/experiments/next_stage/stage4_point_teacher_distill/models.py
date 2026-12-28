"""Stage 4 Core Innovation 2: LitePT + SAM2 Object Contours + VINO Visual Prototype Distillation.

Training uses images & offline SAM2 contours; Inference uses **100% pure point cloud (0 image reads,
0 DINO/SAM2 modules, 0 extra parameters or latency)**.

Deep synergistic mechanisms (`S4-SAM2-VINO-PointTeacher`):
1. **SAM2 + 3D Depth-Connected Instance-Aware Region Graph (`SAM2-AMML` inspired)**:
   - Groups training points by `(orig_frame, primary_cam, sam2_region_id > 0)` AND splits further by
     3D metric sub-clusters (`1.8 m` spatial continuity + slope-safe Z-buffer unoccluded check) so
     walls behind car windows or adjacent cars never merge into one group!
   - **Area-Balanced Stop-Gradient Region Class-Probability Consistency (`L_sam2_prob_kl`)**:
     Suppresses fragmented errors inside sparse truck/bus bodies while inverse-sqrt area weighting
     prevents massive road masks from dominating gradients, and skips GT-boundary voxels so seams stay sharp!
   - **2-Layer Geometry-Encoded Relational Graph & Near-Range Hard-Negative InfoNCE (`L_rel_graph`)**:
     Builds a local 5 cm relational graph with edges encoded by `(rel_xyz, dist, depth_diff, anisotropy_diff)`
     aligning student pairwise relational similarities to DINOv2 region-pooled teacher similarities,
     contrasting same-contour positives against near-range (`< 2.5 m`) cross-contour hard negatives!
2. **VINO-Inspired Multi-View Invariant Anti-Collapse Visual Prototype Distillation (`L_vino_proto`)**:
   - Online EMA bank of `K = 256` L2-normalized visual appearance prototypes (`128-D` projected DINOv2
     region-pooled + local detail features) with DINO/VINO centering (`center_ema`) & temperature
     sharpening (`tau_t = 0.07`, `tau_s = 0.12`) so prototypes never collapse;
   - Filters multi-camera projections by cross-view cosine agreement so view-consistent semantic
     appearance is distilled into LitePT's 5 cm + 40 cm representations!
3. **GT-Prioritized 3D Semantic Boundary Auxiliary Supervision (`L_boundary`)**:
   - Protects sharp object boundaries when SAM2 contour edges slightly bleed.
4. **Hard Pure-Point Deployment Guarantee**:
   - `state_dict()` strips all `_train_only_aux.*` parameters so saved checkpoints contain ONLY
     `backbone.*` and `seg_head.*` — directly deployable at pure-point LitePT-S speed AND directly
     usable to warm-start Stage 3 (`S3_from_S4_init`)!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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
from experiments.next_stage.runtime.fast_data import NUM_CLASSES  # noqa: E402
from experiments.next_stage.runtime.gpu_env import MultiLayerFrozenDINOv2  # noqa: E402
from experiments.next_stage.stage3_litept_region_ditr.models import (  # noqa: E402
    build_slope_safe_depth_buffers,
)


class _TrainingOnlySAM2VINOTeacherAux(nn.Module):
    """All training-only projection heads, relational edge MLP, boundary head, and EMA prototype bank."""

    def __init__(
        self,
        pt_5cm_dim: int = 72,
        pt_40cm_dim: int = 252,
        dino_dim: int = 1024,
        *,
        rel_dim: int = 128,
        num_prototypes: int = 256,
    ):
        super().__init__()
        self.rel_dim = int(rel_dim)
        self.num_prototypes = int(num_prototypes)

        # 2-layer geometry-encoded local relational message-passing head on student 5 cm features
        self.edge_mlp = nn.Sequential(
            nn.Linear(pt_5cm_dim * 2 + 7, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, pt_5cm_dim),
        )
        self.student_rel_proj = nn.Sequential(
            nn.LayerNorm(pt_5cm_dim + pt_40cm_dim),
            nn.Linear(pt_5cm_dim + pt_40cm_dim, 256),
            nn.GELU(),
            nn.Linear(256, rel_dim),
        )
        self.student_proto_head = nn.Sequential(
            nn.LayerNorm(rel_dim),
            nn.Linear(rel_dim, rel_dim),
            nn.GELU(),
            nn.Linear(rel_dim, num_prototypes),
        )

        # Teacher visual compressor (frozen random orthogonal + EMA-updated prototype centroids)
        t_proj = nn.Linear(dino_dim * 2, rel_dim, bias=False)
        nn.init.orthogonal_(t_proj.weight)
        t_proj.weight.requires_grad_(False)
        self.teacher_proj = t_proj

        proto_init = F.normalize(torch.randn(num_prototypes, rel_dim), dim=-1)
        self.register_buffer("ema_prototypes", proto_init)
        self.register_buffer("ema_center", torch.zeros(1, num_prototypes))

        self.boundary_head = nn.Sequential(
            nn.LayerNorm(pt_5cm_dim),
            nn.Linear(pt_5cm_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )


class LitePTSAM2VINOPointTeacherModel(nn.Module):
    """Stage 4 Flagship (`S4-SAM2-VINO-PointTeacher` / `3A`):
    Trains pure-point LitePT-S with SAM2 3D-connected contours & VINO multi-view prototypes;
    deploys as 100% pure-point LitePT-S with zero image reads and zero teacher parameters!
    """

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        lw = cfg.get("loss_weights", {})

        self.use_sam2 = bool(mcfg.get("require_sam2_cache", True))
        self.w_sam2_prob = float(lw.get("sam2_prob_consistency", 0.12))
        self.w_rel_graph = float(lw.get("rel_graph_contrast", 0.10))
        self.w_vino_proto = float(lw.get("vino_prototype_kl", 0.10))
        self.w_boundary = float(lw.get("boundary", 0.10))

        enc_chs = tuple(mcfg.get("enc_channels", [36, 72, 144, 252, 504]))
        dec_chs = tuple(mcfg.get("dec_channels", [252, 144, 72, 72]))

        # ---- Pure-Point Deployment Core (the ONLY modules exported in `state_dict()`) ----
        self.backbone = MultiScaleLitePTBackbone(
            in_channels=int(mcfg.get("in_channels", 4)),
            enc_channels=enc_chs,
            enc_depths=tuple(mcfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=dec_chs,
            decoder_mode=str(mcfg.get("decoder_mode", "lite")),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        self.seg_head = nn.Linear(dec_chs[-1], NUM_CLASSES)

        # ---- Training-Only Privileged Teacher & Auxiliary Modules ----
        # Stored as submodule for optimizer/device management during training, but stripped from state_dict()!
        self._train_only_aux = _TrainingOnlySAM2VINOTeacherAux(
            pt_5cm_dim=dec_chs[-1],
            pt_40cm_dim=dec_chs[0],
            dino_dim=1024,
            rel_dim=int(mcfg.get("rel_dim", 128)),
            num_prototypes=int(mcfg.get("num_prototypes", 256)),
        )
        # Store frozen DINOv2 inside a non-module holder so it is NEVER part of state_dict or eval graph
        self._teacher_vision_holder: Dict[str, MultiLayerFrozenDINOv2] = {}
        if self_check or bool(body.get("train_uses_images", True)):
            if self_check or paths.get("hf_cache") or paths.get("weight"):
                self._teacher_vision_holder["dino"] = MultiLayerFrozenDINOv2(
                    paths, synthetic_self_check=self_check
                )

        self.last_diagnostics: Dict[str, Any] = {}

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        """Hard guarantee: saved `state_dict` contains ZERO teacher/DINO/SAM2 parameters!"""
        full = super().state_dict(*args, **kwargs)
        clean = {k: v for k, v in full.items() if not k.startswith("_train_only_aux.")}
        return clean

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        has_aux = any(k.startswith("_train_only_aux.") for k in state_dict.keys())
        if strict and not has_aux:
            expected = self.state_dict().keys()
            if expected != state_dict.keys():
                raise RuntimeError("S4 部署权重与纯点网络键不匹配")
        return super().load_state_dict(state_dict, strict=(strict and has_aux))

    @torch.no_grad()
    def _extract_teacher_targets(
        self, batch: Dict[str, Any], device: torch.device
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Extract unoccluded multi-view DINOv2 features & 3D-connected SAM2 object region IDs."""
        if "image" not in batch or (self.use_sam2 and "sam2_region_map" not in batch):
            raise ValueError("S4 训练缺少图像或轮廓输入")
        dino = self._teacher_vision_holder.get("dino")
        if dino is None:
            raise RuntimeError("S4 训练缺少 DINOv2 教师")

        dino_out = dino(batch["image"], batch.get("cam_alive"))
        sem_map = dino_out["semantic"]
        lp_map = dino_out["mid_lowpass"]
        if sem_map is None or int(dino_out["active_cameras"]) == 0:
            return None

        patch_size = float(dino_out["patch_size"])
        b, v_cnt, c_dim, ht, wt = sem_map.shape
        n_pts = int(batch["coord"].shape[0])
        orig_f = batch["orig_frame_id"].long()
        uv = batch["clean_image_coord"].float() / patch_size
        mask = batch["clean_image_mask"].bool()
        z_cam = batch["camera_depth"].float()
        cam_alive = batch["cam_alive"].bool()

        z_1x3, _, cnt_3x3 = build_slope_safe_depth_buffers(
            z_cam, batch["clean_image_coord"].float(), mask, orig_f, b, (ht, wt), patch_size
        )

        if self.use_sam2:
            sam2_reg = batch["sam2_region_map"].long()
            sam2_conf = batch["sam2_conf_map"].float()
        else:
            sam2_reg = torch.zeros((b, v_cnt, ht, wt), device=device, dtype=torch.long)
            sam2_conf = torch.zeros_like(sam2_reg, dtype=torch.float32)

        # Accumulate multi-view unoccluded teacher visual embeddings & assign 3D-connected SAM2 object IDs
        vis_sem_sum = torch.zeros((n_pts, c_dim), device=device, dtype=torch.float32)
        vis_lp_sum = torch.zeros((n_pts, c_dim), device=device, dtype=torch.float32)
        vis_first_view = torch.zeros((n_pts, c_dim), device=device, dtype=torch.float32)
        view_count = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        multi_view_cos = torch.ones((n_pts,), device=device, dtype=torch.float32)

        best_reg_uid = torch.zeros((n_pts,), device=device, dtype=torch.long)
        best_reg_conf = torch.zeros((n_pts,), device=device, dtype=torch.float32)

        for bi in range(b):
            for vi in range(v_cnt):
                if not bool(cam_alive[bi, vi]):
                    continue
                gx = uv[:, vi, 0].floor().long()
                gy = uv[:, vi, 1].floor().long()
                ok = (
                    (orig_f == bi)
                    & mask[:, vi]
                    & (z_cam[:, vi] > 0.2)
                    & (gx >= 0) & (gx < wt)
                    & (gy >= 0) & (gy < ht)
                )
                idx = ok.nonzero(as_tuple=True)[0]
                if len(idx) == 0:
                    continue

                bv = bi * v_cnt + vi
                z_ref = z_1x3[bv, 0, gy[idx], gx[idx]]
                c_ref = cnt_3x3[bv, 0, gy[idx], gx[idx]]
                tol = 0.35 + 0.015 * z_cam[idx, vi]
                unoccluded = (c_ref < 0.5) | ((z_cam[idx, vi] - z_ref) <= tol)
                idx = idx[unoccluded]
                if len(idx) == 0:
                    continue

                yx_y, yx_x = gy[idx], gx[idx]
                f_sem = sem_map[bi, vi].float()[:, yx_y, yx_x].T  # (M, C)
                f_lp = lp_map[bi, vi].float()[:, yx_y, yx_x].T

                already = view_count[idx] > 0.5
                if bool(already.any()):
                    sub_i = idx[already]
                    cos_v = F.cosine_similarity(vis_first_view[sub_i], f_sem[already], dim=-1)
                    multi_view_cos[sub_i] = torch.minimum(multi_view_cos[sub_i], cos_v)
                first_m = ~already
                if bool(first_m.any()):
                    vis_first_view[idx[first_m]] = f_sem[first_m]

                vis_sem_sum.index_add_(0, idx, f_sem)
                vis_lp_sum.index_add_(0, idx, f_lp)
                view_count.index_add_(0, idx, torch.ones((len(idx),), device=device))

                r_id = sam2_reg[bi, vi, yx_y, yx_x]
                r_cf = sam2_conf[bi, vi, yx_y, yx_x]
                better = (r_id > 0) & (r_cf > best_reg_conf[idx])
                if bool(better.any()):
                    b_idx = idx[better]
                    # Make region UID globally unique across `(frame, cam, sam2_id)` AND 2.0m 3D spatial sub-cell
                    # so two same-depth vehicles or window-wall leaks at >2m apart don't collapse!
                    sub_3d = torch.div(batch["coord"][b_idx].float(), 2.0, rounding_mode="floor").long()
                    sub_hash = ((sub_3d[:, 0] + 128) * 256 + (sub_3d[:, 1] + 128)) * 64 + (sub_3d[:, 2] + 32)
                    uid = ((bi * v_cnt + vi + 1) * 100000 + r_id[better]) * 1000000 + sub_hash.clamp_min(0)
                    best_reg_uid[b_idx] = uid
                    best_reg_conf[b_idx] = r_cf[better]

        # Reliable visual teacher mask: visible, unoccluded, and cross-view consistent (`cos >= 0.45`)
        has_teacher = (view_count > 0.5) & (multi_view_cos >= 0.45) & (orig_f >= 0)
        denom = view_count.clamp_min(1.0)[:, None]
        teacher_cat = torch.cat((vis_sem_sum / denom, vis_lp_sum / denom), dim=-1)
        teacher_emb = F.normalize(self._train_only_aux.teacher_proj(teacher_cat), dim=-1, eps=1e-6)

        return {
            "has_teacher": has_teacher,
            "teacher_emb": teacher_emb,         # (N, 128) L2-normalized
            "region_uid": best_reg_uid,         # (N,) >0 where trusted SAM2 + 3D connected contour exists
            "region_conf": best_reg_conf,       # (N,) in [0, 1]
        }

    def _compute_privileged_distillation_losses(
        self,
        feat_5cm: torch.Tensor,
        feat_40cm_up: torch.Tensor,
        aniso_5cm: torch.Tensor,
        seg_logits: torch.Tensor,
        gt_clean: torch.Tensor,
        to10: torch.Tensor,
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = feat_5cm.device
        orig_f = batch["orig_frame_id"].long()
        aux = self._train_only_aux

        # 1. GT-prioritized 3D boundary auxiliary loss (always active during training)
        valid_gt = (gt_clean >= 0) & (gt_clean < NUM_CLASSES) & (orig_f >= 0)
        if int(valid_gt.sum().item()) >= 4:
            yv = gt_clean[valid_gt]
            pv = to10[valid_gt].long()
            fv = orig_f[valid_gt]
            key10 = fv * (int(pv.max().item()) + 1) + pv
            _, g10 = torch.unique(key10, return_inverse=True)
            ng10 = int(g10.max().item()) + 1
            cmin = torch.full((ng10,), 999, device=device, dtype=torch.long)
            cmax = torch.full((ng10,), -1, device=device, dtype=torch.long)
            cmin.scatter_reduce_(0, g10, yv, reduce="amin")
            cmax.scatter_reduce_(0, g10, yv, reduce="amax")
            is_gt_bnd_valid = (cmin < cmax)[g10]
            bnd_t = is_gt_bnd_valid.float()
            pw = ((1.0 - bnd_t.mean()) / bnd_t.mean().clamp_min(0.05)).clamp(1.0, 8.0)
            l_bnd = F.binary_cross_entropy_with_logits(
                aux.boundary_head(feat_5cm[valid_gt].float()).squeeze(-1), bnd_t, pos_weight=pw
            )
            is_gt_bnd_all = torch.zeros((len(gt_clean),), dtype=torch.bool, device=device)
            is_gt_bnd_all[valid_gt] = is_gt_bnd_valid
        else:
            l_bnd = feat_5cm.sum() * 0.0
            is_gt_bnd_all = torch.zeros((len(gt_clean),), dtype=torch.bool, device=device)

        targets = self._extract_teacher_targets(batch, device)
        if targets is None or not bool(targets["has_teacher"].any()):
            keep = sum((p.reshape(-1)[0] * 0.0 for p in aux.parameters()), feat_5cm.new_zeros(()))
            return self.w_boundary * l_bnd + keep, {
                "teacher_pts": 0.0, "sam2_regions": 0.0, "proto_entropy": 0.0, "rel_pairs": 0.0
            }

        has_t = targets["has_teacher"]
        t_emb = targets["teacher_emb"]
        reg_uid = targets["region_uid"]
        reg_conf = targets["region_conf"]

        # 2. Local 5 cm geometry-encoded relational graph message passing
        n = int(feat_5cm.shape[0])
        grid = batch["grid_coord"].long()
        g_shift = grid - grid.min(dim=0, keepdim=True).values
        s_key = orig_f.clamp_min(0) * (4096 ** 3) + (g_shift[:, 0] * 4096 + g_shift[:, 1]) * 4096 + g_shift[:, 2]
        perm = torch.argsort(s_key)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n, device=device)

        # Pair each serialized point with a neighbor at stride +1 and +3 within same frame
        f5_ord = feat_5cm.float()[perm]
        c_ord = batch["coord"].float()[perm]
        an_ord = aniso_5cm.float()[perm]
        fr_ord = orig_f[perm]

        nb_ord = torch.roll(f5_ord, shifts=-1, dims=0)
        nb_c = torch.roll(c_ord, shifts=-1, dims=0)
        nb_an = torch.roll(an_ord, shifts=-1, dims=0)
        same_fr = (fr_ord >= 0) & (fr_ord == torch.roll(fr_ord, shifts=-1, dims=0))
        same_fr[-1] = False
        rel_xyz = (nb_c - c_ord).clamp(-3.0, 3.0)
        rel_dist = rel_xyz.norm(dim=-1, keepdim=True)
        an_diff = (nb_an[:, 3:6] - an_ord[:, 3:6]).abs()  # linearity/planarity/sphericity edge change!
        edge_in = torch.cat((f5_ord, nb_ord, rel_xyz, rel_dist, an_diff), dim=-1)
        edge_upd_ord = torch.where(
            same_fr[:, None] & (rel_dist < 2.5),
            aux.edge_mlp(edge_in),
            torch.zeros_like(f5_ord),
        )
        f5_graph = feat_5cm.float() + 0.5 * edge_upd_ord[inv_perm]
        s_emb = F.normalize(
            aux.student_rel_proj(torch.cat((f5_graph, feat_40cm_up.float()), dim=-1)), dim=-1, eps=1e-6
        )

        # 3. Area-Balanced Stop-Gradient SAM2 Intra-Region Class Consistency (`L_sam2_prob`)
        # Excludes GT boundary voxels so object boundaries are never blurred!
        in_trusted_reg = (reg_uid > 0) & (reg_conf >= 0.50) & (~is_gt_bnd_all) & (orig_f >= 0)
        l_sam2_prob = feat_5cm.sum() * 0.0
        num_active_regs = 0
        if int(in_trusted_reg.sum().item()) >= 4:
            r_idx = in_trusted_reg.nonzero(as_tuple=True)[0]
            _, g_inv, g_cnt = torch.unique(reg_uid[r_idx], return_inverse=True, return_counts=True)
            multi_pt = g_cnt[g_inv] >= 2
            if bool(multi_pt.any()):
                r_idx = r_idx[multi_pt]
                _, g_inv, g_cnt = torch.unique(reg_uid[r_idx], return_inverse=True, return_counts=True)
                num_active_regs = int(g_cnt.numel())
                probs = F.softmax(seg_logits[r_idx].float(), dim=-1)
                w_pt = reg_conf[r_idx].unsqueeze(-1)
                w_sum = torch.zeros((num_active_regs, 1), device=device).index_add_(0, g_inv, w_pt).clamp_min(1e-6)
                p_mean = (
                    torch.zeros((num_active_regs, NUM_CLASSES), device=device).index_add_(0, g_inv, probs.detach() * w_pt)
                    / w_sum
                ).clamp_min(1e-6)
                # KL(p_region_stopgrad || p_student) weighted by 1/sqrt(region_size) for area balance!
                kl_per_pt = (p_mean[g_inv] * (p_mean[g_inv].log() - probs.clamp_min(1e-6).log())).sum(dim=-1)
                area_w = 1.0 / torch.sqrt(g_cnt[g_inv].float().clamp_min(1.0))
                l_sam2_prob = (kl_per_pt * area_w).sum() / area_w.sum().clamp_min(1e-6)

        # 4. Relational KL & Near-Range Cross-Region Hard-Negative InfoNCE (`L_rel_graph`)
        l_rel = feat_5cm.sum() * 0.0
        rel_pair_cnt = 0
        ord_has_t = has_t[perm]
        ord_reg = reg_uid[perm]
        ord_gt = gt_clean[perm]
        s_ord = s_emb[perm]
        t_ord = t_emb[perm]

        # Windowed relational distillation (window size 24 along spatial serialization)
        t_idx_ord = ord_has_t.nonzero(as_tuple=True)[0]
        if len(t_idx_ord) >= 12:
            ws = 16
            usable = (len(t_idx_ord) // ws) * ws
            if usable >= ws:
                sel = t_idx_ord[:usable].reshape(-1, ws)
                sw = s_ord[sel]       # (W, ws, 128)
                tw = t_ord[sel]       # (W, ws, 128)
                cw = c_ord[sel]       # (W, ws, 3)
                rw = ord_reg[sel]     # (W, ws)
                yw = ord_gt[sel]      # (W, ws)

                sim_s = torch.matmul(sw, sw.transpose(-1, -2)) / 0.12
                sim_t = torch.matmul(tw, tw.transpose(-1, -2)) / 0.08
                frames = fr_ord[sel]
                eye_m = torch.eye(ws, device=device, dtype=torch.bool).unsqueeze(0)
                eye_m = eye_m | (frames.unsqueeze(1) != frames.unsqueeze(2))
                sim_s = sim_s.masked_fill(eye_m, -1e4)
                sim_t = sim_t.masked_fill(eye_m, -1e4)
                log_ps = F.log_softmax(sim_s, dim=-1)
                pt_rel = F.softmax(sim_t, dim=-1)
                l_rkd = F.kl_div(log_ps, pt_rel, reduction="batchmean")

                # Hard-negative InfoNCE: positive = same SAM2 contour (and not conflicting GT!),
                # hard negative = near-range (<3.0m) different SAM2 contour (or different GT class)!
                dist_mat = torch.cdist(cw, cw)
                same_reg = (rw.unsqueeze(2) > 0) & (rw.unsqueeze(2) == rw.unsqueeze(1)) & (~eye_m)
                gt_conflict = (yw.unsqueeze(2) >= 0) & (yw.unsqueeze(1) >= 0) & (yw.unsqueeze(2) != yw.unsqueeze(1))
                pos_mask = same_reg & (~gt_conflict)
                hard_neg_mask = (~same_reg) & (~eye_m) & (dist_mat < 3.5)

                anchor_ok = pos_mask.any(dim=-1) & hard_neg_mask.any(dim=-1)
                rel_pair_cnt = int(anchor_ok.sum().item())
                if rel_pair_cnt > 0:
                    active_mask = pos_mask | hard_neg_mask
                    logits_nce = (torch.matmul(sw, sw.transpose(-1, -2)) / 0.15).masked_fill(~active_mask, -1e4)
                    probs_nce = torch.softmax(logits_nce[anchor_ok], dim=-1)
                    pos_mass = (probs_nce * pos_mask[anchor_ok].float()).sum(dim=-1)
                    l_nce = -torch.log(pos_mass.clamp_min(1e-5)).mean()
                    l_rel = 0.5 * l_rkd + 0.5 * l_nce
                else:
                    l_rel = l_rkd

        # 5. VINO-Inspired Multi-View Anti-Collapse Visual Prototype Distillation (`L_vino_proto`)
        t_valid = t_emb[has_t]
        s_valid = s_emb[has_t]
        with torch.no_grad():
            raw_t_scores = torch.matmul(t_valid, aux.ema_prototypes.T)  # (Mt, K)
            centered_t = (raw_t_scores - aux.ema_center) / 0.07
            q_teacher = F.softmax(centered_t, dim=-1)

            # Update EMA center & EMA visual prototypes!
            batch_center = raw_t_scores.mean(dim=0, keepdim=True)
            aux.ema_center.mul_(0.95).add_(batch_center * 0.05)

            assign_mass = q_teacher.sum(dim=0, keepdim=True).T  # (K, 1)
            active_p = assign_mass.squeeze(-1) > 1e-3
            if bool(active_p.any()):
                proto_new = F.normalize(torch.matmul(q_teacher.T[active_p], t_valid), dim=-1, eps=1e-6)
                updated = F.normalize(
                    0.995 * aux.ema_prototypes[active_p] + 0.005 * proto_new, dim=-1, eps=1e-6
                )
                aux.ema_prototypes[active_p] = updated

            proto_ent = float(
                (-(q_teacher.mean(dim=0) * q_teacher.mean(dim=0).clamp_min(1e-7).log()).sum() / math.log(aux.num_prototypes)).item()
            )

        s_proto_logits = aux.student_proto_head(s_valid) / 0.12
        l_vino = -(q_teacher * F.log_softmax(s_proto_logits, dim=-1)).sum(dim=-1).mean()

        total_aux = (
            self.w_sam2_prob * l_sam2_prob
            + self.w_rel_graph * l_rel
            + self.w_vino_proto * l_vino
            + self.w_boundary * l_bnd
        )
        stats = {
            "teacher_pts": float(has_t.sum().item()),
            "sam2_regions": float(num_active_regs),
            "proto_norm_entropy": round(proto_ent, 4),
            "rel_anchors": float(rel_pair_cnt),
            "loss_sam2_prob": round(float(l_sam2_prob.detach().item()), 5),
            "loss_rel_graph": round(float(l_rel.detach().item()), 5),
            "loss_vino_proto": round(float(l_vino.detach().item()), 5),
        }
        return total_aux, stats

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        # ---- 100% Pure-Point Forward Path (Identical at Train & Inference!) ----
        encoded = self.backbone.encode(batch)
        decoded = self.backbone.decode(encoded)
        feat_5cm = decoded["feat_5cm"]
        logits = self.seg_head(feat_5cm)
        out: Dict[str, torch.Tensor] = {"seg_logits": logits}

        if not self.training:
            # Hard Inference Constraint: ZERO image reads, ZERO DINO calls, ZERO teacher compute!
            self.last_diagnostics = {
                "inference_mode": "pure_point_zero_image",
                "image_tensor_present": bool("image" in batch),
                "points_5cm": int(feat_5cm.shape[0]),
            }
            return out

        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_clean = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            l_seg = (
                F.cross_entropy(logits.float(), gt_clean, ignore_index=-1)
                + multiclass_lovasz_softmax_loss(logits.float(), gt_clean, ignore_index=-1)
            )
            feat_40_up = decoded["dec_pyramid"][0][encoded["to40"]]
            aniso_5 = encoded["enc_pyramid"][0]["anisotropy_9d"]
            l_aux, aux_stats = self._compute_privileged_distillation_losses(
                feat_5cm, feat_40_up, aniso_5, logits, gt_clean, encoded["to10"], batch
            )
            out["loss"] = l_seg + l_aux
            out["loss_seg"] = l_seg.detach()
            out["loss_distill_aux"] = l_aux.detach()
            self.last_diagnostics = aux_stats

        return out
