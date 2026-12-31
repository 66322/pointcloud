"""E02+ Deep Harmonized & Geometry-Guided Multimodal Segmentation Architecture.

Synthesizes empirical root-cause diagnostics from E01 (`82.56%`), E02 (`81.17%`), and S2/S3_01 (`78.20%` /
`80.97%` with `point_head` dropping to `70.42%`) with four principled cross-modal mechanisms:

1. Backbone Locality & Dual-Track Isolation (Fixes Pure-Point Degradation):
   - Uses true 3D bit-interleaved Morton Z-order + cyclic shifted-window `LitePT-S*` (`encode_morton_3d`);
   - Strict `.detach()` one-way gradient valve + dedicated multi-scale fusion decoder + explicit
     active-mask-only visual linear layers (`0.0` bias drift on blind points, bit-exact `0-Cam` equivalence).

2. Scale-Footprint & Asynchrony-Harmonized Alignment (*IAL*, ICML + *Cross-Modal Semantic Transfer*):
   - Works with `PieMix` azimuth-synchronized 3D+2D sector augmentation (`fast_data.py`) to eliminate
     augmentation-induced 3D-2D physical occlusion conflicts;
   - Computes physical voxel-to-pixel footprint scale embeddings `log(fx * s_voxel / (Z_cam * P))` (*IAL* GTF)
     and widens horizontal search tolerances for rotating-LiDAR intra-spin shutter time offsets `delta_t`.

3. Unified Spatial-Geometric Perception Matching (*2D3D-SPMatch*):
   - Replaces raw cross-modal `(q_3D · k_2D)` texture-geometry dot products with a shared 2D-plane
     Spatial-Geometric Intermediate Representation (`SGE`): rasterized 3D depth-edge & camera-frame
     surface-normal maps self-supervise a lightweight 2D Spatial Geometric Encoder (`img_sge_net`),
     matching 3D points to 2D candidates in a homogeneous geometric structure space;
   - Enforces 3D local-surface rigid displacement smoothness (`L_rigidity`) and exact calibration
     perturbation displacement recovery (`L_disp_gt`).

4. 4-Source Reliability & 3-Level Hierarchical 3D Geometric Guidance (*GeoGuide*, CVPR 2026):
   - Disentangles Z-buffer occlusion, SGE geometric mismatch, image glare/blur degradation, and an
     independent Pure-2D Semantic Head's predictive entropy `H_2D` into unified reliability `r_i`;
   - Level 1 (3D Superpoint Uncertainty Denoising): Purifies noisy/reflective 2D tokens within
     regime- and normal-consistent 3D geometric superpoints so 3D geometry overrules 2D outliers;
   - Level 2 (Connected-Surface Completeness Transfer): Propagates purified semantics across shifted
     3D Morton windows at `40 cm` (`1.5 - 3.5 m`) to BOTH out-of-frustum blind points and in-frustum
     occluded/asynchronous points `(1 - r_i)`, fenced by the Virtual-BEV object-ground regime barrier;
   - Level 3 (Viewpoint-Invariant Geometry-Calibrated Prototypes): Uncertainty- & consensus-filtered
     16-class EMA prototypes guide 3D representation structure without injecting 2D viewpoint drift,
     paired with Counterfactual Gate BCE & Do-No-Harm margin protection.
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

from geometry_ops import multiclass_lovasz_softmax_loss  # noqa: E402
from experiments.next_stage.common.litept_backbone import (  # noqa: E402
    BatchedPointROPEWindowBlock,
    MultiScaleLitePTBackbone,
    encode_morton_3d,
    frame_windows,
)
from experiments.next_stage.runtime.fast_data import NUM_CLASSES  # noqa: E402
from experiments.next_stage.runtime.gpu_env import MultiLayerFrozenDINOv2  # noqa: E402
from experiments.next_stage.stage3_litept_region_ditr.models import (  # noqa: E402
    FiLMGatedCrossModalBlock,
    build_slope_safe_depth_buffers,
    mix3d_safe_scale_pool,
)


def _estimate_cell_normals_and_shape(
    coord: torch.Tensor,
    orig_frame: torch.Tensor,
    cell_m: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized O(N) covariance normal & planarity/linearity estimator at resolution `cell_m`."""
    n = int(coord.shape[0])
    device = coord.device
    p = coord.float()
    safe_f = torch.where(orig_frame >= 0, orig_frame, torch.arange(n, device=device) + 10000)
    gc = torch.floor((p + 64.0) / float(cell_m)).long()
    keys = torch.cat((safe_f[:, None], gc), dim=1)
    _, inv, cnt = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    m = int(cnt.numel())
    cnt_f = cnt.float().clamp_min(1.0)[:, None]

    cent = torch.zeros((m, 3), device=device, dtype=torch.float32).index_add_(0, inv, p) / cnt_f
    diff = p - cent[inv]
    outer = (diff.unsqueeze(2) * diff.unsqueeze(1)).reshape(n, 9)
    cov = (torch.zeros((m, 9), device=device, dtype=torch.float32).index_add_(0, inv, outer) / cnt_f).reshape(m, 3, 3)
    cov = cov + 1e-5 * torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)

    eigvals, eigvecs = torch.linalg.eigh(cov)
    l1 = eigvals[:, 0].clamp_min(1e-7)
    l2 = eigvals[:, 1].clamp_min(1e-7)
    l3 = eigvals[:, 2].clamp_min(1e-7)
    ok = cnt >= 3

    nrm_cell = F.normalize(eigvecs[:, :, 0], dim=-1, eps=1e-6)
    lin_cell = ((l3 - l2) / l3).clamp(0.0, 1.0)
    pln_cell = ((l2 - l1) / l3).clamp(0.0, 1.0)
    return nrm_cell[inv], pln_cell[inv], lin_cell[inv], ok[inv]


@torch.no_grad()
def compute_virtual_multiview_boundary_cues(
    sensor_coord: torch.Tensor,
    aug_coord: torch.Tensor,
    anisotropy_9d: Optional[torch.Tensor],
    orig_frame_id: torch.Tensor,
    *,
    bev_cell_m: float = 0.40,
    superpoint_cell_m: float = 0.25,
    window_k: int = 16,
) -> Dict[str, torch.Tensor]:
    """Compute sensor-oriented multi-scale 3D normals, Virtual Top-Down BEV / Oblique Grazing Boundary cues,
    and regime- & normal-consistent 3D Geometric Superpoint IDs (*GeoGuide* Level 1).

    Note: `anisotropy_9d` in `litept_backbone.py` stores `[rel(3), lin, pln, sph, |n_z|, rel_z, log_r]`,
    NOT 3D normal vectors in `[6:9]`. When explicit 3D normals are not supplied, we estimate true
    multi-scale (`30cm` fine + `90cm` sparse-far fallback) ego-oriented 3D normals directly!
    """
    n = int(sensor_coord.shape[0])
    device = sensor_coord.device
    if n == 0:
        z1 = torch.zeros((0, 1), device=device, dtype=torch.float32)
        z3 = torch.zeros((0, 3), device=device, dtype=torch.float32)
        zi = torch.zeros((0,), device=device, dtype=torch.long)
        return {
            "h_above_ground": z1,
            "bev_z_span": z1,
            "ground_prob": z1,
            "virtual_occ_jump": z1,
            "normal_sensor": z3,
            "normal_aug": z3,
            "planarity": z1,
            "linearity": z1,
            "superpoint_id": zi,
        }

    sc = sensor_coord.float()
    ac = aug_coord.float()
    orig_f = orig_frame_id.long().clamp_min(0)

    # 1. True 3D Oriented Surface Normals (30cm fine + 90cm sparse-far fallback; or explicit unit normal override in tests)
    has_explicit_unit_nrm = False
    if anisotropy_9d is not None and anisotropy_9d.shape[1] >= 9:
        cand_n = anisotropy_9d[:, 6:9].float()
        norms_sq = (cand_n * cand_n).sum(dim=-1)
        # Detect if caller explicitly passed 3D unit normals in cols 6:9 (e.g. unit tests) vs LitePT log_r
        if bool(((norms_sq > 0.92) & (norms_sq < 1.08)).all()):
            has_explicit_unit_nrm = True

    if has_explicit_unit_nrm and anisotropy_9d is not None:
        nrm_s = F.normalize(anisotropy_9d[:, 6:9].float(), dim=-1, eps=1e-6)
        nrm_a = nrm_s.clone()
        planarity = anisotropy_9d[:, 4].float().clamp(0.0, 1.0)
        linearity = anisotropy_9d[:, 3].float().clamp(0.0, 1.0)
    else:
        n_fine_s, pln_f, lin_f, ok_f = _estimate_cell_normals_and_shape(sc, orig_frame_id, 0.30)
        n_coarse_s, pln_c, lin_c, ok_c = _estimate_cell_normals_and_shape(sc, orig_frame_id, 0.95)
        default_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32).expand(n, 3)
        nrm_s = torch.where(ok_f[:, None], n_fine_s, torch.where(ok_c[:, None], n_coarse_s, default_up))
        planarity = torch.where(ok_f, pln_f, torch.where(ok_c, pln_c, torch.full_like(pln_f, 0.5)))
        linearity = torch.where(ok_f, lin_f, torch.where(ok_c, lin_c, torch.zeros_like(lin_f)))

        # Remove eigenvector ±1 sign ambiguity: orient normal toward ego LiDAR origin (or +Z on flat ground)!
        toward_ego = -(sc[:, 0] * nrm_s[:, 0] + sc[:, 1] * nrm_s[:, 1] + (sc[:, 2] - 1.8) * nrm_s[:, 2])
        flip_s = torch.where(nrm_s[:, 2].abs() > 0.75, nrm_s[:, 2] < 0.0, toward_ego < 0.0)
        nrm_s = torch.where(flip_s[:, None], -nrm_s, nrm_s)

        if torch.equal(sc, ac):
            nrm_a = nrm_s
        else:
            n_fine_a, _, _, ok_fa = _estimate_cell_normals_and_shape(ac, orig_frame_id, 0.30)
            n_coarse_a, _, _, ok_ca = _estimate_cell_normals_and_shape(ac, orig_frame_id, 0.95)
            nrm_a = torch.where(ok_fa[:, None], n_fine_a, torch.where(ok_ca[:, None], n_coarse_a, default_up))
            toward_ego_a = -(ac[:, 0] * nrm_a[:, 0] + ac[:, 1] * nrm_a[:, 1] + (ac[:, 2] - 1.8) * nrm_a[:, 2])
            flip_a = torch.where(nrm_a[:, 2].abs() > 0.75, nrm_a[:, 2] < 0.0, toward_ego_a < 0.0)
            nrm_a = torch.where(flip_a[:, None], -nrm_a, nrm_a)

    # 2. Virtual Top-Down Orthographic BEV Camera (`1.2m` slope-adaptive ground reference + `0.4m` column span)
    gx_c = torch.floor((sc[:, 0] + 64.0) / float(bev_cell_m)).long().clamp(0, 511)
    gy_c = torch.floor((sc[:, 1] + 64.0) / float(bev_cell_m)).long().clamp(0, 511)
    key_40 = (orig_f * 512 + gx_c) * 512 + gy_c
    _, inv_40 = torch.unique(key_40, return_inverse=True)
    m40 = int(inv_40.max().item()) + 1

    z_val = sc[:, 2]
    z_min_40 = torch.full((m40,), 1e4, device=device, dtype=torch.float32)
    z_max_40 = torch.full((m40,), -1e4, device=device, dtype=torch.float32)
    z_min_40.scatter_reduce_(0, inv_40, z_val, reduce="amin", include_self=True)
    z_max_40.scatter_reduce_(0, inv_40, z_val, reduce="amax", include_self=True)

    gx_g = torch.div(gx_c, 3, rounding_mode="floor")
    gy_g = torch.div(gy_c, 3, rounding_mode="floor")
    key_120 = (orig_f * 256 + gx_g) * 256 + gy_g
    _, inv_120 = torch.unique(key_120, return_inverse=True)
    m120 = int(inv_120.max().item()) + 1
    z_ground_120 = torch.full((m120,), 1e4, device=device, dtype=torch.float32)
    z_ground_120.scatter_reduce_(0, inv_120, z_val, reduce="amin", include_self=True)

    h_above_ground = (z_val - z_ground_120[inv_120]).clamp(0.0, 6.0)
    bev_z_span = (z_max_40[inv_40] - z_min_40[inv_40]).clamp(0.0, 6.0)

    nz_abs = nrm_s[:, 2].abs().clamp(0.0, 1.0)
    ground_prob = (
        torch.sigmoid((0.24 - h_above_ground) / 0.06)
        * torch.sigmoid((nz_abs - 0.78) / 0.07)
        * (0.5 + 0.5 * planarity)
    ).clamp(0.0, 1.0)

    # 3. CamPoint-inspired Multi-Angle Virtual Grazing Visibility Jump inside TRUE 3D Morton window
    k = min(int(window_k), n)
    if k <= 1:
        occ_jump = torch.zeros((n, 1), device=device, dtype=torch.float32)
    else:
        g_10cm = torch.floor((sc - sc.min(dim=0, keepdim=True).values) / 0.10).long()
        skey = encode_morton_3d(g_10cm, orig_f, axis_order=0, shift_cells=0)
        perm, inv_perm, valid_w = frame_windows(skey, orig_f, k)
        sc_w = sc[perm].reshape(-1, k, 3)
        nrm_w = nrm_s[perm].reshape(-1, k, 3)

        dxy = (sc_w[:, :, None, :2] - sc_w[:, None, :, :2]).norm(dim=-1)
        dz = (sc_w[:, :, None, 2] - sc_w[:, None, :, 2]).abs()
        grazing_slope = torch.tanh(dz / (dxy + 0.06))
        normal_jump = (1.0 - (nrm_w[:, :, None, :] * nrm_w[:, None, :, :]).sum(dim=-1).abs()).clamp(0.0, 1.0)
        close_nb = (dxy < 0.70) & valid_w[:, None, :]
        edge_pair = torch.where(close_nb, 0.55 * grazing_slope + 0.45 * normal_jump, torch.zeros_like(dxy))
        occ_jump = edge_pair.amax(dim=-1).reshape(-1)[inv_perm].clamp(0.0, 1.0)[:, None]

    # 4. GeoGuide Level-1 3D Geometric Superpoints: 25cm grid x Ground/Object Regime x 6 Principal Normal Directions
    sp_xyz = torch.floor((sc + 64.0) / float(superpoint_cell_m)).long().clamp(0, 1023)
    is_gnd = (ground_prob.squeeze(-1) >= 0.50).long()
    dom_axis = nrm_s.abs().argmax(dim=-1)  # 0, 1, 2
    dom_sign = (nrm_s.gather(1, dom_axis[:, None]).squeeze(-1) >= 0.0).long()
    nrm_bucket = dom_axis * 2 + dom_sign  # 0..5
    sp_bucket = is_gnd * 6 + nrm_bucket   # 0..11 (strictly separates road from adjacent car tire!)
    sp_raw_key = (((orig_f * 12 + sp_bucket) * 1024 + sp_xyz[:, 0]) * 1024 + sp_xyz[:, 1]) * 1024 + sp_xyz[:, 2]
    _, superpoint_id = torch.unique(sp_raw_key, return_inverse=True)

    return {
        "h_above_ground": h_above_ground[:, None],
        "bev_z_span": bev_z_span[:, None],
        "ground_prob": ground_prob[:, None],
        "virtual_occ_jump": occ_jump,
        "normal_sensor": nrm_s,
        "normal_aug": nrm_a,
        "planarity": planarity[:, None],
        "linearity": linearity[:, None],
        "superpoint_id": superpoint_id,
    }


@torch.no_grad()
def build_projected_3d_sge_maps(
    z_cam: torch.Tensor,
    uv_px: torch.Tensor,
    valid_pv: torch.Tensor,
    orig_frame: torch.Tensor,
    normal_aug: torch.Tensor,
    cam_to_aug: torch.Tensor,
    batch_size: int,
    grid_hw: Tuple[int, int],
    patch_size: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize 3D Z-buffers AND 2D3D-SPMatch Projected 3D Spatial-Geometry Map `G_{3D->2D}`.

    Returns:
        z_1x3, z_3x3, cnt_3x3: `(B*V, 1, Ht, Wt)` slope-safe depth buffers
        g3d_map: `(B*V, 5, Ht, Wt)` `[grad_z_u, grad_z_v, n_cam_x, n_cam_y, n_cam_z]`
        g3d_valid: `(B*V, 1, Ht, Wt)` float mask of cleanly supported LiDAR patches
    """
    z_1x3, z_3x3, cnt_3x3 = build_slope_safe_depth_buffers(
        z_cam, uv_px, valid_pv, orig_frame, batch_size, grid_hw, patch_size
    )
    n_pts, v_cnt = valid_pv.shape
    ht, wt = int(grid_hw[0]), int(grid_hw[1])
    device = z_cam.device
    bv_total = batch_size * v_cnt
    total_cells = bv_total * ht * wt

    gx = (uv_px[..., 0] / float(patch_size)).floor().long()
    gy = (uv_px[..., 1] / float(patch_size)).floor().long()
    ok = (
        valid_pv
        & (orig_frame[:, None] >= 0)
        & (z_cam > 0.1)
        & (gx >= 0) & (gx < wt)
        & (gy >= 0) & (gy < ht)
    )

    z_cell = torch.full((total_cells,), float("inf"), device=device, dtype=torch.float32)
    n_acc = torch.zeros((total_cells, 3), device=device, dtype=torch.float32)
    c_acc = torch.zeros((total_cells, 1), device=device, dtype=torch.float32)

    if bool(ok.any()):
        p_idx, v_idx = ok.nonzero(as_tuple=True)
        f_idx = orig_frame[p_idx]
        bv_idx = f_idx * v_cnt + v_idx
        c_idx = (bv_idx * ht + gy[p_idx, v_idx]) * wt + gx[p_idx, v_idx]
        z_sub = z_cam[p_idx, v_idx].float()
        z_cell.scatter_reduce_(0, c_idx, z_sub, reduce="amin", include_self=True)

        # Rotate augmented 3D surface normal into camera coordinate frame: R_aug2cam = R_cam2aug^T
        # Note: cam_to_aug[:3, :3] includes isotropic scale (0.9..1.1), so normalize after R^T!
        r_c2a = cam_to_aug[f_idx, v_idx, :3, :3].float()  # (K, 3, 3)
        n_sub = normal_aug[p_idx].float().unsqueeze(-1)    # (K, 3, 1)
        n_cam = F.normalize(torch.bmm(r_c2a.transpose(1, 2), n_sub).squeeze(-1), dim=-1, eps=1e-6)
        # Weight closer foreground surface normals higher so background occluded echoes don't pollute patch normal
        w_fg = (1.0 / z_sub.clamp_min(1.0))[:, None]
        n_acc.index_add_(0, c_idx, n_cam * w_fg)
        c_acc.index_add_(0, c_idx, w_fg)

    has_pt = (c_acc > 1e-5).reshape(bv_total, 1, ht, wt)
    n_map = F.normalize(n_acc.reshape(bv_total, ht, wt, 3).permute(0, 3, 1, 2), dim=1, eps=1e-6)
    n_map = torch.where(has_pt, n_map, torch.zeros_like(n_map))

    z_map = torch.where(torch.isfinite(z_cell), z_cell, torch.zeros_like(z_cell)).reshape(bv_total, 1, ht, wt)
    z_pad = F.pad(z_map, (1, 1, 1, 1), mode="replicate")
    h_pad = F.pad(has_pt.float(), (1, 1, 1, 1), mode="constant", value=0.0)

    tol_map = 0.35 + 0.03 * z_map.clamp_min(1.0)
    ok_u = (h_pad[:, :, 1:-1, 2:] > 0.5) & (h_pad[:, :, 1:-1, :-2] > 0.5) & has_pt
    ok_v = (h_pad[:, :, 2:, 1:-1] > 0.5) & (h_pad[:, :, :-2, 1:-1] > 0.5) & has_pt
    grad_u = torch.where(ok_u, torch.tanh((z_pad[:, :, 1:-1, 2:] - z_pad[:, :, 1:-1, :-2]) / tol_map), torch.zeros_like(z_map))
    grad_v = torch.where(ok_v, torch.tanh((z_pad[:, :, 2:, 1:-1] - z_pad[:, :, :-2, 1:-1]) / (2.0 * tol_map)), torch.zeros_like(z_map))

    g3d_map = torch.cat((grad_u, grad_v, n_map), dim=1)  # (B*V, 5, Ht, Wt)
    return z_1x3, z_3x3, cnt_3x3, g3d_map, has_pt.float()


class SpatialGeometricPerceptionMatcher(nn.Module):
    """2D3D-SPMatch Unified Spatial-Geometric Matcher + IAL Scale-Footprint GTF + 3D Rigidity Smoothness."""

    def __init__(
        self,
        pt_query_dim: int,
        dino_dim: int = 1024,
        *,
        sge_dim: int = 48,
        app_dim: int = 48,
        detail_dim: int = 128,
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.sge_dim = int(sge_dim)
        self.app_dim = int(app_dim)
        self.detail_dim = int(detail_dim)

        # High-frequency edge & structure projection from DINOv2 intermediate layers (12 & 18)
        self.detail_proj = nn.Sequential(
            nn.Conv2d(self.dino_dim * 2, self.detail_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, self.detail_dim),
            nn.GELU(),
        )
        self.lowpass_proj = nn.Sequential(
            nn.Conv2d(self.dino_dim, 32, kernel_size=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )

        # 2D3D-SPMatch: 2D Spatial Geometric Encoder (`img_sge_trunk` -> `pred_geom_2d (5)` & `sge_emb_2d (48)`)
        self.img_sge_trunk = nn.Sequential(
            nn.Conv2d(self.detail_dim + 32 + 4, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.img_sge_geom_head = nn.Conv2d(64, 5, kernel_size=1)  # [grad_u, grad_v, nx, ny, nz]
        self.img_sge_emb_head = nn.Conv2d(64, self.sge_dim, kernel_size=1, bias=False)

        # 2D3D-SPMatch: 3D Point Spatial Geometric Encoder (`9D pure camera-frame geometry` -> `sge_emb_3d (48)`)
        self.pt_sge_net = nn.Sequential(
            nn.Linear(9, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, self.sge_dim, bias=False),
        )

        # Damped semantic-appearance tie-breaker (bounded with tanh so texture never overrides geometry!)
        self.app_q = nn.Sequential(nn.LayerNorm(pt_query_dim), nn.Linear(pt_query_dim, self.app_dim, bias=False))
        self.app_k = nn.Conv2d(self.dino_dim, self.app_dim, kernel_size=1, bias=False)

        # Explicit geometric & scale compatibility scorer
        self.geom_scorer = nn.Sequential(
            nn.Linear(11, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # 10th Null / Occlusion-Asynchrony Reject Slot
        self.null_scorer = nn.Sequential(
            nn.Linear(8, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        # IAL GTF: Physical voxel-to-pixel footprint scale gate `[rho_5cm, rho_40cm]` -> `[lowpass_mix, detail_gain]`
        self.scale_gtf_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 2),
        )
        self.log_temp = nn.Parameter(torch.tensor(0.0))

        dirs = [
            (0.0, 0.0),
            (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0),
            (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0),
        ]
        self.register_buffer("cand_dirs", torch.tensor(dirs, dtype=torch.float32), persistent=False)
        self.last_diagnostics: Dict[str, Any] = {}

    def forward(
        self,
        pt_query_feat: torch.Tensor,
        dino_out: Dict[str, Any],
        batch: Dict[str, Any],
        mv_cues: Dict[str, torch.Tensor],
        *,
        enable_sge_spmatch: bool = True,
    ) -> Dict[str, torch.Tensor]:
        n_pts = int(pt_query_feat.shape[0])
        device = pt_query_feat.device
        sem_map = dino_out.get("semantic")
        zero_loss = pt_query_feat.sum() * 0.0
        if sem_map is None or n_pts == 0:
            return {
                "vis_sem": torch.zeros((n_pts, self.dino_dim), device=device),
                "vis_detail": torch.zeros((n_pts, self.detail_dim), device=device),
                "reliability": torch.zeros((n_pts,), device=device),
                "has_reliable_vis": torch.zeros((n_pts,), dtype=torch.bool, device=device),
                "cos_incidence": torch.zeros((n_pts,), device=device),
                "multicam_agreement": torch.ones((n_pts,), device=device),
                "sge_agreement": torch.ones((n_pts,), device=device),
                "align_loss": zero_loss,
            }

        b, v_cnt, _, ht, wt = sem_map.shape
        patch_size = int(dino_out["patch_size"])
        orig_frame = batch["orig_frame_id"].long()
        cam_alive = batch["cam_alive"].bool()
        uv_px = batch["image_coord"].float()
        img_mask = batch["image_mask"].bool()
        z_cam = batch["camera_depth"].float()
        K_scaled = batch["K_scaled"].float()
        cam_to_aug = batch["cam_to_augmented"].float()
        aug_xyz = batch["coord"].float()
        normals_aug = mv_cues["normal_aug"].float()
        vit_map = batch["image_vitality"].float()

        if not enable_sge_spmatch:
            # Ablation-1 baseline: single-patch nearest lookup + last_valid camera
            uv_tok = (uv_px / float(patch_size)).floor().long()
            out_sem = torch.zeros((n_pts, self.dino_dim), device=device, dtype=torch.float32)
            out_det = torch.zeros((n_pts, self.detail_dim), device=device, dtype=torch.float32)
            has_v = torch.zeros((n_pts,), device=device, dtype=torch.bool)
            for bi in range(b):
                for vi in range(v_cnt):
                    if not bool(cam_alive[bi, vi]):
                        continue
                    ok = (
                        (orig_frame == bi) & img_mask[:, vi]
                        & (uv_tok[:, vi, 0] >= 0) & (uv_tok[:, vi, 0] < wt)
                        & (uv_tok[:, vi, 1] >= 0) & (uv_tok[:, vi, 1] < ht)
                    )
                    idx = ok.nonzero(as_tuple=True)[0]
                    if len(idx) > 0:
                        out_sem[idx] = sem_map[bi, vi].float()[:, uv_tok[idx, vi, 1], uv_tok[idx, vi, 0]].T
                        has_v[idx] = True
            self.last_diagnostics = {
                "null_reject_rate": 0.0,
                "mean_cos_incidence": 0.5,
                "mean_sge_agreement": 1.0,
                "overlap_agreement": 1.0,
            }
            return {
                "vis_sem": out_sem,
                "vis_detail": out_det,
                "reliability": has_v.float(),
                "has_reliable_vis": has_v,
                "cos_incidence": torch.full((n_pts,), 0.5, device=device),
                "multicam_agreement": torch.ones((n_pts,), device=device),
                "sge_agreement": torch.ones((n_pts,), device=device),
                "align_loss": zero_loss,
            }

        uv_patch = uv_px / float(patch_size) - 0.5
        clean_uv_patch = batch.get("clean_image_coord", uv_px).float() / float(patch_size) - 0.5
        clean_mask = batch.get("clean_image_mask", img_mask).bool()
        dt_abs = batch.get("delta_t", torch.zeros((n_pts, 1), device=device)).float().abs().squeeze(-1)

        valid_pv = (
            img_mask
            & (orig_frame >= 0)[:, None]
            & (z_cam > 0.1)
            & (uv_px[..., 0] >= 0.0) & (uv_px[..., 0] < float(wt * patch_size))
            & (uv_px[..., 1] >= 0.0) & (uv_px[..., 1] < float(ht * patch_size))
        )

        # Build Z-buffers AND 3D->2D Projected Spatial-Geometry Maps `g3d_map`
        z_1x3, z_3x3, cnt_3x3, g3d_map, g3d_valid = build_projected_3d_sge_maps(
            z_cam, uv_px, valid_pv, orig_frame, normals_aug, cam_to_aug, b, (ht, wt), patch_size
        )

        bv_total = b * v_cnt
        feat_dtype = sem_map.dtype if sem_map.dtype in (torch.float16, torch.bfloat16) else torch.float32
        sem_bv_f32 = sem_map.reshape(bv_total, self.dino_dim, ht, wt).float()
        lp_bv_f32 = dino_out["mid_lowpass"].reshape(bv_total, self.dino_dim, ht, wt).float()
        app_k_hw = self.app_k(sem_bv_f32).float()

        det_cat = torch.cat((dino_out["mid12_diff"], dino_out["mid18_diff"]), dim=2).reshape(
            bv_total, self.dino_dim * 2, ht, wt
        ).float()
        det_f32 = self.detail_proj(det_cat).float()
        lp_32 = self.lowpass_proj(lp_bv_f32).float()
        vit_bv = vit_map.reshape(bv_total, 4, ht, wt).float()

        # 2D Spatial Geometric Encoder (2D3D-SPMatch intermediate geometry space!)
        sge_2d_feat = self.img_sge_trunk(torch.cat((det_f32, lp_32, vit_bv), dim=1))
        raw_geom_2d = self.img_sge_geom_head(sge_2d_feat).float()
        pred_grad_2d = torch.tanh(raw_geom_2d[:, :2])
        pred_norm_2d = F.normalize(raw_geom_2d[:, 2:], dim=1, eps=1e-6)
        pred_geom_2d = torch.cat((pred_grad_2d, pred_norm_2d), dim=1)  # (B*V, 5, Ht, Wt) float32
        sge_emb_2d = F.normalize(self.img_sge_emb_head(sge_2d_feat).float(), dim=1, eps=1e-6)

        # Self-supervised 3D->2D geometric anchoring loss on unoccluded active camera patches
        align_losses: List[torch.Tensor] = []
        if self.training:
            cam_alive_flat = cam_alive.reshape(bv_total, 1, 1, 1).float()
            anchor_mask = (g3d_valid * cam_alive_flat) > 0.5
            if bool(anchor_mask.any()):
                m_idx = anchor_mask.squeeze(1)  # (B*V, Ht, Wt)
                pg = pred_grad_2d.permute(0, 2, 3, 1)[m_idx]
                gg = g3d_map[:, :2].permute(0, 2, 3, 1)[m_idx]
                pn = pred_norm_2d.permute(0, 2, 3, 1)[m_idx]
                gn = g3d_map[:, 2:].permute(0, 2, 3, 1)[m_idx]
                l_sge_anchor = F.smooth_l1_loss(pg, gg) + (1.0 - (pn * gn).sum(dim=-1)).mean() * 0.5
                align_losses.append(l_sge_anchor)

        sem_bv = sem_bv_f32.to(feat_dtype)
        lp_bv = lp_bv_f32.to(feat_dtype)
        detail_hw = det_f32.to(feat_dtype)
        del sem_bv_f32, lp_bv_f32, det_cat, det_f32

        app_q_pts = self.app_q(pt_query_feat.float())
        temp = self.log_temp.exp().clamp(0.35, 3.0)

        sem_acc = torch.zeros((n_pts, self.dino_dim), device=device, dtype=torch.float32)
        det_acc = torch.zeros((n_pts, self.detail_dim), device=device, dtype=torch.float32)
        w_acc = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        rel_acc = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        inc_acc = torch.zeros((n_pts,), device=device, dtype=torch.float32)
        sge_acc = torch.zeros((n_pts,), device=device, dtype=torch.float32)

        first_view_sem = torch.zeros((n_pts, self.dino_dim), device=device, dtype=torch.float32)
        seen_view_cnt = torch.zeros((n_pts,), device=device, dtype=torch.int32)
        agree_sum = torch.zeros((n_pts,), device=device, dtype=torch.float32)

        null_sum = 0.0
        inc_sum = 0.0
        sge_sum = 0.0
        pair_cnt = 0

        v_occ_all = mv_cues["virtual_occ_jump"].squeeze(-1)
        h_ag_all = mv_cues["h_above_ground"].squeeze(-1)
        gp_all = mv_cues["ground_prob"].squeeze(-1)
        pln_all = mv_cues["planarity"].squeeze(-1)
        lin_all = mv_cues["linearity"].squeeze(-1)

        for bi in range(b):
            for vi in range(v_cnt):
                if not bool(cam_alive[bi, vi]):
                    continue
                sel = (orig_frame == bi) & valid_pv[:, vi]
                pt_idx = sel.nonzero(as_tuple=True)[0]
                m = int(pt_idx.numel())
                if m == 0:
                    continue
                pair_cnt += m
                bv = bi * v_cnt + vi

                # Camera-frame surface normal & viewing ray incidence cosine `|n_3D · v_ray|`
                c2a = cam_to_aug[bi, vi]
                cam_origin = c2a[:3, 3]
                v_ray = F.normalize(aug_xyz[pt_idx] - cam_origin[None, :], dim=-1, eps=1e-6)
                n_aug_m = normals_aug[pt_idx]
                cos_inc = (v_ray * n_aug_m).sum(dim=-1).abs().clamp(0.0, 1.0)
                inc_sum += float(cos_inc.detach().sum().item())
                n_cam_m = F.normalize(torch.matmul(n_aug_m, c2a[:3, :3]), dim=-1, eps=1e-6)

                uv_m = uv_patch[pt_idx, vi]
                z_m = z_cam[pt_idx, vi].clamp_min(0.5)
                fx = K_scaled[bi, vi, 0, 0].clamp_min(100.0)
                fy = K_scaled[bi, vi, 1, 1].clamp_min(100.0)

                # IAL GTF: Physical voxel-to-pixel footprint scale embedding
                rho_5 = torch.log((fx * 0.05) / (z_m * patch_size) + 1e-3)
                rho_40 = torch.log((fx * 0.40) / (z_m * patch_size) + 1e-3)

                # Rotating-LiDAR intra-spin shutter time-offset horizontal search buffer for foreground objects
                fg_prob_m = (1.0 - gp_all[pt_idx]).clamp(0.0, 1.0)
                async_px_buf = (fx * (14.0 * dt_abs[pt_idx] * fg_prob_m)) / (z_m.clamp_min(1.5) * patch_size)

                rx = ((fx * (0.015 + 0.14 / z_m.clamp_min(1.5))) / patch_size + async_px_buf).clamp(0.55, 2.8)
                ry = ((fy * (0.011 + 0.08 / z_m.clamp_min(1.5))) / patch_size).clamp(0.45, 1.8)
                radii = torch.stack((rx, ry), dim=-1)[:, None, :]
                offsets = self.cand_dirs[None, :, :] * radii  # (M, 9, 2) in patch units
                cand_uv = uv_m[:, None, :] + offsets

                in_b = (
                    (cand_uv[..., 0] >= -0.25) & (cand_uv[..., 0] < float(wt) - 0.25)
                    & (cand_uv[..., 1] >= -0.25) & (cand_uv[..., 1] < float(ht) - 0.25)
                )
                in_b[:, 0] = True

                gx = ((cand_uv[..., 0].clamp(0.0, float(wt) - 1e-3) + 0.5) / float(wt)) * 2.0 - 1.0
                gy = ((cand_uv[..., 1].clamp(0.0, float(ht) - 1e-3) + 0.5) / float(ht)) * 2.0 - 1.0
                grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)  # (1, M, 9, 2)

                # Sample 2D SGE geometric embeddings, predicted 2D normals, Z-buffers & damped appearance keys
                sge2d_cand = F.grid_sample(
                    sge_emb_2d[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 48)
                pgeom_cand = F.grid_sample(
                    pred_geom_2d[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 5)
                app_k_cand = F.grid_sample(
                    app_k_hw[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 48)
                z13_nb = F.grid_sample(
                    z_1x3[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(m, 9)
                z33_nb = F.grid_sample(
                    z_3x3[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(m, 9)
                cnt_nb = F.grid_sample(
                    cnt_3x3[bv : bv + 1], grid, mode="nearest", padding_mode="zeros", align_corners=False
                ).reshape(m, 9)
                vit_nb = F.grid_sample(
                    vit_bv[bv : bv + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)  # (M, 9, 4)

                # 3D Point SGE embedding in the unified intermediate geometric space
                pt_geom_9d = torch.stack((
                    torch.log1p(20.0 / z_m) / 3.0,
                    n_cam_m[:, 0],
                    n_cam_m[:, 1],
                    n_cam_m[:, 2],
                    cos_inc,
                    v_occ_all[pt_idx],
                    (h_ag_all[pt_idx] / 3.0).clamp(0.0, 1.0),
                    pln_all[pt_idx],
                    lin_all[pt_idx],
                ), dim=-1)
                sge3d_m = F.normalize(self.pt_sge_net(pt_geom_9d), dim=-1, eps=1e-6)  # (M, 48)

                # Homogeneous geometric similarity + explicit 3D-vs-2D normal compatibility!
                sge_sim = (sge3d_m[:, None, :] * F.normalize(sge2d_cand, dim=-1, eps=1e-6)).sum(dim=-1)  # (M, 9)
                pnorm_2d = F.normalize(pgeom_cand[..., 2:], dim=-1, eps=1e-6)
                nrm_compat = (n_cam_m[:, None, :] * pnorm_2d).sum(dim=-1).clamp(-1.0, 1.0)  # (M, 9)

                # Damped appearance score (cannot override geometric structure!)
                app_raw = (app_q_pts[pt_idx][:, None, :] * app_k_cand).sum(dim=-1) / math.sqrt(self.app_dim)
                app_damped = 0.35 * torch.tanh(app_raw / 2.0)

                tol = 0.30 + 0.012 * z_m[:, None]
                has_z = cnt_nb >= 0.5
                occ_1x3 = torch.where(has_z, ((z_m[:, None] - z13_nb) / tol).clamp(-1.0, 4.0), torch.zeros_like(z13_nb))
                occ_3x3 = torch.where(has_z, ((z_m[:, None] - z33_nb) / tol).clamp(-1.0, 4.0), torch.zeros_like(z33_nb))
                border_dist = torch.minimum(
                    torch.minimum((cand_uv[..., 0] + 0.5) / float(wt), (float(wt) - 0.5 - cand_uv[..., 0]) / float(wt)),
                    torch.minimum((cand_uv[..., 1] + 0.5) / float(ht), (float(ht) - 0.5 - cand_uv[..., 1]) / float(ht)),
                ).clamp(0.0, 0.5) * 2.0

                geom_in = torch.stack((
                    offsets[..., 0] / 2.8,
                    offsets[..., 1] / 2.0,
                    occ_1x3,
                    occ_3x3,
                    cos_inc[:, None].expand(-1, 9),
                    v_occ_all[pt_idx][:, None].expand(-1, 9),
                    nrm_compat,
                    (rho_40[:, None].expand(-1, 9) / 2.5).clamp(-2.0, 2.0),
                    border_dist,
                    vit_nb[..., 0],
                    vit_nb[..., 3],
                ), dim=-1)

                cand_logits = (1.6 * sge_sim + app_damped + self.geom_scorer(geom_in).squeeze(-1)) / temp
                cand_logits[:, 0] = cand_logits[:, 0] + 0.25
                cand_logits = cand_logits.masked_fill(~in_b, -1e4)

                # Explicit 10th Null / Occlusion-Asynchrony Reject Slot
                best_occ = occ_1x3.min(dim=-1).values
                best_nrm_compat = nrm_compat.max(dim=-1).values
                center_vit = vit_nb[:, 0, :]
                null_in = torch.stack((
                    best_occ,
                    occ_1x3[:, 0],
                    1.0 - cos_inc,
                    1.0 - best_nrm_compat,
                    async_px_buf.clamp(0.0, 2.0),
                    v_occ_all[pt_idx],
                    center_vit[:, 1],        # glare saturation
                    1.0 - center_vit[:, 3],  # motion/defocus blur
                ), dim=-1)
                null_logit = self.null_scorer(null_in).squeeze(-1) - 0.85

                all_probs = torch.softmax(torch.cat((cand_logits, null_logit[:, None]), dim=-1), dim=-1)
                p_null = all_probs[:, 9]
                p_real = all_probs[:, :9]
                p_cond = p_real / p_real.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                null_sum += float(p_null.detach().sum().item())

                # Expected 2D displacement vector `pred_disp` (in patch units) for Perturbation & 3D Rigidity Loss!
                pred_disp = (p_cond[:, :, None] * offsets).sum(dim=1)  # (M, 2)
                if self.training:
                    # (a) Ground-truth calibration perturbation displacement recovery on unoccluded clean targets
                    gt_disp = clean_uv_patch[pt_idx, vi] - uv_m
                    gt_mag = gt_disp.norm(dim=-1)
                    has_pert_gt = clean_mask[pt_idx, vi] & (occ_1x3[:, 0] < 0.45) & (gt_mag > 0.04) & (gt_mag < 2.8)
                    if bool(has_pert_gt.any()):
                        align_losses.append(F.smooth_l1_loss(pred_disp[has_pert_gt], gt_disp[has_pert_gt]))

                    # (b) 2D3D-SPMatch 3D Local Rigidity Displacement Smoothness across Morton-ordered 3D neighbors!
                    if m >= 16:
                        g_m = batch["grid_coord"][pt_idx]
                        f_zero = torch.zeros((m,), device=device, dtype=torch.long)
                        m_key = encode_morton_3d(g_m, f_zero, axis_order=vi, shift_cells=0)
                        ord_m = torch.argsort(m_key)
                        p0, p1 = ord_m[:-1], ord_m[1:]
                        d3d = (aug_xyz[pt_idx[p0]] - aug_xyz[pt_idx[p1]]).norm(dim=-1)
                        nsim = (n_aug_m[p0] * n_aug_m[p1]).sum(dim=-1)
                        gsim = 1.0 - (gp_all[pt_idx[p0]] - gp_all[pt_idx[p1]]).abs()
                        rigid_pair = (d3d < 0.85) & (nsim > 0.75) & (gsim > 0.70)
                        if bool(rigid_pair.any()):
                            w_pair = ((1.0 - p_null[p0].detach()) * (1.0 - p_null[p1].detach()))[rigid_pair]
                            disp_diff = (pred_disp[p0[rigid_pair]] - pred_disp[p1[rigid_pair]]).abs().sum(dim=-1)
                            align_losses.append((w_pair * disp_diff).mean() * 0.35)

                # Top-3 soft bilinear sampling + IAL GTF Scale-Footprint feature synthesis!
                top_v, top_i = torch.topk(p_real, k=3, dim=-1)
                top_w = (top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(feat_dtype)
                top_grid_dt = torch.gather(grid.squeeze(0), 1, top_i.unsqueeze(-1).expand(-1, -1, 2)).unsqueeze(0).to(feat_dtype)

                sem_top = F.grid_sample(
                    sem_bv[bv : bv + 1], top_grid_dt, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)
                lp_top = F.grid_sample(
                    lp_bv[bv : bv + 1], top_grid_dt, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)
                det_top = F.grid_sample(
                    detail_hw[bv : bv + 1], top_grid_dt, mode="bilinear", padding_mode="border", align_corners=False
                ).squeeze(0).permute(1, 2, 0)

                raw_sem = (sem_top * top_w.unsqueeze(-1)).sum(dim=1).float()
                raw_lp = (lp_top * top_w.unsqueeze(-1)).sum(dim=1).float()
                raw_det = (det_top * top_w.unsqueeze(-1)).sum(dim=1).float()

                # Scale-footprint synthesis: near large-footprint voxels blend low-pass regional semantics;
                # distant small-footprint sparse LiDAR points boost high-frequency local edge details!
                scale_ctrl = torch.sigmoid(self.scale_gtf_mlp(torch.stack((rho_5, rho_40), dim=-1)).float())
                lp_alpha = 0.35 * scale_ctrl[:, 0:1]        # up to 0.35 lowpass blend at close range
                det_gain = 0.65 + 0.70 * scale_ctrl[:, 1:2]  # [0.65, 1.35] high-freq gain
                reg_sem = ((1.0 - lp_alpha) * raw_sem + lp_alpha * raw_lp).float()
                reg_det = (det_gain * raw_det).float()

                # SGE structural agreement score in [0, 1]
                sge_agree_view = ((((p_cond.float() * (0.5 * sge_sim.float() + 0.5 * nrm_compat.float())).sum(dim=-1))) * 0.5 + 0.5).clamp(0.05, 1.0)
                sge_sum += float(sge_agree_view.detach().sum().item())

                rel_view = ((1.0 - p_null.float()) * (0.45 + 0.55 * sge_agree_view.detach())).clamp(0.0, 1.0)
                view_quality = (
                    rel_view
                    * (0.35 + 0.65 * cos_inc.float())
                    * (0.40 + 0.60 * border_dist[:, 0].float())
                ).clamp_min(1e-4)

                prev_cnt = seen_view_cnt[pt_idx]
                first_mask = prev_cnt == 0
                overlap_mask = prev_cnt >= 1
                if bool(first_mask.any()):
                    first_view_sem[pt_idx[first_mask]] = F.normalize(reg_sem[first_mask], dim=-1, eps=1e-6)
                if bool(overlap_mask.any()):
                    ov_pts = pt_idx[overlap_mask]
                    cur_norm = F.normalize(reg_sem[overlap_mask], dim=-1, eps=1e-6)
                    cos_ag = ((first_view_sem[ov_pts] * cur_norm).sum(dim=-1) * 0.5 + 0.5).clamp(0.0, 1.0)
                    agree_sum[ov_pts] += cos_ag
                seen_view_cnt[pt_idx] = prev_cnt + 1

                sem_acc.index_add_(0, pt_idx, reg_sem * view_quality[:, None])
                det_acc.index_add_(0, pt_idx, reg_det * view_quality[:, None])
                w_acc.index_add_(0, pt_idx, view_quality)
                rel_acc.index_add_(0, pt_idx, rel_view * view_quality)
                inc_acc.index_add_(0, pt_idx, cos_inc * view_quality)
                sge_acc.index_add_(0, pt_idx, sge_agree_view * view_quality)

        has_any = w_acc > 1e-4
        denom = w_acc.clamp_min(1e-4)
        vis_sem = sem_acc / denom[:, None]
        vis_det = det_acc / denom[:, None]
        rel_final = torch.where(has_any, rel_acc / denom, torch.zeros_like(w_acc))
        cos_final = torch.where(has_any, inc_acc / denom, torch.zeros_like(w_acc))
        sge_final = torch.where(has_any, sge_acc / denom, torch.zeros_like(w_acc))
        ov_cnt = (seen_view_cnt - 1).clamp_min(1).float()
        multicam_agree = torch.where(seen_view_cnt >= 2, agree_sum / ov_cnt, torch.ones_like(w_acc))
        has_rel_vis = has_any & (rel_final > 0.20)

        align_loss_total = (
            torch.stack(align_losses).mean()
            if align_losses
            else (
                self.img_sge_geom_head.weight.sum() * 0.0
                + self.img_sge_emb_head.weight.sum() * 0.0
                + self.pt_sge_net[0].weight.sum() * 0.0
            )
        )

        self.last_diagnostics = {
            "null_reject_rate": round(null_sum / max(pair_cnt, 1), 4),
            "mean_cos_incidence": round(inc_sum / max(pair_cnt, 1), 4),
            "mean_sge_agreement": round(sge_sum / max(pair_cnt, 1), 4),
            "overlap_2cam_ratio": round(float((seen_view_cnt >= 2).float().mean().item()), 4),
            "overlap_agreement": round(
                float(multicam_agree[seen_view_cnt >= 2].mean().item()) if bool((seen_view_cnt >= 2).any()) else 1.0,
                4,
            ),
        }
        return {
            "vis_sem": vis_sem,
            "vis_detail": vis_det,
            "reliability": rel_final,
            "has_reliable_vis": has_rel_vis,
            "cos_incidence": cos_final,
            "multicam_agreement": multicam_agree,
            "sge_agreement": sge_final,
            "align_loss": align_loss_total,
        }


def geo_superpoint_uncertainty_denoise(
    vis_sem: torch.Tensor,
    vis_det: torch.Tensor,
    reliability: torch.Tensor,
    superpoint_id: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GeoGuide (CVPR 2026) Level-1: Uncertainty-Weighted 3D Geometric Superpoint Denoising.

    Within each regime- & normal-consistent 3D geometric superpoint:
      1. Computes certainty-weighted (`r_i^2`) clean visual consensus `(bar_sem, bar_det)`;
      2. Measures each point's cosine agreement `c_{i,S}` with its 3D superpoint consensus;
      3. Points corrupted by 2D window reflections, glare, or grazing background bleed (low `r_i`
         or outlier `c_{i,S}`) are overruled by the 3D superpoint consensus, preventing 2D VFM
         hallucinations from breaking a geometrically uniform 3D surface!
    """
    n = int(vis_sem.shape[0])
    if n == 0:
        return vis_sem, vis_det, reliability, torch.ones_like(reliability)

    num_sp = int(superpoint_id.max().item()) + 1
    active = reliability > 0.15
    w_pt = torch.where(active, reliability.float().pow(2), torch.zeros_like(reliability))

    w_sp = torch.zeros((num_sp,), device=vis_sem.device, dtype=torch.float32).index_add_(0, superpoint_id, w_pt)
    cnt_sp = torch.zeros((num_sp,), device=vis_sem.device, dtype=torch.float32).index_add_(0, superpoint_id, active.float())
    rel_sp_sum = torch.zeros((num_sp,), device=vis_sem.device, dtype=torch.float32).index_add_(
        0, superpoint_id, reliability.float() * active.float()
    )

    has_sp = cnt_sp >= 1.0
    denom = w_sp.clamp_min(1e-5)[:, None]
    sp_sem = torch.zeros((num_sp, vis_sem.shape[1]), device=vis_sem.device, dtype=torch.float32).index_add_(
        0, superpoint_id, vis_sem.float() * w_pt[:, None]
    ) / denom
    sp_det = torch.zeros((num_sp, vis_det.shape[1]), device=vis_det.device, dtype=torch.float32).index_add_(
        0, superpoint_id, vis_det.float() * w_pt[:, None]
    ) / denom
    sp_mean_rel = torch.where(has_sp, rel_sp_sum / cnt_sp.clamp_min(1.0), torch.zeros_like(cnt_sp))

    bar_sem = sp_sem[superpoint_id]
    bar_det = sp_det[superpoint_id]
    sp_multi = cnt_sp[superpoint_id] >= 2.0

    # Cosine agreement between individual point's 2D token and its 3D superpoint consensus
    cos_cons = (
        F.normalize(vis_sem.float(), dim=-1, eps=1e-6) * F.normalize(bar_sem, dim=-1, eps=1e-6)
    ).sum(dim=-1).clamp(-1.0, 1.0)
    cons_score = torch.where(active & sp_multi, ((cos_cons + 0.25) / 1.25).clamp(0.0, 1.0), active.float())

    # Retain point detail where reliable & consistent; fall back to clean 3D superpoint consensus on 2D outliers!
    keep_self = torch.where(
        sp_multi,
        (reliability * cons_score).clamp(0.0, 1.0),
        active.float(),
    )[:, None]
    has_sp_pt = has_sp[superpoint_id]
    purified_sem = torch.where(has_sp_pt[:, None], keep_self * vis_sem + (1.0 - keep_self) * bar_sem, vis_sem)
    purified_det = torch.where(has_sp_pt[:, None], keep_self * vis_det + (1.0 - keep_self) * bar_det, vis_det)

    # Points inside a well-observed 3D superpoint inherit denoised superpoint reliability, while isolated
    # outlier points with poor superpoint consensus get attenuated!
    purified_rel = torch.where(
        sp_multi,
        torch.maximum(reliability * (0.4 + 0.6 * cons_score), 0.72 * sp_mean_rel[superpoint_id]),
        reliability,
    ).clamp(0.0, 1.0)
    return purified_sem, purified_det, purified_rel, cons_score


class DedicatedFusionResidualDecoder(nn.Module):
    """Dedicated multi-scale visual-3D fusion decoder (decoupled from pure-point `backbone.decode`!).

    Includes 2 shifted-Morton `BatchedPointROPEWindowBlock` (`window_size=64`) layers at `40 cm` so
    purified superpoint semantics diffuse across `1.5 - 3.5 m` without mutating pure-point weights!
    """

    def __init__(
        self,
        enc_channels: Tuple[int, int, int, int, int] = (36, 72, 144, 252, 504),
        dec_channels: Tuple[int, int, int, int] = (252, 144, 72, 72),
        *,
        dino_dim: int = 1024,
        detail_dim: int = 128,
        window_size: int = 64,
        enable_40cm_attention: bool = True,
    ):
        super().__init__()
        dec_in_chs = (enc_channels[4], dec_channels[0], dec_channels[1], dec_channels[2])
        skip_in_chs = (enc_channels[3], enc_channels[2], enc_channels[1], enc_channels[0])
        self.up_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(ci, co), nn.LayerNorm(co), nn.GELU())
            for ci, co in zip(dec_in_chs, dec_channels)
        ])
        self.skip_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(si, co), nn.LayerNorm(co), nn.GELU())
            for si, co in zip(skip_in_chs, dec_channels)
        ])
        self.film_blocks = nn.ModuleList([
            FiLMGatedCrossModalBlock(dec_channels[0], dino_dim),
            FiLMGatedCrossModalBlock(dec_channels[1], dino_dim),
            FiLMGatedCrossModalBlock(dec_channels[2], dino_dim + detail_dim),
            FiLMGatedCrossModalBlock(dec_channels[3], dino_dim + detail_dim),
        ])
        for blk in self.film_blocks:
            nn.init.normal_(blk.out_proj.weight, mean=0.0, std=0.02)
        if enable_40cm_attention:
            co40 = dec_channels[0]
            heads = 12 if co40 % 12 == 0 else 6
            self.rope_40cm = nn.ModuleList([
                BatchedPointROPEWindowBlock(co40, num_heads=heads, window_size=window_size),
                BatchedPointROPEWindowBlock(co40, num_heads=heads, window_size=window_size),
            ])
        else:
            self.rope_40cm = nn.ModuleList()

    def forward(
        self,
        enc_pyr: List[Dict[str, Any]],
        scale_maps: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        vis_sem_5: torch.Tensor,
        vis_det_5: torch.Tensor,
        rel_5: torch.Tensor,
        own_vis_5: torch.Tensor,
        orig_f: torch.Tensor,
        *,
        detach_3d: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cur_feat = enc_pyr[4]["feat"].detach() if detach_3d else enc_pyr[4]["feat"]
        feat_40cm = cur_feat

        for d_idx in range(4):
            target_enc_idx = 3 - d_idx
            st = dict(enc_pyr[target_enc_idx])
            st_feat = st["feat"].detach() if detach_3d else st["feat"]
            inv = enc_pyr[target_enc_idx + 1]["pooling_inverse"]
            map_s = scale_maps[d_idx]
            n_s = int(st_feat.shape[0])

            merged = self.up_projs[d_idx](cur_feat)[inv] + self.skip_projs[d_idx](st_feat)

            # Masked MEAN pooling + active-mask-only FiLM guarantees ZERO bias drift on blind voxels!
            p_sem, has_s, _ = mix3d_safe_scale_pool(vis_sem_5, own_vis_5, map_s, orig_f, n_s, mode="mean")
            r_sum = torch.zeros((n_s,), device=merged.device, dtype=torch.float32).index_add_(
                0, map_s, rel_5.float() * own_vis_5.float()
            )
            r_cnt = torch.zeros((n_s,), device=merged.device, dtype=torch.float32).index_add_(
                0, map_s, own_vis_5.float()
            )
            r_s = torch.where(has_s, r_sum / r_cnt.clamp_min(1.0), torch.zeros_like(r_sum))

            if d_idx in (0, 1):
                merged = self.film_blocks[d_idx](merged, p_sem, r_s, has_s)
            else:
                p_det, _, _ = mix3d_safe_scale_pool(vis_det_5, own_vis_5, map_s, orig_f, n_s, mode="mean")
                merged = self.film_blocks[d_idx](merged, torch.cat((p_sem, p_det), dim=-1), r_s, has_s)

            st["feat"] = merged
            if d_idx == 0 and len(self.rope_40cm) > 0:
                for b_i, blk in enumerate(self.rope_40cm):
                    st = blk(st, axis_order=b_i)
                feat_40cm = st["feat"]
            elif d_idx == 0:
                feat_40cm = st["feat"]

            cur_feat = st["feat"]

        return cur_feat, feat_40cm


def propagate_surface_bounded_reachability_40cm(
    init_conf_40: torch.Tensor,
    coord_40: torch.Tensor,
    grid_40: torch.Tensor,
    orig_frame_40: torch.Tensor,
    ground_prob_40: torch.Tensor,
    normal_40: torch.Tensor,
    *,
    batch_ids_40: Optional[torch.Tensor] = None,
    window_size: int = 64,
    num_hops: int = 2,
    hop_decay: float = 0.84,
    dist_sigma_m: float = 1.75,
) -> torch.Tensor:
    """GeoGuide Level-2: True Shifted-Morton 2-Hop (`1.5 - 3.5 m`) Connected-Surface Completeness Transfer.

    Uses `encode_morton_3d` with alternating octree shift (`0, 4` cells) so 3D vehicle/trailer/cyclist
    surfaces connect isotropically across cube boundaries, while isolating both `batch_ids` scenes and
    `orig_frame` pie wedges, blocking vehicle-to-road bleed (`same_regime^2`), and returning `0.0` at `0-Cam`!
    """
    n40 = int(init_conf_40.shape[0])
    if n40 == 0 or not bool((init_conf_40 > 1e-4).any()):
        return torch.zeros_like(init_conf_40)

    valid_frame = orig_frame_40 >= 0
    safe_fid = orig_frame_40.long().clamp_min(0)
    if batch_ids_40 is not None:
        group_fid = batch_ids_40.long().clamp_min(0) * 1024 + safe_fid
    else:
        group_fid = safe_fid
    conf = init_conf_40.float() * valid_frame.float()
    ws = min(int(window_size), n40)
    if ws <= 1:
        return conf

    nrm = F.normalize(normal_40.float(), dim=-1, eps=1e-6)
    gp = ground_prob_40.float().clamp(0.0, 1.0).reshape(-1)

    for hop in range(int(num_hops)):
        shift_cells = 4 if (hop % 2 == 1) else 0
        comp_key = encode_morton_3d(grid_40, group_fid, axis_order=hop, shift_cells=shift_cells)
        perm, inv_perm, valid_w = frame_windows(comp_key, group_fid, ws)

        c_w = coord_40.float()[perm].reshape(-1, ws, 3)
        gp_w = gp[perm].reshape(-1, ws)
        n_w = nrm[perm].reshape(-1, ws, 3)
        a_w = conf[perm].reshape(-1, ws)
        vf_w = valid_frame[perm].reshape(-1, ws)

        dist2 = ((c_w[:, :, None, :] - c_w[:, None, :, :]) ** 2).sum(dim=-1)
        spatial_k = torch.exp(-dist2 / (2.0 * (dist_sigma_m ** 2)))

        same_regime = gp_w[:, :, None] * gp_w[:, None, :] + (1.0 - gp_w[:, :, None]) * (1.0 - gp_w[:, None, :])
        n_sim = (0.35 + 0.65 * (n_w[:, :, None, :] * n_w[:, None, :, :]).sum(dim=-1).abs()).clamp(0.0, 1.0)

        active_pair = valid_w[:, :, None] & valid_w[:, None, :] & vf_w[:, :, None] & vf_w[:, None, :]
        affinity = torch.where(active_pair, spatial_k * (same_regime ** 2) * n_sim, torch.zeros_like(dist2))
        propagated = float(hop_decay) * (affinity * a_w[:, None, :]).amax(dim=-1)
        conf = torch.maximum(conf, propagated.reshape(-1)[inv_perm]) * valid_frame.float()

    return conf.clamp(0.0, 1.0)


class E02PlusMultiViewBoundaryModel(nn.Module):
    """Complete E02+ Model Integrating Shifted-Morton LitePT-S*, SGE-SPMatch, and GeoGuide 3-Level Guidance."""

    def __init__(self, cfg: Dict[str, Any], paths: Dict[str, Any], self_check: bool = False):
        super().__init__()
        body = cfg.get("protocol", cfg)
        mcfg = cfg.get("model", {})
        lw = cfg.get("loss_weights", {})

        enc_chs = tuple(int(x) for x in mcfg.get("enc_channels", [36, 72, 144, 252, 504]))
        dec_chs = tuple(int(x) for x in mcfg.get("dec_channels", [252, 144, 72, 72]))
        win_sz = int(mcfg.get("window_size", 64))

        # 4 Clean Progressive Ablation Switches (Backward-compatible with v1 config keys!)
        self.detach_point_backbone = bool(mcfg.get("detach_point_backbone", True))
        self.enable_multiview_region_boundary = bool(
            mcfg.get("enable_sge_spmatch", mcfg.get("enable_multiview_region_boundary", True))
        )
        self.enable_blind_surface_diffusion = bool(
            mcfg.get("enable_geoguide_transfer", mcfg.get("enable_blind_surface_diffusion", True))
        )
        self.enable_counterfactual_gate_loss = bool(mcfg.get("enable_counterfactual_gate_loss", True))
        self.enable_v2p_distill = bool(
            mcfg.get("enable_geoguide_prototypes", mcfg.get("enable_v2p_distill", True))
        )
        # AB1 disables the pure-2D semantic loss.  Its randomly initialized
        # head must also be excluded from the reliability score, otherwise the
        # nominal gradient-isolation control still changes the fused output.
        self.use_pure_2d_reliability = bool(mcfg.get("use_pure_2d_reliability", True))

        self.w_fused = float(lw.get("fused", 1.0))
        self.w_point = float(lw.get("point", 1.0 if self.detach_point_backbone else 0.5))
        self.w_align = float(lw.get("sge_align", 0.15))
        self.w_pure_2d = float(lw.get("pure_2d", 0.20))
        self.w_aux_vis = float(lw.get("aux_vis", 0.20))
        self.w_gate_bce = float(lw.get("gate_bce", 0.25))
        self.w_do_no_harm = float(lw.get("do_no_harm", 0.20))
        self.w_v2p_distill = float(lw.get("v2p_distill", 0.10))

        # 1. Pure-Point Main Backbone (`LitePT-S*` with fixed True 3D Morton Z-order + shifted windows!)
        self.backbone = MultiScaleLitePTBackbone(
            in_channels=int(mcfg.get("in_channels", 4)),
            enc_channels=enc_chs,
            enc_depths=tuple(int(x) for x in mcfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=dec_chs,
            decoder_mode=str(mcfg.get("decoder_mode", "star")),
            window_size=win_sz,
            drop_path=float(mcfg.get("drop_path", 0.25)),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        self.point_head = nn.Linear(dec_chs[-1], NUM_CLASSES)

        # 2. Frozen Multi-Layer DINOv2-L + 2D3D-SPMatch Spatial-Geometric Perception Matcher
        self.vision_backbone = MultiLayerFrozenDINOv2(paths, synthetic_self_check=self_check)
        dino_dim = self.vision_backbone.output_channels
        detail_dim = int(mcfg.get("detail_dim", 128))
        pt_query_dim = enc_chs[0] + enc_chs[3] + 9
        self.region_matcher = SpatialGeometricPerceptionMatcher(
            pt_query_dim, dino_dim, sge_dim=48, app_dim=48, detail_dim=detail_dim
        )

        # 3. Independent Pure-2D Semantic Head (measures true 2D pseudo-label predictive entropy H_2D!)
        self.pure_2d_sem_head = nn.Sequential(
            nn.LayerNorm(dino_dim),
            nn.Linear(dino_dim, 128),
            nn.GELU(),
            nn.Linear(128, NUM_CLASSES),
        )

        # 4. Dedicated Multi-Scale Fusion Residual Decoder (never pollutes `pure_dec`!)
        self.fusion_decoder = DedicatedFusionResidualDecoder(
            enc_channels=enc_chs,
            dec_channels=dec_chs,
            dino_dim=dino_dim,
            detail_dim=detail_dim,
            window_size=win_sz,
            enable_40cm_attention=self.enable_blind_surface_diffusion,
        )

        # 5. Reliability- & Geometry-Guided Visible Gate (`own_term`) & Completeness Transfer Gate (`blind_term`)
        # Visible gate inputs: [f5_fused(72), pt_ent(1), rel_sp(1), h_2d_ent(1), sge_agree(1), cos_inc(1), mc_agree(1), sp_cons(1), v_occ(1)]
        self.own_gate = nn.Sequential(
            nn.Linear(dec_chs[-1] + 8, 48),
            nn.GELU(),
            nn.Linear(48, 1),
            nn.Sigmoid(),
        )
        self.own_delta_head = nn.Linear(dec_chs[-1], NUM_CLASSES)
        nn.init.normal_(self.own_delta_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.own_delta_head.bias)

        # Completeness transfer head serves BOTH out-of-FOV blind points AND in-FOV occluded/corrupted points `(1 - r_sp)`!
        self.blind_gate = nn.Sequential(
            nn.Linear(dec_chs[-1] + dec_chs[0] + 4, 48),
            nn.GELU(),
            nn.Linear(48, 1),
            nn.Sigmoid(),
        )
        self.blind_delta_head = nn.Linear(dec_chs[-1] + dec_chs[0], NUM_CLASSES)
        nn.init.normal_(self.blind_delta_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.blind_delta_head.bias)

        # Auxiliary fused-visual classifier + GeoGuide Level-3 Viewpoint-Invariant EMA Consensus Prototypes
        self.aux_vis_classifier = nn.Sequential(
            nn.LayerNorm(dec_chs[-1]),
            nn.Linear(dec_chs[-1], NUM_CLASSES),
        )
        self.v2p_student_proj = nn.Sequential(
            nn.LayerNorm(dec_chs[-1]),
            nn.Linear(dec_chs[-1], 128, bias=False),
        )
        self.register_buffer("geo_ema_prototypes", F.normalize(torch.randn(NUM_CLASSES, 128), dim=-1))
        self.register_buffer("geo_ema_ready", torch.zeros((NUM_CLASSES,), dtype=torch.bool))

        self.window_size = win_sz
        self.last_diagnostics: Dict[str, Any] = {}

    def _ensure_normalized_images(self, batch: Dict[str, Any], device: torch.device) -> Optional[torch.Tensor]:
        if batch.get("image") is not None:
            return batch["image"]
        if batch.get("image_u8") is not None:
            u8 = batch["image_u8"].to(device)
            mean = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
            img = (u8.to(torch.float32) / 255.0 - mean) / std
            if batch.get("cam_alive") is not None:
                alive = batch["cam_alive"].bool().to(device)
                img = img.masked_fill(~alive[:, :, None, None, None], 0.0)
            return img
        return None

    def _compute_geoguide_prototype_guidance(
        self,
        pure_feat_5cm: torch.Tensor,
        pure_2d_logits: torch.Tensor,
        rel_sp_5: torch.Tensor,
        sp_cons_5: torch.Tensor,
        gt_c: torch.Tensor,
    ) -> torch.Tensor:
        """GeoGuide Level-3: Viewpoint-Invariant Geometry-Calibrated Prototype Guidance.

        Instead of forcing 3D features to copy viewpoint-sensitive raw 2D DINOv2 tokens, updates
        16 class EMA prototypes ONLY from doubly-verified points (high 4-source reliability, high
        3D superpoint consensus, and pure-2D semantic agreement), guiding 3D class geometry cleanly!
        """
        valid_gt = (gt_c >= 0) & (gt_c < NUM_CLASSES)
        if not bool(valid_gt.any()):
            return pure_feat_5cm.sum() * 0.0

        s_all = F.normalize(self.v2p_student_proj(pure_feat_5cm.float()).float(), dim=-1, eps=1e-6)
        with torch.no_grad():
            pred_2d = pure_2d_logits.detach().argmax(dim=-1)
            # Doubly-verified cross-modal anchors: 2D agrees with GT + high 4-source reliability + 3D superpoint consensus
            trusted_anchor = valid_gt & (pred_2d == gt_c) & (rel_sp_5 > 0.45) & (sp_cons_5 > 0.35)
            if bool(trusted_anchor.any()):
                s_det = s_all.detach()
                for cid in range(NUM_CLASSES):
                    cmask = trusted_anchor & (gt_c == cid)
                    if int(cmask.sum().item()) >= 2:
                        w_c = rel_sp_5[cmask][:, None]
                        c_mean = F.normalize((s_det[cmask] * w_c).sum(dim=0), dim=-1, eps=1e-6)
                        if bool(self.geo_ema_ready[cid]):
                            updated = F.normalize(0.96 * self.geo_ema_prototypes[cid] + 0.04 * c_mean, dim=-1, eps=1e-6)
                        else:
                            updated = c_mean
                            self.geo_ema_ready[cid] = True
                        self.geo_ema_prototypes[cid].copy_(updated)

        ready_classes = self.geo_ema_ready[gt_c.clamp(0, NUM_CLASSES - 1)] & valid_gt
        if int(ready_classes.sum().item()) < 8:
            return s_all.sum() * 0.0

        idx = ready_classes.nonzero(as_tuple=True)[0]
        y_idx = gt_c[idx]
        proto_bank = self.geo_ema_prototypes.detach()
        logits_proto = torch.matmul(s_all[idx], proto_bank.T) / 0.12
        # Only evaluate against ready prototype columns so uninitialized rare classes don't add random noise
        not_ready_cols = (~self.geo_ema_ready)[None, :].expand_as(logits_proto)
        logits_proto = logits_proto.masked_fill(not_ready_cols, -1e4)
        return F.cross_entropy(logits_proto, y_idx)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        encoded = self.backbone.encode(batch)
        enc_pyr = encoded["enc_pyramid"]
        to10, to20, to40 = encoded["to10"], encoded["to20"], encoded["to40"]
        orig_f = batch["orig_frame_id"].long()
        n_5cm = int(enc_pyr[0]["feat"].shape[0])
        device = enc_pyr[0]["feat"].device

        # 1. Pure-Point Main Prediction `z` (100% points)
        pure_dec = self.backbone.decode(encoded)
        pure_feat_5cm = pure_dec["feat_5cm"]
        point_logits = self.point_head(pure_feat_5cm)

        # Strict 0-Cam Hardware Short-Circuit: ZERO DINOv2 calls, bit-exact pure-point `point_logits`!
        images = self._ensure_normalized_images(batch, device)
        cam_alive = batch.get("cam_alive")
        if images is None or cam_alive is None or not bool(cam_alive.any()):
            keep = (
                sum((p.reshape(-1)[0] * 0.0 for p in self.region_matcher.parameters()), point_logits.new_zeros(()))
                + sum((p.reshape(-1)[0] * 0.0 for p in self.pure_2d_sem_head.parameters()), point_logits.new_zeros(()))
                + sum((p.reshape(-1)[0] * 0.0 for p in self.fusion_decoder.parameters()), point_logits.new_zeros(()))
                + self.own_delta_head.weight.sum() * 0.0
                + self.blind_delta_head.weight.sum() * 0.0
                + self.aux_vis_classifier[1].weight.sum() * 0.0
                + self.v2p_student_proj[1].weight.sum() * 0.0
            )
            seg0 = point_logits + keep
            out0: Dict[str, torch.Tensor] = {"seg_logits": seg0, "point_logits": point_logits}
            if "segment" in batch:
                gt = batch["segment"].reshape(-1).long()
                gt_c = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
                out0["loss"] = (
                    F.cross_entropy(point_logits.float(), gt_c, ignore_index=-1)
                    + multiclass_lovasz_softmax_loss(point_logits.float(), gt_c, ignore_index=-1)
                    + keep
                )
            self.last_diagnostics = {"active_cameras": 0, "zero_cam_short_circuit": True}
            return out0

        # 2. Oriented 3D Normals, Virtual-BEV Boundary Cues, 3D Superpoints & Active-Camera DINOv2
        sensor_xyz = batch.get("sensor_coord", batch["coord"]).float()
        aniso_5 = enc_pyr[0]["anisotropy_9d"].float()
        mv_cues = compute_virtual_multiview_boundary_cues(
            sensor_xyz, enc_pyr[0]["coord"], None, orig_f
        )

        dino_out = self.vision_backbone(images, cam_alive)
        f0_q = enc_pyr[0]["feat"].detach() if self.detach_point_backbone else enc_pyr[0]["feat"]
        f3_q = enc_pyr[3]["feat"].detach() if self.detach_point_backbone else enc_pyr[3]["feat"]
        pt_q = torch.cat((f0_q.float(), f3_q[to40].float(), aniso_5), dim=-1)

        match_out = self.region_matcher(
            pt_q,
            dino_out,
            batch,
            mv_cues,
            enable_sge_spmatch=self.enable_multiview_region_boundary,
        )
        raw_vis_sem = match_out["vis_sem"]
        raw_vis_det = match_out["vis_detail"]
        rel_match = match_out["reliability"]
        has_raw_vis = match_out["has_reliable_vis"]
        cos_inc_5 = match_out["cos_incidence"]
        mc_agree_5 = match_out["multicam_agreement"]
        sge_agree_5 = match_out["sge_agreement"]

        # 3. 4-Source Reliability Disentanglement (incl. Independent Pure-2D Semantic Entropy H_2D!)
        pure_2d_logits = self.pure_2d_sem_head(raw_vis_sem.detach()).float()
        with torch.no_grad():
            if self.use_pure_2d_reliability:
                p2d = F.softmax(pure_2d_logits.float(), dim=-1)
                h_2d_ent = -(p2d * p2d.clamp_min(1e-7).log()).sum(dim=-1) / math.log(NUM_CLASSES)
                h_2d_ent = torch.where(has_raw_vis, h_2d_ent, torch.ones_like(h_2d_ent))
            else:
                # A constant uncertainty keeps the AB1 calculation independent
                # of the untrained pure-2D head while preserving the same
                # visible-point reliability scale as a maximally uncertain
                # image score.
                h_2d_ent = torch.ones_like(rel_match)

        rel_4src = torch.where(
            has_raw_vis,
            rel_match * (1.0 - 0.50 * h_2d_ent) * (0.50 + 0.50 * sge_agree_5.detach()),
            torch.zeros_like(rel_match),
        ).clamp(0.0, 1.0)

        # 4. GeoGuide Level-1: Uncertainty-Weighted 3D Geometric Superpoint Denoising
        if self.enable_blind_surface_diffusion and bool(has_raw_vis.any()):
            vis_sem_5, vis_det_5, rel_5, sp_cons_5 = geo_superpoint_uncertainty_denoise(
                raw_vis_sem, raw_vis_det, rel_4src, mv_cues["superpoint_id"]
            )
            own_vis_5 = rel_5 > 0.18
        else:
            vis_sem_5, vis_det_5, rel_5 = raw_vis_sem, raw_vis_det, rel_4src
            sp_cons_5 = has_raw_vis.float()
            own_vis_5 = has_raw_vis

        # 5. Dedicated Multi-Scale Fusion Residual Decode
        scale_maps = (
            to40,
            to20,
            to10,
            torch.arange(n_5cm, device=device, dtype=torch.long),
        )
        fused_5cm, fused_40cm = self.fusion_decoder(
            enc_pyr,
            scale_maps,
            vis_sem_5,
            vis_det_5,
            rel_5,
            own_vis_5,
            orig_f,
            detach_3d=self.detach_point_backbone,
        )
        fused_5cm_f = fused_5cm.float()

        # 6. Direct Purified Visual Correction (`own_term`, weighted by `rel_5`)
        pt_probs = F.softmax(point_logits.detach().float(), dim=-1)
        pt_entropy = -(pt_probs * pt_probs.clamp_min(1e-7).log()).sum(dim=-1, keepdim=True) / math.log(NUM_CLASSES)

        own_gate_in = torch.cat((
            fused_5cm_f,
            pt_entropy,
            rel_5[:, None],
            h_2d_ent[:, None],
            sge_agree_5.detach()[:, None],
            cos_inc_5[:, None],
            mc_agree_5[:, None],
            sp_cons_5[:, None],
            mv_cues["virtual_occ_jump"],
        ), dim=-1)
        g_own = self.own_gate(own_gate_in).float()
        delta_own = self.own_delta_head(fused_5cm_f).float()
        own_term = own_vis_5.float()[:, None] * rel_5[:, None] * g_own * delta_own

        # 7. GeoGuide Level-2: Shifted-Morton 40cm Completeness Transfer to BOTH Out-of-FOV Blind & In-FOV Occluded Points!
        n_40 = int(enc_pyr[3]["feat"].shape[0])
        r40_sum = torch.zeros((n_40,), device=device, dtype=torch.float32).index_add_(
            0, to40, rel_5 * own_vis_5.float()
        )
        r40_cnt = torch.zeros((n_40,), device=device, dtype=torch.float32).index_add_(
            0, to40, own_vis_5.float()
        )
        init_conf_40 = torch.where(r40_cnt > 0, r40_sum / r40_cnt.clamp_min(1.0), torch.zeros_like(r40_sum))
        gp40, _, _ = mix3d_safe_scale_pool(
            mv_cues["ground_prob"], torch.ones_like(own_vis_5), to40, orig_f, n_40, mode="mean"
        )
        nrm40, _, _ = mix3d_safe_scale_pool(
            mv_cues["normal_sensor"], torch.ones_like(own_vis_5), to40, orig_f, n_40, mode="mean"
        )

        if self.enable_blind_surface_diffusion and bool(own_vis_5.any()):
            reach_40 = propagate_surface_bounded_reachability_40cm(
                init_conf_40,
                enc_pyr[3]["coord"],
                enc_pyr[3]["grid_coord"],
                enc_pyr[3]["orig_frame_id"],
                gp40,
                nrm40,
                batch_ids_40=enc_pyr[3].get("batch_ids"),
                window_size=self.window_size,
                num_hops=2,
            )
            reach_5 = reach_40[to40]
            gp_5 = mv_cues["ground_prob"].squeeze(-1)
            gp_p = gp40[to40].squeeze(-1)
            same_regime_child = gp_5 * gp_p + (1.0 - gp_5) * (1.0 - gp_p)
            # Dynamic conversion: low-reliability occluded/motion-desynced points `(1 - rel_5)` ALSO receive 3D transfer!
            transfer_need = (1.0 - rel_5.detach()).clamp(0.0, 1.0)
            blind_conf = transfer_need * (orig_f >= 0).float() * reach_5 * same_regime_child
            blind_active = blind_conf > 0.05

            if bool(blind_active.any()):
                p40_up = fused_40cm[to40].float()
                blind_feat = torch.cat((fused_5cm_f, p40_up), dim=-1)
                g_blind = self.blind_gate(torch.cat((
                    blind_feat,
                    pt_entropy,
                    blind_conf[:, None],
                    mv_cues["virtual_occ_jump"],
                    same_regime_child[:, None],
                ), dim=-1)).float()
                delta_blind = self.blind_delta_head(blind_feat).float()
                blind_term = (blind_conf[:, None] * blind_active.float()[:, None]) * g_blind * delta_blind
            else:
                keep_b = self.blind_delta_head.weight.sum() * 0.0 + self.blind_gate[0].weight.sum() * 0.0
                blind_term = torch.zeros_like(own_term) + keep_b
        else:
            blind_active = torch.zeros_like(own_vis_5)
            keep_b = self.blind_delta_head.weight.sum() * 0.0 + self.blind_gate[0].weight.sum() * 0.0
            blind_term = torch.zeros_like(own_term) + keep_b

        base_logits_train = point_logits.detach().float() if self.detach_point_backbone else point_logits.float()
        train_seg_logits = base_logits_train + own_term + blind_term
        eval_seg_logits = point_logits.float() + own_term + blind_term

        out: Dict[str, torch.Tensor] = {
            "seg_logits": eval_seg_logits if not self.training else train_seg_logits,
            "point_logits": point_logits,
        }

        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_c = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))

            l_point = (
                F.cross_entropy(point_logits.float(), gt_c, ignore_index=-1)
                + multiclass_lovasz_softmax_loss(point_logits.float(), gt_c, ignore_index=-1)
            )
            l_fused = (
                F.cross_entropy(train_seg_logits, gt_c, ignore_index=-1)
                + multiclass_lovasz_softmax_loss(train_seg_logits, gt_c, ignore_index=-1)
            )
            total_loss = self.w_fused * l_fused + self.w_point * l_point

            # SGE self-supervised geometric anchor + 3D rigidity displacement smoothness loss
            if self.enable_multiview_region_boundary and self.w_align > 0.0:
                total_loss = total_loss + self.w_align * match_out["align_loss"]
            else:
                total_loss = total_loss + match_out["align_loss"] * 0.0

            # Pure-2D semantic head calibration loss (supervised ONLY on unoccluded reliable visible points)
            clean_2d_sup = has_raw_vis & (rel_match.detach() > 0.40) & (gt_c >= 0)
            if bool(clean_2d_sup.any()) and self.w_pure_2d > 0.0:
                l_pure_2d = F.cross_entropy(pure_2d_logits[clean_2d_sup], gt_c[clean_2d_sup], label_smoothing=0.05)
                total_loss = total_loss + self.w_pure_2d * l_pure_2d
            else:
                total_loss = total_loss + pure_2d_logits.sum() * 0.0

            # Counterfactual Gate BCE + Do-No-Harm Margin Protection
            aux_logits = self.aux_vis_classifier(fused_5cm_f).float()
            if self.enable_counterfactual_gate_loss and bool((own_vis_5 & (gt_c >= 0)).any()):
                vis_sup = own_vis_5 & (gt_c >= 0)
                l_aux = F.cross_entropy(aux_logits[vis_sup], gt_c[vis_sup])

                with torch.no_grad():
                    pt_pred = point_logits.detach()[vis_sup].argmax(dim=-1)
                    vis_pred = aux_logits.detach()[vis_sup].argmax(dim=-1)
                    y_sub = gt_c[vis_sup]
                    pt_ok = pt_pred == y_sub
                    vis_ok = vis_pred == y_sub
                    decisive = pt_ok ^ vis_ok
                    gate_target = (~pt_ok & vis_ok).float()

                g_sub = g_own[vis_sup].squeeze(-1).clamp(1e-5, 1.0 - 1e-5)
                # CUDA autocast rejects probability BCE. Preserve the original
                # clamped sigmoid probabilities and compute only this loss in FP32.
                with torch.autocast(device_type=g_sub.device.type, enabled=False):
                    l_gate = (F.binary_cross_entropy(g_sub[decisive].float(), gate_target[decisive].float())
                              if bool(decisive.any()) else g_sub.sum() * 0.0)

                pt_right_mask = vis_sup & (point_logits.detach().argmax(dim=-1) == gt_c)
                if bool(pt_right_mask.any()):
                    z_fu_r = train_seg_logits[pt_right_mask]
                    z_pt_r = point_logits.detach().float()[pt_right_mask]
                    y_r = gt_c[pt_right_mask]
                    idx_r = torch.arange(y_r.shape[0], device=device)

                    pt_true = z_pt_r[idx_r, y_r]
                    pt_other = z_pt_r.masked_fill(F.one_hot(y_r, NUM_CLASSES).bool(), -1e4).amax(dim=-1)
                    target_margin = (pt_true - pt_other).clamp(0.05, 0.60)

                    fu_true = z_fu_r[idx_r, y_r]
                    fu_other = z_fu_r.masked_fill(F.one_hot(y_r, NUM_CLASSES).bool(), -1e4).amax(dim=-1)
                    l_harm = F.relu(target_margin - (fu_true - fu_other)).mean()
                else:
                    l_harm = train_seg_logits.sum() * 0.0

                total_loss = total_loss + self.w_aux_vis * l_aux + self.w_gate_bce * l_gate + self.w_do_no_harm * l_harm
            else:
                total_loss = total_loss + aux_logits.sum() * 0.0

            # GeoGuide Level-3 Viewpoint-Invariant Prototype Guidance
            if self.training and self.enable_v2p_distill and self.w_v2p_distill > 0.0:
                l_proto = self._compute_geoguide_prototype_guidance(
                    pure_feat_5cm, pure_2d_logits, rel_5.detach(), sp_cons_5.detach(), gt_c
                )
                total_loss = total_loss + self.w_v2p_distill * l_proto
            else:
                total_loss = total_loss + self.v2p_student_proj[1].weight.sum() * 0.0

            out["loss"] = total_loss
            out["loss_fused"] = l_fused.detach()
            out["loss_point"] = l_point.detach()

        with torch.no_grad():
            pred_pt = point_logits.argmax(dim=-1)
            pred_fu = eval_seg_logits.argmax(dim=-1)
            isolated_blind = (~own_vis_5) & (~blind_active)
            self.last_diagnostics = {
                **self.region_matcher.last_diagnostics,
                "active_cameras": int(dino_out["active_cameras"]),
                "own_reliable_vis_ratio": round(float(own_vis_5.float().mean().item()), 4),
                "superpoint_consensus_mean": round(float(sp_cons_5[has_raw_vis].mean().item()) if bool(has_raw_vis.any()) else 1.0, 4),
                "pure_2d_entropy_mean": round(float(h_2d_ent[has_raw_vis].mean().item()) if bool(has_raw_vis.any()) else 1.0, 4),
                "completeness_transfer_ratio": round(float(blind_active.float().mean().item()), 4),
                "isolated_blind_changed_pts": int((pred_pt[isolated_blind] != pred_fu[isolated_blind]).sum().item()),
                "own_gate_mean": round(float(g_own[own_vis_5].mean().item()) if bool(own_vis_5.any()) else 0.0, 4),
                "ready_geo_prototypes": int(self.geo_ema_ready.sum().item()),
            }
        return out
