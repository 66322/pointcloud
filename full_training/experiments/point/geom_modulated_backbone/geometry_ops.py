"""Pure-GPU continuous local geometry, 3D PointROPE, and multi-scale boundary contrast ops.

Zero CPU scipy.cKDTree dependencies (fixing the historical +56% training slowdown of b34).
All grouping operations respect original frame boundaries (safe under Mix3D batches).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def frame_ids_from_offset(offset: Optional[torch.Tensor], count: int, device: torch.device) -> torch.Tensor:
    """Expand cumulative PTv3 ``offset`` into per-point frame indices ``(N,)``."""
    if offset is None:
        return torch.zeros(count, dtype=torch.long, device=device)
    off = torch.as_tensor(offset, dtype=torch.long, device=device).reshape(-1)
    sizes = torch.diff(off, prepend=off.new_zeros(1))
    if int(sizes.sum()) != int(count):
        raise ValueError(f"Offset sum {int(sizes.sum())} != point count {count}")
    return torch.repeat_interleave(torch.arange(len(off), device=device), sizes, output_size=count)


def scatter_softmax(scores: torch.Tensor, group_idx: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Numerically stable per-group softmax for 1D ``scores (N,)`` purely on GPU/CPU tensors."""
    s = scores.float()
    max_per_g = torch.full((num_groups,), float("-inf"), device=s.device, dtype=torch.float32)
    max_per_g.scatter_reduce_(0, group_idx, s, reduce="amax")
    shifted = (s - max_per_g[group_idx]).clamp(-40.0, 0.0)
    exp_s = torch.exp(shifted)
    denom = torch.zeros(num_groups, device=s.device, dtype=torch.float32).index_add_(0, group_idx, exp_s)
    return exp_s / denom[group_idx].clamp_min(1e-12)


@torch.no_grad()
def compute_local_anisotropy(
    coord: torch.Tensor,
    grid_coord: torch.Tensor,
    offset: Optional[torch.Tensor],
    grid_size: float,
    neighborhood_stride: int = 2,
    frames: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute 9-D continuous local geometric invariants purely on GPU via 3x3 covariance eigh.

    Groups points by ``(frame, floor(grid_coord / neighborhood_stride))`` so every 2x2x2
    (or 4x4x4) local neighborhood computes its exact 3x3 spatial covariance matrix and
    eigenvalues ``0 < l1 <= l2 <= l3`` + unit normal ``v1`` (oriented with ``n_z >= 0``).

    Returns:
        desc: ``(N, 9)`` float32 descriptor:
            - ``[0:3]`` sub-neighborhood relative offset ``(p_i - c_g) / grid_size``
            - ``[3]``   Linearity  ``(l3 - l2) / l3``  (high on poles, bicycle frames)
            - ``[4]``   Planarity  ``(l2 - l1) / l3``  (high on roads, sidewalks, walls)
            - ``[5]``   Sphericity ``l1 / l3``         (high on scattered vegetation)
            - ``[6]``   Normal verticality ``|n_z|``   (1 on horizontal surfaces, 0 on vertical)
            - ``[7]``   Relative height offset ``(z_i - c_gz) / grid_size``
            - ``[8]``   Log range ``log1p(||p_i||_2) / 4.0``
        stats: Lightweight regime fractions for mechanism diagnostics.
    """
    n = int(coord.shape[0])
    device = coord.device
    if n == 0:
        return coord.new_zeros((0, 9), dtype=torch.float32), {
            "linear_frac": 0.0, "planar_frac": 0.0, "spherical_frac": 0.0
        }

    p = coord.float()
    g_coord = torch.div(grid_coord.long(), int(neighborhood_stride), rounding_mode="floor")
    f_ids = frame_ids_from_offset(offset, n, device) if frames is None else frames.long()
    keys = torch.cat((f_ids[:, None], g_coord), dim=1)
    _, inv, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    num_g = int(counts.numel())
    cnt_f = counts.float().clamp_min(1.0)

    # Centroids
    centroid = torch.zeros((num_g, 3), device=device, dtype=torch.float32).index_add_(0, inv, p)
    centroid = centroid / cnt_f[:, None]
    diff = p - centroid[inv]  # (N, 3)

    # Local 3x3 covariance per neighborhood: outer product summed with index_add_
    outer = (diff.unsqueeze(2) * diff.unsqueeze(1)).reshape(n, 9)
    cov = torch.zeros((num_g, 9), device=device, dtype=torch.float32).index_add_(0, inv, outer)
    cov = (cov / cnt_f[:, None]).reshape(num_g, 3, 3)
    eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    cov = cov + 1e-6 * eye  # Strictly positive definite without distorting cm-scale eigenvalues

    eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending: l1 <= l2 <= l3
    l1 = eigvals[:, 0].clamp_min(1e-7)
    l2 = eigvals[:, 1].clamp_min(1e-7)
    l3 = eigvals[:, 2].clamp_min(1e-7)

    valid_cov = counts >= 3
    lin = torch.where(valid_cov, (l3 - l2) / l3, torch.zeros_like(l3))
    pln = torch.where(valid_cov, (l2 - l1) / l3, torch.zeros_like(l3))
    sph = torch.where(valid_cov, l1 / l3, torch.ones_like(l3))
    nz = torch.where(valid_cov, eigvecs[:, 2, 0].abs(), torch.zeros_like(l3))

    scale = max(float(grid_size), 1e-4)
    rel_pos = (diff / scale).clamp(-4.0, 4.0)
    rel_z = rel_pos[:, 2:3]
    log_r = torch.log1p(p.norm(dim=-1, keepdim=True)) / 4.0

    desc = torch.cat(
        (rel_pos, lin[inv, None], pln[inv, None], sph[inv, None], nz[inv, None], rel_z, log_r),
        dim=-1,
    )
    stats = {
        "linear_frac": float((lin[inv] > 0.5).float().mean()),
        "planar_frac": float((pln[inv] > 0.5).float().mean()),
        "spherical_frac": float((sph[inv] > 0.35).float().mean()),
        "valid_cov_point_frac": float(valid_cov[inv].float().mean()),
    }
    return desc, stats


def apply_point_rope_3d(
    x: torch.Tensor,
    coord: torch.Tensor,
    *,
    base: float = 100.0,
) -> torch.Tensor:
    """Parameter-free 3D Cartesian PointROPE (LitePT CVPR 2026 equal x:y:z channel split).

    Args:
        x: ``(..., D)`` query or key tensor per point/centroid.
        coord: ``(..., 3)`` 3D Cartesian coordinates (in meters or grid units).
        base: Wavelength base for rotary frequencies.

    Splits the largest multiple of 6 channels equally across ``(x, y, z)`` pairs and rotates
    each 2D subspace independently, leaving any remainder channels untouched (norm-preserving!).
    """
    d = int(x.shape[-1])
    pairs_per_axis = d // 6
    if pairs_per_axis == 0:
        return x
    rot_dim = pairs_per_axis * 6
    orig_dtype = x.dtype
    xf = x.float()
    cf = coord.float()

    freqs = 1.0 / (float(base) ** (torch.arange(pairs_per_axis, device=x.device, dtype=torch.float32) / pairs_per_axis))
    rotated_parts = []
    for axis in range(3):
        sub = xf[..., axis * 2 * pairs_per_axis : (axis + 1) * 2 * pairs_per_axis]
        angles = cf[..., axis : axis + 1] * freqs  # (..., pairs_per_axis)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        x_even = sub[..., 0::2]
        x_odd = sub[..., 1::2]
        out_even = x_even * cos_a - x_odd * sin_a
        out_odd = x_even * sin_a + x_odd * cos_a
        rotated_parts.append(torch.stack((out_even, out_odd), dim=-1).flatten(-2))

    if rot_dim < d:
        rotated_parts.append(xf[..., rot_dim:])
    return torch.cat(rotated_parts, dim=-1).to(orig_dtype)


def gpu_multiscale_boundary_loss(
    feat: torch.Tensor,
    labels: torch.Tensor,
    parent_inverse: torch.Tensor,
    frame_ids: torch.Tensor,
    *,
    ignore_index: int = -1,
    margin: float = 0.2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Pure-GPU hierarchical parent-child contrastive boundary loss (ZERO CPU cKDTree!).

    Identifies mixed-label parent cells (parents whose valid children span >= 2 distinct
    ground-truth semantic classes) purely via vectorized GPU operations. Pulls children
    toward their same-class prototype inside the parent cell and pushes them away from the
    average cross-class prototype inside the SAME parent cell.
    """
    device = feat.device
    valid = (labels != int(ignore_index)) & (labels >= 0) & (labels != 255)
    if int(valid.sum()) < 2:
        zero = feat.sum() * 0.0
        return zero, {"mixed_parent_ratio": 0.0, "boundary_points": 0.0}

    f_v = F.normalize(feat[valid].float(), dim=-1, eps=1e-6)
    y_v = labels[valid].long()
    p_v = parent_inverse[valid].long()
    fr_v = frame_ids[valid].long()

    num_parents = int(p_v.max().item()) + 1
    group_key = fr_v * num_parents + p_v
    _, g_idx, g_cnt = torch.unique(group_key, return_inverse=True, return_counts=True)
    num_g = int(g_cnt.numel())

    # Detect mixed-label parents: min_label != max_label inside group (exact, O(N) GPU!)
    g_min = torch.full((num_g,), 10**9, device=device, dtype=torch.long)
    g_max = torch.full((num_g,), -1, device=device, dtype=torch.long)
    g_min.scatter_reduce_(0, g_idx, y_v, reduce="amin")
    g_max.scatter_reduce_(0, g_idx, y_v, reduce="amax")
    mixed_g = g_min < g_max
    mixed_pt_mask = mixed_g[g_idx]

    mixed_ratio = float(mixed_g.float().mean())
    n_bnd = int(mixed_pt_mask.sum())
    if n_bnd < 2:
        zero = feat.sum() * 0.0
        return zero, {"mixed_parent_ratio": mixed_ratio, "boundary_points": float(n_bnd)}

    # Restrict strictly to boundary points inside mixed-label parents
    fb = f_v[mixed_pt_mask]
    yb = y_v[mixed_pt_mask]
    gb = g_idx[mixed_pt_mask]

    # Compact parent indices
    _, gb_comp, gb_cnt = torch.unique(gb, return_inverse=True, return_counts=True)
    num_mg = int(gb_cnt.numel())

    # Compute (parent, class) prototype mean via unique composite key
    num_cls_span = int(yb.max().item()) + 2
    gc_key = gb_comp * num_cls_span + yb
    _, gc_idx, gc_cnt = torch.unique(gc_key, return_inverse=True, return_counts=True)
    num_gc = int(gc_cnt.numel())

    c = fb.shape[-1]
    gc_sum = torch.zeros((num_gc, c), device=device, dtype=torch.float32).index_add_(0, gc_idx, fb)
    g_sum = torch.zeros((num_mg, c), device=device, dtype=torch.float32).index_add_(0, gb_comp, fb)

    # Same-class prototype (leave-one-out when count > 1, else self -> attract=0)
    same_cnt = gc_cnt[gc_idx]
    same_sum = gc_sum[gc_idx] - fb
    has_same = same_cnt > 1
    same_proto = F.normalize(same_sum / (same_cnt - 1).clamp_min(1).float()[:, None], dim=-1, eps=1e-6)
    attract = torch.where(has_same, 1.0 - (fb * same_proto).sum(dim=-1), torch.zeros_like(fb[:, 0]))

    # Cross-class prototype inside SAME parent: (parent_sum - same_class_sum) / (parent_cnt - same_cnt)
    other_cnt = (gb_cnt[gb_comp] - same_cnt).clamp_min(1)
    other_sum = g_sum[gb_comp] - gc_sum[gc_idx]
    other_proto = F.normalize(other_sum / other_cnt.float()[:, None], dim=-1, eps=1e-6)
    repel = F.relu((fb * other_proto).sum(dim=-1) - float(margin))

    loss = (attract + repel).mean()
    return loss, {
        "mixed_parent_ratio": mixed_ratio,
        "boundary_points": float(n_bnd),
        "attract_mean": float(attract.detach().mean()),
        "repel_mean": float(repel.detach().mean()),
    }


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute gradient of the Lovasz extension w.r.t. sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-12)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def multiclass_lovasz_softmax_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -1,
) -> torch.Tensor:
    """Pure-PyTorch exact multiclass Lovasz-Softmax loss (present-class mean, Pointcept parity)."""
    flat_labels = labels.reshape(-1).long()
    valid = (flat_labels != int(ignore_index)) & (flat_labels >= 0) & (flat_labels != 255)
    if not bool(valid.any()):
        return logits.sum() * 0.0
    probs = F.softmax(logits.float().reshape(-1, logits.shape[-1])[valid], dim=-1)
    y = flat_labels[valid]
    num_classes = probs.shape[-1]
    losses = []
    for c in range(num_classes):
        fg = (y == c).float()
        if float(fg.sum()) == 0.0:
            continue
        errors = (fg - probs[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()
