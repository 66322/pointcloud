"""Dual-sided modality quality cues & Asymmetric Modality Dropout (AMD) for FUSE-QUAL-02.

Strictly zero ground-truth label or perturbation-type leakage: all quality cues are derived
solely from observable test-time inputs (RGB image statistics, detached pure-point entropy,
detached-point vs auxiliary-vision JS divergence, and LiDAR range/density).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch.nn import functional as F


@torch.no_grad()
def extract_camera_quality_maps(
    images: torch.Tensor,
    target_hw: Tuple[int, int],
) -> torch.Tensor:
    """Compute observable 3-channel camera appearance quality maps aligned to token grid.

    Args:
        images: ``(B, V, 3, H_img, W_img)`` input RGB tensor.
        target_hw: ``(H_tok, W_tok)`` target token grid (e.g. ``(27, 48)``).

    Returns:
        quality_map: ``(B, V, 3, H_tok, W_tok)`` float32 channels:
            - ``[0]`` log local Laplacian sharpness (drops cleanly under Gaussian/motion blur!)
            - ``[1]`` local luminance mean (drops under dark/low-light!)
            - ``[2]`` local contrast std (drops under haze/fog/overexposure!)
    """
    b, v, c, h, w = images.shape
    flat = images.detach().float().reshape(b * v, c, h, w)
    # Luminance proxy (channel mean works cleanly on ImageNet-normalized or [0,1] RGB)
    lum = flat.mean(dim=1, keepdim=True)  # (BV, 1, H, W)

    # 3x3 discrete Laplacian filter for local edge/blur energy
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=flat.device, dtype=torch.float32,
    ).reshape(1, 1, 3, 3)
    lap = F.conv2d(F.pad(lum, (1, 1, 1, 1), mode="replicate"), lap_k)
    sharp_pool = F.adaptive_avg_pool2d(lap.square(), target_hw)
    log_sharp = torch.log1p(sharp_pool.clamp_min(0.0) * 10.0) / 4.0

    lum_mean = F.adaptive_avg_pool2d(lum, target_hw)
    lum_sq = F.adaptive_avg_pool2d(lum.square(), target_hw)
    contrast_std = (lum_sq - lum_mean.square()).clamp_min(1e-6).sqrt()

    q_map = torch.cat((log_sharp, lum_mean, contrast_std), dim=1)
    return q_map.reshape(b, v, 3, int(target_hw[0]), int(target_hw[1]))


def normalized_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Normalized Shannon entropy in ``[0, 1]`` of shape ``(..., 1)``."""
    probs = logits.float().softmax(dim=-1)
    num_c = logits.shape[-1]
    ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1, keepdim=True)
    return ent / math.log(max(num_c, 2))


def compute_cross_modal_js(
    point_logits: torch.Tensor,
    vis_logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric Jensen-Shannon divergence ``JS(p_pt || p_vis)`` in ``[0, 1]`` + ``H(p_vis)``.

    Strictly detaches ``point_logits`` so cross-modal quality cues never distort the point head.
    """
    p_pt = point_logits.detach().float().softmax(dim=-1).clamp_min(1e-7)
    p_vis = vis_logits.detach().float().softmax(dim=-1).clamp_min(1e-7)
    m = 0.5 * (p_pt + p_vis)
    kl_pt = (p_pt * (p_pt.log() - m.log())).sum(dim=-1, keepdim=True)
    kl_vis = (p_vis * (p_vis.log() - m.log())).sum(dim=-1, keepdim=True)
    js = (0.5 * (kl_pt + kl_vis) / math.log(2.0)).clamp(0.0, 1.0)
    vis_ent = normalized_entropy(vis_logits.detach())
    return js, vis_ent


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def darken_normalized_image(
    images: torch.Tensor,
    factor: float = 0.25,
    *,
    is_imagenet_normalized: bool = True,
) -> torch.Tensor:
    """Apply exact low-light attenuation in ImageNet-normalized space (raw pixel * factor).

    In normalized space ``z = (x - mean) / std``, scaling raw pixel ``x' = factor * x`` yields
    ``z' = factor * z + (factor - 1) * (mean / std)``. Multiplying ``z`` directly by ``factor``
    would pull pixels toward mid-gray ``mean`` instead of dark black.
    """
    orig_dtype = images.dtype
    xf = images.float()
    alpha = float(factor)
    if not is_imagenet_normalized:
        return (xf * alpha).to(orig_dtype)
    shape = (1, 1, 3, 1, 1) if xf.dim() == 5 else (1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=xf.device, dtype=torch.float32).view(*shape)
    std = torch.tensor(IMAGENET_STD, device=xf.device, dtype=torch.float32).view(*shape)
    return (alpha * xf + (alpha - 1.0) * (mean / std)).to(orig_dtype)


@torch.no_grad()
def apply_asymmetric_modality_dropout(
    images: torch.Tensor,
    image_mask: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
    dark_factor: float = 0.25,
    is_imagenet_normalized: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """PanDA-inspired Asymmetric Modality Dropout (AMD) for calibrated dual-sided gating.

    Regimes per batch:
    - 40%: Clean full 6 cameras
    - 25%: Random subset of 1..V-1 cameras kept (partial camera outage)
    - 15%: Complete 0-camera outage (pure-point fallback training)
    - 20%: Appearance degradation on random subset of views (blur or dark attenuation)
    """
    u = float(torch.rand((), generator=generator).item())
    v = int(image_mask.shape[1])
    if u < 0.40:
        return images, image_mask, {"amd_regime": "clean_full", "active_views": v}
    if u < 0.65:
        keep_n = int(torch.randint(1, max(v, 2), (1,), generator=generator).item())
        perm = torch.randperm(v, generator=generator)[:keep_n]
        keep = torch.zeros(v, dtype=torch.bool, device=image_mask.device)
        keep[perm.to(image_mask.device)] = True
        return images, image_mask & keep[None, :], {"amd_regime": "partial_cam_drop", "active_views": keep_n}
    if u < 0.80:
        return images, torch.zeros_like(image_mask, dtype=torch.bool), {"amd_regime": "zero_cam", "active_views": 0}

    # Appearance degradation on ~half the views (either blur or dark attenuation)
    deg_img = images.clone()
    deg_views = torch.rand(v, generator=generator) < 0.5
    if not bool(deg_views.any()):
        deg_views[0] = True
    is_blur = float(torch.rand((), generator=generator).item()) < 0.5
    for vi in range(v):
        if not bool(deg_views[vi]):
            continue
        view_t = deg_img[:, vi]  # (B, 3, H, W)
        if is_blur:
            # Fast separable 9x9 box/Gaussian blur approximation
            k = 9
            pad = k // 2
            view_b = F.avg_pool2d(F.pad(view_t, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
            deg_img[:, vi] = F.avg_pool2d(F.pad(view_b, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
        else:
            deg_img[:, vi] = darken_normalized_image(
                view_t, factor=dark_factor, is_imagenet_normalized=is_imagenet_normalized
            )
    return deg_img, image_mask, {
        "amd_regime": "degrade_blur" if is_blur else "degrade_dark",
        "degraded_views": int(deg_views.sum()),
    }
