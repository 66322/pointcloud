"""IMG-FREQ-02 & IMG-FREQ-03: Real 3D Multimodal DITR Hook (Depth-Barrier ALPF/AHPF + Wavelet + Deblur).

Hooks directly into ``pointcept.models.point_transformer_v3.point_transformer_v3m1_image``
(``_ditr_base``) WITHOUT removing DITR's 4-stage decoder injection and WITHOUT mutating
module-global ``api.get_image_feat`` permanently (instance-scoped ``try/finally`` wrapping
on ``backbone.forward`` so multiple models in one process never interfere).

Supported modes (all share strict step-0 identity equivalence via zero-initialized output):
- ``content_alpf``: Pure-PyTorch spatially-variant ALPF/AHPF + Offset Resampling on 27x48 DINO maps.
- ``depth_barrier_alpf``: Adds explicit LiDAR 3D depth-discontinuity barrier BEFORE ALPF softmax,
  blocking foreground/background feature mixing across depth jumps.
- ``shuffled_depth_alpf``: Controlled negative ablation—same depth values per camera but spatially
  permuted across valid tokens, testing whether true 3D boundary alignment drives the gain.
- ``parallel_wavelet_depth_barrier``: Combines Depth-Barrier ALPF/AHPF with the Pre-Encoding
  Parallel High-Res Haar Wavelet detail branch fused at 2x grid (54x96) or native 27x48 grid.
- ``spatial_freq_deblur``: IMG-FREQ-03 upgraded M1 2D spatial + frequency-band token residual,
  paired with normalized-space degradation exposure & ``frequency_band_consistency_loss``.
"""
from __future__ import annotations

import math
from types import MethodType
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from operators import (
    ContentAdaptiveFreqFilter,
    HaarWavelet2D,
    SpatialFreqTokenResidual,
)

DITR_FREQ_MODES = (
    "content_alpf",
    "depth_barrier_alpf",
    "shuffled_depth_alpf",
    "parallel_wavelet_depth_barrier",
    "spatial_freq_deblur",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _gaussian_kernel_1d(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(coords * coords) / (2.0 * float(sigma) * float(sigma)))
    return (kernel / kernel.sum()).to(dtype)


@torch.no_grad()
def apply_ditr_image_degradation(
    images: torch.Tensor,
    condition: str,
    *,
    blur_kernel: int = 31,
    blur_sigma: float = 8.0,
    motion_length: int = 15,
    dark_factor: float = 0.2,
    central_half_only: bool = True,
) -> torch.Tensor:
    """Apply normalized-space visual degradations consistent with ``rgb_quality_consistency``.

    Supports 4D ``(N, 3, H, W)`` or 5D ``(B, V, 3, H, W)`` ImageNet-normalized RGB tensors.
    Darkening uses exact normalized-space scaling ``z' = alpha * z + (alpha - 1) * mean / std``
    (equivalent to multiplying raw RGB by ``alpha`` before ImageNet normalization).
    """
    if condition == "clean":
        return images
    is_5d = images.dim() == 5
    if is_5d:
        b, v, c, h, w = images.shape
        x = images.reshape(b * v, c, h, w).clone()
    else:
        _, c, h, w = images.shape
        x = images.clone()

    orig_dtype = x.dtype
    xf = x.float()

    if condition in ("blur", "seen_blur"):
        r0, r1 = (h // 4, 3 * h // 4) if central_half_only else (0, h)
        c0, c1 = (w // 4, 3 * w // 4) if central_half_only else (0, w)
        region = xf[:, :, r0:r1, c0:c1]
        k = int(blur_kernel)
        if k % 2 == 0:
            k += 1
        k = min(k, max(1, min(region.shape[-2], region.shape[-1]) * 2 - 1))
        if k % 2 == 0:
            k = max(1, k - 1)
        if k > 1:
            pad = k // 2
            k1d = _gaussian_kernel_1d(k, blur_sigma, xf.device, torch.float32)
            kh = k1d.view(1, 1, 1, k).expand(c, 1, 1, k)
            kv = k1d.view(1, 1, k, 1).expand(c, 1, k, 1)
            blurred = F.conv2d(F.pad(region, (pad, pad, 0, 0), mode="reflect"), kh, groups=c)
            blurred = F.conv2d(F.pad(blurred, (0, 0, pad, pad), mode="reflect"), kv, groups=c)
            xf[:, :, r0:r1, c0:c1] = blurred
    elif condition in ("motion_blur", "unseen_motion"):
        k = min(int(motion_length), max(1, w * 2 - 1))
        if k % 2 == 0:
            k = max(1, k - 1)
        if k > 1:
            pad = k // 2
            km = torch.full((c, 1, 1, k), 1.0 / k, device=xf.device, dtype=torch.float32)
            xf = F.conv2d(F.pad(xf, (pad, pad, 0, 0), mode="reflect"), km, groups=c)
    elif condition in ("dark", "unseen_dark"):
        mean = torch.tensor(IMAGENET_MEAN, device=xf.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=xf.device, dtype=torch.float32).view(1, 3, 1, 1)
        alpha = float(dark_factor)
        xf = alpha * xf + (alpha - 1.0) * (mean / std)
    else:
        raise ValueError(f"Unknown DITR image degradation condition: {condition!r}")

    out = xf.to(orig_dtype)
    return out.reshape(b, v, c, h, w) if is_5d else out


def project_sparse_depth_map(
    coord: torch.Tensor,
    image_coord: torch.Tensor,
    image_mask: torch.Tensor,
    offsets: torch.Tensor,
    grid_hw: Tuple[int, int],
    patch_size: float,
    *,
    lab_depth: Optional[torch.Tensor] = None,
    shuffle_valid: bool = False,
    seed: int = 24549500,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rasterize per-point LiDAR range/depth onto ``(B*V, 1, H, W)`` minimum-depth map.

    Uses ``scatter_reduce_(amin)`` purely on GPU/CPU tensors (zero CPU scipy dependency).
    When ``lab_depth`` is absent, uses sensor Euclidean range ``||coord||_2`` as a strictly
    geometric proxy (camera-frame depth is preferred when provided by data pipeline).
    """
    b = int(len(offsets))
    v = int(image_mask.shape[1])
    h, w = int(grid_hw[0]), int(grid_hw[1])
    n_pts = int(image_mask.shape[0])
    device = image_mask.device

    depths = lab_depth.float() if lab_depth is not None else coord.float().norm(dim=-1, keepdim=True).expand(n_pts, v)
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

    sizes = torch.diff(offsets.long(), prepend=offsets.new_zeros(1, dtype=torch.long))
    frame_idx = torch.arange(b, device=device).repeat_interleave(sizes, output_size=n_pts)
    cam_idx = torch.arange(v, device=device)[None, :].expand(n_pts, v)
    cell_idx = ((frame_idx[:, None] * v + cam_idx) * h + y.clamp(0, h - 1)) * w + x.clamp(0, w - 1)

    total_cells = b * v * h * w
    z_min = torch.full((total_cells,), float("inf"), device=device, dtype=torch.float32)
    if bool(valid.any()):
        z_min.scatter_reduce_(0, cell_idx[valid], depths[valid], reduce="amin")

    z_map = z_min.reshape(b * v, 1, h, w)
    v_map = torch.isfinite(z_map)
    z_map = torch.where(v_map, z_map, torch.zeros_like(z_map))

    if shuffle_valid:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z_shuf = z_map.clone()
        for idx in range(b * v):
            mask_i = v_map[idx, 0]
            count = int(mask_i.sum())
            if count > 1:
                perm = torch.randperm(count, generator=gen).to(device)
                vals = z_map[idx, 0][mask_i]
                z_shuf[idx, 0][mask_i] = vals[perm]
        z_map = z_shuf

    return z_map, v_map


def project_lidar_support_mask(
    image_coord: torch.Tensor,
    image_mask: torch.Tensor,
    offsets: torch.Tensor,
    grid_hw: Tuple[int, int],
    patch_size: float,
) -> torch.Tensor:
    """Compute boolean token support mask ``(B, V, H, W)`` where >=1 valid LiDAR point projects."""
    b = int(len(offsets))
    v = int(image_mask.shape[1])
    h, w = int(grid_hw[0]), int(grid_hw[1])
    n_pts = int(image_mask.shape[0])
    device = image_mask.device

    uv = image_coord.float() / float(patch_size)
    x = uv[..., 0].floor().long()
    y = uv[..., 1].floor().long()
    valid = (
        image_mask.bool()
        & torch.isfinite(uv).all(dim=-1)
        & (x >= 0) & (x < w)
        & (y >= 0) & (y < h)
    )
    sizes = torch.diff(offsets.long(), prepend=offsets.new_zeros(1, dtype=torch.long))
    frame_idx = torch.arange(b, device=device).repeat_interleave(sizes, output_size=n_pts)
    cam_idx = torch.arange(v, device=device)[None, :].expand(n_pts, v)
    cell_idx = ((frame_idx[:, None] * v + cam_idx) * h + y.clamp(0, h - 1)) * w + x.clamp(0, w - 1)

    support = torch.zeros((b * v * h * w,), device=device, dtype=torch.bool)
    if bool(valid.any()):
        support[cell_idx[valid]] = True
    return support.reshape(b, v, h, w)


class DepthBarrierFreqFusion(nn.Module):
    """Pure-PyTorch 3D Depth-Barrier Content-Adaptive Frequency Enhancer for DITR.

    Operates on ``maps: (B, V, C, H, W)`` (and optionally full-res RGB ``image: (B, V, 3, H_img, W_img)``
    plus sparse LiDAR depth map ``(B*V, 1, H, W)``). Output is strictly ``maps + delta`` with
    zero-initialized output projection => exact identity at step 0 for all modes.
    Runs internal frequency/filtering computation in float32 (AMP-safe) and casts output back
    to ``maps.dtype``.
    """

    def __init__(
        self,
        channels: int = 1024,
        mode: str = "depth_barrier_alpf",
        bottleneck: int = 64,
        upsample_2x: bool = False,
    ):
        super().__init__()
        if mode not in DITR_FREQ_MODES:
            raise ValueError(f"Unknown DITR freq mode {mode!r}; expected {DITR_FREQ_MODES}")
        self.channels = int(channels)
        self.mode = mode
        self.bottleneck = int(bottleneck)
        self.upsample_2x = bool(upsample_2x)

        if mode == "spatial_freq_deblur":
            self.deblur = SpatialFreqTokenResidual(channels=channels, width=bottleneck)
            self.down = None
            self.freq_filter = None
            self.wavelet = None
            self.wavelet_proj = None
            self.fuse_up = None
        else:
            self.deblur = None
            self.down = nn.Conv2d(channels, bottleneck, kernel_size=1)
            use_db = mode in ("depth_barrier_alpf", "shuffled_depth_alpf", "parallel_wavelet_depth_barrier")
            self.freq_filter = ContentAdaptiveFreqFilter(
                bottleneck,
                use_offset=True,
                max_offset_px=1.0,
                use_depth_barrier=use_db,
            )
            in_fuse = bottleneck * 2
            if mode == "parallel_wavelet_depth_barrier":
                self.wavelet = HaarWavelet2D()
                self.wavelet_proj = nn.Sequential(
                    nn.Conv2d(9, 32, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(4, 32),
                    nn.GELU(),
                    nn.Conv2d(32, bottleneck, kernel_size=3, padding=1),
                    nn.GroupNorm(8, bottleneck),
                    nn.GELU(),
                )
                in_fuse += bottleneck
            else:
                self.wavelet = None
                self.wavelet_proj = None

            self.fuse_up = nn.Sequential(
                nn.Conv2d(in_fuse, bottleneck, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(bottleneck, channels, kernel_size=1),
            )
            nn.init.zeros_(self.fuse_up[-1].weight)
            nn.init.zeros_(self.fuse_up[-1].bias)

        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        maps: torch.Tensor,
        *,
        rgb: Optional[torch.Tensor] = None,
        depth_map: Optional[torch.Tensor] = None,
        depth_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Transform ``maps: (B, V, C, H, W)`` -> enhanced ``(B, V, C, H', W')``."""
        orig_dtype = maps.dtype
        with torch.autocast(device_type=maps.device.type, enabled=False):
            maps_f = maps.float()
            if self.mode == "spatial_freq_deblur":
                out = self.deblur(maps_f)
                self.last_diagnostics = dict(self.deblur.last_stats)
                return out.to(orig_dtype)

            b, v, c, h, w = maps_f.shape
            flat = maps_f.reshape(b * v, c, h, w)
            target_hw = (h * 2, w * 2) if self.upsample_2x else (h, w)
            base = (
                F.interpolate(flat, size=target_hw, mode="bilinear", align_corners=False)
                if self.upsample_2x else flat
            )

            z = self.down(base)
            d_map, d_val = depth_map, depth_valid
            if d_map is not None and d_map.shape[-2:] != target_hw:
                d_map = F.interpolate(d_map.float(), size=target_hw, mode="nearest")
                d_val = F.interpolate(d_val.float(), size=target_hw, mode="nearest") > 0.5

            f_low, f_high = self.freq_filter(z, depth_map=d_map, depth_valid=d_val)
            parts = [f_low, f_high]
            if self.wavelet is not None:
                if rgb is None:
                    raise ValueError("parallel_wavelet_depth_barrier requires aligned RGB tensor")
                if rgb.dim() == 5:
                    rgb_flat = rgb.reshape(b * v, rgb.shape[-3], rgb.shape[-2], rgb.shape[-1]).float()
                elif rgb.dim() == 4:
                    rgb_flat = rgb.float()
                else:
                    raise ValueError(f"Expected 4D or 5D RGB tensor, got {tuple(rgb.shape)}")
                _, lh, hl, hh = self.wavelet(rgb_flat)
                hf = torch.cat((lh, hl, hh), dim=1)
                w_feat = F.adaptive_avg_pool2d(self.wavelet_proj(hf), target_hw)
                parts.append(w_feat)

            delta = self.fuse_up(torch.cat(parts, dim=1))
            out = (base + delta).reshape(b, v, c, target_hw[0], target_hw[1])
            self.last_diagnostics = {
                **self.freq_filter.last_diagnostics,
                "delta_abs_mean": float(delta.detach().abs().mean()),
            }
            return out.to(orig_dtype)


def install_ditr_frequency_guidance(
    model: nn.Module,
    api,
    *,
    mode: str = "depth_barrier_alpf",
    bottleneck: int = 64,
    upsample_2x: bool = False,
) -> DepthBarrierFreqFusion:
    """Attach IMG-FREQ-02/03 cleanly to real DITR without touching 4-stage decoder weights.

    - Registers the module at ``model.lab_freq_fusion`` (NOT inside ``img_enc`` or ``block``
      so it cleanly receives peak LR in ``_ditr_base/setup.py``!).
    - Wraps ``model.backbone.forward`` with an instance-scoped ``try/finally`` hook on
      ``api.get_image_feat`` so ``api.get_image_feat`` is NEVER permanently mutated globally.
    - Stores the most recent enhanced maps (and raw maps when ``capture_maps=True``) on
      ``model._lab_freq_cache`` so ``IMG-FREQ-03`` consistency loss can read the exact student
      feature tensor without a redundant forward pass.
    """
    if getattr(model, "lab_freq_fusion", None) is not None:
        raise RuntimeError("install_ditr_frequency_guidance already installed on this model")
    channels = int(model.backbone.img_enc.output_channels)
    module = DepthBarrierFreqFusion(
        channels=channels, mode=mode, bottleneck=bottleneck, upsample_2x=upsample_2x
    )
    model.add_module("lab_freq_fusion", module)
    model._lab_freq_capture = False
    model._lab_freq_cache = {}
    backbone = model.backbone
    original_backbone_forward = backbone.forward

    def forward_backbone(self, data_dict):
        orig_get_image_feat = api.get_image_feat

        def scoped_get_image_feat(encoder, data):
            maps, cls_tokens, patch_size = orig_get_image_feat(encoder, data)
            effective_patch = patch_size / 2.0 if upsample_2x else float(patch_size)
            target_hw = (
                (maps.shape[-2] * 2, maps.shape[-1] * 2) if upsample_2x else (maps.shape[-2], maps.shape[-1])
            )
            d_map = d_val = None
            if mode in ("depth_barrier_alpf", "shuffled_depth_alpf", "parallel_wavelet_depth_barrier"):
                offsets = data.get("unmix3d_offset", data["offset"]).long()
                d_map, d_val = project_sparse_depth_map(
                    data["coord"],
                    data["image_coord"],
                    data["image_mask"],
                    offsets,
                    target_hw,
                    effective_patch,
                    lab_depth=data.get("lab_depth"),
                    shuffle_valid=(mode == "shuffled_depth_alpf"),
                )
            rgb = data.get("image")
            enhanced = model.lab_freq_fusion(
                maps,
                rgb=rgb,
                depth_map=d_map,
                depth_valid=d_val,
            )
            if model._lab_freq_capture:
                model._lab_freq_cache = {
                    "student_maps": enhanced,
                    "raw_maps": maps.detach(),
                    "patch_size": float(effective_patch),
                }
            return enhanced, cls_tokens, effective_patch

        api.get_image_feat = scoped_get_image_feat
        try:
            return original_backbone_forward(data_dict)
        finally:
            api.get_image_feat = orig_get_image_feat

    backbone.forward = MethodType(forward_backbone, backbone)
    return module
