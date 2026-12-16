"""IMG-FREQ-02 & IMG-FREQ-03: Real 3D Multimodal DITR Hook (Depth-Barrier ALPF/AHPF + Wavelet + Deblur).

Hooks directly into ``pointcept.models.point_transformer_v3.point_transformer_v3m1_image``
(``_ditr_base``) WITHOUT removing DITR's 4-stage decoder injection, ensuring clean
single-variable attribution against D0 (50ep DITR).

Supported modes (all share identical step-0 identity equivalence via zero-initialized output):
- ``content_alpf``: Pure-PyTorch spatially-variant ALPF/AHPF + Offset Resampling on 27x48 DINO maps.
- ``depth_barrier_alpf``: Adds explicit LiDAR 3D depth-discontinuity barrier BEFORE ALPF softmax,
  blocking foreground/background feature mixing across depth jumps.
- ``shuffled_depth_alpf``: Controlled negative ablation—same depth values per camera but spatially
  permuted across valid tokens, testing whether true 3D boundary alignment drives the gain.
- ``parallel_wavelet_depth_barrier``: Combines Depth-Barrier ALPF/AHPF with the Pre-Encoding
  Parallel High-Res Haar Wavelet detail branch fused at 2x grid (54x96) or native 27x48 grid.
- ``spatial_freq_deblur``: IMG-FREQ-03 upgraded M1 2D spatial + frequency-band token residual.
"""
from __future__ import annotations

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
        # Deterministic spatial permutation of valid depth values within each (frame, view)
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


class DepthBarrierFreqFusion(nn.Module):
    """Pure-PyTorch 3D Depth-Barrier Content-Adaptive Frequency Enhancer for DITR.

    Operates on ``maps: (B, V, C, H, W)`` (and optionally full-res RGB ``image: (B, V, 3, H_img, W_img)``
    plus sparse LiDAR depth map ``(B*V, 1, H, W)``). Output is strictly ``maps + delta`` with
    zero-initialized output projection => exact identity at step 0 for all modes!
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
        if self.mode == "spatial_freq_deblur":
            out = self.deblur(maps)
            self.last_diagnostics = dict(self.deblur.last_stats)
            return out

        b, v, c, h, w = maps.shape
        flat = maps.reshape(b * v, c, h, w)
        target_hw = (h * 2, w * 2) if self.upsample_2x else (h, w)
        base = F.interpolate(flat, size=target_hw, mode="bilinear", align_corners=False) if self.upsample_2x else flat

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
            rgb_flat = rgb.reshape(b * v, rgb.shape[-3], rgb.shape[-2], rgb.shape[-1]).float()
            _, lh, hl, hh = self.wavelet(rgb_flat)
            hf = torch.cat((lh, hl, hh), dim=1)
            w_feat = F.adaptive_avg_pool2d(self.wavelet_proj(hf), target_hw)
            parts.append(w_feat.to(f_low.dtype))

        delta = self.fuse_up(torch.cat(parts, dim=1))
        out = (base + delta).reshape(b, v, c, target_hw[0], target_hw[1])
        self.last_diagnostics = {
            **self.freq_filter.last_diagnostics,
            "delta_abs_mean": float(delta.detach().abs().mean()),
        }
        return out


def install_ditr_frequency_guidance(
    model: nn.Module,
    api,
    *,
    mode: str = "depth_barrier_alpf",
    bottleneck: int = 64,
    upsample_2x: bool = False,
) -> DepthBarrierFreqFusion:
    """Attach IMG-FREQ-02/03 cleanly to real DITR without touching 4-stage decoder weights.

    Registers the module at ``model.lab_freq_fusion`` (NOT inside ``img_enc`` or ``block``
    so it cleanly receives peak LR in ``_ditr_base/setup.py``!).
    """
    channels = int(model.backbone.img_enc.output_channels)
    module = DepthBarrierFreqFusion(
        channels=channels, mode=mode, bottleneck=bottleneck, upsample_2x=upsample_2x
    )
    model.add_module("lab_freq_fusion", module)
    original_get_image_feat = api.get_image_feat

    def wrapped_get_image_feat(encoder, data):
        maps, cls_tokens, patch_size = original_get_image_feat(encoder, data)
        effective_patch = patch_size / 2.0 if upsample_2x else float(patch_size)
        target_hw = (maps.shape[-2] * 2, maps.shape[-1] * 2) if upsample_2x else (maps.shape[-2], maps.shape[-1])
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
        enhanced = model.lab_freq_fusion(
            maps,
            rgb=data.get("image"),
            depth_map=d_map,
            depth_valid=d_val,
        )
        return enhanced, cls_tokens, effective_patch

    api.get_image_feat = wrapped_get_image_feat
    return module
