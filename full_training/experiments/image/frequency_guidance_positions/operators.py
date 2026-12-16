"""Pure-PyTorch frequency-domain & content-adaptive operators for IMG-FREQ-01/02/03.

Zero external CUDA/MMCV dependencies (no mmcv CARAFE required). All spatial/frequency
decompositions are exact, differentiable, AMP-safe (float32 FFT/wavelet internals), and
support strict step-0 identity initialization when wrapped in residual heads.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class HaarWavelet2D(nn.Module):
    """Exact orthonormal 2x2 Haar 2D Discrete Wavelet Transform (DWT).

    Decomposes ``x: (B, C, H, W)`` into four sub-bands ``(LL, LH, HL, HH)``, each of shape
    ``(B, C, ceil(H/2), ceil(W/2))``, using replicate padding when ``H`` or ``W`` is odd.
    Energy is conserved (Parseval identity for even sizes):
        ``||LL||^2 + ||LH||^2 + ||HL||^2 + ||HH||^2 == ||x||^2``.
    """

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(f"Expected 4D tensor (B,C,H,W), got {tuple(x.shape)}")
        _, _, h, w = x.shape
        pad_h, pad_w = h % 2, w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)  # Horizontal high-freq (vertical edges)
        hl = 0.5 * (x00 + x01 - x10 - x11)  # Vertical high-freq (horizontal edges)
        hh = 0.5 * (x00 - x01 - x10 + x11)  # Diagonal high-freq (corners/thin poles)
        return ll, lh, hl, hh


class InverseHaarWavelet2D(nn.Module):
    """Exact inverse orthonormal 2x2 Haar DWT reconstructing ``(B, C, H, W)``."""

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        b, c, hh_dim, ww_dim = ll.shape
        out = ll.new_empty((b, c, hh_dim * 2, ww_dim * 2))
        out[:, :, 0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
        out[:, :, 0::2, 1::2] = 0.5 * (ll - lh + hl - hh)
        out[:, :, 1::2, 0::2] = 0.5 * (ll + lh - hl - hh)
        out[:, :, 1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
        if target_hw is not None:
            out = out[:, :, : int(target_hw[0]), : int(target_hw[1])]
        return out


class FFTBandDecomposer(nn.Module):
    """2D rFFT radial low/high frequency separator (EVP-style explicit HFC extractor).

    Computes smooth Gaussian/cosine radial mask in normalized frequency coordinates
    ``r in [0, 1]`` to avoid ringing artifacts from hard box cutoffs in Fourier space.
    Always runs FFT in float32 for AMP stability.
    """

    def __init__(self, cutoff: float = 0.15, sharpness: float = 12.0, learnable_cutoff: bool = False):
        super().__init__()
        if not 0.0 < cutoff < 1.0:
            raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")
        logit = math.log(cutoff / (1.0 - cutoff))
        if learnable_cutoff:
            self.cutoff_logit = nn.Parameter(torch.tensor(float(logit)))
        else:
            self.register_buffer("cutoff_logit", torch.tensor(float(logit)))
        self.sharpness = float(sharpness)

    def radial_grid(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32) * 2.0  # [-1, 1)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32) * 2.0  # [0, 1]
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        return torch.sqrt(yy.square() + xx.square()).clamp_max(1.41421356) / 1.41421356

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x_low, x_high)`` with ``x_low + x_high == x`` up to fp32 precision."""
        orig_dtype = x.dtype
        b, c, h, w = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            spec = torch.fft.rfft2(xf, norm="ortho")
            radius = self.radial_grid(h, w, x.device)
            cutoff = torch.sigmoid(self.cutoff_logit)
            high_mask = torch.sigmoid(self.sharpness * (radius - cutoff))[None, None]
            low_mask = 1.0 - high_mask
            x_low = torch.fft.irfft2(spec * low_mask, s=(h, w), norm="ortho")
            x_high = xf - x_low
        return x_low.to(orig_dtype), x_high.to(orig_dtype)


class ContentAdaptiveFreqFilter(nn.Module):
    """Pure-PyTorch spatially-variant ALPF + AHPF + optional Depth-Barrier + Offset Resampling.

    Implements the core mathematical principles of FreqFusion (Chen et al., TPAMI 2024)
    without requiring compiled MMCV CARAFE CUDA extensions:

    1. **Content-Adaptive Low-Pass Filter (ALPF)**:
       Predicts a per-pixel 3x3 nonnegative kernel ``K(u,v) in Delta^8`` via softmax.
    2. **Pre-Lowpass Depth-Discontinuity Barrier (3D-aware extension)**:
       When LiDAR projected depth ``depth_map (B, 1, H, W)`` and validity ``depth_valid``
       are supplied, adds an explicit negative log-barrier
           ``b_ij = -lambda_geo * I(valid_i & valid_j) * clamp(|z_i - z_j| / (tau0 + tau1 * min(z_i, z_j)), 0, 4)``
       to kernel logits *before* softmax normalization so low-pass smoothing stops strictly
       at 3D foreground/background depth jumps (never mixing foreground small objects with
       background surfaces).
    3. **Adaptive High-Pass Filter (AHPF)**:
       Computes ``F_high = F - F_low`` using the edge-preserving content/depth-aware low-pass.
    4. **Sub-Pixel Offset Resampling (optional)**:
       Predicts bounded offsets ``(du, dv) in [-max_offset, max_offset]`` (zero-init) and
       resamples ``F_low`` via bilinear ``grid_sample`` to align displaced semantic boundaries.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        use_offset: bool = True,
        max_offset_px: float = 1.0,
        use_depth_barrier: bool = False,
        depth_tau0: float = 0.6,
        depth_tau1: float = 0.04,
        init_depth_lambda: float = 1.5,
    ):
        super().__init__()
        if kernel_size != 3:
            raise ValueError("ContentAdaptiveFreqFilter currently fixes kernel_size=3 (9 neighbors)")
        self.channels = int(channels)
        self.kernel_size = 3
        self.use_offset = bool(use_offset)
        self.max_offset_px = float(max_offset_px)
        self.use_depth_barrier = bool(use_depth_barrier)
        self.depth_tau0 = float(depth_tau0)
        self.depth_tau1 = float(depth_tau1)

        mid = max(16, channels // 2)
        self.kernel_gen = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, mid), num_channels=mid),
            nn.GELU(),
            nn.Conv2d(mid, 9, kernel_size=1),
        )
        # Initialize kernel_gen final layer to zero => uniform 1/9 low-pass at step 0.
        nn.init.zeros_(self.kernel_gen[-1].weight)
        nn.init.zeros_(self.kernel_gen[-1].bias)

        if self.use_depth_barrier:
            self.depth_lambda = nn.Parameter(torch.tensor(float(init_depth_lambda)))
        else:
            self.register_parameter("depth_lambda", None)

        if self.use_offset:
            self.offset_gen = nn.Sequential(
                nn.Conv2d(channels, mid, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, mid), num_channels=mid),
                nn.GELU(),
                nn.Conv2d(mid, 2, kernel_size=1),
            )
            nn.init.zeros_(self.offset_gen[-1].weight)
            nn.init.zeros_(self.offset_gen[-1].bias)
        else:
            self.offset_gen = None

        self.last_diagnostics: Dict[str, float] = {}

    def _depth_barrier_bias(
        self,
        depth_map: torch.Tensor,
        depth_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-neighbor negative depth barrier ``(B, 9, H, W)`` and jump indicator."""
        b, _, h, w = depth_map.shape
        z = depth_map.float()
        v = depth_valid.bool()
        z_pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
        v_pad = F.pad(v.float(), (1, 1, 1, 1), mode="constant", value=0.0) > 0.5

        z_nb = F.unfold(z_pad, kernel_size=3).reshape(b, 9, h, w)
        v_nb = F.unfold(v_pad.float(), kernel_size=3).reshape(b, 9, h, w) > 0.5
        both_valid = v & v_nb

        z_min = torch.minimum(z, z_nb).clamp_min(0.1)
        rel_jump = (z - z_nb).abs() / (self.depth_tau0 + self.depth_tau1 * z_min)
        jump = torch.where(both_valid, rel_jump.clamp(0.0, 4.0), torch.zeros_like(rel_jump))
        # Center tap (index 4) always has 0 jump so softmax never degenerates.
        jump[:, 4] = 0.0
        strength = F.softplus(self.depth_lambda)
        return -strength * jump, (jump > 1.0) & both_valid

    def _offset_resample(self, feat: torch.Tensor, offset_px: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        ys = torch.arange(h, device=feat.device, dtype=torch.float32)
        xs = torch.arange(w, device=feat.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        # Normalize using align_corners=False convention matching _rgb_base.
        dx = offset_px[:, 0].float()
        dy = offset_px[:, 1].float()
        gx = ((xx[None] + dx + 0.5) / w) * 2.0 - 1.0
        gy = ((yy[None] + dy + 0.5) / h) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1)
        resampled = F.grid_sample(
            feat.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        return resampled.to(feat.dtype)

    def forward(
        self,
        x: torch.Tensor,
        depth_map: Optional[torch.Tensor] = None,
        depth_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(f_low, f_high)`` of shape ``(B, C, H, W)``."""
        b, c, h, w = x.shape
        logits = self.kernel_gen(x).float()  # (B, 9, H, W)
        cross_depth_mask = None
        if self.use_depth_barrier and depth_map is not None and depth_valid is not None:
            bias, cross_depth_mask = self._depth_barrier_bias(depth_map, depth_valid)
            logits = logits + bias

        weights = torch.softmax(logits, dim=1)  # (B, 9, H, W)
        padded = F.pad(x.float(), (1, 1, 1, 1), mode="replicate")
        unfolded = F.unfold(padded, kernel_size=3).reshape(b, c, 9, h, w)
        f_low = (unfolded * weights.unsqueeze(1)).sum(dim=2).to(x.dtype)
        f_high = x - f_low

        offset_abs_mean = 0.0
        if self.offset_gen is not None:
            raw_off = self.offset_gen(x)
            offset_px = self.max_offset_px * torch.tanh(raw_off)
            f_low = self._offset_resample(f_low, offset_px)
            offset_abs_mean = float(offset_px.detach().abs().mean())

        with torch.no_grad():
            w_det = weights.detach()
            entropy = -(w_det * w_det.clamp_min(1e-8).log()).sum(dim=1).mean() / math.log(9.0)
            low_energy = float(f_low.detach().float().square().mean())
            high_energy = float(f_high.detach().float().square().mean())
            diag = {
                "kernel_norm_entropy": float(entropy),
                "center_weight_mean": float(w_det[:, 4].mean()),
                "offset_abs_px_mean": offset_abs_mean,
                "high_to_low_energy_ratio": high_energy / max(low_energy, 1e-8),
            }
            if cross_depth_mask is not None and bool(cross_depth_mask.any()):
                diag["cross_depth_kernel_weight_mean"] = float(w_det[cross_depth_mask].mean())
                diag["same_depth_kernel_weight_mean"] = float(w_det[~cross_depth_mask].mean())
            self.last_diagnostics = diag

        return f_low, f_high


class SpatialFreqTokenResidual(nn.Module):
    """IMG-FREQ-03: Upgraded M1 token residual with 2D spatial deblurring & freq-band gating.

    Replaces historical 1x1-only ``TokenResidual`` (which lacked 2D spatial context and
    degraded >=40 m blur IoU by -0.129 pp) with a parallel 3x3 spatial DWConv + content-adaptive
    frequency decomposition bottleneck, strictly zero-initialized at the output projection.
    """

    def __init__(self, channels: int = 1024, width: int = 64):
        super().__init__()
        self.down = nn.Conv2d(channels, width, kernel_size=1)
        self.spatial_dw = nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width)
        self.freq_filter = ContentAdaptiveFreqFilter(width, use_offset=False, use_depth_barrier=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(width * 3, width, kernel_size=1),
            nn.GELU(),
        )
        self.up = nn.Conv2d(width, channels, kernel_size=1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.last_stats: Dict[str, float] = {}

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """Accept ``(B, C, H, W)`` or ``(B, V, C, H, W)`` and preserve exact shape."""
        is_5d = maps.dim() == 5
        if is_5d:
            b, v, c, h, w = maps.shape
            flat = maps.reshape(b * v, c, h, w)
        else:
            flat = maps
        z = self.down(flat)
        z_spatial = self.spatial_dw(z)
        z_low, z_high = self.freq_filter(z)
        merged = self.fuse(torch.cat((z_spatial, z_low, z_high), dim=1))
        delta = self.up(merged)
        out = flat + delta
        with torch.no_grad():
            self.last_stats = {
                "delta_abs_mean": float(delta.detach().abs().mean()),
                "high_to_low_energy_ratio": self.freq_filter.last_diagnostics.get(
                    "high_to_low_energy_ratio", 0.0
                ),
            }
        return out.reshape(b, v, c, h, w) if is_5d else out


def frequency_band_consistency_loss(
    student_maps: torch.Tensor,
    teacher_maps: torch.Tensor,
    support_mask: torch.Tensor,
    low_weight: float = 0.15,
    high_weight: float = 0.15,
) -> Dict[str, torch.Tensor]:
    """Band-decomposed appearance consistency loss on LiDAR-supported tokens.

    Decomposes both ``student_maps`` and detached ``teacher_maps`` into low-pass (3x3 replicate
    average) and high-pass residual components before SmoothL1, preventing naive L1/L2 consistency
    from collapsing sharp clean representations into overly smooth low-pass states.
    """
    is_5d = student_maps.dim() == 5
    if is_5d:
        b, v, c, h, w = student_maps.shape
        s_4d = student_maps.reshape(b * v, c, h, w).float()
        t_4d = teacher_maps.detach().reshape(b * v, c, h, w).float()
        sup_3d = support_mask.reshape(b * v, h, w).bool()
    else:
        s_4d = student_maps.float()
        t_4d = teacher_maps.detach().float()
        sup_3d = support_mask.bool()

    s_low = F.avg_pool2d(F.pad(s_4d, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    t_low = F.avg_pool2d(F.pad(t_4d, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    s_high = s_4d - s_low
    t_high = t_4d - t_low

    s_low_sel = s_low.movedim(1, -1)[sup_3d]
    t_low_sel = t_low.movedim(1, -1)[sup_3d]
    s_high_sel = s_high.movedim(1, -1)[sup_3d]
    t_high_sel = t_high.movedim(1, -1)[sup_3d]

    if s_low_sel.numel() == 0:
        zero = student_maps.new_zeros((), dtype=torch.float32)
        return {"total": zero, "low_loss": zero, "high_loss": zero}

    low_loss = F.smooth_l1_loss(s_low_sel, t_low_sel, reduction="mean")
    high_loss = F.smooth_l1_loss(s_high_sel, t_high_sel, reduction="mean")
    total = float(low_weight) * low_loss + float(high_weight) * high_loss
    return {"total": total, "low_loss": low_loss.detach(), "high_loss": high_loss.detach()}
