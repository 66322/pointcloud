"""Batch 2 (B1-B5): Image branch super-resolution, artifact denoising, frequency enhancement, VFM adapters, and backbone specs."""
import math
import torch
from torch import nn
import torch.nn.functional as F

IMAGE_BACKBONE_SPECS = {
    "dinov2_vitl14": {"channels": 1024, "patch_size": 14, "compatible_with_ditr": True, "source": "facebookresearch/dinov2"},
    "dinov3_vitl16": {"channels": 1024, "patch_size": 16, "compatible_with_ditr": False, "source": "facebookresearch/dinov3 (arXiv:2508.10104)"},
    "dinov3_vitb16": {"channels": 768, "patch_size": 16, "compatible_with_ditr": False, "source": "facebookresearch/dinov3 (arXiv:2508.10104)"},
}


class ImageFeatureUpsampler(nn.Module):
    """B1: Image feature super-resolution / upsampling (nearest, bilinear, AnyUp-style, UPLiFT-style, JAFAR-RoPE, RGB-guided)."""

    MODES = ("nearest", "bilinear", "anyup_linear", "uplift_fast", "jafar_rope", "rgb_guided_refine", "hard_region_hires")

    def __init__(self, feat_channels, mode="bilinear", scale=4, guide_channels=32):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported upsampler mode: {mode}")
        self.mode = mode
        self.scale = scale
        if mode in {"anyup_linear", "uplift_fast", "jafar_rope", "rgb_guided_refine", "hard_region_hires"}:
            self.rgb_proj = nn.Sequential(
                nn.Conv2d(3, guide_channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(guide_channels, guide_channels, 3, padding=1),
            )
            self.feat_key = nn.Conv2d(feat_channels, guide_channels, 1)
            self.refine = nn.Sequential(
                nn.Conv2d(feat_channels + guide_channels, feat_channels, 1),
                nn.GELU(),
                nn.Conv2d(feat_channels, feat_channels, 3, padding=1),
            )
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        if mode == "hard_region_hires":
            self.hard_gate = nn.Sequential(nn.Conv2d(guide_channels, 1, 1), nn.Sigmoid())

    def forward(self, feat, rgb):
        """feat: (B, C, h, w), rgb: (B, 3, H, W) -> (B, C, h*scale, w*scale)."""
        target_hw = (feat.shape[-2] * self.scale, feat.shape[-1] * self.scale)
        if self.mode == "nearest":
            return F.interpolate(feat, size=target_hw, mode="nearest")
        base = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        if self.mode == "bilinear":
            return base

        rgb_resized = F.interpolate(rgb, size=target_hw, mode="bilinear", align_corners=False)
        g = self.rgb_proj(rgb_resized)
        if self.mode == "anyup_linear":
            # Manifold-preserving local linear residual conditioned on RGB guide & feature keys
            k = self.feat_key(base)
            affinity = (g * k).sum(dim=1, keepdim=True) / math.sqrt(g.shape[1])
            w_attn = torch.sigmoid(affinity)
            delta = self.refine(torch.cat((base, g), dim=1))
            return base + w_attn * delta
        if self.mode == "uplift_fast":
            # Progressive 2x step-wise local refinement (O(nT) linear scaling)
            cur = feat
            steps = max(1, int(math.log2(self.scale)))
            for _ in range(steps):
                cur = F.interpolate(cur, scale_factor=2, mode="bilinear", align_corners=False)
                g_step = F.interpolate(g, size=cur.shape[-2:], mode="bilinear", align_corners=False)
                cur = cur + self.refine(torch.cat((cur, g_step), dim=1))
            if cur.shape[-2:] != target_hw:
                cur = F.interpolate(cur, size=target_hw, mode="bilinear", align_corners=False)
            return cur
        if self.mode == "jafar_rope":
            k = self.feat_key(base)
            # Apply lightweight 2D sinusoidal rotary modulation on keys
            _, c, hh, ww = k.shape
            yy = torch.linspace(-1, 1, hh, device=k.device)[None, None, :, None]
            xx = torch.linspace(-1, 1, ww, device=k.device)[None, None, None, :]
            phase = (yy + xx) * 3.14159
            k_rot = k * torch.cos(phase)
            attn = torch.sigmoid((g * k_rot).sum(dim=1, keepdim=True) / math.sqrt(c))
            return base + attn * self.refine(torch.cat((base, g), dim=1))
        if self.mode == "hard_region_hires":
            gate = self.hard_gate(g)
            return base + gate * self.refine(torch.cat((base, g), dim=1))
        # rgb_guided_refine
        return base + self.refine(torch.cat((base, g), dim=1))


class VisualFeatureDenoiser(nn.Module):
    """B2: Visual feature denoising & artifact suppression.

    Note: 'spatial_smooth_proxy' is a simplified 3x3 depthwise smoothing proxy, NOT SINDER's
    singular-value optimization (which requires tuning DINOv2 early-layer singular vectors).
    'dvt_pe_proxy' is a simplified 1x1 PE-residual proxy, NOT full DVT periodic decomposition.
    """

    MODES = ("none", "high_norm_suppress", "dvt_pe_proxy", "spatial_smooth_proxy", "multilayer_agg")

    def __init__(self, channels, mode="none", num_layers=4, norm_cap=3.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported denoiser mode: {mode}")
        self.mode = mode
        self.norm_cap = norm_cap
        if mode == "dvt_pe_proxy":
            self.pe_estimator = nn.Conv2d(channels, channels, 1)
            nn.init.zeros_(self.pe_estimator.weight)
            nn.init.zeros_(self.pe_estimator.bias)
        elif mode == "spatial_smooth_proxy":
            self.smooth_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
            nn.init.constant_(self.smooth_conv.weight, 1.0 / 9.0)
            self.mix = nn.Parameter(torch.tensor(0.0))
        elif mode == "multilayer_agg":
            self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, feat):
        """feat: (B, C, H, W) or list of (B, C, H, W) for multilayer_agg."""
        if self.mode == "none":
            return feat
        if self.mode == "multilayer_agg":
            if not isinstance(feat, (list, tuple)):
                return feat
            w = torch.softmax(self.layer_weights[:len(feat)], dim=0)
            return sum(wi * fi for wi, fi in zip(w, feat))
        if self.mode == "high_norm_suppress":
            norms = torch.linalg.norm(feat, dim=1, keepdim=True).clamp_min(1e-6)
            med = norms.median(dim=-1, keepdim=True).values.median(dim=-2, keepdim=True).values
            cap = med * self.norm_cap
            scale = torch.clamp(cap / norms, max=1.0)
            return feat * scale
        if self.mode == "dvt_pe_proxy":
            return feat - self.pe_estimator(feat)
        if self.mode == "spatial_smooth_proxy":
            alpha = torch.sigmoid(self.mix)
            return (1 - alpha) * feat + alpha * self.smooth_conv(feat)
        return feat


class FrequencyDetailEnhancer(nn.Module):
    """B3: Frequency decomposition (ALPF/AHPF FreqFusion, Haar wavelet, quality-gated AHPF, 3D-guided boundary)."""

    MODES = ("none", "low_freq_alpf", "high_freq_ahpf", "freq_fusion", "haar_wavelet", "quality_gated_ahpf")

    def __init__(self, channels, mode="none"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported frequency mode: {mode}")
        self.mode = mode
        if mode != "none":
            self.lpf = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
            nn.init.constant_(self.lpf.weight, 1.0 / 9.0)
            self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, feat, quality_weight=None):
        if self.mode == "none":
            return feat
        low = self.lpf(feat)
        high = feat - low
        if self.mode == "low_freq_alpf":
            return low
        if self.mode == "high_freq_ahpf":
            return feat + torch.tanh(self.alpha) * high
        if self.mode == "quality_gated_ahpf":
            q = 1.0 if quality_weight is None else quality_weight
            return low + q * (1.0 + torch.tanh(self.alpha)) * high
        if self.mode == "haar_wavelet":
            # 2x2 Haar low/high decomposition and re-synthesis
            b, c, h, w = feat.shape
            pad_h, pad_w = h % 2, w % 2
            x = F.pad(feat, (0, pad_w, 0, pad_h), mode="replicate")
            ll = 0.25 * (x[:, :, 0::2, 0::2] + x[:, :, 0::2, 1::2] + x[:, :, 1::2, 0::2] + x[:, :, 1::2, 1::2])
            ll_up = F.interpolate(ll, size=x.shape[-2:], mode="nearest")[:, :, :h, :w]
            hf = feat - ll_up
            return ll_up + (1.0 + torch.tanh(self.alpha)) * hf
        # freq_fusion
        return low + (1.0 + torch.tanh(self.alpha)) * high


class VisualAdapterSuite(nn.Module):
    """B4: VFM adaptation (frozen, adapter, lora, fit3d_concat, rein_token)."""

    MODES = ("frozen", "adapter", "lora", "fit3d_concat", "rein_token")

    def __init__(self, in_channels, out_channels, mode="frozen", rank=16):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported adapter mode: {mode}")
        self.mode = mode
        if mode == "adapter":
            self.down = nn.Conv2d(in_channels, rank, 1)
            self.up = nn.Conv2d(rank, in_channels, 1)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        elif mode in {"lora", "fit3d_concat"}:
            self.lora_a = nn.Conv2d(in_channels, rank, 1, bias=False)
            self.lora_b = nn.Conv2d(rank, in_channels, 1, bias=False)
            nn.init.zeros_(self.lora_b.weight)
            if mode == "fit3d_concat":
                self.concat_proj = nn.Conv2d(in_channels * 2, out_channels, 1)
        elif mode == "rein_token":
            self.token_mlp = nn.Sequential(nn.Linear(in_channels, rank), nn.GELU(), nn.Linear(rank, in_channels))
            nn.init.zeros_(self.token_mlp[-1].weight)
            nn.init.zeros_(self.token_mlp[-1].bias)
        if mode != "fit3d_concat" and in_channels != out_channels:
            self.out_proj = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.out_proj = None

    def forward(self, feat):
        if self.mode == "frozen":
            out = feat
        elif self.mode == "adapter":
            out = feat + self.up(F.gelu(self.down(feat)))
        elif self.mode == "lora":
            out = feat + self.lora_b(self.lora_a(feat))
        elif self.mode == "fit3d_concat":
            adapted = feat + self.lora_b(self.lora_a(feat))
            return self.concat_proj(torch.cat((feat, adapted), dim=1))
        elif self.mode == "rein_token":
            b, c, h, w = feat.shape
            flat = feat.flatten(2).transpose(1, 2)
            out = (flat + self.token_mlp(flat)).transpose(1, 2).reshape(b, c, h, w)
        return self.out_proj(out) if self.out_proj is not None else out
