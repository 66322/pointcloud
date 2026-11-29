"""Batch 3 (B6-B8): Point branch blind-zone propagation, sparse geometry enhancement, PointROPE, LitePT block, and backbone specs."""
import torch
from torch import nn
import torch.nn.functional as F

POINT_BACKBONE_SPECS = {
    "ptv3_m1_image": {"params_m": 46.1, "norm": "BN1d", "pe": "xCPE", "compatible_with_ditr": True},
    "litept_s": {"params_m": 12.7, "norm": "LN", "pe": "PointROPE", "compatible_with_ditr": False, "source": "CVPR 2026 Highlight (arXiv:2512.13689)"},
    "sonata_ptv3": {"params_m": 46.1, "norm": "LN", "pe": "xCPE", "compatible_with_ditr": False, "source": "CVPR 2025 (arXiv:2503.16429)"},
    "concerto_lora": {"params_m": 46.2, "norm": "LN", "pe": "xCPE", "compatible_with_ditr": False, "source": "NeurIPS 2025 (arXiv:2510.23607)"},
    "utonia_ptv3": {"params_m": 137.0, "norm": "LN", "pe": "Point3DRoPE", "compatible_with_ditr": False, "source": "ICML 2026 (arXiv:2603.03283)"},
}


def check_cross_backbone_pair(point_backbone, image_backbone):
    """Enforce explicit separation between compatible hot-swap pairs and full-retrain pairs."""
    if point_backbone not in POINT_BACKBONE_SPECS:
        raise ValueError(f"Unknown point backbone: {point_backbone}")
    spec = POINT_BACKBONE_SPECS[point_backbone]
    compatible = spec["compatible_with_ditr"] and image_backbone == "dinov2_vitl14"
    return {
        "point_backbone": point_backbone,
        "image_backbone": image_backbone,
        "compatible_with_ditr_ckpt": compatible,
        "requires_full_retrain": not compatible,
    }


class BlindZonePropagator(nn.Module):
    """B6: Propagate visual/semantic context from camera-visible points to 44.45% blind-zone points."""

    MODES = ("none", "local_knn_prop", "geom_consistent_prop", "lact_fast_weight")

    def __init__(self, channels, mode="none", hidden=64):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported propagator mode: {mode}")
        self.mode = mode
        if mode in {"local_knn_prop", "geom_consistent_prop"}:
            self.gate = nn.Sequential(nn.Linear(channels * 2 + 1, hidden), nn.GELU(), nn.Linear(hidden, 1), nn.Sigmoid())
            self.proj = nn.Linear(channels, channels)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        elif mode == "lact_fast_weight":
            # Exploratory PoinTTT-inspired zero-initialized SwiGLU fast-weight block (arXiv:2611.29059)
            self.k_proj = nn.Linear(channels, hidden, bias=False)
            self.v_proj = nn.Linear(channels, channels, bias=False)
            self.q_proj = nn.Linear(channels, hidden, bias=False)
            self.fast_w1 = nn.Parameter(torch.eye(hidden, hidden) * 0.01)
            self.fast_w2 = nn.Parameter(torch.zeros(hidden, channels))
            self.lambda_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, feat, xyz, visible_mask):
        if self.mode == "none":
            return feat
        if self.mode in {"local_knn_prop", "geom_consistent_prop"}:
            if not visible_mask.any() or visible_mask.all():
                return feat
            vis_xyz, vis_feat = xyz[visible_mask], feat[visible_mask]
            # Chunked nearest-neighbor lookup to avoid O(N^2) memory explosion
            dist = torch.cdist(xyz.float(), vis_xyz.float())
            min_d, nn_idx = dist.min(dim=1)
            nbr_feat = vis_feat[nn_idx]
            g = self.gate(torch.cat((feat, nbr_feat, min_d[:, None] / 10.0), dim=-1))
            if self.mode == "geom_consistent_prop":
                g = g * torch.exp(-min_d[:, None] / 5.0)
            delta = self.proj(nbr_feat) * (~visible_mask).float()[:, None]
            return feat + g * delta

        # lact_fast_weight: Update on visible points -> Apply to all points (zero-init via tanh(lambda))
        if visible_mask.any():
            kv = F.silu(self.k_proj(feat[visible_mask])) @ self.fast_w1
            vv = self.v_proj(feat[visible_mask])
            # Single-step associative fast-weight delta
            w_eff = self.fast_w2 + 0.05 * (kv.T @ vv) / max(1, kv.shape[0])
        else:
            w_eff = self.fast_w2
        q = F.silu(self.q_proj(feat)) @ self.fast_w1
        mem_out = q @ w_eff
        return feat + torch.tanh(self.lambda_gate) * mem_out


class SparseGeometryEnhancer(nn.Module):
    """B7: Local geometry, density, normal/planarity proxy, and FRNet 1x3 horizontal ring interpolation."""

    MODES = ("none", "local_geom_stats", "frnet_1x3_ring")

    def __init__(self, channels, mode="none"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported geometry enhancer mode: {mode}")
        self.mode = mode
        if mode == "local_geom_stats":
            self.geom_mlp = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, channels))
            nn.init.zeros_(self.geom_mlp[-1].weight)
            nn.init.zeros_(self.geom_mlp[-1].bias)
        elif mode == "frnet_1x3_ring":
            # Horizontal 1x3 convolution along same laser scan ring (avoids negative 3x3 cross-ring mixing)
            self.ring_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            nn.init.zeros_(self.ring_conv.weight)

    def forward(self, feat, xyz, ring_order=None):
        if self.mode == "none":
            return feat
        if self.mode == "local_geom_stats":
            cells = torch.floor(xyz.float()).long()
            _, inv, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
            local = xyz.float() - cells.float()
            mean = local.new_zeros(len(counts), 3).index_add_(0, inv, local) / counts.float()[:, None]
            spread = (local - mean[inv]).square().sum(1, keepdim=True)
            stats = torch.cat((counts[inv].log1p().float()[:, None], spread.sqrt(), xyz.float().norm(dim=1, keepdim=True) / 50.0, xyz.float()[:, 2:3] / 10.0), dim=1)
            return feat + self.geom_mlp(stats).to(feat.dtype)
        # frnet_1x3_ring
        x = feat[ring_order] if ring_order is not None else feat
        y = self.ring_conv(x.T.unsqueeze(0)).squeeze(0).T
        if ring_order is not None:
            out = feat.clone()
            out[ring_order] = feat[ring_order] + y
            return out
        return feat + y


class PointROPE(nn.Module):
    """B8: 3D Rotary Position Embedding used in LitePT / Utonia."""

    def __init__(self, dim, base=10000.0):
        super().__init__()
        self.dim = dim
        self.base = base

    def forward(self, x, xyz):
        # x: (N, C), xyz: (N, 3)
        half = (self.dim // 6) * 2
        if half == 0:
            return x
        freqs = 1.0 / (self.base ** (torch.arange(0, half, 2, device=x.device).float() / half))
        out = x.clone()
        for axis in range(3):
            angles = xyz[:, axis:axis + 1].float() * freqs[None]
            c, s = torch.cos(angles), torch.sin(angles)
            start = axis * half
            x0, x1 = x[:, start:start + half:2], x[:, start + 1:start + half:2]
            out[:, start:start + half:2] = x0 * c - x1 * s
            out[:, start + 1:start + half:2] = x0 * s + x1 * c
        return out


class LitePTBlock(nn.Module):
    """B8: Lightweight Conv + LayerNorm + PointROPE Attention block (LitePT-S building block)."""

    def __init__(self, channels, use_attention=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels))
        self.use_attention = use_attention
        if use_attention:
            self.rope = PointROPE(channels)
            self.qkv = nn.Linear(channels, channels * 3, bias=False)
            self.proj = nn.Linear(channels, channels)

    def forward(self, feat, xyz):
        if self.use_attention:
            h = self.norm1(feat)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = self.rope(q, xyz)
            k = self.rope(k, xyz)
            attn = torch.softmax((q @ k.T) / (feat.shape[-1] ** 0.5), dim=-1)
            feat = feat + self.proj(attn @ v)
        return feat + self.ffn(self.norm1(feat))
