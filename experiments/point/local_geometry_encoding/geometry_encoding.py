"""B7 几何编码：点云自身几何信息怎么进入特征（表面描述子、稀疏几何增强、三维旋转位置编码）。

从 `branch.py` 拆出（2026-12-10）。**这些机制尚未接线到训练入口**，因此不构成已验证结论；
它们需要的对照条件与 B6 传播不同（几何量本身的可分性），硬并进传播实验会让变量不唯一。
"""
import torch
from torch import nn
import torch.nn.functional as F

# 与 B6 传播共用 kNN 原语（本目录无入口脚本，按包路径导入）
from experiments.point.blind_zone_propagation.propagation import (
    chunked_nearest_neighbor, exact_neighbors)


POINT_BACKBONE_SPECS = {
    "ptv3_m1_image": {"params_m": 46.1, "norm": "BN1d", "pe": "xCPE", "compatible_with_ditr": True},
    "litept_s": {"params_m": 12.7, "norm": "LN", "pe": "PointROPE", "compatible_with_ditr": False, "source": "CVPR 2026 Highlight (arXiv:2512.13689)"},
    "sonata_ptv3": {"params_m": 46.1, "norm": "LN", "pe": "xCPE", "compatible_with_ditr": False, "source": "CVPR 2025 (arXiv:2503.16429)"},
    "concerto_lora": {"params_m": 46.2, "norm": "LN", "pe": "xCPE", "compatible_with_ditr": False, "source": "NeurIPS 2025 (arXiv:2510.23607)"},
    "utonia_ptv3": {"params_m": 137.0, "norm": "LN", "pe": "Point3DRoPE", "compatible_with_ditr": False, "source": "ICML 2026 (arXiv:2603.03283)"},
}


def surface_descriptors(xyz, k=16):
    xyz = xyz.detach().float()
    distance, index = exact_neighbors(xyz, xyz, k)
    if index.shape[1] < 3:
        return xyz.new_zeros(len(xyz), 6)
    neighbors = xyz[index]
    centered = neighbors - neighbors.mean(1, keepdim=True)
    with torch.autocast(device_type=xyz.device.type, enabled=False):
        eigenvalues, vectors = torch.linalg.eigh(centered.transpose(1, 2) @ centered / index.shape[1])
    eigenvalues = eigenvalues.clamp_min(0)
    normal = vectors[:, :, 0]
    # Orient ambiguous signs toward the scan origin and suppress line-like support.
    normal = torch.where((normal * xyz).sum(1, keepdim=True) > 0, -normal, normal)
    normal = normal * (eigenvalues[:, 1:2] > 1e-7)
    curvature = eigenvalues[:, :1] / eigenvalues.sum(1, keepdim=True).clamp_min(1e-7)
    planarity = (eigenvalues[:, 1:2] - eigenvalues[:, :1]) / eigenvalues[:, 2:].clamp_min(1e-7)
    return torch.cat((normal, curvature, planarity, distance[:, -1:].log1p()), 1)


class SparseGeometryEnhancer(nn.Module):
    """B7: Local geometry, density, normal/planarity proxy, and FRNet 1x3 horizontal ring interpolation."""

    MODES = ("none", "local_geom_stats", "frnet_1x3_ring", "normals_curvature", "fourier_xyz")

    def __init__(self, channels, mode="none"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported geometry enhancer mode: {mode}")
        self.mode = mode
        widths = {"local_geom_stats": 4, "normals_curvature": 6, "fourier_xyz": 24}
        if mode in widths:
            self.geom_mlp = nn.Sequential(nn.Linear(widths[mode], 32), nn.GELU(), nn.Linear(32, channels))
            nn.init.zeros_(self.geom_mlp[-1].weight)
            nn.init.zeros_(self.geom_mlp[-1].bias)
        elif mode == "frnet_1x3_ring":
            # Horizontal 1x3 convolution along same laser scan ring (avoids negative 3x3 cross-ring mixing)
            self.ring_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            nn.init.zeros_(self.ring_conv.weight)

    def forward(self, feat, xyz, ring=None, scan_index=None):
        if self.mode == "none":
            return feat
        if self.mode == "normals_curvature":
            return feat + self.geom_mlp(surface_descriptors(xyz)).to(feat.dtype)
        if self.mode == "fourier_xyz":
            phase = xyz.float()[..., None] * xyz.new_tensor([.125, .25, .5, 1.])
            encoding = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)
            return feat + self.geom_mlp(encoding).to(feat.dtype)
        if self.mode == "local_geom_stats":
            cells = torch.floor(xyz.float()).long()
            _, inv, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
            local = xyz.float() - cells.float()
            mean = local.new_zeros(len(counts), 3).index_add_(0, inv, local) / counts.float()[:, None]
            spread = (local - mean[inv]).square().sum(1, keepdim=True)
            stats = torch.cat((counts[inv].log1p().float()[:, None], spread.sqrt(), xyz.float().norm(dim=1, keepdim=True) / 50.0, xyz.float()[:, 2:3] / 10.0), dim=1)
            return feat + self.geom_mlp(stats).to(feat.dtype)
        if ring is None or scan_index is None or ring.shape != scan_index.shape or len(ring) != len(feat):
            raise ValueError("Same-ring geometry requires native LiDAR ring and acquisition indices")
        if not len(feat):
            return feat
        order = (ring.long() * (scan_index.max() + 1) + scan_index).argsort()
        x, ring = feat[order], ring[order]
        azimuth = torch.atan2(xyz[order, 1], xyz[order, 0])
        gap = (azimuth[1:] - azimuth[:-1]).abs()
        # Do not join retained returns across large holes in the scan.
        edges = (ring[1:] == ring[:-1]) & (torch.minimum(gap, 2 * torch.pi - gap) < .08)
        left = torch.cat((torch.zeros_like(x[:1]), x[:-1] * edges[:, None]))
        right = torch.cat((x[1:] * edges[:, None], torch.zeros_like(x[:1])))
        weight = self.ring_conv.weight
        diff = F.linear(left, weight[..., 0]) + F.linear(x, weight[..., 1]) + F.linear(right, weight[..., 2])
        return feat.index_add(0, order, diff.to(feat.dtype))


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
    """B8: Lightweight Conv + LayerNorm + Windowed PointROPE Attention block (O(N*W), avoids O(N^2) OOM)."""

    def __init__(self, channels, use_attention=True, window_size=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels))
        self.use_attention = use_attention
        self.window_size = window_size
        if use_attention:
            self.rope = PointROPE(channels)
            self.qkv = nn.Linear(channels, channels * 3, bias=False)
            self.proj = nn.Linear(channels, channels)

    def forward(self, feat, xyz):
        if self.use_attention:
            n, c = feat.shape
            h = self.norm1(feat)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = self.rope(q, xyz)
            k = self.rope(k, xyz)
            w = self.window_size
            pad = (w - (n % w)) % w
            if pad:
                q = F.pad(q, (0, 0, 0, pad))
                k = F.pad(k, (0, 0, 0, pad))
                v = F.pad(v, (0, 0, 0, pad))
            nw = q.shape[0] // w
            qw = q.view(nw, w, c)
            kw = k.view(nw, w, c)
            vw = v.view(nw, w, c)
            attn = torch.softmax((qw @ kw.transpose(-1, -2)) / (c ** 0.5), dim=-1)
            out = (attn @ vw).reshape(nw * w, c)[:n]
            feat = feat + self.proj(out)
        return feat + self.ffn(self.norm1(feat))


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
