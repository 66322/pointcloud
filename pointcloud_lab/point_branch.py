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


def chunked_nearest_neighbor(query_xyz, key_xyz, chunk_size=1024):
    """Memory-bounded nearest-neighbor lookup avoiding O(N*M) full distance matrix allocation."""
    n = len(query_xyz)
    if n == 0 or len(key_xyz) == 0:
        return torch.empty(0, device=query_xyz.device), torch.empty(0, dtype=torch.long, device=query_xyz.device)
    min_dists, nn_indices = [], []
    # Subsample key_xyz if > 8192 to keep peak memory bounded on 100k+ point clouds
    if len(key_xyz) > 8192:
        step = (len(key_xyz) + 8191) // 8192
        key_sub = key_xyz[::step]
        key_map = torch.arange(0, len(key_xyz), step, device=key_xyz.device)
    else:
        key_sub = key_xyz
        key_map = None
    for s in range(0, n, chunk_size):
        q_chunk = query_xyz[s:s + chunk_size].float()
        d = torch.cdist(q_chunk, key_sub.float())
        md, idx = d.min(dim=1)
        min_dists.append(md)
        nn_indices.append(key_map[idx] if key_map is not None else idx)
    return torch.cat(min_dists), torch.cat(nn_indices)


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
            inv_mask = ~visible_mask
            min_d, nn_idx = chunked_nearest_neighbor(xyz[inv_mask], vis_xyz, chunk_size=1024)
            nbr_feat = vis_feat[nn_idx]
            g = self.gate(torch.cat((feat[inv_mask], nbr_feat, min_d[:, None] / 10.0), dim=-1))
            if self.mode == "geom_consistent_prop":
                g = g * torch.exp(-min_d[:, None] / 5.0)
            out = feat.clone()
            out[inv_mask] = feat[inv_mask] + g * self.proj(nbr_feat).to(feat.dtype)
            return out

        # lact_fast_weight: Update on visible points -> Apply to all points (zero-init via tanh(lambda))
        if visible_mask.any():
            kv = F.silu(self.k_proj(feat[visible_mask])) @ self.fast_w1
            vv = self.v_proj(feat[visible_mask])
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

    def forward(self, feat, xyz, ring=None, scan_index=None):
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
