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


def exact_neighbors(query, keys, k):
    """Exact Euclidean lookup on the complete frame, without an N×M matrix."""
    from scipy.spatial import cKDTree

    k = min(k, len(keys))
    if not len(query) or k == 0:
        return (query.new_empty((len(query), k), dtype=torch.float32),
                torch.empty((len(query), k), dtype=torch.long, device=query.device))
    tree = cKDTree(keys.detach().float().cpu().numpy())
    distance, index = tree.query(query.detach().float().cpu().numpy(), k=list(range(1, k + 1)), eps=0)
    return (torch.as_tensor(distance, dtype=torch.float32, device=query.device),
            torch.as_tensor(index, dtype=torch.long, device=query.device))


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


class ExactGeometryPropagation(nn.Module):
    def __init__(self, channels, scales):
        super().__init__()
        self.scales = scales
        self.project = nn.Linear((len(scales) + 1) * channels + len(scales), channels)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, feat, xyz, visible):
        if not visible.any() or visible.all():
            return feat
        missing = ~visible
        distance, index = exact_neighbors(xyz[missing], xyz[visible], max(self.scales))
        source, target = feat[visible], feat[missing]
        updates = []
        for start in range(0, len(target), 1024):
            idx = index[start:start + 1024]
            dist = distance[start:start + 1024]
            parts = [target[start:start + 1024]]
            for requested in self.scales:
                k = min(requested, idx.shape[1])
                radius = dist[:, k - 1:k]
                weights = (1 + dist[:, :k]).reciprocal()
                weights = (weights / weights.sum(1, keepdim=True)).to(source.dtype)
                parts += [(source[idx[:, :k]] * weights[..., None]).sum(1), radius.log1p().to(source.dtype)]
            updates.append(self.project(torch.cat(parts, 1)) * torch.exp(-dist[:, :1] / 5.0))
        result = feat.clone()
        result[missing] = target + torch.cat(updates).to(feat.dtype)
        return result


class RangeDensityContext(nn.Module):
    """Use the same exact candidate pool for fixed and adaptive physical neighborhoods."""
    def __init__(self, channels, adaptive):
        super().__init__()
        self.adaptive = adaptive
        self.update = nn.Linear(2 * channels + 1, channels)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, feat, sensor_coord):
        if len(feat) < 2:
            return feat
        if sensor_coord is None or sensor_coord.shape != (len(feat), 3):
            raise ValueError("Point range must align to the pre-augmentation scan")
        distance, index = exact_neighbors(sensor_coord, sensor_coord, 9)
        sensor_range = sensor_coord.float().norm(dim=-1)
        adaptive_radius = (.6 + .02 * sensor_range + .5 * distance[:, min(4, index.size(1) - 1)]).clamp(.6, 3.)
        radius = adaptive_radius if self.adaptive else torch.full_like(sensor_range, 1.2)
        updates = []
        for start in range(0, len(feat), 1024):
            end = min(len(feat), start + 1024)
            dist, idx = distance[start:end], index[start:end]
            rows = torch.arange(start, end, device=feat.device)
            valid = (dist <= radius[start:end, None]) & (idx != rows[:, None])
            weights = valid / (1. + dist)
            support = weights.sum(dim=1, keepdim=True)
            neighborhood = ((weights / support.clamp_min(1e-6))[..., None] * feat[idx].float()).sum(1)
            geometry = torch.cat((feat[start:end], neighborhood.to(feat.dtype),
                                  valid.sum(1, keepdim=True).log1p().to(feat.dtype)), dim=1)
            updates.append(self.update(geometry).to(feat.dtype) * (support > 0))
        return feat + torch.cat(updates)


class PointVoxelRangeInteraction(nn.Module):
    """Interactions between sparse voxel and native ring/azimuth cells at a point."""

    def __init__(self, channels, bins=512, ring_count=32):
        super().__init__()
        self.bins = bins
        self.ring_count = ring_count
        hidden = min(channels, 64)
        self.compress = nn.Linear(channels, hidden)
        self.update = nn.Linear(hidden * 5, channels)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, feat, xyz, ring, _scan_index=None):
        x = self.compress(feat).float()
        _, voxels, counts = torch.unique(xyz.float().floor().long(), dim=0,
                                        return_inverse=True, return_counts=True)
        pooled = x.new_zeros(len(counts), x.shape[1]).index_add_(0, voxels, x) / counts[:, None]
        yaw = torch.atan2(xyz[:, 1].float(), xyz[:, 0].float())
        azimuth = ((yaw + torch.pi) * (self.bins / (2 * torch.pi))).long() % self.bins
        ring = ring.long()
        if ring.shape != azimuth.shape or ((ring < 0) | (ring >= self.ring_count)).any():
            raise ValueError(f"Point/voxel/range interaction requires native IDs in [0, {self.ring_count})")
        index = ring * self.bins + azimuth
        size = self.ring_count * self.bins
        density = x.new_zeros(size).index_add_(0, index, torch.ones_like(yaw))
        atlas = x.new_zeros(size, x.shape[1]).index_add_(0, index, x) / density.clamp_min(1)[:, None]
        neighbors = [atlas[ring * self.bins + ((azimuth + shift) % self.bins)] for shift in (-1, 0, 1)]
        update = self.update(torch.cat((x, pooled[voxels], *neighbors), 1).to(feat.dtype))
        return feat + update.to(feat.dtype)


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
    """B6: Propagate context from camera-visible points within one scan."""

    MODES = ("none", "local_knn_prop", "geom_consistent_prop", "lact_fast_weight", "exact_knn_prop")

    def __init__(self, channels, mode="none", hidden=64):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported propagator mode: {mode}")
        self.mode = mode
        if mode in {"local_knn_prop", "geom_consistent_prop", "exact_knn_prop"}:
            self.gate = nn.Sequential(nn.Linear(channels * 2 + 1, hidden), nn.GELU(), nn.Linear(hidden, 1), nn.Sigmoid())
            self.proj = nn.Linear(channels, channels)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        elif mode == "lact_fast_weight":
            # Exploratory PoinTTT-inspired zero-initialized SwiGLU fast-weight block (arXiv:2611.29059)
            self.k_proj = nn.Linear(channels, hidden, bias=False)
            self.v_proj = nn.Linear(channels, channels, bias=False)
            self.q_proj = nn.Linear(channels, hidden, bias=False)
            # The zero gate preserves the base model. Avoid attenuating both the key and query.
            self.fast_w1 = nn.Parameter(torch.eye(hidden, hidden))
            self.fast_w2 = nn.Parameter(torch.zeros(hidden, channels))
            self.lambda_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, feat, xyz, visible_mask):
        if self.mode == "none":
            return feat
        if self.mode in {"local_knn_prop", "geom_consistent_prop", "exact_knn_prop"}:
            if not visible_mask.any() or visible_mask.all():
                return feat
            vis_xyz, vis_feat = xyz[visible_mask], feat[visible_mask]
            inv_mask = ~visible_mask
            if self.mode == "exact_knn_prop":
                min_d, nn_idx = (v[:, 0] for v in exact_neighbors(xyz[inv_mask], vis_xyz, 1))
            else:
                min_d, nn_idx = chunked_nearest_neighbor(xyz[inv_mask], vis_xyz, chunk_size=1024)
            nbr_feat = vis_feat[nn_idx]
            g = self.gate(torch.cat((feat[inv_mask], nbr_feat, min_d[:, None] / 10.0), dim=-1))
            if self.mode == "geom_consistent_prop":
                g = g * torch.exp(-min_d[:, None] / 5.0)
            out = feat.clone()
            out[inv_mask] = feat[inv_mask] + g * self.proj(nbr_feat).to(feat.dtype)
            return out

        if not visible_mask.any():
            return feat
        kv = F.silu(self.k_proj(feat[visible_mask])) @ self.fast_w1
        vv = self.v_proj(feat[visible_mask])
        w_eff = self.fast_w2 + 0.05 * (kv.T @ vv) / kv.shape[0]
        q = F.silu(self.q_proj(feat)) @ self.fast_w1
        return feat + torch.tanh(self.lambda_gate) * (q @ w_eff)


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
