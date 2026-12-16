"""B6 邻域与传播：点云算子怎么取邻域、怎么把可见区特征带到遮挡盲区。

从 `branch.py` 拆出（2026-12-10）。本文件是 `blind_zone_propagation` 实验的机制本体，
对应独立实验入口 `install.py` + `train.py` / `evaluate.py`。
"""
import torch
from torch import nn
import torch.nn.functional as F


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
