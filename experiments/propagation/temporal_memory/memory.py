"""B21–B22 时序与空间记忆：因果在线时空记忆 —— 独立实验实现。

研究问题：nuScenes 是连续扫描序列，但单帧模型每帧都从头算。能不能**在不破坏因果性**
的前提下把历史帧的信息带进当前帧？这条线有两个实现：

  **`CausalTemporalMemory`（B21 时序记忆）**：维护逐场景的记忆状态，
       - `ego_motion_align`：用 SE(3) 把上一帧点云刚体变换到当前帧（自车运动补偿）
       - `write_quality`：质量门控写入（退化帧不污染记忆）
       - `is_dynamic`：动/静分离（静止物可跨帧复用，动态物不能）
       - 模式：`single_frame` / `previous_image_persistent` / `previous_image_transient` /
         `ema_memory` / `pair_lidar` / `lact_4d_memory` 等
  **`CausalSpatialCache`（B21 空间缓存）**：按体素格（`cell_size=0.4m`、`max_age=1s`、
      `max_cells` 上限）缓存历史观测，做置信度累积；目的是让"上一帧见过但这一帧没扫到"的点
      仍有特征，而不是靠网络外推。

**因果性约束**：只能使用 t−1 及更早的帧，不得偷看 t+k；缓存有 age 上限，过期即淘汰。

**依赖**：torch + 共享原语层 `pointcloud_lab/primitives.py`（`chunked_nearest_neighbor`）。

迁移来源：`pointcloud_lab/temporal_memory.py`（2026-12-10，逐字复制，计算逻辑未改）。
迁移期由 `tests/test_temporal_memory_consistency.py` 守护。
"""
import torch
from torch import nn
import torch.nn.functional as F

try:  # 实验自带的原语副本（ego_motion_align 定义在本文件内）
    from .primitives import chunked_nearest_neighbor
except ImportError:  # 脚本方式运行
    from primitives import chunked_nearest_neighbor

def ego_motion_align(xyz_prev, T_prev_to_curr):
    """Rigid-body transform previous-frame 3D points (N, 3) into current frame using 4x4 SE(3) matrix."""
    ones = torch.ones(len(xyz_prev), 1, device=xyz_prev.device, dtype=xyz_prev.dtype)
    hom = torch.cat((xyz_prev, ones), dim=-1)
    return (hom @ T_prev_to_curr.T)[:, :3]


class CausalTemporalMemory(nn.Module):
    """Causal online temporal fusion supporting EMA, temporal attention, and exploratory LaCT fast-weight memory."""

    MODES = ("single_frame", "ema_memory", "temporal_attn", "lact_4d_memory")

    def __init__(self, channels, mode="single_frame", hidden=32, decay=0.85):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported temporal mode: {mode}")
        self.mode = mode
        self.decay = decay
        self.scene_token = None
        self.mem_xyz = None
        self.mem_feat = None
        self.fast_w = None

        if mode == "temporal_attn":
            self.q_proj = nn.Linear(channels, hidden, bias=False)
            self.k_proj = nn.Linear(channels, hidden, bias=False)
            self.v_proj = nn.Linear(channels, channels, bias=False)
            self.out_proj = nn.Linear(channels, channels)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        elif mode == "lact_4d_memory":
            # Exploratory PoinTTT LaCT fast-weight memory (arXiv:2611.29059) with zero-init tanh(lambda)
            self.k_proj = nn.Linear(channels, hidden, bias=False)
            self.v_proj = nn.Linear(channels, channels, bias=False)
            self.q_proj = nn.Linear(channels, hidden, bias=False)
            self.base_w = nn.Parameter(torch.zeros(hidden, channels))
            self.lambda_gate = nn.Parameter(torch.tensor(0.0))

    def reset_scene(self, scene_token):
        """Strictly reset all memory state on scene boundary to prevent cross-scene leakage."""
        self.scene_token = scene_token
        self.mem_xyz = None
        self.mem_feat = None
        self.fast_w = None

    def forward(self, feat, xyz, scene_token, T_prev_to_curr=None, write_quality=None, is_dynamic=None):
        """Causal update & read. write_quality in [0,1] prevents corrupted frames from polluting memory."""
        if scene_token != self.scene_token:
            self.reset_scene(scene_token)
        if self.mode == "single_frame":
            return feat

        # Static/dynamic separation: dynamic points avoid stale world-coordinate memory read
        read_gate = (~is_dynamic).float()[:, None] if is_dynamic is not None else 1.0
        q_ok = (write_quality.mean() > 0.3) if write_quality is not None else True

        if self.mode == "ema_memory":
            out = feat
            if self.mem_xyz is not None and self.mem_feat is not None and T_prev_to_curr is not None:
                aligned = ego_motion_align(self.mem_xyz, T_prev_to_curr)
                min_d, nn_idx = chunked_nearest_neighbor(xyz, aligned, chunk_size=1024)
                valid_nn = (min_d < 1.5).float()[:, None]
                out = feat + read_gate * valid_nn * (1.0 - self.decay) * (self.mem_feat[nn_idx] - feat)
            if q_ok:
                self.mem_xyz = xyz.detach()
                self.mem_feat = out.detach()
            return out

        if self.mode == "temporal_attn":
            out = feat
            if self.mem_xyz is not None and self.mem_feat is not None and T_prev_to_curr is not None:
                aligned = ego_motion_align(self.mem_xyz, T_prev_to_curr)
                # Windowed cross-attention on chunked nearest neighbor to avoid O(N^2) matrix
                min_d, nn_idx = chunked_nearest_neighbor(xyz, aligned, chunk_size=1024)
                k_nn = self.k_proj(self.mem_feat[nn_idx])
                v_nn = self.v_proj(self.mem_feat[nn_idx])
                q = self.q_proj(feat)
                w_gate = torch.sigmoid((q * k_nn).sum(dim=-1, keepdim=True) / (q.shape[-1] ** 0.5) - min_d[:, None] * 0.5)
                ctx = w_gate * v_nn
                out = feat + read_gate * self.out_proj(ctx)
            if q_ok:
                self.mem_xyz = xyz.detach()
                self.mem_feat = out.detach()
            return out

        # lact_4d_memory
        if self.fast_w is None:
            self.fast_w = self.base_w.detach().clone()
        else:
            self.fast_w = self.decay * self.fast_w
        q = F.silu(self.q_proj(feat))
        mem_read = q @ (self.base_w + self.fast_w)
        out = feat + read_gate * torch.tanh(self.lambda_gate) * mem_read
        if q_ok:
            # Write only high-quality observations into fast weight
            mask = (write_quality > 0.3).squeeze(-1) if write_quality is not None else torch.ones(len(feat), dtype=torch.bool, device=feat.device)
            if mask.any():
                kv = F.silu(self.k_proj(feat[mask].detach()))
                vv = self.v_proj(feat[mask].detach())
                self.fast_w = self.fast_w + 0.05 * (kv.T @ vv) / max(1, kv.shape[0])
        return out


class CausalSpatialCache:
    """Bounded world-voxel feature store for a single fixed model stage.

    A caller looks up past features before committing any current features.
    Hits are candidate reuse locations. Skipping a sparse operator is a
    separate operation that the model must account for.
    """
    def __init__(self, *, cell_size=.4, max_age=1., confidence=0., max_cells=100000):
        if cell_size <= 0 or max_age <= 0 or max_cells < 1 or not 0 <= confidence <= 1:
            raise ValueError("Invalid spatial cache budget")
        self.cell_size, self.max_age, self.confidence, self.max_cells = cell_size, max_age, confidence, max_cells
        self.scene = self.timestamp = self.keys = self.features = self.times = None
        self.pending_keys = None

    def lookup(self, xyz, world_from_lidar, *, scene, timestamp, dynamic=None):
        if self.pending_keys is not None:
            raise ValueError("Commit or discard the last frame before the next lookup")
        if self.scene != scene:
            self.keys = self.features = self.times = self.timestamp = None
        if self.timestamp is not None and timestamp <= self.timestamp:
            raise ValueError("Spatial cache requires strictly increasing timestamps inside a scene")
        self.scene, self.timestamp = scene, timestamp
        pose = world_from_lidar.detach().to(device=xyz.device, dtype=torch.float32)
        world = ego_motion_align(xyz.detach().float(), pose)
        grid = torch.floor(world / self.cell_size).long()
        self.pending_keys = grid
        hit = torch.zeros(len(grid), dtype=torch.bool, device=grid.device)
        if self.keys is None or not len(self.keys):
            return hit, None
        keep = (timestamp - self.times) <= self.max_age
        self.keys, self.features, self.times = self.keys[keep], self.features[keep], self.times[keep]
        if not len(self.keys):
            return hit, None
        all_keys = torch.cat((self.keys, grid))
        unique, inverse = torch.unique(all_keys, dim=0, return_inverse=True)
        index = grid.new_full((len(unique),), -1)
        index[inverse[:len(self.keys)]] = torch.arange(len(self.keys), device=grid.device)
        match = index[inverse[len(self.keys):]]
        hit = match >= 0
        if dynamic is not None:
            hit = hit & ~dynamic.bool()
        values = self.features[match.clamp_min(0)] * hit[:, None]
        return hit, values

    def commit(self, features, *, confidence=None, dynamic=None):
        if self.pending_keys is None or len(features) != len(self.pending_keys):
            raise ValueError("Commit must supply this frame's aligned features")
        keys = self.pending_keys
        use = torch.ones(len(keys), device=keys.device, dtype=torch.bool)
        if confidence is not None:
            use &= confidence >= self.confidence
        elif self.confidence:
            raise ValueError("Confidence-gated cache requires recorded confidence scores")
        if dynamic is not None:
            use &= ~dynamic.bool()
        keys, features = keys[use], features.detach()[use]
        times = torch.full((len(keys),), self.timestamp, device=keys.device, dtype=torch.float64)
        if self.keys is not None:
            keys = torch.cat((self.keys, keys))
            features = torch.cat((self.features, features))
            times = torch.cat((self.times, times))
        unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
        # New rows come last. Keep the last representative of each cell.
        last = keys.new_full((len(unique),), -1)
        last.scatter_reduce_(0, inverse, torch.arange(len(keys), device=keys.device), reduce="amax")
        last = last.sort().values[-self.max_cells:]
        self.keys, self.features, self.times = keys[last], features[last], times[last]
        self.pending_keys = None

    def discard(self):
        self.pending_keys = None
