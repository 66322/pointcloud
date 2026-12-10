"""共享原语层：被多个实验复用、且**稳定**的最小工具。

只有满足以下条件的代码才允许放这里：
  - 被 ≥2 个研究线复用；
  - 语义稳定，不随某个实验的科研假设变化；
  - 只依赖 torch / numpy，不导入 `pointcloud_lab` 其它业务模块。

放这里的目的是让 `experiments/` 下的实验直接复用，而不是各自复制一份导致漂移。
**实验特有的机制不要放这里** —— 那些属于具体实验目录。

内容来源（2026-12-10 从业务模块抽出，逻辑未改，原位置改为 re-export）：
  - `ANCHOR_PRESETS` / `get_anchors` / `splat_depth_buffer`  ← fusion_correspondence.py
  - `MultiViewAggregator`                                    ← extensions_b23_b25.py
  - `point_validity`                                         ← sampling.py
"""
import torch
from torch import nn
import torch.nn.functional as F

ANCHOR_PRESETS = {
    "center": [[0.0, 0.0]],
    "vertical_5": [[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [0.0, -2.0], [0.0, 2.0]],
    "horizontal_5": [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-2.0, 0.0], [2.0, 0.0]],
    "isotropic_5": [[0.0, 0.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]],
    "ring_9": [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0],
               [-2.0, 0.0], [2.0, 0.0], [0.0, -2.0], [0.0, 2.0]],
}


def get_anchors(preset="vertical_5", device=None):
    if preset not in ANCHOR_PRESETS:
        raise ValueError(f"Unknown anchor preset: {preset}")
    return torch.tensor(ANCHOR_PRESETS[preset], dtype=torch.float32, device=device)


def splat_depth_buffer(xy, z, valid, h, w, mode="depth_splat", radius_scale=15.0, max_radius=2):
    """B13 遮挡深度缓冲：single_pixel / min_pool_3x3 / 按 1/z 半径的 depth_splat。"""
    if mode not in {"single_pixel", "min_pool_3x3", "depth_splat"}:
        raise ValueError(f"Unknown depth buffer mode: {mode}")
    buf = z.float().new_full((h * w,), torch.inf)
    if not valid.any():
        return buf.view(h, w)
    xy_v = xy[valid]
    z_v = z[valid].float()
    pix = (xy_v + 0.5).floor().long()
    px = pix[:, 0].clamp(0, w - 1)
    py = pix[:, 1].clamp(0, h - 1)

    if mode == "single_pixel":
        buf.scatter_reduce_(0, py * w + px, z_v, reduce="amin")
        return buf.view(h, w)

    if mode == "min_pool_3x3":
        buf.scatter_reduce_(0, py * w + px, z_v, reduce="amin")
        grid = buf.view(1, 1, h, w)
        return -F.max_pool2d(-grid, kernel_size=3, stride=1, padding=1)[0, 0]

    # depth_splat：越近的点按 ~ radius_scale / z 覆盖更大像素半径
    buf.scatter_reduce_(0, py * w + px, z_v, reduce="amin")
    radii = torch.clamp((radius_scale / z_v.clamp_min(1.0)).floor().long(), 0, max_radius)
    for dy in range(-max_radius, max_radius + 1):
        for dx in range(-max_radius, max_radius + 1):
            if dx == 0 and dy == 0:
                continue
            r_need = max(abs(dx), abs(dy))
            active = radii >= r_need
            if not active.any():
                continue
            nx = (px[active] + dx).clamp(0, w - 1)
            ny = (py[active] + dy).clamp(0, h - 1)
            buf.scatter_reduce_(0, ny * w + nx, z_v[active], reduce="amin")
    return buf.view(h, w)


class MultiViewAggregator(nn.Module):
    """B23 多视角特征聚合：last / first / mean / center_weighted / quality_weighted / topk_attn。"""

    MODES = ("last", "first", "mean", "center_weighted", "quality_weighted", "topk_attn")

    def __init__(self, channels, mode="mean", topk=2):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported multi-view mode: {mode}")
        self.mode = mode
        self.topk = topk
        if mode == "topk_attn":
            self.scorer = nn.Linear(channels, 1)

    def forward(self, view_feats, valid_mask, center_dist=None, quality=None):
        """view_feats: (N, V, C)，valid_mask: (N, V)。"""
        # 无效视角可能带非有限占位值：学习打分器之前也要先掩掉，梯度才保持有限。
        view_feats = view_feats.masked_fill(~valid_mask[..., None], 0)
        if self.mode == "last":
            idx = torch.arange(valid_mask.shape[1], device=valid_mask.device)[None].expand_as(valid_mask)
            chosen = torch.where(valid_mask, idx, -1).argmax(dim=1)
            return view_feats[torch.arange(len(view_feats), device=view_feats.device), chosen] * valid_mask.any(1, keepdim=True).float()
        if self.mode == "first":
            idx = torch.arange(valid_mask.shape[1], device=valid_mask.device)[None].expand_as(valid_mask)
            chosen = torch.where(valid_mask, idx, 999).argmin(dim=1)
            return view_feats[torch.arange(len(view_feats), device=view_feats.device), chosen] * valid_mask.any(1, keepdim=True).float()
        if self.mode == "mean":
            cnt = valid_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
            return ((view_feats.float() * valid_mask[..., None]).sum(dim=1) / cnt).to(view_feats.dtype)
        if self.mode == "center_weighted":
            distances = (center_dist.masked_fill(~valid_mask, 0) if center_dist is not None
                         else torch.zeros_like(valid_mask).float())
            raw_w = torch.exp(-2.0 * distances)
            w = raw_w.masked_fill(~valid_mask, 0.0)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            return (view_feats * w[..., None].to(view_feats.dtype)).sum(dim=1)
        if self.mode == "quality_weighted":
            raw_w = quality if quality is not None else torch.ones_like(valid_mask).float()
            w = raw_w.masked_fill(~valid_mask, 0.0)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            return (view_feats * w[..., None].to(view_feats.dtype)).sum(dim=1)
        # topk_attn
        scores = self.scorer(view_feats).squeeze(-1).masked_fill(~valid_mask, -1e4)
        k = scores.shape[1] if self.topk is None else min(self.topk, scores.shape[1])
        vals, idx = scores.topk(k, dim=1)
        w = torch.softmax(vals.float(), dim=1) * valid_mask.gather(1, idx)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        gathered = view_feats.gather(1, idx[..., None].expand(-1, -1, view_feats.shape[-1]))
        return (gathered * w[..., None].to(gathered.dtype)).sum(dim=1)


def point_validity(data, features, patch):
    """点在图像上的有效性：投影坐标有限、落在图像内、且 image_mask 为真。"""
    uv = data["image_coord"] / patch
    height, width = features.shape[-2:]
    return (data["image_mask"].bool() & torch.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0) & (uv[..., 0] < width)
            & (uv[..., 1] >= 0) & (uv[..., 1] < height))

# ---- 邻域原语（被 propagation / temporal_memory / unimodal / point_branch 共用）----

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


# ---- 训练输出辅助（被 fusion / propagation / unimodal 共用）----

def model_result(model, logits, data, extra_loss=None):
    output = {"seg_logits": logits}
    if "segment" in data:
        targets = data["segment"].reshape(-1)
        loss = model.criteria(logits, targets) if (targets >= 0).any() else logits.float().sum() * 0
        output["loss"] = loss if extra_loss is None else loss + extra_loss
    return output


def masked_ce(logits, targets, mask):
    valid = mask & (targets >= 0)
    return (F.cross_entropy(logits[valid].float(), targets[valid])
            if valid.any() else logits.float().sum() * 0)
