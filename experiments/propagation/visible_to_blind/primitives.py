"""传播/记忆实验用到的共享原语（逐字复制自 pointcloud_lab/primitives.py，2026-12-10）。

复制理由：这两个目录要是**真正独立**的实验，不能依赖 `pointcloud_lab` 里的实现。
上游若修复这些原语的缺陷，需要同步到这里。
"""
import torch
import torch.nn.functional as F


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
