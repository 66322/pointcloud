"""本实验用到的共享原语（逐字复制自 pointcloud_lab/primitives.py，2026-12-10）。

复制理由：本目录要是真正独立的实验，不依赖 pointcloud_lab 即可运行。
"""
import torch
from torch.nn import functional as F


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


def model_result(model, logits, data, extra_loss=None):
    output = {"seg_logits": logits}
    if "segment" in data:
        targets = data["segment"].reshape(-1)
        loss = model.criteria(logits, targets) if (targets >= 0).any() else logits.float().sum() * 0
        output["loss"] = loss if extra_loss is None else loss + extra_loss
    return output
