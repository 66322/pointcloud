"""B23–B25 解码器聚合与目标函数 —— 独立实验实现。

研究问题：解码器怎么把多视角/多层级特征聚合好，以及损失怎么对付长尾与边界？

  - `semantic_boundary`（B23/B24 边界）：用体素格内的标签多样性判定语义边界，
    给边界点加权重或做对比约束 —— 前提是"边界处标签不一致"，不需要额外标注。
  - `LongTailSmallObjectLoss`（B24）：CE 的多种重加权变体 ——
    焦点损失 / 类重加权 / 边界加权 CE / 小目标增强 / 类内均匀 / 类内困难样本。
  - `InvalidFeatureIsolator`（B25）：把无效（未观测）点的特征隔离，避免其污染有效点。

多视角聚合 `MultiViewAggregator` 已抽到共享原语层（`pointcloud_lab/primitives.py`）。

**依赖**：只依赖 torch。

迁移来源：`pointcloud_lab/extensions_b23_b25.py`（2026-12-10，逐字复制，计算逻辑未改）。
迁移期由 `tests/test_decoder_objectives_consistency.py` 守护。
"""
import torch
from torch import nn
import torch.nn.functional as F

from pointcloud_lab.primitives import MultiViewAggregator  # noqa: F401  (原语层已抽出)

def semantic_boundary(data, cell_size=1.0):
    xyz, labels = data["coord"], data["segment"]
    offset = data.get("unmix3d_offset", data["offset"]).long()
    lengths = offset.diff(prepend=offset.new_zeros(1))
    frames = torch.arange(len(offset), device=xyz.device).repeat_interleave(lengths, output_size=len(labels))
    cells = torch.cat((frames[:, None], torch.floor(xyz.float() / cell_size).long()), -1)
    groups, inverse = torch.unique(cells, dim=0, return_inverse=True)
    valid = labels >= 0
    largest = torch.iinfo(labels.dtype).max
    lo = labels.new_full((len(groups),), largest)
    hi = labels.new_full((len(groups),), -1)
    lo.scatter_reduce_(0, inverse[valid], labels[valid], reduce="amin")
    hi.scatter_reduce_(0, inverse[valid], labels[valid], reduce="amax")
    return valid & (lo[inverse] != hi[inverse])


class LongTailSmallObjectLoss(nn.Module):
    """B24: Focal, class-reweighted, boundary-weighted, and small-object boosted loss."""

    MODES = ("ce", "focal", "small_object_boost", "boundary_weighted", "class_reweighted", "hard_ce",
             "within_class_uniform", "within_class_hard")

    def __init__(self, mode="ce", gamma=2.0, small_ids=(1, 5, 6, 7), small_weight=2.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported loss mode: {mode}")
        self.mode = mode
        self.gamma = gamma
        self.small_ids = set(small_ids)
        self.small_weight = small_weight

    def forward(self, logits, targets, boundary_mask=None):
        valid = targets >= 0
        if not valid.any():
            return logits.sum() * 0.0
        lg, y = logits[valid].float(), targets[valid]
        ce = F.cross_entropy(lg, y, reduction="none")
        if self.mode == "ce":
            return ce.mean()
        if self.mode == "focal":
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** self.gamma) * ce).mean()
        if self.mode == "class_reweighted":
            counts = torch.bincount(y, minlength=logits.shape[1]).float()
            weights = counts.clamp_min(1).rsqrt()[y]
            return (weights * ce).sum() / weights.sum()
        if self.mode == "hard_ce":
            return ce.topk((len(ce) + 3) // 4).values.mean()
        if self.mode in {"within_class_uniform", "within_class_hard"}:
            # Each present class retains its original frequency weight; only
            # the selected points within that class differ between the arms.
            selected = []
            for label in y.unique():
                values = ce[y == label]
                take = (len(values) + 3) // 4
                sample = (values.topk(take).values if self.mode == "within_class_hard" else
                          values[torch.randperm(len(values), device=values.device)[:take]])
                selected.append(sample.mean() * len(values))
            return torch.stack(selected).sum() / len(ce)
        if self.mode == "small_object_boost":
            w = torch.ones_like(ce)
            for cid in self.small_ids:
                w[y == cid] = self.small_weight
            return (w * ce).mean()
        # boundary_weighted
        if boundary_mask is not None:
            bm = boundary_mask[valid].float()
            return ((1.0 + bm) * ce).mean()
        return ce.mean()


class InvalidFeatureIsolator(nn.Module):
    """B25: Isolate invalid/unprojected points from Linear/BN bias and provide learnable missing token / Seq-IB gate."""

    MODES = ("valid_mask", "learnable_missing_token", "sequential_ib_gate")

    def __init__(self, channels, mode="valid_mask"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported isolator mode: {mode}")
        self.mode = mode
        if mode == "learnable_missing_token":
            self.missing_token = nn.Parameter(torch.zeros(1, channels))
        elif mode == "sequential_ib_gate":
            self.ib_gate = nn.Sequential(nn.Linear(channels * 2, channels), nn.Sigmoid())

    def forward(self, point_feat, img_feat, valid_mask):
        if self.mode == "valid_mask":
            return torch.where(valid_mask[:, None], img_feat, torch.zeros_like(img_feat))
        if self.mode == "learnable_missing_token":
            tok = self.missing_token.expand(len(img_feat), -1).to(img_feat.dtype)
            return torch.where(valid_mask[:, None], img_feat, tok)
        # sequential_ib_gate: bottleneck conditioning on point_feat first
        g = self.ib_gate(torch.cat((point_feat.float(), img_feat.float()), dim=-1)).to(img_feat.dtype)
        return torch.where(valid_mask[:, None], g * img_feat, torch.zeros_like(img_feat))
