"""12 月语义槽解码（semantic slots）：局部点组上的可学习槽位分类器。

迁移自 ``origin/codex/redesign-202612-mechanisms`` 的 ``pointcloud_lab/local_slots.py``
（提交 269f855"Implement matched PTv3 semantic slots and subpatch decoding"，2026-12-09，逐字迁移）。

研究问题
--------
PTv3 解码器输出逐点特征后直接线性分类。若把**局部点组**压成若干语义槽（slot），
再按槽位分配权重回填到每个点，能否让"一个组内的点共享上下文"，同时保持逐点可分？

三种分组（唯一变量是"怎么分组"）：

    pointwise   每个点自成一组（等容量对照：参数完全相同，只是没有组内共享）
    grid        同一帧、同一 1 m 体素内的点成一组
    ancestor    用 PTv3 序列化码的高位祖先单元成组（需要真实序列化码，mock 不构造）

槽位内部：2 轮 GRU 更新（槽位 query 与点 key 软分配 -> 加权聚合 value -> GRUCell），
最后用槽位分类结果按分配权重回填到点，并附两个正则：槽位质量均衡 + 分配熵。

本文件只依赖 torch；池化/反池化对象由 ``api`` 注入。
"""
from types import MethodType

import math

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("pointwise", "grid", "ancestor")


def frame_index(offsets, count):
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), sizes,
                                   output_size=count)


class LocalSlotHead(nn.Module):
    def __init__(self, channels, classes, mode, *, slots=4, width=32):
        super().__init__()
        if mode not in {"ancestor", "grid", "pointwise"}:
            raise ValueError("未知的局部分组方式")
        self.mode, self.slots, self.width = mode, slots, width
        self.queries = nn.Parameter(torch.empty(slots, width))
        nn.init.orthogonal_(self.queries)
        self.key = nn.Linear(channels, width, bias=False)
        self.value = nn.Linear(channels, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.update = nn.GRUCell(width, width)
        self.classify = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, classes))

    def assignments(self, keys, queries, groups):
        projected = self.query(queries)
        scores = torch.stack([(keys * projected[groups, slot]).sum(-1) for slot in range(self.slots)], dim=1)
        return torch.softmax(scores.float() / math.sqrt(self.width), dim=1)

    def within_groups(self, features, groups, counts):
        keys, values = self.key(features), self.value(features).float()
        queries = self.queries.expand(len(counts), -1, -1)
        for _ in range(2):
            weights = self.assignments(keys, queries, groups)
            mass = weights.new_zeros(len(counts), self.slots).index_add_(0, groups, weights)
            totals = torch.stack([
                values.new_zeros(len(counts), self.width).index_add_(0, groups,
                                                                     values * weights[:, k, None])
                for k in range(self.slots)
            ], dim=1)
            updates = totals / mass.clamp_min(1.)[..., None]
            queries = self.update(updates.flatten(0, 1), queries.reshape(-1, self.width)).reshape_as(queries)
        weights = self.assignments(keys, queries, groups)
        semantic = self.classify(queries).float()
        logits = sum(weights[:, k, None] * semantic[groups, k] for k in range(self.slots))
        mass = weights.new_zeros(len(counts), self.slots).index_add_(0, groups, weights) / counts[:, None]
        balance = (mass - 1 / self.slots).square().sum(1).mean()
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(1) / math.log(self.slots)
        entropy = (entropy.new_zeros(len(counts)).index_add_(0, groups, entropy) / counts).mean()
        return logits, .05 * balance + .01 * entropy

    def forward(self, point, offsets):
        features = point["feat"]
        if not len(features):
            return features.new_zeros(0, self.classify[-1].out_features), features.sum()
        if self.mode == "pointwise":
            # 每个点是独立单例：参数与目标完全相同，只是没有组内共享
            from torch.utils.checkpoint import checkpoint

            parts, penalties = [], []
            for part in features.split(16384):
                indices = torch.arange(len(part), device=features.device)
                args = (part, indices, torch.ones_like(indices))
                values, penalty = (checkpoint(self.within_groups, *args, use_reentrant=False)
                                   if self.training and torch.is_grad_enabled()
                                   else self.within_groups(*args))
                parts.append(values)
                penalties.append(penalty * len(part))
            return torch.cat(parts), sum(penalties) / len(features)

        frames = frame_index(offsets.long(), len(features))[:, None]
        if self.mode == "ancestor":
            if "serialized_depth" not in point or "serialized_code" not in point:
                raise ValueError("ancestor 分组需要 PTv3 序列化码（真实上游才有）")
            depth = min(2, int(point["serialized_depth"]))
            cells = (point["serialized_code"][0].long() >> (3 * depth))[:, None]
        else:
            cells = point["coord"].float().floor().long()
        _, groups, counts = torch.unique(torch.cat((frames, cells), dim=1), dim=0,
                                         return_inverse=True, return_counts=True)
        selected = counts[groups] >= self.slots
        logits = features.new_zeros(len(features), self.classify[-1].out_features, dtype=torch.float32)
        if not selected.any():
            return logits, features.sum() * 0
        _, groups, counts = torch.unique(groups[selected], return_inverse=True, return_counts=True)
        logits[selected], penalty = self.within_groups(features[selected], groups, counts)
        return logits, penalty


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, slots=4, width=32):
    """纯点骨干 -> 语义槽头（残差叠加在逐点 logits 上）。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    classes = model.seg_head.out_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    backbone.img_enc = nn.Identity()
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    model.lab_slots = LocalSlotHead(channels, classes, arm, slots=slots, width=width)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        offsets = data.get("unmix3d_offset", data["offset"])
        slot_logits, penalty = self.lab_slots(point, offsets)
        logits = self.seg_head(point["feat"]) + slot_logits.to(point["feat"].dtype)

        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        valid = targets >= 0
        loss = (F.cross_entropy(logits[valid].float(), targets[valid]) if valid.any()
                else logits.float().sum() * 0)
        loss = loss + penalty
        result["loss"] = loss
        result["lab_slot_penalty"] = penalty.detach()
        return result

    model.forward = MethodType(forward, model)
    return model
