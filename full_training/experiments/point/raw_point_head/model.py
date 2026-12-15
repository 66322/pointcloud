"""§3.4 第一行｜初始体素丢点，还是后续解码丢信息 —— 原始点回填头（`raw_point_head`）。

依据 `docs/EXPERIMENT_PROPOSALS.md` §3.4 第一行（通道与损失口径在 §3.6 第 3 条里给出具体形式）：

> 在原版之外，比较两个同容量的逐点头。都将代表点解码特征回填原始点，附加通道一组置零，
> 另一组接原点相对体素质心的偏移和强度差。回填后 CE 在每格内按 1/n 给各标注点加权，
> 每格总权重 1，Lovász 沿用代表点。两头同样使用原点标签，分离几何信息与额外监督。

实现口径：

- **代表点特征**：`seg_head` 输入的 64 维逐点解码特征（PTv3 base 的最后一级解码宽度）。
- **回填**：原始点 j 的基础分数 = 它所属 5 cm 代表点 r 的原分类分数 `logits[r]`，
  其中 r 由上游的「原始点 → 代表点」索引给出（`inverse` / `origin_index`，见 `resolve_origin`）。
- **残差头**：`68 → 32 → 16`，GELU，末层（16 类投影）零初始化，两组**架构与参数量完全相同**。
  输入 = 代表点 64 维特征 + 4 维附加通道。
- **两组的唯一差别是附加 4 通道**：
  - `geom`：`(原点坐标 − 同组原始点质心) / 5 cm`（3 维）+ `强度差`（减去同组处理后强度均值，1 维）；
  - `zero`：同样 4 通道**显式置零**（只增加额外监督，不带任何格内几何）。
- **损失**：原点 CE（每格内按 1/n 加权，每格总权重 1）+ 代表点 Lovász，权重各 1；
  CE 用**原点标签**，Lovász 沿**代表点**（代表点标签）—— 两头监督来源相同，只有几何输入不同。

零初始化由构造保证：训练开始时残差恒为 0，因此“装头 = 原版 + 额外监督”，不改变起始网络。

**上游字段**：回填需要的「原始点标签 / 原点→代表点索引 / 原点坐标 / 原点强度」全部按名字取，
缺任何一个都点名报错（`resolve_origin`），不猜字段名、不拿代表点数据冒充原始点。
底座评测里出现过的字段是 `origin_segment`（原始点标签）与 `inverse`（每个原始点对应的帧点下标）；
本模块要求训练批另外带原点坐标与处理后强度，见 README「未验证」。
"""
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TREATMENT = "raw_point_head"
METHODS = ("zero", "geom")
GRID = 0.05               # 训练/评测 5 cm 网格（§2.2）
REP_CHANNELS = 64         # 代表点解码特征宽度（PTv3 base seg_head 输入 64）
CLASSES = 16
HIDDEN = 32
EXTRA = 4                 # 格内偏移 3 + 强度差 1
IGNORE = -1
EXTRA_CHANNELS = ("offset_x", "offset_y", "offset_z", "strength_diff")

# 回填所需的上游字段（名字取自底座评测/F0 用过的键）
ORIGIN_KEYS = ("origin_segment", "inverse", "origin_coord", "origin_strength")
ORIGIN_INDEX_ALIASES = ("origin_index", "inverse")     # 原始点 → 代表点行


# ------------------------------------------------------------------ 通用小工具
def frame_index(offset, count):
    """累计边界 `offset` → 每点所属原帧号（Mix3D 拼接后按原帧分组，格不跨帧）。"""
    offset = torch.as_tensor(offset).reshape(-1).long()
    if offset.numel() == 0:
        raise RuntimeError("offset 为空，无法按原帧分组")
    sizes = torch.diff(offset, prepend=offset.new_zeros(1))
    if int(sizes.sum()) != int(count):
        raise RuntimeError(f"offset 末尾 {int(offset[-1])} 与点数 {int(count)} 不一致，"
                           "无法把点按原帧分组（Mix3D 后 offset 必须覆盖整批点）")
    return torch.repeat_interleave(torch.arange(len(offset), device=offset.device), sizes,
                                   output_size=int(count))


def point_frame_ids(data, count):
    """取每点所属原帧号：优先 `unmix3d_offset`（Mix3D 前），退到 `offset`，都没有视为一帧。"""
    for key in ("unmix3d_offset", "offset"):
        value = data.get(key) if hasattr(data, "get") else None
        if isinstance(value, (torch.Tensor, np.ndarray)):
            return frame_index(value, count)
    return torch.zeros(int(count), dtype=torch.long)


def _tensor(data, key):
    value = data.get(key) if hasattr(data, "get") else None
    return value if isinstance(value, torch.Tensor) else None


def _where_kind(training):
    return "训练批" if training else "评测帧"


# ------------------------------------------------------------------ 回填映射
def resolve_origin(data, where, rep_points=None):
    """取原始点标签 / 原点→代表点索引 / 原点坐标 / 原点强度；缺字段点名报错。

    `inverse` 是「原始点 → 代表点行」的索引（底座评测里 `inverse` 是每个原始点对应的帧点下标，
    本组用同一张表把代表点解码特征/分数回填到原始点）；也接受等价的 `origin_index`。
    """
    label = _tensor(data, "origin_segment")
    if label is None:
        raise RuntimeError(
            f"{where}：缺少 `origin_segment`（原始点标签）。原始点回填需要上游同时给出"
            "「原始点标签 origin_segment」「原点→代表点索引 inverse（或 origin_index）」"
            "「原始点坐标 origin_coord」「处理后强度 origin_strength」。底座评测用的 "
            "origin_segment/inverse 来自 test_mode 分片，训练批不会自动带这两个键；"
            "本实现不猜字段名、不用代表点标签冒充原始点标签。"
            "（训练期若上游未返回这些字段，需要先在数据管道里加回填用的原点字段，见 README「未验证」）")
    index = None
    for key in ORIGIN_INDEX_ALIASES:
        candidate = _tensor(data, key)
        if candidate is not None and candidate.numel() == label.numel():
            index = candidate
            break
    if index is None:
        raise RuntimeError(
            f"{where}：缺少长度等于原始点数的「原点→代表点索引」。可用键："
            f"{list(ORIGIN_INDEX_ALIASES)}（原始点数 {label.numel()}）；"
            "上游 test_mode 的 `inverse` 长度为原始点数，长度对不上就说明它不是回填用的索引")
    label = label.reshape(-1).long()
    index = index.reshape(-1).long()
    if int(index.min()) < 0:
        raise RuntimeError(f"{where}：原点→代表点索引出现负值，无法回填")
    if rep_points is not None and int(index.max()) >= int(rep_points):
        raise RuntimeError(f"{where}：原点→代表点索引最大 {int(index.max())} 超出代表点数 "
                           f"{int(rep_points)}（索引不是回填用的原点→代表点表？）")
    coord = _tensor(data, "origin_coord")
    if coord is None:
        raise RuntimeError(
            f"{where}：缺少 `origin_coord`（原始点坐标，用于格内偏移与 5 cm 格统计）。"
            "代表点坐标不能替代原始点坐标（否则偏移恒为 0，geom 组退化成 zero 组）")
    coord = coord.reshape(-1, 3).float()
    if coord.shape[0] != label.numel():
        raise RuntimeError(f"{where}：origin_coord 行数 {coord.shape[0]} 与原始点数 "
                           f"{label.numel()} 不一致")
    strength = _tensor(data, "origin_strength")
    if strength is None:
        raise RuntimeError(
            f"{where}：缺少 `origin_strength`（处理后的原始点强度，用于强度差通道）。"
            "上游若把强度键命名为 strength，请在回填用的原始点字段里按处理后数值提供 origin_strength")
    strength = strength.reshape(-1, 1).float()
    if strength.shape[0] != label.numel():
        raise RuntimeError(f"{where}：origin_strength 行数 {strength.shape[0]} 与原始点数 "
                           f"{label.numel()} 不一致")
    return SimpleNamespace(label=label, index=index, coord=coord, strength=strength)


def rep_values(data, index, where):
    """按原点→代表点索引取代表点坐标与强度（回填头附加通道的另一半）。"""
    coord = _tensor(data, "coord")
    if coord is None:
        raise RuntimeError(f"{where}：缺少代表点坐标 `coord`，无法计算格内偏移")
    strength = _tensor(data, "strength")
    if strength is None:
        raise RuntimeError(f"{where}：缺少代表点强度 `strength`，无法计算强度差")
    coord = coord.reshape(-1, 3).float()
    strength = strength.reshape(-1, 1).float()
    if coord.shape[0] != strength.shape[0]:
        raise RuntimeError(f"{where}：代表点坐标 {coord.shape[0]} 行与强度 {strength.shape[0]} 行不一致")
    if int(index.max()) >= coord.shape[0]:
        raise RuntimeError(f"{where}：原点→代表点索引超出代表点数 {coord.shape[0]}")
    return coord[index], strength[index]


# ------------------------------------------------------------------ 格内 1/n 权重
def cell_ids(coord, frame_ids, grid=GRID):
    """每点所属网格号（帧号 × 网格坐标），同格点共享一个连续编号。"""
    coord = torch.as_tensor(coord).float().reshape(-1, 3)
    frame_ids = torch.as_tensor(frame_ids).reshape(-1).long()
    if frame_ids.numel() != coord.shape[0]:
        raise RuntimeError(f"帧号 {frame_ids.numel()} 个与坐标 {coord.shape[0]} 行不一致")
    cells = torch.floor(coord / float(grid)).long()
    key = torch.cat((frame_ids.unsqueeze(-1), cells), dim=-1)
    _, index = torch.unique(key, dim=0, return_inverse=True)
    return index.reshape(-1)


def cell_statistics(label, cell, classes=CLASSES):
    """按格统计 + 格内 1/n 权重：每个**已标注**格的总权重为 1，忽略点权重 0。"""
    label = torch.as_tensor(label).reshape(-1).long()
    cell = torch.as_tensor(cell).reshape(-1).long()
    if label.numel() != cell.numel():
        raise RuntimeError(f"标签 {label.numel()} 个与格号 {cell.numel()} 个不一致")
    valid = (label >= 0) & (label < int(classes))
    unique_cells, inverse = torch.unique(cell, dim=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    total = len(unique_cells)
    big = torch.iinfo(torch.int64).max
    low = torch.full((total,), big, dtype=torch.int64, device=label.device)
    high = torch.full((total,), -1, dtype=torch.int64, device=label.device)
    if bool(valid.any()):
        low = low.scatter_reduce(0, inverse[valid], label[valid], reduce="amin")
        high = high.scatter_reduce(0, inverse[valid], label[valid], reduce="amax")
    labelled = high >= 0
    single = labelled & (low == high)
    multi = high > low
    counts = torch.zeros(total, dtype=torch.float32, device=label.device)
    if bool(valid.any()):
        counts = counts.index_add(0, inverse[valid], torch.ones(int(valid.sum()),
                                                                dtype=torch.float32,
                                                                device=label.device))
    weight = torch.zeros(label.numel(), dtype=torch.float32, device=label.device)
    weight[valid] = 1.0 / counts[inverse[valid]].clamp_min(1.0)
    stats = {
        "cells": int(total),
        "labelled_cells": int(labelled.sum()),
        "single_class_cells": int(single.sum()),
        "multi_class_cells": int(multi.sum()),
        "labelled_points": int(valid.sum()),
        "per_cell_labelled_points": counts,
        "single_cell_points": int(single[inverse][valid].sum()),
        "multi_cell_points": int(multi[inverse][valid].sum()),
    }
    return weight, stats


def weighted_origin_ce(logits, label, weight, classes=CLASSES):
    """原点 CE：格内 1/n 加权后按格平均（每格总权重 1）；同时返回未加权原值。"""
    logits = logits.float().reshape(-1, int(classes))
    label = torch.as_tensor(label).reshape(-1).long()
    weight = torch.as_tensor(weight).reshape(-1).float()
    if label.numel() != logits.shape[0] or weight.numel() != logits.shape[0]:
        raise RuntimeError(f"CE 行数不一致：logits {logits.shape[0]} / 标签 {label.numel()} / "
                           f"权重 {weight.numel()}")
    valid = (label >= 0) & (label < int(classes))
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return zero, zero
    nll = F.cross_entropy(logits[valid], label[valid], reduction="none")
    chosen = weight[valid]
    weighted = (nll * chosen).sum() / chosen.sum().clamp_min(1e-12)
    raw = nll.mean()
    return weighted, raw


# ------------------------------------------------------------------ 附加通道
def extra_channels(method, origin_coord, rep_coord, origin_strength, rep_strength, grid=GRID):
    """两组唯一的差别：`geom` 用原点相对格内均值的偏移与强度差，`zero` 显式置零。"""
    if method not in METHODS:
        raise ValueError(f"未知方法 {method}（可选 {METHODS}）")
    origin_coord = torch.as_tensor(origin_coord).float().reshape(-1, 3)
    rows = origin_coord.shape[0]
    if method == "zero":
        return origin_coord.new_zeros((rows, EXTRA))
    grid = float(grid)
    if grid <= 0:
        raise ValueError(f"网格大小必须为正：{grid}")
    rep_coord = torch.as_tensor(rep_coord).float().reshape(-1, 3)
    origin_strength = torch.as_tensor(origin_strength).float().reshape(-1, 1)
    rep_strength = torch.as_tensor(rep_strength).float().reshape(-1, 1)
    if rep_coord.shape[0] != rows or origin_strength.shape[0] != rows or rep_strength.shape[0] != rows:
        raise RuntimeError(f"附加通道行数不一致：原点 {rows} / 代表点 {rep_coord.shape[0]} / "
                           f"原点强度 {origin_strength.shape[0]} / 代表点强度 {rep_strength.shape[0]}")
    offset = (origin_coord - rep_coord) / grid
    difference = origin_strength - rep_strength
    return torch.cat((offset, difference), dim=-1)


def head_parameters(rep_channels=REP_CHANNELS, classes=CLASSES, hidden=HIDDEN):
    """残差头参数量（与 `RawPointHead` 构造一致，两组相同）。"""
    trunk = (int(rep_channels) + EXTRA) * int(hidden) + int(hidden)
    projection = int(hidden) * int(classes) + int(classes)
    return trunk + projection


# ------------------------------------------------------------------ 残差头
class RawPointHead(nn.Module):
    """68 → 32 → 16 的 GELU 残差头，末层零初始化（训练开始时残差恒为 0）。

    只接收代表点特征与附加 4 通道，不接触标签；`method` 只决定附加通道是否置零。
    """

    def __init__(self, rep_channels=REP_CHANNELS, classes=CLASSES, hidden=HIDDEN,
                 method="geom", grid=GRID):
        super().__init__()
        self.rep_channels = int(rep_channels)
        self.classes = int(classes)
        self.hidden = int(hidden)
        self.grid = float(grid)
        self.method = str(method)
        if self.method not in METHODS:
            raise ValueError(f"未知方法 {self.method}（可选 {METHODS}）")
        self.trunk = nn.Sequential(nn.Linear(self.rep_channels + EXTRA, self.hidden), nn.GELU())
        self.projection = nn.Linear(self.hidden, self.classes)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.reset_stats()

    def reset_stats(self):
        self.stats = {"forwards": 0, "points": 0.0, "residual_norm_sum": 0.0,
                      "offset_abs_sum": 0.0, "strength_abs_sum": 0.0,
                      "residual_abs_max": 0.0}

    def forward(self, rep_feature, extra):
        if rep_feature.shape[-1] != self.rep_channels:
            raise RuntimeError(f"代表点特征通道 {rep_feature.shape[-1]} 与构造值 "
                               f"{self.rep_channels} 不一致")
        if extra.shape[-1] != EXTRA:
            raise RuntimeError(f"附加通道宽度 {extra.shape[-1]} 应为 {EXTRA}")
        # 小网络强制 float32：格内偏移是 0.05 m 量级的小量，bf16/fp16 尾数不足以保住它
        with torch.autocast(rep_feature.device.type, enabled=False):
            residual = self.projection(
                self.trunk(torch.cat((rep_feature.float(), extra.float()), dim=-1)))
        self._record(residual, extra)
        return residual

    def _record(self, residual, extra):
        with torch.no_grad():
            stats = self.stats
            stats["forwards"] += 1
            stats["points"] += float(residual.shape[0])
            stats["residual_norm_sum"] += float(residual.detach().float().norm(dim=-1).sum())
            stats["residual_abs_max"] = max(stats["residual_abs_max"],
                                            float(residual.detach().float().abs().max()))
            if extra.numel():
                stats["offset_abs_sum"] += float(extra.detach().float()[:, :3].abs().sum())
                stats["strength_abs_sum"] += float(extra.detach().float()[:, 3:].abs().sum())

    def summary(self):
        stats = self.stats
        points = stats["points"]
        return {
            "forwards": int(stats["forwards"]),
            "points": int(points),
            "residual_norm_mean": (stats["residual_norm_sum"] / points) if points else None,
            "residual_abs_max": stats["residual_abs_max"],
            "extra_offset_abs_mean": (stats["offset_abs_sum"] / (3.0 * points)) if points else None,
            "extra_strength_abs_mean": (stats["strength_abs_sum"] / points) if points else None,
        }


# ------------------------------------------------------------------ 安装：包住原 segmentor 的 forward
def _seg_head(model):
    """取上游线性分割头（PTv3 base：`seg_head: 64 → 16`）。"""
    head = getattr(model, "seg_head", None)
    if head is None:
        raise SystemExit("模型没有 `seg_head`，无法确定代表点解码特征宽度与类别数"
                         "（本组只支持 PTv3 base 那条 `enc → dec → seg_head` 结构）")
    for name in ("in_features", "out_features"):
        if not hasattr(head, name):
            raise SystemExit(f"`seg_head` 缺少 `{name}`，无法安装原始点回填头")
    return head


def lovasz_criterion(model):
    """从上游 `model.criteria` 里取 Lovász 损失模块（沿用作者实现，不在本包重写 Lovász）。

    本组优化目标 = 原点加权 CE + 代表点 Lovász，因此不能再用 `model.criteria` 的总和；
    这里只借其中的 LovaszLoss，调用方式与上游 forward 相同：`criterion(logits, target)`。
    """
    criteria = getattr(model, "criteria", None)
    candidates = []
    if isinstance(criteria, dict):
        candidates = list(criteria.values())
    elif criteria is not None:
        candidates = list(getattr(criteria, "criteria", criteria))
    for module in candidates:
        name = module._get_name() if hasattr(module, "_get_name") else type(module).__name__
        if "Lovasz" in name or "Lovász" in name:
            return module, name
    raise SystemExit("上游 model.criteria 里找不到 LovaszLoss；本组损失要求“代表点 Lovász 权重 1”，"
                     "没有作者 Lovász 实现时不另写一份")


class BackfillSegmentor:
    """把「代表点 logits → 原始点回填 + 残差头」接在 segmentor 的 forward 之后。

    - `result["seg_logits"]`：**仍是代表点**的原分类分数（与底座 P0 完全同口径，供每轮普通验证选模）；
    - `result["origin_logits"]`：原始点分数 = 代表点分数回填 + 残差（仅当批里带原点字段）；
    - `result["origin_base_logits"]`：回填的原点头分数（不含残差，用于评测里的净纠错对照）；
    - `result["loss"]`：训练态 = 原点加权 CE + 代表点 Lovász（权重各 1）。
    """

    def __init__(self, model, method, grid=GRID, hidden=HIDDEN, lovasz=None):
        self.model = model
        self.method = str(method)
        self.grid = float(grid)
        self.lovasz = lovasz
        head = _seg_head(model)
        self.rep_channels = int(head.in_features)
        self.classes = int(head.out_features)
        self.head = RawPointHead(self.rep_channels, self.classes, hidden=hidden,
                                 method=self.method, grid=self.grid)
        model.add_module("lab_raw_point_head", self.head)
        self.base_forward = model.forward
        self.stats = {"steps": 0, "origin_points": 0, "rep_points": 0, "labelled_points": 0,
                      "cells": 0, "labelled_cells": 0, "single_class_cells": 0,
                      "multi_class_cells": 0, "single_cell_points": 0, "multi_cell_points": 0,
                      "origin_ce_weighted_sum": 0.0, "origin_ce_raw_sum": 0.0,
                      "lovasz_raw_sum": 0.0, "lovasz_weighted_sum": 0.0,
                      "per_class_support": [0] * self.classes}
        self.report = {
            "method": self.method, "grid": self.grid, "hidden": int(hidden),
            "rep_channels": self.rep_channels, "classes": self.classes,
            "extra_channels": list(EXTRA_CHANNELS), "zero_extra": self.method == "zero",
            "head_parameters": head_parameters(self.rep_channels, self.classes, hidden),
            "zero_init_last": True, "lovasz": lovasz is not None,
        }

    # -------------------------------------------------------------- 前向
    def forward(self, data):
        training = bool(self.model.training)
        where = f"原始点回填（{_where_kind(training)}）"
        present = isinstance(data.get("origin_coord"), torch.Tensor)
        if training and not present:
            resolve_origin(data, where)          # 直接点名缺哪个字段，不静默降级
        captured = {}

        def hook(_module, inputs, _output):
            if not inputs:
                raise RuntimeError(f"{where}：seg_head 前向没有输入，无法取 64 维代表点特征")
            captured["feature"] = inputs[0]

        handle = self.model.seg_head.register_forward_hook(hook)

        try:
            result = self.base_forward(data)
        finally:
            handle.remove()

        feature = captured.get("feature")
        if feature is None:
            raise RuntimeError(f"{where}：没有捕获到 seg_head 输入（代表点解码特征），"
                               "上游 forward 可能改了结构；请先核对上游 segmentor")
        logits = result["seg_logits"]
        if logits.dim() != 2:
            logits = logits.reshape(-1, self.classes)
        result["rep_seg_logits"] = logits
        result["seg_logits"] = logits
        if not present:
            return result
        if not training and "origin_segment" not in data:
            origin = SimpleNamespace(index=data["origin_index"], coord=data["origin_coord"],
                                     strength=data["origin_strength"])
        else:
            origin = resolve_origin(data, where, rep_points=logits.shape[0])
        index = origin.index.to(logits.device)
        rep_feature = feature.reshape(logits.shape[0], -1)
        # 以格内质心和平均强度为基准。一个分片可能只含部分格。
        xyzi = torch.cat([origin.coord.to(logits.device).float(),
                          origin.strength.to(logits.device).float().reshape(-1, 1)], dim=1)
        means = xyzi.new_zeros((len(logits), 4)).index_add_(0, index, xyzi)
        means /= torch.bincount(index, minlength=len(logits)).clamp_min(1)[:, None]
        extra = extra_channels(self.method, xyzi[:, :3], means[index, :3],
                               xyzi[:, 3:], means[index, 3:], grid=self.grid)
        residual = self.head(rep_feature[index], extra)
        base = logits.float()[index]
        origin_logits = base + residual
        if not training and "rep_row" in data:
            result["seg_logits"] = origin_logits[data["rep_row"].long()]
            result["loss"] = self.model.criteria(result["seg_logits"], data["segment"])
        result["origin_logits"] = origin_logits
        result["origin_base_logits"] = base
        result["origin_index"] = index
        if training:
            parts, stats = self._loss(data, logits, origin, origin_logits)
            result["loss"] = parts["loss"]
            result["loss_parts"] = {key: float(value) for key, value in parts.items()}
            result["backfill_stats"] = stats
        return result

    # -------------------------------------------------------------- 损失与统计
    def _loss(self, data, logits, origin, origin_logits):
        device = origin_logits.device
        label = origin.label.to(device)
        # 帧号取代表点所在原帧（批里 offset 是按代表点给的），原始点继承其代表点的帧号
        cell = origin.index.to(device)
        weight, cell_stats = cell_statistics(label, cell, self.classes)
        with torch.autocast(device.type, enabled=False):
            ce_weighted, ce_raw = weighted_origin_ce(origin_logits, label, weight, self.classes)
            if self.lovasz is None:
                raise RuntimeError("训练态需要上游 LovaszLoss（install 时未提供）："
                                   "本组损失要求代表点 Lovász 权重 1")
            target = _tensor(data, "segment")
            if target is None:
                raise RuntimeError("训练批缺少代表点标签 `segment`，无法计算代表点 Lovász")
            lovasz_raw = self.lovasz(logits.float(), target.reshape(-1).to(device))
            if not torch.is_tensor(lovasz_raw):
                raise RuntimeError("上游 Lovász 没有返回张量，无法与原点 CE 相加")
            lovasz_weighted = lovasz_raw.to(ce_weighted.dtype) * 1.0
            loss = ce_weighted + lovasz_weighted
        valid = (label >= 0) & (label < self.classes)
        stats = {
            "origin_points": int(label.numel()),
            "rep_points": int(logits.shape[0]),
            "labelled_points": cell_stats["labelled_points"],
            "cells": cell_stats["cells"],
            "labelled_cells": cell_stats["labelled_cells"],
            "single_class_cells": cell_stats["single_class_cells"],
            "multi_class_cells": cell_stats["multi_class_cells"],
            "single_cell_points": cell_stats["single_cell_points"],
            "multi_cell_points": cell_stats["multi_cell_points"],
            "per_class_support": torch.bincount(label[valid], minlength=self.classes)[
                :self.classes].tolist(),
        }
        self._accumulate(stats, {"origin_ce_weighted": ce_weighted, "origin_ce_raw": ce_raw,
                                 "lovasz_raw": lovasz_raw, "lovasz_weighted": lovasz_weighted})
        parts = {"loss": loss, "origin_ce_weighted": ce_weighted, "origin_ce_raw": ce_raw,
                 "lovasz_raw": lovasz_raw, "lovasz_weighted": lovasz_weighted}
        return parts, stats

    def _accumulate(self, stats, parts):
        state = self.stats
        state["steps"] += 1
        for key in ("origin_points", "rep_points", "labelled_points", "cells",
                    "labelled_cells", "single_class_cells", "multi_class_cells",
                    "single_cell_points", "multi_cell_points"):
            state[key] += int(stats.get(key) or 0)
        support = stats.get("per_class_support") or []
        for index, value in enumerate(support[: self.classes]):
            state["per_class_support"][index] += int(value)
        for key, value in parts.items():
            slot = f"{key}_sum"
            amount = float(value.detach()) if torch.is_tensor(value) else float(value)
            state[slot] = state.get(slot, 0.0) + amount

    # -------------------------------------------------------------- 统计出口
    def summary(self, reset=True):
        stats = self.stats
        steps = max(int(stats["steps"]), 1)
        origin_points = int(stats["origin_points"])
        rep_points = int(stats["rep_points"])
        labelled_cells = int(stats["labelled_cells"])
        summary = {
            "steps": int(stats["steps"]),
            "origin_points": origin_points,
            "rep_points": rep_points,
            "origin_rep_ratio": (origin_points / rep_points) if rep_points else None,
            "labelled_points": int(stats["labelled_points"]),
            "cells": int(stats["cells"]),
            "labelled_cells": labelled_cells,
            "single_class_cells": int(stats["single_class_cells"]),
            "multi_class_cells": int(stats["multi_class_cells"]),
            "single_class_cell_ratio": (stats["single_class_cells"] / labelled_cells
                                        if labelled_cells else None),
            "multi_class_cell_ratio": (stats["multi_class_cells"] / labelled_cells
                                       if labelled_cells else None),
            "single_cell_points": int(stats["single_cell_points"]),
            "multi_cell_points": int(stats["multi_cell_points"]),
            "origin_ce_weighted_mean": stats["origin_ce_weighted_sum"] / steps,
            "origin_ce_raw_mean": stats["origin_ce_raw_sum"] / steps,
            "lovasz_raw_mean": stats["lovasz_raw_sum"] / steps,
            "lovasz_weighted_mean": stats["lovasz_weighted_sum"] / steps,
            "loss_weights": {"origin_ce": 1.0, "lovasz": 1.0},
            "per_class_origin_support": list(stats["per_class_support"]),
            "head": self.head.summary(),
        }
        if reset:
            self.reset_stats()
        return summary

    def reset_stats(self):
        classes = self.classes
        self.stats = {"steps": 0, "origin_points": 0, "rep_points": 0, "labelled_points": 0,
                      "cells": 0, "labelled_cells": 0, "single_class_cells": 0,
                      "multi_class_cells": 0, "single_cell_points": 0, "multi_cell_points": 0,
                      "origin_ce_weighted_sum": 0.0, "origin_ce_raw_sum": 0.0,
                      "lovasz_raw_sum": 0.0, "lovasz_weighted_sum": 0.0,
                      "per_class_support": [0] * classes}
        self.head.reset_stats()


# ------------------------------------------------------------------ 对外接口
def install_raw_point_head(model, *, method, grid=GRID, hidden=HIDDEN, lovasz=None):
    """安装原始点回填头；返回安装报告（方法/通道/参数量）。重复安装直接拒绝。"""
    if method not in METHODS:
        raise SystemExit(f"--method 只支持 {METHODS}，实际 {method}")
    existing = getattr(model, "lab_raw_backfill", None)
    if existing is not None:
        raise SystemExit("该模型已经安装过原始点回填头，拒绝重复安装")
    holder = BackfillSegmentor(model, method, grid=grid, hidden=hidden, lovasz=lovasz)
    model.lab_raw_backfill = holder
    model.forward = holder.forward
    return holder.report


def installed(model):
    return getattr(model, "lab_raw_backfill", None)


def collect_backfill_stats(model, reset=True):
    """取本组逐轮统计（原点/代表点数、格内单类/多类、各类支持、残差范数、两项损失原值/加权值）。"""
    holder = installed(model)
    if holder is None:
        raise SystemExit("模型未安装原始点回填头，取不到回填统计")
    return holder.summary(reset=reset)


def settings_from_protocol(protocol_json, method=None):
    """协议 JSON 的 `raw_head` → install 参数（训练/评测必须同一份，否则权重对不上）。"""
    block = protocol_json.get("raw_head") or {}
    methods = tuple(block.get("methods") or METHODS)
    chosen = method if method is not None else (methods[0] if len(methods) == 1 else None)
    if chosen is None:
        raise SystemExit(f"--method 必须显式给出（{methods}）；两组是不同训练，不能自动挑")
    if chosen not in METHODS:
        raise SystemExit(f"--method 只支持 {METHODS}，实际 {chosen}")
    if chosen not in methods:
        raise SystemExit(f"协议 JSON 的 raw_head.methods={methods} 不含 {chosen}")
    return {
        "method": chosen,
        "methods": methods,
        "grid": float(block.get("grid", GRID)),
        "hidden": int(block.get("hidden", HIDDEN)),
        "rep_channels": int(block.get("rep_channels", REP_CHANNELS)),
        "classes": int(block.get("classes", CLASSES)),
        "extra": list(block.get("extra_channels") or EXTRA_CHANNELS),
        "loss_weights": dict(block.get("loss_weights") or {"origin_ce": 1.0, "lovasz": 1.0}),
    }
