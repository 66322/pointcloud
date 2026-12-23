"""逐尺度分工（scale_division）—— 同一"有效行处理"下四组注入方案的实现（§6.1 第二行）。

研究问题（``full_training/docs/EXPERIMENT_PROPOSALS.md`` §6.1 第二行）
---------------------------------------------------------------------
DITR 在解码器四个反池化层各注入一次图像残差：40/20/10 cm 用的是**池化到该尺度的**
图像特征（父格语义），5 cm 用的是**本点自己**的赋值向量（细节）。历史 B9 的层号容易误读：
[实跑层号] 里"最粗 40 cm 仅留一层"= 81.59、"最细 5 cm 仅留一层"= 79.04，说的是**保留哪一层
注入**，不是"最细层语义最好"。本组不再猜层号，而把"哪几层注入、最细层注入什么"写成四组
显式计划，在**同一有效行处理**下发各自完整 50 轮训练。

四组（``--treatment``）
-----------------------
===============================  ==========  ======================================================
组别                             注入层      最细 5 cm 层注入什么
===============================  ==========  ======================================================
``four_layer``                   40/20/10/5  上游原四层（40 cm 用池化到该尺度的图像特征，
                                             5 cm 用本点赋值向量），只把投影换成"仅有效行"
``coarsest_only``                40          ——（其余三层不注入，输出恒为零）
``coarse_semantic_fine_detail``  40 + 5      本点向量 − 40 cm 父格均值（父格按原帧+相机分开；
                                             有效子点需跨至少两个视觉块才注入，否则零）
``same_capacity_point``          40 + 5      本点赋值向量（**与上一组同一批跨块有效行**）
===============================  ==========  ======================================================

**同容量对照的行口径。** ``same_capacity_point`` 与 ``coarse_semantic_fine_detail`` 注入**完全
相同的行**（同一 (父格, 原帧, 相机) 内跨 ≥2 个视觉块的有效子点），投影模块、投影宽度、注入
位置也相同；两组唯一差别是送进投影的张量（``本点向量`` vs ``本点向量 − 父格均值``）。这样
``coarse_semantic_fine_detail − same_capacity_point`` 只含**差异项**，而
``coarse_semantic_fine_detail − coarsest_only`` 混有"多一次注入"的容量效应。若让同容量组在
全部有效行上注入本点向量，差值会同时混入行数差异，无法隔离差异项；该取舍见 README「待决策偏差」。
四组都保留全部四个 ``proj_image_feat`` 模块（未注入层用一个输出恒零的死支路留在计算图里），
所以**总参数量逐位相同**；实际承担投影的**行数**按组不同，按层记录（``epochs.csv``/``summary.json``）。

有效行处理（四组共用）
----------------------
- 池化侧：图像特征只对**有效**子点做最大归约；完全没有有效子点的父格置零（``masked_pool_forward``）。
- 注入侧：只有有效行进入 ``proj_image_feat``；无效行残差严格为 0；单行投影用 running stats
  前向且不更新（沿用 F0′ 的写法，避免 1 行 BN 在训练态抛异常）。
- 有效性定义：``image_mask & coord 有限 & 0 <= coord/patch < 特征图``（与上游 ``assign_image_feat``
  的"图内"口径一致；``image_mask`` 是否已含边界检查未核实，见 README「未验证」）。

父格按"原帧 + 相机"分组
-----------------------
Mix3D 会把两帧点云混进同一批。40 cm 父格均值因此**不能**跨帧、也不能跨相机：
分组键 = ``(40 cm 父格索引, 原帧, 本点自身有效相机)``。原帧划分与上游 ``assign_image_feat``
一致（有 ``unmix3d_offset`` 用 ``unmix3d_offset``，否则 ``offset``）；相机取**最后有效**的那一路
（上游按相机列序覆盖赋值，后者覆盖前者，见 §6.2「按上游代码最后有效相机赋值」）。"跨至少两个块"
里的**块**按视觉块解释：同一 (父格, 原帧, 相机) 内的有效子点必须落在至少两个不同的图像 patch
块（``coord / patch_size`` 取整后的 ``row * W + col``）才注入，否则差异项 ≡ 0（全部子点在同一
视觉块时，本点向量与父格均值相同）。

上游契约（只读，不修改上游源码）
--------------------------------
- 四个 ``SerializedPooling``：``.forward(point)``、``.reduce``、结果里的 ``pooling_inverse``、
  ``pooling_parent``；图像通道键 ``image_feat``，有效性键 ``lab_image_valid``。
- 四个 ``SerializedUnpooling``（``dec`` 顺序 = 40/20/10/5 cm）：``.proj`` / ``.proj_skip`` /
  ``.proj_image_feat`` / ``.traceable`` / ``.forward(point)``。上游前向是
  ``parent.feat = parent.feat + point.feat[inverse] + proj_image_feat(parent.image_feat)``。
- 本文件只替换 ``SerializedPooling.forward`` / ``SerializedUnpooling.forward``，并在
  ``model.forward`` 前把逐点有效性/自身相机/视觉块/原帧组写进 data（与 F0′ 同一机制，
  不新增上游字段；这些键随 ``Point`` 序列化一起置换，标签顺序始终一致）。
- 40 cm 父格由真实父子索引链恢复：5→10、10→20、20→40 cm 三次池化的 ``pooling_inverse``
  （与 ``point_independent_correction/model.py:ancestor_cells`` 同一假设与核对方式）。

记录
----
``LevelStats`` 每层记录：投影行数（``proj_rows``）、层级行数（``rows``）、有效行数/占比、
注入残差范数（``res_norm``）、投影输入范数（``input_norm``）、最细层差异项范数（``diff_norm``）
与跨块门控通过率（``gate_ratio``）、池化侧污染簇/空洞簇比例。只在 ``training`` 且模型处于训练态
时收集，验证期不混入。
"""
from types import MethodType

import importlib
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

#: 解码器四层（粗 → 细）：40 / 20 / 10 / 5 cm（``dec`` 的模块顺序，与 F 组/F0′ 的层序假设一致）
LEVELS_CM = (40, 20, 10, 5)
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
STAGES = len(LEVELS_CM)
COARSEST, FINEST = 0, STAGES - 1
#: 协议固定六路相机（不按数据自适应；条件评测只改 image_mask 不动列数）
VIEWS = 6

MODE_UPSTREAM = "upstream"    # 该层按上游语义注入（父格池化图像特征 / 最细层为本点赋值向量）
MODE_DETAIL = "detail"        # 最细层注入"本点向量 − 40 cm 父格均值"
MODE_POINT = "point"          # 最细层直接注入本点向量（同容量、同行对照）
MODE_NONE = "none"            # 该层不注入（残差恒为 0）

#: 四组在四个解码层上的注入模式（索引 0..3 = 40/20/10/5 cm）
TREATMENT_PLANS = {
    "four_layer": (MODE_UPSTREAM, MODE_UPSTREAM, MODE_UPSTREAM, MODE_UPSTREAM),
    "coarsest_only": (MODE_UPSTREAM, MODE_NONE, MODE_NONE, MODE_NONE),
    "coarse_semantic_fine_detail": (MODE_UPSTREAM, MODE_NONE, MODE_NONE, MODE_DETAIL),
    "same_capacity_point": (MODE_UPSTREAM, MODE_NONE, MODE_NONE, MODE_POINT),
}
TREATMENTS = tuple(TREATMENT_PLANS)

#: 逐层统计字段（``epochs.csv`` 列名由 ``level_stat_columns`` 派生）
POOL_FIELDS = ("valid_ratio", "contaminated_ratio", "empty_ratio")
DECODER_FIELDS = ("rows", "valid_rows", "proj_rows", "valid_ratio",
                  "res_norm", "input_norm", "gate_ratio", "diff_norm")
BATCH_FIELDS = ("vis_valid_ratio",)

_BATCH_NORMS = (nn.BatchNorm1d, nn.SyncBatchNorm)


# ---------------------------------------------------------------- 有效性 / 分组
def _v3_masks():
    """V3 公共掩码定义（full_training 根目录显式入 sys.path，避免依赖 cwd）。"""
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("experiments.v3.masks")


def view_validity(image_mask, image_coord, patch_size, height, width):
    """逐视角有效掩码：相机掩码 & 坐标有限 & 落在视觉特征图内。

    与 V3 公共定义 ``experiments.v3.masks.legal_views``、F05a ``point_validity`` 同一口径
    （``uv = coord / patch``，``0 <= uv < H/W``）。逐视角判断：掩码关闭的相机即使含
    NaN/inf 也不连坐同点其它有效相机；u=672、u<0、v=378 等越界视角判非法。
    """
    if image_mask.dim() != 2 or image_coord.dim() != 3:
        raise ValueError(f"image_mask{tuple(image_mask.shape)} / "
                         f"image_coord{tuple(image_coord.shape)} 维度不符合 (N,V) / (N,V,2)")
    if tuple(image_mask.shape) != tuple(image_coord.shape[:2]):
        raise ValueError("image_mask 与 image_coord 的前两维必须一致")
    if image_coord.shape[-1] != 2:
        raise ValueError(f"image_coord 最后一维必须是 2，实际 {image_coord.shape[-1]}")
    if not patch_size or patch_size <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"patch_size/H/W 非法：{patch_size}/{height}/{width}")
    return _v3_masks().legal_views(image_coord, image_mask.bool(), patch_size,
                                   (int(height), int(width)))


def own_validity(views):
    """本点自身是否至少有一路有效相机。"""
    return views.bool().any(-1)


def own_camera(views):
    """本点**最后有效**的那一路相机（-1 = 没有有效相机），与上游覆盖赋值顺序一致。"""
    views = views.bool()
    count = int(views.shape[1])
    flipped = views.flip(1).float()
    index = flipped.argmax(-1)
    has = flipped.any(-1)
    camera = (count - 1 - index).to(torch.int64)
    return torch.where(has, camera, torch.full_like(camera, -1))


def frame_groups(data, points):
    """逐点"原帧"组号：用上游 ``unmix3d_offset``（Mix3D 时）否则 ``offset`` 分段。

    与上游 ``assign_image_feat`` 划分点集的方式一致；分段数 = 该次前向的图像批大小。
    Mix3D 在 collate 内完成，``unmix3d_offset`` 记录混合前各原始帧的点数。
    """
    offsets = data.get("unmix3d_offset")
    if offsets is None:
        offsets = data.get("offset")
    if offsets is None:
        raise ValueError("数据缺少 offset/unmix3d_offset，无法按原帧分组")
    offsets = [int(value) for value in torch.as_tensor(offsets).reshape(-1).tolist()]
    if not offsets:
        raise ValueError("offset 为空，无法按原帧分组")
    counts = []
    previous = 0
    for value in offsets:
        counts.append(value - previous)
        previous = value
    if min(counts) < 0:
        raise ValueError(f"offset 非单调：{offsets}")
    if sum(counts) != points:
        raise ValueError(f"offset 分段点数 {sum(counts)} 与点数 {points} 不一致（不能跨帧分组）")
    return torch.repeat_interleave(
        torch.arange(len(counts), dtype=torch.int64), torch.tensor(counts, dtype=torch.int64))


def image_blocks(image_coord, camera, patch_size, width):
    """逐点视觉块编号（``row * width + col``，-1 = 无有效相机）。

    块 = 该点自身相机里的图像 patch（``coord / patch_size`` 取整）。
    """
    if image_coord.dim() != 3 or image_coord.shape[-1] != 2:
        raise ValueError(f"image_coord 必须是 (N,V,2)，实际 {tuple(image_coord.shape)}")
    points = int(image_coord.shape[0])
    if camera.shape != (points,):
        raise ValueError("相机索引长度与点数不一致")
    safe = camera.clamp(min=0)
    coord = image_coord[torch.arange(points, device=image_coord.device), safe] / patch_size
    # 无效点的投影坐标可能是 inf/nan；这里先清理再取整，最后按相机掩码统一置 -1
    coord = torch.nan_to_num(coord, nan=0.0, posinf=0.0, neginf=0.0)
    row = coord[:, 1].to(torch.int64)
    col = coord[:, 0].to(torch.int64)
    block = row * int(width) + col
    return torch.where(camera >= 0, block, torch.full_like(block, -1))


# ---------------------------------------------------------------- 池化归约
def cluster_observed(inverse, valid, size):
    """簇级有效标记：该簇至少有一个有效子点。"""
    observed = torch.zeros(size, dtype=torch.int32, device=valid.device)
    observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    return observed.bool()


def masked_visual_max(features, inverse, valid, observed):
    """只在有效观测上做 max 归约；完全没有观测的簇置零。"""
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((observed.shape[0], features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled.masked_fill(~observed[:, None], 0)


# ---------------------------------------------------------------- 父格统计（最细层差异项）
def cell_group_index(cell, group, groups, keep):
    """把有效子点映射到 ``(父格, 原帧*VIEWS+相机)`` 组的紧凑索引。

    返回 ``(size, scatter)``：``size`` 是组数，``scatter`` 是可直接与 ``values`` 一起送
    ``index_add_`` 的下标（无效点落到哨兵列 ``size``，之后被丢弃）。
    """
    if cell.shape != group.shape or cell.shape != keep.shape:
        raise ValueError("父格/分组/有效性长度不一致")
    if groups <= 0:
        raise ValueError(f"分组上界必须为正，实际 {groups}")
    key = cell.to(torch.int64) * int(groups) + group.to(torch.int64)
    unique, compact = torch.unique(key[keep], return_inverse=True)
    size = int(unique.numel())
    scatter = torch.full((cell.shape[0],), size, dtype=torch.int64, device=cell.device)
    if size:
        scatter[keep] = compact.to(torch.int64)
    return size, scatter


def cell_group_mean(values, scatter, size):
    """按组求均值（``scatter`` 下标落在 ``0..size-1``，列为哨兵列丢弃）；返回 ``(均值表, 计数表)``。

    只对真正参与注入的行调用（见 ``_cross_block_unpool_forward``），因此升 fp32 的临时张量
    只覆盖跨块目标行，不是整张 N×1024 的视觉特征。
    """
    channels = int(values.shape[1])
    sums = values.new_zeros((size + 1, channels))
    sums.index_add_(0, scatter, values)
    counts = torch.bincount(scatter, minlength=size + 1).to(values.dtype)
    return sums[:size] / counts[:size].clamp(min=1)[:, None], counts[:size]


def cell_group_block_span(block, scatter, size):
    """每组内有效子点覆盖的视觉块数是否 ≥ 2（等价于块编号的 max > min），返回长度 size。"""
    block = block.to(torch.int64)
    high = torch.full((size + 1,), -1, dtype=torch.int64, device=block.device)
    low = torch.full((size + 1,), torch.iinfo(torch.int64).max, dtype=torch.int64,
                     device=block.device)
    high.scatter_reduce_(0, scatter, block, reduce="amax", include_self=True)
    low.scatter_reduce_(0, scatter, block, reduce="amin", include_self=True)
    return high[:size] > low[:size]


# ---------------------------------------------------------------- 统计
STATS_ROW_LIMIT = 4096             # 范数统计最多取前 4096 行，避免整张 N×1024 升 fp32


def _mean_row_norm(values, limit=STATS_ROW_LIMIT):
    """逐行 L2 范数的批均值（超过 ``limit`` 行时取前 ``limit`` 行）；空张量记 0。"""
    if values.numel() == 0:
        return 0.0
    sample = values.detach()
    if sample.shape[0] > limit:
        sample = sample[:limit]
    return float(sample.float().norm(dim=1).mean())


class LevelStats:
    """逐层统计收集器：每次前向累积，``snapshot()`` 取均值并清空。

    ``enabled=False`` 或层处于 ``eval`` 时所有 observe 都是空操作（验证不混入训练统计）。
    """

    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self.clear()

    def clear(self):
        self._sum = {}
        self._count = {}
        self._batch_sum = 0.0
        self._batch_count = 0

    def observe_batch(self, valid):
        if not self.enabled:
            return
        self._batch_sum += float(valid.detach().float().mean())
        self._batch_count += 1

    def observe(self, role, level, **values):
        if not self.enabled:
            return
        for key, value in values.items():
            if value is None:
                continue
            name = f"{role}{int(level)}_{key}"
            self._sum[name] = self._sum.get(name, 0.0) + float(value)
            self._count[name] = self._count.get(name, 0) + 1

    def snapshot(self, reset=True):
        """返回 {字段: 均值}；没有任何观测的字段不出现（CSV 写空）。"""
        values = {name: self._sum[name] / count for name, count in self._count.items() if count}
        if self._batch_count:
            values["vis_valid_ratio"] = self._batch_sum / self._batch_count
        if reset:
            self.clear()
        return values

    @property
    def empty(self):
        return not self._sum and not self._batch_count


def merge_snapshot(accumulator, snapshot):
    """把一次快照并入 ``{"sum": {...}, "count": {...}}`` 累加器（按快照次数等权）。"""
    sums, counts = accumulator.setdefault("sum", {}), accumulator.setdefault("count", {})
    for key, value in snapshot.items():
        sums[key] = sums.get(key, 0.0) + value
        counts[key] = counts.get(key, 0) + 1
    return accumulator


def merged_mean(accumulator):
    """累加器的按快照次数均值；没有观测的字段不出现。"""
    sums, counts = accumulator.get("sum", {}), accumulator.get("count", {})
    return {key: sums[key] / counts[key] for key in sums if counts.get(key)}


def level_stat_columns(levels=STAGES):
    """``epochs.csv`` / ``summary.json`` 里逐层统计的列名（固定顺序，四组共用）。"""
    columns = list(BATCH_FIELDS)
    columns += [f"enc{index}_{field}" for index in range(levels) for field in POOL_FIELDS]
    columns += [f"dec{index}_{field}" for index in range(levels) for field in DECODER_FIELDS]
    return tuple(columns)


# ---------------------------------------------------------------- 池化前向
def _record_pooling(layer, valid, inverse, observed):
    """池化侧统计：有效占比、污染簇（部分子点无效）、空洞簇（全部子点无效）。"""
    # 训练/评测都按 ``stats.enabled`` 收集（验证期由调用方显式关闭），不额外看 train/eval 态
    stats = getattr(layer, "lab_stats", None)
    if stats is None or not stats.enabled:
        return
    clusters = int(observed.numel())
    invalid_counts = torch.zeros(clusters, dtype=torch.int64, device=valid.device)
    invalid_counts.index_add_(0, inverse, (~valid).to(torch.int64))
    contaminated = observed & (invalid_counts > 0)
    stats.observe("enc", layer.lab_level,
                  valid_ratio=float(valid.detach().float().mean()),
                  contaminated_ratio=float(contaminated.detach().float().mean()),
                  empty_ratio=float((~observed).detach().float().mean()))


def masked_pool_forward(self, point):
    """池化：图像特征不把无效点的缺失向量带到父格，空集合置零（四组共用）。"""
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    point.pop("image_feat")                     # 原生池化不再参与视觉归约
    try:
        result = self.lab_original_forward(point)
    finally:
        point.image_feat = saved                # 解码器保留的 skip parent 是同一对象
    if "pooling_parent" in result:
        result["pooling_parent"]["image_feat"] = saved
    if "pooling_inverse" not in result:
        raise RuntimeError("上游池化结果缺少 pooling_inverse，无法计算逐层有效掩码")
    inverse = result["pooling_inverse"].long()
    if inverse.numel() and int(inverse.min()) < 0:
        raise RuntimeError("池化逆索引出现负数")
    observed = cluster_observed(inverse, valid, len(result.feat))
    _record_pooling(self, valid, inverse, observed)
    result["lab_image_valid"] = observed
    result.image_feat = masked_visual_max(saved, inverse, valid, observed)
    state = getattr(self, "lab_state", None)
    if state is not None:
        state["inverses"][self.lab_level] = inverse
        state["sizes"][self.lab_level] = int(len(result.feat))
    return result


# ---------------------------------------------------------------- 注入前向
def _projection_layers(module):
    return list(module) if isinstance(module, nn.Sequential) else [module]


def _project_rows(layer, rows):
    """只有有效行的投影；单行且训练态时用 running stats 前向且不更新（F0′ 写法）。"""
    module = layer.proj_image_feat
    layers = _projection_layers(module)
    if rows.shape[0] == 1 and layer.training and any(
            isinstance(item, _BATCH_NORMS) for item in layers):
        value = rows
        for item in layers:
            if isinstance(item, _BATCH_NORMS):
                value = F.batch_norm(value, item.running_mean, item.running_var,
                                     item.weight, item.bias, False, 0.0, item.eps)
            else:
                value = item(value)
        return value
    return module(rows)


def _keepalive(layer):
    """把未接数据的投影参数留在计算图里（输出严格 0），避免 DDP 判成未使用参数。"""
    if not layer.training:
        return None
    total = None
    for parameter in layer.proj_image_feat.parameters():
        term = parameter.reshape(-1)[:1].sum() * 0
        total = term if total is None else total + term
    return total


def _record_injection(layer, rows, valid, residual, *, gate=None, difference=None):
    """注入侧统计：行数、有效行占比、投影行数、残差/输入范数、跨块门控通过率、差异项范数。"""
    stats = getattr(layer, "lab_stats", None)
    if stats is None or not stats.enabled:
        return
    values = {"rows": int(residual.shape[0]),
              "proj_rows": int(rows.shape[0]),
              "res_norm": _mean_row_norm(residual),
              "input_norm": _mean_row_norm(rows)}
    if valid is not None and valid.numel() == residual.shape[0]:
        values["valid_rows"] = int(valid.sum())
        values["valid_ratio"] = float(valid.detach().float().mean())
    if gate is not None and valid is not None and valid.numel() == gate.numel():
        total = int(valid.sum())
        values["gate_ratio"] = (float(gate.detach().sum()) / total) if total else 0.0
    if difference is not None:
        values["diff_norm"] = _mean_row_norm(difference)
    stats.observe("dec", layer.lab_level, **values)


def upstream_unpool_forward(self, point):
    """粗层/最细层的上游语义注入：父格池化图像特征，只有有效行进入 ``proj_image_feat``。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    rows = parent.image_feat[valid]
    residual = torch.zeros_like(base)
    if rows.shape[0]:
        residual[valid] = _project_rows(self, rows).to(residual.dtype)
    else:
        keepalive = _keepalive(self)
        if keepalive is not None:
            residual = residual + keepalive.to(residual.dtype)
    _record_injection(self, rows, valid, residual)
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


#: 跨块注入的两种信号（行选择逐位相同，只差送进投影的张量）
_CROSS_BLOCK_SIGNALS = {MODE_DETAIL: "difference", MODE_POINT: "point"}


def _cross_block_unpool_forward(self, point, mode):
    """最细层跨块注入：``detail`` = 本点向量 − 40 cm 父格均值，``point`` = 本点向量。

    两组共用**同一批行**（同一 (父格, 原帧, 相机) 内跨 ≥2 个视觉块的有效子点），
    因此参数量、投影行数逐批相同，差值只来自差异项。
    """
    if mode not in _CROSS_BLOCK_SIGNALS:
        raise ValueError(f"未知跨块注入模式：{mode!r}")
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    values = parent.image_feat
    count = int(values.shape[0])
    if count != base.shape[0]:
        raise RuntimeError(f"最细层行数 {base.shape[0]} 与本点视觉行数 {count} 不一致")

    cell, _ = _coarsest_cells(self, count)
    frame = parent["lab_frame_group"]
    camera = parent["lab_own_camera"]
    block = parent["lab_block"]
    groups = (int(frame.max()) + 1 if count else 0) * VIEWS
    group = frame * VIEWS + camera
    keep = valid & (group >= 0)
    size, scatter = cell_group_index(cell, group, groups, keep)
    spans = cell_group_block_span(block, scatter, size)
    spanning = spans.nonzero(as_tuple=True)[0]
    n_span = int(spanning.numel())

    # 只给"跨块组"的成员行算均值：把跨块组重排成紧凑下标，非成员行记 -1（不进均值、不注入）
    residual = torch.zeros_like(base)
    target = torch.zeros_like(keep)
    difference = None
    signal = None
    if n_span:
        compact = torch.full((size + 1,), -1, dtype=torch.int64, device=cell.device)
        compact[spanning] = torch.arange(n_span, dtype=torch.int64, device=cell.device)
        group_of_row = compact[scatter]                    # scatter == size 的无效点落到哨兵 -1
        target = group_of_row >= 0
        index = target.nonzero(as_tuple=True)[0]
        selected = values.index_select(0, index).float()
        if mode == MODE_DETAIL:
            mean, _ = cell_group_mean(selected, group_of_row[index], n_span)
            difference = selected - mean.index_select(0, group_of_row[index])
            signal = difference
            if "v3_visual_fine" in parent:
                # Only the independently established cross-block target rows receive I.
                # Preserve the original detail difference; do not center the I increment twice.
                signal = signal + parent["v3_visual_fine"].index_select(0, index).float()
        else:
            signal = selected
        residual[index] = _project_rows(self, signal).to(residual.dtype)
    else:
        keepalive = _keepalive(self)
        if keepalive is not None:
            residual = residual + keepalive.to(residual.dtype)
    projected = (signal if signal is not None else values[:0])
    _record_injection(self, projected, valid, residual,
                      gate=target if n_span else None, difference=difference)
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def detail_unpool_forward(self, point):
    """最细层注入"本点向量 − 40 cm 父格均值"（父格按原帧+相机分开，跨块门控）。"""
    return _cross_block_unpool_forward(self, point, MODE_DETAIL)


def point_unpool_forward(self, point):
    """最细层直接注入本点向量（同容量、同行对照）。"""
    return _cross_block_unpool_forward(self, point, MODE_POINT)


def pure_unpool_forward(self, point):
    """该层不注入（``coarsest_only`` 的后三层）：输出与纯点反池化逐位相同。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent.feat = parent.feat + point.feat[inverse]
    keepalive = _keepalive(self)
    if keepalive is not None:
        parent.feat = parent.feat + keepalive.to(parent.feat.dtype)
    if self.traceable:
        parent["unpooling_parent"] = point
    valid = parent["lab_image_valid"]
    _record_injection(self, parent.image_feat[:0], valid, torch.zeros_like(parent.feat))
    return parent


INJECTION_FORWARD = {MODE_UPSTREAM: upstream_unpool_forward,
                     MODE_POINT: point_unpool_forward,
                     MODE_DETAIL: detail_unpool_forward,
                     MODE_NONE: pure_unpool_forward}


def _coarsest_cells(layer, count):
    """把最细层点按真实父子索引链（5→10→20→40 cm）映到 40 cm 父格。"""
    if count <= 0:
        raise RuntimeError(f"最细层行数为 {count}，无法建立 40 cm 父格映射")
    state = getattr(layer, "lab_state", None)
    if state is None:
        raise RuntimeError("缺少池化逆索引缓存，无法计算 40 cm 父格")
    inverses, sizes = state["inverses"], state["sizes"]
    for level in (0, 1, 2):
        if level not in inverses or level not in sizes:
            raise RuntimeError(f"缺少第 {level} 级池化的逆索引/行数，无法建立 40 cm 父格映射")
    to10 = inverses[0].long()
    if len(to10) != count:
        raise RuntimeError(f"5→10 cm 逆索引长度 {len(to10)} 与最细层行数 {count} 不一致")
    to20 = inverses[1].long()[to10]
    to40 = inverses[2].long()[to20]
    for name, cell, size in (("10cm", to10, sizes[0]), ("20cm", to20, sizes[1]),
                             ("40cm", to40, sizes[2])):
        if int(cell.min()) < 0 or int(cell.max()) >= int(size):
            raise RuntimeError(f"{name} 父格索引越界：min={int(cell.min())} "
                               f"max={int(cell.max())} 行数={int(size)}")
    return to40, int(sizes[2])


# ---------------------------------------------------------------- 装配
def vision_encoder(model):
    """取视觉编码器（``dinov2_frozen=True`` 时是上游 ``FrozenDINOv2``，不是 nn.Module）。"""
    base = getattr(model, "module", model)
    encoder = getattr(getattr(base, "backbone", None), "img_enc", None)
    if encoder is None:
        raise RuntimeError("上游骨干没有 img_enc（不是 DITR image 版骨干？）")
    return encoder


def resolve_patch_size(encoder, explicit=None):
    """视觉块大小：优先用调用方传入的协议常量，再用编码器自报的 ``patch_size`` 交叉核对。

    两者都没有时直接报错（不猜分辨率）：协议 JSON 的 ``image.patch_size`` 来自 §2.2 的
    "14 像素图像块 / 27×48 网格"，与作者配置一致。
    """
    candidates = []
    if explicit is not None:
        candidates.append(("install(patch_size=...)", int(explicit)))
    reported = getattr(encoder, "patch_size", None)
    if reported is not None:
        if isinstance(reported, (tuple, list)):
            if len(set(int(value) for value in reported)) != 1:
                raise RuntimeError(f"视觉块不是正方形：{reported}")
            reported = int(reported[0])
        candidates.append((f"{type(encoder).__name__}.patch_size", int(reported)))
    if not candidates:
        raise RuntimeError("无法确定视觉块大小：请在协议 JSON 的 image.patch_size 里给出，"
                           "或让上游视觉编码器自报 patch_size")
    resolved = candidates[0][1]
    if resolved <= 0:
        raise RuntimeError(f"视觉块大小非法：{resolved}")
    for source, value in candidates[1:]:
        if value != resolved:
            raise RuntimeError(f"视觉块大小不一致：{candidates[0][0]}={resolved} 与 "
                               f"{source}={value}")
    return resolved


def _offset_frames(values, points):
    """从 ``unmix3d_offset``（Mix3D 前）或 ``offset`` 取原帧分段；返回 (帧数, 偏移表, 键名)。"""
    key = "unmix3d_offset" if values.get("unmix3d_offset") is not None else "offset"
    offsets = values.get(key)
    if offsets is None:
        raise ValueError("数据缺少 offset/unmix3d_offset，无法按原帧分组")
    offsets = [int(value) for value in torch.as_tensor(offsets).reshape(-1).tolist()]
    if not offsets:
        raise ValueError(f"{key} 为空，无法确定帧数")
    previous = 0
    for value in offsets:
        if value < previous:
            raise ValueError(f"{key} 非单调：{offsets}")
        previous = value
    if points is not None and offsets[-1] != int(points):
        raise ValueError(f"{key} 分段点数 {offsets[-1]} 与点数 {int(points)} 不一致（不能跨帧分组）")
    return len(offsets), offsets, key


def _image_grid(values, patch):
    """按实际 collate 形状取视觉特征网格 ``(H/ patch, W/ patch)``，并证明帧归属才适配扁平输入。

    已核对的上游契约（frozen_student_correction/frozen.py 与 README，batch 12 实测路径）：
    每个样本的图像是 ``[V,3,H,W]``，上游 collate 沿第 0 维 ``cat`` 各样本，因此训练/评测批里
    是**扁平** ``[B*V,3,H,W]``（batch 1 → ``[6,3,H,W]``）；Mix3D 只合并 offset、不改点序与帧归属。
    也接受显式的 5 维 ``[B,V,3,H,W]``（合成/旧自检替身）。两种形态都只从最后两维取 H/W。

    - 4 维扁平：要求 ``N % V == 0``，``B = N / V``，且必须能从 ``unmix3d_offset``/``offset``
      取到帧分段并证明 **B == 帧数**（必要时核对分段总点数 == 点数）；顺序为帧优先、每帧
      相机按 ``CAMERA_ORDER`` 排列。证明不了直接报错，**拒绝含糊 reshape**。
    - 5 维：要求第 1 维 == 6；正常的 ``(B,V,C,H,W)``。
    - 其余维度（含被压扁的 3 维单图）直接报错，不猜 B/V。
    返回值只用于计算视觉网格与合法视角；不重写 ``values["image"]``，保持上游输入原样。
    """
    image = values.get("image")
    if not torch.is_tensor(image):
        raise ValueError(f"数据缺少张量 image（5 维 B,V,C,H,W 或 4 维 B*V,C,H,W），实际 "
                         f"{None if image is None else type(image).__name__}")
    if image.dim() == 5:
        if int(image.shape[1]) != VIEWS:
            raise ValueError(f"5 维 image 的视角维应为 {VIEWS}，实际 {tuple(image.shape)}")
    elif image.dim() == 4:
        rows = int(image.shape[0])
        if rows <= 0 or rows % VIEWS:
            raise ValueError(f"扁平 image 第 0 维 {rows} 不是视角数 {VIEWS} 的正整数倍："
                             f"{tuple(image.shape)}")
        frames_in_image = rows // VIEWS
        points = None
        coord = values.get("coord")
        if torch.is_tensor(coord):
            points = int(coord.shape[0])
        frames, offsets, key = _offset_frames(values, points)
        if frames != frames_in_image:
            raise ValueError(f"扁平 image{tuple(image.shape)} 给出 B={frames_in_image}，"
                             f"但 {key} 记录 {frames} 个原帧：帧归属不能证明，拒绝 reshape")
    else:
        raise ValueError(f"image 必须为 5 维 (B,V,C,H,W) 或 4 维 (B*V,C,H,W)，实际 {tuple(image.shape)}")
    patch = int(patch)
    height_px, width_px = int(image.shape[-2]), int(image.shape[-1])
    if height_px <= 0 or width_px <= 0 or height_px % patch or width_px % patch:
        raise RuntimeError(f"图像尺寸 {tuple(image.shape[-2:])} 不能被 patch_size "
                           f"{patch} 整除，视觉块定义不成立")
    return height_px // patch, width_px // patch


def install_forward(model, stats=None, state=None, patch_size=None):
    """把逐点有效性/自身相机/视觉块/原帧组写进模型输入（不改上游前向）。

    与 F0′ 同一机制：这些键随 data 进入 ``Point(data)``，因此随上游序列化一起置换，
    标签顺序始终一致。``image_mask`` 被评测条件改过（only_front/none）时有效性自动跟随。
    """
    if getattr(model, "lab_validity_installed", False):
        raise RuntimeError("install_forward 已装配过，拒绝重复包装")
    original = model.forward
    resolved = {"patch_size": int(patch_size) if patch_size is not None else None}

    def forward(self, data):
        values = dict(data)
        if resolved["patch_size"] is None:
            resolved["patch_size"] = resolve_patch_size(vision_encoder(self))
        patch = resolved["patch_size"]
        height, width = _image_grid(values, patch)
        views = view_validity(values["image_mask"], values["image_coord"],
                              patch, height, width)
        if views.shape[1] != VIEWS:
            raise ValueError(f"协议要求六路相机，实际 {views.shape[1]} 路")
        if state is not None:
            grid = state.get("grid")
            if grid is None:
                state["grid"] = [height, width]
            elif list(grid) != [height, width]:
                raise RuntimeError(f"视觉特征图尺寸从 {grid} 变成 {[height, width]}，"
                                   "同一次运行不应改变图像分辨率")
            state["patch_size"] = patch
        valid = own_validity(views)
        camera = own_camera(views)
        # V3：把合法视角真正传给上游赋值函数（assign_image_feat 读 image_mask/image_coord）；
        # 非法/关闭视角的坐标在索引前替换成安全值 0，mask 保持为假；合法视角坐标原样保留。
        coord = values["image_coord"]
        if not torch.is_tensor(coord):
            coord = torch.as_tensor(coord)
        safe_coord = torch.where(views.to(coord.device)[..., None] & torch.isfinite(coord),
                                 coord, torch.zeros_like(coord))
        values["image_coord"] = safe_coord
        values["image_mask"] = views
        values["lab_image_valid"] = valid
        values["lab_own_camera"] = camera
        values["lab_frame_group"] = frame_groups(values, int(valid.numel())).to(valid.device)
        values["lab_block"] = image_blocks(safe_coord, camera, patch, width)
        if stats is not None:
            stats.observe_batch(valid)
        return original(values)

    model.forward = MethodType(forward, model)
    model.lab_validity_installed = True


def install(model, api, treatment, stats=None, *, patch_size=None):
    """把一个组别装到真实 DITR 骨干上：4 级池化 / 4 级反池化必须齐全，不符即报错。"""
    if treatment not in TREATMENTS:
        raise ValueError(f"未知组别：{treatment}（可选 {TREATMENTS}）")
    if getattr(model, "lab_treatment", None) is not None:
        raise RuntimeError(f"模型已装配组别 {model.lab_treatment}，拒绝重复装配")
    stats = stats if stats is not None else LevelStats(enabled=False)
    pools, unpools = [], []
    for layer in model.backbone.modules():
        if isinstance(layer, api.SerializedPooling):
            pools.append(layer)
        elif isinstance(layer, api.SerializedUnpooling):
            unpools.append(layer)
    if len(pools) != STAGES or len(unpools) != STAGES:
        raise ValueError(f"期望 {STAGES} 级池化 / {STAGES} 级反池化，"
                         f"实际 {len(pools)}/{len(unpools)}（骨架不是 DITR image 版？）")

    state = {"inverses": {}, "sizes": {}, "patch_size": None, "grid": None}
    for index, layer in enumerate(pools):
        if not hasattr(layer, "reduce"):
            raise ValueError(f"第 {index} 级池化缺少 reduce 属性，无法确认归约方式")
        if layer.reduce != "max":
            raise ValueError(f"掩码最大池化要求上游 reduce='max'，第 {index} 级是 {layer.reduce!r}"
                             "（否则改动的不只是掩码，是归约方式本身）")
        layer.lab_original_forward = layer.forward
        layer.lab_level = index
        layer.lab_stats = stats
        layer.lab_state = state
        layer.forward = MethodType(masked_pool_forward, layer)
    plan = TREATMENT_PLANS[treatment]
    for index, layer in enumerate(unpools):
        layer.lab_original_forward = layer.forward
        layer.lab_level = index
        layer.lab_stats = stats
        layer.lab_state = state
        layer.forward = MethodType(INJECTION_FORWARD[plan[index]], layer)
    install_forward(model, stats, state, patch_size)

    modules = [layer.proj_image_feat for layer in unpools]
    total = sum(parameter.numel() for module in modules for parameter in module.parameters())
    active = sum(parameter.numel() for module, mode in zip(modules, plan) if mode != MODE_NONE
                 for parameter in module.parameters())
    model.lab_treatment = treatment
    model.lab_scale_division = {
        "treatment": treatment,
        "levels_cm": list(LEVELS_CM),
        "level_names": list(LEVEL_NAMES),
        "plan": list(plan),
        "injected_levels_cm": [LEVELS_CM[index] for index, mode in enumerate(plan)
                               if mode != MODE_NONE],
        "finest_mode": plan[FINEST],
        "pooling": "masked_max（只对有效子点取 max，空集合置零）",
        "injection": "只对有效行投影，无效行残差恒为 0，空集合置零",
        "validity": "image_mask & coord 有限 & 0<=coord/patch<特征图（与上游 assign_image_feat 一致）",
        "parent_cell": "40 cm 父格（5→10→20→40 cm 真实父子索引链）",
        "parent_group": "父格再按原帧（unmix3d_offset/offset 分段）× 本点自身最后有效相机分开",
        "cross_block": "同一(父格,原帧,相机)内有效子点需落在 >=2 个不同视觉块"
                       "（coord/patch 取整的 row*W+col）才注入，否则差异项为 0",
        "same_capacity_rows": "same_capacity_point 与 coarse_semantic_fine_detail 注入同一批跨块有效行，"
                              "只差送进投影的张量",
        "projection_parameters_total": int(total),
        "projection_parameters_active": int(active),
        "projection_rows_by_level": [
            "全部有效行" if mode == MODE_UPSTREAM else
            ("—（不注入）" if mode == MODE_NONE else "跨块有效行")
            for mode in plan],
        "note": "四组保留同一批 proj_image_feat 模块（未注入层输出恒零），总参数量相同；"
                "active 只统计真正接数据的层；行数按层写进 epochs.csv/summary.json 的 dec*_proj_rows",
    }
    return model.lab_scale_division
