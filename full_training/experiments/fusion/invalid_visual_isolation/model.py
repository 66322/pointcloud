"""F0′（无效视觉特征隔离，50 轮 DITR D0 协议）——四个组别的池化与注入实现。

研究问题（docs/EXPERIMENT_PROPOSALS.md §6.1）
--------------------------------------------
DITR 把六路相机的 DINOv2-L 特征按投影赋到点上，再在解码器跳连处逐层注入。一个点在某相机里
不可见（落在图像外、被遮挡、无掩码）时它拿的是占位（missing）向量。历史 F0（6 轮）**同时**
改了两处：池化侧改成有效掩码最大池化、注入侧改成只有有效行进入投影。因此 6 轮 +0.506
（六路；docs/RESEARCH_PLAN.md §23.4）不能归给任何一处，且当轮训练损失末差只有约 0.002，
不能用训练损失判断归一化路径的作用。本次按 §6.1 把两处拆成 2×2，四组各自在同一条 50 轮
D0 协议下从头训练、互不共享权重，直接对照同协议的 D0。

四个组别
--------
==========================  ==========================  ==========================================
组别                        池化（赋值侧）              注入（解码器投影侧）
==========================  ==========================  ==========================================
``original``                上游原赋值                  全部行投影（无效点也投影、也加残差）
``masked_max``              有效掩码最大池化            全部行投影后按有效掩码置零
``valid_rows``              上游原赋值                  只有有效行进入 proj_image_feat
``masked_max_valid_rows``   有效掩码最大池化            只有有效行进入 proj_image_feat
==========================  ==========================  ==========================================

"赋值" 只指**池化时图像特征的归约方式**。四个组别的逐点图像赋值（``image_mask`` + 上游
missing 嵌入）完全相同 —— 这是与历史 F0 ``valid_isolated``（还换了 ``image_mask``/missing）
的关键区别。空集合一律置零；单行送 BatchNorm 时用 running stats 前向且不更新（沿用 F0 写法）。

上游契约（只读，不修改上游源码）
--------------------------------
四个 ``SerializedPooling``：``.forward(point)``、``.reduce``、结果里的 ``pooling_inverse``；
四个 ``SerializedUnpooling``：``.proj`` / ``.proj_skip`` / ``.proj_image_feat`` /
``.traceable`` / ``.forward(point)``。``point`` 是上游 ``Point``（``.feat`` 与
``point["feat"]`` 等价），图像通道键 ``image_feat``，池化逆索引 ``pooling_inverse``，
跳连父级 ``pooling_parent``。有效性键 ``lab_image_valid`` 由 ``install_forward`` 按数据里
已有的 ``image_mask``/``image_coord`` 写入，不新增上游字段。

记录
----
``LevelStats`` 收集每级进入投影的行数、有效行占比、无效残差范数、投影层输入均值/方差，
以及池化侧的污染簇/空洞簇比例。训练每步取一次快照，评测每帧取一次。
"""
from types import MethodType

import importlib
from pathlib import Path
import re
import sys

import torch
from torch import nn
from torch.nn import functional as F

STAGES = 4
TREATMENTS = ("original", "masked_max", "valid_rows", "masked_max_valid_rows")

#: 每个组别在两条轴上的取值（见模块说明的表）
MASKED_POOLING = {"original": False, "masked_max": True,
                  "valid_rows": False, "masked_max_valid_rows": True}
INJECTION = {"original": "all_rows", "masked_max": "all_rows_masked",
             "valid_rows": "valid_rows", "masked_max_valid_rows": "valid_rows"}

#: 逐层统计字段（epochs.csv / summary.json 的列名由这里派生）
ENCODER_FIELDS = ("valid_ratio", "contaminated_ratio", "empty_ratio")
DECODER_FIELDS = ("rows", "proj_rows", "valid_ratio", "invalid_res_norm",
                  "invalid_proj_norm", "proj_in_mean", "proj_in_var")
BATCH_FIELDS = ("vis_valid_ratio",)

_BATCH_NORMS = (nn.BatchNorm1d, nn.SyncBatchNorm)


# ------------------------------------------------------------------ 有效性
def _v3_masks():
    """V3 公共掩码定义（full_training 根目录显式入 sys.path，避免依赖 cwd）。"""
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("experiments.v3.masks")


def view_validity(image_mask, image_coord, patch_size=None, height=None, width=None):
    """逐视角有效性（V3）：``image_mask & finite(u,v)``，并可选按特征图网格做图内检查。

    与旧 ``point_validity`` 的关键区别：
    - 逐视角判断，**某列关闭/非有限不连坐同点其它有效相机**；返回 (...,V) 布尔而非点级 any；
    - 给出 ``patch_size,height,width`` 时按 ``uv=coord/patch`` 做 ``0<=u<W & 0<=v<H``
      边界检查（u=672、u<0、v=378 等越界视角判非法），与 F05a/F04b 的 legal 定义一致；
    - 不带边界参数时退化为旧口径 ``mask & finite(coord)``（旧自检直接调用两参形态仍兼容）。

    ``patch_size/height/width`` 必须同时给出或同时省略，否则 ``ValueError``。
    """
    mask, coord = image_mask, image_coord
    if mask is None or coord is None:
        raise ValueError("数据缺少 image_mask / image_coord，无法判断视觉有效性")
    if mask.dim() != 2 or coord.dim() != 3 or tuple(mask.shape[:2]) != tuple(coord.shape[:2]):
        raise ValueError(f"image_mask{tuple(mask.shape)} 与 image_coord{tuple(coord.shape)} "
                         "形状不匹配，无法判断视觉有效性")
    if coord.shape[-1] != 2:
        raise ValueError(f"image_coord 最后一维必须为 2，实际 {coord.shape[-1]}")
    bounds = (patch_size is not None, height is not None, width is not None)
    if any(bounds) and not all(bounds):
        raise ValueError("patch_size/height/width 必须同时给出或同时省略")
    views = mask.bool() & torch.isfinite(coord).all(-1)
    if all(bounds):
        return _v3_masks().legal_views(coord, views, patch_size, (height, width))
    return views


def point_validity(data, image_mask=None, features=None, patch_size=None, *,
                   height=None, width=None):
    """逐点视觉有效性：至少一路相机命中且该视角合法（V3 逐视角，不再要求全部视角有限）。

    兼容三种调用形态：
    1. ``point_validity(data)``：旧自检/旧调用，data 为含 ``image_mask``/``image_coord`` 的字典；
       若字典同时带 ``patch_size``/``patch`` 与 ``image`` 或 ``feature_hw`` 则自动做图内检查；
    2. ``point_validity(data, patch_size=14, height=27, width=48)``：显式图内检查；
    3. ``point_validity(image_coord, image_mask, features, patch_size)``：与 F05a 同形的
       ``features (B,V,C,H,W)`` 契约，``height,width = features.shape[-2:]``。

    返回 (N,) 布尔：本点自身是否至少有一个合法视角。逐视角结果用 ``view_validity``。
    """
    if isinstance(data, dict):
        mask, coord = data.get("image_mask"), data.get("image_coord")
        if mask is None or coord is None:
            raise ValueError("数据缺少 image_mask / image_coord，无法判断视觉有效性")
        if patch_size is None and height is None and width is None:
            patch = data.get("patch_size", data.get("patch"))
            grid = data.get("feature_hw")
            image = data.get("image")
            if patch is not None and grid is None and image is not None \
                    and hasattr(image, "shape") and len(image.shape) in (4, 5):
                patch = int(patch)
                if patch > 0 and int(image.shape[-2]) % patch == 0 and int(image.shape[-1]) % patch == 0:
                    grid = (int(image.shape[-2]) // patch, int(image.shape[-1]) // patch)
            if grid is not None and patch is not None:
                height, width, patch_size = int(grid[0]), int(grid[1]), int(patch)
        views = view_validity(mask, coord, patch_size, height, width)
        return views.any(-1)
    coord = data
    if image_mask is None or features is None or patch_size is None:
        raise TypeError("point_validity 非字典形态需要 (image_coord, image_mask, features, patch_size)")
    if not torch.is_tensor(features) or features.dim() != 5:
        raise ValueError(f"视觉特征必须是 5 维 (B,V,C,H,W)，实际 "
                         f"{tuple(features.shape) if torch.is_tensor(features) else type(features).__name__}")
    return view_validity(image_mask, coord, patch_size,
                         int(features.shape[-2]), int(features.shape[-1])).any(-1)


def resolve_patch_size(encoder, explicit=None):
    """视觉块大小：显式值优先，其次编码器自报 ``patch_size``；两者冲突直接报错。

    都没有时返回 ``None``（由调用方决定是否必须报错）；不猜分辨率。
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
        return None
    resolved = candidates[0][1]
    if resolved <= 0:
        raise RuntimeError(f"视觉块大小非法：{resolved}")
    for source, value in candidates[1:]:
        if value != resolved:
            raise RuntimeError(f"视觉块大小不一致：{candidates[0][0]}={resolved} 与 {source}={value}")
    return resolved


def protocol_patch_size(protocol):
    """从协议 JSON 解析视觉块大小（DINOv2 模型名 ``...patch14...`` 或 image.patch_size）。"""
    body = protocol.get("protocol", protocol) if isinstance(protocol, dict) else protocol
    if isinstance(body, dict):
        name = (body.get("dino") or {}).get("name", "") if isinstance(body.get("dino"), dict) else ""
        match = re.search(r"patch[_]?(\d+)", str(name))
        if match:
            return int(match.group(1))
        for container in (body, protocol):
            if isinstance(container, dict):
                image = container.get("image")
                if isinstance(image, dict) and image.get("patch_size") is not None:
                    return int(image["patch_size"])
    raise ValueError("无法从协议解析视觉 patch_size：请提供 dino.name（含 patchN）或 image.patch_size")


# ------------------------------------------------------------------ 池化归约
def cluster_observed(inverse, valid, size):
    """簇级有效标记：该簇至少有一个有效子点。"""
    observed = torch.zeros(size, dtype=torch.int32, device=valid.device)
    observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    return observed.bool()


def masked_visual_max(features, inverse, valid, observed):
    """只在有效观测上做 max 归约；完全没有观测的簇置零（与 F0 语义一致）。

    空集合严格置零；有效观测里若含非有限值直接报错（不把 NaN 悄悄替换掉掩盖故障）。
    """
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((observed.shape[0], features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    pooled = pooled.masked_fill(~observed[:, None], 0)
    if not bool(torch.isfinite(pooled).all()):
        raise RuntimeError("掩码最大池化产生了非有限值（检查有效行输入；空集合应已置零）")
    return pooled


# ------------------------------------------------------------------ 统计
def _tensor_summary(values):
    """张量的全局均值与方差（float32；判 BN 统计是否被污染用）。

    空张量（例如整批没有有效行/空投影，support=0）没有可报告的统计量：均值/方差返回
    ``None``（JSON null、CSV 空），**绝不返回 NaN**。非空但含非有限值直接报错，不用
    ``nan_to_num`` 掩盖上游污染。
    """
    flat = values.detach().float()
    if flat.numel() == 0:
        return {"mean": None, "var": None}
    mean = flat.mean()
    variance = flat.var(unbiased=False)
    if not bool(torch.isfinite(mean)) or not bool(torch.isfinite(variance)):
        raise RuntimeError("投影统计遇到非有限值（空张量应走 support=0/nulls，不在此替换）")
    return {"mean": float(mean), "var": float(variance)}


class LevelStats:
    """逐层统计收集器：每次前向累积，``snapshot()`` 取均值并清空。

    ``enabled=False`` 时所有 observe 都是空操作（验证期用它，不把验证统计混进训练）。
    显式 ``None``（如空投影的 ``proj_in_mean/var``）记为 null：若整个快照周期都没有数值
    观测，``snapshot()`` 保留键并给 ``None``（JSON null / CSV 空），不写 NaN；若有数值观测，
    只对数值求均值。
    """

    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self.clear()

    def clear(self):
        self._sum = {}
        self._count = {}
        self._null = {}
        self._batch_sum = 0.0
        self._batch_count = 0

    # ---- 写入
    def observe_batch(self, valid):
        if not self.enabled:
            return
        self._batch_sum += float(valid.detach().float().mean())
        self._batch_count += 1

    def observe(self, role, level, **values):
        if not self.enabled:
            return
        for key, value in values.items():
            name = f"{role}{int(level)}_{key}"
            if value is None:
                self._null[name] = self._null.get(name, 0) + 1
                continue
            self._sum[name] = self._sum.get(name, 0.0) + float(value)
            self._count[name] = self._count.get(name, 0) + 1

    # ---- 读取
    def snapshot(self, reset=True):
        """返回 {字段: 均值}；无数值观测但观测到 null 的字段保留为 None。

        没有任何观测（既无数值也无 null）的字段不出现（CSV 写空）。
        """
        values = {name: self._sum[name] / count for name, count in self._count.items() if count}
        for name in self._null:
            if name not in values:
                values[name] = None
        if self._batch_count:
            values["vis_valid_ratio"] = self._batch_sum / self._batch_count
        if reset:
            self.clear()
        return values

    @property
    def empty(self):
        return not self._sum and not self._null and not self._batch_count


def merge_snapshot(accumulator, snapshot):
    """把一次快照并入 ``{"sum","count","null"}`` 累加器（按快照次数等权；None 只计 null 次数）。"""
    sums, counts = accumulator.setdefault("sum", {}), accumulator.setdefault("count", {})
    nulls = accumulator.setdefault("null", {})
    for key, value in snapshot.items():
        if value is None:
            nulls[key] = nulls.get(key, 0) + 1
            continue
        sums[key] = sums.get(key, 0.0) + float(value)
        counts[key] = counts.get(key, 0) + 1
    return accumulator


def merged_mean(accumulator):
    """累加器的按快照次数均值；无数值观测但观测到 null 的字段返回 None（JSON null）。"""
    sums, counts = accumulator.get("sum", {}), accumulator.get("count", {})
    nulls = accumulator.get("null", {})
    values = {key: sums[key] / counts[key] for key in sums if counts.get(key)}
    for key in nulls:
        if key not in values:
            values[key] = None
    return values


def level_stat_columns(levels=STAGES):
    """epochs.csv / summary.json 里逐层统计的列名（固定顺序）。"""
    columns = list(BATCH_FIELDS)
    columns += [f"enc{index}_{field}" for index in range(levels) for field in ENCODER_FIELDS]
    columns += [f"dec{index}_{field}" for index in range(levels) for field in DECODER_FIELDS]
    return tuple(columns)


# ------------------------------------------------------------------ 池化前向
def _record_pooling(layer, valid, inverse, observed):
    """池化侧统计：有效占比、污染簇（部分子点无效）、空洞簇（全部子点无效）。"""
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
                  empty_ratio=float((~observed).detach().float().mean()),
                  clusters=clusters, rows=int(valid.numel()))


def original_pool_forward(self, point):
    """``original`` 的池化：原样走上游 forward（无效点占位向量照旧参与归约），只补算掩码。"""
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    result = self.lab_original_forward(point)
    if "pooling_inverse" not in result:
        raise RuntimeError("上游池化结果缺少 pooling_inverse，无法计算逐层有效掩码")
    inverse = result["pooling_inverse"].long()
    observed = cluster_observed(inverse, valid, len(result.feat))
    _record_pooling(self, valid, inverse, observed)
    result["lab_image_valid"] = observed
    return result


def masked_pool_forward(self, point):
    """``masked_max`` 的池化：图像特征不把无效点的占位值带到簇上，空集合置零。"""
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    point.pop("image_feat")                     # 原生池化不再参与视觉归约
    try:
        result = self.lab_original_forward(point)
    finally:
        point.image_feat = saved                # 解码器保留的 skip parent 是同一对象
    # 上游递归复制 mapping 时，解码器那份也要还原
    if "pooling_parent" in result:
        result["pooling_parent"]["image_feat"] = saved
    if "pooling_inverse" not in result:
        raise RuntimeError("上游池化结果缺少 pooling_inverse，无法计算逐层有效掩码")
    inverse = result["pooling_inverse"].long()
    observed = cluster_observed(inverse, valid, len(result.feat))
    _record_pooling(self, valid, inverse, observed)
    result["lab_image_valid"] = observed
    result.image_feat = masked_visual_max(saved, inverse, valid, observed)
    return result


# ------------------------------------------------------------------ 注入前向
def _record_injection(layer, proj_input, applied, valid, pre_mask=None):
    """注入侧统计：行数、有效占比、无效残差范数、投影层输入均值/方差。

    ``proj_input`` 是真正送进 proj_image_feat 的行；``applied`` 是最终加回去的残差
    （无效行在掩码/隔离组按构造为 0）；``pre_mask`` 是置零之前的投影结果（只有全行投影有）。
    """
    stats = getattr(layer, "lab_stats", None)
    if stats is None or not stats.enabled:
        return
    values = {"rows": int(applied.shape[0]), "proj_rows": int(proj_input.shape[0])}
    summary = _tensor_summary(proj_input)
    values["proj_in_mean"], values["proj_in_var"] = summary["mean"], summary["var"]
    if valid is not None and valid.numel() == applied.shape[0]:
        if applied.shape[0]:
            values["valid_ratio"] = float(valid.detach().float().mean())
            invalid = ~valid
            if bool(invalid.any()):
                invalid_residual = applied[invalid].detach().float()
                if not bool(torch.isfinite(invalid_residual).all()):
                    raise RuntimeError("无效行残差出现非有限值")
                values["invalid_res_norm"] = float(invalid_residual.norm(dim=1).mean())
                if pre_mask is not None:
                    values["invalid_proj_norm"] = float(
                        pre_mask[invalid].detach().float().norm(dim=1).mean())
        else:
            values["valid_ratio"] = None
    stats.observe("dec", layer.lab_level, **values)


def _projection_layers(module):
    return list(module) if isinstance(module, nn.Sequential) else [module]


def _project_rows(layer, rows):
    """只有有效行的投影；单行且训练态时用 running stats 前向且不更新（F0 写法）。"""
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


def original_unpool_forward(self, point):
    """``original`` 的注入：全部行进入 proj_image_feat，残差加到所有点（上游语义）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    feature = parent["image_feat"]
    valid = parent["lab_image_valid"] if "lab_image_valid" in parent else None
    image = self.proj_image_feat(feature)
    _record_injection(self, feature, image, valid, pre_mask=image)
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def masked_unpool_forward(self, point):
    """``masked_max`` 的注入：全行投影后再按有效掩码置零（无效行仍进 BN 统计与梯度）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    feature = parent["image_feat"]
    valid = parent["lab_image_valid"] if "lab_image_valid" in parent else None
    projected = self.proj_image_feat(feature)
    image = projected
    if valid is not None:
        image = projected.masked_fill(~valid[:, None], 0)
    _record_injection(self, feature, image, valid, pre_mask=projected)
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def _keepalive(layer):
    """把未接数据的投影参数留在计算图里（输出严格 0），避免 DDP 判成未使用参数。

    整空分支（某层没有任何有效行）时投影层的参数不会出现在前向图里；训练态加一个
    ``param * 0`` 的零项连图。数值严格不变（加 0），不改变 BN，也不靠跳过 batch 或
    ``find_unused_parameters`` 掩盖空支持。
    """
    if not layer.training:
        return None
    total = None
    for parameter in layer.proj_image_feat.parameters():
        term = parameter.reshape(-1)[:1].sum() * 0
        total = term if total is None else total + term
    return total


def valid_rows_unpool_forward(self, point):
    """``valid_rows`` 的注入：只有有效点进入投影层，无效点残差恒为 0。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    selection = parent.image_feat[valid]
    residual = torch.zeros_like(base)
    if selection.shape[0]:
        residual[valid] = _project_rows(self, selection).to(residual.dtype)
    else:
        keepalive = _keepalive(self)
        if keepalive is not None:
            residual = residual + keepalive.to(residual.dtype)
    _record_injection(self, selection, residual, valid)
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


INJECTION_FORWARD = {"all_rows": original_unpool_forward,
                     "all_rows_masked": masked_unpool_forward,
                     "valid_rows": valid_rows_unpool_forward}


# ------------------------------------------------------------------ 装配
def install_forward(model, stats=None, *, patch_size=None):
    """把 V3 逐视角合法性与逐点有效性写进模型输入（不改上游前向，只多 ``lab_image_valid``）。

    DITR 的 ``Point`` 由 data 字典构造，因此放进 data 的键会随上游序列化一起置换，标签顺序
    始终一致。``image_mask`` 被评测条件改过（only_front/none）时合法性自动跟随。

    V3 修正（协议 03 §3）：
    - ``views = mask & finite & 图内``（逐视角）；``lab_image_valid = views.any(-1)``；
    - **把合法视角真正传给上游赋值函数**：返回给上游的 ``image_mask`` 换成 ``views``，
      并把非法/关闭视角的坐标（可能是 NaN/inf/越界）在索引前替换为安全值 0，同时保持
      mask 为假；合法视角坐标原样保留。旧版只改 ``lab_image_valid`` 而把原始 ``image_mask``
      交给 ``assign_image_feat``，越界/NaN 仍可能被索引。
    - 图内检查需要 ``image`` 的像素尺寸与 ``patch_size``（显式传入或编码器自报）。旧自检的
      最小替身没有 ``image`` 键时退化为 ``mask & finite``（不猜尺寸）；有 ``image`` 但无法
      确定 patch 时直接报错，不静默跳过边界检查。
    """
    if getattr(model, "lab_validity_installed", False):
        raise RuntimeError("install_forward 已装配过，拒绝重复包装")
    original = model.forward
    resolved = {"patch_size": None if patch_size is None else int(patch_size)}

    def forward(self, data):
        values = dict(data)
        mask, coord = values.get("image_mask"), values.get("image_coord")
        if mask is None or coord is None:
            raise ValueError("数据缺少 image_mask / image_coord，无法判断视觉有效性")
        image = values.get("image")
        grid = None
        if image is not None:
            if resolved["patch_size"] is None:
                encoder = getattr(getattr(self, "backbone", None), "img_enc", None)
                resolved["patch_size"] = resolve_patch_size(encoder)
            if resolved["patch_size"] is None:
                raise RuntimeError("数据含 image 但无法确定视觉 patch_size；"
                                   "请在 install/install_forward 显式传 patch_size")
            if not hasattr(image, "shape") or len(image.shape) not in (4, 5):
                raise ValueError(f"image 必须为 5 维 (B,V,C,H,W) 或 4 维 (B*V,C,H,W)，"
                                 f"实际 {tuple(image.shape) if hasattr(image, 'shape') else type(image).__name__}")
            patch = resolved["patch_size"]
            height_px, width_px = int(image.shape[-2]), int(image.shape[-1])
            if height_px % patch or width_px % patch:
                raise RuntimeError(f"图像尺寸 {tuple(image.shape[-2:])} 不能被 patch_size {patch} 整除")
            grid = (patch, height_px // patch, width_px // patch)
        if grid is None:
            views = view_validity(mask, coord)
        else:
            views = view_validity(mask, coord, grid[0], grid[1], grid[2])
        valid = views.any(-1)
        # 无效视角坐标安全化（保持 mask=False）；合法视角坐标不动。
        coord_tensor = coord if isinstance(coord, torch.Tensor) else torch.as_tensor(coord)
        safe = torch.where(views.to(coord_tensor.device)[..., None] & torch.isfinite(coord_tensor),
                           coord_tensor, torch.zeros_like(coord_tensor))
        values["image_coord"] = safe
        values["image_mask"] = views
        values["lab_image_valid"] = valid
        if stats is not None:
            stats.observe_batch(valid)
        return original(values)

    model.forward = MethodType(forward, model)
    model.lab_validity_installed = True


def install(model, image_module, treatment, stats=None, *, patch_size=None):
    """把一个组别装到真实 DITR 骨干上：4 级池化 / 4 级反池化必须全部替换，不符即报错。"""
    if treatment not in TREATMENTS:
        raise ValueError(f"未知组别：{treatment}（可选 {TREATMENTS}）")
    if getattr(model, "lab_treatment", None) is not None:
        raise RuntimeError(f"模型已装配组别 {model.lab_treatment}，拒绝重复装配")
    stats = stats if stats is not None else LevelStats(enabled=False)
    pools, unpools = [], []
    for layer in model.backbone.modules():
        if isinstance(layer, image_module.SerializedPooling):
            pools.append(layer)
        elif isinstance(layer, image_module.SerializedUnpooling):
            unpools.append(layer)
    if len(pools) != STAGES or len(unpools) != STAGES:
        raise ValueError(f"期望 {STAGES} 级池化 / {STAGES} 级反池化，"
                         f"实际 {len(pools)}/{len(unpools)}（骨架不是 DITR image 版？）")

    masked = MASKED_POOLING[treatment]
    injection = INJECTION[treatment]
    for index, layer in enumerate(pools):
        if not hasattr(layer, "reduce"):
            raise ValueError(f"第 {index} 级池化缺少 reduce 属性，无法确认归约方式")
        if masked and layer.reduce != "max":
            raise ValueError(f"掩码最大池化要求上游 reduce='max'，第 {index} 级是 {layer.reduce!r}"
                             "（否则改动的不只是掩码，是归约方式本身）")
        layer.lab_original_forward = layer.forward
        layer.lab_level = index
        layer.lab_stats = stats
        layer.forward = MethodType(masked_pool_forward if masked else original_pool_forward, layer)
    forward = INJECTION_FORWARD[injection]
    for index, layer in enumerate(unpools):
        layer.lab_original_forward = layer.forward
        layer.lab_level = index
        layer.lab_stats = stats
        layer.forward = MethodType(forward, layer)
    install_forward(model, stats, patch_size=patch_size)
    model.lab_treatment = treatment
    return {"treatment": treatment, "label": None,
            "pooling": "masked_max" if masked else "original", "injection": injection,
            "pools": len(pools), "unpools": len(unpools),
            "level_stats_enabled": bool(stats.enabled),
            "validity": "per-view legal: image_mask & finite & 0<=coord/patch<特征图（合法视角传给赋值函数）",
            "patch_size": None if patch_size is None else int(patch_size)}
