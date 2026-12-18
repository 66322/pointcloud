"""F0′（无效视觉特征隔离，50 轮 DITR D0 协议）——五个组别的池化与注入实现。

研究问题（docs/EXPERIMENT_PROPOSALS.md §6.1）
--------------------------------------------
DITR 把六路相机的 DINOv2-L 特征按投影赋到点上，再在解码器跳连处逐层注入。一个点在某相机里
不可见（落在图像外、被遮挡、无掩码）时它拿的是占位（missing）向量。历史 F0（6 轮）**同时**
改了两处：池化侧改成有效掩码最大池化、注入侧改成只有有效行进入投影。因此 6 轮 +0.506
（六路；docs/RESEARCH_PLAN.md §23.4）不能归给任何一处，且当轮训练损失末差只有约 0.002，
不能用训练损失判断归一化路径的作用。本次按 §6.1 把两处拆成 2×2，四个主组各自在同一条 50 轮
D0 协议下从头训练、互不共享权重，直接对照同协议的 D0。

五个组别（四个严格 2×2 主组 + 一个历史组）
--------
==========================  ==========================  ==========================================
组别                        池化（赋值侧）              注入（解码器投影侧）
==========================  ==========================  ==========================================
``original``                上游原赋值                  全部行投影（无效点也投影、也加残差）
``masked_max``              有效掩码最大池化            全部行投影后按有效掩码置零
``valid_rows``              上游原赋值                  只有有效行进入 proj_image_feat
``masked_max_valid_rows``   有效掩码最大池化            只有有效行进入 proj_image_feat
``masked_max_all_rows``     有效掩码最大池化            全部行投影并加回（严格 2×2 池化主效应）
==========================  ==========================  ==========================================

"赋值" 只指**池化时图像特征的归约方式**。五个组别的逐点图像赋值（``image_mask`` + 上游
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

import torch
from torch import nn
from torch.nn import functional as F

STAGES = 4
TREATMENTS = ("original", "masked_max", "valid_rows", "masked_max_valid_rows",
              "masked_max_all_rows")

#: 每个组别在两条轴上的取值（见模块说明的表）
MASKED_POOLING = {"original": False, "masked_max": True,
                  "valid_rows": False, "masked_max_valid_rows": True,
                  "masked_max_all_rows": True}
INJECTION = {"original": "all_rows", "masked_max": "all_rows_masked",
             "valid_rows": "valid_rows", "masked_max_valid_rows": "valid_rows"}
INJECTION["masked_max_all_rows"] = "all_rows"

#: 逐层统计字段（epochs.csv / summary.json 的列名由这里派生）
ENCODER_FIELDS = ("valid_ratio", "contaminated_ratio", "empty_ratio")
DECODER_FIELDS = ("rows", "proj_rows", "valid_ratio", "invalid_res_norm",
                  "invalid_proj_norm", "proj_in_mean", "proj_in_var")
BATCH_FIELDS = ("vis_valid_ratio",)

_BATCH_NORMS = (nn.BatchNorm1d, nn.SyncBatchNorm)


# ------------------------------------------------------------------ 有效性
def _patch_size_from_model(model):
    """Extract the frozen image encoder patch size from the DITR contract."""
    backbone = getattr(model, "backbone", None)
    image_encoder = getattr(backbone, "img_enc", None)
    candidates = [model, backbone, image_encoder, getattr(image_encoder, "vit", None),
                  getattr(getattr(image_encoder, "vit", None), "patch_embed", None)]
    for candidate in candidates:
        for name in ("patch_size", "patch", "patch_size_px"):
            value = getattr(candidate, name, None)
            if isinstance(value, (tuple, list)):
                value = value[0] if len(set(value)) == 1 else None
            if value is not None:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    return value
    return None


def point_validity(data, *, patch_size=None, strict=False):
    """逐点视觉有效性，含输入图像/patch 特征图边界检查。

    ``image_coord`` 是输入图像像素坐标；当原始 batch 携带 ``image`` 且能解析 patch
    尺寸时，坐标会同时被检查为 ``0 <= coord/patch < feature_map_size``。旧的 CPU
    smoke 数据没有图像张量，因此默认允许退化到有限坐标检查；真实安装路径传
    ``strict=True``，缺少边界所需元数据直接报错，避免把 ``grid_sample`` 的 border
    padding 当成有效视觉证据。
    """
    mask, coord = data.get("image_mask"), data.get("image_coord")
    if mask is None or coord is None:
        raise ValueError("数据缺少 image_mask / image_coord，无法判断视觉有效性")
    if mask.dim() != 2 or coord.dim() != 3 or tuple(mask.shape[:2]) != tuple(coord.shape[:2]):
        raise ValueError(f"image_mask{tuple(mask.shape)} 与 image_coord{tuple(coord.shape)} "
                         "形状不匹配，无法判断视觉有效性")
    finite = torch.isfinite(coord).all(-1)
    valid = mask.bool() & finite
    image = data.get("image")
    if image is None or patch_size is None:
        if strict:
            raise ValueError("严格视觉有效性需要 data['image'] 与可解析的 patch_size")
        return valid.any(-1)
    if image.dim() < 2:
        raise ValueError(f"data['image'] 维度异常：{tuple(image.shape)}")
    height, width = (int(image.shape[-2]), int(image.shape[-1]))
    patch = int(patch_size)
    if patch <= 0 or height % patch or width % patch:
        raise ValueError(f"图像尺寸 {(height, width)} 不能与 patch={patch} 对齐")
    feature_height, feature_width = height // patch, width // patch
    feature_xy = coord / float(patch)
    valid &= (feature_xy[..., 0] >= 0) & (feature_xy[..., 0] < feature_width)
    valid &= (feature_xy[..., 1] >= 0) & (feature_xy[..., 1] < feature_height)
    return valid.any(-1)


# ------------------------------------------------------------------ 池化归约
def cluster_observed(inverse, valid, size):
    """簇级有效标记：该簇至少有一个有效子点。"""
    observed = torch.zeros(size, dtype=torch.int32, device=valid.device)
    observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    return observed.bool()


def masked_visual_max(features, inverse, valid, observed):
    """只在有效观测上做 max 归约；完全没有观测的簇置零（与 F0 语义一致）。"""
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((observed.shape[0], features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled.masked_fill(~observed[:, None], 0)


# ------------------------------------------------------------------ 统计
def _tensor_summary(values):
    """张量的全局均值与方差（float32；判 BN 统计是否被污染用）。"""
    flat = values.detach().float()
    return {"mean": float(flat.mean()), "var": float(flat.var(unbiased=False))}


class LevelStats:
    """逐层统计收集器：每次前向累积，``snapshot()`` 取均值并清空。

    ``enabled=False`` 时所有 observe 都是空操作（验证期用它，不把验证统计混进训练）。
    """

    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self.clear()

    def clear(self):
        self._sum = {}
        self._count = {}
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
            if value is None:
                continue
            name = f"{role}{int(level)}_{key}"
            self._sum[name] = self._sum.get(name, 0.0) + float(value)
            self._count[name] = self._count.get(name, 0) + 1

    # ---- 读取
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
        values["valid_ratio"] = float(valid.detach().float().mean())
        invalid = ~valid
        if bool(invalid.any()):
            values["invalid_res_norm"] = float(
                applied[invalid].detach().float().norm(dim=1).mean())
            if pre_mask is not None:
                values["invalid_proj_norm"] = float(
                    pre_mask[invalid].detach().float().norm(dim=1).mean())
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
    """``original`` 直接走上游 forward，避免重写 DITR 的解码语义。

    统计只从调用前后的真实残差反推，不再次调用 ``proj_image_feat``，因此不会改变
    BatchNorm running statistics 或梯度路径。
    """
    parent = point.get("pooling_parent")
    inverse = point.get("pooling_inverse")
    if parent is None or inverse is None:
        raise RuntimeError("上游反池化缺少 pooling_parent / pooling_inverse")
    feature = parent.get("image_feat")
    valid = parent.get("lab_image_valid") if "lab_image_valid" in parent else None
    captured = {}

    def capture_point(_, __, output):
        captured["point"] = output

    def capture_parent(_, __, output):
        captured["parent"] = output

    # Capture the actual projected tensors from this one upstream call.  A
    # second projection would update BatchNorm statistics and create a
    # different gradient path, so the audit must not recompute them.
    point_hook = self.proj.register_forward_hook(capture_point)
    parent_hook = self.proj_skip.register_forward_hook(capture_parent)
    try:
        result = self.lab_original_forward(point)
    finally:
        point_hook.remove()
        parent_hook.remove()
    if "point" not in captured or "parent" not in captured:
        raise RuntimeError("上游反池化未返回可记录的 proj/proj_skip 输出")
    projected_point = captured["point"].feat
    projected_parent = captured["parent"].feat
    residual = result.feat.detach() - projected_parent.detach() - projected_point.detach()[inverse.long()]
    if feature is not None:
        _record_injection(self, feature, residual, valid, pre_mask=residual)
    return result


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
    _record_injection(self, selection, residual, valid)
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


INJECTION_FORWARD = {"all_rows": original_unpool_forward,
                     "all_rows_masked": masked_unpool_forward,
                     "valid_rows": valid_rows_unpool_forward}


# ------------------------------------------------------------------ 装配
def install_forward(model, stats=None, *, patch_size=None, strict=False):
    """把逐点有效性写进模型输入（不改上游前向，只多一个 ``lab_image_valid`` 键）。

    DITR 的 ``Point`` 由 data 字典构造，因此放进 data 的键会随上游序列化一起置换，标签顺序
    始终一致。``image_mask`` 被评测条件改过（only_front/none）时有效性自动跟随，不需要另写分支。
    """
    if getattr(model, "lab_validity_installed", False):
        raise RuntimeError("install_forward 已装配过，拒绝重复包装")
    original = model.forward

    def forward(self, data):
        values = dict(data)
        valid = point_validity(values, patch_size=patch_size, strict=strict)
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
    resolved_patch = patch_size or _patch_size_from_model(model)
    if resolved_patch is None:
        raise ValueError("无法从真实 DITR 图像编码器解析 patch_size；请显式传入 patch_size")
    install_forward(model, stats, patch_size=resolved_patch, strict=True)
    model.lab_treatment = treatment
    return {"treatment": treatment, "label": None, "patch_size": resolved_patch,
            "pooling": "masked_max" if masked else "original", "injection": injection,
            "pools": len(pools), "unpools": len(unpools),
            "level_stats_enabled": bool(stats.enabled)}
