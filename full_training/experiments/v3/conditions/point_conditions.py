"""V3 点侧条件模块（F05a-Z/G、P10c、C0、D2、F07a、B3）—— 默认全关、纯 torch、CPU 可测。

设计边界
========
* 本文件只实现**点侧/训练侧的最小可组合算子**，不修改任何上游模型，也不加载真实数据或
  DINO 权重。真实骨干接线（DITR 四层解码、PTv3 两级反池化、视觉编码器、优化器参数组）
  由 V3 接线层完成；每个入口的张量契约写在对应类/函数的 docstring 里。
* 每个带开关的类都有 ``enabled=False`` 默认值；``PointConditions`` 容器只注册已启用的
  子模块，因此默认配置不新增任何参数。接线层应把启用的模块挂到 ``nn.Module`` 上
  （或使用容器），再用 ``model.parameters()`` 构造优化器即可枚举全部新增参数。
* 所有“末层零初始化”的模块满足：启用但未训练时残差恒为 0，启用前后基座输出逐位相同。
* 推理入口不读取任何真值；监督量只出现在显式带 ``labels`` 的损失函数里。

方法卡对应与接线接口
====================
F05a-Z  深度间隙拒绝（仅显式启用）
    ``DepthGapFilter(enabled=False)`` 或 ``depth_gap_decision(legal, depth, gap, supported,
    enabled=False)``。tau = 0.30 + 0.01*z（米）。有深度支持且 gap>tau 的视角被拒绝；
    缺深度支持的视角**保留**并单列为 ``unknown_views``。返回的 ``write_views`` 必须同时
    用于：相机选择 ``select_last_view(decision.write_views)``、特征赋值（把 ``write_views``
    作为 ``image_mask`` 传给 ``assign_image_feat``）、父格归约/门/原点回退
    （``resolve_origin_fallback``）。关闭时 ``write_views is legal`` 的等值布尔矩阵。
    缺省仅拒绝不丢点（diagnostic）；本模块只在 enabled=True 时把拒绝写入 write_views。

F05a-G  仅断开点特征到四级 ``point_proj`` 的梯度
    ``cut_point_level_gradients(level_feats, enabled=False)`` +
    ``point_level_projections(point_proj, level_feats, gradient_cut=False)``。
    前向数值不变；开启后进入 ``point_proj`` 的每层点特征是 ``detach()`` 版本，
    ``seg_head(z)`` 的直通路径、修正头自身与四个投影层仍正常反传和更新。

P10c    父子恢复（20→10、10→5 两级）
    ``ParentChildRecovery(child_channels, out_channels, grid_width=..., state_channels=...,
    hidden=32, enabled=False)``。每个子点输出门控残差 ``sigmoid(gate(state)) * detail``；
    ``detail`` 末投影零初始化；同（原帧, 父格）只有一个子点时残差强制为 0。
    输入含 C+5 维：子特征差、相对质心坐标/格宽、量程差/格宽、log(1+子数)。
    先跑完宿主原上采样（多层 H 先按原逻辑融合），再把每个子点当前的解码状态 ``state``
    （例如 ``b`` 或 ``b+v``）按子点行传入；返回残差由调用方 ``base + residual.to(base.dtype)``
    并更新稀疏特征（``sparse_conv_feat.replace_feature``），见 ``apply_parent_child``。

C0      原点恢复
    ``OriginRecovery(rep_channels=64, classes=16, hidden=32, grid=0.05, mode='geom',
    enabled=False)``：代表特征 + 质心偏移 xyz（除以 5 cm）+ 强度差（原点减格内均值），
    32 维隐层到 16 类残差，末层零初始化。``mode='zero'`` 为同头同损失、附加四通道置零的
    首个匹配对照。``recover`` 只需推理字段，不读真值；训练用
    ``origin_recovery_loss(base_loss, origin_logits, origin_labels, rep_index, weight=0.5)``，
    原点 CE 先格内平均、再对已标注格平均，总损失 = 原损失 + 0.5 * 原点 CE。没有真实原点
    回填（origin_coord / origin_strength / inverse）时不要启用，不要把更早采样点冒充原点。

D2      可靠性 × 需求双门
    ``ReliabilityDemandGate(hidden=16, enabled=False)``：两路 4→16→1、sigmoid，末层零初始化
    （初值 r=n=0.5）。有深度支持时 ``g = min(1, 2rn)``；无深度支持时逐点回退到原门
    ``base_gate``，并单列覆盖/截断统计。输入由 ``reliability_features`` 与
    ``demand_features`` 组装；后者对点 logits 停止梯度。

F07a    Mix3D 前的按帧相机掉线
    ``CameraDropoutPolicy(enabled=False, seed=..., views=6)`` /
    ``sample_camera_keep(seed, epoch, frame_keys, views=6)``：每个原帧用
    （种子, 轮次, 帧键）派生独立随机流，k~U{0..6}，无放回选 k 路，结果与批内其他帧、
    批顺序和全局 RNG 无关。训练时 ``keep = sampled & allowed_views``；推理
    （``training=False``）不随机掉线，只保留 ``allowed_views``（默认六路全开），同一
    ``apply_point_keep/apply_frame_keep`` 在两条路径统一过滤所有相机相关张量。永久前视
    对照传 ``allowed_views=[1,0,0,0,0,0]``，前视保留概率为 1/2。空批（全 k=0）合法。

B3      冻结视觉教师的邻点分布蒸馏
    ``NeighborDistributionDistillation(student_channels, projection_dim=64, temperature=0.1,
    weight=0.1, enabled=False)``：10 cm 编码点特征经线性投影到 64 维；每个可靠可见锚点
    在同帧同相机 2 m 内取至多 8 个不同格邻点（至少 2 个，排除自己，见
    ``build_neighbor_graph``）。教师（冻结视觉特征，loss 内部 detach）与学生各自的余弦
    相似度以固定温度 0.1 softmax 成邻点分布，逐锚点 KL(教师‖学生)，按原视觉块先组内平均
    再对块平均，乘权重 0.1。无支持返回**连图零**（投影参数仍得到零梯度）；推理/无教师
    训练路径返回连图零，不调用教师；原融合视觉不受影响。

容器
----
``PointConditions(config, parent_child=..., origin=..., dual_gate=..., distillation=...)``
是可选的 ``nn.Module`` 组合器，按配置只构造已启用子模块；也可直接单独实例化上面的类。
配置 ``PointConditionsConfig.from_names(["F05a-Z", "P10c", ...])`` 支持方法卡名称。
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    # config / container
    "PointConditionsConfig", "PointConditions", "CONDITION_FLAGS",
    # F05a-Z
    "DEPTH_GAP_INTERCEPT_M", "DEPTH_GAP_SLOPE", "DepthGapDecision", "DepthGapFilter",
    "depth_gap_decision", "select_last_view", "OriginFallbackDecision",
    "resolve_origin_fallback",
    # F05a-G
    "cut_point_level_gradients", "point_level_projections",
    # P10c
    "P10C_HIDDEN", "P10C_EXTRA", "P10C_LEVELS", "ParentChildRecovery",
    "parent_child_geometry_inputs", "apply_parent_child", "parent_child_group_diagnostics",
    # C0
    "C0_HIDDEN", "C0_WEIGHT", "ORIGIN_GRID_M", "ORIGIN_MODES", "OriginRecovery",
    "origin_extra_channels", "origin_cell_ce", "origin_recovery_loss",
    # D2
    "D2_HIDDEN", "reliability_features", "demand_features", "ReliabilityDemandGate",
    # F07a
    "VIEWS", "CameraDropoutPolicy", "sample_camera_keep", "frame_ids_from_offsets",
    "apply_frame_keep", "apply_point_keep", "camera_keep_statistics",
    # B3
    "NeighborGraph", "build_neighbor_graph", "NeighborDistributionDistillation",
]

VIEWS = 6
LEVELS_CM = (40, 20, 10, 5)
CONDITION_FLAGS = ("f05a_z", "f05a_g", "p10c", "c0", "d2", "f07a", "b3")


# ====================================================================== 配置
@dataclass
class PointConditionsConfig:
    """七个点侧/训练侧条件的总开关，**全部默认 False**。

    方法卡编号到字段：F05a-Z→``f05a_z``，F05a-G→``f05a_g``，P10c→``p10c``，
    C0→``c0``，D2→``d2``，F07a→``f07a``，B3→``b3``。
    """

    f05a_z: bool = False
    f05a_g: bool = False
    p10c: bool = False
    c0: bool = False
    d2: bool = False
    f07a: bool = False
    b3: bool = False

    def __post_init__(self) -> None:
        for name in CONDITION_FLAGS:
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise TypeError(f"条件开关 {name} 必须是 bool，实际 {type(value).__name__}: {value!r}")

    @property
    def enabled_names(self) -> list[str]:
        return [name for name in CONDITION_FLAGS if getattr(self, name)]

    @classmethod
    def from_mapping(cls, mapping: Optional[Mapping[str, Any]] = None) -> "PointConditionsConfig":
        """从配置字典读取开关；只认识七个条件字段，其他键忽略（允许传整份配置）。

        兼容 ``"F05a-Z"``、``"f05a-z"``、``"f05a_z"``、``"F05a Z"`` 这类写法，归一化后
        只接受 ``CONDITION_FLAGS`` 里的字段；若提供了 ``conditions`` 子字典则优先读它。
        """
        if mapping is None:
            return cls()
        if isinstance(mapping, PointConditionsConfig):
            return cls(**{name: bool(getattr(mapping, name)) for name in CONDITION_FLAGS})
        if not isinstance(mapping, Mapping):
            raise TypeError("from_mapping 需要 Mapping 或 PointConditionsConfig")
        source = mapping.get("conditions", mapping)
        if not isinstance(source, Mapping):
            raise TypeError("conditions 必须是 Mapping")
        flags: dict[str, bool] = {}
        for raw_key, value in source.items():
            key = str(raw_key).strip().lower().replace("-", "_").replace(" ", "_")
            if key in CONDITION_FLAGS:
                flags[key] = bool(value)
        return cls(**flags)

    @classmethod
    def from_names(cls, names: Iterable[str]) -> "PointConditionsConfig":
        """按方法卡名称构造；未知名直接报错，避免拼写错误静默变成“全关”。"""
        alias = {
            "f05a_z": "f05a_z", "f05az": "f05a_z", "z": "f05a_z",
            "f05a_g": "f05a_g", "f05ag": "f05a_g",
            "p10c": "p10c", "c0": "c0", "d2": "d2", "f07a": "f07a", "b3": "b3",
        }
        flags: dict[str, bool] = {}
        for raw in names:
            key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
            if key not in alias:
                raise ValueError(f"未知点侧条件 {raw!r}；可选 {sorted(set(alias))}")
            flags[alias[key]] = True
        return cls(**flags)


# ====================================================================== 公共小工具
def _as_bool_matrix(value: Any, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.dim() != 2:
        raise ValueError(f"{name} 必须是 [N, V] 的二维张量，实际形状 {tuple(tensor.shape)}")
    return tensor.bool()


def _as_float_matrix(value: Any, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.dim() != 2:
        raise ValueError(f"{name} 必须是 [N, V] 的二维张量，实际形状 {tuple(tensor.shape)}")
    return tensor.float()


def _check_same_shape(*items: tuple[str, torch.Tensor]) -> None:
    first_name, first = items[0]
    for name, tensor in items[1:]:
        if tuple(tensor.shape) != tuple(first.shape):
            raise ValueError(f"{name} 形状 {tuple(tensor.shape)} 与 {first_name} {tuple(first.shape)} 不一致")


# ====================================================================== F05a-Z 深度间隙拒绝
DEPTH_GAP_INTERCEPT_M = 0.30
DEPTH_GAP_SLOPE = 0.01


@dataclass
class DepthGapDecision:
    """F05a-Z 的逐视角决策；所有掩码都是 [N, V] bool，tau 为 [N, V] float。"""

    enabled: bool
    legal: torch.Tensor
    supported: torch.Tensor
    accepted: torch.Tensor
    rejected_views: torch.Tensor
    unknown_views: torch.Tensor
    write_views: torch.Tensor
    tau: torch.Tensor
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def unknown_point_mask(self) -> torch.Tensor:
        """本点有合法视角但所有合法视角都缺深度支持（unknown 单列点）。"""
        return self.legal.any(-1) & ~self.supported.any(-1)

    @property
    def rejected_point_mask(self) -> torch.Tensor:
        """本点至少一个合法视角因已知深度间隙超阈值被拒绝。"""
        return (self.legal & self.rejected_views).any(-1)

    @property
    def fully_rejected_point_mask(self) -> torch.Tensor:
        """本点有合法视角但启用过滤后没有任何可写视角。"""
        return self.legal.any(-1) & ~self.write_views.any(-1)


def depth_gap_decision(
    legal: Any,
    depth: Any,
    gap: Any,
    supported: Any,
    *,
    enabled: bool = False,
    intercept_m: float = DEPTH_GAP_INTERCEPT_M,
    slope: float = DEPTH_GAP_SLOPE,
) -> DepthGapDecision:
    """F05a-Z：按 tau = intercept + slope * z 拒绝有深度支持且 gap > tau 的视角。

    参数均为 [N, V]：``legal`` 为合法视角（available & finite uv & 在图内），
    ``depth`` 为点在各视角的深度 z（米），``gap`` = max(0, z - zmin)（米），
    ``supported`` 表示该视角有有限正深度支持。缺支持的视角无论 gap 为何值都保留，
    并记入 ``unknown_views`` / 统计里的 unknown 单列；合法视角是否被拒绝只由
    ``supported & (gap > tau)`` 决定。``enabled=False`` 时 ``write_views`` 逐位等于
    ``legal``，但 unknown/rejected 的观测仍计算，便于诊断报表单列。
    """
    intercept_m = float(intercept_m)
    slope = float(slope)
    if not math.isfinite(intercept_m) or intercept_m <= 0:
        raise ValueError(f"深度间隙截距必须为有限正数，实际 {intercept_m}")
    if not math.isfinite(slope) or slope < 0:
        raise ValueError(f"深度间隙斜率必须为有限非负数，实际 {slope}")
    legal_b = _as_bool_matrix(legal, "legal")
    supported_b = _as_bool_matrix(supported, "supported")
    depth_f = _as_float_matrix(depth, "depth").to(legal_b.device)
    gap_f = _as_float_matrix(gap, "gap").to(legal_b.device)
    supported_b = supported_b.to(legal_b.device)
    _check_same_shape(("legal", legal_b), ("supported", supported_b),
                      ("depth", depth_f), ("gap", gap_f))

    if bool((supported_b & ~torch.isfinite(depth_f)).any()):
        raise ValueError("supported 为真的视角深度必须有限")
    if bool((supported_b & (depth_f <= 0)).any()):
        raise ValueError("supported 为真的视角深度必须为正")
    if bool((supported_b & ~torch.isfinite(gap_f)).any()):
        raise ValueError("supported 为真的视角 gap 必须有限")
    if bool((supported_b & (gap_f < -1e-6)).any()):
        raise ValueError("supported 为真的视角 gap 必须非负（gap = max(0, z - zmin)）")

    zeros = torch.zeros_like(depth_f)
    safe_depth = torch.where(supported_b, depth_f, zeros)
    safe_gap = torch.where(supported_b, gap_f, zeros).clamp_min(0.0)
    tau = intercept_m + slope * safe_depth
    accepted = (~supported_b) | (safe_gap <= tau)          # unknown 保留
    rejected = supported_b & (safe_gap > tau)
    unknown = ~supported_b
    write = legal_b & accepted if enabled else legal_b.clone()

    unknown_point_mask = legal_b.any(-1) & ~supported_b.any(-1)
    rejected_point_mask = (legal_b & rejected).any(-1)
    fully_rejected = legal_b.any(-1) & ~write.any(-1)
    unknown_legal_views = legal_b & unknown
    rejected_legal_views = legal_b & rejected
    stats: dict[str, Any] = {
        "enabled": bool(enabled),
        "intercept_m": intercept_m,
        "slope_m_per_m": slope,
        "legal_views": int(legal_b.sum()),
        "write_views": int(write.sum()),
        "supported_legal_views": int((legal_b & supported_b).sum()),
        "unknown_legal_views": int(unknown_legal_views.sum()),
        "rejected_legal_views": int(rejected_legal_views.sum()),
        # 只有显式 enabled 时拒绝才真正从 write_views 扣除
        "rejected_applied_views": int(rejected_legal_views.sum()) if enabled else 0,
        "unknown_views_all": int(unknown.sum()),
        "rejected_views_all": int(rejected.sum()),
        "unknown_points": int(unknown_point_mask.sum()),
        "has_unknown_points": int((legal_b & unknown).any(-1).sum()),
        "rejected_points": int(rejected_point_mask.sum()),
        "fully_rejected_points": int(fully_rejected.sum()),
        "write_points": int(write.any(-1).sum()),
    }
    return DepthGapDecision(
        enabled=bool(enabled), legal=legal_b, supported=supported_b, accepted=accepted,
        rejected_views=rejected, unknown_views=unknown, write_views=write, tau=tau, stats=stats,
    )


class DepthGapFilter:
    """F05a-Z 的无参数开关包装；默认关闭。``decision(...)`` 返回 :class:`DepthGapDecision`。"""

    def __init__(self, enabled: bool = False, *, intercept_m: float = DEPTH_GAP_INTERCEPT_M,
                 slope: float = DEPTH_GAP_SLOPE) -> None:
        if not math.isfinite(float(intercept_m)) or float(intercept_m) <= 0:
            raise ValueError(f"深度间隙截距必须为有限正数，实际 {intercept_m}")
        if not math.isfinite(float(slope)) or float(slope) < 0:
            raise ValueError(f"深度间隙斜率必须为有限非负数，实际 {slope}")
        self.enabled = bool(enabled)
        self.intercept_m = float(intercept_m)
        self.slope = float(slope)

    def decision(self, legal: Any, depth: Any, gap: Any, supported: Any, *,
                 enabled: Optional[bool] = None) -> DepthGapDecision:
        flag = self.enabled if enabled is None else bool(enabled)
        return depth_gap_decision(legal, depth, gap, supported, enabled=flag,
                                  intercept_m=self.intercept_m, slope=self.slope)

    __call__ = decision


def select_last_view(views: Any) -> torch.Tensor:
    """与上游覆盖赋值一致的“最后有效视角”：[N, V] bool → [N] long，无有效视角为 -1。

    关闭 Z 时传 ``legal``，开启时传 ``decision.write_views``；F07a 后传过滤后的视图掩码。
    相机选择因此与特征赋值/回退共用同一张过滤后的视角表。
    """
    views_b = torch.as_tensor(views).bool()
    if views_b.dim() != 2:
        raise ValueError(f"views 必须是 [N, V] 二维张量，实际 {tuple(views_b.shape)}")
    count = int(views_b.shape[1])
    rows = int(views_b.shape[0])
    if count == 0:
        return torch.full((rows,), -1, dtype=torch.long, device=views_b.device)
    flipped = views_b.flip(1)
    has = flipped.any(-1)
    first = flipped.to(torch.int8).argmax(-1).long()
    index = count - 1 - first
    return torch.where(has, index, torch.full_like(index, -1))


@dataclass
class OriginFallbackDecision:
    """F05a 原点回退的逐票（按视角）决策；输入已是同一过滤器下的 ``write_views``。"""

    origin_write_views: torch.Tensor
    rep_write_views_for_origin: torch.Tensor
    shared_views: torch.Tensor
    borrow_views: torch.Tensor
    effective_views: torch.Tensor
    own_write: torch.Tensor
    has_common: torch.Tensor
    fallback_points: torch.Tensor
    stats: dict[str, Any] = field(default_factory=dict)


def resolve_origin_fallback(origin_write: Any, rep_write: Any, rep_index: Any) -> OriginFallbackDecision:
    """把同一张过滤后的视角表用于 F05a 原点回退（每票：原点/代表点来源）。

    ``origin_write``: [N_origin, V] 原点本点在其视角下的可写资格（已含 legal 与 Z 的
    ``accepted``，即 ``DepthGapDecision.write_views``）；``rep_write``: [N_rep, V] 代表点
    同一过滤器下的可写资格；``rep_index``: [N_origin] 原点→代表点行号。返回：

    * ``shared_views = origin_write & rep_write[rep_index]``：原点与代表点**共同合格**的
      视角（同一视角两者都合法且通过深度过滤；unknown 保留的视角也算合格）。
    * ``own_write = origin_write.any(-1)``：原点有自身合格票。
    * ``borrow_views = (~origin_write) & rep_write[rep_index] & has_common[:, None]``：
      本点该票自身不可写、但代表点在同一视角可写，且原点与代表点至少有一个共同合格
      视角时，才允许以匹配的点头票替换；逐票判定，不对多票做 ``any`` 放行。
    * ``effective_views = origin_write | borrow_views``。

    如果原点与代表点从无共同合格视角（``has_common=False``），禁止借代表点写入：
    原点没有自身合格票时保持 ``effective_views`` 全假并计入 ``blocked_points``。
    """
    origin = _as_bool_matrix(origin_write, "origin_write")
    rep = _as_bool_matrix(rep_write, "rep_write")
    if origin.shape[1] != rep.shape[1]:
        raise ValueError(f"origin_write 视角数 {origin.shape[1]} 与 rep_write {rep.shape[1]} 不一致")
    index = torch.as_tensor(rep_index, dtype=torch.long).reshape(-1)
    if index.numel() != origin.shape[0]:
        raise ValueError(f"rep_index 长度 {index.numel()} 与原点行数 {origin.shape[0]} 不一致")
    if index.numel() and (int(index.min()) < 0 or int(index.max()) >= rep.shape[0]):
        raise ValueError(f"rep_index 越界：范围 [{int(index.min())}, {int(index.max())}]，代表点数 {rep.shape[0]}")
    rep_for_origin = rep[index.to(origin.device)]
    shared = origin & rep_for_origin
    has_common = shared.any(-1)
    borrow = (~origin) & rep_for_origin & has_common.unsqueeze(-1)
    effective = origin | borrow
    own = origin.any(-1)
    fallback_points = borrow.any(-1)
    stats: dict[str, Any] = {
        "origin_rows": int(origin.shape[0]),
        "own_write_points": int(own.sum()),
        "shared_points": int(has_common.sum()),
        "shared_views": int(shared.sum()),
        "borrow_views": int(borrow.sum()),
        "fallback_points": int(fallback_points.sum()),
        "effective_write_points": int(effective.any(-1).sum()),
        # 无自身合格票且无共同合格视角：不得借代表点写入
        "blocked_points": int((~own & ~has_common).sum()),
    }
    return OriginFallbackDecision(
        origin_write_views=origin, rep_write_views_for_origin=rep_for_origin,
        shared_views=shared, borrow_views=borrow, effective_views=effective,
        own_write=own, has_common=has_common, fallback_points=fallback_points, stats=stats,
    )


# ====================================================================== F05a-G 梯度断开
def cut_point_level_gradients(level_feats: Sequence[torch.Tensor], *, enabled: bool = False,
                              ) -> list[torch.Tensor]:
    """F05a-G：enabled 时返回各层点特征的 ``detach()`` 版本（前向值不变），否则原样返回。

    只把返回列表用于送入 ``point_proj``；``z`` 路径必须继续使用原始 ``level_feats``。
    """
    feats = list(level_feats)
    if not enabled:
        return feats
    return [feat.detach() for feat in feats]


def point_level_projections(point_proj: Sequence[nn.Module], level_feats: Sequence[torch.Tensor], *,
                            gradient_cut: bool = False) -> list[torch.Tensor]:
    """F05a 四级点特征投影；``gradient_cut=True`` 即 F05a-G（仅断开进入投影的梯度）。

    返回各层 ``module(feat).float()``，与旧 F05a 的 ``point_parts`` 计算一致：开启前后
    前向逐位相同；开启后梯度不回流到 ``level_feats``，但 ``point_proj`` 自身和后续修正头
    仍接收梯度。
    """
    modules = list(point_proj)
    feats = list(level_feats)
    if len(modules) != len(feats):
        raise ValueError(f"point_proj 数量 {len(modules)} 与点特征层数 {len(feats)} 不一致")
    inputs = cut_point_level_gradients(feats, enabled=bool(gradient_cut))
    return [module(feat).float() for module, feat in zip(modules, inputs)]


# ====================================================================== P10c 父子恢复
P10C_HIDDEN = 32
P10C_EXTRA = 5
#: 解码顺序里的两级反池化与对应的细层格宽（米）：20→10 用 10 cm，10→5 用 5 cm。
P10C_LEVELS = (("20->10", 0.10), ("10->5", 0.05))


def frame_ids_from_offsets(offsets: Any, point_count: Optional[int] = None) -> torch.Tensor:
    """累计边界 ``offset`` → 每行所属原帧号；校验单调、末尾与总行数一致。

    例：``offsets=[3, 5, 7]`` → ``[0,0,0,1,1,2,2]``。Mix3D 场景用 ``unmix3d_offset``
    （混合前各原始帧点数前缀和）或等价的每行原帧号；不做跨帧归并。
    """
    boundary = torch.as_tensor(offsets).reshape(-1).long()
    if boundary.numel() == 0:
        raise ValueError("offsets 为空，无法按原帧分组")
    sizes = torch.diff(boundary, prepend=boundary.new_zeros(1))
    if bool((sizes < 0).any()):
        raise ValueError(f"offsets 必须单调不减，实际 {boundary.tolist()}")
    total = int(boundary[-1]) if point_count is None else int(point_count)
    if int(sizes.sum()) != total:
        raise ValueError(f"offsets 末尾 {int(boundary[-1])} 与行数/点数 {total} 不一致")
    frames = torch.arange(boundary.numel(), dtype=torch.long)
    return torch.repeat_interleave(frames, sizes.cpu(), output_size=total)


def _group_mean(values: torch.Tensor, group_index: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    total = values.new_zeros((int(counts.numel()),) + tuple(values.shape[1:]))
    total = total.index_add(0, group_index, values)
    return total / counts.to(values.dtype).reshape((-1,) + (1,) * (values.dim() - 1))


def _child_groups(inverse: torch.Tensor, child_count: int, frames: torch.Tensor,
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按（原帧, 父格）分组：返回 (每子点组号, 每组子数, 每子点支持数)。"""
    num_parent = int(inverse.max()) + 1 if inverse.numel() else 0
    key = frames * num_parent + inverse
    _, group_index, counts = torch.unique(key, return_inverse=True, return_counts=True)
    support = counts[group_index]
    return group_index.long(), counts.long(), support.long()


def parent_child_geometry_inputs(
    child_feat: torch.Tensor,
    child_coord: torch.Tensor,
    inverse: Any,
    grid_width: float,
    *,
    child_offset: Any = None,
    frames: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """P10c 子点输入：C+5 维 = [子特征−组均值, (坐标−质心)/格宽, (量程−组均量程)/格宽, log(1+子数)]。

    ``child_feat``: [N, C] 细层（子点）特征；``child_coord``: [N, 3] 细层坐标（米）；
    ``inverse``: [N] 子点→父格索引；``grid_width``: 该级细网格宽（20→10 为 0.10 m，
    10→5 为 0.05 m）。``frames`` 可显式给 [N] 原帧号（Mix3D 用 unmix3d_offset 还原）；
    否则由 ``child_offset`` 累计边界推导。负帧号（已混合格）逐行独立成组→单子→无残差。

    返回 ``(features [N,C+5] float32, support [N], counts [G], group_index [N])``。
    组键是（原帧, 父格），同一父格编号在不同帧不会合并。
    """
    grid_width = float(grid_width)
    if not math.isfinite(grid_width) or grid_width <= 0:
        raise ValueError(f"grid_width 必须为有限正数，实际 {grid_width}")
    if not torch.is_tensor(child_feat) or child_feat.dim() != 2:
        raise ValueError("child_feat 必须是 [N, C] 张量")
    count = int(child_feat.shape[0])
    inv = torch.as_tensor(inverse, dtype=torch.long).reshape(-1)
    if inv.numel() != count:
        raise ValueError(f"inverse 长度 {inv.numel()} 与子点数 {count} 不一致")
    if count == 0:
        empty = child_feat.new_zeros((0, int(child_feat.shape[1]) + P10C_EXTRA), dtype=torch.float32)
        return empty, inv.new_zeros(0), inv.new_zeros(0), inv.new_zeros(0)
    if int(inv.min()) < 0:
        raise ValueError("inverse 出现负父格索引")
    inv = inv.to(child_feat.device)
    if child_coord is None or not torch.is_tensor(child_coord):
        raise ValueError("P10c 需要子点坐标 child_coord（[N, 3]），不能用父坐标或代表点坐标代替")
    coord = child_coord.to(device=child_feat.device, dtype=torch.float32)
    if coord.dim() != 2 or coord.shape[0] != count or coord.shape[1] != 3:
        raise ValueError(f"child_coord 必须是 [{count}, 3]，实际 {tuple(coord.shape)}")
    if not bool(torch.isfinite(coord).all()):
        raise ValueError("child_coord 含非有限值")
    if frames is None:
        if child_offset is None:
            raise ValueError("需要 child_offset 或显式 frames 才能按原帧分组")
        frame_ids = frame_ids_from_offsets(child_offset, count).to(child_feat.device)
    else:
        frame_ids = torch.as_tensor(frames, dtype=torch.long).reshape(-1)
        if frame_ids.numel() != count:
            raise ValueError(f"frames 长度 {frame_ids.numel()} 与子点数 {count} 不一致")
        frame_ids = frame_ids.to(child_feat.device)
        # 无法拆回单帧的格（负帧号）逐行独立成组，按单子规则屏蔽残差。
        rows = torch.arange(count, dtype=torch.long, device=frame_ids.device)
        frame_ids = torch.where(frame_ids < 0, -1 - rows, frame_ids)

    group_index, counts, support = _child_groups(inv, count, frame_ids)
    feat = child_feat.float()
    feat_mean = _group_mean(feat, group_index, counts)
    centroid = _group_mean(coord, group_index, counts)
    ranges = coord.norm(dim=-1, keepdim=True)
    range_mean = _group_mean(ranges, group_index, counts)
    features = torch.cat((
        feat - feat_mean[group_index],
        (coord - centroid[group_index]) / grid_width,
        (ranges - range_mean[group_index]) / grid_width,
        torch.log1p(support.float()).unsqueeze(-1),
    ), dim=-1)
    return features.float(), support, counts, group_index


class ParentChildRecovery(nn.Module):
    """P10c 单级父子细节头：``C+5 → 32 → GELU → 输出宽``，末投影零初始化；标量门。

    ``state_channels`` 是门读取的“当前解码状态”宽度（默认等于 ``out_channels``）。
    多层 H 先按原逻辑融合后把融合后的逐子点状态传入；晚修正 H 传点解码状态 ``b``，
    若比较视觉前后则分别传 ``b`` 或 ``b+v``（本模块只做 ``sigmoid(Linear(state))``，
    不会把两个加号交换出不同函数）。``enabled=False`` 时 ``forward`` 返回全零残差。
    """

    def __init__(self, child_channels: int, out_channels: int, *, grid_width: float,
                 state_channels: Optional[int] = None, hidden: int = P10C_HIDDEN,
                 enabled: bool = False, use_geometry: bool = True) -> None:
        super().__init__()
        child_channels = int(child_channels)
        out_channels = int(out_channels)
        state_channels = int(out_channels if state_channels is None else state_channels)
        hidden = int(hidden)
        if child_channels <= 0 or out_channels <= 0 or state_channels <= 0 or hidden <= 0:
            raise ValueError("P10c 通道/宽度必须为正")
        if not math.isfinite(float(grid_width)) or float(grid_width) <= 0:
            raise ValueError(f"grid_width 必须为有限正数，实际 {grid_width}")
        self.enabled = bool(enabled)
        self.use_geometry = bool(use_geometry)
        self.child_channels = child_channels
        self.out_channels = out_channels
        self.state_channels = state_channels
        self.hidden = hidden
        self.grid_width = float(grid_width)
        self.trunk = nn.Sequential(nn.Linear(child_channels + P10C_EXTRA, hidden), nn.GELU())
        self.detail = nn.Linear(hidden, out_channels)
        self.gate = nn.Linear(state_channels, 1)
        nn.init.zeros_(self.detail.weight)     # 末投影零初始化：起点残差恒为 0
        nn.init.zeros_(self.detail.bias)
        nn.init.zeros_(self.gate.bias)         # 门偏置初始 0（起点 sigmoid=0.5）
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {"forwards": 0, "children": 0.0, "parents": 0.0,
                      "single_child_parents": 0.0, "multi_children": 0.0,
                      "residual_norm_sum": 0.0, "gate_sum": 0.0, "gate_elements": 0.0}

    def forward(self, child_feat: torch.Tensor, child_coord: torch.Tensor,
                child_offset: Any, inverse: Any, state: torch.Tensor, *,
                frames: Any = None, return_parts: bool = False):
        """返回逐子点残差 [N, out]（float32）；``return_parts=True`` 返回含门/支持数的字典。"""
        count = int(child_feat.shape[0]) if torch.is_tensor(child_feat) and child_feat.dim() == 2 else -1
        if not self.enabled:
            if count < 0:
                raise ValueError("child_feat 必须是 [N, C] 张量")
            residual = child_feat.new_zeros((count, self.out_channels), dtype=torch.float32)
            if not return_parts:
                return residual
            zeros = residual.new_zeros((count, 1))
            return {"residual": residual, "gate": zeros, "support": residual.new_zeros(count, dtype=torch.long),
                    "counts": residual.new_zeros(0, dtype=torch.long),
                    "group_index": residual.new_zeros(count, dtype=torch.long),
                    "single": torch.ones(count, dtype=torch.bool, device=residual.device)}
        if not torch.is_tensor(state) or state.dim() != 2:
            raise ValueError("state 必须是 [N, state_channels] 的逐子点解码状态张量")
        if state.shape[0] != count:
            raise ValueError(f"state 行数 {state.shape[0]} 与子点数 {count} 不一致")
        if int(state.shape[1]) != self.state_channels:
            raise ValueError(f"state 通道 {int(state.shape[1])} 与构造值 {self.state_channels} 不一致")
        if int(child_feat.shape[1]) != self.child_channels:
            raise ValueError(f"child_feat 通道 {int(child_feat.shape[1])} 与构造值 {self.child_channels} 不一致")
        features, support, counts, group_index = parent_child_geometry_inputs(
            child_feat, child_coord, inverse, self.grid_width, child_offset=child_offset, frames=frames)
        if not self.use_geometry:
            # Same-width P-control: preserve child-feature contrast and every parameter,
            # but remove the five additional geometry/count inputs to the residual head.
            features = torch.cat((features[:, :self.child_channels],
                                  torch.zeros_like(features[:, self.child_channels:])), dim=-1)
        with torch.autocast(child_feat.device.type, enabled=False):
            hidden = self.trunk(features)
            detail = self.detail(hidden)
            gate = torch.sigmoid(self.gate(state.to(device=features.device, dtype=torch.float32)))
            residual = gate * detail
        single = (support <= 1).unsqueeze(-1)
        residual = residual.masked_fill(single, 0.0)   # 单子/混合未知帧：无增量
        self._record(residual, gate, support, counts)
        if not return_parts:
            return residual
        return {"residual": residual, "gate": gate, "support": support, "counts": counts,
                "group_index": group_index, "single": single.squeeze(-1),
                "features": features.detach()}

    def _record(self, residual: torch.Tensor, gate: torch.Tensor, support: torch.Tensor,
                counts: torch.Tensor) -> None:
        with torch.no_grad():
            stats = self.stats
            stats["forwards"] += 1
            stats["children"] += float(support.numel())
            stats["parents"] += float(counts.numel())
            stats["single_child_parents"] += float((counts <= 1).sum())
            stats["multi_children"] += float((support > 1).sum())
            stats["residual_norm_sum"] += float(residual.detach().float().norm(dim=-1).sum())
            stats["gate_sum"] += float(gate.detach().float().sum())
            stats["gate_elements"] += float(gate.numel())

    def summary(self) -> dict[str, Any]:
        stats = self.stats
        forwards = max(stats["forwards"], 1.0)
        children = stats["children"]
        parents = stats["parents"]
        return {
            "forwards": int(stats["forwards"]),
            "children_mean": children / forwards,
            "parents_mean": parents / forwards,
            "single_child_parent_ratio": (stats["single_child_parents"] / parents) if parents else None,
            "multi_child_ratio": (stats["multi_children"] / children) if children else None,
            "residual_norm_mean": (stats["residual_norm_sum"] / children) if children else None,
            "gate_mean": (stats["gate_sum"] / stats["gate_elements"]) if stats["gate_elements"] else None,
        }

    # 便捷别名：显式写出基座 + 残差（不改调用方原张量）
    def apply(self, base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return apply_parent_child(base, residual)


def apply_parent_child(base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """把 P10c 残差加回宿主反池化结果：``base + residual.to(base.dtype)``。

    调用方得到新特征后应同步更新稀疏字段（如 ``sparse_conv_feat.replace_feature``）；
    零初始化时 ``residual`` 全零，结果与 ``base`` 逐位相同。
    """
    if tuple(base.shape[:-1]) != tuple(residual.shape[:-1]) or base.shape[-1] != residual.shape[-1]:
        raise ValueError(f"base {tuple(base.shape)} 与 residual {tuple(residual.shape)} 形状不匹配")
    return base + residual.to(device=base.device, dtype=base.dtype)


def parent_child_group_diagnostics(result: Mapping[str, Any], labels: Any = None,
                                   base_logits: Any = None, *, classes: int = 16) -> dict[str, Any]:
    """P10c 诊断：记录同父异类/同类组的残差类间距、门、修正范数与可选召回（推理不需要）。

    ``result`` 是 ``ParentChildRecovery.forward(..., return_parts=True)`` 的返回。不传标签
    时只做无监督统计；传 ``labels`` 时额外输出同父异类/同类组数与行数、两类平均残差的
    欧氏距离 ``class_spacing``；再传 ``base_logits`` 时输出 ``mixed_recall``（同父异类组里
    基准预测错误且修正后改对的比例）与 ``same_class_preserve``（同类组里原本正确且保持
    正确的比例）。标签只用于回报，不参与前向。
    """
    residual = result["residual"].detach().float()
    gate = result["gate"].detach().float()
    support = result["support"].detach().long()
    counts = result["counts"].detach().long()
    group_index = result["group_index"].detach().long()
    rows = int(residual.shape[0])
    multi = support > 1
    out: dict[str, Any] = {
        "children": rows,
        "groups": int(counts.numel()),
        "multi_child_groups": int((counts > 1).sum()),
        "single_child_groups": int((counts <= 1).sum()),
        "multi_child_rows": int(multi.sum()),
        "gate_mean": float(gate.mean()) if rows else None,
        "gate_mean_multi": float(gate[multi].mean()) if bool(multi.any()) else None,
        "residual_norm_mean": float(residual.norm(dim=-1).mean()) if rows else None,
        "residual_norm_mean_multi": float(residual[multi].norm(dim=-1).mean()) if bool(multi.any()) else None,
        "mixed_parent_groups": None,
        "same_class_parent_groups": None,
        "mixed_parent_rows": None,
        "same_class_parent_rows": None,
        "class_spacing": None,
        "mixed_recall": None,
        "same_class_preserve": None,
    }
    if labels is None:
        return out
    label = torch.as_tensor(labels, dtype=torch.long).reshape(-1).to(residual.device)
    if label.numel() != rows:
        raise ValueError(f"labels 长度 {label.numel()} 与残差行数 {rows} 不一致")
    valid = (label >= 0) & (label < int(classes)) & multi
    big = torch.iinfo(torch.long).max
    low = torch.full((int(counts.numel()),), big, dtype=torch.long, device=residual.device)
    high = torch.full((int(counts.numel()),), -1, dtype=torch.long, device=residual.device)
    if bool(valid.any()):
        low = low.scatter_reduce(0, group_index[valid], label[valid], reduce="amin")
        high = high.scatter_reduce(0, group_index[valid], label[valid], reduce="amax")
    labelled_group = high >= 0
    same_group = labelled_group & (low == high)
    mixed_group = labelled_group & (low < high)
    same_rows = valid & same_group[group_index]
    mixed_rows = valid & mixed_group[group_index]
    spacing = None
    if bool(mixed_rows.any()) and bool(same_rows.any()):
        mixed_mean = residual[mixed_rows].mean(0)
        same_mean = residual[same_rows].mean(0)
        spacing = float((mixed_mean - same_mean).norm())
    out.update({
        "mixed_parent_groups": int(mixed_group.sum()),
        "same_class_parent_groups": int(same_group.sum()),
        "mixed_parent_rows": int(mixed_rows.sum()),
        "same_class_parent_rows": int(same_rows.sum()),
        "class_spacing": spacing,
    })
    if base_logits is not None:
        base = torch.as_tensor(base_logits, dtype=torch.float32).to(residual.device)
        if base.dim() != 2 or base.shape[0] != rows or base.shape[1] != int(classes):
            raise ValueError(f"base_logits 必须是 [{rows}, {classes}]，实际 {tuple(base.shape)}")
        corrected = base + residual
        base_pred = base.argmax(-1)
        corrected_pred = corrected.argmax(-1)
        wrong = base_pred != label
        recall_rows = mixed_rows & wrong
        protect_rows = same_rows & ~wrong
        out["mixed_recall"] = (float((corrected_pred[recall_rows] == label[recall_rows]).float().mean())
                               if bool(recall_rows.any()) else None)
        out["same_class_preserve"] = (float((corrected_pred[protect_rows] == label[protect_rows]).float().mean())
                                      if bool(protect_rows.any()) else None)
    return out


# ====================================================================== C0 原点恢复
C0_HIDDEN = 32
C0_WEIGHT = 0.5
ORIGIN_GRID_M = 0.05
ORIGIN_MODES = ("geom", "zero")


def origin_extra_channels(origin_coord: Any, origin_strength: Any, rep_index: Any, *,
                          rep_count: Optional[int] = None, grid: float = ORIGIN_GRID_M,
                          mode: str = "geom") -> torch.Tensor:
    """C0 附加四通道：``[质心偏移 xyz / 5cm, 强度差]``；``mode='zero'`` 时显式全零。

    质心与平均强度按代表点所在 5 cm 格（``rep_index`` 分组）用**真实原点**求平均；
    格内只有一个原点时偏移与强度差自然为 0。输出 [N_origin, 4] float32。
    """
    if mode not in ORIGIN_MODES:
        raise ValueError(f"未知 C0 对照 mode={mode!r}，可选 {ORIGIN_MODES}")
    grid = float(grid)
    if not math.isfinite(grid) or grid <= 0:
        raise ValueError(f"grid 必须为有限正数，实际 {grid}")
    coord = torch.as_tensor(origin_coord, dtype=torch.float32)
    strength = torch.as_tensor(origin_strength, dtype=torch.float32).reshape(-1)
    index = torch.as_tensor(rep_index, dtype=torch.long).reshape(-1)
    if coord.dim() != 2 or coord.shape[1] != 3:
        raise ValueError(f"origin_coord 必须是 [N, 3]，实际 {tuple(coord.shape)}")
    rows = int(coord.shape[0])
    if strength.numel() != rows or index.numel() != rows:
        raise ValueError(f"行数不一致：origin_coord {rows} / origin_strength {strength.numel()} / rep_index {index.numel()}")
    if rows == 0:
        return coord.new_zeros((0, 4))
    if int(index.min()) < 0:
        raise ValueError("rep_index 出现负值")
    count = int(index.max()) + 1 if rep_count is None else int(rep_count)
    if count <= 0 or int(index.max()) >= count:
        raise ValueError(f"rep_index 最大 {int(index.max())} 超出代表点数 {count}")
    if mode == "zero":
        return coord.new_zeros((rows, 4))
    if not bool(torch.isfinite(coord).all()) or not bool(torch.isfinite(strength).all()):
        raise ValueError("origin_coord / origin_strength 含非有限值")
    counts = torch.bincount(index, minlength=count).clamp_min(1).to(torch.float32)
    coord_sum = coord.new_zeros((count, 3)).index_add(0, index, coord)
    centroid = coord_sum / counts.unsqueeze(-1)
    strength_sum = strength.new_zeros(count).index_add(0, index, strength)
    mean_strength = strength_sum / counts
    offset = (coord - centroid[index]) / grid
    difference = strength - mean_strength[index]
    return torch.cat((offset, difference.unsqueeze(-1)), dim=-1).float()


class OriginRecovery(nn.Module):
    """C0 原点残差头：``[代表特征, 质心偏移 xyz/5cm, 强度差] → 32 → GELU → 16 类``，末层零初始化。

    ``rep_feature`` 是 [N_rep, rep_channels] 的代表点特征表；``rep_index`` 是 [N_origin]
    原点→代表点行号（上游真实逆映射 ``inverse``/``origin_index``）。本模块不猜字段、不把
    更早采样点当原点；缺少真实原点回填时不要启用。
    """

    def __init__(self, rep_channels: int = 64, classes: int = 16, hidden: int = C0_HIDDEN,
                 grid: float = ORIGIN_GRID_M, mode: str = "geom", enabled: bool = False) -> None:
        super().__init__()
        rep_channels = int(rep_channels)
        classes = int(classes)
        hidden = int(hidden)
        if rep_channels <= 0 or classes <= 1 or hidden <= 0:
            raise ValueError("C0 通道/类别/宽度非法")
        if mode not in ORIGIN_MODES:
            raise ValueError(f"未知 C0 mode={mode!r}，可选 {ORIGIN_MODES}")
        if not math.isfinite(float(grid)) or float(grid) <= 0:
            raise ValueError(f"grid 必须为有限正数，实际 {grid}")
        self.enabled = bool(enabled)
        self.rep_channels = rep_channels
        self.classes = classes
        self.hidden = hidden
        self.grid = float(grid)
        self.mode = str(mode)
        self.trunk = nn.Sequential(nn.Linear(rep_channels + 4, hidden), nn.GELU())
        self.projection = nn.Linear(hidden, classes)
        nn.init.zeros_(self.projection.weight)   # 末层零初始化：起点残差恒为 0
        nn.init.zeros_(self.projection.bias)

    def _extras(self, origin_coord: Any, origin_strength: Any, rep_index: Any,
                rep_count: int, mode: Optional[str]) -> tuple[torch.Tensor, torch.Tensor]:
        index = torch.as_tensor(rep_index, dtype=torch.long).reshape(-1)
        if index.numel() and (int(index.min()) < 0 or int(index.max()) >= int(rep_count)):
            raise ValueError(f"rep_index 越界：代表点行数 {int(rep_count)}")
        resolved = self.mode if mode is None else str(mode)
        extra = origin_extra_channels(origin_coord, origin_strength, index, rep_count=rep_count,
                                      grid=self.grid, mode=resolved)
        return extra, index

    def forward(self, rep_feature: torch.Tensor, origin_coord: Any, origin_strength: Any,
                rep_index: Any, *, mode: Optional[str] = None, return_parts: bool = False):
        """返回逐原点残差 [N_origin, classes]（float32）；``return_parts`` 时附带 extra。"""
        if not torch.is_tensor(rep_feature) or rep_feature.dim() != 2:
            raise ValueError("rep_feature 必须是 [N_rep, C] 张量")
        if int(rep_feature.shape[1]) != self.rep_channels:
            raise ValueError(f"rep_feature 通道 {int(rep_feature.shape[1])} 与构造值 {self.rep_channels} 不一致")
        extra, index = self._extras(origin_coord, origin_strength, rep_index, int(rep_feature.shape[0]), mode)
        rows = int(index.numel())
        if not self.enabled:
            residual = rep_feature.new_zeros((rows, self.classes), dtype=torch.float32)
            return {"residual": residual, "extra": extra} if return_parts else residual
        index = index.to(rep_feature.device)
        extra = extra.to(rep_feature.device)
        rep = rep_feature.float()[index]
        with torch.autocast(rep_feature.device.type, enabled=False):
            residual = self.projection(self.trunk(torch.cat((rep, extra), dim=-1)))
        if not return_parts:
            return residual
        return {"residual": residual, "extra": extra, "rep_rows": index}

    def recover(self, base_logits: Any, rep_feature: torch.Tensor, origin_coord: Any,
                origin_strength: Any, rep_index: Any, *, mode: Optional[str] = None) -> dict[str, torch.Tensor]:
        """推理/训练共用的原点恢复：``origin_logits = base_logits[rep_index] + residual``。

        不读取标签；关闭或零初始化时 ``origin_logits`` 与 ``base_logits[rep_index]`` 逐位相同。
        """
        base = torch.as_tensor(base_logits)
        if base.dim() != 2 or int(base.shape[1]) != self.classes:
            raise ValueError(f"base_logits 必须是 [N_rep, {self.classes}]，实际 {tuple(base.shape)}")
        parts = self.forward(rep_feature, origin_coord, origin_strength, rep_index,
                             mode=mode, return_parts=True)
        residual = parts["residual"]
        index = torch.as_tensor(rep_index, dtype=torch.long).reshape(-1)
        if index.numel() and int(index.max()) >= int(base.shape[0]):
            raise ValueError(f"rep_index 最大 {int(index.max())} 超出 base_logits 代表点数 {int(base.shape[0])}")
        base_rows = base.float()[index.to(residual.device)]
        origin_logits = base_rows + residual
        return {"origin_logits": origin_logits, "base_logits": base_rows,
                "residual": residual, "extra": parts["extra"]}


def origin_cell_ce(origin_logits: Any, origin_labels: Any, rep_index: Any, *,
                   classes: int = 16) -> torch.Tensor:
    """C0 原点 CE：格内先对已标注原点取平均，再对**已标注格**等权平均。

    忽略标签（不在 ``[0, classes)``，如 -1/255）不参与格内平均，也不让该格进入分母；
    所有标签均被忽略时返回连图零。``rep_index`` 为原点→5 cm 代表格行号。
    """
    logits = torch.as_tensor(origin_logits)
    if logits.dim() != 2 or int(logits.shape[1]) != int(classes):
        raise ValueError(f"origin_logits 必须是 [N, {int(classes)}]，实际 {tuple(logits.shape)}")
    label = torch.as_tensor(origin_labels, dtype=torch.long).reshape(-1).to(logits.device)
    index = torch.as_tensor(rep_index, dtype=torch.long).reshape(-1).to(logits.device)
    rows = int(logits.shape[0])
    if label.numel() != rows or index.numel() != rows:
        raise ValueError(f"行数不一致：logits {rows} / labels {label.numel()} / rep_index {index.numel()}")
    if rows == 0:
        return logits.float().sum() * 0.0
    if int(index.min()) < 0:
        raise ValueError("rep_index 出现负值")
    valid = (label >= 0) & (label < int(classes))
    if not bool(valid.any()):
        return logits.float().sum() * 0.0
    with torch.autocast(logits.device.type, enabled=False):
        nll = F.cross_entropy(logits.float()[valid], label[valid], reduction="none")
    cells = index[valid]
    _, inverse, counts = torch.unique(cells, return_inverse=True, return_counts=True)
    totals = nll.new_zeros((int(counts.numel()),)).index_add(0, inverse, nll)
    return (totals / counts.to(nll.dtype)).mean()


def origin_recovery_loss(base_loss: torch.Tensor, origin_logits: Any, origin_labels: Any,
                         rep_index: Any, *, classes: int = 16, weight: float = C0_WEIGHT,
                         ) -> dict[str, torch.Tensor]:
    """C0 总损失 = 原损失 + ``weight`` × 原点格平均 CE（默认权重 0.5，保留原损失）。"""
    weight = float(weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"C0 权重必须为有限非负数，实际 {weight}")
    if not torch.is_tensor(base_loss):
        raise TypeError("base_loss 必须是 torch.Tensor（原损失）")
    ce = origin_cell_ce(origin_logits, origin_labels, rep_index, classes=classes)
    weighted = ce * weight
    return {"loss": base_loss + weighted, "origin_ce": ce, "weighted": weighted}


# ====================================================================== D2 可靠性 × 需求双门
D2_HIDDEN = 16


def reliability_features(gap: Any, depth: Any, supported: Any, edge_margin: Any,
                         luminance_std: Any, saturation_ratio: Any, *,
                         intercept_m: float = DEPTH_GAP_INTERCEPT_M,
                         slope: float = DEPTH_GAP_SLOPE) -> torch.Tensor:
    """D2 可靠性四输入（逐点、已选视角）：[gap/tau, 边距, 亮度标准差, 饱和比] [N, 4]。

    ``gap``/``depth`` 为选中视角的深度间隙与深度（米）；``supported`` 为是否有深度支持；
    无支持时间隙比填 0（该点门控会回退原门）。边距、亮度标准差、饱和比按调用方固定尺度
    传入（本函数只组张量不做拟合）。四个统计量 detach，不向图像/深度回传梯度。
    """
    gap_f = torch.as_tensor(gap, dtype=torch.float32).reshape(-1)
    depth_f = torch.as_tensor(depth, dtype=torch.float32).reshape(-1)
    supported_b = torch.as_tensor(supported, dtype=torch.bool).reshape(-1)
    edge_f = torch.as_tensor(edge_margin, dtype=torch.float32).reshape(-1)
    luma_f = torch.as_tensor(luminance_std, dtype=torch.float32).reshape(-1)
    sat_f = torch.as_tensor(saturation_ratio, dtype=torch.float32).reshape(-1)
    rows = int(gap_f.numel())
    for name, tensor in (("depth", depth_f), ("supported", supported_b), ("edge_margin", edge_f),
                         ("luminance_std", luma_f), ("saturation_ratio", sat_f)):
        if int(tensor.numel()) != rows:
            raise ValueError(f"{name} 长度 {int(tensor.numel())} 与 gap {rows} 不一致")
    if bool((supported_b & ~torch.isfinite(depth_f)).any()) or bool((supported_b & (depth_f <= 0)).any()):
        raise ValueError("supported 为真的点深度必须为有限正数")
    safe_depth = torch.where(supported_b, depth_f, torch.ones_like(depth_f))
    tau = float(intercept_m) + float(slope) * safe_depth
    safe_gap = torch.where(supported_b & torch.isfinite(gap_f), gap_f, torch.zeros_like(gap_f))
    ratio = torch.where(supported_b, safe_gap / tau.clamp_min(1e-12), torch.zeros_like(safe_gap))
    return torch.stack((ratio, edge_f, luma_f, sat_f), dim=-1).detach()


def demand_features(point_logits: Any, neighbor_count: Any, point_range: Any, *,
                    classes: Optional[int] = None) -> torch.Tensor:
    """D2 需求四输入（全部停止梯度）：[熵/logC, 前两类概率差, log(1+1m邻点数), 量程] [N, 4]。

    ``point_logits``: [N, C] 停止梯度的点 logits；``neighbor_count``: 同帧 1 m 内邻点数 [N]；
    ``point_range``: 点到传感器量程（米）[N]。输出不挂计算图，不会把辅助门梯度回传给点头。
    """
    logits = torch.as_tensor(point_logits)
    if logits.dim() != 2:
        raise ValueError(f"point_logits 必须是 [N, C]，实际 {tuple(logits.shape)}")
    num_classes = int(logits.shape[1]) if classes is None else int(classes)
    if num_classes != int(logits.shape[1]) or num_classes < 2:
        raise ValueError(f"需求熵至少需要 2 类且与 logits 最后一维一致，实际 {num_classes}/{int(logits.shape[1])}")
    neighbors = torch.as_tensor(neighbor_count, dtype=torch.float32).reshape(-1)
    ranges = torch.as_tensor(point_range, dtype=torch.float32).reshape(-1)
    rows = int(logits.shape[0])
    if neighbors.numel() != rows or ranges.numel() != rows:
        raise ValueError(f"neighbor_count {neighbors.numel()} / point_range {ranges.numel()} 与点数 {rows} 不一致")
    with torch.no_grad():
        probabilities = F.softmax(logits.detach().float(), dim=-1)
        clipped = probabilities.clamp_min(1e-12)
        entropy = -(clipped * clipped.log()).sum(-1) / math.log(num_classes)
        top2 = probabilities.topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        log_neighbors = torch.log1p(neighbors.clamp_min(0.0).to(probabilities.device))
        ranges = ranges.to(probabilities.device).float()
        return torch.stack((entropy, margin, log_neighbors, ranges), dim=-1).detach()


class ReliabilityDemandGate(nn.Module):
    """D2 双门：可靠性 r、需求 n 各 ``4→hidden→1`` + sigmoid，末层零初始化；默认关闭。

    初值 r=n=0.5 ⇒ 有深度支持时 ``min(1, 2rn)=0.5``；无深度支持逐点回退 ``base_gate``。
    ``forward`` 返回 [N, 1] 门值（float32）；``return_parts=True`` 返回含 r/n/截断/覆盖统计。
    ``enabled=False`` 时恒返回原门 ``base_gate``（等价于未安装 D2）。
    """

    def __init__(self, hidden: int = D2_HIDDEN, enabled: bool = False) -> None:
        super().__init__()
        hidden = int(hidden)
        if hidden <= 0:
            raise ValueError("D2 hidden 必须为正")
        self.enabled = bool(enabled)
        self.hidden = hidden
        self.reliability = nn.Sequential(nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.demand = nn.Sequential(nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, 1))
        for head in (self.reliability, self.demand):
            nn.init.zeros_(head[-1].weight)    # 末层零初始化：r=n=0.5
            nn.init.zeros_(head[-1].bias)

    @staticmethod
    def _base(base_gate: Any, rows: int, device: torch.device) -> Optional[torch.Tensor]:
        if base_gate is None:
            return None
        base = torch.as_tensor(base_gate, dtype=torch.float32).to(device)
        if base.dim() == 0:
            base = base.expand(rows)
        if base.dim() == 1:
            base = base.reshape(rows, 1)
        if base.dim() != 2 or base.shape != (rows, 1):
            raise ValueError(f"base_gate 必须可广播为 [{rows}, 1]，实际 {tuple(base.shape)}")
        return base

    def forward(self, reliability: Any, demand: Any, base_gate: Any,
                depth_supported: Any, *, return_parts: bool = False):
        rel = torch.as_tensor(reliability, dtype=torch.float32)
        dem = torch.as_tensor(demand, dtype=torch.float32)
        if rel.dim() != 2 or rel.shape[1] != 4:
            raise ValueError(f"reliability 必须是 [N, 4]，实际 {tuple(rel.shape)}")
        if dem.dim() != 2 or dem.shape[1] != 4:
            raise ValueError(f"demand 必须是 [N, 4]，实际 {tuple(dem.shape)}")
        if rel.shape[0] != dem.shape[0]:
            raise ValueError(f"reliability 行数 {rel.shape[0]} 与 demand 行数 {dem.shape[0]} 不一致")
        rows = int(rel.shape[0])
        device = rel.device
        supported = torch.as_tensor(depth_supported, dtype=torch.bool).reshape(-1).to(device)
        if supported.numel() != rows:
            raise ValueError(f"depth_supported 长度 {supported.numel()} 与点数 {rows} 不一致")
        base = self._base(base_gate, rows, device)
        if not self.enabled:
            if base is None:
                raise ValueError("D2 关闭时必须提供原门 base_gate（用于返回原门值）")
            if not return_parts:
                return base
            return {"gate": base, "reliability": None, "demand": None, "raw": None,
                    "combined": None, "supported": supported, "coverage": float(supported.float().mean()) if rows else None,
                    "clamped_count": 0, "clamp_rate": None, "fallback_count": int((~supported).sum()),
                    "fallback": ~supported}
        if base is None and bool((~supported).any()):
            raise ValueError("存在无深度支持的点时必须提供原门 base_gate 用于逐点回退")
        rel = rel.to(device)
        dem = dem.to(device)
        with torch.autocast(device.type, enabled=False):
            r = torch.sigmoid(self.reliability(rel))
            n = torch.sigmoid(self.demand(dem))
            raw = 2.0 * r * n
            combined = raw.clamp(max=1.0)       # min(1, 2rn)；r,n>=0 无需下截断
            if base is None:
                gate = combined
            else:
                gate = torch.where(supported.unsqueeze(-1), combined, base)
        if not return_parts:
            return gate
        supported_count = int(supported.sum())
        clamped = supported & (raw.squeeze(-1) > 1.0)
        clamped_count = int(clamped.sum())
        return {
            "gate": gate, "reliability": r, "demand": n, "raw": raw, "combined": combined,
            "supported": supported, "fallback": ~supported,
            "coverage": (supported_count / rows) if rows else None,
            "clamped_count": clamped_count,
            "clamp_rate": (clamped_count / supported_count) if supported_count else None,
            "fallback_count": int((~supported).sum()),
        }


# ====================================================================== F07a 相机掉线
def _frame_key_bytes(key: Any) -> bytes:
    """把帧键（int/str/tuple/...）编码成稳定、与 Python hash 随机化无关的字节串。"""
    if isinstance(key, torch.Tensor):
        if key.numel() == 1:
            key = key.item()
        else:
            key = tuple(key.reshape(-1).tolist())
    if isinstance(key, (tuple, list)):
        return b"T(" + b"".join(_frame_key_bytes(item) + b"," for item in key) + b")"
    if isinstance(key, bool):
        return b"B1" if key else b"B0"
    if isinstance(key, int):
        return b"I" + str(key).encode("ascii")
    if isinstance(key, float):
        return b"F" + repr(float(key)).encode("ascii")
    if isinstance(key, str):
        return b"S" + key.encode("utf-8")
    if isinstance(key, (bytes, bytearray)):
        return b"R" + bytes(key)
    return b"O" + repr(key).encode("utf-8")


def _frame_rng_seed(seed: int, epoch: int, key: Any, views: int) -> int:
    material = b"|".join((
        b"v3-f07a", str(int(seed)).encode("ascii"), str(int(epoch)).encode("ascii"),
        str(int(views)).encode("ascii"), _frame_key_bytes(key),
    ))
    digest = hashlib.blake2b(material, digest_size=8).digest()
    return int.from_bytes(digest, "little")


def sample_camera_keep(seed: int, epoch: int, frame_keys: Sequence[Any], *,
                       views: int = VIEWS) -> torch.Tensor:
    """按（seed, epoch, 每个原帧键）独立采样保留 k 路：k~U{0..views}，无放回。

    返回 [F, views] bool。每帧的随机流只由（seed, epoch, 帧键, views）决定，不依赖批内
    其他帧、批排列或全局 RNG，因此同一（种子, 轮次, 帧）在训练/重放/推理对照中得到同一
    掩码。k=0 时该帧整行 False（合法的全空帧）。
    """
    views = int(views)
    if views <= 0:
        raise ValueError(f"views 必须为正，实际 {views}")
    keys = list(frame_keys)
    keep = torch.zeros((len(keys), views), dtype=torch.bool)
    for row, key in enumerate(keys):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_frame_rng_seed(seed, epoch, key, views))
        k = int(torch.randint(0, views + 1, (1,), generator=generator).item())
        if k:
            order = torch.randperm(views, generator=generator)
            keep[row, order[:k]] = True
    return keep


def apply_frame_keep(views: Any, keep: Any) -> torch.Tensor:
    """帧级视图掩码 [F, V, ...] 与 keep [F, V] 逐元素与（同一相机开关应用于所有路径）。"""
    tensor = torch.as_tensor(views).bool()
    keep_b = torch.as_tensor(keep).bool()
    if tensor.dim() < 2 or keep_b.dim() != 2:
        raise ValueError(f"views 至少 2 维、keep 必须 [F,V]，实际 {tuple(tensor.shape)}/{tuple(keep_b.shape)}")
    if tuple(tensor.shape[:2]) != tuple(keep_b.shape):
        raise ValueError(f"views 前两维 {tuple(tensor.shape[:2])} 与 keep {tuple(keep_b.shape)} 不一致")
    shape = tuple(keep_b.shape) + (1,) * (tensor.dim() - 2)
    return tensor & keep_b.reshape(shape).to(tensor.device)


def apply_point_keep(views: Any, keep: Any, frame_ids: Any = None, *,
                     offsets: Any = None) -> torch.Tensor:
    """逐点视图掩码 [N, V, ...]（如 ``image_mask``/``lab_valid``）按 keep [F, V] 过滤。

    ``frame_ids``: [N] 每点所属帧槽位；省略时用 ``offsets``（累计边界，如 ``unmix3d_offset``
    或 ``offset``）经 :func:`frame_ids_from_offsets` 推导。相机开关对所有视图相关张量使用
    同一 keep，避免赋值/深度/门/辅助/教师路径不一致；原点监督（标签、原点掩码）不被删除。
    """
    tensor = torch.as_tensor(views).bool()
    keep_b = torch.as_tensor(keep).bool()
    if tensor.dim() < 2 or keep_b.dim() != 2:
        raise ValueError(f"views 至少 2 维、keep 必须 [F,V]，实际 {tuple(tensor.shape)}/{tuple(keep_b.shape)}")
    if tuple(tensor.shape[1:2]) != (keep_b.shape[1],):
        raise ValueError(f"views 视角数 {tensor.shape[1]} 与 keep {keep_b.shape[1]} 不一致")
    rows = int(tensor.shape[0])
    if frame_ids is None:
        if offsets is None:
            raise ValueError("apply_point_keep 需要 frame_ids 或 offsets")
        frame_ids = frame_ids_from_offsets(offsets, rows)
    ids = torch.as_tensor(frame_ids, dtype=torch.long).reshape(-1)
    if ids.numel() != rows:
        raise ValueError(f"frame_ids 长度 {ids.numel()} 与点数 {rows} 不一致")
    if rows and (int(ids.min()) < 0 or int(ids.max()) >= keep_b.shape[0]):
        raise ValueError(f"frame_ids 越界：范围 [{int(ids.min())}, {int(ids.max())}]，keep 帧数 {keep_b.shape[0]}")
    selected = keep_b[ids.to(keep_b.device)].to(tensor.device)
    shape = tuple(selected.shape) + (1,) * (tensor.dim() - 2)
    return tensor & selected.reshape(shape)


def camera_keep_statistics(keep: Any) -> dict[str, Any]:
    """记录 k 的频数、频率、整空帧数（训练曝光回执用）。"""
    keep_b = torch.as_tensor(keep).bool()
    if keep_b.dim() != 2:
        raise ValueError(f"keep 必须 [F,V]，实际 {tuple(keep_b.shape)}")
    frames, views = int(keep_b.shape[0]), int(keep_b.shape[1])
    k = keep_b.sum(-1).to(torch.long)
    counts = {int(value): int((k == value).sum()) for value in range(views + 1)}
    return {
        "frames": frames, "views": views,
        "k_counts": counts,
        "k_frequencies": {value: (counts[value] / frames if frames else None) for value in counts},
        "empty_frames": counts.get(0, 0),
        "empty_frame_rate": (counts.get(0, 0) / frames) if frames else None,
        "full_frames": counts.get(views, 0),
        "mean_kept": float(k.float().mean()) if frames else None,
        "kept_views": int(keep_b.sum()),
    }


class CameraDropoutPolicy:
    """F07a 策略包装；默认关闭。

    * 训练（``training=True``）：每个原帧独立 k~U{0..6} 无放回选 k 路，再与 ``allowed_views``
      取交集（永久前视对照传前视 one-hot，前视保留概率 1/2）。
    * 推理（``training=False``）：不随机掉线，只返回 ``allowed_views``（默认全开）；同一
      ``apply_frame_keep/apply_point_keep`` 负责把 keep 一致地作用到所有相机相关张量。
    * 需要重放固定训练暴露时，可随时用 :meth:`sample` 得到与训练相同的逐帧掩码。
    """

    def __init__(self, enabled: bool = False, seed: int = 24549500, views: int = VIEWS) -> None:
        self.enabled = bool(enabled)
        self.seed = int(seed)
        self.views = int(views)
        if self.views <= 0:
            raise ValueError(f"views 必须为正，实际 {views}")

    def _allowed(self, allowed_views: Any, frames: int) -> torch.Tensor:
        if allowed_views is None:
            return torch.ones((frames, self.views), dtype=torch.bool)
        allowed = torch.as_tensor(allowed_views).bool()
        if allowed.dim() == 1:
            if allowed.numel() != self.views:
                raise ValueError(f"allowed_views 长度 {allowed.numel()} 与 views {self.views} 不一致")
            return allowed.unsqueeze(0).expand(frames, self.views).clone()
        if allowed.dim() == 2:
            if tuple(allowed.shape) != (frames, self.views):
                raise ValueError(f"allowed_views 形状 {tuple(allowed.shape)} 应为 ({frames}, {self.views})")
            return allowed.clone()
        raise ValueError(f"allowed_views 必须是 [V] 或 [F, V]，实际 {tuple(allowed.shape)}")

    def sample(self, epoch: int, frame_keys: Sequence[Any]) -> torch.Tensor:
        """按本策略种子采样逐帧保留掩码（与是否启用/训练态无关，便于重放与对照）。"""
        return sample_camera_keep(self.seed, epoch, frame_keys, views=self.views)

    def keep_mask(self, epoch: int, frame_keys: Sequence[Any], *, training: bool = True,
                  allowed_views: Any = None) -> torch.Tensor:
        """返回 [F, views] bool 的最终 keep 掩码（已与 allowed_views 取交集）。"""
        keys = list(frame_keys)
        allowed = self._allowed(allowed_views, len(keys))
        if not self.enabled or not training:
            return allowed
        return self.sample(epoch, keys) & allowed

    def apply_frame(self, views: Any, keep: Any) -> torch.Tensor:
        return apply_frame_keep(views, keep)

    def apply_points(self, views: Any, keep: Any, frame_ids: Any = None, *,
                     offsets: Any = None) -> torch.Tensor:
        return apply_point_keep(views, keep, frame_ids, offsets=offsets)

    @staticmethod
    def statistics(keep: Any) -> dict[str, Any]:
        return camera_keep_statistics(keep)


# ====================================================================== B3 邻点分布蒸馏
@dataclass
class NeighborGraph:
    """B3 锚点→邻点图：``anchor_rows`` [A]，``neighbor_rows`` [A, K]，``valid`` [A, K]，
    ``block`` [A] 锚点所属原视觉块号；无效槽位可放任意行号（loss 用 valid 掩蔽）。"""

    anchor_rows: torch.Tensor
    neighbor_rows: torch.Tensor
    valid: torch.Tensor
    block: torch.Tensor
    stats: dict[str, Any] = field(default_factory=dict)

    def to(self, device: Any) -> "NeighborGraph":
        return NeighborGraph(self.anchor_rows.to(device), self.neighbor_rows.to(device),
                             self.valid.to(device), self.block.to(device), dict(self.stats))


def build_neighbor_graph(coord: Any, cell: Any, frame: Any, camera: Any, visible: Any,
                         block: Any, *, max_neighbors: int = 8, min_neighbors: int = 2,
                         radius_m: float = 2.0) -> NeighborGraph:
    """B3 参考构图器（纯 torch，适合 CPU/小批；大数据集可在数据侧用 KDTree 预构图）。

    规则：仅 ``visible`` 为真、视角有效（camera≥0）、格号/块号/帧号有效的点进入候选池；
    对每个锚点，在同（原帧, 同相机）的候选里取半径 ≤ ``radius_m``、**不同格**、排除自己的
    点；每格只取最近一点（距离相同按批内行号升序），按距离取至多 ``max_neighbors`` 个；
    少于 ``min_neighbors`` 个不同格邻点的锚点不计。返回每个合格锚点的邻点行号与锚点原
    视觉块号。``frame``/``camera`` 不同或跨帧同格都不会互相成为邻点。
    """
    max_neighbors = int(max_neighbors)
    min_neighbors = int(min_neighbors)
    radius_m = float(radius_m)
    if max_neighbors <= 0 or min_neighbors <= 0 or min_neighbors > max_neighbors:
        raise ValueError(f"邻点数配置非法：max={max_neighbors}, min={min_neighbors}")
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError(f"radius_m 必须为有限正数，实际 {radius_m}")
    pts = torch.as_tensor(coord, dtype=torch.float32)
    if pts.dim() != 2 or pts.shape[1] != 3:
        raise ValueError(f"coord 必须是 [N, 3]，实际 {tuple(pts.shape)}")
    rows = int(pts.shape[0])
    cell_ids = torch.as_tensor(cell, dtype=torch.long).reshape(-1)
    frame_ids = torch.as_tensor(frame, dtype=torch.long).reshape(-1)
    camera_ids = torch.as_tensor(camera, dtype=torch.long).reshape(-1)
    blocks = torch.as_tensor(block, dtype=torch.long).reshape(-1)
    visible_b = torch.as_tensor(visible, dtype=torch.bool).reshape(-1)
    for name, tensor in (("cell", cell_ids), ("frame", frame_ids), ("camera", camera_ids),
                         ("block", blocks), ("visible", visible_b)):
        if int(tensor.numel()) != rows:
            raise ValueError(f"{name} 长度 {int(tensor.numel())} 与点数 {rows} 不一致")
    stats: dict[str, Any] = {
        "points": rows, "candidates": 0, "groups": 0, "anchors": 0, "pairs": 0,
        "anchors_few_neighbors": 0, "max_neighbors": max_neighbors,
        "min_neighbors": min_neighbors, "radius_m": radius_m,
    }
    empty = NeighborGraph(torch.zeros(0, dtype=torch.long), torch.zeros((0, max_neighbors), dtype=torch.long),
                          torch.zeros((0, max_neighbors), dtype=torch.bool), torch.zeros(0, dtype=torch.long), stats)
    if rows == 0:
        return empty
    # 候选池只需“可靠可见 + 同帧/相机/格号/坐标有效”；块号只用于锚点按原视觉块分组，
    # 因此一个块号缺失的可见点仍可作为别的锚点的邻点，但不作为锚点。
    eligible = visible_b & (camera_ids >= 0) & (cell_ids >= 0) & (frame_ids >= 0) & torch.isfinite(pts).all(-1)
    candidate_rows = eligible.nonzero(as_tuple=False).reshape(-1)
    stats["candidates"] = int(candidate_rows.numel())
    if candidate_rows.numel() == 0:
        return empty
    pair_keys = torch.stack((frame_ids[candidate_rows], camera_ids[candidate_rows]), dim=-1)
    unique_groups, group_of_candidate = torch.unique(pair_keys, dim=0, return_inverse=True)
    stats["groups"] = int(unique_groups.shape[0])
    radius_sq = radius_m * radius_m + 1e-7
    anchor_rows_out: list[int] = []
    neighbor_rows_out: list[list[int]] = []
    valid_out: list[list[bool]] = []
    block_out: list[int] = []
    for group_id in range(int(unique_groups.shape[0])):
        rows_in_group = candidate_rows[group_of_candidate.reshape(-1) == group_id]
        if int(rows_in_group.numel()) <= min_neighbors:
            continue
        group_pts = pts[rows_in_group]
        group_cells = cell_ids[rows_in_group]
        # Radius queries keep the exact same candidate/tie rules while avoiding an N×N scan.
        from scipy.spatial import cKDTree

        coordinates = group_pts.detach().cpu().numpy()
        local_cells = group_cells.detach().cpu().numpy()
        global_rows = rows_in_group.detach().cpu().numpy()
        local_blocks = blocks[rows_in_group].detach().cpu().numpy()
        tree = cKDTree(coordinates)
        query_radius = math.sqrt(radius_sq)
        # Batched radius queries amortize SciPy calls, and bounded chunks limit
        # the number of candidate rows retained for dense LiDAR neighborhoods.
        anchors = np.flatnonzero(local_blocks >= 0)
        for start in range(0, len(anchors), 256):
            chunk = anchors[start:start + 256]
            neighborhoods = tree.query_ball_point(coordinates[chunk], query_radius + 1e-6)
            for local_anchor, candidates in zip(chunk, neighborhoods):
                anchor_row = int(global_rows[local_anchor])
                nearby = np.asarray(candidates, dtype=np.int64)
                if not len(nearby):
                    continue
                delta = coordinates[nearby] - coordinates[local_anchor]
                dist_sq = (delta * delta).sum(-1)
                keep = (dist_sq <= radius_sq) & (local_cells[nearby] != local_cells[local_anchor])
                keep &= nearby != local_anchor
                candidate_idx = nearby[keep]
                if len(candidate_idx) < min_neighbors:
                    continue
                # Distance first; equal float32 distances use the ascending batch row.
                order = np.lexsort((global_rows[candidate_idx], np.sqrt(dist_sq[keep])))
                chosen: list[int] = []
                seen_cells: set[int] = set()
                for position in candidate_idx[order]:
                    cell_value = int(local_cells[position])
                    if cell_value in seen_cells:
                        continue
                    seen_cells.add(cell_value)
                    chosen.append(int(global_rows[position]))
                    if len(chosen) >= max_neighbors:
                        break
                if len(chosen) < min_neighbors:
                    continue
                anchor_rows_out.append(anchor_row)
                padded = chosen + [anchor_row] * (max_neighbors - len(chosen))
                neighbor_rows_out.append(padded)
                valid_out.append([True] * len(chosen) + [False] * (max_neighbors - len(chosen)))
                block_out.append(int(local_blocks[local_anchor]))
    if not anchor_rows_out:
        stats["anchors_few_neighbors"] = int(eligible.sum())
        return empty
    graph = NeighborGraph(
        anchor_rows=torch.tensor(anchor_rows_out, dtype=torch.long),
        neighbor_rows=torch.tensor(neighbor_rows_out, dtype=torch.long),
        valid=torch.tensor(valid_out, dtype=torch.bool),
        block=torch.tensor(block_out, dtype=torch.long),
        stats=stats,
    )
    graph.stats["anchors"] = int(graph.anchor_rows.numel())
    graph.stats["pairs"] = int(graph.valid.sum())
    graph.stats["anchors_few_neighbors"] = int(eligible.sum()) - int(graph.anchor_rows.numel())
    return graph


class NeighborDistributionDistillation(nn.Module):
    """B3：冻结视觉教师的邻点分布蒸馏（训练辅助损失，默认关闭）。

    训练态（``enabled=True`` 且 ``self.training``）：学生 10 cm 特征经 ``projection`` 投到
    64 维，与冻结教师特征分别在锚点-邻点上算余弦相似度，除以固定温度 ``temperature=0.1``
    后 softmax；逐锚点 ``KL(q_teacher || p_student)``，同原视觉块锚点先取均值，再对块等权
    平均；返回 ``weight=0.1`` × KL。教师特征在内部 ``detach()``，不回传教师。无支持
    （无锚点/无有效邻点/不足 ``min_neighbors``）返回**连图零**：``loss`` 仍带 grad_fn，
    反向给投影参数零梯度。推理态或关闭态不读教师/图，返回连图零；原融合视觉输出不变。
    """

    NEGATIVE_FILL = -1e9

    def __init__(self, student_channels: int, *, projection_dim: int = 64,
                 temperature: float = 0.1, weight: float = 0.1, enabled: bool = False,
                 max_neighbors: int = 8, min_neighbors: int = 2,
                 radius_m: float = 2.0) -> None:
        super().__init__()
        student_channels = int(student_channels)
        projection_dim = int(projection_dim)
        if student_channels <= 0 or projection_dim <= 0:
            raise ValueError("B3 学生通道与投影维数必须为正")
        temperature = float(temperature)
        weight = float(weight)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"B3 温度必须为有限正数，实际 {temperature}")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"B3 权重必须为有限非负数，实际 {weight}")
        self.enabled = bool(enabled)
        self.student_channels = student_channels
        self.projection_dim = projection_dim
        self.temperature = temperature
        self.weight = weight
        self.max_neighbors = int(max_neighbors)
        self.min_neighbors = int(min_neighbors)
        self.radius_m = float(radius_m)
        self.projection = nn.Linear(student_channels, projection_dim)

    def _zero_result(self, zero: torch.Tensor, *, reason: str, anchors: int = 0,
                     blocks: int = 0) -> dict[str, Any]:
        return {
            "loss": zero, "kl": zero, "weighted": zero, "temperature": self.temperature,
            "weight": self.weight,
            "stats": {"enabled": self.enabled, "training": bool(self.training), "reason": reason,
                      "anchors": anchors, "blocks": blocks, "pairs": 0},
        }

    def _graph_tensors(self, graph: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(graph, NeighborGraph):
            anchors, neighbors, valid, block = graph.anchor_rows, graph.neighbor_rows, graph.valid, graph.block
        elif isinstance(graph, Mapping):
            try:
                anchors, neighbors, valid, block = (graph["anchor_rows"], graph["neighbor_rows"],
                                                    graph["valid"], graph["block"])
            except KeyError as error:
                raise ValueError(f"B3 graph 缺少字段 {error}") from None
        else:
            raise TypeError("B3 graph 必须是 NeighborGraph 或含 anchor_rows/neighbor_rows/valid/block 的字典")
        anchors = torch.as_tensor(anchors, dtype=torch.long).reshape(-1).to(device)
        neighbors = torch.as_tensor(neighbors, dtype=torch.long).to(device)
        valid = torch.as_tensor(valid, dtype=torch.bool).to(device)
        block = torch.as_tensor(block, dtype=torch.long).reshape(-1).to(device)
        if neighbors.dim() != 2 or valid.dim() != 2 or tuple(neighbors.shape) != tuple(valid.shape):
            raise ValueError(f"neighbor_rows/valid 必须同形 [A, K]，实际 {tuple(neighbors.shape)}/{tuple(valid.shape)}")
        if int(neighbors.shape[0]) != int(anchors.numel()) or int(block.numel()) != int(anchors.numel()):
            raise ValueError("graph 的 anchor_rows/neighbor_rows/valid/block 行数不一致")
        return anchors, neighbors, valid, block

    def forward(self, student_features: torch.Tensor, *, teacher_features: Any = None,
                graph: Any = None, return_parts: bool = False):
        """返回加权蒸馏损失标量（``weight × KL``）；``return_parts=True`` 返回明细字典。

        推理/关闭/无支持均返回连图零。教师特征只在训练态且启用时读取并 ``detach``。
        """
        if not torch.is_tensor(student_features) or student_features.dim() != 2:
            raise ValueError("student_features 必须是 [N, C] 张量")
        if int(student_features.shape[1]) != self.student_channels:
            raise ValueError(f"student_features 通道 {int(student_features.shape[1])} 与构造值 {self.student_channels} 不一致")
        if not self.enabled:
            zero = student_features.float().sum() * 0.0
            result = self._zero_result(zero, reason="disabled")
            return result if return_parts else zero
        projected = self.projection(student_features.float())
        zero = projected.sum() * 0.0
        if not self.training:
            # 推理去掉教师训练路径：不要求也不读取 teacher/graph。
            result = self._zero_result(zero, reason="eval_no_teacher")
            return result if return_parts else zero
        if teacher_features is None:
            raise RuntimeError("B3 训练态需要冻结教师特征 teacher_features；推理请切到 eval() 或不要调用该损失")
        if graph is None:
            raise RuntimeError("B3 训练态需要邻点图 graph（可由 build_neighbor_graph 构造或数据侧预构图）")
        if not torch.is_tensor(teacher_features) or teacher_features.dim() != 2:
            raise ValueError("teacher_features 必须是 [N, C_teacher] 张量")
        rows = int(student_features.shape[0])
        if int(teacher_features.shape[0]) != rows:
            raise ValueError(f"teacher_features 行数 {int(teacher_features.shape[0])} 与学生聚类/点数 {rows} 不一致")
        device = projected.device
        anchors, neighbors, valid, block = self._graph_tensors(graph, device)
        if rows == 0 or anchors.numel() == 0:
            result = self._zero_result(zero, reason="no_anchors")
            return result if return_parts else zero
        if int(anchors.min()) < 0 or int(anchors.max()) >= rows:
            raise ValueError(f"anchor_rows 越界：[{int(anchors.min())}, {int(anchors.max())}]，点数 {rows}")
        counts = valid.sum(-1)
        keep_anchor = counts >= int(self.min_neighbors)
        if not bool(keep_anchor.any()):
            result = self._zero_result(zero, reason="no_support", anchors=0, blocks=0)
            return result if return_parts else zero
        anchors = anchors[keep_anchor]
        neighbors = neighbors[keep_anchor]
        valid = valid[keep_anchor]
        block = block[keep_anchor]
        if bool((block < 0).any()):
            raise ValueError("B3 锚点缺少有效原视觉块号 block（负值）；请由构图器/数据侧提供")
        safe_neighbors = torch.where(valid, neighbors, torch.zeros_like(neighbors))
        if int(safe_neighbors.max()) >= rows:
            raise ValueError(f"neighbor_rows 越界：最大 {int(safe_neighbors.max())}，点数 {rows}")
        teacher = teacher_features.detach().float().to(device)   # 教师冻结：不回传
        student_norm = F.normalize(projected, dim=-1, eps=1e-8)
        teacher_norm = F.normalize(teacher, dim=-1, eps=1e-8)
        student_cos = (student_norm[anchors].unsqueeze(1) * student_norm[safe_neighbors]).sum(-1)
        teacher_cos = (teacher_norm[anchors].unsqueeze(1) * teacher_norm[safe_neighbors]).sum(-1)
        temperature = float(self.temperature)
        neg = self.NEGATIVE_FILL
        # 无效槽位填有限大负数再除温度，exp 后严格为 0，不产生 NaN。
        student_logits = student_cos.masked_fill(~valid, neg) / temperature
        teacher_logits = teacher_cos.masked_fill(~valid, neg) / temperature
        log_p = F.log_softmax(student_logits, dim=-1)
        log_q = F.log_softmax(teacher_logits, dim=-1)
        probability = log_q.exp()
        difference = torch.where(valid, log_q - log_p, torch.zeros_like(log_p))
        per_anchor = (probability * difference).sum(-1)           # KL(q || p) >= 0
        # 按原视觉块平均：先同块锚点取均值，再对块等权平均。
        unique_blocks, block_inverse = torch.unique(block, sorted=True, return_inverse=True)
        num_blocks = int(unique_blocks.numel())
        block_sum = per_anchor.new_zeros((num_blocks,)).index_add(0, block_inverse, per_anchor)
        block_count = torch.bincount(block_inverse, minlength=num_blocks).to(per_anchor.dtype)
        per_block = block_sum / block_count.clamp_min(1.0)
        kl = per_block.mean()
        loss = kl * float(self.weight)
        if not return_parts:
            return loss
        with torch.no_grad():
            target_entropy = -(probability * log_q).masked_fill(~valid, 0.0).sum(-1).mean()
        stats: dict[str, Any] = {
            "enabled": True, "training": True, "reason": "ok",
            "anchors": int(anchors.numel()), "blocks": num_blocks,
            "pairs": int(valid.sum()), "candidates_mean": float(valid.sum(-1).float().mean()),
            "temperature": temperature, "weight": float(self.weight),
            "target_entropy": float(target_entropy.detach()),
            "kl_per_anchor_mean": float(per_anchor.detach().mean()),
        }
        result = {"loss": loss, "kl": kl, "weighted": loss, "temperature": temperature,
                  "weight": float(self.weight), "stats": stats, "per_anchor_kl": per_anchor.detach()}
        return result


# ====================================================================== 可选容器
class PointConditions(nn.Module):
    """点侧条件组合器：按配置只构造并注册已启用子模块，默认全关时无任何参数。

    参数规格（仅在对应开关为 True 时需要）::

        conditions = PointConditions(
            PointConditionsConfig.from_names(["F05a-Z", "F05a-G", "P10c", "C0", "D2", "F07a", "B3"]),
            parent_child={"20_10": dict(child_channels=64, out_channels=64, grid_width=0.10,
                                        state_channels=64),
                          "10_5":  dict(child_channels=64, out_channels=64, grid_width=0.05,
                                        state_channels=64)},
            origin=dict(rep_channels=64, classes=16, hidden=32, grid=0.05),
            dual_gate=dict(hidden=16),
            distillation=dict(student_channels=64, projection_dim=64),
            seed=24549500, views=6,
        )

    ``parent_child`` 每项也可直接传 :class:`ParentChildRecovery`；``origin``/``dual_gate``/
    ``distillation`` 可传实例或 kwargs 字典。挂到模型后 ``model.parameters()`` 会枚举所有
    新增参数；``trainable_parameters()`` 返回 requires_grad 的参数列表。
    """

    def __init__(self, config: Optional[Any] = None, *, parent_child: Optional[Mapping[str, Any]] = None,
                 origin: Optional[Any] = None, dual_gate: Optional[Any] = None,
                 distillation: Optional[Any] = None, seed: int = 24549500,
                 views: int = VIEWS) -> None:
        super().__init__()
        if config is None:
            config = PointConditionsConfig()
        elif isinstance(config, Mapping):
            config = PointConditionsConfig.from_mapping(config)
        elif not isinstance(config, PointConditionsConfig):
            raise TypeError("config 必须是 PointConditionsConfig、Mapping 或 None")
        self.config = config
        for name in CONDITION_FLAGS:
            setattr(self, name, bool(getattr(config, name)))
        self.depth_filter = DepthGapFilter(enabled=self.f05a_z)
        self.camera_dropout = CameraDropoutPolicy(enabled=self.f07a, seed=seed, views=views)
        self.p10c_heads = nn.ModuleDict()
        if self.p10c:
            if not parent_child:
                raise ValueError("启用 P10c 需要 parent_child={级别名: 规格/实例}")
            for level_name, spec in parent_child.items():
                if isinstance(spec, ParentChildRecovery):
                    if not spec.enabled:
                        raise ValueError(f"P10c 实例 {level_name!r} 未启用")
                    head = spec
                elif isinstance(spec, Mapping):
                    kwargs = dict(spec)
                    kwargs["enabled"] = True
                    head = ParentChildRecovery(**kwargs)
                else:
                    raise TypeError(f"parent_child[{level_name!r}] 必须是规格字典或 ParentChildRecovery")
                self.p10c_heads[str(level_name)] = head
            if len(self.p10c_heads) == 0:
                raise ValueError("启用 P10c 至少需要一个级别")
        self.c0_head: Optional[OriginRecovery] = None
        if self.c0:
            if origin is None:
                raise ValueError("启用 C0 需要 origin=规格字典或 OriginRecovery 实例")
            if isinstance(origin, OriginRecovery):
                if not origin.enabled:
                    raise ValueError("C0 实例未启用")
                self.c0_head = origin
            elif isinstance(origin, Mapping):
                kwargs = dict(origin)
                kwargs["enabled"] = True
                self.c0_head = OriginRecovery(**kwargs)
            else:
                raise TypeError("origin 必须是规格字典或 OriginRecovery")
        self.d2_gate: Optional[ReliabilityDemandGate] = None
        if self.d2:
            if dual_gate is None:
                self.d2_gate = ReliabilityDemandGate(enabled=True)
            elif isinstance(dual_gate, ReliabilityDemandGate):
                if not dual_gate.enabled:
                    raise ValueError("D2 实例未启用")
                self.d2_gate = dual_gate
            elif isinstance(dual_gate, Mapping):
                kwargs = dict(dual_gate)
                kwargs["enabled"] = True
                self.d2_gate = ReliabilityDemandGate(**kwargs)
            else:
                raise TypeError("dual_gate 必须是规格字典或 ReliabilityDemandGate")
        self.b3_head: Optional[NeighborDistributionDistillation] = None
        if self.b3:
            if distillation is None:
                raise ValueError("启用 B3 需要 distillation=规格字典或 NeighborDistributionDistillation 实例")
            if isinstance(distillation, NeighborDistributionDistillation):
                if not distillation.enabled:
                    raise ValueError("B3 实例未启用")
                self.b3_head = distillation
            elif isinstance(distillation, Mapping):
                kwargs = dict(distillation)
                kwargs["enabled"] = True
                self.b3_head = NeighborDistributionDistillation(**kwargs)
            else:
                raise TypeError("distillation 必须是规格字典或 NeighborDistributionDistillation")

    @property
    def enabled_names(self) -> list[str]:
        return list(self.config.enabled_names)

    # ------------------------------------------------------------ 便捷代理
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def cut_point_features(self, level_feats: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """F05a-G 代理：返回送入 point_proj 的层级点特征（启用 G 时 detach）。"""
        return cut_point_level_gradients(level_feats, enabled=self.f05a_g)

    def project_point_levels(self, point_proj: Sequence[nn.Module],
                             level_feats: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return point_level_projections(point_proj, level_feats, gradient_cut=self.f05a_g)

    def depth_decision(self, legal: Any, depth: Any, gap: Any, supported: Any) -> DepthGapDecision:
        return self.depth_filter.decision(legal, depth, gap, supported)

    def fallback(self, origin_write: Any, rep_write: Any, rep_index: Any) -> OriginFallbackDecision:
        return resolve_origin_fallback(origin_write, rep_write, rep_index)

    def camera_keep(self, epoch: int, frame_keys: Sequence[Any], *, training: bool = True,
                    allowed_views: Any = None) -> torch.Tensor:
        return self.camera_dropout.keep_mask(epoch, frame_keys, training=training, allowed_views=allowed_views)

    def p10c_residual(self, level_name: str, child_feat: torch.Tensor, child_coord: Any,
                      child_offset: Any, inverse: Any, state: torch.Tensor, *, frames: Any = None,
                      return_parts: bool = False):
        if level_name not in self.p10c_heads:
            raise KeyError(f"未注册的 P10c 级别 {level_name!r}；已注册 {list(self.p10c_heads.keys())}")
        return self.p10c_heads[level_name](child_feat, child_coord, child_offset, inverse, state,
                                           frames=frames, return_parts=return_parts)

    def c0_residual(self, rep_feature: torch.Tensor, origin_coord: Any, origin_strength: Any,
                    rep_index: Any, *, mode: Optional[str] = None, return_parts: bool = False):
        if self.c0_head is None:
            raise RuntimeError("C0 未启用（config.c0=False）")
        return self.c0_head(rep_feature, origin_coord, origin_strength, rep_index,
                            mode=mode, return_parts=return_parts)

    def c0_recover(self, base_logits: Any, rep_feature: torch.Tensor, origin_coord: Any,
                   origin_strength: Any, rep_index: Any, *, mode: Optional[str] = None):
        if self.c0_head is None:
            raise RuntimeError("C0 未启用（config.c0=False）")
        return self.c0_head.recover(base_logits, rep_feature, origin_coord, origin_strength,
                                    rep_index, mode=mode)

    def d2_gate_fn(self, reliability: Any, demand: Any, base_gate: Any,
                   depth_supported: Any, *, return_parts: bool = False):
        if self.d2_gate is None:
            raise RuntimeError("D2 未启用（config.d2=False）")
        return self.d2_gate(reliability, demand, base_gate, depth_supported, return_parts=return_parts)

    def b3_loss(self, student_features: torch.Tensor, *, teacher_features: Any = None,
                graph: Any = None, return_parts: bool = False):
        if self.b3_head is None:
            raise RuntimeError("B3 未启用（config.b3=False）")
        return self.b3_head(student_features, teacher_features=teacher_features, graph=graph,
                            return_parts=return_parts)
