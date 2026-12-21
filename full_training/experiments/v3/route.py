"""V3 残余错误交叉、可作用切片、理想修正空间 U 与下一次训练/放弃理由。

口径（《02_采集与评测协议》§4--§5、《01_八次探索与方法卡》§1--§2、``v3_protocol.json``）：

- 只对**当前模型（正常 clean、原点全场）的错点**记录 A/B/C/D 四位及观测有效位：
  A 图像细节（可靠近深度异类混合块且合法可见）；B 盲区语义（六路天然不可见且 ≥30 m）；
  C 几何（关图与正常均错且真实父格同帧多子异类）；D 视觉误伤（同权重禁用修正时对、
  开启时错）。每点只有一个 ``(known_bits, hit_bits)`` 交叉格，``hit_bits ⊆ known_bits``；
  边际允许重叠，交叉格不重计。缺证据的位记 unknown，不按负例/零填。
- D 的 ``none`` 代理必须单独命名为 ``D_none_proxy``，绝不混入 D 正位、四格或 U。
- 附加切片：``C0``（原始 5cm 已合并）、``Z``（D 中有深度支持且 gap>τ）、
  ``temporary_dropout``（临时掉线）、``visible_fragmentation``（可见碎裂）。
  它们独立统计，不与 A/B/C/D 混和相加。
- 每个可作用切片的错分矩阵 S 仅有非对角项；全场矩阵 M；
  ``M' = M − S + diag(rowSum(S))``，``U = mIoU(M') − mIoU(M)``（pp，精确有理数比较）。
  U 是“无新增误伤的乐观量”，不同切片不可相加。
- 切片触发线（全部满足）：有对应错点的场景数 ≥10；可作用错点 ≥1,000；
  单场景份额严格 <50%（不占其错点的 50% 以上）；``U ≥ 0.20 pp``。
  U 与场景支持统一取全量流式重放的全场；缺深度/父链/干预证据记 unknown，不按零填。
- 只保存整数矩阵、计数、场景计数、机制读数与固定路由建议；不保存逐点类别/概率。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
import json

import numpy as np

from .pairing import (
    CLASS_NAMES, CLASSES, PairingError, as_count_matrix, check_labels, check_predictions,
    matrix_from_predictions, miou_fraction,
)
from .decision import load_protocol

SCHEMA = "v3_residuals_v1"
SIGNALS = ("A", "B", "C", "D")
BIT_INDEX = {name: index for index, name in enumerate(SIGNALS)}
EXTRA_SLICES = ("C0", "Z", "temporary_dropout", "visible_fragmentation", "D_none_proxy")
ALL_SLICES = SIGNALS + EXTRA_SLICES
SLICE_ALIASES = {
    "D_none_proxy": "D_none_proxy",
    "none_proxy": "D_none_proxy",
    "D_proxy": "D_none_proxy",
    "D_proxy_none": "D_none_proxy",
}
TEACHER_MIN_SCENES = 10
TEACHER_MIN_ANCHORS = 1000

RESIDUAL_COLUMNS = (
    "row_kind", "slice", "known_bits", "hit_bits", "unknown_bits", "known_mask", "hit_mask",
    "error_points", "error_share", "errors", "actionable_errors", "known_errors",
    "unknown_errors", "scene_count", "max_scene_share", "max_scene_token",
    "U_pp", "U_exact_pp", "scenes_ok", "actionable_ok", "concentration_ok", "oracle_ok",
    "triggered", "mechanism_readings", "next_training", "abandon_reason",
)


class ResidualError(ValueError):
    """残余证据不合法（位掩码越界、命中落在正确点、S 非法等）。"""


class RouteError(ValueError):
    """路由/触发线参数不合法。"""


def _bits(mask):
    mask = int(mask)
    return "".join(name for name, bit in BIT_INDEX.items() if mask & (1 << bit))


def _bool_mask(values, n, name):
    array = np.asarray(values)
    if array.shape != (n,):
        raise ResidualError(f"{name} 形状必须是 ({n},)，实际 {array.shape}")
    if array.dtype.kind == "b":
        return array.astype(bool, copy=True)
    if array.dtype.kind not in "iu":
        raise ResidualError(f"{name} 必须是布尔或 0/1 整数，实际 dtype={array.dtype}")
    if bool(((array != 0) & (array != 1)).any()):
        raise ResidualError(f"{name} 只能是布尔或 0/1")
    return array.astype(bool, copy=True)


def _normalize_bits(values, n, name):
    """接受 (N,4) 布尔/0-1 数组（列序 A,B,C,D）或 (N,) 的 0..15 位掩码，返回 uint8 掩码。"""
    array = np.asarray(values)
    if array.shape == (n, 4):
        if array.dtype.kind not in "bui" and not (array.dtype.kind == "i"):
            raise ResidualError(f"{name} 必须是布尔或 0/1 数组，实际 dtype={array.dtype}")
        if bool(((array != 0) & (array != 1)).any()):
            raise ResidualError(f"{name} 只能是布尔或 0/1")
        weights = np.array([1, 2, 4, 8], dtype=np.uint8)
        return (array.astype(np.uint8) * weights).sum(axis=1).astype(np.uint8)
    if array.shape == (n,):
        if array.dtype.kind not in "iu":
            raise ResidualError(f"{name} 位掩码必须是整数 0..15，实际 dtype={array.dtype}")
        if bool(((array < 0) | (array > 15)).any()):
            raise ResidualError(f"{name} 位掩码超出 0..15")
        return array.astype(np.uint8, copy=True)
    raise ResidualError(f"{name} 形状必须是 ({n},) 或 ({n}, 4)，实际 {array.shape}")


def _normalize_slice_value(value, n, name):
    """规范化附加切片证据为 (known, hit) 两个布尔数组。"""
    known = hit = None
    if isinstance(value, Mapping):
        if "hit" not in value or value["hit"] is None:
            raise ResidualError(f"切片 {name} 的映射缺少 hit")
        hit = _bool_mask(value["hit"], n, f"{name}.hit")
        known = (_bool_mask(value["known"], n, f"{name}.known")
                 if value.get("known") is not None else hit.copy())
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        known = _bool_mask(value[0], n, f"{name}.known")
        hit = _bool_mask(value[1], n, f"{name}.hit")
    else:
        hit = _bool_mask(value, n, f"{name}.hit")
        known = hit.copy()
    if bool((hit & ~known).any()):
        raise ResidualError(f"切片 {name} 有命中位但观测有效位为假：hit 必须是 known 的子集")
    return known, hit


def _canonical_slice(name):
    text = str(name)
    return SLICE_ALIASES.get(text, text)


# ---------------------------------------------------------------- U 与触发线
def oracle_corrected_matrix(full_matrix, error_matrix, *, name="error_matrix"):
    """``M' = M − S + diag(rowSum(S))``；S 必须非负、对角线为 0、且是 M 的子计数。"""
    matrix = as_count_matrix(full_matrix, "full_matrix")
    try:
        errors = as_count_matrix(error_matrix, name)
    except PairingError as error:
        raise ResidualError(str(error)) from error
    if bool(np.any(np.diagonal(errors) != 0)):
        raise ResidualError(f"{name} 只能含非对角错分项；对角线必须为 0")
    if bool(np.any(errors > matrix)):
        raise ResidualError(f"{name} 不是全场矩阵的错误子集（存在 S>M 的格子）")
    row_sum = errors.sum(axis=1)
    corrected = matrix - errors
    corrected[np.arange(CLASSES), np.arange(CLASSES)] += row_sum
    if not np.array_equal(corrected.sum(axis=1), matrix.sum(axis=1)):
        raise AssertionError("理想修正不得改变真值类别支持")
    if bool((corrected < 0).any()):
        raise AssertionError("理想修正后出现负计数")
    return corrected.astype(np.int64)


def oracle_gain_pp(full_matrix, error_matrix):
    """理想修正空间 U = mIoU(M') − mIoU(M)，单位 pp，返回精确 ``Fraction``。"""
    matrix = as_count_matrix(full_matrix, "full_matrix")
    corrected = oracle_corrected_matrix(matrix, error_matrix)
    return miou_fraction(corrected) - miou_fraction(matrix)


def slice_statistics(full_matrix, error_matrix, scene_counts, *, protocol=None):
    """由全场矩阵 M、可作用切片错分矩阵 S、逐场景可作用数计算 U 与触发线。

    ``scene_counts``：``{scene_token: 该场景可作用错点数}``；可作用总数必须与 S 总和一致。
    返回含精确/浮点 U、场景数、最大场景份额、四项检查与 ``triggered``。
    """
    protocol = load_protocol(protocol)
    route = protocol.get("route") or {}
    matrix = as_count_matrix(full_matrix, "full_matrix")
    try:
        errors = as_count_matrix(error_matrix, "error_matrix")
    except PairingError as error:
        raise ResidualError(str(error)) from error
    if bool(np.any(np.diagonal(errors) != 0)):
        raise ResidualError("error_matrix 只能含非对角项；对角线必须为 0")
    if bool(np.any(errors > matrix)):
        raise ResidualError("error_matrix 不是全场矩阵 M 的错误子集")
    actionable = int(errors.sum())
    counts = {}
    for token, value in dict(scene_counts or {}).items():
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise RouteError(f"场景 {token!r} 可作用数不是整数") from error
        if number < 0:
            raise RouteError(f"场景 {token!r} 可作用数为负")
        if number > 0:
            counts[str(token)] = number
    if sum(counts.values()) != actionable:
        raise RouteError(
            f"逐场景可作用数之和 {sum(counts.values())} 与 S 总和 {actionable} 不一致")
    scenes_min = int(route.get("slice_scenes_min", 10))
    errors_min = int(route.get("actionable_errors_min", 1000))
    share_limit = Fraction(str(route.get("max_scene_share", 0.5)))
    oracle_min = Fraction(str(route.get("oracle_min_pp", 0.2)))
    gain = oracle_gain_pp(matrix, errors)
    if actionable > 0:
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        max_token, max_count = ranked[0]
        max_share = Fraction(max_count, actionable)
        max_share_float = float(max_share)
    else:
        max_token, max_count, max_share, max_share_float = None, 0, None, None
    scene_count = len(counts)
    checks = {
        "scenes_ok": bool(scene_count >= scenes_min),
        "actionable_ok": bool(actionable >= errors_min),
        "concentration_ok": bool(max_share is not None and max_share < share_limit),
        "oracle_ok": bool(gain >= oracle_min),
    }
    return {
        "actionable_errors": actionable,
        "scene_count": scene_count,
        "scene_counts": {token: counts[token] for token in sorted(counts)},
        "max_scene_count": int(max_count),
        "max_scene_token": max_token,
        "max_scene_share": max_share_float,
        "max_scene_share_exact": (str(max_share) if max_share is not None else None),
        "U_pp": float(gain),
        "U_exact_pp": str(gain),
        "error_matrix": errors,
        "checks": checks,
        "triggered": bool(all(checks.values())),
        "thresholds": {
            "slice_scenes_min": scenes_min,
            "actionable_errors_min": errors_min,
            "max_scene_share": float(share_limit),
            "max_scene_share_rule": "strictly_less_than",
            "oracle_min_pp": float(oracle_min),
            "oracle_rule": "greater_or_equal",
        },
    }


def _trigger_failures(stats):
    checks = stats["checks"]
    failures = []
    thresholds = stats["thresholds"]
    if not checks["scenes_ok"]:
        failures.append(f"有错场景 {stats['scene_count']} < {thresholds['slice_scenes_min']}")
    if not checks["actionable_ok"]:
        failures.append(f"可作用错点 {stats['actionable_errors']} < {thresholds['actionable_errors_min']}")
    if not checks["concentration_ok"]:
        share = stats["max_scene_share"]
        failures.append("单场景份额 " + ("null" if share is None else f"{share:.4f}")
                        + f" 未严格小于 {thresholds['max_scene_share']:.2f}")
    if not checks["oracle_ok"]:
        failures.append(f"U={stats['U_pp']:.4f} pp < {thresholds['oracle_min_pp']:.2f} pp")
    return failures


# ---------------------------------------------------------------- 机制读数与固定路由
def teacher_availability_status(availability):
    """B3 教师可用性：训练侧至少 10 场景各有可用锚点，总计 ≥1,000 个有 ≥2 候选的锚点。"""
    if not isinstance(availability, Mapping):
        return {"available": False, "ok": False, "missing": True,
                "reason": "未提供教师可用性读数（train_anchor_scenes / anchor_pairs_with_ge2_candidates）"}
    scenes_raw = availability.get("train_anchor_scenes",
                                  availability.get("scenes", availability.get("anchor_scenes")))
    anchors_raw = availability.get("anchor_pairs_with_ge2_candidates",
                                   availability.get("anchors",
                                                    availability.get("anchor_pairs", availability.get("pairs"))))
    try:
        scenes = int(scenes_raw) if scenes_raw is not None else 0
        anchors = int(anchors_raw) if anchors_raw is not None else 0
    except (TypeError, ValueError):
        return {"available": True, "ok": False,
                "reason": "教师可用性读数不是整数"}
    reasons = []
    if scenes < TEACHER_MIN_SCENES:
        reasons.append(f"训练侧可用锚点场景 {scenes} < {TEACHER_MIN_SCENES}")
    if anchors < TEACHER_MIN_ANCHORS:
        reasons.append(f"有>=2候选的锚点 {anchors} < {TEACHER_MIN_ANCHORS}")
    return {
        "available": True,
        "ok": bool(not reasons),
        "train_anchor_scenes": scenes,
        "anchor_pairs_with_ge2_candidates": anchors,
        "required": {"train_anchor_scenes_min": TEACHER_MIN_SCENES,
                     "anchor_pairs_with_ge2_candidates_min": TEACHER_MIN_ANCHORS},
        "reason": ("满足 B3 教师可用性" if not reasons else "；".join(reasons)),
    }


def _route_for_slice(name, stats, residual, readouts, teacher, protocol):
    """按方法卡给每个切片固定的下一次训练建议与放弃/不路由理由；不启动作业。"""
    triggered = bool(stats["triggered"])
    failures = _trigger_failures(stats)
    next_training = None
    abandon_reason = None
    notes = []
    hit = stats["actionable_errors"]
    unknown_errors = stats["unknown_errors"]
    by_name = readouts.get(name) if isinstance(readouts.get(name), Mapping) else {}
    if name == "A":
        if triggered:
            ratio = readouts.get("block_vector_identical_ratio",
                                 by_name.get("block_vector_identical_ratio"))
            if ratio is None:
                next_training = "E06/I 图像侧候选（先补块内视觉向量同值率读数：>=50% 浅层连续 RGB，<50% I08a/分层语义）"
                notes.append("缺块内同值率读数，不能定向 I 的具体接法")
            else:
                try:
                    ratio_value = float(ratio)
                except (TypeError, ValueError):
                    raise RouteError("block_vector_identical_ratio 必须是数值")
                if ratio_value >= 0.5:
                    next_training = "E06/I：浅层连续 RGB（块内同值率 >=50%）"
                else:
                    next_training = "E06/I：I08a（块内同值率 <50%；若见同类碎裂另按分层语义）"
                notes.append(f"block_vector_identical_ratio={ratio_value:.4f}")
        else:
            abandon_reason = "A 未过触发线：" + "；".join(failures)
    elif name == "B":
        if triggered:
            if teacher["ok"]:
                next_training = "E08/B3：盲区语义教师关系蒸馏（冻结教师；2m 内 2–8 个不同格邻点；温度 0.1、权重 0.1）"
                notes.append(teacher["reason"])
            elif not teacher["available"]:
                next_training = "E08/B3 待核教师可用性（先补训练侧锚点/候选对读数，未满足前不得启动）"
                abandon_reason = "B 过线但教师可用性未提供：" + teacher["reason"]
            else:
                abandon_reason = "B 过线但 B3 教师可用性不足：" + teacher["reason"]
        else:
            abandon_reason = "B 未过触发线：" + "；".join(failures)
    elif name == "C":
        if triggered:
            next_training = "E05/P10c：父子恢复（真实父链；与 C0 比较达线且 U 较大者入选，同值优先 C）"
            notes.append("仅真实父链可过 C 门槛；代理/unknown 不计入")
        else:
            abandon_reason = "C 未过触发线：" + "；".join(failures)
    elif name == "C0":
        if triggered:
            next_training = "E05/C0：原点恢复（5cm 格内已合并；真实原点与逆映射；末层零初始化；与 C 比较 U 取大者，同值优先 C）"
            notes.append("无真实原点回填/逆映射时不得启用 C0")
        else:
            abandon_reason = "C0 未过触发线：" + "；".join(failures)
    elif name == "D":
        if triggered:
            if "Z" in residual.get("slices", {}) and residual["slices"]["Z"]["triggered"]:
                next_training = "E04/F05a-Z：深度间隙拒绝（τ=0.30+0.01z；Z 已过线；还需 d=E02.last−E01.last >= −0.30）"
                notes.append("F05a 晚修正：Z 达线；其他结构或非 F05a 走 D2/关闭写入定位")
            else:
                next_training = "D 专项：晚修正结构测 D2 可靠性×需求门，或关闭写入回放定位；F05a 先看 Z 是否达线"
                notes.append("D 达线但 Z 未达线：不据此选 F05a-Z")
        else:
            abandon_reason = "D 未过触发线：" + "；".join(failures)
    elif name == "Z":
        if triggered:
            next_training = "E04/F05a-Z：深度间隙拒绝（需同时 D 达线与 d>=-0.30；τ=0.30+0.01z）"
        else:
            abandon_reason = "Z 未过触发线：" + "；".join(failures)
    elif name == "temporary_dropout":
        if triggered:
            next_training = "E08/F07a：训练视角掉线（Mix3D 前 k~U{0..6} 无放回保留；还须同权重 only_front 或 none 较 clean 下降>=0.50pp 且同工况 best 也下降）"
        else:
            abandon_reason = "临时掉线未过触发线：" + "；".join(failures)
    elif name == "visible_fragmentation":
        if triggered:
            next_training = "E06/I：分层语义（24 块末层供 40cm、12 块供 5cm；先做同宽 [R,R] 对照）"
        else:
            abandon_reason = "可见碎裂未过触发线：" + "；".join(failures)
    elif name == "D_none_proxy":
        abandon_reason = ("D_none_proxy 为 none 条件的较弱代理，不是直接关残差：单独命名，"
                          "不计入 D 正位/四格/U，不单独据此选 D2 或宣称误伤")
        notes.append("代理切片触发=" + ("true" if triggered else "false"))
    if unknown_errors:
        notes.append(f"该切片证据未知的错误点 {unknown_errors} 个，未按零/负例填")
    mechanism = {
        "slice": name,
        "hit_errors": int(hit),
        "known_errors": int(stats["known_errors"]),
        "unknown_errors": int(unknown_errors),
        "readouts": dict(by_name) if by_name else None,
    }
    if name == "B":
        mechanism["teacher_availability"] = teacher
    if name == "D":
        proxy = residual.get("slices", {}).get("D_none_proxy", {})
        mechanism["none_proxy_errors"] = int(proxy.get("actionable_errors", 0))
        mechanism["note"] = "none 代理单独命名，不计入 D 正位、四格或 U"
    if name == "A":
        ratio = readouts.get("block_vector_identical_ratio",
                             by_name.get("block_vector_identical_ratio"))
        mechanism["block_vector_identical_ratio"] = ratio
    if name == "C":
        mechanism["parent_chain"] = "仅真实父链命中计入；缺失/代理记 unknown"
    return {
        "next_training": next_training,
        "abandon_reason": abandon_reason,
        "route_notes": notes,
        "mechanism_readings": mechanism,
    }


# ---------------------------------------------------------------- 残余累计器
class ResidualAccumulator:
    """逐帧累计当前模型错点的四类交叉、unknown 覆盖与各切片 S/场景计数。"""

    def __init__(self, *, protocol=None):
        self.protocol = load_protocol(protocol)
        self.matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
        self.cross = np.zeros((16, 16), dtype=np.int64)  # [known_mask, hit_mask]
        self.n_frames = 0
        self.n_raw = 0
        self.n_valid = 0
        self.n_errors = 0
        self._slices = {
            name: {
                "known": 0,
                "hit": 0,
                "S": np.zeros((CLASSES, CLASSES), dtype=np.int64),
                "scene_counts": {},
                "hit_by_class": np.zeros(CLASSES, dtype=np.int64),
            }
            for name in ALL_SLICES
        }
        self._evidence_seen = set()

    def _accumulate_slice(self, name, known, hit, prediction, error_mask, scene_token, labels):
        """known/hit 为全长布尔数组；只在当前模型错点上累计 known、命中 S 与场景计数。"""
        stats = self._slices[name]
        if bool((hit & ~known).any()):
            raise ResidualError(f"切片 {name} 有命中位但观测有效位为假")
        if bool((hit & ~error_mask).any()):
            raise ResidualError(f"切片 {name} 的命中落在正确点上；切片只对当前模型错点定义")
        known_errors = known & error_mask
        hit_errors = hit & error_mask
        count = int(hit_errors.sum())
        stats["known"] += int(known_errors.sum())
        stats["hit"] += count
        if count:
            t = labels[hit_errors]
            p = prediction[hit_errors]
            stats["S"] += np.bincount(CLASSES * t + p, minlength=CLASSES * CLASSES).reshape(
                CLASSES, CLASSES)
            stats["hit_by_class"] += np.bincount(t, minlength=CLASSES)
            stats["scene_counts"][scene_token] = stats["scene_counts"].get(scene_token, 0) + count

    def add_frame(self, labels, prediction, known_bits=None, hit_bits=None, *, slices=None,
                  scene_token=None):
        """加入一帧原始点标签/预测与证据位。

        - ``labels``：只允许 0..15 与 -1/255；``prediction``：有效点 0..15。
        - ``known_bits`` / ``hit_bits``：``(N,4)`` 布尔/0-1（列序 A,B,C,D）或 ``(N,)`` 的
          0..15 位掩码；`hit ⊆ known`，正确点不得有 hit。``known_bits=None`` 表示四位全未知。
        - ``slices``：``{切片名: (known, hit) | {"known":..., "hit":...} | hit数组}``；
          允许 C0/Z/temporary_dropout/visible_fragmentation/D_none_proxy。
        - ``scene_token``：必填；用于“有错场景数”和“单场景份额”。
        """
        labels = check_labels(labels, "labels")
        try:
            prediction = check_predictions(prediction, labels, "prediction")
        except PairingError as error:
            raise ResidualError(str(error)) from error
        n = int(labels.shape[0])
        if not isinstance(scene_token, str) or not scene_token:
            raise ResidualError("scene_token 必须是非空字符串（场景计数与份额依赖它）")
        known = (_normalize_bits(known_bits, n, "known_bits") if known_bits is not None
                 else np.zeros(n, dtype=np.uint8))
        hit = (_normalize_bits(hit_bits, n, "hit_bits") if hit_bits is not None
               else np.zeros(n, dtype=np.uint8))
        if bool(((hit & ~known) != 0).any()):
            raise ResidualError("hit_bits 必须是 known_bits 的子集；未知位不能同时命中")
        valid = (labels >= 0) & (labels < CLASSES)
        matrix = matrix_from_predictions(prediction, labels)
        error_mask = valid & (prediction != labels)
        # 命中只能落在错点上（known 可以在正确点有值，但只对错点统计）。
        if bool(((hit != 0) & ~error_mask).any()):
            raise ResidualError("hit_bits 在正确点非零；四类残余只对当前模型错点记录")
        self.matrix += matrix
        self.n_frames += 1
        self.n_raw += n
        self.n_valid += int(valid.sum())
        self.n_errors += int(error_mask.sum())
        if bool(error_mask.any()):
            km = known[error_mask]
            hm = hit[error_mask]
            self.cross += np.bincount(16 * km.astype(np.int64) + hm.astype(np.int64),
                                      minlength=256).reshape(16, 16)
        for index, name in enumerate(SIGNALS):
            k_arr = ((known >> index) & 1).astype(bool)
            h_arr = ((hit >> index) & 1).astype(bool)
            self._accumulate_slice(name, k_arr, h_arr, prediction, error_mask,
                                   scene_token, labels)
        if slices is not None:
            if not isinstance(slices, Mapping):
                raise ResidualError("slices 必须是 切片名 -> 证据 的映射")
            for raw_name, value in slices.items():
                name = _canonical_slice(raw_name)
                if name not in EXTRA_SLICES:
                    raise ResidualError(f"未登记的附加切片 {raw_name!r}；允许 {EXTRA_SLICES}")
                self._evidence_seen.add(name)
                k_arr, h_arr = _normalize_slice_value(value, n, name)
                self._accumulate_slice(name, k_arr, h_arr, prediction, error_mask,
                                       scene_token, labels)
        return {
            "n_errors": int(error_mask.sum()),
            "n_valid": int(valid.sum()),
        }

    def result(self, *, readouts=None, teacher_availability=None, protocol=None):
        """生成完整残余交叉、切片统计、机制读数与固定路由建议（JSON 可序列化）。"""
        if self.n_frames == 0:
            raise ResidualError("还没有任何残余帧")
        protocol = load_protocol(protocol if protocol is not None else self.protocol)
        readouts = dict(readouts or {})
        if teacher_availability is None:
            teacher_availability = readouts.get("teacher_availability")
        teacher = teacher_availability_status(teacher_availability)
        errors_total = int(self.n_errors)
        known_counts = {}
        hit_counts = {}
        unknown_counts = {}
        for index, name in enumerate(SIGNALS):
            known_counts[name] = int(self._slices[name]["known"])
            hit_counts[name] = int(self._slices[name]["hit"])
            unknown_counts[name] = errors_total - known_counts[name]
        # 逐点 unknown 覆盖统计（从交叉表已知位推导，不重算逐点）。
        known_masks = np.arange(16)
        unknown_any = 0
        all_known = 0
        no_hit_all_known = 0
        no_hit_any_unknown = 0
        hit_any = 0
        for km in range(16):
            for hm in range(16):
                count = int(self.cross[km, hm])
                if count == 0:
                    continue
                if hm != 0:
                    hit_any += count
                if km == 15:
                    all_known += count
                    if hm == 0:
                        no_hit_all_known += count
                else:
                    unknown_any += count
                    if hm == 0:
                        no_hit_any_unknown += count
        slices_result = {}
        for name in ALL_SLICES:
            raw = self._slices[name]
            try:
                stats = slice_statistics(self.matrix, raw["S"], raw["scene_counts"], protocol=protocol)
            except (ResidualError, RouteError) as error:
                raise ResidualError(f"切片 {name} 的统计与全场矩阵不一致：{error}") from error
            hit = int(stats["actionable_errors"])
            known = int(raw["known"])
            if known < hit:
                raise AssertionError("切片 known 数不能小于 hit 数")
            scene_counts = stats["scene_counts"]
            base = {
                "slice": name,
                "kind": ("signal" if name in SIGNALS else "auxiliary"),
                "bit_index": (BIT_INDEX.get(name)),
                "hit_errors": hit,
                "actionable_errors": hit,
                "known_errors": known,
                "unknown_errors": int(errors_total - known),
                "scene_count": int(stats["scene_count"]),
                "scene_counts": scene_counts,
                "max_scene_count": int(stats["max_scene_count"]),
                "max_scene_token": stats["max_scene_token"],
                "max_scene_share": stats["max_scene_share"],
                "max_scene_share_exact": stats["max_scene_share_exact"],
                "U_pp": stats["U_pp"],
                "U_exact_pp": stats["U_exact_pp"],
                "checks": stats["checks"],
                "triggered": bool(stats["triggered"]),
                "thresholds": stats["thresholds"],
                "error_matrix": [[int(v) for v in row] for row in stats["error_matrix"].tolist()],
                "S": [[int(v) for v in row] for row in stats["error_matrix"].tolist()],
                "hit_by_class": [int(v) for v in raw["hit_by_class"].tolist()],
            }
            slices_result[name] = base
        # 路由：先生成各切片（Z 已在上方），再填充机制读数/建议。
        residual_view = {"slices": slices_result, "readouts": readouts}
        for name in ALL_SLICES:
            entry = slices_result[name]
            routed = _route_for_slice(name, entry, residual_view, readouts, teacher, protocol)
            entry["mechanism_readings"] = routed["mechanism_readings"]
            entry["next_training"] = routed["next_training"]
            entry["abandon_reason"] = routed["abandon_reason"]
            entry["route_notes"] = routed["route_notes"]
            entry["route_eligible"] = name != "D_none_proxy"
        rows = []
        for km in range(16):
            for hm in range(16):
                count = int(self.cross[km, hm])
                if not count:
                    continue
                rows.append({
                    "row_kind": "cross",
                    "slice": "",
                    "known_bits": _bits(km),
                    "hit_bits": _bits(hm),
                    "unknown_bits": _bits((~km) & 15),
                    "known_mask": int(km),
                    "hit_mask": int(hm),
                    "error_points": count,
                    "error_share": count / errors_total,
                    "errors": None,
                    "actionable_errors": None,
                    "known_errors": None,
                    "unknown_errors": None,
                    "scene_count": None,
                    "max_scene_share": None,
                    "max_scene_token": None,
                    "U_pp": None,
                    "U_exact_pp": None,
                    "scenes_ok": None,
                    "actionable_ok": None,
                    "concentration_ok": None,
                    "oracle_ok": None,
                    "triggered": None,
                    "mechanism_readings": "",
                    "next_training": None,
                    "abandon_reason": None,
                })
        for name in SIGNALS:
            unknown = int(unknown_counts[name])
            rows.append({
                "row_kind": "unknown",
                "slice": name,
                "known_bits": "",
                "hit_bits": "",
                "unknown_bits": name,
                "known_mask": None,
                "hit_mask": None,
                "error_points": unknown,
                "error_share": (unknown / errors_total) if errors_total else None,
                "errors": None, "actionable_errors": None, "known_errors": None,
                "unknown_errors": None, "scene_count": None, "max_scene_share": None,
                "max_scene_token": None, "U_pp": None, "U_exact_pp": None,
                "scenes_ok": None, "actionable_ok": None, "concentration_ok": None,
                "oracle_ok": None, "triggered": None, "mechanism_readings": "",
                "next_training": None, "abandon_reason": None,
            })
        for label, count in (("ANY_UNKNOWN", unknown_any), ("ALL_KNOWN", all_known)):
            rows.append({
                "row_kind": "unknown_coverage", "slice": label,
                "known_bits": "", "hit_bits": "", "unknown_bits": "",
                "known_mask": None, "hit_mask": None,
                "error_points": int(count),
                "error_share": (int(count) / errors_total) if errors_total else None,
                "errors": None, "actionable_errors": None, "known_errors": None,
                "unknown_errors": None, "scene_count": None, "max_scene_share": None,
                "max_scene_token": None, "U_pp": None, "U_exact_pp": None,
                "scenes_ok": None, "actionable_ok": None, "concentration_ok": None,
                "oracle_ok": None, "triggered": None, "mechanism_readings": "",
                "next_training": None, "abandon_reason": None,
            })
        for name in ALL_SLICES:
            entry = slices_result[name]
            checks = entry["checks"]
            rows.append({
                "row_kind": "slice",
                "slice": name,
                "known_bits": (name if name in SIGNALS else ""),
                "hit_bits": (name if name in SIGNALS else ""),
                "unknown_bits": "",
                "known_mask": ((1 << BIT_INDEX[name]) if name in SIGNALS else None),
                "hit_mask": ((1 << BIT_INDEX[name]) if name in SIGNALS else None),
                "error_points": entry["hit_errors"],
                "error_share": (entry["hit_errors"] / errors_total) if errors_total else None,
                "errors": entry["hit_errors"],
                "actionable_errors": entry["actionable_errors"],
                "known_errors": entry["known_errors"],
                "unknown_errors": entry["unknown_errors"],
                "scene_count": entry["scene_count"],
                "max_scene_share": entry["max_scene_share"],
                "max_scene_token": entry["max_scene_token"],
                "U_pp": entry["U_pp"],
                "U_exact_pp": entry["U_exact_pp"],
                "scenes_ok": checks["scenes_ok"],
                "actionable_ok": checks["actionable_ok"],
                "concentration_ok": checks["concentration_ok"],
                "oracle_ok": checks["oracle_ok"],
                "triggered": entry["triggered"],
                "mechanism_readings": json.dumps(entry["mechanism_readings"], ensure_ascii=False,
                                                 sort_keys=True, separators=(",", ":")),
                "next_training": entry["next_training"],
                "abandon_reason": entry["abandon_reason"],
            })
        recommendations = []
        for name in ALL_SLICES:
            entry = slices_result[name]
            recommendations.append({
                "slice": name,
                "kind": entry["kind"],
                "triggered": entry["triggered"],
                "U_pp": entry["U_pp"],
                "actionable_errors": entry["actionable_errors"],
                "scene_count": entry["scene_count"],
                "max_scene_share": entry["max_scene_share"],
                "route_eligible": entry["route_eligible"],
                "next_training": entry["next_training"],
                "abandon_reason": entry["abandon_reason"],
            })
        return {
            "schema": SCHEMA,
            "model_scope": "current_model_clean_full_field_original_points",
            "n_frames": int(self.n_frames),
            "n_raw": int(self.n_raw),
            "n_valid": int(self.n_valid),
            "n_errors": errors_total,
            "error_rate": (errors_total / int(self.n_valid)) if self.n_valid else None,
            "matrix": [[int(v) for v in row] for row in self.matrix.tolist()],
            "cross": [[int(v) for v in row] for row in self.cross.tolist()],
            "known_counts": known_counts,
            "hit_counts": hit_counts,
            "unknown_counts": unknown_counts,
            "unknown_coverage": {
                "any_unknown": int(unknown_any),
                "all_known": int(all_known),
                "any_unknown_share": (unknown_any / errors_total) if errors_total else None,
                "hit_any": int(hit_any),
            },
            "unexplained": {
                "confirmed_all_known_no_hit": int(no_hit_all_known),
                "possible_no_hit_with_unknown": int(no_hit_any_unknown),
            },
            "slices": slices_result,
            "rows": rows,
            "route": {
                "recommendations": recommendations,
                "next_training": [item for item in recommendations
                                  if item["triggered"] and item["next_training"]
                                  and item["route_eligible"] and not item["abandon_reason"]],
                "notes": [
                    "固定规则只给候选与放弃理由；是否启动训练由主流程按名额、触发与授权决定",
                    "U 是理想修正的乐观上界，不同切片不能相加；探索触发线不是显著性检验",
                    "D_none_proxy 为较弱代理，单独命名，不计入 D 正位/四格/U",
                ],
            },
            "readouts": readouts,
            "teacher_availability": teacher,
        }


def residuals_from_frames(frames, *, protocol=None, readouts=None, teacher_availability=None):
    """一次配对残余帧序列：每帧映射含 labels/prediction/scene_token 及可选位/切片证据。"""
    accumulator = ResidualAccumulator(protocol=protocol)
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise ResidualError(f"第 {index} 帧必须是映射")
        if "labels" not in frame or "prediction" not in frame:
            raise ResidualError(f"第 {index} 帧缺 labels 或 prediction")
        accumulator.add_frame(
            frame["labels"], frame["prediction"],
            known_bits=frame.get("known_bits"), hit_bits=frame.get("hit_bits"),
            slices=frame.get("slices"), scene_token=frame.get("scene_token"))
    return accumulator.result(readouts=readouts, teacher_availability=teacher_availability,
                              protocol=protocol)


def summarize_route(residual_result):
    """从残余结果提取简洁路由摘要（不改结果，不启动任何作业）。"""
    route = residual_result.get("route") or {}
    return {
        "next_training": [{"slice": item["slice"], "candidate": item["next_training"],
                           "U_pp": item["U_pp"]} for item in route.get("next_training", [])],
        "abandoned": {item["slice"]: item["abandon_reason"] for item in route.get("recommendations", [])
                      if item.get("abandon_reason")},
        "notes": list(route.get("notes", [])),
    }


__all__ = [
    "SCHEMA", "SIGNALS", "EXTRA_SLICES", "ALL_SLICES", "RESIDUAL_COLUMNS", "ResidualError",
    "RouteError", "oracle_corrected_matrix", "oracle_gain_pp", "slice_statistics",
    "teacher_availability_status", "ResidualAccumulator", "residuals_from_frames",
    "summarize_route",
]
