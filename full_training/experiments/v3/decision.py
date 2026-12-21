"""V3 决策规则：精度晋级、专项保留、退回、无效；场景分组、留一、配对重采样与预算。

口径（《第三版实验方案》§3、《02_采集与评测协议》§5、``v3_protocol.json``）：

- 候选 C、直接参照 R。``L = C.last.clean − R.last.clean``，
  ``B = C.best.clean − R.best.clean``，单位 pp；全部按**未舍入精确有理数**比较。
- 先查资格（无效）：错权重、少帧、真值/点序不齐、固定区漏计、无图回退失效、
  非有限、新模块完全没生效。无效不是负结果，停止该项结论。
- 精度晋级：``L ≥ +0.20`` 且 ``B > 0``；last 留一最小差 ``> 0``；
  五组场景至少三组为正；通过重点类保护。若直接参照不是 D0，还须对原 D0
  满足完全相同的规则；组合项还须对已登记的最强组成项通过。
- 专项保留：未晋级；``L,B ≥ −0.30``；``only_front`` 或 ``none`` 同一工况
  last ``≥ +0.50`` 且 best ``> 0``；该工况留一最小 ``> 0``、至少三组为正，
  且无重点类保护触发。只记缺图专项，不替换主模型。
- 退回：其余情况。保留参照，不新增探索，无第九次训练。
- 重点类：``truck, bicycle, traffic_cone, sidewalk, pedestrian, motorcycle,
  construction_vehicle``。某类真值覆盖 ≥10 场景，且 last 与 best 两种权重的
  该类全场 IoU 都下降 ≥1.00 pp 时，阻断默认晋级，单列权衡。
- 五组：场景 token 排序后，用**独立**的 NumPy PCG64(20261101) 生成器重置后
  排列，依次分 5 组各 30 个；各组先汇总矩阵再算差。
- 配对区间：另一个独立 PCG64(20261101) 抽样器，每次有放回抽 150 个场景，
  参照与候选共享同一组索引，2,000 次取 2.5/97.5 百分位；留一直接从总矩阵
  减对应场景矩阵。区间含零只标探索性，不是显著性检验。
- 决策只读已完成的评测回执，不调参、不启动作业、不修改任何权重或数据。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
import copy
import json
from pathlib import Path
import re

import numpy as np

from .pairing import (
    CLASS_NAMES, CLASSES, PairingError, as_count_matrix, miou_fraction, matrix_metrics,
)

SCHEMA = "v3_decision_v1"
PROTOCOL_PATH = Path(__file__).resolve().with_name("v3_protocol.json")
OUTCOME_LABELS_ZH = {
    "promote": "晋级",
    "special": "专项保留",
    "return": "退回",
    "invalid": "无效",
}
MAIN_CONDITIONS = ("clean", "only_front", "none")
ROLES = ("last", "best")
SEEDS = (24549500, 24549501)

#: 资格检查项（键名用于 validity 传参 / failed_checks / 说明文档）。
ELIGIBILITY_CHECKS = {
    "weight_valid": "权重可读、哈希/角色/协议元数据一致",
    "truth_order_aligned": "真值、原点行号与固定分区逐点对齐",
    "region_partition_complete": "front/other/outside 固定区矩阵相加等于全场",
    "none_fallback_ok": "无图回退有效",
    "finite": "指标、损失与权重全部有限",
    "module_effective": "新模块不是完全未生效",
    "frames_complete": "150 场景 / 6,019 帧完整",
    "truth_support_aligned": "同场景真值类别支持一致",
}


class DecisionError(ValueError):
    """决策输入不合法到无法计算；带稳定错误码。资格失败通常返回 ``invalid`` 而非抛异常。"""

    def __init__(self, code, message):
        self.code = str(code)
        super().__init__(f"{self.code}: {message}")


def load_protocol(protocol=None):
    """读取协议；接受 None / 路径 / 已解析映射，返回副本，不就地修改。"""
    if protocol is None:
        return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if isinstance(protocol, (str, Path)):
        return json.loads(Path(protocol).read_text(encoding="utf-8"))
    if isinstance(protocol, Mapping):
        return copy.deepcopy(dict(protocol))
    raise DecisionError("protocol_invalid", "protocol 必须是 None、路径或映射")


def _frac(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    if isinstance(value, float):
        if not np.isfinite(value):
            raise DecisionError("non_finite", f"非有限数值：{value!r}")
        return Fraction(str(value))
    return Fraction(str(value))


def _exact_str(value):
    return str(Fraction(value))


def _f(value):
    """Fraction -> 有限 float（规范化 -0.0）。"""
    number = float(value)
    if not np.isfinite(number):
        raise DecisionError("non_finite", f"非有限数值：{number!r}")
    return 0.0 if number == 0 else number


def _protocol_parts(protocol):
    protocol = load_protocol(protocol)
    selection = protocol.get("selection") or {}
    route = protocol.get("route") or {}
    budget = protocol.get("budget") or {}
    data = protocol.get("data") or {}
    train = protocol.get("train") or {}
    return protocol, selection, route, budget, data, train


# ---------------------------------------------------------------- 评测回执读取
_RECORD_HINT_KEYS = (
    "scene_matrices", "matrices", "scene_confusion", "matrix", "run_id", "role",
    "output_head", "frames", "scene_ids", "scene_tokens", "seed", "protocol_hash",
)


def _get_field(record, *names, default=None):
    for name in names:
        if isinstance(record, Mapping):
            if name in record and record[name] is not None:
                return record[name]
        else:
            if hasattr(record, name):
                value = getattr(record, name)
                if value is not None:
                    return value
    return default


def _is_record_mapping(value):
    return isinstance(value, Mapping) and any(key in value for key in _RECORD_HINT_KEYS)


def _record_view(record, *, default_role=None, default_condition=None, default_tta=None):
    """把 EvalRecord / 映射规范成决策内部视图；只做格式转换，身份冲突留给 decide 报无效。"""
    if record is None:
        raise DecisionError("record_missing", "缺少评测回执")
    raw_scene = _get_field(record, "scene_matrices", "matrices", "scene_confusion")
    if raw_scene is None:
        raise DecisionError("scene_matrices_missing", "评测回执缺少逐场景 16x16 混淆矩阵")
    try:
        if isinstance(raw_scene, Mapping):
            scene_ids = [str(token) for token in raw_scene.keys()]
            matrices = tuple(as_count_matrix(raw_scene[token], f"scene_matrix[{token}]")
                             for token in raw_scene.keys())
        else:
            raw_ids = _get_field(record, "scene_ids", "scene_tokens", "scenes")
            if raw_ids is None or isinstance(raw_ids, (str, bytes, int, np.integer)):
                raise DecisionError("scene_ids_missing", "逐场景矩阵是序列，但缺少同序 scenes/token 列表")
            scene_ids = [str(token) for token in raw_ids]
            raw_list = list(raw_scene)
            if len(scene_ids) != len(raw_list):
                raise DecisionError(
                    "scene_ids_length_mismatch",
                    f"场景 token 数 {len(scene_ids)} 与场景矩阵数 {len(raw_list)} 不一致")
            matrices = tuple(as_count_matrix(item, f"scene_matrix[{index}]")
                             for index, item in enumerate(raw_list))
    except PairingError as error:
        raise DecisionError("matrix_invalid", str(error)) from error
    if len(scene_ids) == 0:
        raise DecisionError("scene_matrices_empty", "逐场景矩阵为空")
    if len(set(scene_ids)) != len(scene_ids):
        raise DecisionError("scene_ids_duplicate", "场景 token 重复，无法一一对应")
    summed = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    for matrix in matrices:
        summed += matrix
    supplied = _get_field(record, "matrix", "confusion")
    if supplied is not None:
        try:
            supplied_matrix = as_count_matrix(supplied, "matrix")
        except PairingError as error:
            raise DecisionError("matrix_invalid", str(error)) from error
        if not np.array_equal(summed, supplied_matrix):
            raise DecisionError("matrix_sum_mismatch", "全场矩阵与逐场景矩阵之和逐项不一致")

    scene_frames_raw = _get_field(record, "scene_frames", "frame_count")
    scene_frames = None
    if scene_frames_raw is not None:
        if isinstance(scene_frames_raw, Mapping):
            if set(map(str, scene_frames_raw.keys())) != set(scene_ids):
                raise DecisionError("scene_frames_mismatch", "scenes 与帧数映射的场景集合不同")
            values = [scene_frames_raw.get(token, scene_frames_raw.get(str(token)))
                      for token in scene_ids]
            if any(value is None for value in values):
                raise DecisionError("scene_frames_mismatch", "帧数映射缺少场景")
            raw_values = values
        else:
            raw_values = list(scene_frames_raw)
            if len(raw_values) != len(scene_ids):
                raise DecisionError("scene_frames_mismatch", "逐场景帧数与场景数不一致")
        try:
            scene_frames = tuple(int(value) for value in raw_values)
        except (TypeError, ValueError) as error:
            raise DecisionError("scene_frames_invalid", f"逐场景帧数不是整数：{error}") from error
        if any(value < 0 for value in scene_frames):
            raise DecisionError("scene_frames_invalid", "逐场景帧数不能为负")

    frames_raw = _get_field(record, "frames", "num_frames")
    frames = None
    if frames_raw is not None:
        try:
            frames = int(frames_raw)
        except (TypeError, ValueError) as error:
            raise DecisionError("frames_invalid", f"frames 不是整数：{error}") from error

    role = _get_field(record, "role", default=default_role)
    condition = _get_field(record, "condition", default=default_condition)
    tta = _get_field(record, "tta", "test_aug_count", default=default_tta)
    try:
        tta = int(tta) if tta is not None else None
    except (TypeError, ValueError) as error:
        raise DecisionError("tta_invalid", f"tta 不是整数：{error}") from error
    seed_raw = _get_field(record, "seed", default=None)
    if seed_raw is None:
        nested_protocol = _get_field(record, "protocol", default=None)
        if isinstance(nested_protocol, Mapping):
            seed_raw = nested_protocol.get("seed")
            if seed_raw is None and isinstance(nested_protocol.get("protocol"), Mapping):
                seed_raw = nested_protocol["protocol"].get("seed")
    seed = None
    if seed_raw is not None:
        try:
            seed = int(seed_raw)
        except (TypeError, ValueError):
            seed = None
    regions = _get_field(record, "regions", "region_matrices", default=None)
    if isinstance(regions, Mapping):
        try:
            regions = {str(name): as_count_matrix(value, f"region[{name}]")
                       for name, value in regions.items()}
        except PairingError as error:
            raise DecisionError("region_invalid", str(error)) from error
    else:
        regions = None
    view = {
        "run_id": _get_field(record, "run_id", "id", default=None),
        "slot": _get_field(record, "slot", "experiment", default=None),
        "model": _get_field(record, "model", default=None),
        "treatment": _get_field(record, "treatment", default=None),
        "train_view": _get_field(record, "train_view", default=None),
        "role": str(role) if role is not None else None,
        "condition": str(condition) if condition is not None else None,
        "tta": tta,
        "head": str(_get_field(record, "head", "output_head", default="final")),
        "seed": seed,
        "epoch": _get_field(record, "epoch", default=None),
        "weight": _get_field(record, "weight", "weight_path", default=None),
        "weight_hash": _get_field(record, "weight_hash", "weight_sha256", default=None),
        "protocol_hash": _get_field(record, "protocol_hash", default=None),
        "data_manifest_hash": _get_field(record, "data_manifest_hash", default=None),
        "mapping_hash": _get_field(record, "mapping_hash", default=None),
        "frame_hash": _get_field(record, "frame_hash", default=None),
        "aug_hash": _get_field(record, "aug_hash", default=None),
        "scene_ids": tuple(scene_ids),
        "scene_matrices": matrices,
        "matrix": summed,
        "matrix_supplied": supplied is not None,
        "scene_frames": scene_frames,
        "frames": frames,
        "regions": regions,
        "validity_failures": tuple(_get_field(record, "validity_failures", "failed_checks",
                                              default=()) or ()),
        "raw": record,
    }
    for key in ("weight_valid", "finite", "module_effective", "none_fallback_ok",
                "region_partition_complete", "truth_order_aligned", "frames_complete",
                "truth_support_aligned"):
        value = _get_field(record, key, default=None)
        if value is not None:
            view[key] = bool(value)
    flags = _get_field(record, "validity_flags", default=None)
    if isinstance(flags, Mapping):
        for key, value in flags.items():
            if value is not None:
                view[str(key)] = bool(value)
    return view


def _normalize_bundle(bundle, *, default_tta=None):
    """把候选/参照评测束规范成 ``{(role, condition): view}``。

    支持三种写法：
    1. ``{"last": <record>, "best": <record>, ...}``（记录自带 condition，通常为 clean）；
    2. ``{"last": {"clean": <record>, "only_front": <record>, "none": <record>}, "best": {...}}``；
    3. ``{(role, condition): <record>, ...}`` 或记录序列（自带 role/condition）。
    """
    out = {}
    if bundle is None:
        return out

    def add(role, condition, record):
        view = _record_view(record, default_role=role, default_condition=condition,
                            default_tta=default_tta)
        # 键保留调用方声明的角色/工况，便于发现“best 回执放进 last 键”这类角色错配。
        expected_role = role if role is not None else view["role"]
        expected_condition = condition if condition is not None else view["condition"]
        key = (expected_role, expected_condition)
        if key in out:
            raise DecisionError("duplicate_eval", f"同一 (role, condition) 出现多份回执：{key}")
        out[key] = view

    if isinstance(bundle, Mapping):
        for key, value in bundle.items():
            if value is None:
                continue
            if isinstance(key, tuple) and len(key) == 2:
                add(str(key[0]), str(key[1]), value)
            elif key in ROLES:
                if isinstance(value, Mapping) and not _is_record_mapping(value):
                    for condition, record in value.items():
                        if record is not None:
                            add(str(key), str(condition), record)
                else:
                    add(str(key), None, value)
            else:
                raise DecisionError("bundle_key_invalid", f"无法识别的评测束键：{key!r}")
        return out
    if isinstance(bundle, (str, bytes)):
        raise DecisionError("bundle_invalid", "评测束不能是字符串")
    for record in bundle:
        add(None, None, record)
    return out


def _bundle_ids(bundle):
    """提取 run/slot/model 等身份文本，用于 D0 识别与输出。"""
    preferred = bundle.get(("last", "clean")) or bundle.get(("best", "clean"))
    if preferred is None and bundle:
        preferred = next(iter(bundle.values()))
    if preferred is None:
        return {"run_id": None, "slot": None, "model": None, "treatment": None}
    return {key: preferred.get(key) for key in ("run_id", "slot", "model", "treatment")}


_D0_PATTERN = re.compile(r"(?:^|[^a-z0-9])d0(?:[^a-z0-9]|$)")


def _looks_like_d0(bundle):
    ids = _bundle_ids(bundle)
    text = " ".join(str(ids.get(key) or "") for key in ("run_id", "slot", "model", "treatment"))
    return bool(_D0_PATTERN.search(text.lower()))


def _run_id(bundle, role="last", condition="clean"):
    view = bundle.get((role, condition))
    if view is None or not view.get("run_id"):
        return None
    return str(view["run_id"])


# ---------------------------------------------------------------- 身份/资格校验
#: 跨模型必须一致的数据/映射身份；protocol_hash 与 aug_hash 只要求同一模型束内一致
#: （protocol_hash 覆盖 model/treatment 等干预身份，不同候选天然不同，不能拿来做等值校验）。
_CROSS_MODEL_IDENTITY_FIELDS = ("data_manifest_hash", "mapping_hash", "frame_hash")
_WITHIN_MODEL_IDENTITY_FIELDS = ("protocol_hash", "aug_hash")


def _identity_issues(cand, ref, d0, *, tta, allowed_seeds, protocol, head_override=None):
    """返回 ``(issues, meta)``；issues 为 ``[(code, message), ...]``，全部自动可查。"""
    issues = []
    everything = []
    for label, bundle in (("candidate", cand), ("reference", ref), ("d0", d0)):
        if not bundle:
            continue
        for (role, condition), view in bundle.items():
            everything.append((label, role, condition, view))
    if not cand:
        issues.append(("missing_candidate", "缺少候选评测回执"))
    if not ref:
        issues.append(("missing_reference", "缺少直接参照评测回执"))
    for label, bundle in (("candidate", cand), ("reference", ref), ("d0", d0)):
        if not bundle:
            continue
        for role in ROLES:
            view = bundle.get((role, "clean"))
            if view is None:
                issues.append((f"missing_{label}_{role}_clean",
                               f"{label} 缺少 {role} 角色的 clean 主口径评测"))

    seeds = set()
    heads_by_label = {"candidate": set(), "reference": set(), "d0": set()}
    for label, role_key, condition_key, view in everything:
        if view["role"] != role_key:
            issues.append(("role_mismatch",
                           f"{label} ({role_key},{condition_key}) 回执记录的 role={view['role']!r}"))
        if view["condition"] != condition_key:
            issues.append(("condition_mismatch",
                           f"{label} ({role_key},{condition_key}) 回执记录的 condition={view['condition']!r}"))
        if view["tta"] != tta:
            issues.append(("tta_mismatch",
                           f"{label} ({role_key},{condition_key}) tta={view['tta']!r}，要求 {tta}"))
        if tta == 10 and role_key == "best":
            issues.append(("tta10_best_role_forbidden",
                           f"{label} best 角色不得使用 TTA=10（协议 tta10_roles 仅 last）"))
        heads_by_label[label].add(view["head"])
        seeds.add(view["seed"])
        if not view.get("run_id"):
            issues.append((f"missing_{label}_run_id", f"{label} ({role_key},{condition_key}) 缺 run_id"))
    if tta not in (1, 10):
        issues.append(("tta_invalid", f"tta 只允许 1 或 10，实际 {tta!r}"))
    # 输出头按“每个模型自己的主头”校验：同一模型束内必须唯一；跨模型允许名称不同
    # （如 D0 的 main 对 F05a 的 fused），否则无法做系统比较。显式 head= 约束候选束，
    # 也用于选择同一模型的不同头（如 fused vs point_head）。
    for label in ("candidate", "reference", "d0"):
        heads = heads_by_label[label]
        if len(heads) > 1:
            issues.append((f"{label}_head_mismatch",
                           f"{label} 束内混入多个输出头 {sorted(heads)}；同一模型比较必须同一头"))
    candidate_heads = heads_by_label["candidate"]
    reference_heads = heads_by_label["reference"]
    d0_heads = heads_by_label["d0"]
    expected_head = head_override or (cand.get(("last", "clean")) or {}).get("head")
    if expected_head is None and len(candidate_heads) == 1:
        expected_head = next(iter(candidate_heads))
    if expected_head is not None and candidate_heads and candidate_heads != {expected_head}:
        issues.append(("head_mismatch",
                       f"候选输出头 {sorted(candidate_heads)} 与要求 {expected_head!r} 不一致"))
    if len(seeds) > 1:
        issues.append(("seed_mismatch", f"同一比较混入多个 seed：{sorted(str(s) for s in seeds)}"))
    seed = next(iter(seeds)) if len(seeds) == 1 else None
    if seed is not None and seed not in allowed_seeds:
        issues.append(("seed_not_allowed",
                       f"seed={seed} 不在协议白名单 {list(allowed_seeds)}（s1/s2 之外禁止）"))
    if seed is None and len(seeds) == 1:
        issues.append(("seed_not_allowed", "seed 缺失，无法校验训练身份"))

    # 同一模型束内协议哈希/增强哈希必须一致；不同模型（D0 vs F05a）协议哈希允许不同。
    for label in ("candidate", "reference", "d0"):
        bundle = {"candidate": cand, "reference": ref, "d0": d0}[label] or {}
        for field in _WITHIN_MODEL_IDENTITY_FIELDS:
            values = sorted({str(view[field]) for view in bundle.values()
                             if view.get(field) is not None})
            if len(values) > 1:
                issues.append((f"{label}_{field}_mismatch",
                               f"{label} 束内 {field} 不一致：{values}"))
    # 跨模型：同一批数据/映射/原点身份必须一致；train_view 必须同视野才能直接比较。
    cross_values = {field: {} for field in _CROSS_MODEL_IDENTITY_FIELDS}
    train_views = {}
    for label, role_key, condition_key, view in everything:
        for field in _CROSS_MODEL_IDENTITY_FIELDS:
            value = view.get(field)
            if value is not None:
                cross_values[field].setdefault(str(value), []).append(
                    f"{label}:{role_key}/{condition_key}")
        if view.get("train_view") is not None:
            train_views.setdefault(str(view["train_view"]), []).append(label)
    for field in _CROSS_MODEL_IDENTITY_FIELDS:
        values = cross_values[field]
        if len(values) > 1:
            issues.append((f"{field}_mismatch",
                           f"{field} 不一致：{ {key: value[:2] for key, value in values.items()} }"))
    if len(train_views) > 1:
        issues.append(("train_view_mismatch",
                       f"直接比较必须同视野 train_view，实际混入 {sorted(train_views)}"))

    run_map = {}
    for label, bundle in (("candidate", cand), ("reference", ref), ("d0", d0)):
        if not bundle:
            continue
        run_ids = {str(view["run_id"]) for view in bundle.values() if view.get("run_id")}
        if len(run_ids) > 1:
            issues.append((f"{label}_run_identity_mismatch",
                           f"{label} 束内混入多个 run_id：{sorted(run_ids)}"))
        elif len(run_ids) == 1:
            run_map[label] = next(iter(run_ids))
    if "candidate" in run_map and "reference" in run_map and run_map["candidate"] == run_map["reference"]:
        issues.append(("candidate_equals_reference", "候选与直接参照是同一 run_id，不能自己对自己判晋级"))

    data = protocol.get("data") or {}
    expected_scenes = int(data.get("development_scenes", 150))
    expected_frames = int(data.get("development_frames", 6019))
    for label, role_key, condition_key, view in everything:
        n_scenes = len(view["scene_ids"])
        if n_scenes != expected_scenes:
            issues.append((f"{label}_scenes_incomplete",
                           f"{label} ({role_key},{condition_key}) 只有 {n_scenes} 场景，应为 {expected_scenes}"))
        if view["frames"] is None:
            issues.append((f"{label}_frames_missing",
                           f"{label} ({role_key},{condition_key}) 缺 frames 帧数"))
        elif view["frames"] != expected_frames:
            issues.append((f"{label}_frames_incomplete",
                           f"{label} ({role_key},{condition_key}) frames={view['frames']}，应为 {expected_frames}"))
        if view["scene_frames"] is not None:
            if len(view["scene_frames"]) != n_scenes:
                issues.append((f"{label}_scene_frames_mismatch",
                               f"{label} ({role_key},{condition_key}) 逐场景帧数与场景数不一致"))
            elif view["frames"] is not None and sum(view["scene_frames"]) != view["frames"]:
                issues.append((f"{label}_frames_incomplete",
                               f"{label} ({role_key},{condition_key}) 逐场景帧数和 {sum(view['scene_frames'])} != frames {view['frames']}"))
        regions = view.get("regions")
        if regions:
            if not all(name in regions for name in ("front", "other", "outside")):
                issues.append((f"{label}_region_incomplete",
                               f"{label} ({role_key},{condition_key}) regions 缺 front/other/outside"))
            else:
                region_sum = regions["front"] + regions["other"] + regions["outside"]
                if not np.array_equal(region_sum, view["matrix"]):
                    issues.append((f"{label}_region_undercount",
                                   f"{label} ({role_key},{condition_key}) front+other+outside 之和不等于全场矩阵"))

    for role in ROLES:
        c_view = cand.get((role, "clean"))
        r_view = ref.get((role, "clean"))
        if c_view is None or r_view is None:
            continue
        if set(c_view["scene_ids"]) != set(r_view["scene_ids"]):
            issues.append(("scene_set_mismatch",
                           f"{role} clean 候选与参照场景集合不同，不能用交集替代全场"))
            continue
        r_index = {token: index for index, token in enumerate(r_view["scene_ids"])}
        for index, token in enumerate(c_view["scene_ids"]):
            c_rows = c_view["scene_matrices"][index].sum(axis=1)
            r_rows = r_view["scene_matrices"][r_index[token]].sum(axis=1)
            if not np.array_equal(c_rows, r_rows):
                issues.append(("truth_support_mismatch",
                               f"{role} clean 场景 {token} 真值类别支持不同（标签或点集不一致）"))
                break
    meta = {
        "seed": seed, "head": expected_head, "run_ids": run_map,
        "reference_head": (next(iter(reference_heads)) if len(reference_heads) == 1 else None),
        "d0_head": (next(iter(d0_heads)) if len(d0_heads) == 1 else None),
    }
    return issues, meta


def _collect_validity(validity, bundles):
    """汇总显式资格检查；返回 ``(failed_keys, messages)``。"""
    failed = []
    messages = []

    def mark(key):
        key = str(key)
        if key not in failed:
            failed.append(key)

    def add_mapping(mapping):
        nested = mapping.get("checks") if isinstance(mapping.get("checks"), Mapping) else mapping
        for key, value in nested.items():
            if key == "checks":
                continue
            if value is False:
                mark(key)

    if validity is not None:
        if isinstance(validity, Mapping):
            add_mapping(validity)
        elif isinstance(validity, str):
            mark(validity)
        elif isinstance(validity, Iterable):
            for key in validity:
                mark(key)
        else:
            raise DecisionError("validity_invalid", "validity 必须是映射或失败检查名序列")
    for label, bundle in bundles:
        for view in (bundle or {}).values():
            for key in view.get("validity_failures", ()):
                mark(key)
            for key in ("weight_valid", "finite", "module_effective", "none_fallback_ok",
                        "region_partition_complete", "truth_order_aligned", "frames_complete",
                        "truth_support_aligned"):
                if view.get(key) is False:
                    mark(key)
    for key in failed:
        messages.append(f"{key}: {ELIGIBILITY_CHECKS.get(key, '资格检查未通过')}")
    return failed, messages


# ---------------------------------------------------------------- 场景分组与稳定性
def _rng(seed):
    """独立 PCG64；每次调用都是新的重置生成器，不复用其他抽样路径的状态。"""
    return np.random.Generator(np.random.PCG64(int(seed)))


def scene_blocks(scene_tokens, protocol=None):
    """固定五组：token 排序后，用独立 PCG64(20261101) 重置、排列、依次每组 30 个。

    返回记录：``order``（排序后 token）、``permutation``（对 order 的整数排列）、
    ``blocks``（5×30 token）。``reset_before_permutation=True`` 表示排列前新建生成器。
    """
    protocol, selection, _, _, _, _ = _protocol_parts(protocol)
    shuffle = selection.get("block_shuffle") or {}
    seed = int(shuffle.get("seed", 20261101))
    generator = str(shuffle.get("generator", "PCG64"))
    if generator != "PCG64":
        raise DecisionError("generator_unsupported", f"仅支持 NumPy PCG64，协议写 {generator}")
    blocks = int(selection.get("blocks", 5))
    per_block = int(selection.get("scenes_per_block", 30))
    tokens = sorted(str(token) for token in scene_tokens)
    if len(set(tokens)) != len(tokens):
        raise DecisionError("scene_ids_duplicate", "场景 token 重复")
    if len(tokens) != blocks * per_block:
        raise DecisionError(
            "scene_count_not_blocks",
            f"场景数 {len(tokens)} != {blocks}×{per_block}，无法做固定五组")
    rng = _rng(seed)  # reset_before_permutation: 新生成器，紧接着只做一次排列
    permutation = [int(value) for value in rng.permutation(len(tokens))]
    ordered = [tokens[index] for index in permutation]
    groups = [ordered[start:start + per_block] for start in range(0, len(ordered), per_block)]
    return {
        "seed": seed,
        "generator": generator,
        "sort": "scene_token",
        "reset_before_permutation": True,
        "order": tokens,
        "permutation": permutation,
        "blocks": groups,
    }


def _miou_float(matrix):
    """内部仅用于 bootstrap 的快速 float mIoU（与精确 Fraction 口径相同）。"""
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diagonal(matrix)
    union = support + predicted - tp
    ratio = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    return float((100.0 / CLASSES) * ratio.sum())


def _role_statistics(candidate_scenes, reference_scenes, tokens, protocol):
    """一个角色（同工况同 TTA）的 L、留一、五组、配对重采样；返回含 Fraction 的内部字典。"""
    protocol, selection, _, _, _, _ = _protocol_parts(protocol)
    cand = np.stack([as_count_matrix(matrix, "candidate_scene") for matrix in candidate_scenes])
    ref = np.stack([as_count_matrix(matrix, "reference_scene") for matrix in reference_scenes])
    n = len(tokens)
    if cand.shape != ref.shape or cand.shape[0] != n:
        raise DecisionError("scene_shape_mismatch", "候选/参照场景矩阵形状不一致")
    cand_total = cand.sum(axis=0)
    ref_total = ref.sum(axis=0)
    delta = miou_fraction(cand_total) - miou_fraction(ref_total)
    loo = []
    for index in range(n):
        c_part = cand_total - cand[index]
        r_part = ref_total - ref[index]
        loo.append(miou_fraction(c_part) - miou_fraction(r_part))
    min_index = int(np.argmin(loo))
    max_index = int(np.argmax(loo))

    partition = scene_blocks(tokens, protocol)
    token_index = {token: index for index, token in enumerate(tokens)}
    block_deltas = []
    for group in partition["blocks"]:
        indices = [token_index[token] for token in group]
        block_deltas.append(
            miou_fraction(cand[indices].sum(axis=0)) - miou_fraction(ref[indices].sum(axis=0)))
    positive_blocks = sum(1 for value in block_deltas if value > 0)

    boot = selection.get("paired_scene_bootstrap") or {}
    boot_seed = int(boot.get("seed", 20261101))
    boot_generator = str(boot.get("generator", "PCG64"))
    if boot_generator != "PCG64":
        raise DecisionError("generator_unsupported", f"仅支持 NumPy PCG64，协议写 {boot_generator}")
    repeats = int(boot.get("repeats", 2000))
    quantiles = [float(q) for q in boot.get("quantiles", [0.025, 0.975])]
    rng = _rng(boot_seed)  # 独立抽样器，重置后只服务本角色的配对重采样
    draws = rng.integers(0, n, size=(repeats, n))
    deltas = np.empty(repeats, dtype=np.float64)
    for position in range(repeats):
        picks = draws[position]
        deltas[position] = _miou_float(cand[picks].sum(axis=0)) - _miou_float(ref[picks].sum(axis=0))
    low, high = np.percentile(deltas, [100.0 * quantiles[0], 100.0 * quantiles[1]])
    low, high = float(low), float(high)
    contains_zero = bool(low <= 0.0 <= high)
    return {
        "n_scenes": n,
        "delta": delta,
        "loo": loo,
        "loo_min": min(loo),
        "loo_max": max(loo),
        "loo_min_scene": tokens[min_index],
        "loo_max_scene": tokens[max_index],
        "influence_scene": tokens[min_index],
        "influence_drop": delta - min(loo),
        "recovery_scene": tokens[max_index],
        "recovery_gain": max(loo) - delta,
        "block_deltas": block_deltas,
        "positive_blocks": int(positive_blocks),
        "blocks_total": len(block_deltas),
        "bootstrap": {
            "seed": boot_seed,
            "generator": boot_generator,
            "repeats": repeats,
            "quantiles": quantiles,
            "share_resample_within_pair": True,
            "low_pp": low,
            "high_pp": high,
            "contains_zero": contains_zero,
            "exploratory": contains_zero,
        },
    }


def _public_stats(stats):
    """内部统计 -> JSON 可序列化；精确值以有理数字符串另存。"""
    return {
        "n_scenes": int(stats["n_scenes"]),
        "delta_pp": _f(stats["delta"]),
        "delta_exact_pp": _exact_str(stats["delta"]),
        "loo_min_pp": _f(stats["loo_min"]),
        "loo_max_pp": _f(stats["loo_max"]),
        "loo_min_exact_pp": _exact_str(stats["loo_min"]),
        "loo_max_exact_pp": _exact_str(stats["loo_max"]),
        "loo_min_scene": stats["loo_min_scene"],
        "loo_max_scene": stats["loo_max_scene"],
        "influence_scene": stats["influence_scene"],
        "influence_drop_pp": _f(stats["influence_drop"]),
        "recovery_scene": stats["recovery_scene"],
        "recovery_gain_pp": _f(stats["recovery_gain"]),
        "blocks_pp": [_f(value) for value in stats["block_deltas"]],
        "blocks_exact_pp": [_exact_str(value) for value in stats["block_deltas"]],
        "positive_blocks": int(stats["positive_blocks"]),
        "blocks_total": int(stats["blocks_total"]),
        "bootstrap": {
            "seed": stats["bootstrap"]["seed"],
            "generator": stats["bootstrap"]["generator"],
            "repeats": stats["bootstrap"]["repeats"],
            "quantiles": stats["bootstrap"]["quantiles"],
            "share_resample_within_pair": True,
            "low_pp": _f(stats["bootstrap"]["low_pp"]),
            "high_pp": _f(stats["bootstrap"]["high_pp"]),
            "contains_zero": bool(stats["bootstrap"]["contains_zero"]),
            "exploratory": bool(stats["bootstrap"]["exploratory"]),
            "note": "同场景配对重采样，仅作探索性区间，不是显著性检验",
        },
    }


def _align_role(cand, ref, role, condition, canonical_tokens=None):
    """按场景 token 对齐候选/参照某角色某工况；保留原始行序事实，返回规范顺序数组。"""
    c_view = cand.get((role, condition))
    r_view = ref.get((role, condition))
    if c_view is None or r_view is None:
        return None
    c_ids = list(c_view["scene_ids"])
    r_ids = list(r_view["scene_ids"])
    if set(c_ids) != set(r_ids):
        missing = sorted(set(r_ids) - set(c_ids))
        extra = sorted(set(c_ids) - set(r_ids))
        raise DecisionError("scene_set_mismatch",
                            f"{role}/{condition} 场景集合不同：缺 {missing[:3]}，多 {extra[:3]}")
    tokens = sorted(c_ids) if canonical_tokens is None else list(canonical_tokens)
    if set(tokens) != set(c_ids):
        raise DecisionError("scene_set_mismatch", "跨角色/工况场景集合与 clean 不一致")
    c_index = {token: index for index, token in enumerate(c_ids)}
    r_index = {token: index for index, token in enumerate(r_ids)}
    c_mats = [c_view["scene_matrices"][c_index[token]] for token in tokens]
    r_mats = [r_view["scene_matrices"][r_index[token]] for token in tokens]
    for token, c_matrix, r_matrix in zip(tokens, c_mats, r_mats):
        if not np.array_equal(c_matrix.sum(axis=1), r_matrix.sum(axis=1)):
            raise DecisionError("truth_support_mismatch",
                                f"{role}/{condition} 场景 {token} 真值类别支持不同")
    return {
        "tokens": tokens,
        "candidate_scenes": c_mats,
        "reference_scenes": r_mats,
        "candidate_order": c_ids,
        "reference_order": r_ids,
        "raw_order_preserved": c_ids == r_ids,
        "candidate_view": c_view,
        "reference_view": r_view,
    }


def _aggregate(scenes):
    total = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    for matrix in scenes:
        total += matrix
    return total


def _class_iou(matrix, index):
    support = int(matrix.sum(axis=1)[index])
    predicted = int(matrix.sum(axis=0)[index])
    tp = int(matrix[index, index])
    union = support + predicted - tp
    return (Fraction(tp, union) if union > 0 else None), support, predicted, tp


def _protection_report(cand, ref, role_pairs, tokens, protocol):
    """重点类保护。``role_pairs``: {role: {"candidate_scenes","reference_scenes"}}。"""
    protocol, selection, _, _, _, _ = _protocol_parts(protocol)
    protected_names = list(selection.get("protected") or [])
    min_scenes = int(selection.get("protection_min_gt_scenes", 10))
    delta_limit = _frac(selection.get("protection_both_delta_lte_pp", -1.0))
    last = role_pairs.get("last")
    best = role_pairs.get("best")
    report = {
        "protected_classes": protected_names,
        "min_gt_scenes": min_scenes,
        "both_delta_lte_pp": _f(delta_limit),
        "triggered": False,
        "blocked_classes": [],
        "classes": [],
    }
    if last is None or best is None:
        report["available"] = False
        report["reason"] = "last 与 best 两种权重齐备才能判定重点类保护"
        return report
    report["available"] = True
    last_cand = _aggregate(last["candidate_scenes"])
    last_ref = _aggregate(last["reference_scenes"])
    best_cand = _aggregate(best["candidate_scenes"])
    best_ref = _aggregate(best["reference_scenes"])
    cand_last_scenes = np.stack(last["candidate_scenes"])
    row_support = cand_last_scenes.sum(axis=2)  # (n_scenes, 16)；真值同一批，取候选 last。
    for name in protected_names:
        if name not in CLASS_NAMES:
            raise DecisionError("protected_class_unknown", f"协议重点类 {name!r} 不在 16 类中")
        index = CLASS_NAMES.index(name)
        last_c_iou, last_support, _, _ = _class_iou(last_cand, index)
        last_r_iou, _, _, _ = _class_iou(last_ref, index)
        best_c_iou, best_support, _, _ = _class_iou(best_cand, index)
        best_r_iou, _, _, _ = _class_iou(best_ref, index)
        gt_scenes = int(np.count_nonzero(row_support[:, index] > 0))
        delta_last = (Fraction(100) * (last_c_iou - last_r_iou)
                      if last_c_iou is not None and last_r_iou is not None else None)
        delta_best = (Fraction(100) * (best_c_iou - best_r_iou)
                      if best_c_iou is not None and best_r_iou is not None else None)
        gt_ok = gt_scenes >= min_scenes
        last_decline = delta_last is not None and delta_last <= delta_limit
        best_decline = delta_best is not None and delta_best <= delta_limit
        blocked = bool(gt_ok and last_decline and best_decline)
        reasons = []
        if not gt_ok:
            reasons.append(f"gt_scenes={gt_scenes}<{min_scenes}")
        if not last_decline:
            reasons.append("last_delta_not_at_most_limit")
        if not best_decline:
            reasons.append("best_delta_not_at_most_limit")
        item = {
            "class_name": name,
            "class_index": index,
            "gt_scenes": gt_scenes,
            "last_support": int(last_support),
            "best_support": int(best_support),
            "last_iou_pct": (float(Fraction(100) * last_c_iou) if last_c_iou is not None else None),
            "reference_last_iou_pct": (float(Fraction(100) * last_r_iou) if last_r_iou is not None else None),
            "best_iou_pct": (float(Fraction(100) * best_c_iou) if best_c_iou is not None else None),
            "reference_best_iou_pct": (float(Fraction(100) * best_r_iou) if best_r_iou is not None else None),
            "delta_last_pp": (_f(Fraction(100) * (last_c_iou - last_r_iou))
                              if last_c_iou is not None and last_r_iou is not None else None),
            "delta_best_pp": (_f(Fraction(100) * (best_c_iou - best_r_iou))
                              if best_c_iou is not None and best_r_iou is not None else None),
            "blocked": blocked,
            "non_blocking_reasons": reasons,
        }
        report["classes"].append(item)
        if blocked:
            report["blocked_classes"].append(name)
    report["triggered"] = bool(report["blocked_classes"])
    return report


def _promotion_checks(L, B, last_stats, protection, selection):
    """按协议阈值生成五项晋级检查；全部用精确 Fraction。"""
    primary = _frac(selection.get("primary_min_last_pp", 0.2))
    best_above = _frac(selection.get("best_strictly_above_pp", 0.0))
    loo_above = _frac(selection.get("min_loo_strictly_above_pp", 0.0))
    min_blocks = int(selection.get("positive_blocks_min", 3))
    checks = {
        "L_ge_primary_min": {
            "passed": bool(L >= primary),
            "actual_pp": _f(L),
            "actual_exact_pp": _exact_str(L),
            "threshold_pp": _f(primary),
            "rule": f"L >= +{_f(primary):.2f} pp",
        },
        "B_strictly_positive": {
            "passed": bool(B > best_above),
            "actual_pp": _f(B),
            "actual_exact_pp": _exact_str(B),
            "threshold_pp": _f(best_above),
            "rule": f"B > {_f(best_above):.2f} pp",
        },
        "loo_min_positive": {
            "passed": bool(last_stats["loo_min"] > loo_above),
            "actual_pp": _f(last_stats["loo_min"]),
            "actual_exact_pp": _exact_str(last_stats["loo_min"]),
            "threshold_pp": _f(loo_above),
            "scene": last_stats["loo_min_scene"],
            "rule": f"last 留一最小差 > {_f(loo_above):.2f} pp",
        },
        "positive_blocks_ge_min": {
            "passed": bool(last_stats["positive_blocks"] >= min_blocks),
            "actual": int(last_stats["positive_blocks"]),
            "required": min_blocks,
            "blocks_pp": [_f(value) for value in last_stats["block_deltas"]],
            "rule": f"五组中至少 {min_blocks} 组为正",
        },
        "protected_classes_pass": {
            "passed": not bool(protection.get("triggered", False)),
            "blocked_classes": list(protection.get("blocked_classes", [])),
            "rule": "无重点类保护触发（两权重该类 IoU 均下降 >=1.00 pp 且真值覆盖 >=10 场景）",
        },
    }
    return checks


def _checks_passed(checks):
    return all(bool(item["passed"]) for item in checks.values())


def _failed(checks, prefix=""):
    return [f"{prefix}{name}" for name, item in checks.items() if not item["passed"]]


def _next_training(outcome, *, used_slots=None, protocol=None):
    protocol, _, _, budget, _, _ = _protocol_parts(protocol)
    max_full = int(budget.get("max_full_starts", 13))
    expl_max = int(budget.get("exploration_max", 8))
    remaining = None
    if used_slots is not None:
        budget_info = budget_counts(used_slots, protocol)
        remaining = max(0, max_full - budget_info["full_starts_used"])
    if outcome == "promote":
        allowed = remaining is None or remaining > 0
        return {
            "allowed": bool(allowed),
            "action": "进入主模型候选；先按同批规则比较，再由已登记名额推进复核/终评",
            "exploration_allowed": bool(allowed),
            "reason": ("允许进入主模型候选" if allowed else "总训练名额已用完，只能使用已锁定的既有权重"),
            "note": "本函数不启动任何作业；正式启动仍须经用户授权与名额登记",
            "remaining_full_starts": remaining,
        }
    if outcome == "special":
        allowed = remaining is None or remaining > 0
        return {
            "allowed": bool(allowed),
            "action": "仅记缺图专项，不替换主模型；只可占用已规定的对应后续名额",
            "exploration_allowed": False,
            "reason": ("专项保留，不新增探索；仅可占规定后续名额" if allowed
                       else "总训练名额已用完，仅保留专项记录"),
            "note": "不得把专项写成主模型晋级，也不得补第九次探索",
            "remaining_full_starts": remaining,
        }
    if outcome == "return":
        return {
            "allowed": False,
            "action": "保留参照；停止单独加深该模块；仅事前已登记的组合检验可继续",
            "exploration_allowed": False,
            "reason": "退回：不新增训练，无第九次探索",
            "note": f"探索上限 {expl_max} 次；空位不补、未触发不补",
            "remaining_full_starts": remaining,
        }
    return {
        "allowed": False,
        "action": "停止该项结论；仅评测有错时先修正并用同权重重评，训练有错记废次",
        "exploration_allowed": False,
        "reason": "无效：故障不是负结果，不得据此改参或重开训练",
        "note": "修正资格问题前不进入晋级/专项/退回判断",
        "remaining_full_starts": remaining,
    }


# ---------------------------------------------------------------- 决策主入口
def _empty_decision(outcome, *, candidate_id=None, reference_id=None, d0_id=None,
                    seed=None, tta=None, head=None, failed_checks=(), reasons=(),
                    protocol=None, used_slots=None):
    return {
        "schema": SCHEMA,
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "d0_id": d0_id,
        "seed": seed,
        "tta": tta,
        "head": head,
        "condition": "clean",
        "decision": outcome,
        "decision_label_zh": OUTCOME_LABELS_ZH[outcome],
        "valid": outcome != "invalid",
        "is_promoted": outcome == "promote",
        "is_special": outcome == "special",
        "is_return": outcome == "return",
        "is_invalid": outcome == "invalid",
        "failed_checks": list(failed_checks),
        "reasons": list(reasons),
        "next_training": _next_training(outcome, used_slots=used_slots, protocol=protocol),
    }


def decide(candidate, reference, d0=None, *, protocol=None, tta=1, head=None, validity=None,
           reference_is_d0=None, components=None, used_slots=None):
    """对候选相对直接参照（以及 D0/组成项）执行第三版 §3 决策规则。

    参数
    ----
    candidate, reference, d0:
        评测束。推荐 ``{(role, condition): record}``，也接受
        ``{"last": {...}, "best": {...}}`` 或 ``{"last": {"clean": rec, ...}, "best": {...}}``。
        每个 record 可以是 ``reports.EvalRecord`` 或带 ``scene_ids/scene_matrices`` 的映射。
        ``candidate``/``reference`` 必须齐备 clean 的 last 与 best；``only_front``/``none``
        的角色对用于专项判断，缺证据时只是不能专项，不判无效。
    d0:
        原 D0 的评测束；当直接参照不是 D0 时，晋级还须对 D0 通过同一规则。
    reference_is_d0:
        None=按 run_id/slot/model/treatment 中的 ``D0`` 词元推断；也可显式 True/False。
    validity:
        资格检查结果。映射 ``{"weight_valid": True/False, ...}``、失败检查名序列，
        或记录上携带的同名字段 / ``validity_failures``。键见 ``ELIGIBILITY_CHECKS``。
    components:
        可选组合项要求：``[(name, bundle), ...]`` 或 ``{name: bundle}``；
        候选须对每个已登记组成项通过晋级判据。
    used_slots:
        可选已占训练位列表；仅用于在结果中报告剩余总名额，不自动启动任何作业。

    返回字段含 ``decision``（promote/special/return/invalid）、中文标签、精确/浮点
    L/B、稳定性（留一、五组、配对区间）、重点类保护、各项检查、失败原因与下一步处置。
    """
    protocol = load_protocol(protocol)
    protocol, selection, route, budget, data, train = _protocol_parts(protocol)
    allowed_seeds = {int(train.get("s1", SEEDS[0])), int(train.get("s2", SEEDS[1]))}
    try:
        tta = int(tta)
    except (TypeError, ValueError):
        tta = -1

    # ---- 1. 读取并规范化回执
    try:
        cand = _normalize_bundle(candidate, default_tta=tta)
    except DecisionError as error:
        return _empty_decision("invalid", failed_checks=[error.code], reasons=[str(error)],
                               tta=tta, head=head, protocol=protocol, used_slots=used_slots)
    try:
        ref = _normalize_bundle(reference, default_tta=tta)
    except DecisionError as error:
        return _empty_decision("invalid", candidate_id=_run_id(cand), failed_checks=[error.code],
                               reasons=[str(error)], tta=tta, head=head,
                               protocol=protocol, used_slots=used_slots)
    cand_ids = _bundle_ids(cand)
    ref_ids = _bundle_ids(ref)
    candidate_id = cand_ids.get("run_id")
    reference_id = ref_ids.get("run_id")
    if reference_is_d0 is None:
        reference_is_d0 = _looks_like_d0(ref)
    d0_bundle = {}
    d0_error = None
    if d0 is not None and not reference_is_d0:
        try:
            d0_bundle = _normalize_bundle(d0, default_tta=tta)
        except DecisionError as error:
            d0_error = error
    d0_id = _bundle_ids(d0_bundle).get("run_id") if d0_bundle else None

    # ---- 2. 自动身份/完整性校验 + 显式资格检查
    issues, meta = _identity_issues(
        cand, ref, d0_bundle if d0_bundle else None, tta=tta,
        allowed_seeds=allowed_seeds, protocol=protocol, head_override=head)
    if tta not in (1, 10):
        issues.insert(0, ("tta_invalid", f"tta 只允许 1 或 10，实际 {tta!r}"))
    validity_failed, validity_reasons = _collect_validity(
        validity, (("candidate", cand), ("reference", ref), ("d0", d0_bundle)))
    if d0_error is not None:
        issues.append((f"d0_{d0_error.code}", f"提供的 D0 回执不合法：{d0_error}"))
    structural_codes = []
    for code, message in issues:
        if code not in structural_codes:
            structural_codes.append(code)
    failed_keys = structural_codes + [key for key in validity_failed if key not in structural_codes]
    reasons = []
    for code, message in issues:
        reasons.append(f"{code}: {message}")
    reasons.extend(validity_reasons)
    if failed_keys:
        return _empty_decision(
            "invalid", candidate_id=candidate_id, reference_id=reference_id, d0_id=d0_id,
            seed=meta.get("seed"), tta=tta, head=meta.get("head") or head,
            failed_checks=failed_keys, reasons=reasons or ["资格检查未通过"],
            protocol=protocol, used_slots=used_slots)

    # ---- 3. 对齐 clean 主口径并计算精确指标
    seed = meta["seed"]
    head_used = meta["head"]
    try:
        aligned = {}
        for role in ROLES:
            aligned[role] = _align_role(cand, ref, role, "clean")
        tokens = aligned["last"]["tokens"]
        if aligned["best"]["tokens"] != tokens:
            raise DecisionError("scene_set_mismatch", "last 与 best 场景集合不同")
        last_stats = _role_statistics(
            aligned["last"]["candidate_scenes"], aligned["last"]["reference_scenes"],
            tokens, protocol)
        best_stats = _role_statistics(
            aligned["best"]["candidate_scenes"], aligned["best"]["reference_scenes"],
            tokens, protocol)
        protection = _protection_report(cand, ref, aligned, tokens, protocol)
    except DecisionError as error:
        return _empty_decision(
            "invalid", candidate_id=candidate_id, reference_id=reference_id, d0_id=d0_id,
            seed=seed, tta=tta, head=head_used, failed_checks=[error.code],
            reasons=[str(error)], protocol=protocol, used_slots=used_slots)

    L = last_stats["delta"]
    B = best_stats["delta"]
    cand_last_matrix = _aggregate(aligned["last"]["candidate_scenes"])
    ref_last_matrix = _aggregate(aligned["last"]["reference_scenes"])
    cand_best_matrix = _aggregate(aligned["best"]["candidate_scenes"])
    ref_best_matrix = _aggregate(aligned["best"]["reference_scenes"])
    cand_last_metrics = matrix_metrics(cand_last_matrix)
    cand_best_metrics = matrix_metrics(cand_best_matrix)
    ref_last_metrics = matrix_metrics(ref_last_matrix)
    ref_best_metrics = matrix_metrics(ref_best_matrix)

    # ---- 4. 晋级判据：直接参照、D0、组成项
    ref_checks = _promotion_checks(L, B, last_stats, protection, selection)
    ref_passed = _checks_passed(ref_checks)
    promotion_ref = {"passed": ref_passed, "checks": ref_checks,
                     "failed_checks": _failed(ref_checks)}

    d0_promotion = {"required": not bool(reference_is_d0)}
    d0_details = None
    if not reference_is_d0:
        if not d0_bundle:
            d0_promotion.update({
                "available": False,
                "passed": False,
                "reason": "missing_d0_evidence: 直接参照不是 D0，晋级还须提供原 D0 同口径回执",
                "checks": {},
                "failed_checks": ["d0_comparison_missing"],
            })
        else:
            try:
                d0_aligned = {}
                for role in ROLES:
                    d0_aligned[role] = _align_role(cand, d0_bundle, role, "clean",
                                                   canonical_tokens=tokens)
                d0_last = _role_statistics(
                    d0_aligned["last"]["candidate_scenes"],
                    d0_aligned["last"]["reference_scenes"], tokens, protocol)
                d0_best = _role_statistics(
                    d0_aligned["best"]["candidate_scenes"],
                    d0_aligned["best"]["reference_scenes"], tokens, protocol)
                d0_protection = _protection_report(cand, d0_bundle, d0_aligned, tokens, protocol)
                d0_checks = _promotion_checks(d0_last["delta"], d0_best["delta"],
                                              d0_last, d0_protection, selection)
                d0_details = {
                    "L_pp": _f(d0_last["delta"]),
                    "B_pp": _f(d0_best["delta"]),
                    "L_exact_pp": _exact_str(d0_last["delta"]),
                    "B_exact_pp": _exact_str(d0_best["delta"]),
                    "protection": d0_protection,
                    "last": _public_stats(d0_last),
                    "best": _public_stats(d0_best),
                }
                d0_promotion.update({
                    "available": True,
                    "passed": _checks_passed(d0_checks),
                    "checks": d0_checks,
                    "failed_checks": _failed(d0_checks, "d0."),
                    "comparison": d0_details,
                })
            except DecisionError as error:
                d0_promotion.update({
                    "available": False, "passed": False,
                    "reason": str(error), "checks": {},
                    "failed_checks": [f"d0_{error.code}"],
                })
    else:
        d0_promotion.update({"available": True, "passed": True,
                             "run_id": reference_id,
                             "reason": "direct_reference_is_d0: 只检查一次"})
    d0_passed = bool(d0_promotion.get("passed", False))

    component_results = []
    components_passed = True
    component_items = []
    if components:
        if isinstance(components, Mapping):
            component_items = [(str(name), bundle) for name, bundle in components.items()]
        else:
            component_items = [(str(name), bundle) for name, bundle in components]
    for name, bundle in component_items:
        try:
            comp = _normalize_bundle(bundle, default_tta=tta)
            comp_heads = {view["head"] for view in comp.values()}
            if len(comp_heads) > 1:
                raise DecisionError("component_head_mismatch",
                                    f"组成项 {name} 束内混入多个输出头 {sorted(comp_heads)}")
            comp_aligned = {}
            for role in ROLES:
                comp_aligned[role] = _align_role(cand, comp, role, "clean",
                                                 canonical_tokens=tokens)
            c_last = _role_statistics(
                comp_aligned["last"]["candidate_scenes"],
                comp_aligned["last"]["reference_scenes"], tokens, protocol)
            c_best = _role_statistics(
                comp_aligned["best"]["candidate_scenes"],
                comp_aligned["best"]["reference_scenes"], tokens, protocol)
            c_prot = _protection_report(cand, comp, comp_aligned, tokens, protocol)
            c_checks = _promotion_checks(c_last["delta"], c_best["delta"], c_last, c_prot, selection)
            c_passed = _checks_passed(c_checks)
            component_results.append({
                "name": name, "run_id": _bundle_ids(comp).get("run_id"),
                "passed": c_passed, "checks": c_checks,
                "failed_checks": _failed(c_checks, f"component[{name}]."),
                "L_pp": _f(c_last["delta"]), "B_pp": _f(c_best["delta"]),
                "L_exact_pp": _exact_str(c_last["delta"]),
                "B_exact_pp": _exact_str(c_best["delta"]),
                "protection": c_prot,
            })
            components_passed = components_passed and c_passed
        except DecisionError as error:
            component_results.append({"name": name, "passed": False,
                                      "failed_checks": [f"component[{name}].{error.code}"],
                                      "reason": str(error)})
            components_passed = False
    promotion_all = bool(ref_passed and d0_passed and components_passed)

    # ---- 5. 专项保留：only_front / none 同工况同角色配对
    floor = _frac(selection.get("special_both_clean_min_pp", -0.3))
    special_last = _frac(selection.get("special_same_condition_last_min_pp", 0.5))
    special_best_above = _frac(selection.get("special_same_condition_best_gt_pp", 0.0))
    special_checks = {
        "L_ge_floor": {"passed": bool(L >= floor), "actual_pp": _f(L),
                       "threshold_pp": _f(floor), "rule": f"L >= {_f(floor):.2f} pp"},
        "B_ge_floor": {"passed": bool(B >= floor), "actual_pp": _f(B),
                       "threshold_pp": _f(floor), "rule": f"B >= {_f(floor):.2f} pp"},
        "protected_classes_pass": {
            "passed": not bool(protection.get("triggered", False)),
            "blocked_classes": list(protection.get("blocked_classes", [])),
        },
    }
    special_conditions = {}
    for condition in ("only_front", "none"):
        entry = {"available": False, "passed": False, "checks": {},
                 "failed_checks": [f"special.{condition}.evidence_missing"]}
        try:
            cond_aligned = {}
            for role in ROLES:
                cond_aligned[role] = _align_role(cand, ref, role, condition,
                                                 canonical_tokens=tokens)
            if cond_aligned["last"] is not None and cond_aligned["best"] is not None:
                entry["available"] = True
                c_last = _role_statistics(
                    cond_aligned["last"]["candidate_scenes"],
                    cond_aligned["last"]["reference_scenes"], tokens, protocol)
                c_best = _role_statistics(
                    cond_aligned["best"]["candidate_scenes"],
                    cond_aligned["best"]["reference_scenes"], tokens, protocol)
                c_prot = _protection_report(cand, ref, cond_aligned, tokens, protocol)
                checks = {
                    "L_ge_special_min": {
                        "passed": bool(c_last["delta"] >= special_last),
                        "actual_pp": _f(c_last["delta"]),
                        "actual_exact_pp": _exact_str(c_last["delta"]),
                        "threshold_pp": _f(special_last),
                        "rule": f"同工况 last >= +{_f(special_last):.2f} pp",
                    },
                    "B_strictly_positive": {
                        "passed": bool(c_best["delta"] > special_best_above),
                        "actual_pp": _f(c_best["delta"]),
                        "actual_exact_pp": _exact_str(c_best["delta"]),
                        "threshold_pp": _f(special_best_above),
                        "rule": f"同工况 best > {_f(special_best_above):.2f} pp",
                    },
                    "loo_min_positive": {
                        "passed": bool(c_last["loo_min"] > _frac(
                            selection.get("min_loo_strictly_above_pp", 0.0))),
                        "actual_pp": _f(c_last["loo_min"]),
                        "actual_exact_pp": _exact_str(c_last["loo_min"]),
                        "scene": c_last["loo_min_scene"],
                    },
                    "positive_blocks_ge_min": {
                        "passed": bool(c_last["positive_blocks"] >= int(
                            selection.get("positive_blocks_min", 3))),
                        "actual": int(c_last["positive_blocks"]),
                        "required": int(selection.get("positive_blocks_min", 3)),
                        "blocks_pp": [_f(value) for value in c_last["block_deltas"]],
                    },
                    "protected_classes_pass": {
                        "passed": not bool(c_prot.get("triggered", False)),
                        "blocked_classes": list(c_prot.get("blocked_classes", [])),
                    },
                }
                passed = _checks_passed(checks)
                entry.update({
                    "available": True,
                    "passed": passed,
                    "checks": checks,
                    "failed_checks": _failed(checks, f"special.{condition}."),
                    "L_pp": _f(c_last["delta"]),
                    "B_pp": _f(c_best["delta"]),
                    "L_exact_pp": _exact_str(c_last["delta"]),
                    "B_exact_pp": _exact_str(c_best["delta"]),
                    "last": _public_stats(c_last),
                    "best": _public_stats(c_best),
                    "protection": c_prot,
                })
        except DecisionError as error:
            entry.update({
                "available": True,
                "passed": False,
                "failed_checks": [f"special.{condition}.{error.code}"],
                "reason": str(error),
            })
        special_conditions[condition] = entry
    special_conditions_pass = any(item.get("passed") for item in special_conditions.values())
    special_clean_ok = _checks_passed(special_checks)
    special_pass = bool(special_clean_ok and special_conditions_pass and not promotion_all)
    selected_condition = None
    if special_pass:
        for condition in ("only_front", "none"):
            if special_conditions[condition].get("passed"):
                selected_condition = condition
                break

    # ---- 6. 定级与原因
    if promotion_all:
        outcome = "promote"
    elif special_pass:
        outcome = "special"
    else:
        outcome = "return"

    failed_checks = []
    reason_lines = []
    if outcome == "promote":
        reason_lines.append(
            f"precision_promotion: L={_f(L):+.4f} pp >= +{_f(_frac(selection.get('primary_min_last_pp', 0.2))):.2f} pp；"
            f"B={_f(B):+.4f} pp > 0；last 留一最小 {_f(last_stats['loo_min']):+.4f} pp > 0；"
            f"{last_stats['positive_blocks']}/{last_stats['blocks_total']} 组为正；重点类保护未触发")
        if not reference_is_d0:
            reason_lines.append("vs_d0: 对原 D0 的同一晋级规则也通过")
        if component_results:
            reason_lines.append("vs_components: 对已登记组成项的同一晋级规则均通过")
        if last_stats["bootstrap"]["contains_zero"]:
            reason_lines.append("interval_contains_zero: 配对区间含零，仅标探索性，不改判晋级线")
    else:
        for name in _failed(ref_checks):
            failed_checks.append(name)
        if "L_ge_primary_min" in failed_checks:
            reason_lines.append(
                f"L_not_reaching_floor: L={_f(L):+.4f} pp 未达 +{_f(_frac(selection.get('primary_min_last_pp', 0.2))):.2f} pp")
        if "B_strictly_positive" in failed_checks:
            reason_lines.append(
                f"B_not_strictly_positive: B={_f(B):+.4f} pp 未严格大于 0"
                + ("（best 与 last 方向相反）" if (L > 0 and B <= 0) else ""))
        if "loo_min_positive" in failed_checks:
            reason_lines.append(
                f"leave_one_out_not_positive: last 留一最小 {_f(last_stats['loo_min']):+.4f} pp <= 0（影响场景 {last_stats['loo_min_scene']}）")
        if "positive_blocks_ge_min" in failed_checks:
            reason_lines.append(
                f"positive_blocks_below_min: 仅 {last_stats['positive_blocks']}/{last_stats['blocks_total']} 组为正，需 >= {int(selection.get('positive_blocks_min', 3))}")
        if "protected_classes_pass" in failed_checks:
            reason_lines.append(
                f"protected_classes_blocked: 重点类 {protection.get('blocked_classes')} 两种权重 IoU 均下降 >=1.00 pp 且真值覆盖 >=10 场景，阻断默认晋级")
        if not d0_promotion.get("passed", False):
            if d0_promotion.get("required") and not d0_promotion.get("available", True):
                failed_checks.append("d0_comparison")
                for name in d0_promotion.get("failed_checks", []):
                    if name not in failed_checks:
                        failed_checks.append(name)
                reason_lines.append(f"vs_d0_unavailable: {d0_promotion.get('reason')}")
            elif d0_promotion.get("required"):
                for name in d0_promotion.get("failed_checks", []):
                    failed_checks.append(name)
                reason_lines.append("vs_d0_failed: 对原 D0 的同一晋级规则未通过（" + ", ".join(d0_promotion.get("failed_checks", [])) + "）")
        if component_results:
            for item in component_results:
                if not item.get("passed"):
                    failed_checks.extend(item.get("failed_checks", []))
                    reason_lines.append(f"vs_component_failed: 组成项 {item.get('name')} 的晋级规则未通过")
        if outcome == "special":
            for name, item in special_checks.items():
                if not item["passed"]:
                    failed_checks.append(f"special.clean.{name}")
            reason_lines.append(
                f"special_retention: clean L={_f(L):+.4f}, B={_f(B):+.4f} 均在 >= -0.30 内；"
                f"{selected_condition} 同工况 last={special_conditions[selected_condition]['L_pp']:+.4f} pp >= +0.50 pp，"
                f"best={special_conditions[selected_condition]['B_pp']:+.4f} pp > 0；"
                "该工况留一最小 >0、至少三组为正且无重点类保护触发；仅记缺图专项，不替换主模型")
        else:
            if not special_clean_ok:
                for name, item in special_checks.items():
                    if not item["passed"]:
                        failed_checks.append(f"special.clean.{name}")
                reason_lines.append(
                    f"special_clean_floor_failed: clean L={_f(L):+.4f}, B={_f(B):+.4f} 未同时 >= -0.30 pp，或无重点类保护触发条件不满足")
            elif not special_conditions_pass:
                for condition in ("only_front", "none"):
                    entry = special_conditions[condition]
                    if not entry.get("available"):
                        reason_lines.append(f"special_{condition}_unavailable: 缺少该工况 last/best 任一回执，不能记专项")
                    else:
                        failed_checks.extend(entry.get("failed_checks", []))
                        reason_lines.append(
                            f"special_{condition}_failed: " + ", ".join(entry.get("failed_checks", [])))
            reason_lines.append("return: 保留参照，停止单独加深该模块；不新增探索，无第九次训练")

    next_training = _next_training(outcome, used_slots=used_slots, protocol=protocol)
    result = {
        "schema": SCHEMA,
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "d0_id": d0_id or (reference_id if reference_is_d0 else None),
        "candidate_slot": cand_ids.get("slot"),
        "reference_slot": ref_ids.get("slot"),
        "reference_is_d0": bool(reference_is_d0),
        "seed": seed,
        "tta": tta,
        "head": head_used,
        "reference_head": meta.get("reference_head"),
        "d0_head": meta.get("d0_head"),
        "heads": {"candidate": head_used, "reference": meta.get("reference_head"),
                  "d0": meta.get("d0_head")},
        "protocol_hashes": {
            "candidate": sorted({str(view["protocol_hash"]) for view in cand.values()
                                 if view.get("protocol_hash") is not None}),
            "reference": sorted({str(view["protocol_hash"]) for view in ref.values()
                                 if view.get("protocol_hash") is not None}),
            "d0": (sorted({str(view["protocol_hash"]) for view in d0_bundle.values()
                           if view.get("protocol_hash") is not None}) if d0_bundle else []),
        },
        "condition": "clean",
        "n_scenes": len(tokens),
        "frames": aligned["last"]["candidate_view"]["frames"],
        "scene_order_preserved": bool(aligned["last"]["raw_order_preserved"]),
        "candidate_clean_last_miou_pct": cand_last_metrics["miou_pct"],
        "candidate_clean_last_miou_exact": _exact_str(miou_fraction(cand_last_matrix)),
        "candidate_clean_best_miou_pct": cand_best_metrics["miou_pct"],
        "candidate_clean_best_miou_exact": _exact_str(miou_fraction(cand_best_matrix)),
        "reference_clean_last_miou_pct": ref_last_metrics["miou_pct"],
        "reference_clean_best_miou_pct": ref_best_metrics["miou_pct"],
        "L_pp": _f(L),
        "B_pp": _f(B),
        "L_exact_pp": _exact_str(L),
        "B_exact_pp": _exact_str(B),
        "decision": outcome,
        "decision_label_zh": OUTCOME_LABELS_ZH[outcome],
        "valid": True,
        "is_promoted": outcome == "promote",
        "is_special": outcome == "special",
        "is_return": outcome == "return",
        "is_invalid": False,
        "failed_checks": failed_checks,
        "reasons": reason_lines,
        "stability": {"last": _public_stats(last_stats), "best": _public_stats(best_stats)},
        "scene_blocks": scene_blocks(tokens, protocol),
        "protection": protection,
        "promotion": {
            "passed": promotion_all,
            "versus_reference": promotion_ref,
            "versus_d0": d0_promotion,
            "versus_components": component_results,
        },
        "special": {
            "passed": special_pass,
            "clean_within_floor": special_clean_ok,
            "floor_pp": _f(floor),
            "clean_checks": special_checks,
            "conditions": special_conditions,
            "selected_condition": selected_condition,
        },
        "next_training": next_training,
        "rules": {
            "primary_min_last_pp": _f(_frac(selection.get("primary_min_last_pp", 0.2))),
            "best_strictly_above_pp": _f(_frac(selection.get("best_strictly_above_pp", 0.0))),
            "positive_blocks_min": int(selection.get("positive_blocks_min", 3)),
            "blocks": int(selection.get("blocks", 5)),
            "scenes_per_block": int(selection.get("scenes_per_block", 30)),
            "bootstrap_seed": int((selection.get("paired_scene_bootstrap") or {}).get("seed", 20261101)),
            "bootstrap_repeats": int((selection.get("paired_scene_bootstrap") or {}).get("repeats", 2000)),
            "note": "预先决策线，非自然波动界限；按未舍入精确值比较；区间仅探索性，不是显著性检验",
        },
    }
    return result


# ---------------------------------------------------------------- 同批比较与无胜者
def _natural_key(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


def _candidate_view(item):
    """规范化同批候选条目：接受 decide 结果或带 decision_result 的包装。"""
    if not isinstance(item, Mapping):
        raise DecisionError("candidate_invalid", "候选条目必须是映射")
    result = item.get("decision_result") or item.get("result") or item
    if not isinstance(result, Mapping) or "decision" not in result:
        raise DecisionError("candidate_invalid", "候选条目缺 decide(...) 结果")
    candidate_id = (item.get("id") or item.get("slot") or result.get("candidate_slot")
                    or result.get("candidate_id"))
    if not candidate_id:
        raise DecisionError("candidate_invalid", "候选条目缺 id/slot/run_id")
    last_exact = result.get("candidate_clean_last_miou_exact")
    if last_exact is not None:
        last = Fraction(str(last_exact))
    elif result.get("candidate_clean_last_miou_pct") is not None:
        last = _frac(result["candidate_clean_last_miou_pct"])
    else:
        raise DecisionError("candidate_invalid", f"候选 {candidate_id} 缺 clean last 绝对分")
    return {
        "id": str(candidate_id),
        "sort_id": str(item.get("slot") or result.get("candidate_slot") or candidate_id),
        "result": result,
        "decision": str(result["decision"]),
        "valid": bool(result.get("valid", result["decision"] != "invalid")),
        "promoted": str(result["decision"]) == "promote",
        "special": str(result["decision"]) == "special",
        "clean_last": last,
        "p50_ms": item.get("p50_ms", result.get("p50_ms")),
        "active_params": item.get("active_params", result.get("active_params")),
        "p50_increase_ratio": item.get("p50_increase_ratio_vs_d0",
                                       result.get("p50_increase_ratio_vs_d0")),
    }


def choose_winner(candidates, *, protocol=None, d0_p50_ms=None, d0_active_params=None,
                  main_model="D0"):
    """同批有多个合格者时的排序，以及无胜者时固定研究对照 C*。

    - 只有 ``decision == "promote"`` 的候选才是合格者/获胜候选；无效与专项不算。
    - 先按 clean last 全场分降序；与最高者相差不超过 0.05 pp 的进入并列组；
      并列时依次优先相对 D0 的 P50 增幅不超过 15%、P50 更低、活跃参数更少、编号更早。
      缺 P50 时返回 ``needs_latency_measurement``，不猜测时延。
    - 无合格者：主模型仍为 D0；从有效非 D0 中优先取满足专项条件者，否则取 clean last
      最高者，同分按编号早者，记为 C*。C* 不是获胜模型，不得标作 winner。
    """
    protocol = load_protocol(protocol)
    _, selection, _, _, _, _ = _protocol_parts(protocol)
    tie_window = _frac(selection.get("tie_window_pp", 0.05))
    p50_budget = _frac(selection.get("p50_soft_budget_ratio", 0.15))
    views = [_candidate_view(item) for item in candidates]
    if not views:
        return {
            "status": "no_candidates", "winner": main_model, "main_model": main_model,
            "c_star": None, "c_star_is_winner": False, "tied": [],
            "notes": ["没有候选；主模型保持 D0，相关对照暂停"],
        }
    ids = [view["id"] for view in views]
    if len(set(ids)) != len(ids):
        raise DecisionError("candidate_duplicate", "同批候选 id 重复")
    qualified = [view for view in views if view["promoted"]]
    valid_non_d0 = [view for view in views if view["valid"]
                    and view["id"] != str(main_model)
                    and view["result"].get("reference_is_d0", True)]
    if not qualified:
        special = [view for view in valid_non_d0 if view["special"]]
        pool = special if special else valid_non_d0
        c_star = None
        if pool:
            ranked = sorted(pool, key=lambda view: (-view["clean_last"],
                                                    _natural_key(view["sort_id"]),
                                                    _natural_key(view["id"])))
            c_star = ranked[0]["id"]
        notes = [
            f"无胜者：没有候选通过精度晋级；主模型仍为 {main_model}",
            ("固定研究对照 C*=" + str(c_star) + ("（优先专项合格者中 clean last 最高）" if special else "（有效非 D0 中 clean last 最高）")
             + "；C* 不能标作获胜模型") if c_star else "没有有效非 D0 候选：暂停相关对照，不把 D0 重复训练冒充两种方法",
        ]
        return {
            "status": "no_winner",
            "has_winner": False,
            "winner": main_model,
            "main_model": main_model,
            "c_star": c_star,
            "c_star_is_winner": False,
            "c_star_role": "fixed_research_comparison_not_winning_model",
            "candidates": [view["id"] for view in views],
            "special_candidates": [view["id"] for view in special],
            "valid_non_d0": [view["id"] for view in valid_non_d0],
            "tied": [],
            "notes": notes,
        }
    ordered = sorted(qualified, key=lambda view: (-view["clean_last"],
                                                  _natural_key(view["sort_id"]),
                                                  _natural_key(view["id"])))
    top = ordered[0]["clean_last"]
    tied = [view for view in ordered if top - view["clean_last"] <= tie_window]
    if len(tied) == 1:
        chosen = tied[0]
        return {
            "status": "selected",
            "has_winner": True,
            "winner": chosen["id"],
            "main_model": chosen["id"],
            "c_star": None,
            "selected": chosen["id"],
            "tied": [view["id"] for view in tied],
            "top_last_miou_pct": _f(top),
            "tie_window_pp": _f(tie_window),
            "notes": [f"合格者中 clean last 最高且不在并列窗内：{chosen['id']}"],
        }
    missing_p50 = [view["id"] for view in tied
                   if view["p50_ms"] is None or view["p50_increase_ratio"] is None]
    if d0_p50_ms is None and any(view["p50_ms"] is not None for view in tied):
        missing_p50.append("D0_p50_ms")
    if missing_p50:
        return {
            "status": "needs_latency_measurement",
            "has_winner": False,
            "winner": None,
            "main_model": None,
            "selected": None,
            "c_star": None,
            "tied": [view["id"] for view in tied],
            "top_last_miou_pct": _f(top),
            "tie_window_pp": _f(tie_window),
            "missing": sorted(set(missing_p50)),
            "notes": ["并列组缺 P50 时延读数：按规则先测时延，不猜测或按其他项替代"],
        }
    enriched = []
    for view in tied:
        p50 = _frac(view["p50_ms"])
        ratio = _frac(view["p50_increase_ratio"])
        enriched.append(dict(view, _p50=p50, _ratio=ratio,
                             _within=ratio <= p50_budget))
    within = [view for view in enriched if view["_within"]]
    pool = within if within else enriched
    missing_params = [view["id"] for view in pool if view["active_params"] is None]
    if missing_params:
        return {
            "status": "needs_active_parameters",
            "has_winner": False, "winner": None, "main_model": None, "selected": None,
            "c_star": None, "tied": [view["id"] for view in tied],
            "missing": missing_params,
            "notes": ["并列组 P50 相同/需继续比较，但缺活跃参数量：先补参数量读数"],
        }
    ranked = sorted(pool, key=lambda view: (view["_p50"], int(view["active_params"]),
                                            _natural_key(view["sort_id"]),
                                            _natural_key(view["id"])))
    chosen = ranked[0]
    notes = [f"并列组（clean last 差 <= {_f(tie_window):.2f} pp）：{ [view['id'] for view in tied] }",
             f"按 P50 增幅 <= {_f(p50_budget) * 100:.0f}%、P50 低、活跃参数少、编号早选 {chosen['id']}"]
    if not within:
        notes.append("所有并列者 P50 增幅均超过 15% 工程目标：保留科研对照并标高代价")
    return {
        "status": "selected",
        "has_winner": True,
        "winner": chosen["id"],
        "main_model": chosen["id"],
        "selected": chosen["id"],
        "c_star": None,
        "tied": [view["id"] for view in tied],
        "within_p50_budget": [view["id"] for view in within],
        "over_p50_budget": [view["id"] for view in enriched if not view["_within"]],
        "p50_increase_ratio": {view["id"]: _f(view["_ratio"]) for view in enriched},
        "top_last_miou_pct": _f(top),
        "tie_window_pp": _f(tie_window),
        "notes": notes,
    }


# ---------------------------------------------------------------- 两种子最终复核
def final_review(results, *, protocol=None):
    """按《第三版实验方案》最终结论线复核 s1/s2；返回固定结论文本与逐种子证据。

    ``results``：``{seed: decide(...) 结果}`` 或 decide 结果序列（自带 seed）。
    两次 last 均正、均值 ≥ +0.20 pp、两次 best 都正，且 s2 无场景或类别阻断，
    才写“两种子方向一致并通过复核”。任一次方向相反则明确训练敏感。
    s1 未晋级的 C* 仅报告复核结果；T0-new 只与 s1 比，不参与本函数。
    """
    protocol = load_protocol(protocol)
    _, selection, _, _, _, train = _protocol_parts(protocol)
    s1 = int(train.get("s1", SEEDS[0]))
    s2 = int(train.get("s2", SEEDS[1]))
    by_seed = {}
    if isinstance(results, Mapping):
        for key, value in results.items():
            by_seed[int(key)] = value
    else:
        for value in results:
            by_seed[int(value["seed"])] = value
    final_mean = _frac(selection.get("final_mean_last_min_pp", 0.2))
    min_blocks = int(selection.get("positive_blocks_min", 3))
    rows = {}
    for seed in (s1, s2):
        result = by_seed.get(seed)
        if result is None:
            continue
        rows[seed] = {
            "seed": seed,
            "decision": result.get("decision"),
            "valid": bool(result.get("valid", result.get("decision") != "invalid")),
            "L_pp": result.get("L_pp"),
            "B_pp": result.get("B_pp"),
            "L_exact_pp": result.get("L_exact_pp"),
            "B_exact_pp": result.get("B_exact_pp"),
            "loo_min_pp": ((result.get("stability") or {}).get("last") or {}).get("loo_min_pp"),
            "loo_min_exact_pp": ((result.get("stability") or {}).get("last") or {}).get("loo_min_exact_pp"),
            "positive_blocks": ((result.get("stability") or {}).get("last") or {}).get("positive_blocks"),
            "protection_triggered": bool((result.get("protection") or {}).get("triggered", False)),
            "protected_classes": list((result.get("protection") or {}).get("blocked_classes", [])),
            "interval_contains_zero": bool(
                ((result.get("stability") or {}).get("last") or {})
                .get("bootstrap", {}).get("contains_zero", False)),
        }
    missing = [seed for seed in (s1, s2) if seed not in rows]
    if missing:
        return {
            "status": "incomplete", "label_zh": "复核不完整（缺种子结果）",
            "passed": False, "training_sensitive": False,
            "missing_seeds": missing, "seeds": rows,
            "notes": ["最终复核需要 s1 与 s2 同一对候选/参照的同口径结果；缺一不宣布通过"],
        }
    invalid = [seed for seed in (s1, s2) if not rows[seed]["valid"]]
    if invalid:
        return {
            "status": "incomplete", "label_zh": "复核不完整（存在无效评测）",
            "passed": False, "training_sensitive": False,
            "invalid_seeds": invalid, "seeds": rows,
            "notes": ["存在无效回执：先按资格规则修正，再复核"],
        }
    Ls = {seed: _frac(rows[seed]["L_exact_pp"]) for seed in (s1, s2)}
    Bs = {seed: _frac(rows[seed]["B_exact_pp"]) for seed in (s1, s2)}
    mean_L = (Ls[s1] + Ls[s2]) / 2
    mean_B = (Bs[s1] + Bs[s2]) / 2
    both_last_positive = bool(Ls[s1] > 0 and Ls[s2] > 0)
    both_best_positive = bool(Bs[s1] > 0 and Bs[s2] > 0)
    direction_opposite = not (both_last_positive and both_best_positive)
    mean_ok = bool(mean_L >= final_mean)
    s2_row = rows[s2]
    s2_scene_blockers = []
    s2_loo = s2_row["loo_min_exact_pp"] if s2_row["loo_min_exact_pp"] is not None else s2_row["loo_min_pp"]
    if s2_loo is None or not (_frac(s2_loo) > 0):
        s2_scene_blockers.append("loo_min_not_positive")
    if s2_row["positive_blocks"] is None or int(s2_row["positive_blocks"]) < min_blocks:
        s2_scene_blockers.append("positive_blocks_below_min")
    s2_category_blockers = list(s2_row["protected_classes"]) if s2_row["protection_triggered"] else []
    s1_promoted = rows[s1]["decision"] == "promote"
    metrics_met = bool(not direction_opposite and mean_ok and not s2_scene_blockers
                       and not s2_category_blockers)
    passed = bool(s1_promoted and metrics_met)
    if direction_opposite:
        status = "training_sensitive"
        label = "训练敏感（至少一次 last 或 best 未为正/方向相反）"
    elif not s1_promoted:
        status = "c_star_review_only"
        label = "仅报告复核结果（s1 未晋级，C* 非获胜模型）"
    elif passed:
        status = "two_seed_consistent_pass"
        label = "两种子方向一致并通过复核"
    else:
        status = "not_passed"
        label = "未通过最终复核"
    return {
        "status": status,
        "label_zh": label,
        "passed": passed,
        "training_sensitive": bool(direction_opposite),
        "review_metrics_met": metrics_met,
        "mean_last_pp": _f(mean_L),
        "mean_last_exact_pp": _exact_str(mean_L),
        "range_last_pp": [_f(min(Ls.values())), _f(max(Ls.values()))],
        "mean_best_pp": _f(mean_B),
        "range_best_pp": [_f(min(Bs.values())), _f(max(Bs.values()))],
        "both_last_positive": both_last_positive,
        "both_best_positive": both_best_positive,
        "mean_last_ge_floor": mean_ok,
        "final_mean_last_min_pp": _f(final_mean),
        "s2_scene_blockers": s2_scene_blockers,
        "s2_category_blockers": s2_category_blockers,
        "s1_promoted": s1_promoted,
        "seeds": rows,
        "notes": [
            "s1、s2 分行报告同种子 Δ；均值为两次 last 的均值，范围为最小/最大",
            "s1 未晋级的 C* 仅报告复核结果，不能改成获胜模型",
            "任一次方向相反即训练敏感；绝不返回探索调参",
            "T0-new 只与 s1 比；普通验证、单次原点、10-TTA 三列分开",
        ],
    }


# ---------------------------------------------------------------- 训练名额与第九次拒绝
def _slot_category(slot, purpose=None):
    text = str(slot).strip().upper()
    if re.fullmatch(r"E\d+", text):
        return "exploration"
    if re.fullmatch(r"C\d+", text):
        return "confirmation"
    if re.fullmatch(r"V\d+", text):
        return "permanent_front"
    if purpose in ("exploration", "confirmation", "permanent_front", "permanent", "front"):
        return "permanent_front" if purpose in ("permanent", "front") else purpose
    return None


def budget_counts(used_slots, protocol=None):
    """汇总已占训练位；只读列表，不推定位次以外含义。"""
    protocol, _, _, budget, _, _ = _protocol_parts(protocol)
    used = [str(slot) for slot in (used_slots or [])]
    unique = []
    for slot in used:
        if slot not in unique:
            unique.append(slot)
    categories = {"exploration": [], "confirmation": [], "permanent_front": [], "other": []}
    for slot in unique:
        category = _slot_category(slot)
        categories[category or "other"].append(slot)
    return {
        "used": unique,
        "exploration_used": len(categories["exploration"]),
        "exploration_slots": categories["exploration"],
        "confirmation_used": len(categories["confirmation"]),
        "confirmation_slots_used": categories["confirmation"],
        "permanent_front_used": len(categories["permanent_front"]),
        "permanent_front_slots_used": categories["permanent_front"],
        "other_used": len(categories["other"]),
        "full_starts_used": len(unique),
        "exploration_max": int(budget.get("exploration_max", 8)),
        "confirmation_slots_max": int(budget.get("confirmation_slots", 3)),
        "permanent_front_slots_max": int(budget.get("permanent_front_slots", 2)),
        "max_full_starts": int(budget.get("max_full_starts", 13)),
        "allow_untriggered_fill": bool(budget.get("allow_untriggered_fill", False)),
    }


_UNCONDITIONAL_EXPLORATION = ("E01", "E02")


def authorize_training(slot, used_slots, *, protocol=None, purpose=None, triggered=None):
    """名额与触发校验；只返回允许/拒绝及原因，绝不启动作业。

    - 探索位 E01–E08 最多 8 个；已占满或请求 E09/新探索一律拒绝 ``no_ninth_exploration``。
    - 确认位 C01–C03、永久前视位 V01/V02 各自上限，且总正式启动 ≤13。
    - 已占用的位再次请求新启动被拒（续训不是新启动，走恢复流程）。
    - ``allow_untriggered_fill=False``：E03–E08 只有 ``triggered=True`` 才允许；
      未触发的空位不补。``triggered`` 可为布尔或 ``{slot: bool}`` 映射。
    - 失败返回 ``allowed=False``、稳定 ``code`` 与中文 ``reason``；成功 ``code="ok"``。
    """
    protocol, _, _, budget, _, _ = _protocol_parts(protocol)
    counts = budget_counts(used_slots, protocol)
    slot_text = str(slot).strip()
    upper = slot_text.upper()
    category = _slot_category(slot_text, purpose)
    flag = triggered.get(slot_text) if isinstance(triggered, Mapping) else triggered
    base = {
        "slot": slot_text,
        "category": category,
        "counts": counts,
        "triggered": flag,
        "next_training": "本函数只校验名额，不排队、不启动训练；实际执行须用户明确授权",
    }

    def refuse(code, reason):
        base.update({"allowed": False, "action": "refuse", "code": code, "reason": reason})
        return base

    def allow(note):
        base.update({"allowed": True, "action": "allow", "code": "ok", "reason": note})
        return base

    if not slot_text:
        return refuse("slot_missing", "缺少训练位编号")
    if upper in [item.upper() for item in counts["used"]]:
        return refuse("slot_already_started", f"{slot_text} 已占位；首次正式启动即占位，续训请走恢复流程，不重复占位")
    if category is None:
        return refuse("unregistered_slot", f"未登记的训练位 {slot_text!r}；不接受临时自造名额")
    max_full = counts["max_full_starts"]
    if counts["full_starts_used"] >= max_full:
        return refuse("full_start_budget_exhausted",
                      f"正式训练总名额已用 {counts['full_starts_used']}/{max_full}，任何新启动都被拒绝")
    if category == "exploration":
        max_exploration = counts["exploration_max"]
        match = re.fullmatch(r"E(\d+)", upper)
        number = int(match.group(1)) if match else None
        if counts["exploration_used"] >= max_exploration or (number is not None and number > max_exploration):
            return refuse("no_ninth_exploration",
                          f"探索已用 {counts['exploration_used']}/{max_exploration}；拒绝第九次探索/新探索，退回项不追加训练，空位不补")
        if number is not None and not (1 <= number <= max_exploration):
            return refuse("unregistered_slot", f"探索位只登记 E01–E{max_exploration:02d}，{slot_text} 未登记")
        if upper not in _UNCONDITIONAL_EXPLORATION and not budget.get("allow_untriggered_fill", False):
            if flag is not True:
                return refuse("untriggered_slot_not_allowed",
                              f"{upper} 为条件/后续探索位，只有 triggered=True 才允许启动；未触发不填、不补")
        return allow(f"{upper} 允许登记启动（探索 {counts['exploration_used'] + 1}/{max_exploration}，总 {counts['full_starts_used'] + 1}/{max_full}）")
    if category == "confirmation":
        limit = counts["confirmation_slots_max"]
        match = re.fullmatch(r"C(\d+)", upper)
        number = int(match.group(1)) if match else None
        if counts["confirmation_used"] >= limit:
            return refuse("confirmation_budget_exhausted",
                          f"复核确认位已用 {counts['confirmation_used']}/{limit}")
        if number is None or not (1 <= number <= limit):
            return refuse("unregistered_slot", f"复核位只登记 C01–C{limit:02d}，{slot_text} 未登记")
        return allow(f"{upper} 允许登记启动（确认 {counts['confirmation_used'] + 1}/{limit}，总 {counts['full_starts_used'] + 1}/{max_full}）")
    if category == "permanent_front":
        limit = counts["permanent_front_slots_max"]
        match = re.fullmatch(r"V(\d+)", upper)
        number = int(match.group(1)) if match else None
        if counts["permanent_front_used"] >= limit:
            return refuse("permanent_front_budget_exhausted",
                          f"永久前视专训位已用 {counts['permanent_front_used']}/{limit}")
        if number is None or not (1 <= number <= limit):
            return refuse("unregistered_slot", f"永久前视位只登记 V01–V{limit:02d}，{slot_text} 未登记")
        return allow(f"{upper} 允许登记启动（前视 {counts['permanent_front_used'] + 1}/{limit}，总 {counts['full_starts_used'] + 1}/{max_full}）")
    return refuse("unregistered_slot", f"未登记的训练位 {slot_text!r}")


def decision_summary(result):
    """一行中文摘要，便于 CLI/日志打印；不改动结果。"""
    label = result.get("decision_label_zh") or OUTCOME_LABELS_ZH.get(result.get("decision"), "?")
    parts = [f"[{label}] candidate={result.get('candidate_id')} reference={result.get('reference_id')}"]
    if "L_pp" in result:
        parts.append(f"L={result['L_pp']:+.4f}pp B={result.get('B_pp', float('nan')):+.4f}pp")
    if result.get("failed_checks"):
        parts.append("failed=" + ",".join(result["failed_checks"][:6]))
    next_training = result.get("next_training") or {}
    if next_training.get("action"):
        parts.append(next_training["action"])
    return " | ".join(parts)


__all__ = [
    "SCHEMA", "PROTOCOL_PATH", "OUTCOME_LABELS_ZH", "ELIGIBILITY_CHECKS", "DecisionError",
    "load_protocol", "scene_blocks", "decide", "choose_winner", "final_review",
    "budget_counts", "authorize_training", "decision_summary",
]
