"""V3 报表：读取评测摘要与场景矩阵，产出六份 CSV、可复算整数场景矩阵与决策记录。

六份 CSV（``v3_protocol.json -> outputs``）：

- ``conditions.csv``：每角色×种子×工况。绝对 mIoU、对直接参照和 D0 的 Δ、相对 clean
  掉分、两模型掉分之差；缺图改善必须与正常分并列。
- ``regions.csv``：每条件×固定区（front/other/outside 互斥；all 全场；
  ``non_front = other + outside`` 的混淆相加后**重算**，不平均区域 mIoU）。
- ``transitions.csv``：每对×分区×真值类四格与变化率；按类 ΔIoU 标出前五受益、
  前五受损，另标重点类。四格只来自同点配对（``pairing.py``），不能从两张混淆矩阵反推。
- ``residuals.csv``：位组合、unknown 覆盖、切片错点、可作用数、场景数、最大场景份额、
  U、机制读数、下次训练与放弃理由（来自 ``route.ResidualAccumulator``）。
- ``stability.csv``：角色、种子、L/B、五组差值、留一最小/最大、影响场景、配对区间、
  重点类保护与最终处置。
- ``cost.csv``：同机同精度 batch 1、≥50 帧预热、≥500 配对计时帧、AB/BA 交错；
  整体端到端与纯网络分列，P50/P95、峰值显存、参数总量/活跃量、图像调用、卡时、
  相对 D0 与直接参照增幅；诊断计时关闭。未提供计时证据时只写表头并标 pending，
  绝不伪填数值。

写出纪律：

- 场景矩阵使用 int64 整数累计；导出 JSON 保留评测原始场景行序，不排序、不重排。
- CSV 空值为空字符串；布尔固定写 ``true``/``false``；浮点用可往返十进制表示；
  **禁止 NaN/Infinity**（遇到即报错，不静默写 nan）。
- 全部文件先写同目录临时文件、fsync、``os.replace`` 原子落盘；同名不同身份
  （run/role/tta/condition/head/参照/协议）已有结果拒绝覆盖；同身份可幂等重写。
- 目录布局：``<output_root>/<run_id>/<role>/tta<1|10>/<condition>/<head>/``。
- 只保存聚合整数、计数、摘要与少量样例键；不保存逐点概率、logits、预测类别或特征。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace as dataclass_replace
from fractions import Fraction
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid

import numpy as np

from .pairing import (
    CLASS_NAMES, CLASSES, PairingError, as_count_matrix, class_iou_delta_pp,
    export_pair_matrices, matrix_metrics, miou_fraction, miou_pct,
)
from .decision import (
    DecisionError, ELIGIBILITY_CHECKS, OUTCOME_LABELS_ZH, authorize_training,
    budget_counts, choose_winner, decide, decision_summary, final_review, load_protocol,
    scene_blocks,
)
from .route import ALL_SLICES, RESIDUAL_COLUMNS, ResidualAccumulator, summarize_route

SCHEMA = "v3_reports_v1"
MATRIX_SCHEMA = "v3_scene_matrices_v1"
OUTPUT_FILES = ("conditions.csv", "regions.csv", "transitions.csv", "residuals.csv",
                "stability.csv", "cost.csv")
MAIN_CONDITIONS = ("clean", "only_front", "none")
ROLES = ("last", "best")
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_.-]+$")
_ORIGIN_FIELDS = ("run_id", "slot", "model", "treatment", "train_view", "seed",
                  "protocol_hash", "role", "epoch", "weight_hash", "tta", "aug_hash",
                  "condition", "head", "frames")
_NONFINITE = float("nan")


class ReportError(ValueError):
    """报表输入/写出不合法。"""


class IngestError(ReportError):
    """评测摘要或场景矩阵不合法。"""


class ReportConflictError(ReportError):
    """同名输出目录已有不同身份的结果，拒绝覆盖。"""


def _reject_constant(token):
    raise IngestError(f"JSON 出现非有限常量 {token!r}；回执必须为有限数值")


# ---------------------------------------------------------------- 原子写与 JSON/CSV 纪律
def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        if not math.isfinite(number):
            raise ReportError(f"JSON 不允许非有限数值：{value!r}")
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"不可序列化类型：{type(value).__name__}")


def jsonable(value):
    """递归转 JSON 安全对象；非有限浮点一律报错。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ReportError(f"不允许非有限数值：{value!r}")
        return number
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    raise TypeError(f"不可转为 JSON 的类型：{type(value).__name__}")


def _write_temp(directory, target_name, data):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target_name}.", suffix=".tmp", dir=str(directory))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return Path(temporary)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_write_bytes(path, data):
    """同目录临时文件 + fsync + os.replace；返回写入字节数。"""
    path = Path(path)
    data = bytes(data)
    temporary = _write_temp(path.parent, path.name, data)
    try:
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return len(data)


def atomic_write_text(path, text, encoding="utf-8"):
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path, payload):
    text = json.dumps(jsonable(payload), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    return atomic_write_text(path, text)


def csv_cell(value):
    """CSV 单元格式：None→空串；bool→true/false；非有限浮点报错；浮点用往返表示。"""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ReportError(f"CSV 不允许 NaN/Infinity：{value!r}")
        if number == 0:
            return "0"
        return repr(number)
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, Mapping)):
        return json.dumps(jsonable(value), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    return str(value)


def csv_text(columns, rows):
    """按列顺序生成 CSV 文本（\\n 行尾，UTF-8，无 NaN）。"""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(list(columns))
    for row in rows:
        writer.writerow([csv_cell(row.get(column)) for column in columns])
    return buffer.getvalue()


def atomic_write_csv(path, columns, rows):
    return atomic_write_text(path, csv_text(columns, rows))


# ---------------------------------------------------------------- 输出目录与身份隔离
def _safe_segment(value, name):
    text = str(value)
    if not text or not _SAFE_SEGMENT.fullmatch(text) or text in (".", ".."):
        raise ReportError(f"{name} 不是安全的路径段：{value!r}")
    return text


def report_output_dir(root, *, run_id, role, tta, condition, head):
    """``<root>/<run_id>/<role>/tta<1|10>/<condition>/<head>/``；各段严格校验。"""
    run_id = _safe_segment(run_id, "run_id")
    role = str(role)
    if role not in ROLES:
        raise ReportError(f"role 只允许 last/best，实际 {role!r}")
    try:
        tta = int(tta)
    except (TypeError, ValueError) as error:
        raise ReportError(f"tta 必须是 1 或 10：{tta!r}") from error
    if tta not in (1, 10):
        raise ReportError(f"tta 只允许 1 或 10，实际 {tta!r}")
    if tta == 10 and role == "best":
        raise ReportError("best 角色不得使用 TTA=10（协议 tta10_roles 仅 last）")
    condition = _safe_segment(condition, "condition")
    head = _safe_segment(head, "head")
    return Path(root) / run_id / role / f"tta{tta}" / condition / head


def _check_output_conflicts(out_dir, identity):
    """已有同名目录：有清单则身份必须一致；有文件无清单或身份不同均拒绝覆盖。"""
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise ReportConflictError(f"输出路径已存在且不是目录：{out_dir}")
    manifest_path = out_dir / "report_manifest.json"
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ReportConflictError(f"已有报表清单不可读，拒绝覆盖：{manifest_path}（{error}）") from error
        old_identity = old.get("identity")
        if old_identity != identity:
            raise ReportConflictError(
                f"同名输出目录已有不同身份结果，拒绝覆盖：{out_dir}；"
                f"已有身份 {old_identity}，本次 {identity}")
        return
    if any(out_dir.iterdir()):
        raise ReportConflictError(f"输出目录非空但没有报表清单，拒绝覆盖未知来源文件：{out_dir}")


# ---------------------------------------------------------------- 评测摘要读取
@dataclass(frozen=True)
class EvalRecord:
    """一份评测回执的规范化视图：身份 + 原始行序整数场景矩阵 + 复算指标。"""

    run_id: str
    role: str
    seed: int
    tta: int
    condition: str
    head: str
    frames: int
    scene_ids: tuple
    scene_matrices: tuple
    matrix: np.ndarray = field(repr=False)
    miou_exact: Fraction = field(repr=False)
    metrics: Mapping
    scene_frames: tuple | None = None
    slot: str | None = None
    model: str | None = None
    treatment: str | None = None
    train_view: str | None = None
    protocol_hash: str | None = None
    epoch: int | None = None
    weight: str | None = None
    weight_hash: str | None = None
    aug_hash: str | None = None
    data_manifest_hash: str | None = None
    mapping_hash: str | None = None
    frame_hash: str | None = None
    regions: Mapping | None = None
    timing: Mapping | None = None
    peak_gpu_bytes: int | None = None
    params_total: int | None = None
    params_active: int | None = None
    validity_flags: Mapping | None = None
    validity_failures: tuple = ()
    source: str | None = None

    @property
    def output_head(self):
        return self.head

    @property
    def scenes(self):
        return len(self.scene_ids)

    def identity(self):
        return {
            "run_id": self.run_id, "role": self.role, "seed": int(self.seed),
            "tta": int(self.tta), "condition": self.condition, "head": self.head,
            "frames": int(self.frames),
        }


def _metrics_public(matrix):
    metrics = matrix_metrics(matrix)
    per_class = []
    for item in metrics["per_class"]:
        entry = {key: value for key, value in item.items() if key != "iou_fraction"}
        per_class.append(entry)
    return {
        "miou_pct": metrics["miou_pct"],
        "miou_exact_pp": str(metrics["miou_exact"]),
        "macc_pct": metrics["macc_pct"],
        "oa_pct": metrics["oa_pct"],
        "labelled_points": metrics["labelled_points"],
        "per_class": per_class,
    }


def _first_string(mapping, keys):
    for key in keys:
        if isinstance(mapping, Mapping):
            value = mapping.get(key)
        else:
            value = getattr(mapping, key, None)
        if isinstance(value, str) and value:
            return value
    return None


def _decode_scene_payload(raw, label="scene_matrix"):
    """把各种形状的场景矩阵载荷规范成 ``(tokens|None, list_of_16x16_int64, frames|None)``。"""
    if isinstance(raw, np.ndarray):
        return None, raw, None
    if isinstance(raw, Mapping):
        container_keys = ("matrices", "scene_matrices", "scene_matrix", "scene_confusion",
                          "confusion", "confusion_matrices")
        matrix_keys = [key for key in container_keys if key in raw]
        if matrix_keys:
            inner = raw[matrix_keys[0]]
            tokens = None
            for key in ("scenes", "scene_ids", "scene_tokens", "tokens", "scene_order", "scene_id"):
                value = raw.get(key)
                if isinstance(value, (list, tuple, np.ndarray)) and not isinstance(value, str):
                    tokens = [str(item) for item in list(value)]
                    break
            frames = None
            for key in ("scene_frames", "frame_count", "frames_per_scene"):
                value = raw.get(key)
                if value is not None:
                    frames = value
                    break
            sub_tokens, sub_mats, sub_frames = _decode_scene_payload(inner, f"{label}.{matrix_keys[0]}")
            return (tokens if tokens is not None else sub_tokens), sub_mats, (
                frames if frames is not None else sub_frames)
        if "matrix" in raw and ("scene_token" in raw or "scene" in raw or "token" in raw):
            token = str(raw.get("scene_token", raw.get("scene", raw.get("token"))))
            return [token], [raw["matrix"]], None
        # token -> matrix / {"matrix": ...}
        tokens = [str(key) for key in raw.keys()]
        values = []
        for key, value in raw.items():
            if isinstance(value, Mapping) and "matrix" in value:
                values.append(value["matrix"])
            else:
                values.append(value)
        return tokens, values, None
    if isinstance(raw, (list, tuple)):
        if raw and all(isinstance(item, Mapping) and "matrix" in item for item in raw):
            tokens = []
            matrices = []
            have_tokens = True
            for item in raw:
                token = item.get("scene_token", item.get("scene", item.get("token")))
                if token is None:
                    have_tokens = False
                tokens.append(str(token) if token is not None else "")
                matrices.append(item["matrix"])
            return (tokens if have_tokens else None), matrices, None
        return None, list(raw), None
    raise IngestError(f"{label}: 无法识别的场景矩阵载荷类型 {type(raw).__name__}")


def _load_scene_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as data:
                keys = list(data.files)
                tokens = None
                for key in ("scenes", "scene_ids", "scene_tokens", "tokens", "scene_order"):
                    if key in keys:
                        tokens = [str(item) for item in np.asarray(data[key]).tolist()]
                        break
                frames = None
                for key in ("scene_frames", "frame_count"):
                    if key in keys:
                        frames = [int(item) for item in np.asarray(data[key]).tolist()]
                        break
                matrix_key = None
                for key in ("matrices", "scene_matrices", "scene_matrix", "confusion",
                            "confusion_matrices", "scene_confusion"):
                    if key in keys:
                        matrix_key = key
                        break
                if matrix_key is None:
                    metadata = {"class_names", "scenes", "scene_ids", "scene_tokens", "tokens",
                                "scene_order", "scene_frames", "frame_count"}
                    candidates = [key for key in keys if key not in metadata
                                  and np.asarray(data[key]).dtype.kind in "iu"
                                  and np.asarray(data[key]).ndim in (2, 3)]
                    if len(candidates) != 1:
                        raise IngestError(
                            f"{path}: npz 无法唯一识别场景矩阵键（候选 {candidates}；已知键 {keys}）")
                    matrix_key = candidates[0]
                raw = np.array(data[matrix_key])
        except IngestError:
            raise
        except Exception as error:
            raise IngestError(f"读取场景矩阵 npz 失败：{path}（{error}）") from error
        return tokens, raw, frames
    if suffix == ".npy":
        try:
            raw = np.load(path, allow_pickle=False)
        except Exception as error:
            raise IngestError(f"读取场景矩阵 npy 失败：{path}（{error}）") from error
        return None, raw, None
    if suffix in (".json", ".txt", ""):
        try:
            text = path.read_text(encoding="utf-8-sig")
            payload = json.loads(text, parse_constant=_reject_constant)
        except IngestError:
            raise
        except Exception as error:
            raise IngestError(f"读取场景矩阵 JSON 失败：{path}（{error}）") from error
        return _decode_scene_payload(payload, str(path))
    raise IngestError(f"不支持的场景矩阵文件类型：{path}")


def _coerce_scene_matrices(raw, label="scene_matrix"):
    """转成 (S,16,16) int64 并逐矩阵校验；保留原有行序。"""
    array = np.asarray(raw)
    if array.dtype.kind not in "iu":
        raise IngestError(f"{label} 必须是整数矩阵（int64），实际 dtype={array.dtype}")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise IngestError(f"{label} 超出 int64 范围")
    array = array.astype(np.int64, copy=True)
    if array.ndim == 2:
        if array.shape == (CLASSES, CLASSES):
            array = array[None, :, :]
        elif array.shape[0] in (1,) and array.shape[1] == CLASSES * CLASSES:
            array = array.reshape(1, CLASSES, CLASSES)
        elif array.shape[1] == CLASSES * CLASSES:
            array = array.reshape(array.shape[0], CLASSES, CLASSES)
        else:
            raise IngestError(f"{label} 形状无法解释为 16x16 场景矩阵：{array.shape}")
    elif array.ndim == 3:
        if array.shape[1:] == (CLASSES, CLASSES):
            pass
        elif array.shape[1] * array.shape[2] == CLASSES * CLASSES:
            array = array.reshape(array.shape[0], CLASSES, CLASSES)
        else:
            raise IngestError(f"{label} 形状无法解释为 (S,16,16)：{array.shape}")
    else:
        raise IngestError(f"{label} 维度必须是 2 或 3，实际 {array.shape}")
    matrices = []
    for index in range(array.shape[0]):
        try:
            matrices.append(as_count_matrix(array[index], f"{label}[{index}]"))
        except PairingError as error:
            raise IngestError(str(error)) from error
    if not matrices:
        raise IngestError(f"{label} 没有任何场景矩阵")
    return matrices


def _normalize_frames_value(value, tokens, label):
    if value is None:
        return None
    if isinstance(value, Mapping):
        if set(map(str, value.keys())) != set(tokens):
            raise IngestError(f"{label}: 帧数映射的场景集合与 scenes 不同")
        try:
            return tuple(int(value.get(token, value.get(str(token)))) for token in tokens)
        except (TypeError, ValueError) as error:
            raise IngestError(f"{label}: 帧数不是整数") from error
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) != len(tokens):
            raise IngestError(f"{label}: 逐场景帧数长度 {len(value)} 与场景数 {len(tokens)} 不一致")
        try:
            result = tuple(int(item) for item in value)
        except (TypeError, ValueError) as error:
            raise IngestError(f"{label}: 帧数不是整数") from error
        if any(item < 0 for item in result):
            raise IngestError(f"{label}: 帧数不能为负")
        return result
    raise IngestError(f"{label}: 无法识别逐场景帧数格式 {type(value).__name__}")


def ingest_eval_summary(source, *, scene_matrix=None, regions=None, role=None, tta=None,
                        condition=None, head=None, scene_tokens=None, scene_frames=None,
                        protocol=None, allow_partial=False):
    """读取一份 V3 评测摘要（路径或映射）+ 场景矩阵，返回 :class:`EvalRecord`。

    接受 ``evaluate summary.json`` 的常见形态：
    - 摘要内嵌 ``scene_confusion``（``{token: 256 list}`` 或 ``{token: [[16x16]]}``）、
      ``scene_matrices``、``{"scenes":[...],"matrices":[...]}``；
    - 摘要内 ``scene_confusion_path`` / ``scene_matrix_path`` / ``artifacts`` 指向
      ``.npz``/``.json``/``.npy``（相对摘要目录解析）；
    - 调用方另给 ``scene_matrix=``（路径或载荷）；多种来源同时存在时要求逐项一致。
    强制校验：role∈{last,best}（resume 拒绝）、tta∈{1,10} 且 best 不得 TTA10、
    seed∈{24549500,24549501}、epoch 与角色相符（last=50）、场景行序唯一且各来源一致、
    16x16 非负 int64、帧数/逐场景帧数一致、默认要求 150 场景/6,019 帧
    （``allow_partial=True`` 仅调试）、摘要 ``overall.miou_pct`` 与矩阵复算一致、
    固定区 front+other+outside 相加等于全场。
    本函数只读数据，不加载权重、不启动评测。
    """
    protocol = load_protocol(protocol)
    protocol, _, _, budget, data, train = (
        protocol, protocol.get("selection") or {}, protocol.get("route") or {},
        protocol.get("budget") or {}, protocol.get("data") or {}, protocol.get("train") or {})
    source_path = None
    base_dir = Path.cwd()
    if isinstance(source, (str, Path)):
        source_path = Path(source).expanduser()
        if not source_path.is_file():
            raise IngestError(f"评测摘要不存在：{source_path}")
        base_dir = source_path.resolve().parent
        try:
            summary = json.loads(source_path.read_text(encoding="utf-8-sig"),
                                 parse_constant=_reject_constant)
        except IngestError:
            raise
        except Exception as error:
            raise IngestError(f"读取评测摘要失败：{source_path}（{error}）") from error
        source_label = str(source_path.resolve())
    elif isinstance(source, Mapping):
        summary = dict(source)
        source_label = "<mapping>"
    else:
        raise IngestError("source 必须是 summary.json 路径或映射")
    if not isinstance(summary, Mapping):
        raise IngestError("评测摘要顶层必须是 JSON 对象")
    identity = summary.get("identity") if isinstance(summary.get("identity"), Mapping) else {}
    nested_protocol = summary.get("protocol") if isinstance(summary.get("protocol"), Mapping) else {}
    nested_lab = nested_protocol.get("lab") if isinstance(nested_protocol.get("lab"), Mapping) else {}
    if not nested_lab and isinstance(nested_protocol.get("protocol"), Mapping):
        inner = nested_protocol["protocol"]
        nested_lab = inner.get("lab") if isinstance(inner.get("lab"), Mapping) else {}
    # 真实 V3 评测回执：权重校验元数据写入顶层 v3_weight（checkpoint.validate_weight_for_eval），
    # 有效配置的协议哈希/数据摘要等位于 summary.protocol.v3；均作为身份字段来源。
    v3_weight = summary.get("v3_weight") if isinstance(summary.get("v3_weight"), Mapping) else {}
    nested_v3 = nested_protocol.get("v3") if isinstance(nested_protocol.get("v3"), Mapping) else {}
    containers = (summary, identity, v3_weight, nested_v3)

    def pick(name, *aliases):
        for key in (name,) + aliases:
            for container in containers:
                if key in container and container[key] is not None:
                    return container[key]
        return None

    run_id = pick("run_id") or nested_protocol.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise IngestError(f"{source_label}: 缺 run_id（实际运行编号，不是静态配置 id）")
    role_value = role if role is not None else pick("role")
    if role_value is None:
        role_value = identity.get("role")
    if role_value is None:
        raise IngestError(f"{source_label}: 缺 role（V3 报表必须显式 last 或 best；不接受隐式默认）")
    role_value = str(role_value)
    if role_value not in ROLES:
        raise IngestError(f"{source_label}: role={role_value!r} 非法；只允许 last/best（resume/他人角色拒绝）")
    condition_value = condition if condition is not None else pick("condition")
    if not isinstance(condition_value, str) or not condition_value:
        raise IngestError(f"{source_label}: 缺 condition")
    condition_value = _safe_segment(condition_value, "condition")
    head_value = head if head is not None else pick("output_head", "head")
    if head_value is None:
        # 旧/纯点 PTv3 回执把输出头写在目录/status.json 而未写进 summary；按模型形态取主头。
        if "outputs" in summary and isinstance(summary.get("outputs"), Mapping):
            head_value = "fused"
        elif isinstance(summary.get("scene"), Mapping) or str(summary.get("schema", "")).startswith("ptv3"):
            head_value = "main"
        else:
            head_value = "final"
    head_value = _safe_segment(head_value, "head")
    try:
        tta_value = int(tta) if tta is not None else None
    except (TypeError, ValueError) as error:
        raise IngestError(f"{source_label}: tta 不是整数") from error
    # 融合评测：tta 是整数；纯点 T0 评测：tta 是 tta_info 映射（含 test_aug_count/tta_groups）。
    raw_tta = summary.get("tta")
    tta_info = raw_tta if isinstance(raw_tta, Mapping) else {}
    summary_tta_raw = raw_tta if raw_tta is not None and not isinstance(raw_tta, Mapping) else None
    test_count_raw = summary.get("test_aug_count", tta_info.get("test_aug_count"))
    for candidate_tta in (summary_tta_raw, test_count_raw):
        if candidate_tta is None:
            continue
        try:
            candidate_value = int(candidate_tta)
        except (TypeError, ValueError) as error:
            raise IngestError(f"{source_label}: 摘要 tta/test_aug_count 不是整数：{candidate_tta!r}") from error
        if summary_tta_raw is not None and candidate_tta is test_count_raw and candidate_value != int(summary_tta_raw):
            raise IngestError(f"{source_label}: 摘要 tta={summary_tta_raw} 与 test_aug_count={test_count_raw} 不一致")
        if tta_value is not None and tta_value != candidate_value:
            raise IngestError(f"{source_label}: 传入 tta={tta_value} 与摘要 tta={candidate_value} 冲突")
        tta_value = candidate_value
    if tta_value is None:
        raise IngestError(f"{source_label}: 缺 tta（1 或 10）")
    if tta_value not in (1, 10):
        raise IngestError(f"{source_label}: tta={tta_value} 非法；只允许 1 或 10")
    if tta_value == 10 and role_value == "best":
        raise IngestError(f"{source_label}: best 角色不得使用 TTA=10（协议 tta10_roles 仅 last）")
    pipelines = summary.get("tta_pipelines", summary.get("test_aug", summary.get("tta_groups")))
    if pipelines is None and isinstance(tta_info.get("tta_groups"), (list, tuple)) and tta_info.get("tta_groups"):
        pipelines = tta_info["tta_groups"]
    if pipelines is not None:
        if not isinstance(pipelines, (list, tuple)) or len(pipelines) != tta_value:
            raise IngestError(f"{source_label}: tta_pipelines 数量 {len(pipelines) if isinstance(pipelines, (list, tuple)) else '?'} 与实际 tta={tta_value} 不一致")

    seed_raw = pick("seed")
    if seed_raw is None:
        seed_raw = nested_protocol.get("seed")
    if seed_raw is None and isinstance(nested_protocol.get("protocol"), Mapping):
        seed_raw = nested_protocol["protocol"].get("seed")
    if seed_raw is None and isinstance(nested_protocol.get("train"), Mapping):
        seed_raw = nested_protocol["train"].get("seed")
    if seed_raw is None:
        raise IngestError(f"{source_label}: 缺 seed，无法校验训练身份")
    try:
        seed = int(seed_raw)
    except (TypeError, ValueError) as error:
        raise IngestError(f"{source_label}: seed 不是整数：{seed_raw!r}") from error
    allowed_seeds = {int(train.get("s1", 24549500)), int(train.get("s2", 24549501))}
    if seed not in allowed_seeds:
        raise IngestError(f"{source_label}: seed={seed} 不在 V3 白名单 {sorted(allowed_seeds)}")
    if role_value == "last" and seed not in (int(train.get("s1", 24549500)), int(train.get("s2", 24549501))):
        raise IngestError(f"{source_label}: last 角色 seed={seed} 非法")

    epoch_raw = pick("epoch")
    if epoch_raw is None and role_value == "best":
        epoch_raw = summary.get("best_epoch")
    if epoch_raw is None and role_value == "last":
        epoch_raw = summary.get("last_epoch")
    epoch = None
    if epoch_raw is not None:
        try:
            epoch = int(epoch_raw)
        except (TypeError, ValueError) as error:
            raise IngestError(f"{source_label}: epoch 不是整数：{epoch_raw!r}") from error
        last_epoch = int((protocol.get("eval") or {}).get("last_epoch", 50))
        epochs_per_run = int(budget.get("epochs_per_full_run", 50))
        if role_value == "last" and epoch != last_epoch:
            raise IngestError(f"{source_label}: last 角色必须来自真实第 {last_epoch} 轮，实际 epoch={epoch}")
        if role_value == "best" and not (1 <= epoch <= epochs_per_run):
            raise IngestError(f"{source_label}: best 角色 epoch={epoch} 超出 1..{epochs_per_run}")

    slot = pick("slot", "experiment", "experiment_id")
    model = pick("model", "model_name")
    treatment = pick("treatment")
    train_view = pick("train_view")
    protocol_hash = pick("protocol_hash")
    weight = pick("weight", "weight_path")
    weight_hash = pick("weight_hash", "weight_sha256")
    aug_hash = pick("aug_hash")
    data_manifest_hash = pick("data_manifest_hash")
    mapping_hash = pick("mapping_hash")
    frame_hash = pick("frame_hash")
    for name, value in (("model", model), ("treatment", treatment), ("train_view", train_view)):
        if value is None:
            value = nested_lab.get(name)
        if value is not None and name == "model":
            model = value
        if value is not None and name == "treatment":
            treatment = value
        if value is not None and name == "train_view":
            train_view = value

    # ---- 场景矩阵：内嵌 / 路径 / artifacts / 外部参数，多源必须逐项一致
    payloads = []  # (label, tokens|None, list[int64 16x16], frames|None)

    def add_payload(label, tokens_or_raw, raw_matrices=None, frames_value=None):
        if raw_matrices is None:
            tokens_value, raw_value, frames_inline = _decode_scene_payload(tokens_or_raw, label)
            matrices = _coerce_scene_matrices(raw_value, label)
        else:
            tokens_value = tokens_or_raw
            matrices = _coerce_scene_matrices(raw_matrices, label)
            frames_inline = None
        payloads.append((label, tokens_value, matrices,
                         frames_value if frames_value is not None else frames_inline))

    embedded = None
    embedded_label = None
    # F05a 等双头回执同时写 scene_confusion（fused）与 scene_confusion_point_head；
    # 显式 head=point_head 时优先取对应头的矩阵，避免把点头矩阵与融合头 overall 混用。
    head_specific = (f"scene_confusion_{head_value}", f"scene_matrices_{head_value}",
                     f"scene_matrix_{head_value}")
    for key in head_specific:
        if summary.get(key) is not None:
            embedded = summary[key]
            embedded_label = f"summary.{key}"
            break
    if embedded is None:
        for key in ("scene_matrices", "scene_confusion", "scene_matrix", "matrices"):
            if summary.get(key) is not None:
                embedded = summary[key]
                embedded_label = f"summary.{key}"
                break
    if embedded is None and isinstance(summary.get("scene"), Mapping):
        # 纯点 PTv3 评测：逐场景在 summary.scene.confusion（附 frame_count 映射）。
        scene_block = summary["scene"]
        raw_scene = scene_block.get("confusion", scene_block.get("scene_confusion"))
        if raw_scene is not None:
            embedded = raw_scene
            embedded_label = "summary.scene.confusion"
            if summary.get("scene_frames") is None and summary.get("frame_count") is None:
                frames_map = scene_block.get("frame_count")
                if isinstance(frames_map, Mapping) and frames_map:
                    frames_candidates_extra = frames_map  # 在下方 frames 解析统一规范化
                else:
                    frames_candidates_extra = None
            else:
                frames_candidates_extra = None
        else:
            frames_candidates_extra = None
    else:
        frames_candidates_extra = None
    if embedded is None:
        artifacts = summary.get("artifacts")
        if isinstance(artifacts, Mapping):
            for key in ("scene_confusion.json", "scene_matrices.json", "scene_confusion",
                        "scene_matrices", "scene_matrix.npz"):
                if key in artifacts and artifacts[key] is not None:
                    value = artifacts[key]
                    if isinstance(value, str):
                        embedded = Path(value) if Path(value).is_absolute() else base_dir / value
                        embedded_label = f"artifacts.{key}"
                    else:
                        embedded = value
                        embedded_label = f"artifacts.{key}"
                    break
    if embedded is None:
        for key in ("scene_confusion_path", "scene_matrix_path", "scene_matrices_path",
                    "scene_confusion_npz", "scene_confusion_file"):
            if summary.get(key):
                candidate_path = Path(str(summary[key]))
                embedded = candidate_path if candidate_path.is_absolute() else base_dir / candidate_path
                embedded_label = f"summary.{key}"
                break
    try:
        if embedded is not None:
            if isinstance(embedded, (str, Path)):
                tokens_value, raw_value, frames_value = _load_scene_file(embedded)
                add_payload(embedded_label, tokens_value, raw_value, frames_value)
            else:
                add_payload(embedded_label, embedded)
        if scene_matrix is not None:
            if isinstance(scene_matrix, (str, Path)):
                path = Path(scene_matrix)
                tokens_value, raw_value, frames_value = _load_scene_file(path)
                add_payload(f"scene_matrix={path}", tokens_value, raw_value, frames_value)
            else:
                add_payload("scene_matrix", scene_matrix)
    except IngestError:
        raise
    except Exception as error:
        raise IngestError(f"{source_label}: 解析场景矩阵失败：{error}") from error
    if not payloads:
        raise IngestError(
            f"{source_label}: 缺逐场景 16x16 混淆矩阵（summary.scene_confusion / scene_matrices / "
            "scene_confusion_path 或 scene_matrix= 路径）；不能用全场汇总矩阵替代")

    summary_tokens = None
    for key in ("scene_ids", "scene_tokens", "scene_order", "scenes"):
        value = summary.get(key)
        if isinstance(value, (list, tuple)) and value and all(isinstance(item, str) for item in value):
            summary_tokens = [str(item) for item in value]
            break
    token_candidates = []
    if scene_tokens is not None:
        token_candidates.append(("scene_tokens=", [str(item) for item in scene_tokens]))
    if summary_tokens is not None:
        token_candidates.append(("summary.scenes", summary_tokens))
    for label, tokens_value, matrices, _ in payloads:
        if tokens_value is not None:
            token_candidates.append((label, list(tokens_value)))
    final_tokens = None
    final_source = None
    for label, candidate in token_candidates:
        if final_tokens is None:
            final_tokens, final_source = candidate, label
        elif candidate != final_tokens:
            raise IngestError(
                f"{source_label}: 场景 token 行序不一致（{final_source} vs {label}）；禁止重排或只取交集")
    if final_tokens is None:
        raise IngestError(f"{source_label}: 缺场景 token 行序列表（scenes/scene_ids）")
    if len(set(final_tokens)) != len(final_tokens):
        raise IngestError(f"{source_label}: 场景 token 重复")
    final_matrices = None
    for label, _, matrices, _ in payloads:
        if final_matrices is None:
            final_matrices = matrices
        elif len(matrices) != len(final_matrices) or any(
                not np.array_equal(a, b) for a, b in zip(matrices, final_matrices)):
            raise IngestError(f"{source_label}: 多个来源的场景矩阵不一致（{label}）")
    if final_matrices is None or len(final_matrices) != len(final_tokens):
        raise IngestError(
            f"{source_label}: 场景矩阵数 {0 if final_matrices is None else len(final_matrices)} 与 token 数 {len(final_tokens)} 不一致")
    frames_candidates = []
    if scene_frames is not None:
        frames_candidates.append(("scene_frames=", _normalize_frames_value(scene_frames, final_tokens, "scene_frames=")))
    summary_frames = summary.get("scene_frames", summary.get("frame_count"))
    if summary_frames is not None:
        frames_candidates.append(("summary.scene_frames", _normalize_frames_value(summary_frames, final_tokens, "summary.scene_frames")))
    if frames_candidates_extra is not None:
        frames_candidates.append(("summary.scene.frame_count",
                                  _normalize_frames_value(frames_candidates_extra, final_tokens,
                                                          "summary.scene.frame_count")))
    for label, _, _, frames_value in payloads:
        if frames_value is not None:
            frames_candidates.append((label, _normalize_frames_value(frames_value, final_tokens, label)))
    final_scene_frames = None
    final_frames_source = None
    for label, candidate in frames_candidates:
        if final_scene_frames is None:
            final_scene_frames, final_frames_source = candidate, label
        elif candidate != final_scene_frames:
            raise IngestError(f"{source_label}: 逐场景帧数不一致（{final_frames_source} vs {label}）")
    frames_raw = summary.get("frames", summary.get("num_frames"))
    if frames_raw is None:
        if final_scene_frames is not None:
            frames = int(sum(final_scene_frames))
        else:
            raise IngestError(f"{source_label}: 缺 frames 总帧数")
    else:
        try:
            frames = int(frames_raw)
        except (TypeError, ValueError) as error:
            raise IngestError(f"{source_label}: frames 不是整数：{frames_raw!r}") from error
        if final_scene_frames is not None and int(sum(final_scene_frames)) != frames:
            raise IngestError(
                f"{source_label}: 逐场景帧数和 {sum(final_scene_frames)} != frames {frames}")
    if frames <= 0:
        raise IngestError(f"{source_label}: frames 必须为正整数")
    expected_scenes = int(data.get("development_scenes", 150))
    expected_frames = int(data.get("development_frames", 6019))
    if not allow_partial:
        if len(final_tokens) != expected_scenes:
            raise IngestError(
                f"{source_label}: 只有 {len(final_tokens)} 个场景，协议要求 {expected_scenes}（少帧/子集不能进正式报表）")
        if frames != expected_frames:
            raise IngestError(
                f"{source_label}: frames={frames}，协议要求 {expected_frames}（少帧不能进正式报表）")

    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    for scene_matrix_item in final_matrices:
        matrix += scene_matrix_item
    full_metrics = matrix_metrics(matrix)
    overall = summary.get("overall")
    if not isinstance(overall, Mapping):
        # F05a 双头回执把各头 overall 放在 outputs.<head>.overall；按当前输出头核对复算。
        outputs = summary.get("outputs")
        if isinstance(outputs, Mapping):
            selected_output = outputs.get(head_value)
            if not isinstance(selected_output, Mapping) and head_value == "fused":
                selected_output = outputs.get("fused")
            if isinstance(selected_output, Mapping) and isinstance(selected_output.get("overall"), Mapping):
                overall = selected_output["overall"]
    if not isinstance(overall, Mapping) and summary.get("miou_pct") is not None:
        # 纯点 PTv3 评测：record.scores(matrix) 直接摊平在顶层（miou_pct/macc_pct/oa_pct/...）。
        overall = {"miou_pct": summary["miou_pct"]}
    if isinstance(overall, Mapping):
        reported = overall.get("miou_pct")
        if reported is not None:
            try:
                reported_value = float(reported)
            except (TypeError, ValueError) as error:
                raise IngestError(f"{source_label}: overall.miou_pct 不是数值") from error
            if not math.isfinite(reported_value):
                raise IngestError(f"{source_label}: overall.miou_pct 非有限：{reported!r}")
            if abs(reported_value - full_metrics["miou_pct"]) > 1e-6:
                raise IngestError(
                    f"{source_label}: overall.miou_pct={reported_value} 与逐场景矩阵复算 "
                    f"{full_metrics['miou_pct']:.10f} 不一致")
        if overall.get("finite") is False:
            raise IngestError(f"{source_label}: overall.finite=false（非有限结果不得进报表）")

    # ---- 固定原点分区矩阵（可选但出现即严校）
    raw_regions = regions if regions is not None else summary.get("regions", summary.get("region_matrices"))
    region_dict = None
    if raw_regions is not None:
        if isinstance(raw_regions, Mapping) and "regions" in raw_regions and isinstance(raw_regions["regions"], Mapping):
            raw_regions = raw_regions["regions"]
        if not isinstance(raw_regions, Mapping):
            raise IngestError(f"{source_label}: regions 必须是 front/other/outside -> 16x16 矩阵映射")
        region_dict = {}
        for name in ("front", "other", "outside"):
            if name not in raw_regions or raw_regions[name] is None:
                raise IngestError(f"{source_label}: regions 缺固定区 {name}")
            value = raw_regions[name]
            if isinstance(value, Mapping):
                value = value.get("matrix", value.get("confusion", value.get("counts")))
            try:
                region_dict[name] = as_count_matrix(value, f"regions[{name}]")
            except PairingError as error:
                raise IngestError(f"{source_label}: {error}") from error
        region_sum = region_dict["front"] + region_dict["other"] + region_dict["outside"]
        if not np.array_equal(region_sum, matrix):
            raise IngestError(f"{source_label}: front+other+outside 固定区矩阵相加不等于全场矩阵（漏计或重叠）")
        if "all" in raw_regions and raw_regions["all"] is not None:
            try:
                reported_all = as_count_matrix(raw_regions["all"], "regions[all]")
            except PairingError as error:
                raise IngestError(f"{source_label}: {error}") from error
            if not np.array_equal(reported_all, matrix):
                raise IngestError(f"{source_label}: regions.all 与全场矩阵不一致")

    # ---- 计时/资源（可选；只读记录，供 cost 佐证或后续扩展）
    timing = summary.get("timing") if isinstance(summary.get("timing"), Mapping) else None
    if timing is not None:
        try:
            timing = jsonable(timing)
        except (ReportError, TypeError) as error:
            raise IngestError(f"{source_label}: timing 含非有限/非法值：{error}") from error
    peak = summary.get("peak_gpu_bytes")
    if peak is None and summary.get("peak_gpu_mb") is not None:
        try:
            peak = int(float(summary["peak_gpu_mb"]) * 1024 * 1024)
        except (TypeError, ValueError) as error:
            raise IngestError(f"{source_label}: peak_gpu_mb 非数值") from error
    peak = int(peak) if peak is not None else None
    params_total = summary.get("params_total", summary.get("parameters_total"))
    params_active = summary.get("params_active", summary.get("active_params"))

    # ---- 资格标记（只读；不在此处判定无效，由 decide 汇总）
    flags = {}
    for key in ("weight_valid", "truth_order_aligned", "region_partition_complete",
                "none_fallback_ok", "finite", "module_effective", "frames_complete",
                "truth_support_aligned"):
        if key in summary and summary[key] is not None:
            flags[key] = bool(summary[key])
    validity_map = summary.get("validity")
    if isinstance(validity_map, Mapping):
        nested_checks = validity_map.get("checks") if isinstance(validity_map.get("checks"), Mapping) else validity_map
        for key, value in nested_checks.items():
            if value is False:
                flags[str(key)] = False
    failures = set()
    for key in ("validity_failures", "failed_checks"):
        value = summary.get(key)
        if isinstance(value, (list, tuple, set)):
            failures.update(str(item) for item in value)
    for key, value in flags.items():
        if value is False:
            failures.add(key)
    if timing is not None:
        for value in timing.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(float(value)):
                raise IngestError(f"{source_label}: timing 含非有限数值")

    try:
        return EvalRecord(
            run_id=run_id, role=role_value, seed=seed, tta=tta_value,
            condition=condition_value, head=head_value, frames=frames,
            scene_ids=tuple(final_tokens), scene_matrices=tuple(final_matrices),
            matrix=matrix, miou_exact=full_metrics["miou_exact"],
            metrics=_metrics_public(matrix), scene_frames=final_scene_frames,
            slot=str(slot) if slot is not None else None,
            model=str(model) if model is not None else None,
            treatment=str(treatment) if treatment is not None else None,
            train_view=str(train_view) if train_view is not None else None,
            protocol_hash=str(protocol_hash) if protocol_hash is not None else None,
            epoch=epoch, weight=str(weight) if weight is not None else None,
            weight_hash=str(weight_hash) if weight_hash is not None else None,
            aug_hash=str(aug_hash) if aug_hash is not None else None,
            data_manifest_hash=(str(data_manifest_hash) if data_manifest_hash is not None else None),
            mapping_hash=str(mapping_hash) if mapping_hash is not None else None,
            frame_hash=str(frame_hash) if frame_hash is not None else None,
            regions=region_dict, timing=timing, peak_gpu_bytes=peak,
            params_total=int(params_total) if params_total is not None else None,
            params_active=int(params_active) if params_active is not None else None,
            validity_flags=flags or None, validity_failures=tuple(sorted(failures)),
            source=source_label,
        )
    except ReportError:
        raise
    except Exception as error:
        raise IngestError(f"{source_label}: 规范化回执失败：{error}") from error


def _looks_like_summary(mapping):
    return isinstance(mapping, Mapping) and any(
        key in mapping for key in ("run_id", "overall", "scene_confusion", "scene_matrices",
                                   "condition", "role", "protocol_id", "frames"))


def ingest_many(items, *, allow_partial=False, protocol=None, **kwargs):
    """批量读取 EvalRecord / summary 路径 / 摘要映射 / 映射或序列。"""
    if items is None:
        return []
    if isinstance(items, EvalRecord):
        return [items]
    if isinstance(items, (str, Path)):
        return [ingest_eval_summary(items, allow_partial=allow_partial, protocol=protocol, **kwargs)]
    if isinstance(items, Mapping):
        if _looks_like_summary(items):
            return [ingest_eval_summary(items, allow_partial=allow_partial, protocol=protocol, **kwargs)]
        result = []
        for value in items.values():
            result.extend(ingest_many(value, allow_partial=allow_partial, protocol=protocol, **kwargs))
        return result
    if isinstance(items, Iterable):
        result = []
        for item in items:
            if isinstance(item, EvalRecord):
                result.append(item)
            elif isinstance(item, (str, Path, Mapping)):
                result.extend(ingest_many(item, allow_partial=allow_partial, protocol=protocol, **kwargs))
            else:
                raise ReportError(f"无法识别的评测输入：{type(item).__name__}")
        return result
    raise ReportError(f"无法识别的评测输入：{type(items).__name__}")


def _region_override_key(record):
    return f"{record.run_id}|{record.role}|tta{int(record.tta)}|{record.condition}|{record.head}"


def apply_region_overrides(records, regions):
    """给已读取的评测回执附上固定区聚合矩阵（front/other/outside，16x16 int64）。

    ``regions`` 映射键可用元组 ``(run_id, role, tta, condition, head)`` 或字符串
    ``"run_id|role|tta1|condition|head"``（CLI JSON 用字符串）。值可为
    ``{"front": M, "other": M, "outside": M}`` 或其 ``{"regions": {...}}`` 包装。
    附上时校验三区非负整数且相加等于该回执全场矩阵；未提供的回执保持 regions=None。
    """
    if not regions:
        return list(records)
    if not isinstance(regions, Mapping):
        raise ReportError("regions 必须是 {(run_id,role,tta,condition,head): {front,other,outside}} 映射")
    result = []
    for record in records:
        raw = regions.get((record.run_id, record.role, int(record.tta), record.condition, record.head))
        if raw is None:
            raw = regions.get(_region_override_key(record))
        if raw is None:
            result.append(record)
            continue
        if isinstance(raw, Mapping) and isinstance(raw.get("regions"), Mapping):
            raw = raw["regions"]
        if not isinstance(raw, Mapping):
            raise ReportError(f"regions[{_region_override_key(record)}] 必须是 front/other/outside 映射")
        normalized = {}
        for name in ("front", "other", "outside"):
            if name not in raw or raw[name] is None:
                raise ReportError(f"regions[{_region_override_key(record)}] 缺固定区 {name}")
            value = raw[name]
            if isinstance(value, Mapping):
                value = value.get("matrix", value.get("confusion", value.get("counts")))
            try:
                normalized[name] = as_count_matrix(value, f"regions[{name}]")
            except PairingError as error:
                raise ReportError(f"regions[{_region_override_key(record)}]: {error}") from error
        total = normalized["front"] + normalized["other"] + normalized["outside"]
        if not np.array_equal(total, record.matrix):
            raise ReportError(
                f"regions[{_region_override_key(record)}]: front+other+outside 相加不等于全场矩阵")
        result.append(dataclass_replace(record, regions=normalized))
    return result


# ---------------------------------------------------------------- 表 1/2：conditions、regions
CONDITION_COLUMNS = (
    "run_id", "model", "treatment", "train_view", "seed", "role", "tta", "condition", "head",
    "frames", "miou_pct", "macc_pct", "oa_pct", "labelled_points",
    "reference_run_id", "reference_miou_pct", "delta_vs_reference_pp",
    "d0_run_id", "d0_miou_pct", "delta_vs_d0_pp",
    "clean_miou_pct", "clean_delta_vs_reference_pp",
    "drop_from_clean_pp", "reference_drop_from_clean_pp", "drop_difference_vs_reference_pp",
    "reference_clean_miou_pct",
)
REGION_COLUMNS = (
    "run_id", "model", "treatment", "train_view", "seed", "role", "tta", "condition", "head",
    "region", "exclusive", "derived", "scenes", "classes_present", "labelled_points",
    "miou_pct", "macc_pct", "oa_pct",
    "reference_run_id", "reference_miou_pct", "delta_vs_reference_pp",
    "d0_run_id", "d0_miou_pct", "delta_vs_d0_pp",
    "t0new_run_id", "t0new_miou_pct", "delta_vs_t0new_pp",
)


def _record_key(record):
    return (record.role, int(record.seed), int(record.tta), record.condition, record.head)


def _index_records(records, label="records"):
    index = {}
    for record in records:
        key = _record_key(record)
        if key in index:
            raise ReportError(
                f"{label} 中 (role,seed,tta,condition,head) 重复：{key}（run {record.run_id}）；禁止平均或后来覆盖")
        index[key] = record
    return index


def _lookup_index(records, label="records"):
    """返回 (精确键索引, 跨模型头名回退索引)。

    同一模型比较要求同一输出头；不同模型的主头名称可能不同（D0=main、F05a=fused、
    T0-new=main）。回退索引按 (role,seed,tta,condition) 聚合：唯一头直接用；
    多头并存时优先模型主头 fused→main→final（与决策选头一致），不静默任取。
    """
    records = list(records)
    exact = _index_records(records, label)
    grouped = {}
    for record in records:
        grouped.setdefault((record.role, int(record.seed), int(record.tta), record.condition),
                           []).append(record)
    base = {}
    for key, items in grouped.items():
        if len(items) == 1:
            base[key] = items[0]
            continue
        for preferred in ("fused", "main", "final"):
            matches = [item for item in items if item.head == preferred]
            if len(matches) == 1:
                base[key] = matches[0]
                break
    return exact, base


def _resolve_record(exact, base, record):
    """先按候选自身的 (role,seed,tta,condition,head) 精确匹配；否则跨模型按主头回退。"""
    key = _record_key(record)
    if key in exact:
        return exact[key]
    return base.get(key[:4])


def _candidate_sort_key(record):
    role_order = {"last": 0, "best": 1}
    condition_order = {"clean": 0, "only_front": 1, "none": 2}
    return (int(record.seed), role_order.get(record.role, 9), int(record.tta),
            condition_order.get(record.condition, 9), record.condition, record.head, record.run_id)


def _delta_pp(cand_exact, ref_exact):
    if cand_exact is None or ref_exact is None:
        return None
    return float(cand_exact - ref_exact)


def build_conditions_rows(candidate_records, reference_records=(), d0_records=()):
    """每角色×种子×工况一行；绝对 mIoU 与对参照/D0 的 Δ、相对 clean 掉分并列。"""
    candidate_records = list(candidate_records)
    ref_index, ref_base = _lookup_index(list(reference_records), "reference")
    d0_index, d0_base = _lookup_index(list(d0_records), "d0")
    cand_index = _index_records(candidate_records, "candidate")
    rows = []
    for record in sorted(candidate_records, key=_candidate_sort_key):
        key = _record_key(record)
        ref = _resolve_record(ref_index, ref_base, record)
        d0 = _resolve_record(d0_index, d0_base, record)
        clean_key = (record.role, int(record.seed), int(record.tta), "clean", record.head)
        clean = cand_index.get(clean_key)
        ref_clean = (ref_index.get((record.role, int(record.seed), int(record.tta), "clean",
                                    ref.head)) if ref is not None else None)
        miou_exact = record.miou_exact
        drop_exact = (clean.miou_exact - miou_exact) if clean is not None else None
        ref_drop_exact = ((ref_clean.miou_exact - ref.miou_exact)
                          if ref is not None and ref_clean is not None else None)
        diff_exact = ((drop_exact - ref_drop_exact)
                      if drop_exact is not None and ref_drop_exact is not None else None)
        rows.append({
            "run_id": record.run_id, "model": record.model, "treatment": record.treatment,
            "train_view": record.train_view, "seed": int(record.seed), "role": record.role,
            "tta": int(record.tta), "condition": record.condition, "head": record.head,
            "frames": int(record.frames),
            "miou_pct": float(miou_exact), "macc_pct": record.metrics["macc_pct"],
            "oa_pct": record.metrics["oa_pct"],
            "labelled_points": int(record.metrics["labelled_points"]),
            "reference_run_id": ref.run_id if ref is not None else None,
            "reference_miou_pct": float(ref.miou_exact) if ref is not None else None,
            "delta_vs_reference_pp": _delta_pp(miou_exact, ref.miou_exact if ref is not None else None),
            "d0_run_id": d0.run_id if d0 is not None else None,
            "d0_miou_pct": float(d0.miou_exact) if d0 is not None else None,
            "delta_vs_d0_pp": _delta_pp(miou_exact, d0.miou_exact if d0 is not None else None),
            "clean_miou_pct": float(clean.miou_exact) if clean is not None else None,
            "clean_delta_vs_reference_pp": (
                _delta_pp(clean.miou_exact, ref_clean.miou_exact)
                if clean is not None and ref_clean is not None else None),
            "drop_from_clean_pp": float(drop_exact) if drop_exact is not None else None,
            "reference_drop_from_clean_pp": (float(ref_drop_exact)
                                             if ref_drop_exact is not None else None),
            "drop_difference_vs_reference_pp": float(diff_exact) if diff_exact is not None else None,
            "reference_clean_miou_pct": (float(ref_clean.miou_exact)
                                         if ref_clean is not None else None),
        })
    return rows


def _region_matrices(record):
    """返回 {region: int64 矩阵}；固定区只在回执带 regions 时出现；non_front 重算不相加 mIoU。"""
    result = {"all": record.matrix}
    if record.regions:
        for name in ("front", "other", "outside"):
            result[name] = record.regions[name]
        result["non_front"] = record.regions["other"] + record.regions["outside"]
    return result


def build_regions_rows(candidate_records, reference_records=(), d0_records=(), t0new_records=()):
    """每条件×固定区：支持点、场景、类别数、mIoU 与对参照/D0/T0-new 差值。"""
    candidate_records = list(candidate_records)
    ref_index, ref_base = _lookup_index(list(reference_records), "reference")
    d0_index, d0_base = _lookup_index(list(d0_records), "d0")
    t0_index, t0_base = _lookup_index(list(t0new_records), "t0new")
    rows = []
    region_order = ("all", "front", "other", "outside", "non_front")
    for record in sorted(candidate_records, key=_candidate_sort_key):
        key = _record_key(record)
        ref = _resolve_record(ref_index, ref_base, record)
        d0 = _resolve_record(d0_index, d0_base, record)
        t0 = _resolve_record(t0_index, t0_base, record)
        cand_regions = _region_matrices(record)
        ref_regions = _region_matrices(ref) if ref is not None else {}
        d0_regions = _region_matrices(d0) if d0 is not None else {}
        t0_regions = _region_matrices(t0) if t0 is not None else {}
        for name in region_order:
            if name not in cand_regions:
                continue
            matrix = cand_regions[name]
            metrics = matrix_metrics(matrix)
            exact = metrics["miou_exact"]

            def _other_metrics(other_regions):
                if name not in other_regions:
                    return None, None
                other = matrix_metrics(other_regions[name])
                return other["miou_exact"], other

            ref_exact, ref_m = _other_metrics(ref_regions)
            d0_exact, d0_m = _other_metrics(d0_regions)
            t0_exact, t0_m = _other_metrics(t0_regions)
            rows.append({
                "run_id": record.run_id, "model": record.model, "treatment": record.treatment,
                "train_view": record.train_view, "seed": int(record.seed), "role": record.role,
                "tta": int(record.tta), "condition": record.condition, "head": record.head,
                "region": name,
                "exclusive": name in ("all", "front", "other", "outside"),
                "derived": name == "non_front",
                "scenes": int(len(record.scene_ids)),
                "classes_present": int(sum(1 for item in metrics["per_class"]
                                           if item["union"] > 0)),
                "labelled_points": int(metrics["labelled_points"]),
                "miou_pct": float(exact), "macc_pct": metrics["macc_pct"], "oa_pct": metrics["oa_pct"],
                "reference_run_id": ref.run_id if ref is not None and ref_exact is not None else None,
                "reference_miou_pct": float(ref_exact) if ref_exact is not None else None,
                "delta_vs_reference_pp": _delta_pp(exact, ref_exact),
                "d0_run_id": d0.run_id if d0 is not None and d0_exact is not None else None,
                "d0_miou_pct": float(d0_exact) if d0_exact is not None else None,
                "delta_vs_d0_pp": _delta_pp(exact, d0_exact),
                "t0new_run_id": t0.run_id if t0 is not None and t0_exact is not None else None,
                "t0new_miou_pct": float(t0_exact) if t0_exact is not None else None,
                "delta_vs_t0new_pp": _delta_pp(exact, t0_exact),
            })
    return rows


# ---------------------------------------------------------------- 表 3：transitions（只来自同点配对）
TRANSITION_COLUMNS = (
    "pair_id", "pair_kind", "candidate_run_id", "reference_run_id", "role", "tta",
    "condition", "head", "declared_condition_change", "partition", "exclusive_partition",
    "truth_class", "class_name", "cc", "wc", "cw", "ww", "valid", "net",
    "reference_correct", "candidate_correct", "rescue_rate", "harm_rate",
    "reference_recall_pct", "candidate_recall_pct", "delta_recall_pp",
    "reference_iou_pct", "candidate_iou_pct", "delta_iou_pp",
    "benefit_rank", "harm_rank", "is_top5_benefit", "is_top5_harm", "is_protected", "highlight",
)


def normalize_pair_evidence(pairs, *, protocol=None):
    """规范化同点配对证据列表；每个条目含 ``pair``（PairAccumulator 结果）与身份。"""
    protocol = load_protocol(protocol)
    protected = list((protocol.get("selection") or {}).get("protected") or [])
    if pairs is None:
        return []
    if isinstance(pairs, Mapping):
        if "partitions" in pairs and "counts" in pairs:
            raise ReportError("pairs 需要带身份的条目或条目列表；单个配对结果请包成 {'pair': ...}")
        pairs = list(pairs.values())
    entries = []
    seen = set()
    for index, entry in enumerate(pairs):
        if not isinstance(entry, Mapping) or "pair" not in entry:
            raise ReportError(f"pairs[{index}] 必须是含 pair 的映射")
        pair = entry["pair"]
        if not isinstance(pair, Mapping) or "partitions" not in pair or "counts" not in pair:
            raise ReportError(f"pairs[{index}].pair 不是同点配对结果（缺 partitions/counts）")
        if pair.get("pair_method") not in (None, "same_point_predictions"):
            raise ReportError(f"pairs[{index}].pair 不是同点预测累计结果")
        candidate_run_id = entry.get("candidate_run_id") or entry.get("run_id")
        reference_run_id = entry.get("reference_run_id")
        if not candidate_run_id or not reference_run_id:
            raise ReportError(f"pairs[{index}] 缺 candidate_run_id/run_id 或 reference_run_id")
        kind = str(entry.get("pair_kind") or entry.get("kind") or "candidate_vs_reference")
        pair_id = str(entry.get("pair_id") or f"{candidate_run_id}__{kind}__{reference_run_id}")
        if pair_id in seen:
            raise ReportError(f"pairs 中 pair_id 重复：{pair_id}")
        seen.add(pair_id)
        role = str(entry.get("role", "last"))
        if role not in ROLES:
            raise ReportError(f"pairs[{index}].role 非法：{role!r}")
        tta = int(entry.get("tta", 1))
        if tta not in (1, 10):
            raise ReportError(f"pairs[{index}].tta 非法：{tta!r}")
        declared = pair.get("declared_condition_change")
        declared_text = ""
        if declared:
            declared_text = f"{declared[0]}->{declared[1]}"
        entries.append({
            "pair_id": pair_id, "pair_kind": kind,
            "candidate_run_id": str(candidate_run_id),
            "reference_run_id": str(reference_run_id),
            "role": role, "tta": tta,
            "condition": str(entry.get("condition", "clean")),
            "head": str(entry.get("head", "final")),
            "seed": entry.get("seed"),
            "declared_condition_change": declared_text or None,
            "pair": pair,
            "protected": protected,
        })
    return entries


def build_transitions_rows(pairs, *, protocol=None):
    """同点配对四格 -> 每对×分区×真值类行；按类 ΔIoU 标前五受益/前五受损与重点类。"""
    protocol = load_protocol(protocol)
    protected = list((protocol.get("selection") or {}).get("protected") or [])
    normalised = [entry for entry in normalize_pair_evidence(pairs, protocol=protocol)
                  if entry.get("protected") is not None]
    rows = []
    for entry in normalised:
        pair = entry["pair"]
        pair_protected = entry["protected"]
        for partition, item in pair["partitions"].items():
            by_class = item.get("by_class")
            if not isinstance(by_class, (list, tuple)) or len(by_class) != CLASSES:
                raise ReportError(f"pair {entry['pair_id']} 分区 {partition}: by_class 必须是 16 类")
            ref_matrix = as_count_matrix(item["confusion_reference"], "pair.reference_confusion")
            cand_matrix = as_count_matrix(item["confusion_candidate"], "pair.candidate_confusion")
            counts = item["counts"]
            # 逐类 ΔIoU（精确 Fraction），用同点累计矩阵。
            class_rows = []
            for index, class_row in enumerate(by_class):
                name = CLASS_NAMES[index]
                delta_iou = class_iou_delta_pp(ref_matrix, cand_matrix, index)
                ref_metrics = matrix_metrics(ref_matrix)
                cand_metrics = matrix_metrics(cand_matrix)
                rows.append({
                    "pair_id": entry["pair_id"], "pair_kind": entry["pair_kind"],
                    "candidate_run_id": entry["candidate_run_id"],
                    "reference_run_id": entry["reference_run_id"],
                    "role": entry["role"], "tta": entry["tta"],
                    "condition": entry["condition"], "head": entry["head"],
                    "declared_condition_change": entry["declared_condition_change"],
                    "partition": partition,
                    "exclusive_partition": partition != "overlap",
                    "truth_class": index, "class_name": name,
                    "cc": int(class_row["cc"]), "wc": int(class_row["wc"]),
                    "cw": int(class_row["cw"]), "ww": int(class_row["ww"]),
                    "valid": int(class_row["valid"]), "net": int(class_row["net"]),
                    "reference_correct": int(class_row["cc"]) + int(class_row["cw"]),
                    "candidate_correct": int(class_row["cc"]) + int(class_row["wc"]),
                    "rescue_rate": class_row.get("rescue_rate"),
                    "harm_rate": class_row.get("harm_rate"),
                    "reference_recall_pct": (100.0 * class_row["reference_recall"]
                                             if class_row.get("reference_recall") is not None else None),
                    "candidate_recall_pct": (100.0 * class_row["candidate_recall"]
                                             if class_row.get("candidate_recall") is not None else None),
                    "delta_recall_pp": class_row.get("delta_recall_pp"),
                    "reference_iou_pct": ref_metrics["per_class"][index]["iou_pct"],
                    "candidate_iou_pct": cand_metrics["per_class"][index]["iou_pct"],
                    "delta_iou_pp": float(delta_iou) if delta_iou is not None else None,
                    "_delta_fraction": delta_iou,
                    "is_protected": name in pair_protected,
                })
            # 前五受益（ΔIoU>0 降序）/前五受损（ΔIoU<0 升序）；同值按类序稳定。
            positive = sorted([row for row in rows[-CLASSES:] if row["_delta_fraction"] is not None
                               and row["_delta_fraction"] > 0],
                              key=lambda row: (-row["_delta_fraction"], row["truth_class"]))[:5]
            negative = sorted([row for row in rows[-CLASSES:] if row["_delta_fraction"] is not None
                               and row["_delta_fraction"] < 0],
                              key=lambda row: (row["_delta_fraction"], row["truth_class"]))[:5]
            benefit_rank = {row["truth_class"]: rank + 1 for rank, row in enumerate(positive)}
            harm_rank = {row["truth_class"]: rank + 1 for rank, row in enumerate(negative)}
            for row in rows[-CLASSES:]:
                rank_b = benefit_rank.get(row["truth_class"])
                rank_h = harm_rank.get(row["truth_class"])
                row["benefit_rank"] = rank_b
                row["harm_rank"] = rank_h
                row["is_top5_benefit"] = rank_b is not None
                row["is_top5_harm"] = rank_h is not None
                if rank_b is not None:
                    row["highlight"] = "top5_benefit" + (";protected" if row["is_protected"] else "")
                elif rank_h is not None:
                    row["highlight"] = "top5_harm" + (";protected" if row["is_protected"] else "")
                elif row["is_protected"]:
                    row["highlight"] = "protected"
                else:
                    row["highlight"] = "other"
                row.pop("_delta_fraction", None)
    return rows


# ---------------------------------------------------------------- 表 4/5/6：residuals、stability、cost
def build_residuals_rows(residual_result):
    """残余结果 -> residuals.csv 行；要求 ``route.ResidualAccumulator.result()`` 的结构。"""
    if residual_result is None:
        return []
    if isinstance(residual_result, ResidualAccumulator):
        residual_result = residual_result.result()
    if not isinstance(residual_result, Mapping) or "rows" not in residual_result:
        raise ReportError("residuals 必须是 ResidualAccumulator 或其 result()（含 rows/slices）")
    rows = []
    for index, row in enumerate(residual_result["rows"]):
        if not isinstance(row, Mapping):
            raise ReportError(f"residuals.rows[{index}] 不是映射")
        rows.append({column: row.get(column) for column in RESIDUAL_COLUMNS})
    return rows


STABILITY_COLUMNS = (
    "comparison_kind", "candidate_run_id", "reference_run_id", "candidate_slot",
    "reference_slot", "seed", "role", "tta", "condition", "head", "n_scenes", "frames",
    "delta_pp", "L_pp", "B_pp", "L_exact_pp", "B_exact_pp",
    "loo_min_pp", "loo_max_pp", "loo_min_scene", "loo_max_scene", "influence_scene",
    "influence_drop_pp",
    "block_1_pp", "block_2_pp", "block_3_pp", "block_4_pp", "block_5_pp",
    "positive_blocks", "blocks_total",
    "bootstrap_seed", "bootstrap_generator", "bootstrap_repeats",
    "bootstrap_low_pp", "bootstrap_high_pp", "bootstrap_contains_zero",
    "bootstrap_exploratory", "interval_note",
    "protected_triggered", "protected_blocked_classes", "protected_role_decline_classes",
    "protected_gt_scenes_min",
    "seed_decision", "seed_decision_label_zh", "failed_checks",
    "final_status", "final_disposition", "final_mean_last_pp",
    "final_range_last_low_pp", "final_range_last_high_pp", "final_mean_best_pp",
    "final_both_last_positive", "final_both_best_positive",
    "final_s2_scene_blockers", "final_s2_category_blockers", "notes",
)
COST_COLUMNS = (
    "run_id", "label", "model", "role", "tta", "condition", "head", "machine", "precision",
    "batch", "warmup_frames", "timed_frames", "order",
    "e2e_p50_ms", "e2e_p95_ms", "network_p50_ms", "network_p95_ms",
    "peak_gpu_bytes", "peak_gpu_mb", "params_total", "params_active", "image_calls",
    "gpu_seconds", "frames",
    "reference_run_id", "reference_p50_ms",
    "p50_increase_vs_reference_pct", "p50_increase_vs_reference_ratio",
    "d0_run_id", "d0_p50_ms", "p50_increase_vs_d0_pct", "p50_increase_vs_d0_ratio",
    "diagnostics_enabled", "notes",
)


def _stability_rows_for_kind(kind, results_by_seed, protocol):
    protocol = load_protocol(protocol)
    selection = protocol.get("selection") or {}
    min_blocks = int(selection.get("positive_blocks_min", 3))
    gt_min = int(selection.get("protection_min_gt_scenes", 10))
    prot_limit = float(selection.get("protection_both_delta_lte_pp", -1.0))
    final = final_review(results_by_seed, protocol=protocol) if results_by_seed else None
    rows = []
    for seed in sorted(results_by_seed):
        result = results_by_seed[seed]
        disposition = result.get("decision_label_zh") or OUTCOME_LABELS_ZH.get(result.get("decision"), "?")
        base_reasons = ";".join(str(item) for item in (result.get("failed_checks") or []))
        final_status = final.get("status") if final else None
        final_usable = bool(final and final.get("status") in (
            "two_seed_consistent_pass", "training_sensitive", "not_passed"))
        final_label = final.get("label_zh") if final_usable else None
        final_fields = {
            "final_status": final_status,
            "final_disposition": final_label if final_usable else disposition,
            "final_mean_last_pp": final.get("mean_last_pp") if final_usable else None,
            "final_range_last_low_pp": ((final.get("range_last_pp") or [None, None])[0]
                                        if final_usable else None),
            "final_range_last_high_pp": ((final.get("range_last_pp") or [None, None])[1]
                                         if final_usable else None),
            "final_mean_best_pp": final.get("mean_best_pp") if final_usable else None,
            "final_both_last_positive": final.get("both_last_positive") if final_usable else None,
            "final_both_best_positive": final.get("both_best_positive") if final_usable else None,
            "final_s2_scene_blockers": (";".join(final.get("s2_scene_blockers") or [])
                                        if final_usable else None),
            "final_s2_category_blockers": (";".join(final.get("s2_category_blockers") or [])
                                           if final_usable else None),
        }
        stability = result.get("stability")
        if not stability:
            rows.append({
                "comparison_kind": kind,
                "candidate_run_id": result.get("candidate_id"),
                "reference_run_id": result.get("reference_id"),
                "seed": seed, "role": "last", "tta": result.get("tta"),
                "condition": result.get("condition"), "head": result.get("head"),
                "n_scenes": result.get("n_scenes"), "frames": result.get("frames"),
                "seed_decision": result.get("decision"),
                "seed_decision_label_zh": disposition, "failed_checks": base_reasons,
                "protected_triggered": None, "protected_blocked_classes": None,
                "protected_role_decline_classes": None, "protected_gt_scenes_min": gt_min,
                "notes": "决策无效，无稳定性统计；先修正资格问题",
                **final_fields,
            })
            continue
        L_pp = result.get("L_pp")
        B_pp = result.get("B_pp")
        protection = result.get("protection") or {}
        blocked = protection.get("blocked_classes") or []
        for role in ROLES:
            stats = stability[role]
            boot = stats["bootstrap"]
            blocks = list(stats["blocks_pp"])
            blocks += [None] * (5 - len(blocks))
            role_decl = []
            for item in protection.get("classes") or []:
                delta = item.get(f"delta_{role}_pp")
                if (item.get("gt_scenes", 0) >= gt_min and delta is not None
                        and delta <= prot_limit):
                    role_decl.append(item["class_name"])
            contains_zero = bool(boot["contains_zero"])
            rows.append({
                "comparison_kind": kind,
                "candidate_run_id": result.get("candidate_id"),
                "reference_run_id": result.get("reference_id"),
                "candidate_slot": result.get("candidate_slot"),
                "reference_slot": result.get("reference_slot"),
                "seed": seed, "role": role, "tta": result.get("tta"),
                "condition": result.get("condition"), "head": result.get("head"),
                "n_scenes": stats["n_scenes"], "frames": result.get("frames"),
                "delta_pp": stats["delta_pp"], "L_pp": L_pp, "B_pp": B_pp,
                "L_exact_pp": result.get("L_exact_pp"), "B_exact_pp": result.get("B_exact_pp"),
                "loo_min_pp": stats["loo_min_pp"], "loo_max_pp": stats["loo_max_pp"],
                "loo_min_scene": stats["loo_min_scene"], "loo_max_scene": stats["loo_max_scene"],
                "influence_scene": stats["influence_scene"],
                "influence_drop_pp": stats["influence_drop_pp"],
                "block_1_pp": blocks[0], "block_2_pp": blocks[1], "block_3_pp": blocks[2],
                "block_4_pp": blocks[3], "block_5_pp": blocks[4],
                "positive_blocks": stats["positive_blocks"], "blocks_total": stats["blocks_total"],
                "bootstrap_seed": boot["seed"], "bootstrap_generator": boot["generator"],
                "bootstrap_repeats": boot["repeats"],
                "bootstrap_low_pp": boot["low_pp"], "bootstrap_high_pp": boot["high_pp"],
                "bootstrap_contains_zero": contains_zero,
                "bootstrap_exploratory": bool(boot["exploratory"]),
                "interval_note": ("配对区间含零：标探索性，不能写成稳定显著" if contains_zero
                                  else "配对区间不含零：仍只是探索性区间，不是显著性检验"),
                "protected_triggered": bool(protection.get("triggered", False)),
                "protected_blocked_classes": ";".join(str(name) for name in blocked),
                "protected_role_decline_classes": ";".join(role_decl),
                "protected_gt_scenes_min": gt_min,
                "seed_decision": result.get("decision"),
                "seed_decision_label_zh": disposition,
                "failed_checks": base_reasons,
                "notes": ("；".join(result.get("reasons") or [])[:2000]),
                **final_fields,
            })
    return rows


def _select_run_head(records, *, tta, seed, preferred=None):
    """选定某 run 在 (tta, seed) 下的输出头：优先候选头；否则唯一头；否则模型主头。"""
    heads = sorted({record.head for record in records
                    if int(record.tta) == int(tta) and int(record.seed) == int(seed)})
    if not heads:
        return None
    if preferred is not None and preferred in heads:
        return preferred
    if len(heads) == 1:
        return heads[0]
    for fallback in ("fused", "main", "final"):
        if fallback in heads:
            return fallback
    raise ReportError(
        f"run {records[0].run_id} 在 tta={tta}, seed={seed} 下有多个输出头 {heads}，"
        "且无候选头/主头可唯一选择；请只传入目标头回执")


def _bundle_for_seed(records, *, tta, head, seed, strict=True):
    """组装某 seed 的 {(role, condition): EvalRecord}。

    候选束 strict=True：只用目录身份 head；参照/D0/组成项 strict=False：可用各自的主头
    （如 D0 的 main 对 F05a 的 fused），只要该模型束内头唯一。
    """
    bundle = {}
    if strict:
        selected = head
    else:
        selected = _select_run_head(records, tta=tta, seed=seed, preferred=head)
        if selected is None:
            return bundle
    for record in records:
        if int(record.tta) != int(tta) or record.head != selected or int(record.seed) != int(seed):
            continue
        key = (record.role, record.condition)
        if key in bundle:
            raise ReportError(f"seed={seed} 的 (role, condition) 重复：{key}")
        bundle[key] = record
    return bundle


def _compute_decisions(candidate_records, reference_records, d0_records, *, tta, head,
                       protocol, validity=None, reference_is_d0=None, components=None,
                       used_slots=None):
    """按 seed 计算直接参照与 D0 的决策结果；返回 ``(decisions_by_kind, reference_is_d0)``。"""
    seeds = sorted({int(record.seed) for record in candidate_records
                    if int(record.tta) == int(tta) and record.head == head})
    decisions = {"reference": {}, "d0": {}}
    if not seeds:
        return decisions, bool(reference_is_d0)
    for seed in seeds:
        cand_bundle = _bundle_for_seed(candidate_records, tta=tta, head=head, seed=seed)
        ref_bundle = _bundle_for_seed(reference_records, tta=tta, head=head, seed=seed,
                                      strict=False)
        d0_bundle = (_bundle_for_seed(d0_records, tta=tta, head=head, seed=seed, strict=False)
                     if d0_records else {})
        comp_bundles = None
        if components:
            comp_bundles = {}
            items = components.items() if isinstance(components, Mapping) else components
            for name, records in items:
                comp_bundles[str(name)] = _bundle_for_seed(records, tta=tta, head=head, seed=seed,
                                                           strict=False)
        result = decide(cand_bundle, ref_bundle, d0_bundle or None, protocol=protocol, tta=tta,
                        head=head, validity=validity, reference_is_d0=reference_is_d0,
                        components=comp_bundles, used_slots=used_slots)
        decisions["reference"][seed] = result
        if seed == seeds[0] and reference_is_d0 is None:
            reference_is_d0 = bool(result.get("reference_is_d0"))
        if not reference_is_d0 and d0_bundle:
            decisions["d0"][seed] = decide(cand_bundle, d0_bundle, None, protocol=protocol,
                                           tta=tta, head=head, validity=validity,
                                           reference_is_d0=True, components=None,
                                           used_slots=used_slots)
    return decisions, bool(reference_is_d0)


def build_stability_rows(decisions_by_kind, *, protocol=None):
    """由 ``_compute_decisions`` 结果生成 stability 行（每比较×seed×role）。"""
    rows = []
    for kind in ("reference", "d0"):
        results = decisions_by_kind.get(kind) or {}
        if results:
            rows.extend(_stability_rows_for_kind(kind, results, protocol))
    return rows


# ---------------------------------------------------------------- cost.csv
def _finite_number(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ReportError(f"cost.{name} 必须是数值，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ReportError(f"cost.{name} 非有限：{value!r}")
    return number


def build_cost_rows(cost, *, candidate_run_id=None, reference_run_id=None, d0_run_id=None,
                    protocol=None):
    """计时回执 -> cost.csv 行；强制 batch1、>=50 预热、>=500 计时帧、诊断关闭、同机同精度。

    ``cost`` 可为测量列表或 ``{"measurements":[...]}``。每条测量字段：
    ``run_id, label, model, role, tta, condition, head, machine, precision, batch,
    warmup_frames, timed_frames|frames, order, e2e_p50_ms|p50_ms, e2e_p95_ms|p95_ms,
    network_p50_ms|n pure-network, peak_gpu_bytes|peak_gpu_mb, params_total, params_active,
    image_calls, gpu_seconds, diagnostics_enabled, notes``。
    未提供时返回空列表（表头照写，manifest 标 pending）。
    """
    if cost is None:
        return []
    protocol = load_protocol(protocol)
    if isinstance(cost, Mapping):
        measurements = cost.get("measurements", cost.get("rows"))
        if measurements is None:
            measurements = [cost]
    elif isinstance(cost, (list, tuple)):
        measurements = list(cost)
    else:
        raise ReportError("cost 必须是测量列表或 {'measurements': [...]} 映射")
    normalised = []
    for index, item in enumerate(measurements):
        if not isinstance(item, Mapping):
            raise ReportError(f"cost[{index}] 必须是映射")
        run_id = item.get("run_id") or item.get("candidate_run_id")
        label = item.get("label")
        if not run_id and label:
            run_id = {"candidate": candidate_run_id, "reference": reference_run_id,
                      "d0": d0_run_id}.get(str(label), str(label))
        if not run_id:
            raise ReportError(f"cost[{index}] 缺 run_id/label")
        batch = item.get("batch", 1)
        if int(batch) != 1:
            raise ReportError(f"cost[{index}]: 计时协议固定 batch=1，实际 {batch}")
        diagnostics = item.get("diagnostics_enabled", item.get("diagnostics", False))
        if diagnostics:
            raise ReportError(f"cost[{index}]: 计时必须关闭诊断（diagnostics_enabled=false）")
        warmup = item.get("warmup_frames", item.get("warmup"))
        timed = item.get("timed_frames", item.get("frames"))
        if warmup is None or int(warmup) < 50:
            raise ReportError(f"cost[{index}]: 预热帧数 {warmup!r} < 50（固定 50 帧预热）")
        if timed is None or int(timed) < 500:
            raise ReportError(f"cost[{index}]: 计时帧数 {timed!r} < 500（至少 500 配对计时帧）")
        e2e = item.get("end_to_end") if isinstance(item.get("end_to_end"), Mapping) else {}
        network = item.get("pure_network", item.get("network")) if isinstance(
            item.get("pure_network", item.get("network")), Mapping) else {}
        e2e_p50 = _finite_number(item.get("e2e_p50_ms", item.get("p50_ms", e2e.get("p50_ms"))),
                                 "e2e_p50_ms")
        e2e_p95 = _finite_number(item.get("e2e_p95_ms", item.get("p95_ms", e2e.get("p95_ms"))),
                                 "e2e_p95_ms")
        net_p50 = _finite_number(item.get("network_p50_ms", item.get("net_p50_ms",
                                 network.get("p50_ms"))), "network_p50_ms")
        net_p95 = _finite_number(item.get("network_p95_ms", item.get("net_p95_ms",
                                 network.get("p95_ms"))), "network_p95_ms")
        if e2e_p50 is None or e2e_p95 is None:
            raise ReportError(f"cost[{index}]: 缺端到端 P50/P95")
        if e2e_p50 < 0 or e2e_p95 < e2e_p50:
            raise ReportError(f"cost[{index}]: 端到端 P50/P95 不合理：{e2e_p50}, {e2e_p95}")
        peak = item.get("peak_gpu_bytes")
        if peak is None and item.get("peak_gpu_mb") is not None:
            peak = int(round(float(item["peak_gpu_mb"]) * 1024 * 1024))
        row = {
            "run_id": str(run_id), "label": str(label) if label is not None else None,
            "model": item.get("model"), "role": item.get("role", "last"),
            "tta": int(item.get("tta", 1)), "condition": item.get("condition", "clean"),
            "head": item.get("head", "final"),
            "machine": item.get("machine"), "precision": item.get("precision"),
            "batch": int(batch), "warmup_frames": int(warmup), "timed_frames": int(timed),
            "order": item.get("order"), "e2e_p50_ms": e2e_p50, "e2e_p95_ms": e2e_p95,
            "network_p50_ms": net_p50, "network_p95_ms": net_p95,
            "peak_gpu_bytes": int(peak) if peak is not None else None,
            "peak_gpu_mb": (float(peak) / 1024 ** 2 if peak is not None else None),
            "params_total": item.get("params_total"), "params_active": item.get("params_active"),
            "image_calls": item.get("image_calls"), "gpu_seconds": item.get("gpu_seconds"),
            "frames": int(timed), "diagnostics_enabled": False,
            "notes": item.get("notes"),
        }
        normalised.append((index, row, item))
    # 同机同精度：若多条测量提供 machine/precision，必须一致。
    machines = {row["machine"] for _, row, _ in normalised if row.get("machine") is not None}
    precisions = {str(row["precision"]) for _, row, _ in normalised if row.get("precision") is not None}
    if len(machines) > 1:
        raise ReportError(f"cost 必须同机测量，实际 machine={sorted(machines)}")
    if len(precisions) > 1:
        raise ReportError(f"cost 必须同精度测量，实际 precision={sorted(precisions)}")
    # 参照/D0 P50：按 run_id 匹配；若未给 id 则用 label。
    by_id = {row["run_id"]: row for _, row, _ in normalised}
    by_label = {row["label"]: row for _, row, _ in normalised if row.get("label")}
    ref_row = by_id.get(str(reference_run_id)) if reference_run_id else by_label.get("reference")
    d0_row = by_id.get(str(d0_run_id)) if d0_run_id else by_label.get("d0")
    rows = []
    for index, row, item in normalised:
        ref_p50 = ref_row["e2e_p50_ms"] if ref_row is not None else None
        d0_p50 = d0_row["e2e_p50_ms"] if d0_row is not None else None
        row = dict(row)
        row.update({
            "reference_run_id": ref_row["run_id"] if ref_row is not None else None,
            "reference_p50_ms": ref_p50,
            "p50_increase_vs_reference_pct": (
                100.0 * (row["e2e_p50_ms"] - ref_p50) / ref_p50 if ref_p50 else None),
            "p50_increase_vs_reference_ratio": (
                (row["e2e_p50_ms"] - ref_p50) / ref_p50 if ref_p50 else None),
            "d0_run_id": d0_row["run_id"] if d0_row is not None else None,
            "d0_p50_ms": d0_p50,
            "p50_increase_vs_d0_pct": (
                100.0 * (row["e2e_p50_ms"] - d0_p50) / d0_p50 if d0_p50 else None),
            "p50_increase_vs_d0_ratio": (
                (row["e2e_p50_ms"] - d0_p50) / d0_p50 if d0_p50 else None),
        })
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 场景矩阵导出
def _scene_matrices_payload(eval_records, entries, residual_result, protocol):
    records = []
    seen = set()
    for record in eval_records:
        key = (record.run_id, record.role, int(record.seed), int(record.tta),
               record.condition, record.head, record.epoch, record.weight_hash)
        if key in seen:
            continue
        seen.add(key)
        records.append({
            "run_id": record.run_id, "slot": record.slot, "model": record.model,
            "treatment": record.treatment, "train_view": record.train_view,
            "seed": int(record.seed), "role": record.role, "epoch": record.epoch,
            "tta": int(record.tta), "condition": record.condition, "head": record.head,
            "frames": int(record.frames), "scene_ids": list(record.scene_ids),
            "scene_frames": list(record.scene_frames) if record.scene_frames is not None else None,
            "dtype": "int64", "row_order": "original_eval_order_preserved",
            "matrices": [[[int(value) for value in row] for row in matrix.tolist()]
                         for matrix in record.scene_matrices],
            "matrix": [[int(value) for value in row] for row in record.matrix.tolist()],
            "miou_pct": float(record.miou_exact),
            "miou_exact_pp": str(record.miou_exact),
        })
    pair_payloads = []
    for entry in entries:
        exported = export_pair_matrices(entry["pair"], None, entry["pair_id"])
        exported["pair_id"] = entry["pair_id"]
        exported["pair_kind"] = entry["pair_kind"]
        exported["candidate_run_id"] = entry["candidate_run_id"]
        exported["reference_run_id"] = entry["reference_run_id"]
        exported["role"] = entry["role"]
        exported["tta"] = entry["tta"]
        exported["condition"] = entry["condition"]
        exported["head"] = entry["head"]
        exported["seed"] = entry["seed"]
        pair_payloads.append(exported)
    residual_payload = None
    if residual_result is not None:
        residual_payload = {
            "schema": residual_result.get("schema"),
            "n_frames": residual_result.get("n_frames"),
            "matrix": residual_result.get("matrix"),
            "cross": residual_result.get("cross"),
            "slices": {
                name: {
                    "error_matrix": residual_result["slices"][name]["error_matrix"],
                    "scene_counts": residual_result["slices"][name]["scene_counts"],
                    "hit_errors": residual_result["slices"][name]["hit_errors"],
                    "U_exact_pp": residual_result["slices"][name]["U_exact_pp"],
                    "U_pp": residual_result["slices"][name]["U_pp"],
                    "triggered": residual_result["slices"][name]["triggered"],
                }
                for name in residual_result.get("slices", {})
            },
        }
    return {
        "schema": MATRIX_SCHEMA,
        "protocol_hash": protocol.get("protocol_hash"),
        "note": ("整数累计；场景行序与评测原始顺序一致；场景矩阵为 int64 16x16；"
                 "pair 四格仅来自同点预测；residuals 为当前模型错点的切片 S 矩阵"),
        "records": records,
        "pairs": pair_payloads,
        "residuals": residual_payload,
    }


# ---------------------------------------------------------------- build_reports 主入口
def _normalise_residual_input(residuals, protocol):
    if residuals is None:
        return None
    if isinstance(residuals, ResidualAccumulator):
        return residuals.result(protocol=protocol)
    if isinstance(residuals, Mapping):
        if "rows" in residuals and "slices" in residuals:
            return residuals
        raise ReportError("residuals 映射必须是 ResidualAccumulator.result() 结构（含 rows/slices）")
    raise ReportError("residuals 必须是 ResidualAccumulator 或 result() 映射")


def build_reports(candidate, reference, *, output_root, d0=None, t0new=None, pairs=None,
                  residuals=None, cost=None, regions=None, protocol=None, role="last", tta=1, condition="clean",
                  head=None, validity=None, reference_is_d0=None, components=None,
                  used_slots=None, allow_partial=False, components_records=None):
    """生成六份 CSV、场景矩阵 JSON、决策记录与清单；全部原子写、按身份隔离目录。

    参数
    ----
    candidate, reference, d0, t0new:
        各自的评测回执集合（EvalRecord / summary.json 路径 / 摘要映射，或它们的序列）。
        candidate/reference 须含 clean 的 last 与 best（TTA=1）才能形成完整稳定性和决策；
        其余条件（only_front/none）用于专项保留。``d0`` 为原 D0 回执（直接参照非 D0 时
        晋级还须对其通过同一规则）。``t0new`` 为纯点 T0-new 回执（只与 s1 比较）。
    pairs:
        同点配对证据条目列表：``{"pair_id","pair_kind","candidate_run_id","reference_run_id",
        "role","tta","condition","head","pair": <pairing 结果>}``。缺失时 transitions.csv
        只写表头并在 manifest 标 pending（不伪造四格）。
    residuals:
        ``route.ResidualAccumulator`` 或其 ``result()``；缺失时 residuals.csv 只写表头。
    cost:
        计时测量列表/映射（见 build_cost_rows）；缺失时 cost.csv 只写表头并标 pending。
    regions:
        可选固定区聚合矩阵覆盖：``{(run_id, role, tta, condition, head): {front,other,outside}}``
        或字符串键 ``"run_id|role|tta1|condition|head"``（CLI JSON）；也可直接写入
        summary["regions"] 或调 ``ingest_eval_summary(..., regions=)``。未提供时
        regions.csv 只含 all 行（不伪造固定区）。
    role, tta, condition, head:
        输出目录身份段（run_id 自动取 candidate 的 run_id）。默认 last / 1 / clean / 自动。
    validity, reference_is_d0, components, used_slots:
        原样传给 ``decision.decide``（components 可为名称->回执序列映射；如已在
        ``components_records`` 给出，则直接用）。
    """
    protocol = load_protocol(protocol)
    protocol, selection, route_cfg, budget, data, train = (
        protocol, protocol.get("selection") or {}, protocol.get("route") or {},
        protocol.get("budget") or {}, protocol.get("data") or {}, protocol.get("train") or {})
    kwargs = {"allow_partial": allow_partial, "protocol": protocol}
    candidate_records = ingest_many(candidate, **kwargs)
    reference_records = ingest_many(reference, **kwargs)
    d0_records = ingest_many(d0, **kwargs) if d0 is not None else []
    t0new_records = ingest_many(t0new, **kwargs) if t0new is not None else []
    if regions:
        candidate_records = apply_region_overrides(candidate_records, regions)
        reference_records = apply_region_overrides(reference_records, regions)
        d0_records = apply_region_overrides(d0_records, regions)
        t0new_records = apply_region_overrides(t0new_records, regions)
    if not candidate_records:
        raise ReportError("缺少 candidate 评测回执")
    if not reference_records:
        raise ReportError("缺少 reference 评测回执")
    candidate_run_ids = {record.run_id for record in candidate_records}
    reference_run_ids = {record.run_id for record in reference_records}
    if len(candidate_run_ids) != 1:
        raise ReportError(f"candidate 必须来自同一 run，实际 {sorted(candidate_run_ids)}")
    if len(reference_run_ids) != 1:
        raise ReportError(f"reference 必须来自同一 run，实际 {sorted(reference_run_ids)}")
    candidate_run_id = next(iter(candidate_run_ids))
    reference_run_id = next(iter(reference_run_ids))
    d0_run_ids = {record.run_id for record in d0_records}
    if len(d0_run_ids) > 1:
        raise ReportError(f"d0 必须来自同一 run，实际 {sorted(d0_run_ids)}")
    d0_run_id = next(iter(d0_run_ids)) if d0_run_ids else None
    if d0_records and d0_run_id == candidate_run_id:
        raise ReportError("d0 回执不能与 candidate 同一 run")
    t0new_run_ids = {record.run_id for record in t0new_records}
    if len(t0new_run_ids) > 1:
        raise ReportError(f"t0new 必须来自同一 run，实际 {sorted(t0new_run_ids)}")
    s1 = int(train.get("s1", 24549500))
    for record in t0new_records:
        if int(record.seed) != s1:
            raise ReportError(f"T0-new 只与 s1 比较；{record.run_id} seed={record.seed} 不允许进 T0-new 对照")
    try:
        tta = int(tta)
    except (TypeError, ValueError) as error:
        raise ReportError(f"tta 必须是 1 或 10：{tta!r}") from error
    if tta not in (1, 10):
        raise ReportError(f"tta 只允许 1 或 10，实际 {tta!r}")
    if role not in ROLES:
        raise ReportError(f"role 只允许 last/best，实际 {role!r}")
    if tta == 10 and role == "best":
        raise ReportError("best 角色不得使用 TTA=10")
    condition = _safe_segment(condition, "condition")
    if head is None:
        candidates_for_head = [record for record in candidate_records
                               if int(record.tta) == tta and record.role == role
                               and record.condition == condition]
        if not candidates_for_head:
            candidates_for_head = sorted(candidate_records, key=_candidate_sort_key)
        heads = {record.head for record in candidates_for_head}
        if len(heads) == 1:
            head = next(iter(heads))
        elif len(candidates_for_head) == 1:
            head = candidates_for_head[0].head
        else:
            raise ReportError(f"无法唯一确定输出头 head={sorted(heads)}；请显式传 head=")
    head = _safe_segment(head, "head")
    out_dir = report_output_dir(output_root, run_id=candidate_run_id, role=role, tta=tta,
                                condition=condition, head=head)
    # 决策（按 seed；直接参照与 D0）
    comp_for_decision = components_records if components_records is not None else components
    comp_records = None
    if comp_for_decision:
        comp_records = {}
        items = comp_for_decision.items() if isinstance(comp_for_decision, Mapping) else comp_for_decision
        for name, records in items:
            comp_records[str(name)] = ingest_many(records, **kwargs)
    decisions_by_kind, ref_is_d0 = _compute_decisions(
        candidate_records, reference_records, d0_records, tta=tta, head=head,
        protocol=protocol, validity=validity, reference_is_d0=reference_is_d0,
        components=comp_records, used_slots=used_slots)
    main_decision = decisions_by_kind["reference"].get(min(decisions_by_kind["reference"])) \
        if decisions_by_kind["reference"] else None
    if main_decision is None:
        # 该 tta/head 下没有 clean last/best 回执：生成缺失角色 invalid 记录，仍可出其余表。
        allowed = {s1, int(train.get("s2", 24549501))}
        seeds = sorted({int(record.seed) for record in candidate_records}) or [s1]
        for seed in seeds:
            cand_b = _bundle_for_seed(candidate_records, tta=tta, head=head, seed=seed)
            ref_b = _bundle_for_seed(reference_records, tta=tta, head=head, seed=seed,
                                     strict=False)
            decisions_by_kind["reference"][seed] = decide(
                cand_b, ref_b, None, protocol=protocol, tta=tta, head=head, validity=validity,
                reference_is_d0=reference_is_d0, used_slots=used_slots)
            break
        main_decision = next(iter(decisions_by_kind["reference"].values()))
        ref_is_d0 = bool(main_decision.get("reference_is_d0"))
    # 直接参照即 D0 且未另给 d0 回执时，对 D0 的列与直接参照同源（同一份矩阵，不重复加载）。
    d0_effective = d0_records if d0_records else (reference_records if ref_is_d0 else [])
    d0_effective_id = d0_run_id if d0_records else (reference_run_id if ref_is_d0 else None)
    # 表行
    conditions_rows = build_conditions_rows(candidate_records, reference_records, d0_effective)
    regions_rows = build_regions_rows(candidate_records, reference_records, d0_effective, t0new_records)
    pair_entries = normalize_pair_evidence(pairs, protocol=protocol) if pairs is not None else []
    transitions_rows = build_transitions_rows(pair_entries, protocol=protocol) if pair_entries else []
    residual_result = _normalise_residual_input(residuals, protocol)
    residuals_rows = build_residuals_rows(residual_result)
    stability_rows = build_stability_rows(decisions_by_kind, protocol=protocol)
    cost_rows = build_cost_rows(cost, candidate_run_id=candidate_run_id,
                                reference_run_id=reference_run_id,
                                d0_run_id=d0_effective_id,
                                protocol=protocol)
    protocol_hashes = sorted({record.protocol_hash for record in candidate_records
                              if record.protocol_hash is not None})
    reference_protocol_hashes = sorted({record.protocol_hash for record in reference_records
                                        if record.protocol_hash is not None})
    d0_protocol_hashes = sorted({record.protocol_hash for record in d0_effective
                                 if record.protocol_hash is not None})
    reference_head = main_decision.get("reference_head") if main_decision else None
    d0_head = main_decision.get("d0_head") if main_decision else None
    if ref_is_d0 and d0_head is None:
        d0_head = reference_head
    identity = {
        "schema": SCHEMA,
        "run_id": candidate_run_id, "role": role, "tta": tta,
        "condition": condition, "head": head,
        "reference_run_id": reference_run_id, "d0_run_id": d0_effective_id,
        "reference_head": reference_head, "d0_head": d0_head,
        "reference_is_d0": bool(ref_is_d0),
        "protocol_hash": protocol_hashes[0] if len(protocol_hashes) == 1 else None,
        "reference_protocol_hash": (reference_protocol_hashes[0]
                                    if len(reference_protocol_hashes) == 1 else None),
        "d0_protocol_hash": d0_protocol_hashes[0] if len(d0_protocol_hashes) == 1 else None,
        "candidate_model": next((record.model for record in candidate_records if record.model), None),
    }
    # 身份冲突检查：清单存在必须同身份；拒绝覆盖未知来源。
    _check_output_conflicts(out_dir, identity)

    # 组装文件内容（先全部在内存生成，再逐个原子替换；清单最后写）
    table_payloads = {
        "conditions.csv": (CONDITION_COLUMNS, conditions_rows),
        "regions.csv": (REGION_COLUMNS, regions_rows),
        "transitions.csv": (TRANSITION_COLUMNS, transitions_rows),
        "residuals.csv": (RESIDUAL_COLUMNS, residuals_rows),
        "stability.csv": (STABILITY_COLUMNS, stability_rows),
        "cost.csv": (COST_COLUMNS, cost_rows),
    }
    table_status = {
        "conditions.csv": "written" if conditions_rows else "empty",
        "regions.csv": "written" if regions_rows else "empty",
        "transitions.csv": "written" if transitions_rows else "pending_no_same_point_pairs",
        "residuals.csv": "written" if residuals_rows else "pending_no_residual_evidence",
        "stability.csv": "written" if stability_rows else "empty",
        "cost.csv": "written" if cost_rows else "pending_no_cost_measurements",
    }
    eval_records = list(candidate_records) + list(reference_records) + list(d0_records) + list(t0new_records)
    matrices_payload = _scene_matrices_payload(eval_records, pair_entries, residual_result, protocol)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (columns, rows) in table_payloads.items():
        content = csv_text(columns, rows)
        size = atomic_write_text(out_dir / name, content)
        files[name] = {"bytes": size, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                       "rows": len(rows)}
    matrix_rel = "matrices/scene_matrices.json"
    matrix_path = out_dir / matrix_rel
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_text = json.dumps(jsonable(matrices_payload), ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")) + "\n"
    matrix_size = atomic_write_text(matrix_path, matrix_text)
    files[matrix_rel] = {"bytes": matrix_size,
                         "sha256": hashlib.sha256(matrix_text.encode("utf-8")).hexdigest()}
    # 决策记录另存 JSON（不并入六张 CSV，便于复核）
    decision_files = {}
    for kind, results in decisions_by_kind.items():
        for seed, result in results.items():
            rel = f"decisions/{kind}_seed{seed}.json"
            payload = jsonable(result)
            text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
            (out_dir / "decisions").mkdir(parents=True, exist_ok=True)
            size = atomic_write_text(out_dir / rel, text)
            files[rel] = {"bytes": size, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
            decision_files[f"{kind}:{seed}"] = rel
    final_review_payload = {}
    for kind, results in decisions_by_kind.items():
        if results:
            final_review_payload[kind] = final_review(results, protocol=protocol)
    final_text = json.dumps(jsonable(final_review_payload), ensure_ascii=False, indent=1,
                            allow_nan=False) + "\n"
    size = atomic_write_text(out_dir / "final_review.json", final_text)
    files["final_review.json"] = {"bytes": size, "sha256": hashlib.sha256(final_text.encode("utf-8")).hexdigest()}
    cost_summary = {}
    if cost_rows:
        cost_summary = {row["run_id"]: {"e2e_p50_ms": row["e2e_p50_ms"],
                                        "p50_increase_vs_d0_ratio": row["p50_increase_vs_d0_ratio"],
                                        "p50_increase_vs_reference_ratio": row["p50_increase_vs_reference_ratio"]}
                        for row in cost_rows}
    source_files = sorted({record.source for record in eval_records if record.source})
    manifest = {
        "schema": SCHEMA,
        "identity": identity,
        "generated_from": {"sources": source_files},
        "table_status": table_status,
        "row_counts": {name: len(rows) for name, (_, rows) in table_payloads.items()},
        "files": files,
        "decision_files": decision_files,
        "decision_summary": decision_summary(main_decision) if main_decision else None,
        "decision": main_decision.get("decision") if main_decision else None,
        "decision_label_zh": main_decision.get("decision_label_zh") if main_decision else None,
        "decision_reasons": list(main_decision.get("reasons") or []) if main_decision else [],
        "final_review": {kind: value.get("status") for kind, value in final_review_payload.items()},
        "cost_summary": cost_summary,
        "notes": [
            "六份 CSV 的空值=空字符串，布尔=true/false；不写非有限数值",
            "场景矩阵保留评测原始场景行序与 int64 整数；CSV 浮点为可往返十进制显示，判定用精确有理数",
            "transitions 只来自同点配对；residuals 只来自当前模型错点证据；未提供的表只写表头并标 pending",
            "报表只读已完成回执，不加载权重、不训练、不连接服务器",
            "区间为同场景配对重采样的探索性区间，不是显著性检验",
        ],
        "reports_schema_version": 1,
    }
    manifest_text = json.dumps(jsonable(manifest), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    manifest_size = atomic_write_text(out_dir / "report_manifest.json", manifest_text)
    manifest["files"]["report_manifest.json"] = {
        "bytes": manifest_size, "sha256": hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()}
    return {
        "schema": SCHEMA,
        "output_dir": str(out_dir),
        "identity": identity,
        "files": manifest["files"],
        "table_status": table_status,
        "row_counts": manifest["row_counts"],
        "decision": main_decision,
        "decisions_by_kind": decisions_by_kind,
        "final_review": final_review_payload,
        "stability_rows": stability_rows,
        "cost_rows": cost_rows,
        "manifest_path": str(out_dir / "report_manifest.json"),
    }


# ---------------------------------------------------------------- CLI
def _load_json_file(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant)
    except IngestError:
        raise
    except Exception as error:
        raise ReportError(f"读取 JSON 失败：{path}（{error}）") from error


def _load_pairs_arg(value):
    if value is None:
        return None
    payload = _load_json_file(value)
    base = Path(value).resolve().parent
    entries = payload.get("pairs") if isinstance(payload, Mapping) and "pairs" in payload else payload
    if not isinstance(entries, list):
        raise ReportError("--pairs 文件必须是条目列表或 {'pairs': [...]}")
    result = []
    for entry in entries:
        if isinstance(entry, Mapping) and "pair" not in entry and "pair_path" in entry:
            pair_path = Path(entry["pair_path"])
            if not pair_path.is_absolute():
                pair_path = base / pair_path
            entry = dict(entry)
            entry["pair"] = _load_json_file(pair_path)
        result.append(entry)
    return result


def _load_residuals_arg(value):
    if value is None:
        return None
    payload = _load_json_file(value)
    if not isinstance(payload, Mapping) or "rows" not in payload:
        raise ReportError("--residuals 文件必须是 ResidualAccumulator.result() 结构（含 rows/slices）")
    return payload


def _load_cost_arg(value):
    if value is None:
        return None
    payload = _load_json_file(value)
    if isinstance(payload, Mapping):
        return payload.get("measurements", payload.get("rows", payload))
    if isinstance(payload, list):
        return payload
    raise ReportError("--cost 文件必须是测量列表或 {'measurements': [...]}")


def _parse_validity_arg(value):
    if value is None:
        return None
    text_value = value
    if isinstance(value, str) and value.startswith("@"):
        text_value = Path(value[1:]).read_text(encoding="utf-8-sig")
    try:
        payload = json.loads(text_value, parse_constant=_reject_constant)
    except Exception as error:
        raise ReportError(f"--validity 不是合法 JSON：{error}") from error
    if not isinstance(payload, (Mapping, list)):
        raise ReportError("--validity 必须是 JSON 对象或失败检查名列表")
    return payload


def build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -B -m experiments.v3.reports",
        description="V3 报表：从评测摘要与场景矩阵生成六份 CSV、场景矩阵与决策记录（只读回执，不训练）")
    parser.add_argument("--candidate", nargs="+", required=True,
                        help="候选 run 的评测 summary.json 路径（可多份：role×condition）")
    parser.add_argument("--reference", nargs="+", required=True,
                        help="直接参照 run 的评测 summary.json 路径（可多份）")
    parser.add_argument("--d0", nargs="*", default=None,
                        help="原 D0 的评测 summary.json（直接参照非 D0 时晋级还须对其通过）")
    parser.add_argument("--t0new", nargs="*", default=None,
                        help="可选：纯点 T0-new 评测 summary.json（仅 s1 对照进 regions.csv）")
    parser.add_argument("--output-root", required=True, help="报表输出根目录")
    parser.add_argument("--role", choices=("last", "best"), default="last",
                        help="输出目录身份段（默认 last）")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="输出目录身份段与稳定性/决策所用 TTA（默认 1）")
    parser.add_argument("--condition", default="clean", help="输出目录身份段（默认 clean）")
    parser.add_argument("--head", default=None, help="输出目录身份段；默认取候选回执的输出头")
    parser.add_argument("--pairs", default=None, help="同点配对证据 JSON（条目列表；pair 可内联或 pair_path）")
    parser.add_argument("--residuals", default=None, help="ResidualAccumulator.result() JSON")
    parser.add_argument("--cost", default=None, help="计时测量 JSON（列表或 measurements）")
    parser.add_argument("--regions", default=None,
                        help="固定区聚合矩阵 JSON：{'run_id|role|tta1|condition|head': {front,other,outside}}")
    parser.add_argument("--validity", default=None,
                        help="资格检查 JSON 对象/失败名列表，或 @文件（如 '{\"none_fallback_ok\": false}'）")
    parser.add_argument("--reference-is-d0", choices=("auto", "true", "false"), default="auto",
                        help="直接参照是否为 D0（默认按 run_id/slot/model 中 D0 词元推断）")
    parser.add_argument("--allow-partial", action="store_true",
                        help="仅调试：允许少于 150 场景/6019 帧（正式报表禁止）")
    parser.add_argument("--json", action="store_true", help="额外打印全部决策/最终复核 JSON")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    reference_is_d0 = {"auto": None, "true": True, "false": False}[args.reference_is_d0]
    try:
        result = build_reports(
            args.candidate, args.reference, d0=args.d0, t0new=args.t0new,
            output_root=args.output_root, pairs=_load_pairs_arg(args.pairs),
            residuals=_load_residuals_arg(args.residuals), cost=_load_cost_arg(args.cost),
            regions=_load_json_file(args.regions) if args.regions else None,
            role=args.role, tta=args.tta, condition=args.condition, head=args.head,
            validity=_parse_validity_arg(args.validity), reference_is_d0=reference_is_d0,
            allow_partial=args.allow_partial)
    except (ReportError, DecisionError) as error:
        print(f"[V3 reports 失败] {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"输出目录：{result['output_dir']}")
    for name in OUTPUT_FILES:
        status = result["table_status"].get(name)
        rows = result["row_counts"].get(name, 0)
        print(f"  {name}: {rows} 行（{status}）")
    print(f"决策：{decision_summary(result['decision'])}")
    for kind, value in result["final_review"].items():
        print(f"最终复核[{kind}]：{value.get('label_zh')}（{value.get('status')}）")
    if args.json:
        print(json.dumps(jsonable({
            "identity": result["identity"],
            "decision": result["decision"],
            "final_review": result["final_review"],
        }), ensure_ascii=False, indent=1, allow_nan=False))
    return 0


__all__ = [
    "SCHEMA", "OUTPUT_FILES", "CONDITION_COLUMNS", "REGION_COLUMNS", "TRANSITION_COLUMNS",
    "RESIDUAL_COLUMNS", "STABILITY_COLUMNS", "COST_COLUMNS", "ReportError", "IngestError",
    "ReportConflictError", "EvalRecord", "atomic_write_bytes", "atomic_write_text",
    "atomic_write_json", "atomic_write_csv", "csv_cell", "csv_text", "report_output_dir",
    "ingest_eval_summary", "ingest_many", "build_conditions_rows", "build_regions_rows",
    "normalize_pair_evidence", "build_transitions_rows", "build_residuals_rows",
    "build_stability_rows", "build_cost_rows", "build_reports", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
