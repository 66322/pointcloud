"""V3 同点配对：逐帧对齐原点身份、真值、预测与固定原点分区，累计两向改判四格。

口径（《02_采集与评测协议》§3--§4）：

- 原点身份为 ``(data_version, scene_token, lidar_frame_token, original_index)``；
  禁止用浮点 xyz 最近邻或集合交集替代原始行号。错一项即失败。
- 只计标签在 ``0..15`` 的有效点；``-1`` 与 ``255`` 忽略但必须两边逐点一致；
  其他标签值直接报错。原始点计数 ``n_raw`` 与计分点 ``n_valid`` 分开。
- 参照在前、候选在后：``cc`` 两边都对，``wc`` 参照错而候选对（救回），
  ``cw`` 参照对而候选错（误伤），``ww`` 两边都错。四格之和 = ``n_valid``；
  ``net = wc - cw = 候选正确数 - 参照正确数 = tr(候选矩阵) - tr(参照矩阵)``。
- 救回率 ``wc / (wc + ww)``；误伤率 ``cw / (cc + cw)``；分母为 0 记 ``None``（CSV 空值）。
- 固定原点分区只读未施加工况的 ``raw6[N, 6]``：``front=raw6[:, 0]``、
  ``other=any(raw6) & ~front``、``outside=~any(raw6)``；``overlap=sum(raw6)>=2``
  另记，绝不当第四个互斥区。两边 ``raw6``、分区摘要、真值必须逐点一致。
- 条件不同的压力配对只允许调用方显式声明的条件变化；``raw6`` 仍须逐点一致。

**四格只能来自真实同点预测。** 本模块不提供、也不允许由两张混淆矩阵反推四格；
``verify_pair_against_matrices`` 只做事后核对（两迹差、逐点矩阵与评测矩阵一致）。

只向磁盘/调用方返回整数累计计数、整数矩阵、场景计数和少量样例键；
不返回或保存逐点概率、logits、预测类别数组或特征。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
import copy
import math

import numpy as np

SCHEMA = "v3_pairing_v1"
CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)
CLASSES = 16
IGNORE_LABELS = (-1, 255)
RAW_VIEWS = 6
FRONT_COLUMN = 0
REGIONS = ("front", "other", "outside")
PARTITIONS = ("all",) + REGIONS
OVERLAP = "overlap"
_SLOTS = PARTITIONS + (OVERLAP,)
_CELLS = ("cc", "wc", "cw", "ww")
_TRANSITIONS = ("wc", "cw", "ww")


class PairingError(ValueError):
    """同点配对证据不合法；任何错项都直接失败，不做交集或静默修正。"""


# ---------------------------------------------------------------- 整数矩阵与指标
def _int_array(values, name, *, ndim=None):
    """严格整数数组：拒绝浮点、布尔和对象数组；转成 int64。"""
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise PairingError(f"{name} 必须是整数数组，实际 dtype={array.dtype}")
    if ndim is not None and array.ndim != ndim:
        raise PairingError(f"{name} 必须是 {ndim} 维数组，实际 shape={array.shape}")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise PairingError(f"{name} 超出 int64 范围")
    return array.astype(np.int64, copy=True)


def as_count_matrix(matrix, name="matrix"):
    """校验并返回 16x16 非负 int64 计数矩阵（复制，绝不改调用方数组）。"""
    array = _int_array(matrix, name, ndim=2)
    if array.shape != (CLASSES, CLASSES):
        raise PairingError(f"{name} 形状必须是 ({CLASSES}, {CLASSES})，实际 {array.shape}")
    if array.size and int(array.min()) < 0:
        raise PairingError(f"{name} 不能含负计数")
    # 16x16 计数即使全是 int64 上限的 1/256 也仍在 int64 内；仍检查总和溢出。
    if int(array.sum(dtype=object)) > np.iinfo(np.int64).max:
        raise PairingError(f"{name} 总计数超出 int64")
    return array


def check_labels(labels, name="labels"):
    """标签只允许 0..15 与 -1/255；其他值直接报错。返回 int64 副本。"""
    array = _int_array(labels, name, ndim=1)
    bad = (array < -1) | ((array >= CLASSES) & (array != IGNORE_LABELS[1]))
    if bool(bad.any()):
        values = sorted({int(value) for value in array[bad]})
        raise PairingError(f"{name} 超出合法范围（0..15 / -1 / 255）：{values[:8]}")
    return array


def check_predictions(prediction, labels, name="prediction"):
    """预测为整数；有效标签处必须在 0..15，忽略点不参与计分。"""
    array = _int_array(prediction, name, ndim=1)
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise PairingError("labels 必须是一维整数数组")
    if array.shape != labels.shape:
        raise PairingError(f"{name} 与 labels 长度不一致：{array.shape} vs {labels.shape}")
    valid = (labels >= 0) & (labels < CLASSES)
    bad = valid & ((array < 0) | (array >= CLASSES))
    if bool(bad.any()):
        values = sorted({int(value) for value in array[bad]})
        raise PairingError(f"{name} 在有效标签点超出 0..15：{values[:8]}")
    return array


def matrix_from_predictions(prediction, labels, name="prediction"):
    """由真实逐点预测与标签累计 16x16 int64 矩阵；忽略标签不入矩阵。"""
    labels = check_labels(labels)
    prediction = check_predictions(prediction, labels, name)
    valid = (labels >= 0) & (labels < CLASSES)
    truth = labels[valid]
    predicted = prediction[valid]
    flat = np.bincount(CLASSES * truth + predicted, minlength=CLASSES * CLASSES)
    return flat.reshape(CLASSES, CLASSES).astype(np.int64)


def miou_fraction(matrix):
    """仓库口径的 16 类固定均值 mIoU（百分数，精确有理数）。

    ``iou_c = tp_c / union_c``；空并集（union=0）按仓库约定记 0，不把无样本当满分。
    返回 ``Fraction``，阈值/边界比较一律用未舍入精确值。
    """
    matrix = as_count_matrix(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diagonal(matrix)
    union = support + predicted - tp
    total = Fraction(0)
    for index in range(CLASSES):
        if int(union[index]) > 0:
            total += Fraction(int(tp[index]), int(union[index]))
    return Fraction(100, CLASSES) * total


def miou_pct(matrix):
    """mIoU 百分数（float）；内部比较请使用 ``miou_fraction``。"""
    return float(miou_fraction(matrix))


def matrix_metrics(matrix):
    """混淆矩阵 -> TP/FP/FN、支持数、逐类 IoU（空并集 null）与 mIoU/mAcc/OA。"""
    matrix = as_count_matrix(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diagonal(matrix)
    fp = predicted - tp
    fn = support - tp
    union = support + predicted - tp
    miou_exact = miou_fraction(matrix)
    per_class = []
    for index, name in enumerate(CLASS_NAMES):
        u = int(union[index])
        per_class.append({
            "class_index": index,
            "class_name": name,
            "tp": int(tp[index]),
            "fp": int(fp[index]),
            "fn": int(fn[index]),
            "support": int(support[index]),
            "predicted": int(predicted[index]),
            "union": u,
            "iou_fraction": (Fraction(int(tp[index]), u) if u > 0 else None),
            "iou_pct": (float(Fraction(100 * int(tp[index]), u)) if u > 0 else None),
        })
    macc_total = Fraction(0)
    for index in range(CLASSES):
        if int(support[index]) > 0:
            macc_total += Fraction(int(tp[index]), int(support[index]))
    labelled = int(support.sum())
    return {
        "miou_exact": miou_exact,
        "miou_pct": float(miou_exact),
        "macc_pct": float(Fraction(100, CLASSES) * macc_total),
        "oa_pct": (float(Fraction(100 * int(tp.sum()), labelled)) if labelled > 0 else None),
        "labelled_points": labelled,
        "per_class": per_class,
    }


def class_iou_delta_pp(reference_matrix, candidate_matrix, class_index):
    """逐类 IoU 差（候选减参照，pp，精确 Fraction）；任一并集为 0 且参照并集为 0 时返回 None。"""
    ref = as_count_matrix(reference_matrix)
    cand = as_count_matrix(candidate_matrix)
    if int(ref.sum(axis=1)[class_index]) + int(cand.sum(axis=1)[class_index]) == 0:
        return None

    def _iou(m):
        support = int(m.sum(axis=1)[class_index])
        predicted = int(m.sum(axis=0)[class_index])
        tp = int(m[class_index, class_index])
        union = support + predicted - tp
        return Fraction(tp, union) if union > 0 else Fraction(0)

    return Fraction(100) * (_iou(cand) - _iou(ref))


# ---------------------------------------------------------------- 帧规范化与校验
_PREDICTION_KEYS = ("prediction", "predictions", "predicted", "pred")
_LABEL_KEYS = ("labels", "label", "target", "origin_segment", "truth")
_RAW6_KEYS = ("raw6", "raw_mask", "raw_views")
_ORIGIN_KEYS = ("data_version", "scene_token", "lidar_frame_token", "original_index")
_DIGEST_KEYS = ("partition_digest", "fixed_partition_digest", "raw6_digest")


def _first_present(mapping, keys, what):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    raise PairingError(f"缺少{what}字段（可用键：{', '.join(keys)}）")


def _uniform_scalar(value, name, n):
    """每帧的身份字段应为标量字符串；也接受逐点常量数组（必须全部同值）。"""
    if isinstance(value, (str, np.str_)):
        text = str(value)
        if not text:
            raise PairingError(f"{name} 不能为空字符串")
        return text
    array = np.asarray(value)
    if array.ndim == 1 and len(array) == n and array.dtype.kind in "USO":
        unique = {str(item) for item in array.tolist()}
        if len(unique) != 1:
            raise PairingError(f"{name} 在一帧内必须同值，实际 {sorted(unique)[:4]}")
        text = next(iter(unique))
        if not text:
            raise PairingError(f"{name} 不能为空字符串")
        return text
    raise PairingError(f"{name} 必须是字符串标量或长度 {n} 的常量字符串数组")


def _normalize_raw6(value, n, name):
    array = np.asarray(value)
    if array.shape != (n, RAW_VIEWS):
        raise PairingError(f"{name} 形状必须是 ({n}, {RAW_VIEWS})，实际 {array.shape}")
    if array.dtype.kind == "b":
        return array.astype(bool, copy=True)
    if array.dtype.kind not in "iu":
        raise PairingError(f"{name} 必须是布尔或 0/1 整数数组，实际 dtype={array.dtype}")
    if bool(((array != 0) & (array != 1)).any()):
        raise PairingError(f"{name} 只能是布尔或 0/1")
    return array.astype(bool, copy=True)


def _normalize_frame(frame, side):
    """把一帧原始输出规范成只含校验后的整数/布尔数组；不保存概率或特征。"""
    if not isinstance(frame, Mapping):
        raise PairingError(f"{side} 帧必须是映射，实际 {type(frame).__name__}")
    origin = frame.get("origin")
    if origin is not None and not isinstance(origin, Mapping):
        raise PairingError(f"{side}.origin 必须是映射")
    origin_source = origin if origin is not None else frame

    raw_labels = _first_present(frame, _LABEL_KEYS, f"{side} 真值")
    labels = check_labels(raw_labels, f"{side}.labels")
    n = int(labels.shape[0])
    raw_prediction = _first_present(frame, _PREDICTION_KEYS, f"{side} 预测类别")
    prediction = check_predictions(raw_prediction, labels, f"{side}.prediction")
    if prediction.shape != (n,):
        raise PairingError(f"{side}.prediction 长度 {prediction.shape} 与 labels {n} 不一致")

    missing = [key for key in _ORIGIN_KEYS if key not in origin_source]
    if missing:
        raise PairingError(f"{side} 缺少原点身份字段：{missing}（原点行号不能由 xyz 最近邻替代）")
    data_version = _uniform_scalar(origin_source["data_version"], f"{side}.data_version", n)
    scene_token = _uniform_scalar(origin_source["scene_token"], f"{side}.scene_token", n)
    frame_token = _uniform_scalar(origin_source["lidar_frame_token"],
                                  f"{side}.lidar_frame_token", n)
    original_index = _int_array(origin_source["original_index"],
                                f"{side}.original_index", ndim=1)
    if original_index.shape != (n,):
        raise PairingError(f"{side}.original_index 长度 {original_index.shape} 与点数 {n} 不一致")
    if n and int(original_index.min()) < 0:
        raise PairingError(f"{side}.original_index 不能为负")
    if n > 1 and not bool(np.all(np.diff(original_index) > 0)):
        raise PairingError(f"{side}.original_index 必须严格递增（保留原始点行序；乱序/重复即失败）")

    raw6 = None
    for key in _RAW6_KEYS:
        if key in frame and frame[key] is not None:
            raw6 = _normalize_raw6(frame[key], n, f"{side}.{key}")
            break
    digest = None
    for key in _DIGEST_KEYS:
        if key in frame and frame[key] is not None:
            digest = str(frame[key])
            if not digest:
                raise PairingError(f"{side}.{key} 不能为空")
            break
    condition = frame.get("condition")
    if condition is not None:
        condition = str(condition)
        if not condition:
            raise PairingError(f"{side}.condition 不能为空字符串")
    return {
        "data_version": data_version,
        "scene_token": scene_token,
        "lidar_frame_token": frame_token,
        "original_index": original_index,
        "labels": labels,
        "prediction": prediction,
        "raw6": raw6,
        "partition_digest": digest,
        "condition": condition,
        "n_raw": n,
    }


def _normalize_declared(declared):
    if declared is None:
        return None
    if isinstance(declared, str) or not isinstance(declared, (Sequence, tuple, list)):
        raise PairingError("declared_condition_change 必须是 (参照条件, 候选条件) 二元组")
    if len(declared) != 2:
        raise PairingError("declared_condition_change 必须是 (参照条件, 候选条件) 二元组")
    first, second = str(declared[0]), str(declared[1])
    if not first or not second:
        raise PairingError("declared_condition_change 的条件名不能为空")
    return first, second


def _validate_pair(ref, cand, declared):
    """逐帧五项硬校验：帧身份、原点行号、标签、预测/标签形状、固定分区与条件声明。"""
    for key in ("data_version", "scene_token", "lidar_frame_token"):
        if ref[key] != cand[key]:
            raise PairingError(
                f"帧身份不一致（{key}）：参照={ref[key]!r} 候选={cand[key]!r}")
    if not np.array_equal(ref["original_index"], cand["original_index"]):
        raise PairingError(
            f"原点行号不一致：帧 {ref['lidar_frame_token']}（{ref['n_raw']} vs {cand['n_raw']} 点）")
    if not np.array_equal(ref["labels"], cand["labels"]):
        different = int(np.count_nonzero(ref["labels"] != cand["labels"]))
        raise PairingError(
            f"真值标签不一致：帧 {ref['lidar_frame_token']} 有 {different} 点不同")
    if ref["raw6"] is not None or cand["raw6"] is not None:
        if ref["raw6"] is None or cand["raw6"] is None:
            raise PairingError("固定原点分区 raw6 只有一边提供，无法核验分区一致")
        if not np.array_equal(ref["raw6"], cand["raw6"]):
            different = int(np.count_nonzero(np.any(ref["raw6"] != cand["raw6"], axis=1)))
            raise PairingError(
                f"固定原点分区 raw6 不一致：帧 {ref['lidar_frame_token']} 有 {different} 点不同")
    if ref["partition_digest"] is not None or cand["partition_digest"] is not None:
        if ref["partition_digest"] != cand["partition_digest"]:
            raise PairingError(
                f"固定分区摘要不一致：帧 {ref['lidar_frame_token']}")
    ref_cond, cand_cond = ref["condition"], cand["condition"]
    if declared is not None:
        if ref_cond is None or cand_cond is None:
            raise PairingError("声明了条件变化，但帧缺少 condition 字段")
        if (ref_cond, cand_cond) != declared:
            raise PairingError(
                f"实际条件 {(ref_cond, cand_cond)} 与声明变化 {declared} 不一致")
    else:
        if (ref_cond is None) != (cand_cond is None):
            raise PairingError("只有一边标注 condition；条件不同的配对必须显式声明条件变化")
        if ref_cond != cand_cond:
            raise PairingError(
                f"条件不同 {(ref_cond, cand_cond)}：必须显式声明 declare_condition_change 才允许压力配对")
    if not math.isfinite(0.0):  # pragma: no cover - 仅防御解释器异常
        raise PairingError("环境异常")


# ---------------------------------------------------------------- 四格核心
def _four_from_masks(ref_ok, cand_ok):
    cc = int(np.count_nonzero(ref_ok & cand_ok))
    wc = int(np.count_nonzero(~ref_ok & cand_ok))
    cw = int(np.count_nonzero(ref_ok & ~cand_ok))
    ww = int(np.count_nonzero(~ref_ok & ~cand_ok))
    return cc, wc, cw, ww


def _rates(cc, wc, cw, ww):
    rescued_den = wc + ww
    harmed_den = cc + cw
    return {
        "rescue_rate": (wc / rescued_den) if rescued_den > 0 else None,
        "harm_rate": (cw / harmed_den) if harmed_den > 0 else None,
    }


def _counts_dict(cc, wc, cw, ww):
    valid = cc + wc + cw + ww
    net = wc - cw
    if net != (cc + wc) - (cc + cw):
        raise AssertionError("四格净数恒等式失败")
    if valid != cc + wc + cw + ww:  # pragma: no cover
        raise AssertionError("四格和恒等式失败")
    result = {
        "cc": int(cc), "wc": int(wc), "cw": int(cw), "ww": int(ww),
        "valid": int(valid), "net": int(net),
        "reference_correct": int(cc + cw),
        "candidate_correct": int(cc + wc),
    }
    result.update(_rates(cc, wc, cw, ww))
    return result


def _by_class_rows(by_class):
    """by_class: (16, 4) int64 -> 逐类四格与变化率；四格和/分母 0 规则同总体。"""
    rows = []
    for index, name in enumerate(CLASS_NAMES):
        cc, wc, cw, ww = (int(value) for value in by_class[index])
        item = {"class_index": index, "class_name": name,
                "cc": cc, "wc": wc, "cw": cw, "ww": ww,
                "valid": cc + wc + cw + ww, "net": wc - cw}
        item.update(_rates(cc, wc, cw, ww))
        support = item["valid"]
        item["reference_recall"] = ((cc + cw) / support) if support > 0 else None
        item["candidate_recall"] = ((cc + wc) / support) if support > 0 else None
        item["delta_recall_pp"] = (
            float(Fraction(100 * (wc - cw), support)) if support > 0 else None)
        rows.append(item)
    return rows


def _partition_masks(ref, valid):
    """返回 {slot: bool[N]}；raw6 缺失时只有 all；overlap 独立另记。"""
    masks = {"all": valid.copy()}
    raw6 = ref["raw6"]
    if raw6 is not None:
        front = raw6[:, FRONT_COLUMN]
        any_view = raw6.any(axis=1)
        other = any_view & ~front
        outside = ~any_view
        overlap = raw6.sum(axis=1) >= 2
        masks.update({
            "front": valid & front,
            "other": valid & other,
            "outside": valid & outside,
            OVERLAP: valid & overlap,
        })
    return masks


def _region_label(ref, row):
    raw6 = ref["raw6"]
    if raw6 is None:
        return None
    if raw6[row, FRONT_COLUMN]:
        return "front"
    if raw6[row].any():
        return "other"
    return "outside"


def _example(ref, row, transition, truth, ref_pred, cand_pred):
    return {
        "transition": transition,
        "data_version": ref["data_version"],
        "scene_token": ref["scene_token"],
        "lidar_frame_token": ref["lidar_frame_token"],
        "original_index": int(ref["original_index"][row]),
        "truth": int(truth),
        "truth_name": CLASS_NAMES[int(truth)],
        "reference_prediction": int(ref_pred),
        "candidate_prediction": int(cand_pred),
        "region": _region_label(ref, row),
        "overlap": (bool(ref["raw6"][row].sum() >= 2) if ref["raw6"] is not None else None),
    }


def _pair_core(ref, cand, *, max_examples=0):
    """核心同点累计；输入已校验。返回整数累计与少量样例键，不返回逐点数组。"""
    labels = ref["labels"]
    ref_pred_all = ref["prediction"]
    cand_pred_all = cand["prediction"]
    n_raw = int(labels.shape[0])
    valid = (labels >= 0) & (labels < CLASSES)
    n_valid = int(np.count_nonzero(valid))
    truth = labels[valid]
    ref_pred = ref_pred_all[valid]
    cand_pred = cand_pred_all[valid]
    ref_ok = ref_pred == truth
    cand_ok = cand_pred == truth

    masks = _partition_masks(ref, valid)
    slots = list(masks)
    counts = np.zeros((len(slots), 4), dtype=np.int64)
    by_class = np.zeros((len(slots), CLASSES, 4), dtype=np.int64)
    conf_ref = np.zeros((len(slots), CLASSES, CLASSES), dtype=np.int64)
    conf_cand = np.zeros((len(slots), CLASSES, CLASSES), dtype=np.int64)
    truth_for_slot = {}
    refok_for_slot = {}
    candok_for_slot = {}
    for slot, mask in masks.items():
        m_truth = labels[mask]
        m_ref = ref_pred_all[mask]
        m_cand = cand_pred_all[mask]
        m_ref_ok = m_ref == m_truth
        m_cand_ok = m_cand == m_truth
        truth_for_slot[slot] = m_truth
        refok_for_slot[slot] = m_ref_ok
        candok_for_slot[slot] = m_cand_ok
        cc = int(np.count_nonzero(m_ref_ok & m_cand_ok))
        wc = int(np.count_nonzero(~m_ref_ok & m_cand_ok))
        cw = int(np.count_nonzero(m_ref_ok & ~m_cand_ok))
        ww = int(np.count_nonzero(~m_ref_ok & ~m_cand_ok))
        if cc + wc + cw + ww != int(m_truth.shape[0]):
            raise AssertionError("分区四格和与有效点数不符")
        counts[slots.index(slot)] = (cc, wc, cw, ww)
        if m_truth.shape[0]:
            for t in range(CLASSES):
                tm = m_truth == t
                if not bool(tm.any()):
                    continue
                r_ok = m_ref_ok[tm]
                c_ok = m_cand_ok[tm]
                by_class[slots.index(slot), t] = (
                    int(np.count_nonzero(r_ok & c_ok)),
                    int(np.count_nonzero(~r_ok & c_ok)),
                    int(np.count_nonzero(r_ok & ~c_ok)),
                    int(np.count_nonzero(~r_ok & ~c_ok)),
                )
            conf_ref[slots.index(slot)] = np.bincount(
                CLASSES * m_truth + m_ref, minlength=CLASSES * CLASSES
            ).reshape(CLASSES, CLASSES)
            conf_cand[slots.index(slot)] = np.bincount(
                CLASSES * m_truth + m_cand, minlength=CLASSES * CLASSES
            ).reshape(CLASSES, CLASSES)

    # 样例键：只保留少量原点身份与类别，不保留逐点预测数组。
    examples = {name: [] for name in _TRANSITIONS}
    if max_examples and max_examples > 0 and n_valid:
        valid_rows = np.flatnonzero(valid)
        all_ref_ok = ref_pred_all[valid_rows] == labels[valid_rows]
        all_cand_ok = cand_pred_all[valid_rows] == labels[valid_rows]
        for name, mask in (
            ("wc", ~all_ref_ok & all_cand_ok),
            ("cw", all_ref_ok & ~all_cand_ok),
            ("ww", ~all_ref_ok & ~all_cand_ok),
        ):
            picks = np.flatnonzero(mask)[: int(max_examples)]
            for position in picks:
                row = int(valid_rows[int(position)])
                examples[name].append(_example(
                    ref, row, name, labels[row], ref_pred_all[row], cand_pred_all[row]))
    return {
        "n_raw": n_raw,
        "n_valid": n_valid,
        "n_ignored": n_raw - n_valid,
        "slots": slots,
        "counts": counts,
        "by_class": by_class,
        "conf_ref": conf_ref,
        "conf_cand": conf_cand,
        "examples": examples,
    }


def _invariants(counts, by_class, conf_ref, conf_cand, slots):
    """对累计结果做恒等式自检；任何不成立立即抛 AssertionError（实现错误）。"""
    checks = {}
    for index, slot in enumerate(slots):
        cc, wc, cw, ww = (int(v) for v in counts[index])
        valid = cc + wc + cw + ww
        if int(by_class[index].sum()) != valid:
            raise AssertionError(f"{slot}: 逐类四格和 {int(by_class[index].sum())} != 有效点 {valid}")
        for cell_index in range(4):
            if int(by_class[index, :, cell_index].sum()) != int(counts[index, cell_index]):
                raise AssertionError(f"{slot}: 逐类第 {cell_index} 格之和与总体不符")
        ref_trace = int(np.trace(conf_ref[index]))
        cand_trace = int(np.trace(conf_cand[index]))
        if ref_trace != cc + cw or cand_trace != cc + wc:
            raise AssertionError(f"{slot}: 两迹与逐点正确数不符")
        if int(conf_ref[index].sum()) != valid or int(conf_cand[index].sum()) != valid:
            raise AssertionError(f"{slot}: 混淆矩阵有效点数与四格和不符")
        if not np.array_equal(conf_ref[index].sum(axis=1), conf_cand[index].sum(axis=1)):
            raise AssertionError(f"{slot}: 参照/候选真值类别支持不同")
        if wc - cw != cand_trace - ref_trace:
            raise AssertionError(f"{slot}: 净正确点不等于两迹差")
    checks["four_cell_sum_equals_valid"] = True
    checks["class_sums_match_total"] = True
    checks["net_equals_trace_difference"] = True
    checks["truth_support_equal"] = True
    if "front" in slots:
        idx = {slot: slots.index(slot) for slot in slots}
        region_sum = counts[idx["front"]] + counts[idx["other"]] + counts[idx["outside"]]
        if not np.array_equal(region_sum, counts[idx["all"]]):
            raise AssertionError("front+other+outside 四格之和必须等于全场")
        checks["regions_sum_to_all"] = True
        if OVERLAP in slots:
            union = counts[idx["front"]] + counts[idx["other"]]
            if bool((counts[idx[OVERLAP]] > union).any()):
                raise AssertionError("overlap 必须是 front 与 other 子集")
            checks["overlap_subset_of_union"] = True
    else:
        checks["regions_sum_to_all"] = None
        checks["overlap_subset_of_union"] = None
    return checks


def _matrices_json(matrix):
    return [[int(value) for value in row] for row in matrix.tolist()]


def _frame_summary(ref, cand, declared, core, checks, examples):
    slots = core["slots"]
    partitions = {}
    for index, slot in enumerate(slots):
        if slot == OVERLAP:
            continue
        cc, wc, cw, ww = (int(v) for v in core["counts"][index])
        partitions[slot] = {
            "counts": _counts_dict(cc, wc, cw, ww),
            "by_class": _by_class_rows(core["by_class"][index]),
            "confusion_reference": _matrices_json(core["conf_ref"][index]),
            "confusion_candidate": _matrices_json(core["conf_cand"][index]),
            "classes": CLASSES,
        }
    overlap = None
    if OVERLAP in slots:
        index = slots.index(OVERLAP)
        cc, wc, cw, ww = (int(v) for v in core["counts"][index])
        overlap = {"exclusive": False, "counts": _counts_dict(cc, wc, cw, ww)}
    cc, wc, cw, ww = (int(v) for v in core["counts"][0])
    counts = _counts_dict(cc, wc, cw, ww)
    return {
        "schema": SCHEMA,
        "data_version": ref["data_version"],
        "scene_token": ref["scene_token"],
        "lidar_frame_token": ref["lidar_frame_token"],
        "conditions": {"reference": ref["condition"], "candidate": cand["condition"]},
        "declared_condition_change": list(declared) if declared else None,
        "n_raw": core["n_raw"],
        "n_valid": core["n_valid"],
        "n_ignored": core["n_ignored"],
        "counts": counts,
        "partitions": partitions,
        "overlap": overlap,
        "examples": examples,
        "checks": checks,
    }


def pair_frame_predictions(reference, candidate, *, declared_condition_change=None,
                           max_examples=8):
    """同点配对一帧，返回四格计数/逐类四格/整数混淆矩阵与少量样例键。

    ``reference`` 与 ``candidate`` 各是一个映射，至少包含：
      labels/label/target/origin_segment、prediction/predictions/predicted/pred，
      原点身份 ``data_version, scene_token, lidar_frame_token, original_index``
      （可放在 ``origin`` 子映射，或直接放在顶层）。
    可选：``raw6``（N×6 固定原始掩码，两边须逐点一致）、``partition_digest``
    （两边须一致）、``condition``。条件不同时必须显式给
    ``declared_condition_change=(参照条件, 候选条件)``。

    注意：只接受逐点预测；传入两张 16x16 混淆矩阵不能得到四格（会因缺少
    标签/原点/预测而报错）。
    """
    if not isinstance(max_examples, int) or max_examples < 0:
        raise PairingError("max_examples 必须是非负整数")
    declared = _normalize_declared(declared_condition_change)
    ref = _normalize_frame(reference, "reference")
    cand = _normalize_frame(candidate, "candidate")
    _validate_pair(ref, cand, declared)
    core = _pair_core(ref, cand, max_examples=max_examples)
    checks = _invariants(core["counts"], core["by_class"], core["conf_ref"],
                         core["conf_cand"], core["slots"])
    examples = []
    for name in _TRANSITIONS:
        examples.extend(core["examples"][name])
    return _frame_summary(ref, cand, declared, core, checks, examples)


class PairAccumulator:
    """按帧流式累计同点配对；只保留整数计数/矩阵、场景计数与有限样例键。"""

    def __init__(self, *, declared_condition_change=None, max_examples=8):
        if not isinstance(max_examples, int) or max_examples < 0:
            raise PairingError("max_examples 必须是非负整数")
        self.declared = _normalize_declared(declared_condition_change)
        self.max_examples = max_examples
        self._conditions = None
        self._has_raw6 = None
        self._slots = None
        self._counts = None
        self._by_class = None
        self._conf_ref = None
        self._conf_cand = None
        self._n_frames = 0
        self._n_raw = 0
        self._n_valid = 0
        self._n_ignored = 0
        self._scene_order = []
        self._scene_frames = []
        self._scene_counts = []
        self._scene_by_class = []
        self._scene_conf_ref = []
        self._scene_conf_cand = []
        self._examples = {name: [] for name in _TRANSITIONS}
        self._frame_keys = set()
        self._checks = None

    # -- 内部：创建阵列
    def _init_layout(self, slots, has_raw6):
        self._slots = tuple(slots)
        self._has_raw6 = bool(has_raw6)
        count = len(slots)
        self._counts = np.zeros((count, 4), dtype=np.int64)
        self._by_class = np.zeros((count, CLASSES, 4), dtype=np.int64)
        self._conf_ref = np.zeros((count, CLASSES, CLASSES), dtype=np.int64)
        self._conf_cand = np.zeros((count, CLASSES, CLASSES), dtype=np.int64)
        self._checks = None

    def add_frame(self, reference, candidate):
        """加入一帧原始输出并累计；返回该帧的四格计数。错项立即抛 PairingError。"""
        ref = _normalize_frame(reference, "reference")
        cand = _normalize_frame(candidate, "candidate")
        _validate_pair(ref, cand, self.declared)
        frame_key = (ref["data_version"], ref["scene_token"], ref["lidar_frame_token"])
        if frame_key in self._frame_keys:
            raise PairingError(f"同一帧被重复加入：{frame_key}")
        conditions = (ref["condition"], cand["condition"])
        if self._conditions is None:
            self._conditions = conditions
        elif conditions != self._conditions:
            raise PairingError(f"同一配对内的条件不一致：已有 {self._conditions}，新帧 {conditions}")
        core = _pair_core(ref, cand, max_examples=self.max_examples)
        if self._slots is None:
            self._init_layout(core["slots"], ref["raw6"] is not None)
        elif tuple(core["slots"]) != self._slots:
            raise PairingError("同一配对内固定分区证据不一致（部分帧缺 raw6）")
        self._frame_keys.add(frame_key)
        self._n_frames += 1
        self._n_raw += core["n_raw"]
        self._n_valid += core["n_valid"]
        self._n_ignored += core["n_ignored"]
        self._counts += core["counts"]
        self._by_class += core["by_class"]
        self._conf_ref += core["conf_ref"]
        self._conf_cand += core["conf_cand"]
        scene = ref["scene_token"]
        if scene not in self._scene_order:
            self._scene_order.append(scene)
            self._scene_frames.append(0)
            self._scene_counts.append(np.zeros((len(self._slots), 4), dtype=np.int64))
            self._scene_by_class.append(
                np.zeros((len(self._slots), CLASSES, 4), dtype=np.int64))
            self._scene_conf_ref.append(
                np.zeros((len(self._slots), CLASSES, CLASSES), dtype=np.int64))
            self._scene_conf_cand.append(
                np.zeros((len(self._slots), CLASSES, CLASSES), dtype=np.int64))
        scene_index = self._scene_order.index(scene)
        self._scene_frames[scene_index] += 1
        self._scene_counts[scene_index] += core["counts"]
        self._scene_by_class[scene_index] += core["by_class"]
        self._scene_conf_ref[scene_index] += core["conf_ref"]
        self._scene_conf_cand[scene_index] += core["conf_cand"]
        for name in _TRANSITIONS:
            room = self.max_examples - len(self._examples[name])
            if room > 0 and core["examples"][name]:
                self._examples[name].extend(core["examples"][name][:room])
        cc, wc, cw, ww = (int(v) for v in core["counts"][0])
        return _counts_dict(cc, wc, cw, ww)

    @property
    def frames(self):
        return self._n_frames

    def result(self):
        """返回可 JSON 序列化的整数累计结果（含逐场景计数与矩阵）。空累计报错。"""
        if self._n_frames == 0:
            raise PairingError("还没有任何配对帧")
        checks = _invariants(self._counts, self._by_class, self._conf_ref,
                             self._conf_cand, self._slots)
        partitions = {}
        for index, slot in enumerate(self._slots):
            if slot == OVERLAP:
                continue
            cc, wc, cw, ww = (int(v) for v in self._counts[index])
            partitions[slot] = {
                "counts": _counts_dict(cc, wc, cw, ww),
                "by_class": _by_class_rows(self._by_class[index]),
                "confusion_reference": _matrices_json(self._conf_ref[index]),
                "confusion_candidate": _matrices_json(self._conf_cand[index]),
                "classes": CLASSES,
            }
        overlap = None
        if OVERLAP in self._slots:
            index = self._slots.index(OVERLAP)
            cc, wc, cw, ww = (int(v) for v in self._counts[index])
            overlap = {
                "exclusive": False,
                "counts": _counts_dict(cc, wc, cw, ww),
                "by_class": _by_class_rows(self._by_class[index]),
            }
        cc, wc, cw, ww = (int(v) for v in self._counts[0])
        counts = _counts_dict(cc, wc, cw, ww)
        scenes = []
        for position, token in enumerate(self._scene_order):
            scene_partitions = {}
            for index, slot in enumerate(self._slots):
                if slot == OVERLAP:
                    continue
                scc, swc, scw, sww = (
                    int(v) for v in self._scene_counts[position][index])
                scene_partitions[slot] = _counts_dict(scc, swc, scw, sww)
            scene_overlap = None
            if OVERLAP in self._slots:
                index = self._slots.index(OVERLAP)
                scc, swc, scw, sww = (
                    int(v) for v in self._scene_counts[position][index])
                scene_overlap = _counts_dict(scc, swc, scw, sww)
            scenes.append({
                "scene_token": token,
                "n_frames": int(self._scene_frames[position]),
                "counts": scene_partitions["all"],
                "partitions": scene_partitions,
                "overlap": scene_overlap,
                "confusion_reference": _matrices_json(self._scene_conf_ref[position][0]),
                "confusion_candidate": _matrices_json(self._scene_conf_cand[position][0]),
            })
        examples = []
        for name in _TRANSITIONS:
            examples.extend(self._examples[name])
        return {
            "schema": SCHEMA,
            "pair_method": "same_point_predictions",
            "n_frames": int(self._n_frames),
            "n_scenes": len(self._scene_order),
            "scene_order": list(self._scene_order),
            "conditions": ({"reference": self._conditions[0],
                            "candidate": self._conditions[1]}
                           if self._conditions is not None else None),
            "declared_condition_change": (list(self.declared) if self.declared else None),
            "n_raw": int(self._n_raw),
            "n_valid": int(self._n_valid),
            "n_ignored": int(self._n_ignored),
            "counts": counts,
            "partitions": partitions,
            "overlap": overlap,
            "scenes": scenes,
            "examples": examples,
            "checks": checks,
        }


def pair_frames(reference_frames, candidate_frames, *, declared_condition_change=None,
                max_examples=8):
    """逐帧配对两个完整预测流；帧数、帧序、帧身份、原点、标签、分区任一不齐即失败。"""
    if isinstance(reference_frames, Mapping) or isinstance(candidate_frames, Mapping):
        if not (isinstance(reference_frames, Mapping) and isinstance(candidate_frames, Mapping)):
            raise PairingError("帧流要么都是序列，要么都是映射")
        ref_keys = list(reference_frames.keys())
        cand_keys = list(candidate_frames.keys())
        if ref_keys != cand_keys:
            raise PairingError("参照与候选的帧键集合/顺序不一致，不能只比较交集")
        reference_frames = [reference_frames[key] for key in ref_keys]
        candidate_frames = [candidate_frames[key] for key in cand_keys]
    if isinstance(reference_frames, (str, bytes)) or isinstance(candidate_frames, (str, bytes)):
        raise PairingError("帧流必须是帧映射的序列")
    reference_frames = list(reference_frames)
    candidate_frames = list(candidate_frames)
    if len(reference_frames) != len(candidate_frames):
        raise PairingError(
            f"帧数不一致：参照 {len(reference_frames)} 帧，候选 {len(candidate_frames)} 帧；不能用交集替代全场")
    if not reference_frames:
        raise PairingError("帧流为空，无法配对")
    accumulator = PairAccumulator(declared_condition_change=declared_condition_change,
                                  max_examples=max_examples)
    for position, (ref_frame, cand_frame) in enumerate(zip(reference_frames, candidate_frames)):
        try:
            accumulator.add_frame(ref_frame, cand_frame)
        except PairingError as error:
            raise PairingError(f"第 {position} 帧：{error}") from error
    return accumulator.result()


# ---------------------------------------------------------------- 与混淆矩阵的核对
def verify_pair_against_matrices(pair_result, reference_matrix, candidate_matrix, *,
                                 partition="all", require_exact=True):
    """用评测矩阵核对同点四格；只做核对，绝不从矩阵反推四格。

    - ``reference_matrix`` / ``candidate_matrix``：16x16 整数全场（或指定分区）矩阵；
    - ``require_exact=True`` 时要求同点预测累计的两张矩阵与评测矩阵逐项一致；
    - 四格和 = 有效点；``wc-cw`` = 候选迹 - 参照迹 = 两矩阵迹差；
    - 真值类别支持（行和）必须一致。
    """
    if not isinstance(pair_result, Mapping) or "partitions" not in pair_result:
        raise PairingError("pair_result 必须是同点配对结果（不含由矩阵反推的接口）")
    if partition not in pair_result["partitions"]:
        raise PairingError(f"配对结果没有分区 {partition!r}")
    ref_m = as_count_matrix(reference_matrix, "reference_matrix")
    cand_m = as_count_matrix(candidate_matrix, "candidate_matrix")
    item = pair_result["partitions"][partition]
    counts = item["counts"]
    got_ref = as_count_matrix(item["confusion_reference"], "pair.reference_confusion")
    got_cand = as_count_matrix(item["confusion_candidate"], "pair.candidate_confusion")
    ref_trace = int(np.trace(ref_m))
    cand_trace = int(np.trace(cand_m))
    valid = int(counts["valid"])
    net = int(counts["net"])
    if valid != counts["cc"] + counts["wc"] + counts["cw"] + counts["ww"]:
        raise AssertionError("四格和必须等于有效点")
    if net != counts["wc"] - counts["cw"]:
        raise AssertionError("净正确点必须等于 wc-cw")
    if net != cand_trace - ref_trace:
        raise PairingError(
            f"四格净数 {net} 与两矩阵迹差 {cand_trace - ref_trace} 不一致")
    if not np.array_equal(ref_m.sum(axis=1), cand_m.sum(axis=1)):
        raise PairingError("参照与候选的真值类别支持（行和）不一致")
    if require_exact:
        if not np.array_equal(got_ref, ref_m):
            raise PairingError("同点累计的参照混淆矩阵与评测矩阵不一致（非同一批原点/预测）")
        if not np.array_equal(got_cand, cand_m):
            raise PairingError("同点累计的候选混淆矩阵与评测矩阵不一致（非同一批原点/预测）")
    if int(got_ref.sum()) != valid or int(got_cand.sum()) != valid:
        raise PairingError("同点累计矩阵的有效点数与四格和不一致")
    return {
        "ok": True,
        "partition": partition,
        "valid": valid,
        "net": net,
        "reference_trace": ref_trace,
        "candidate_trace": cand_trace,
        "trace_difference": cand_trace - ref_trace,
        "four_cell_sum": counts["cc"] + counts["wc"] + counts["cw"] + counts["ww"],
        "exact_matrix_match": bool(np.array_equal(got_ref, ref_m)
                                   and np.array_equal(got_cand, cand_m)),
        "truth_support_equal": True,
        "four_cell_equals_candidate_minus_reference_correct": (
            net == (counts["cc"] + counts["wc"]) - (counts["cc"] + counts["cw"])),
    }


def export_pair_matrices(pair_result, output_dir, stem):
    """把同点配对结果中的整数矩阵导出为可复算 JSON（场景行序保持配对首见顺序）。

    返回写出的各文件字节数；文件写入由 ``reports.atomic_write_*`` 或调用方负责原子落盘。
    这里只返回 payload，便于 reports 统一原子写。
    """
    partitions = {}
    for name, item in pair_result["partitions"].items():
        partitions[name] = {
            "confusion_reference": item["confusion_reference"],
            "confusion_candidate": item["confusion_candidate"],
            "by_class_four_cells": [
                [row["cc"], row["wc"], row["cw"], row["ww"]] for row in item["by_class"]],
        }
    payload = {
        "schema": SCHEMA,
        "pair_method": "same_point_predictions",
        "declared_condition_change": pair_result.get("declared_condition_change"),
        "conditions": pair_result.get("conditions"),
        "scene_order": pair_result.get("scene_order", []),
        "partitions": partitions,
        "overlap": pair_result.get("overlap"),
        "scenes": [
            {"scene_token": scene["scene_token"], "n_frames": scene["n_frames"],
             "counts": scene["counts"],
             "confusion_reference": scene["confusion_reference"],
             "confusion_candidate": scene["confusion_candidate"]}
            for scene in pair_result.get("scenes", [])
        ],
        "counts": pair_result["counts"],
        "checks": pair_result.get("checks"),
    }
    return payload


__all__ = [
    "SCHEMA", "CLASS_NAMES", "CLASSES", "IGNORE_LABELS", "REGIONS", "PARTITIONS",
    "OVERLAP", "PairingError", "as_count_matrix", "check_labels", "check_predictions",
    "matrix_from_predictions", "miou_fraction", "miou_pct", "matrix_metrics",
    "class_iou_delta_pp", "pair_frame_predictions", "PairAccumulator", "pair_frames",
    "verify_pair_against_matrices", "export_pair_matrices",
]
