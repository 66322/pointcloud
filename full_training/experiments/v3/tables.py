"""V3 三张底表：分割覆盖、5/10/20 cm 父链几何、14×14 投影块混类与深度。

只依赖 numpy 与标准库，可独立 CPU 测试；不读取数据、不调用模型、不写全量预测。
三张表共用原始点身份：``(data_version, scene_token, lidar_frame_token, original_index)``；
本模块以 ``frame_id``（调用方传入激光帧 token/稳定键）、``scene``、``row_ids``（帧内原始
行号）与 ``camera`` 承接，不自行编造身份。

表① ``SegmentationTable`` —— 场景×条件×固定区×输出头
------------------------------------------------------
- 固定区只由**未施加工况**的 ``raw6`` 决定：``front=raw6[:,CAM_FRONT]``、
  ``other=any(raw6)&~front``、``outside=~any(raw6)``；``sum(raw6)>=2`` 的重叠点只在
  ``overlap_*`` 旁路单独累计，绝不作为第四个互斥区，也不进入三区之和。
- ``raw6`` 的列序必须与 ``camera_names`` 一致，默认使用上游 ``pipeline.RING`` 顺序
  （``CAM_FRONT`` 在第 0 列）；``CAM_FRONT`` 按相机名查找，不按位置猜。
- 混淆矩阵为 16×16 ``int64``，行=真值、列=预测，只计已知标签 0..15；``-1``/``255`` 为
  忽略标签，其余标签值直接报错。``scores``/``matrix_from``/``check_labels`` 与旧
  ``experiments/fusion/_ditr_base/record.py`` 口径一致（空并集类 ``iou`` 为 null、mIoU/mAcc
  中按 0 计，OA 分母为已知标签点数，空时为 0）。
- ``n_raw`` 为原始点数（含忽略点）；``n_label`` 为可计分已知标签点数；``n_pred`` 为有
  **至少一张合法写入票** 的原始点数（图像模型传 ``write_views``）；``n_uncovered`` 为
  ``n_raw-n_pred``；``duplicate_votes`` 为 ``sum(max(0, 每点合法写入票数-1))``。
  纯点/无图模型不传 ``write_views`` 时按原生覆盖处理：``n_pred=n_raw``、
  ``n_uncovered=0``、``duplicate_votes=0``，``write_coverage`` 等视图覆盖字段为 null
  （不适用，不写 0 冒充有图覆盖）。``legal_views`` 仅用于合法/可写覆盖统计。
- 每行带 16×16 ``confusion``（``np.int64``）与旧口径指标字段：``miou_pct``、``macc_pct``、
  ``oa_pct``、逐类 ``iou_*``/``tp_*``/``fp_*``/``fn_*``/``support_*``/``predicted_*``、
  ``supported_classes``。``total_confusion``/``scores_for`` 先合并整数矩阵再求指标，
  不平均区域 mIoU。

表② ``GeometryTable`` —— 帧×层级（5/10/20 cm）×子类型，按点与格两套分母
-----------------------------------------------------------------------
真实父子树（每帧一条，全部来自真实变换/采样/pooling_inverse，调用方提供）::

    raw --raw_to_rep--> rep --rep_to_5--> 5cm --to10--> 10cm --to20--> 20cm

- ``raw_to_rep``：初始采样（原始回波→代表点；``-1`` 表示未保留）；``rep_to_5``：
  代表点→网络 5 cm 节点（``-1`` 表示丢弃）；``to10``/``to20``：真实
  ``pooling_inverse``（5→10、10→20 cm，不允许 ``-1`` 语义外的越界）。所有映射必须是
  整数数组，长度为子节点数、值在 ``[-1, 父节点数)``，越界或非整数直接 ``ValueError``。
- 层级行：``level_cm=5`` 的格由代表点（子女）聚合；``level_cm=10`` 的格由 5 cm 节点聚合；
  ``level_cm=20`` 的格由 10 cm 节点聚合。可见 5 cm 格内混类即协议 C0（原始 5 cm 已合并），
  10/20 cm 格内混类才是真正的父格混类证据。顶层 20 cm 节点的标签只用于确定节点数。
- 映射覆盖（按**点**分母）：``mapped_raw_count`` 为沿完整真实链到达该层的原始点数，
  ``mapping_coverage=mapped_raw_count/raw_count``，``unmapped_raw_count`` 为显式 ``-1``
  丢弃数；任一必需边未知时三者不用 0 冒充：``mapped_raw_count=None``、
  ``mapping_unknown_raw_count=raw_count``、``mapping_coverage=None``。
- 格统计（按**格**分母）：``cell_count`` 为至少有一个可达子女的父格数；``child_count``
  为映射进父格的可达子女总数；``single_child_count``/``multi_child_count``；
  ``label_support_cells`` 为至少有一个已知真值子女的格；``same_class_count`` 为多子且
  至少两个已知标签子女、已知类别恰为 1 的格；``mixed_count`` 为已知类别数 ≥2 的格；
  ``ambiguous_label_count`` 为多子但已知标签子女 <2 的格（不可判同/异类，不按同类或
  异类填）；``label_support_cells``/``same_class``/``mixed`` 的每个计数都附 *_ratio
  （分母 ``cell_count``）。
- 混帧：``frame_bits`` 可选，键 ``raw/rep/5cm/10cm/20cm``，每节点一个 int64 位掩码
  （``1<<原帧序号``；``-1`` 表示来源未知），未显式给的层由下级按可达子女按位或推导。
  多子格的子女来源位有任一未知→``mix_frame_unknown_count``（不当作同帧）；
  全部已知且并集位数 >1→``cross_frame_count``；否则 ``same_frame_count``。未提供任何
  帧来源 → 全部多子格记 ``mix_frame_unknown_count``，同帧/混帧不填 0。
- **代理不是真实链**：``chain_source`` 只能取 ``"real"``/``"proxy"``/``"unknown"``。
  ``proxy`` 行（例如坐标取整代理）会照常给出代理口径计数，但 ``is_real_chain=False``，
  ``aggregate(chain_source="real")`` 与 ``rows(real_only=True)`` 永不包含它们；
  ``unknown`` 行所有格/覆盖统计为 null（显式未知）。需要真实逆链的 C 门槛只能读
  ``chain_source="real"`` 的聚合。

表③ ``ImageProjectionTable`` —— 帧×相机×14×14 块 / 风险桶
-----------------------------------------------------------
- 输入为某帧某相机下**全部原始回波**（含无标签点）的像素坐标 ``uv``、相机系深度 ``z``
  （米，正深度为可见）与标签。深度图固定用 ``(378,672)`` 网格、``floor(u),floor(v)``
  取同像素最小正深度，再裁边 ``3×3`` 最小；同帧同相机、所有可投影原始回波（含无标签）
  都参与竞争。``gap=max(0,z-zmin)``，``tau=0.30+0.01*z``，``gap>tau`` 记超阈值。
- 图像块 ``floor(像素/14)`` → ``27×48``；块的已知类别掩码只由已知标签 0..15 构成，
  混类=至少两个已知真值类；无标签回波只参与深度竞争，不计入块支持/混类/风险桶。
- 对已知标签且深度有效的点：先看所在 14×14 块是否混类，未混类→``not_mixed``；混类块内
  只在**同一 14×14 块**、像素欧氏距离 ≤7 px 的已知标签点里找最近异类（等距取最小原始
  行号）。有邻居时按 ``|z-z邻|``：``≤0.30 m``→``near_depth``，``≥1.00 m``→``jump_depth``，
  中间→``mid_depth``；无邻居→``no_neighbour``。深度/UV 无效→``unknown_depth``（无支持
  为未知，不按近深度或 0 填）。近深度只是代理：每行固定
  ``near_is_proxy=True``、``depth_policy="diagnostic_only"``，本表不做拒绝写入。
- ``n_labelled = n_unknown_depth + n_not_mixed + n_no_neighbour + n_near_depth +
  n_jump_depth + n_mid_depth``，恒等式有测试。UV/z/gap/邻居距离等是内存计算字段；
  落盘行只有桶计数、分母、版本与每桶至多 ``max_examples`` 个原始行号样例。

所有行都是纯 Python 标量（矩阵为 ``np.ndarray[int64]``），不含 NaN/Inf；未观测写 ``None``。
"""
from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16
IGNORE_LABELS = (-1, 255)
REGIONS = ("front", "other", "outside")
REGION_CODES = {name: index for index, name in enumerate(REGIONS)}
CONDITIONS = ("clean", "only_front", "none")

#: 上游 ``_ditr_base/pipeline.RING`` 的相机列序；raw6 的列必须与此同名同序。
CAMERA_NAMES = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
FRONT_CAMERA = "CAM_FRONT"
VIEWS = 6

IMAGE_H, IMAGE_W = 378, 672
PATCH_SIZE = 14
GRID_H, GRID_W = IMAGE_H // PATCH_SIZE, IMAGE_W // PATCH_SIZE
DEPTH_WINDOW = 3
TAU_INTERCEPT_M = 0.30
TAU_SLOPE = 0.01
NEAR_DEPTH_M = 0.30
JUMP_DEPTH_M = 1.00
PAIR_RADIUS_PX = 7.0

GEOMETRY_LEVELS_CM = (5, 10, 20)
GEOMETRY_CHILD_LEVEL = {5: "rep", 10: "5cm", 20: "10cm"}
CHAIN_SOURCES = ("real", "proxy", "unknown")
NODE_LEVELS = ("raw", "rep", "5cm", "10cm", "20cm")

SEGMENTATION_TABLE_VERSION = "v3_segmentation_coverage_v1"
GEOMETRY_TABLE_VERSION = "v3_geometry_parent_chain_v1"
PROJECTION_TABLE_VERSION = "v3_image_projection_block_depth_v1"

_POPCOUNT16 = np.array([bin(value).count("1") for value in range(1 << 16)], dtype=np.int64)


# ====================================================================== 通用校验 / 指标
def _ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _popcount64(values):
    """int64 非负位掩码的置位数（逐元素）；负数按位模式计数，调用方应先处理未知。"""
    array = np.ascontiguousarray(values, dtype=np.int64).view(np.uint64)
    if array.size == 0:
        return np.zeros(array.shape, dtype=np.int64)
    bits = np.unpackbits(array.view(np.uint8).reshape(-1, 8), axis=1)
    return bits.sum(axis=1).astype(np.int64).reshape(array.shape)


def check_labels(labels, *, name="labels"):
    """标签合法范围：只允许 0..15 与 -1/255；其余直接报错（与旧 record.check_labels 一致）。"""
    array = np.asarray(labels)
    if array.dtype.kind not in "iu":
        if array.size == 0:  # 空列表 np.asarray([]) 默认为 float64：作为空整数数组接受
            array = array.astype(np.int64)
        else:
            raise ValueError(f"{name} 必须是整数数组，实际 dtype={array.dtype}")
    array = array.astype(np.int64, copy=False)
    invalid = (array < -1) | ((array >= CLASSES) & (array != IGNORE_LABELS[1]))
    if invalid.any():
        values = sorted({int(value) for value in array[invalid]})
        raise ValueError(f"{name} 超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE_LABELS[1]}）："
                         f"{values[:8]}")
    return array


def _int_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        if array.size == 0:
            array = array.astype(np.int64)
        else:
            raise ValueError(f"{name} 必须是整数数组，实际 dtype={array.dtype}")
    return array.astype(np.int64, copy=False)


def _bool_matrix(values, name, columns=None):
    array = np.asarray(values)
    if array.dtype == bool:
        result = array.copy()
    elif array.dtype.kind in "iu":
        if not np.isin(array, (0, 1)).all():
            raise ValueError(f"{name} 只允许 0/1 或 bool，实际含其他整数")
        result = array.astype(bool)
    else:
        raise ValueError(f"{name} 必须是 bool 或 0/1 整数数组，实际 dtype={array.dtype}")
    if result.ndim != 2:
        raise ValueError(f"{name} 必须是二维 [N,{columns or 'V'}]，实际 shape={result.shape}")
    if columns is not None and result.shape[1] != columns:
        raise ValueError(f"{name} 第二维必须为 {columns}，实际 shape={result.shape}")
    return result


def _bool_vector(values, name, length):
    array = np.asarray(values)
    if array.dtype == bool:
        result = array.copy()
    elif array.dtype.kind in "iu":
        if not np.isin(array, (0, 1)).all():
            raise ValueError(f"{name} 只允许 0/1 或 bool")
        result = array.astype(bool)
    else:
        raise ValueError(f"{name} 必须是 bool 或 0/1 数组，实际 dtype={array.dtype}")
    if result.ndim != 1 or len(result) != length:
        raise ValueError(f"{name} 必须是长度 {length} 的一维数组，实际 shape={result.shape}")
    return result


def front_index(camera_names=CAMERA_NAMES):
    """按相机名定位 CAM_FRONT 列；列集合/数量不符直接报错，不按位置猜。"""
    names = tuple(str(name) for name in camera_names)
    if len(names) != VIEWS or set(names) != set(CAMERA_NAMES):
        raise ValueError(f"相机列序必须恰为 nuScenes 六路具名相机 {CAMERA_NAMES}，实际 {names}")
    return names.index(FRONT_CAMERA)


def regions_from_raw6(raw6, camera_names=CAMERA_NAMES):
    """未施加工况的 raw6 -> (互斥区编码 0/1/2, 重叠 bool)。重叠不是第四个区域。"""
    raw6 = _bool_matrix(raw6, "raw6", columns=VIEWS)
    index = front_index(camera_names)
    any_view = raw6.any(axis=1)
    front = raw6[:, index]
    codes = np.full(raw6.shape[0], REGION_CODES["outside"], dtype=np.int64)
    codes[any_view] = REGION_CODES["other"]
    codes[front] = REGION_CODES["front"]
    overlap = raw6.sum(axis=1) >= 2
    return codes, overlap


def matrix_from(predicted, labels, class_names=CLASS_NAMES):
    """(预测, 标签) -> 16×16 int64 混淆矩阵；行=真值、列=预测，忽略标签不计入。"""
    classes = len(class_names)
    if classes != CLASSES:
        raise ValueError(f"协议固定 {CLASSES} 类，实际 {classes}")
    predicted = _int_array(predicted, "predicted").reshape(-1)
    labels = check_labels(labels, name="labels").reshape(-1)
    if len(predicted) != len(labels):
        raise ValueError(f"预测点数 {len(predicted)} 与标签点数 {len(labels)} 不一致")
    keep = (labels >= 0) & (labels < classes)
    if keep.any():
        values = predicted[keep]
        invalid = (values < 0) | (values >= classes)
        if invalid.any():
            raise ValueError(f"已知标签点上的预测类别越界：{sorted(set(values[invalid].tolist()))[:8]}")
    flat = classes * labels[keep] + predicted[keep]
    return np.bincount(flat, minlength=classes * classes).reshape(classes, classes).astype(np.int64)


def scores(matrix, class_names=CLASS_NAMES):
    """混淆矩阵 -> 全场指标与逐类 IoU/TP/FP/FN/支持数；与旧 record.scores 逐字段一致。"""
    classes = len(class_names)
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (classes, classes):
        raise ValueError(f"混淆矩阵形状应为 {(classes, classes)}，实际 {matrix.shape}")
    if (matrix < 0).any():
        raise ValueError("混淆矩阵不允许负计数")
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diag(matrix)
    fp = predicted - tp
    fn = support - tp
    union = support + predicted - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "iou_pct": float(100 * iou[index]) if union[index] > 0 else None,
            "tp": int(tp[index]), "fp": int(fp[index]), "fn": int(fn[index]),
            "support": int(support[index]), "predicted": int(predicted[index])}
    return {"miou_pct": float(100 * iou.mean()), "macc_pct": float(100 * accuracy.mean()),
            "oa_pct": float(100 * tp.sum() / max(int(support.sum()), 1)),
            "labelled_points": int(support.sum()), "classes": classes,
            "per_class": per_class}


def _metric_fields(matrix, class_names=CLASS_NAMES):
    result = scores(matrix, class_names)
    row = {"miou_pct": result["miou_pct"], "macc_pct": result["macc_pct"],
           "oa_pct": result["oa_pct"], "labelled_points": result["labelled_points"],
           "classes": result["classes"]}
    supported = []
    tp_total = fp_total = fn_total = 0
    for name in class_names:
        entry = result["per_class"][name]
        row[f"iou_{name}"] = entry["iou_pct"]
        for prefix in ("tp", "fp", "fn", "support", "predicted"):
            row[f"{prefix}_{name}"] = entry[prefix]
        tp_total += entry["tp"]
        fp_total += entry["fp"]
        fn_total += entry["fn"]
        if entry["support"] > 0:
            supported.append(name)
    row["tp_total"] = int(tp_total)
    row["fp_total"] = int(fp_total)
    row["fn_total"] = int(fn_total)
    row["supported_classes"] = supported
    row["n_supported_classes"] = len(supported)
    return row


def _write_csv(path, rows, skip=()):
    """把纯标量行写 CSV；None 写空串，bool 写 0/1，list 用 ``|`` 连接，ndarray 跳过。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = []
    for row in rows:
        for key in row:
            if key in skip:
                continue
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            values = []
            for key in columns:
                value = row.get(key)
                if isinstance(value, np.ndarray):
                    value = ""
                elif isinstance(value, (list, tuple)):
                    value = "|".join(str(item) for item in value)
                elif isinstance(value, (bool, np.bool_)):
                    value = int(value)
                elif value is None:
                    value = ""
                values.append(value)
            writer.writerow(values)


# ====================================================================== 表①：分割与覆盖
@dataclass
class _SegCell:
    n_raw: int = 0
    n_label: int = 0
    n_pred: int = 0
    duplicate_votes: int = 0
    n_points_any_legal: int | None = None
    n_points_any_write: int | None = None
    n_legal_views: int | None = None
    n_write_views: int | None = None
    cam_raw: list | None = None
    cam_legal: list | None = None
    cam_write: list | None = None
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((CLASSES, CLASSES), dtype=np.int64))
    overlap: dict | None = None


class SegmentationTable:
    """表①：场景×条件×固定区×输出头 的分割/覆盖底表。逐帧增量累计，不保存逐点预测。"""

    table_version = SEGMENTATION_TABLE_VERSION

    def __init__(self, *, camera_names=CAMERA_NAMES, class_names=CLASS_NAMES):
        names = tuple(str(name) for name in camera_names)
        front_index(names)
        if len(class_names) != CLASSES:
            raise ValueError(f"协议固定 {CLASSES} 类，实际 {len(class_names)}")
        self.camera_names = names
        self.class_names = tuple(class_names)
        self._store: dict[tuple[str, str, str, str], _SegCell] = {}
        self._seen_frames: set[tuple[str, str, str, str]] = set()

    # ------------------------------------------------------------ 写入
    def add_frame(self, *, scene, condition, labels, predicted, head="fused", frame_id=None,
                  raw6=None, region_codes=None, overlap_mask=None,
                  legal_views=None, write_views=None, camera_names=None):
        """累计一帧一个输出头。

        ``labels``/``predicted`` 为**原始点**上的标签与最终回填类别（与帧内原始行同序）；
        ``raw6`` 必须是未施加工况的 [N,6] 原始投影掩码；无图/纯点模型可传 ``region_codes``
        （0/1/2 或 "front"/"other"/"outside"，来自离线帧号投影旁表）并可选 ``overlap_mask``。
        ``legal_views``/``write_views`` 为 [N,6] bool：至少一张合法/可写票决定覆盖；
        不传 ``write_views`` 表示原生全点覆盖（纯点/单头），视图覆盖字段记 null。
        """
        scene, condition, head = str(scene), str(condition), str(head)
        if not scene or not condition or not head:
            raise ValueError("scene/condition/head 必须是非空字符串")
        names = self.camera_names if camera_names is None else tuple(str(name) for name in camera_names)
        front_index(names)
        labels = check_labels(labels).reshape(-1)
        predicted = _int_array(predicted, "predicted").reshape(-1)
        total = len(labels)
        if len(predicted) != total:
            raise ValueError(f"predicted 长度 {len(predicted)} 与 labels 长度 {total} 不一致")
        keep = (labels >= 0) & (labels < CLASSES)
        if keep.any():
            bad = (predicted[keep] < 0) | (predicted[keep] >= CLASSES)
            if bad.any():
                raise ValueError(f"已知标签点上的预测类别越界："
                                 f"{sorted(set(predicted[keep][bad].tolist()))[:8]}")

        if raw6 is not None and region_codes is not None:
            raise ValueError("raw6 与 region_codes 只能提供一个（raw6 才是未加工况原始掩码）")
        raw_matrix = None
        if raw6 is not None:
            raw_given = _bool_matrix(np.asarray(raw6), "raw6", columns=VIEWS)
            if raw_given.shape[0] != total:
                raise ValueError(f"raw6 行数 {raw_given.shape[0]} 与点数 {total} 不一致")
            # 调用方列序可能不同：先按相机名对齐到建表列序，再查 CAM_FRONT 与分桶。
            raw_matrix = raw_given[:, [names.index(name) for name in self.camera_names]]
            codes, overlap = regions_from_raw6(raw_matrix, self.camera_names)
        elif region_codes is not None:
            array = np.asarray(region_codes)
            if array.ndim != 1:
                raise ValueError(f"region_codes 必须是一维，实际 shape={array.shape}")
            if array.dtype.kind in "iu":
                codes = array.astype(np.int64)
                if codes.size and ((codes < 0) | (codes >= len(REGIONS))).any():
                    raise ValueError("region_codes 整数编码只能为 0=front/1=other/2=outside")
            elif array.dtype.kind in "US":
                mapping = REGION_CODES
                try:
                    codes = np.array([mapping[str(item)] for item in array], dtype=np.int64)
                except KeyError as error:
                    raise ValueError(f"region_codes 含未知区域名：{error.args[0]}") from None
            else:
                raise ValueError(f"region_codes 类型不支持：dtype={array.dtype}")
            overlap = None
        else:
            raise ValueError("必须提供 raw6（未加工况原始投影掩码）或 region_codes（离线投影分区）")
        if len(codes) != total:
            raise ValueError(f"区域编码长度 {len(codes)} 与点数 {total} 不一致")
        if overlap_mask is not None:
            supplied_overlap = _bool_vector(overlap_mask, "overlap_mask", total)
            overlap = supplied_overlap if overlap is None else (overlap | supplied_overlap)
        if frame_id is not None:
            seen_key = (scene, condition, head, str(frame_id))
            if seen_key in self._seen_frames:
                raise ValueError(f"同一帧被重复计入：{seen_key}")
        legal = None if legal_views is None else _bool_matrix(legal_views, "legal_views", columns=VIEWS)
        writes = None if write_views is None else _bool_matrix(write_views, "write_views", columns=VIEWS)
        if names != self.camera_names:
            reorder = [names.index(name) for name in self.camera_names]
            if legal is not None:
                legal = legal[:, reorder]
            if writes is not None:
                writes = writes[:, reorder]
        for label, matrix in (("legal_views", legal), ("write_views", writes)):
            if matrix is not None and matrix.shape[0] != total:
                raise ValueError(f"{label} 行数 {matrix.shape[0]} 与点数 {total} 不一致")
        if legal is not None and writes is not None and (writes & ~legal).any():
            raise ValueError("write_views 必须是 legal_views 的子集（不可写未合法票）")
        if writes is not None:
            write_count = writes.sum(axis=1)
            any_write = write_count > 0
            duplicates = np.maximum(write_count - 1, 0)
        else:
            write_count = any_write = duplicates = None
        any_legal = None if legal is None else legal.any(axis=1)

        computed = {}
        for region in REGIONS:
            code = REGION_CODES[region]
            selected = codes == code
            n_raw = int(selected.sum())
            n_label = int((selected & keep).sum())
            confusion = matrix_from(predicted[selected], labels[selected], self.class_names)
            if writes is None:
                n_pred = n_raw
                duplicate_votes = 0
            else:
                n_pred = int((selected & any_write).sum())
                duplicate_votes = int(duplicates[selected].sum())
            computed[region] = {
                "n_raw": n_raw, "n_label": n_label, "n_pred": n_pred,
                "duplicate_votes": duplicate_votes, "confusion": confusion,
                "cam_raw": raw_matrix[selected].sum(axis=0).astype(np.int64).tolist()
                if raw_matrix is not None else None,
                "cam_legal": legal[selected].sum(axis=0).astype(np.int64).tolist()
                if legal is not None else None,
                "cam_write": writes[selected].sum(axis=0).astype(np.int64).tolist()
                if writes is not None else None,
                "n_points_any_legal": int((selected & any_legal).sum()) if any_legal is not None else None,
                "n_points_any_write": int((selected & any_write).sum()) if any_write is not None else None,
                "n_legal_views": int(legal[selected].sum()) if legal is not None else None,
                "n_write_views": int(writes[selected].sum()) if writes is not None else None,
            }
        overlap_part = None
        if overlap is not None:
            overlap_part = {
                "n_raw": int(overlap.sum()),
                "n_label": int((overlap & keep).sum()),
                "n_pred": int((overlap & any_write).sum()) if any_write is not None else int(overlap.sum()),
                "duplicate_votes": int(duplicates[overlap].sum()) if duplicates is not None else 0,
                "confusion": matrix_from(predicted[overlap], labels[overlap], self.class_names),
            }

        for region in REGIONS:
            key = (scene, condition, head, region)
            cell = self._store.get(key)
            if cell is None:
                cell = _SegCell(
                    overlap=None if overlap_part is None else {
                        "n_raw": 0, "n_label": 0, "n_pred": 0, "duplicate_votes": 0,
                        "confusion": np.zeros((CLASSES, CLASSES), dtype=np.int64)})
                self._store[key] = cell
            part = computed[region]
            cell.n_raw += part["n_raw"]
            cell.n_label += part["n_label"]
            cell.n_pred += part["n_pred"]
            cell.duplicate_votes += part["duplicate_votes"]
            cell.confusion += part["confusion"]
            if part["cam_raw"] is not None:
                cell.cam_raw = [a + b for a, b in zip(cell.cam_raw or [0] * VIEWS, part["cam_raw"])]
            if part["cam_legal"] is not None:
                cell.cam_legal = [a + b for a, b in zip(cell.cam_legal or [0] * VIEWS, part["cam_legal"])]
            if part["cam_write"] is not None:
                cell.cam_write = [a + b for a, b in zip(cell.cam_write or [0] * VIEWS, part["cam_write"])]
            for name in ("n_points_any_legal", "n_points_any_write", "n_legal_views", "n_write_views"):
                if part[name] is not None:
                    setattr(cell, name, (getattr(cell, name) or 0) + part[name])
            if overlap_part is not None:
                if cell.overlap is None:
                    # 前序帧只有离线 region_codes（无重叠信息），本帧起才有 raw6/overlap_mask
                    cell.overlap = {"n_raw": 0, "n_label": 0, "n_pred": 0, "duplicate_votes": 0,
                                    "confusion": np.zeros((CLASSES, CLASSES), dtype=np.int64)}
                cell.overlap["n_raw"] += overlap_part["n_raw"]
                cell.overlap["n_label"] += overlap_part["n_label"]
                cell.overlap["n_pred"] += overlap_part["n_pred"]
                cell.overlap["duplicate_votes"] += overlap_part["duplicate_votes"]
                cell.overlap["confusion"] += overlap_part["confusion"]
        if frame_id is not None:
            self._seen_frames.add(seen_key)
        return self.rows(scene=scene, condition=condition, head=head)

    # ------------------------------------------------------------ 读取
    def _row(self, key, cell):
        scene, condition, head, region = key
        row = {
            "table": "segmentation", "version": self.table_version,
            "scene": scene, "condition": condition, "head": head, "region": region,
            "n_raw": int(cell.n_raw), "n_label": int(cell.n_label),
            "n_pred": int(cell.n_pred), "n_uncovered": int(cell.n_raw - cell.n_pred),
            "duplicate_votes": int(cell.duplicate_votes),
            "n_points_any_legal": cell.n_points_any_legal,
            "n_points_any_write": cell.n_points_any_write,
            "n_legal_views": cell.n_legal_views, "n_write_views": cell.n_write_views,
            "legal_coverage": _ratio(cell.n_points_any_legal, cell.n_raw),
            "write_coverage": _ratio(cell.n_points_any_write, cell.n_raw),
            "confusion": cell.confusion.astype(np.int64, copy=True),
        }
        for index, name in enumerate(self.camera_names):
            row[f"cam{index}_raw"] = None if cell.cam_raw is None else int(cell.cam_raw[index])
            row[f"cam{index}_legal"] = None if cell.cam_legal is None else int(cell.cam_legal[index])
            row[f"cam{index}_write"] = None if cell.cam_write is None else int(cell.cam_write[index])
        overlap = cell.overlap
        row["n_overlap_raw"] = None if overlap is None else int(overlap["n_raw"])
        row["n_overlap_label"] = None if overlap is None else int(overlap["n_label"])
        row["n_overlap_pred"] = None if overlap is None else int(overlap["n_pred"])
        row["duplicate_votes_overlap"] = None if overlap is None else int(overlap["duplicate_votes"])
        row["overlap_confusion"] = None if overlap is None else overlap["confusion"].astype(np.int64, copy=True)
        row.update(_metric_fields(cell.confusion, self.class_names))
        return row

    def rows(self, *, condition=None, head=None, region=None, scene=None):
        """按固定顺序返回行：condition（clean/only_front/none 优先）→scene→head→region。"""
        if region is not None and region not in REGION_CODES:
            raise ValueError(f"未知固定区：{region}")

        def order(key):
            key_scene, key_condition, key_head, key_region = key
            condition_rank = CONDITIONS.index(key_condition) if key_condition in CONDITIONS else len(CONDITIONS)
            return (condition_rank, key_condition, key_scene, key_head, REGION_CODES[key_region])

        result = []
        for key in sorted(self._store, key=order):
            key_scene, key_condition, key_head, key_region = key
            if condition is not None and key_condition != condition:
                continue
            if head is not None and key_head != head:
                continue
            if region is not None and key_region != region:
                continue
            if scene is not None and key_scene != str(scene):
                continue
            result.append(self._row(key, self._store[key]))
        return result

    def matrix(self, *, scene, condition, head, region):
        """单行 16×16 int64 混淆矩阵副本。"""
        key = (str(scene), str(condition), str(head), str(region))
        if key not in self._store:
            raise KeyError(f"表中没有该行：{key}")
        return self._store[key].confusion.astype(np.int64, copy=True)

    def total_confusion(self, *, condition=None, head=None, region=None, scene=None):
        """按过滤条件相加整数矩阵（先合并再求指标）；无匹配行报错。"""
        total = np.zeros((CLASSES, CLASSES), dtype=np.int64)
        matched = 0
        for row in self.rows(condition=condition, head=head, region=region, scene=scene):
            total += row["confusion"]
            matched += 1
        if not matched:
            raise KeyError("没有匹配的分割行，不能生成合计矩阵")
        return total

    def scores_for(self, *, condition=None, head=None, region=None, scene=None):
        """过滤后合计矩阵 -> 旧口径 scores（含逐类 IoU/TP/FP/FN）。"""
        return scores(self.total_confusion(condition=condition, head=head, region=region, scene=scene),
                      self.class_names)

    def matrices_int64(self):
        """``{(scene, condition, head, region): int64[16,16]}`` 副本。"""
        return {key: cell.confusion.astype(np.int64, copy=True) for key, cell in self._store.items()}

    def write_csv(self, path):
        """摘要 CSV（标量指标；16×16 矩阵用 ``matrices_int64`` 单独保留）。"""
        rows = self.rows()
        _write_csv(path, rows, skip=("confusion", "overlap_confusion"))


# ====================================================================== 表②：父链几何
def _index_map(values, source_count, target_count, name):
    array = _int_array(values, name)
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维索引，实际 shape={array.shape}")
    if source_count is None:
        raise ValueError(f"{name} 缺少源层节点数（检查对应标签数组是否提供）")
    if len(array) != source_count:
        raise ValueError(f"{name} 长度 {len(array)} 与源层节点数 {source_count} 不一致")
    if target_count is None or target_count < 0:
        raise ValueError(f"{name} 缺少目标层节点数（检查目标层标签数组是否提供）")
    if array.size and ((array < -1).any() or (array >= target_count).any()):
        raise ValueError(f"{name} 索引越界：允许 [-1, {target_count})（-1=丢弃），"
                         f"实际范围 [{int(array.min())}, {int(array.max())}]")
    return array


def _parent_reach(child_map, child_reach, parent_size):
    flags = np.zeros(parent_size, dtype=bool)
    valid = child_reach & (child_map >= 0)
    if valid.any():
        np.logical_or.at(flags, child_map[valid], True)
    return flags


def _derive_bits(child_map, child_reach, child_bits, parent_size):
    """父节点来源位 = 可达子女来源位之或；任一子女未知 -> -1；无子女的父节点留 0（不可达）。"""
    parent_bits = np.zeros(parent_size, dtype=np.int64)
    valid = child_reach & (child_map >= 0)
    if not valid.any():
        return parent_bits
    parents = child_map[valid]
    bits = child_bits[valid]
    known = bits >= 0
    if known.any():
        np.bitwise_or.at(parent_bits, parents[known], bits[known])
    if (~known).any():
        unknown = np.zeros(parent_size, dtype=bool)
        np.logical_or.at(unknown, parents[~known], True)
        parent_bits[unknown] = -1
    return parent_bits


def _cell_stats(child_map, child_labels, child_bits, child_reach, parent_size):
    """按父格统计子数、混类与混帧；必需输入缺失返回 None（未知，不写零）。"""
    if child_map is None or child_labels is None or child_reach is None or parent_size is None:
        return None
    nodes = np.flatnonzero(child_reach)
    if nodes.size:
        parents = child_map[nodes]
        keep = parents >= 0
        nodes, parents = nodes[keep], parents[keep]
    else:
        parents = np.zeros(0, dtype=np.int64)
    counts = np.bincount(parents, minlength=parent_size).astype(np.int64) \
        if parent_size > 0 else np.zeros(0, dtype=np.int64)
    cells = np.flatnonzero(counts > 0)
    per_cell = counts[cells]
    cell_count = int(cells.size)
    child_count = int(counts.sum())
    single_child_count = int((per_cell == 1).sum())
    multi_mask = counts >= 2
    multi_child_count = int(multi_mask.sum())

    labels = child_labels[nodes].astype(np.int64, copy=False)
    known = (labels >= 0) & (labels < CLASSES)
    known_child_count = np.bincount(parents[known], minlength=parent_size).astype(np.int64) \
        if (parent_size > 0 and known.any()) else np.zeros(parent_size, dtype=np.int64)
    masks = np.zeros(parent_size, dtype=np.int64)
    if known.any():
        np.bitwise_or.at(masks, parents[known], np.left_shift(np.int64(1), labels[known]))
    distinct = _POPCOUNT16[np.clip(masks, 0, (1 << 16) - 1)]
    mixed_mask = distinct >= 2
    same_class_mask = multi_mask & (known_child_count >= 2) & (distinct == 1)
    ambiguous_mask = multi_mask & (known_child_count < 2)
    label_support_cells = int((known_child_count[cells] > 0).sum()) if cell_count else 0
    same_class_count = int(same_class_mask.sum())
    mixed_count = int(mixed_mask.sum())
    ambiguous_label_count = int(ambiguous_mask.sum())
    if child_bits is None:
        cross_frame_count = 0
        same_frame_count = 0
        mix_frame_unknown_count = multi_child_count
        provenance_known = False
    else:
        bits = child_bits[nodes].astype(np.int64, copy=False)
        unknown_child = bits < 0
        parent_unknown = np.zeros(parent_size, dtype=bool)
        parent_or = np.zeros(parent_size, dtype=np.int64)
        if nodes.size:
            np.logical_or.at(parent_unknown, parents, unknown_child)
            np.bitwise_or.at(parent_or, parents, np.where(unknown_child, 0, bits))
        unknown_mask = multi_mask & parent_unknown
        known_frame_mask = multi_mask & ~parent_unknown
        cross_frame_count = int((_popcount64(parent_or[known_frame_mask]) > 1).sum())
        same_frame_count = int(known_frame_mask.sum()) - cross_frame_count
        mix_frame_unknown_count = int(unknown_mask.sum())
        provenance_known = True
    return {
        "child_count": child_count,
        "cell_count": cell_count,
        "mean_children_per_cell": _ratio(child_count, cell_count),
        "single_child_count": single_child_count,
        "multi_child_count": multi_child_count,
        "single_child_ratio": _ratio(single_child_count, cell_count),
        "multi_child_ratio": _ratio(multi_child_count, cell_count),
        "label_support_cells": label_support_cells,
        "label_support_ratio": _ratio(label_support_cells, cell_count),
        "known_label_child_count": int(known.sum()),
        "unknown_label_child_count": int(child_count - int(known.sum())),
        "same_class_count": same_class_count,
        "mixed_count": mixed_count,
        "ambiguous_label_count": ambiguous_label_count,
        "same_class_ratio": _ratio(same_class_count, cell_count),
        "mixed_ratio": _ratio(mixed_count, cell_count),
        "ambiguous_label_ratio": _ratio(ambiguous_label_count, cell_count),
        "cross_frame_count": cross_frame_count,
        "same_frame_count": same_frame_count,
        "mix_frame_unknown_count": mix_frame_unknown_count,
        # 来源位整体缺失时，跨帧/同帧比例不可判 -> null；未知比例仍按多子格分母给出。
        "cross_frame_ratio": _ratio(cross_frame_count, multi_child_count) if provenance_known else None,
        "same_frame_ratio": _ratio(same_frame_count, multi_child_count) if provenance_known else None,
        "mix_frame_unknown_ratio": _ratio(mix_frame_unknown_count, multi_child_count),
        "frame_provenance_known": provenance_known,
    }


_GEOMETRY_COUNT_FIELDS = (
    "raw_count", "mapped_raw_count", "unmapped_raw_count", "mapping_unknown_raw_count",
    "child_node_count", "child_count", "cell_count", "single_child_count", "multi_child_count",
    "label_support_cells", "known_label_child_count", "unknown_label_child_count",
    "same_class_count", "mixed_count", "ambiguous_label_count",
    "cross_frame_count", "same_frame_count", "mix_frame_unknown_count",
)
_GEOMETRY_RATIO_FIELDS = (
    "mapping_coverage", "mean_children_per_cell", "single_child_ratio", "multi_child_ratio",
    "label_support_ratio", "same_class_ratio", "mixed_ratio", "ambiguous_label_ratio",
    "cross_frame_ratio", "same_frame_ratio", "mix_frame_unknown_ratio",
)


class GeometryTable:
    """表②：5/10/20 cm 父链几何底表。真实链与 proxy/unknown 严格分账。"""

    table_version = GEOMETRY_TABLE_VERSION

    def __init__(self):
        self._rows: list[dict] = []
        self._edge_rows: list[dict] = []
        self._seen: set[tuple[str, str]] = set()
        self._frames: dict[str, dict] = {}

    # ------------------------------------------------------------ 写入
    def add_frame(self, frame_id, *, raw_labels, raw_to_rep=None, rep_labels=None,
                  rep_to_5=None, labels_5=None, to10=None, labels_10=None,
                  to20=None, labels_20=None, frame_bits=None, chain_source="real",
                  scene=None):
        """累计一帧一条父子链（``real``/``proxy``/``unknown``）。

        映射均为 ``-1``=丢弃、其余为父节点下标；只有 ``chain_source="real"`` 的链进入
        真实聚合。``unknown`` 不携带任何映射，输出显式 null 行。``frame_bits`` 可选，
        提供节点来源位以区分同帧/跨帧/来源未知。
        """
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("frame_id 必须是非空字符串")
        if chain_source not in CHAIN_SOURCES:
            raise ValueError(f"chain_source 只能取 {CHAIN_SOURCES}，实际 {chain_source!r}")
        scene = None if scene is None else str(scene)
        seen_key = (frame_id, chain_source)
        if seen_key in self._seen:
            raise ValueError(f"同一帧同一链来源被重复计入：{seen_key}")
        raw_labels = check_labels(raw_labels, name="raw_labels")
        if raw_labels.ndim != 1:
            raise ValueError(f"raw_labels 必须是一维，实际 shape={raw_labels.shape}")
        raw_count = int(len(raw_labels))

        given = {"raw_to_rep": raw_to_rep, "rep_to_5": rep_to_5, "to10": to10, "to20": to20}
        if chain_source == "unknown":
            provided = [name for name, value in given.items() if value is not None]
            if provided:
                raise ValueError(f"chain_source=unknown 时不应携带映射：{provided}")

        labels = {"raw": raw_labels}
        for name, values in (("rep_labels", rep_labels), ("labels_5", labels_5),
                             ("labels_10", labels_10), ("labels_20", labels_20)):
            if values is not None:
                checked = check_labels(values, name=name)
                if checked.ndim != 1:
                    raise ValueError(f"{name} 必须是一维，实际 shape={checked.shape}")
                labels[name] = checked
        for map_name, label_name in (("raw_to_rep", "rep_labels"), ("rep_to_5", "labels_5"),
                                     ("to10", "labels_10"), ("to20", "labels_20")):
            if given[map_name] is not None and label_name not in labels:
                raise ValueError(f"{map_name} 需要 {label_name} 确定父节点数（不允许越界猜测）")

        n_raw = raw_count
        n_rep = len(rep_labels) if rep_labels is not None else (
            len(rep_to_5) if rep_to_5 is not None else None)
        n5 = len(labels_5) if labels_5 is not None else (len(to10) if to10 is not None else None)
        n10 = len(labels_10) if labels_10 is not None else (len(to20) if to20 is not None else None)
        n20 = len(labels_20) if labels_20 is not None else None
        node_counts = {"raw": n_raw, "rep": n_rep, "5cm": n5, "10cm": n10, "20cm": n20}

        raw_to_rep = _index_map(raw_to_rep, n_raw, n_rep, "raw_to_rep") if raw_to_rep is not None else None
        rep_to_5 = _index_map(rep_to_5, n_rep, n5, "rep_to_5") if rep_to_5 is not None else None
        to10 = _index_map(to10, n5, n10, "to10") if to10 is not None else None
        to20 = _index_map(to20, n10, n20, "to20") if to20 is not None else None

        explicit_bits = {}
        if frame_bits is not None:
            if not isinstance(frame_bits, Mapping):
                raise TypeError("frame_bits 必须是 {层名: int64 数组} 映射")
            for level, values in frame_bits.items():
                if level not in NODE_LEVELS:
                    raise ValueError(f"frame_bits 未知层 {level!r}（允许 {NODE_LEVELS}）")
                count = node_counts[level]
                if count is None:
                    raise ValueError(f"frame_bits[{level!r}] 需要该层节点数（对应标签未提供）")
                array = _int_array(values, f"frame_bits[{level}]")
                if array.ndim != 1 or len(array) != count:
                    raise ValueError(f"frame_bits[{level!r}] 长度应为 {count}，实际 shape={array.shape}")
                if array.size and (array < -1).any():
                    raise ValueError(f"frame_bits[{level!r}] 只允许 -1（来源未知）或非负位掩码")
                explicit_bits[level] = array

        # ---- 边行与映射覆盖
        edges = (
            ("raw_to_rep", "raw", "rep", raw_to_rep, n_rep),
            ("rep_to_5", "rep", "5cm", rep_to_5, n5),
            ("5cm_to_10cm", "5cm", "10cm", to10, n10),
            ("10cm_to_20cm", "10cm", "20cm", to20, n20),
        )
        for edge_name, source_level, target_level, mapping, target_count in edges:
            total = node_counts[source_level]
            if chain_source == "unknown" or mapping is None:
                edge_row = {"total": total, "mapped": None, "dropped": None,
                            "coverage": None, "unknown": True}
            else:
                mapped = int((mapping >= 0).sum())
                dropped = int((mapping == -1).sum())
                edge_row = {"total": total, "mapped": mapped, "dropped": dropped,
                            "coverage": _ratio(mapped, total), "unknown": False}
            edge_row.update({
                "table": "geometry_edge", "version": self.table_version,
                "frame_id": frame_id, "scene": scene, "edge": edge_name,
                "source_level": source_level, "target_level": target_level,
                "target_node_count": target_count,
                "chain_source": chain_source, "is_real_chain": chain_source == "real",
            })
            self._edge_rows.append(edge_row)

        if chain_source == "unknown":
            for level in GEOMETRY_LEVELS_CM:
                self._rows.append(self._blank_row(
                    frame_id, scene, level, raw_count, chain_source, child_node_count=None))
            self._seen.add(seen_key)
            self._frames[frame_id] = {"scene": scene, "chain_source": chain_source}
            return self.rows(frame_id=frame_id)

        # ---- 可达性与逐层映射覆盖（raw 起点）
        raw_reach = np.ones(n_raw, dtype=bool)
        reach = {"raw": raw_reach, "rep": None, "5cm": None, "10cm": None, "20cm": None}
        if raw_to_rep is not None and n_rep is not None:
            reach["rep"] = _parent_reach(raw_to_rep, raw_reach, n_rep)
        if rep_to_5 is not None and reach["rep"] is not None and n5 is not None:
            reach["5cm"] = _parent_reach(rep_to_5, reach["rep"], n5)
        if to10 is not None and reach["5cm"] is not None and n10 is not None:
            reach["10cm"] = _parent_reach(to10, reach["5cm"], n10)
        if to20 is not None and reach["10cm"] is not None and n20 is not None:
            reach["20cm"] = _parent_reach(to20, reach["10cm"], n20)

        # 逐边把 raw 起点沿真实链推进：raw_to_rep -> rep_to_5 -> to10 -> to20。
        # 任一边缺失即从该层起为未知（None），不用 0 冒充覆盖；其余有效边仍由 edge_rows 报告。
        raw_ok = np.ones(n_raw, dtype=bool)
        position = np.arange(n_raw, dtype=np.int64)
        raw_flags = {"5cm": None, "10cm": None, "20cm": None}
        for edge_name, mapping, reached_level in (
                ("raw_to_rep", raw_to_rep, None), ("rep_to_5", rep_to_5, "5cm"),
                ("to10", to10, "10cm"), ("to20", to20, "20cm")):
            if mapping is None:
                break
            new_position = np.full(n_raw, -1, dtype=np.int64)
            if raw_ok.any():
                new_position[raw_ok] = mapping[position[raw_ok]]
            raw_ok = raw_ok & (new_position >= 0)
            position = new_position
            if reached_level is not None:
                raw_flags[reached_level] = raw_ok.copy()

        # ---- 节点来源位：显式提供优先；否则由下级可达子女按位或推导
        node_bits = {"raw": explicit_bits.get("raw"), "rep": explicit_bits.get("rep"),
                     "5cm": explicit_bits.get("5cm"), "10cm": explicit_bits.get("10cm"),
                     "20cm": explicit_bits.get("20cm")}
        if node_bits["rep"] is None and raw_to_rep is not None and node_bits["raw"] is not None \
                and n_rep is not None:
            node_bits["rep"] = _derive_bits(raw_to_rep, raw_reach, node_bits["raw"], n_rep)
        if node_bits["5cm"] is None and rep_to_5 is not None and reach["rep"] is not None \
                and node_bits["rep"] is not None and n5 is not None:
            node_bits["5cm"] = _derive_bits(rep_to_5, reach["rep"], node_bits["rep"], n5)
        if node_bits["10cm"] is None and to10 is not None and reach["5cm"] is not None \
                and node_bits["5cm"] is not None and n10 is not None:
            node_bits["10cm"] = _derive_bits(to10, reach["5cm"], node_bits["5cm"], n10)
        if node_bits["20cm"] is None and to20 is not None and reach["10cm"] is not None \
                and node_bits["10cm"] is not None and n20 is not None:
            node_bits["20cm"] = _derive_bits(to20, reach["10cm"], node_bits["10cm"], n20)

        level_specs = {
            5: {"child": "rep", "child_labels": labels.get("rep_labels"), "map": rep_to_5,
                "parent_size": n5, "child_reach": reach["rep"], "child_bits": node_bits["rep"]},
            10: {"child": "5cm", "child_labels": labels.get("labels_5"), "map": to10,
                 "parent_size": n10, "child_reach": reach["5cm"], "child_bits": node_bits["5cm"]},
            20: {"child": "10cm", "child_labels": labels.get("labels_10"), "map": to20,
                 "parent_size": n20, "child_reach": reach["10cm"], "child_bits": node_bits["10cm"]},
        }
        for level in GEOMETRY_LEVELS_CM:
            spec = level_specs[level]
            flags = raw_flags[f"{level}cm"]
            if flags is None:
                mapped_raw = unmapped_raw = None
                unknown_raw = raw_count
                coverage = None
            else:
                mapped_raw = int(flags.sum())
                unmapped_raw = int(raw_count - mapped_raw)
                unknown_raw = 0
                coverage = _ratio(mapped_raw, raw_count)
            stats = _cell_stats(spec["map"], spec["child_labels"], spec["child_bits"],
                                spec["child_reach"], spec["parent_size"])
            row = {
                "table": "geometry", "version": self.table_version,
                "frame_id": frame_id, "scene": scene,
                "level_cm": level, "voxel_size_m": level / 100.0,
                "chain_source": chain_source, "is_real_chain": chain_source == "real",
                "raw_count": raw_count,
                "mapped_raw_count": mapped_raw, "unmapped_raw_count": unmapped_raw,
                "mapping_unknown_raw_count": unknown_raw, "mapping_coverage": coverage,
                "child_level": GEOMETRY_CHILD_LEVEL[level],
                "child_node_count": node_counts[spec["child"]],
            }
            if stats is None:
                row.update({name: None for name in _GEOMETRY_COUNT_FIELDS if name not in row})
                row.update({name: None for name in _GEOMETRY_RATIO_FIELDS if name not in row})
                row["frame_provenance_known"] = False
            else:
                row.update({name: stats[name] for name in _GEOMETRY_COUNT_FIELDS if name in stats})
                row.update({name: stats[name] for name in _GEOMETRY_RATIO_FIELDS if name in stats})
                row["frame_provenance_known"] = stats["frame_provenance_known"]
            self._rows.append(row)
        self._seen.add(seen_key)
        self._frames[frame_id] = {"scene": scene, "chain_source": chain_source}
        return self.rows(frame_id=frame_id)

    def _blank_row(self, frame_id, scene, level, raw_count, chain_source, child_node_count):
        row = {
            "table": "geometry", "version": self.table_version,
            "frame_id": frame_id, "scene": scene,
            "level_cm": level, "voxel_size_m": level / 100.0,
            "chain_source": chain_source, "is_real_chain": False,
            "raw_count": raw_count,
            "mapped_raw_count": None, "unmapped_raw_count": None,
            "mapping_unknown_raw_count": raw_count, "mapping_coverage": None,
            "child_level": GEOMETRY_CHILD_LEVEL[level],
            "child_node_count": child_node_count,
        }
        row.update({name: None for name in _GEOMETRY_COUNT_FIELDS if name not in row})
        row.update({name: None for name in _GEOMETRY_RATIO_FIELDS if name not in row})
        row["frame_provenance_known"] = False
        return row

    # ------------------------------------------------------------ 读取
    def rows(self, *, real_only=False, chain_source=None, level_cm=None, frame_id=None):
        """层级行；默认含全部来源（每行带 chain_source/is_real_chain），可筛 real_only。"""
        if chain_source is not None and chain_source not in CHAIN_SOURCES:
            raise ValueError(f"未知 chain_source：{chain_source}")
        result = []
        for row in self._rows:
            if real_only and not row["is_real_chain"]:
                continue
            if chain_source is not None and row["chain_source"] != chain_source:
                continue
            if level_cm is not None and row["level_cm"] != int(level_cm):
                continue
            if frame_id is not None and row["frame_id"] != str(frame_id):
                continue
            result.append(dict(row))
        return result

    def edge_rows(self, *, real_only=False, chain_source=None, frame_id=None):
        if chain_source is not None and chain_source not in CHAIN_SOURCES:
            raise ValueError(f"未知 chain_source：{chain_source}")
        result = []
        for row in self._edge_rows:
            if real_only and not row["is_real_chain"]:
                continue
            if chain_source is not None and row["chain_source"] != chain_source:
                continue
            if frame_id is not None and row["frame_id"] != str(frame_id):
                continue
            result.append(dict(row))
        return result

    def aggregate(self, chain_source="real"):
        """按层合并指定链来源的行；默认只合并真实链，proxy/unknown 永不混入。"""
        if chain_source not in CHAIN_SOURCES:
            raise ValueError(f"chain_source 只能取 {CHAIN_SOURCES}")
        selected = [row for row in self._rows if row["chain_source"] == chain_source]
        result = {}
        for level in GEOMETRY_LEVELS_CM:
            rows = [row for row in selected if row["level_cm"] == level]
            if not rows:
                continue
            entry = {"level_cm": level, "voxel_size_m": level / 100.0,
                     "chain_source": chain_source, "is_real_chain": chain_source == "real",
                     "frames": len(rows)}
            for name in _GEOMETRY_COUNT_FIELDS:
                values = [row[name] for row in rows]
                if any(value is None for value in values):
                    entry[name] = None
                else:
                    entry[name] = int(sum(values))
            entry["frames_with_complete_chain"] = int(sum(
                1 for row in rows if row["mapping_coverage"] is not None and row["cell_count"] is not None))
            entry["mapping_coverage"] = _ratio(entry["mapped_raw_count"], entry["raw_count"])
            entry["mean_children_per_cell"] = _ratio(entry["child_count"], entry["cell_count"])
            for prefix, denominator in (("single_child", "cell_count"), ("multi_child", "cell_count"),
                                        ("label_support", "cell_count"), ("same_class", "cell_count"),
                                        ("mixed", "cell_count"), ("ambiguous_label", "cell_count")):
                numerator = entry[f"{prefix}_count"] if prefix != "label_support" else entry["label_support_cells"]
                entry[f"{prefix}_ratio"] = _ratio(numerator, entry[denominator])
            for prefix in ("cross_frame", "same_frame", "mix_frame_unknown"):
                entry[f"{prefix}_ratio"] = _ratio(entry[f"{prefix}_count"], entry["multi_child_count"])
            result[level] = entry
        return result

    def write_csv(self, path):
        _write_csv(path, self.rows())

    def write_edge_csv(self, path):
        _write_csv(path, self.edge_rows())


# ====================================================================== 表③：投影块混类与深度
def depth_map_min_positive(uv, z, image_hw=(IMAGE_H, IMAGE_W), window=DEPTH_WINDOW):
    """同帧同相机、全部可投影原始回波（含无标签）的 zmin 图。

    ``uv``: [N,2] 像素坐标；``z``: [N] 正深度（米）。有限正 z 落到 ``floor(u),floor(v)``
    取同像素最小，再做裁边 ``window×window`` 最小；无支持的像素为 ``+inf``。
    """
    height, width = int(image_hw[0]), int(image_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_hw 非法：{image_hw}")
    window = int(window)
    if window < 1 or window % 2 == 0:
        raise ValueError(f"depth_window 必须为正奇数，实际 {window}")
    uv = np.asarray(uv, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError(f"uv 必须是 [N,2]，实际 shape={uv.shape}")
    if len(uv) != len(z):
        raise ValueError(f"uv 行数 {len(uv)} 与 z 长度 {len(z)} 不一致")
    depth = np.full((height, width), np.inf, dtype=np.float64)
    if len(z):
        finite_uv = np.isfinite(uv).all(axis=1)
        inside = finite_uv & (uv[:, 0] >= 0) & (uv[:, 0] < width) \
            & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        positive = np.isfinite(z) & (z > 0)
        use = inside & positive
        if use.any():
            ui = np.floor(uv[use, 0]).astype(np.int64)
            vi = np.floor(uv[use, 1]).astype(np.int64)
            np.minimum.at(depth, (vi, ui), z[use])
    half = window // 2
    if half:
        padded = np.pad(depth, half, mode="constant", constant_values=np.inf)
        result = np.full_like(depth, np.inf)
        for dr in range(window):
            for dc in range(window):
                result = np.minimum(result, padded[dr:dr + height, dc:dc + width])
        depth = result
    return depth


def depth_gap_tau(z, zmin, intercept=TAU_INTERCEPT_M, slope=TAU_SLOPE):
    """``gap=max(0,z-zmin)``、``tau=intercept+slope*z``（米）。

    ``zmin`` 无支持（非有限）时 gap 为 ``NaN``（未知，不能当作 0 或超阈值）；调用方应
    先按深度有效性区分 unknown。
    """
    z = np.asarray(z, dtype=np.float64)
    zmin = np.asarray(zmin, dtype=np.float64)
    z, zmin = np.broadcast_arrays(z, zmin)
    gap = np.where(np.isfinite(zmin), np.maximum(0.0, z - zmin), np.nan)
    tau = intercept + slope * z
    return gap, tau


def _nearest_different_class(uv, z, labels, row_ids, radius, block_ids=None):
    """同帧同相机内最近异类（像素欧氏距离 ≤ radius，可限同块）；等距取最小原始行号。

    返回 ``(邻居下标, 距离, 绝对深度差)``；无邻居处下标 -1、距离与深度差为 inf。
    只应在已知标签且深度有效的点集上调用。
    """
    count = len(labels)
    best_index = np.full(count, -1, dtype=np.int64)
    best_distance = np.full(count, np.inf, dtype=np.float64)
    best_dz = np.full(count, np.inf, dtype=np.float64)
    radius = float(radius)
    if count == 0 or radius <= 0:
        return best_index, best_distance, best_dz
    bu = np.floor(uv[:, 0] / radius).astype(np.int64)
    bv = np.floor(uv[:, 1] / radius).astype(np.int64)
    nbv = int(bv.max()) + 1
    keys = bu * nbv + bv
    order = np.argsort(keys, kind="stable")
    # 按排序后的键做 unique：starts 才是 order 中的连续切片起点（不是原数组下标）
    unique_keys, starts = np.unique(keys[order], return_index=True)
    ends = np.r_[starts[1:], count]
    buckets = {int(key): order[start:end] for key, start, end in zip(unique_keys, starts, ends)}
    tolerance = 1e-9
    big = np.iinfo(np.int64).max
    for key, targets in buckets.items():
        base_u, base_v = divmod(int(key), nbv)
        parts = []
        for du in (-1, 0, 1):
            col_bucket = base_u + du
            if col_bucket < 0:
                continue
            for dv in (-1, 0, 1):
                row_bucket = base_v + dv
                if row_bucket < 0 or row_bucket >= nbv:
                    continue  # 不跨 v 行回绕到别的桶
                candidate = buckets.get(col_bucket * nbv + row_bucket)
                if candidate is not None:
                    parts.append(candidate)
        if not parts:
            continue
        candidates = np.concatenate(parts) if len(parts) > 1 else parts[0]
        delta = uv[targets][:, None, :] - uv[candidates][None, :, :]
        distance = np.sqrt((delta ** 2).sum(axis=2))
        mask = (labels[targets][:, None] != labels[candidates][None, :]) \
            & (distance <= radius + tolerance)
        if block_ids is not None:
            mask &= block_ids[targets][:, None] == block_ids[candidates][None, :]
        masked_distance = np.where(mask, distance, np.inf)
        nearest = masked_distance.min(axis=1)
        has = np.isfinite(nearest)
        if not has.any():
            continue
        tie = mask & (masked_distance <= nearest[:, None] + tolerance)
        candidate_rows = np.where(tie, row_ids[candidates][None, :], big)
        best_local = candidate_rows.argmin(axis=1)
        hit_targets = targets[has]
        hit_candidates = candidates[best_local[has]]
        best_index[hit_targets] = hit_candidates
        best_distance[hit_targets] = nearest[has]
        best_dz[hit_targets] = np.abs(z[hit_targets] - z[hit_candidates])
    return best_index, best_distance, best_dz


class ImageProjectionTable:
    """表③：帧×相机 的 14×14 块混类与近/跳变/未知深度风险桶。只存计数与少量样例行号。"""

    table_version = PROJECTION_TABLE_VERSION

    def __init__(self):
        self._camera_rows: list[dict] = []
        self._block_rows: list[dict] = []
        self._seen: set[tuple[str, str]] = set()
        self._meta: dict[tuple[str, str], dict] = {}

    def add_frame(self, frame_id, camera, uv, z, labels, *, row_ids=None,
                  image_hw=(IMAGE_H, IMAGE_W), patch=PATCH_SIZE, depth_window=DEPTH_WINDOW,
                  pair_radius_px=PAIR_RADIUS_PX, near_m=NEAR_DEPTH_M, jump_m=JUMP_DEPTH_M,
                  tau_intercept=TAU_INTERCEPT_M, tau_slope=TAU_SLOPE, max_examples=8):
        """累计一帧一个相机（uv/z/labels 覆盖该相机下全部原始回波，含无标签点）。"""
        frame_id, camera = str(frame_id), str(camera)
        if not frame_id:
            raise ValueError("frame_id 必须非空")
        if camera not in CAMERA_NAMES:
            raise ValueError(f"未知相机 {camera!r}（只允许 {CAMERA_NAMES}）")
        if (frame_id, camera) in self._seen:
            raise ValueError(f"同一帧同一相机被重复计入：{(frame_id, camera)}")
        height, width = int(image_hw[0]), int(image_hw[1])
        patch = int(patch)
        if height <= 0 or width <= 0 or patch <= 0 or height % patch or width % patch:
            raise ValueError(f"image_hw={image_hw} 必须能被 patch={patch} 整除")
        depth_window = int(depth_window)
        if depth_window < 1 or depth_window % 2 == 0:
            raise ValueError(f"depth_window 必须为正奇数，实际 {depth_window}")
        near_m, jump_m, radius = float(near_m), float(jump_m), float(pair_radius_px)
        if not (0 < near_m < jump_m):
            raise ValueError(f"需要 0 < near_m < jump_m，实际 {near_m}/{jump_m}")
        if radius <= 0:
            raise ValueError(f"pair_radius_px 必须为正，实际 {radius}")
        max_examples = int(max_examples)
        if max_examples < 0:
            raise ValueError("max_examples 不能为负")
        labels = check_labels(labels, name="labels").reshape(-1)
        count = len(labels)
        uv = np.asarray(uv, dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError(f"uv 必须是 [N,2]，实际 shape={uv.shape}")
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if len(uv) != count or len(z) != count:
            raise ValueError(f"uv/z/labels 行数不一致：{len(uv)}/{len(z)}/{count}")
        if row_ids is None:
            row_ids = np.arange(count, dtype=np.int64)
        else:
            row_ids = _int_array(row_ids, "row_ids").reshape(-1)
            if len(row_ids) != count:
                raise ValueError(f"row_ids 长度 {len(row_ids)} 与点数 {count} 不一致")
            if len(np.unique(row_ids)) != count:
                raise ValueError("row_ids 必须是互不相同的原始行号")
        grid_h, grid_w = height // patch, width // patch
        grid_size = grid_h * grid_w

        # ---- 深度图与 gap/tau（全部原始回波含无标签）
        in_image = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < width) \
            & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        positive_z = np.isfinite(z) & (z > 0)
        valid_depth = in_image & positive_z
        zmin_map = depth_map_min_positive(uv, z, (height, width), depth_window)
        known = (labels >= 0) & (labels < CLASSES)
        labelled = int(known.sum())
        known_valid = known & valid_depth
        known_valid_count = int(known_valid.sum())
        unknown_depth_count = labelled - known_valid_count
        if known_valid_count:
            ui = np.floor(uv[:, 0]).astype(np.int64)
            vi = np.floor(uv[:, 1]).astype(np.int64)
            block_row = vi // patch
            block_col = ui // patch
            block_index = block_row * grid_w + block_col
        else:
            ui = vi = np.zeros(0, dtype=np.int64)
            block_row = block_col = block_index = np.zeros(0, dtype=np.int64)
        # 全部有效深度回波的 gap/tau
        if valid_depth.any():
            zmin_all = zmin_map[vi[valid_depth], ui[valid_depth]]
            gap_all, tau_all = depth_gap_tau(z[valid_depth], zmin_all, tau_intercept, tau_slope)
            echo_over_tau = int((gap_all > tau_all).sum())
        else:
            echo_over_tau = 0
        # 已知标签且深度有效点的 gap/tau
        if known_valid_count:
            zmin_known = zmin_map[vi[known_valid], ui[known_valid]]
            gap_known, tau_known = depth_gap_tau(z[known_valid], zmin_known, tau_intercept, tau_slope)
            gap_over = gap_known > tau_known
        else:
            gap_over = np.zeros(0, dtype=bool)

        # ---- 块统计（已知标签且深度有效点决定块支持与混类；全部有效回波计入回波数）
        echo_counts = np.bincount(block_index[valid_depth], minlength=grid_size).astype(np.int64) \
            if valid_depth.any() else np.zeros(grid_size, dtype=np.int64)
        ignored = (~known) & valid_depth
        ignored_counts = np.bincount(block_index[ignored], minlength=grid_size).astype(np.int64) \
            if ignored.any() else np.zeros(grid_size, dtype=np.int64)
        support_counts = np.bincount(block_index[known_valid], minlength=grid_size).astype(np.int64) \
            if known_valid_count else np.zeros(grid_size, dtype=np.int64)
        class_masks = np.zeros(grid_size, dtype=np.int64)
        if known_valid_count:
            kv_labels = labels[known_valid]
            np.bitwise_or.at(class_masks, block_index[known_valid],
                             np.left_shift(np.int64(1), kv_labels))
        distinct = _POPCOUNT16[np.clip(class_masks, 0, (1 << 16) - 1)]
        mixed_blocks = (distinct >= 2) & (support_counts > 0)
        block_entries = []
        for block in np.flatnonzero(support_counts > 0):
            block_entries.append({
                "table": "projection_block", "version": self.table_version,
                "frame_id": frame_id, "camera": camera,
                "block_row": int(block // grid_w), "block_col": int(block % grid_w),
                "block_index": int(block), "patch": patch,
                "labelled_count": int(support_counts[block]),
                "known_class_count": int(distinct[block]),
                "mixed": bool(distinct[block] >= 2),
                "raw_echo_count": int(echo_counts[block]),
                "ignored_label_echo_count": int(ignored_counts[block]),
            })

        # ---- 风险桶（仅已知标签且深度有效的点；块内半径邻居）
        if known_valid_count:
            kv_uv = uv[known_valid]
            kv_z = z[known_valid]
            kv_labels = labels[known_valid]
            kv_rows = row_ids[known_valid]
            kv_block = block_index[known_valid]
            neighbour, _distance, dz = _nearest_different_class(
                kv_uv, kv_z, kv_labels, kv_rows, radius, block_ids=kv_block)
            in_mixed = distinct[kv_block] >= 2
            has_neighbour = neighbour >= 0
            near = in_mixed & has_neighbour & (dz <= near_m)
            jump = in_mixed & has_neighbour & (dz >= jump_m)
            mid = in_mixed & has_neighbour & (dz > near_m) & (dz < jump_m)
            no_neighbour = in_mixed & ~has_neighbour
            not_mixed = ~in_mixed
        else:
            kv_rows = np.zeros(0, dtype=np.int64)
            near = jump = mid = no_neighbour = not_mixed = np.zeros(0, dtype=bool)
        unknown_label_rows = row_ids[known & ~valid_depth]

        def examples(mask):
            if not known_valid_count or not mask.any():
                return []
            return [int(value) for value in np.sort(kv_rows[mask])[:max_examples]]

        camera_row = {
            "table": "projection", "version": self.table_version,
            "frame_id": frame_id, "camera": camera,
            "image_h": height, "image_w": width, "patch": patch,
            "grid_h": grid_h, "grid_w": grid_w,
            "depth_window": depth_window, "pair_radius_px": radius,
            "near_m": near_m, "jump_m": jump_m,
            "tau_intercept_m": float(tau_intercept), "tau_slope": float(tau_slope),
            "near_is_proxy": True, "depth_policy": "diagnostic_only",
            "n_raw": int(count),
            "n_labelled": int(labelled),
            "n_label_unknown": int(count - labelled),
            "n_in_image": int(in_image.sum()),
            "n_uv_outside_or_invalid": int(count - int(in_image.sum())),
            "n_depth_nonpositive_or_nonfinite": int((~positive_z).sum()),
            "n_valid_depth_echoes": int(valid_depth.sum()),
            "n_labelled_valid_depth": int(known_valid_count),
            "n_unknown_depth": int(unknown_depth_count),
            "n_near_depth": int(near.sum()),
            "n_jump_depth": int(jump.sum()),
            "n_mid_depth": int(mid.sum()),
            "n_no_neighbour": int(no_neighbour.sum()),
            "n_not_mixed": int(not_mixed.sum()),
            "n_mixed_block_labelled": int((near | jump | mid | no_neighbour).sum()),
            "n_mixed_blocks": int(mixed_blocks.sum()),
            "n_nonempty_blocks": int((support_counts > 0).sum()),
            "n_gap_known": int(known_valid_count),
            "n_gap_over_tau": int(gap_over.sum()) if known_valid_count else 0,
            "n_gap_within_tau": int((~gap_over).sum()) if known_valid_count else 0,
            "n_gap_unknown": int(unknown_depth_count),
            "n_echo_gap_known": int(valid_depth.sum()),
            "n_echo_gap_over_tau": int(echo_over_tau),
            "examples": {
                "near_depth": examples(near),
                "jump_depth": examples(jump),
                "mid_depth": examples(mid),
                "no_neighbour": examples(no_neighbour),
                "not_mixed": [int(value) for value in np.sort(kv_rows[not_mixed])[:max_examples]]
                if known_valid_count else [],
                "unknown_depth": [int(value) for value in np.sort(unknown_label_rows)[:max_examples]],
                "gap_over_tau": [int(value) for value in np.sort(kv_rows[gap_over])[:max_examples]]
                if known_valid_count else [],
            },
        }
        self._camera_rows.append(camera_row)
        self._block_rows.extend(block_entries)
        self._seen.add((frame_id, camera))
        self._meta[(frame_id, camera)] = {"blocks": len(block_entries)}
        return camera_row, block_entries

    # ------------------------------------------------------------ 读取
    def camera_rows(self, *, frame_id=None, camera=None):
        result = []
        for row in self._camera_rows:
            if frame_id is not None and row["frame_id"] != str(frame_id):
                continue
            if camera is not None and row["camera"] != str(camera):
                continue
            result.append(dict(row))
        return result

    def block_rows(self, *, frame_id=None, camera=None):
        result = []
        for row in self._block_rows:
            if frame_id is not None and row["frame_id"] != str(frame_id):
                continue
            if camera is not None and row["camera"] != str(camera):
                continue
            result.append(dict(row))
        return result

    def row(self, frame_id, camera):
        for row in self._camera_rows:
            if row["frame_id"] == str(frame_id) and row["camera"] == str(camera):
                return dict(row)
        raise KeyError(f"表中没有该帧相机：{(frame_id, camera)}")

    def write_csv(self, path):
        rows = []
        for row in self.camera_rows():
            copied = dict(row)
            copied["examples"] = json.dumps(copied["examples"], ensure_ascii=False, sort_keys=True)
            rows.append(copied)
        _write_csv(path, rows)

    def write_block_csv(self, path):
        _write_csv(path, self.block_rows())
