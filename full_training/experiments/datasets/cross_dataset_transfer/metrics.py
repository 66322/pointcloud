"""共同九类与各库原生类两套计分（docs/EXPERIMENT_PROPOSALS.md §9、§10.1、§10.3）。

口径（与 §9「共同类」逐条对应）：

1. 模型**先在源库全部 16 类上预测**，不把输出收窄到九类；随后按表映射到目标类。
2. 目标类集合外的预测记 ``OTHER``（集合外），在九类表里对该真值类计一次漏检（FN），
   不额外增加别的类的 FP。九类表只在共同类真值点上计分。
3. 原生表在每个库自己的原生有效标签点上计分；源模型到不了的原生类（``reachable=False``）
   支持数 > 0 时 IoU 必然为 0，逐类表里标出来，不当作普通错误。
4. 距离分层用**传感器原始坐标**的欧氏距离：[0,20)、[20,40)、[40,∞) m（§10.3「固定分母」）。
5. 保留点比例给出原始点、原生有效标签点、共同九类真值点三个分母。

不做配置继承、不做区间估计（场景 bootstrap 不在本文件范围）。
"""
import numpy as np

from pointcloud_lab.metrics import CLASS_NAMES as _NUSCENES16

# 源库（nuScenes-lidarseg）16 类，顺序即 DITR 训练 ID，取自 pointcloud_lab.metrics.CLASS_NAMES。
SOURCE16 = tuple(_NUSCENES16)
if len(SOURCE16) != 16 or SOURCE16[3] != "car" or SOURCE16[10] != "driveable_surface":
    raise ValueError(f"源库 16 类顺序与 §9 的 nuScenes 训练 ID 不符：{SOURCE16}")

# 共同九类：§9 给定 nuScenes 训练 ID 3/1/5/9/6/10/12/15/13（顺序即下表）。
COMMON9 = ("car", "bicycle", "motorcycle", "truck", "person", "road", "sidewalk",
           "vegetation", "terrain")
COMMON9_NUSCENES_TRAIN_ID = (3, 1, 5, 9, 6, 10, 12, 15, 13)

# SemanticKITTI 与 SemanticSTF 共用的原生 19 类（两库类名同序）。
NATIVE19 = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
            "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
            "vegetation", "trunk", "terrain", "pole", "traffic-sign")

# 集合外预测的占位号。真值用 -1 表示不计分点，预测不允许用 -1。
OTHER = -2

STRATA = (("range_0_20m", 0.0, 20.0), ("range_20_40m", 20.0, 40.0), ("range_ge40m", 40.0, None))

# 源 16 类 → 目标原生 19 类。按类名做语义对应，**不是**官方跨库映射；未列出的源类记 OTHER。
SOURCE_TO_NATIVE_NAME = {
    "car": "car", "bicycle": "bicycle", "motorcycle": "motorcycle", "truck": "truck",
    "pedestrian": "person", "driveable_surface": "road", "sidewalk": "sidewalk",
    "vegetation": "vegetation", "terrain": "terrain",
    # 以下三条为目标库没有同名类的非卡车车辆：KITTI 体系里都落在 other-vehicle。
    "bus": "other-vehicle", "construction_vehicle": "other-vehicle", "trailer": "other-vehicle",
    # 人造结构 → building。
    "manmade": "building",
    # barrier / traffic_cone / other_flat 在目标库无对应类，保持 OTHER，不硬塞。
}

# 源 16 类 → 共同九类。与 §9 的 nuScenes 训练 ID 一一对应。
SOURCE_TO_COMMON_NAME = {
    "car": "car", "bicycle": "bicycle", "motorcycle": "motorcycle", "truck": "truck",
    "pedestrian": "person", "driveable_surface": "road", "sidewalk": "sidewalk",
    "vegetation": "vegetation", "terrain": "terrain",
}


def _table(target_names, mapping):
    table = np.full(len(SOURCE16), OTHER, dtype=np.int64)
    for source, target in mapping.items():
        table[SOURCE16.index(source)] = target_names.index(target)
    return table


def _reverse_table(native_names):
    table = np.full(len(native_names), -1, dtype=np.int64)
    for index, name in enumerate(native_names):
        if name in COMMON9:
            table[index] = COMMON9.index(name)
    return table


SOURCE_TO_NATIVE = _table(NATIVE19, SOURCE_TO_NATIVE_NAME)
SOURCE_TO_COMMON = _table(COMMON9, SOURCE_TO_COMMON_NAME)
NATIVE_TO_COMMON = _reverse_table(NATIVE19)

_reachable_native = np.zeros(len(NATIVE19), dtype=bool)
_reachable_common = np.zeros(len(COMMON9), dtype=bool)
for _source, _target in enumerate(SOURCE_TO_NATIVE):
    if _target != OTHER:
        _reachable_native[_target] = True
for _source, _target in enumerate(SOURCE_TO_COMMON):
    if _target != OTHER:
        _reachable_common[_target] = True
REACHABLE_NATIVE = _reachable_native
REACHABLE_COMMON = _reachable_common


def _consistency():
    """模块级自检：两张表必须彼此相容，否则后面所有数字都不成立。"""
    if set(COMMON9) - set(NATIVE19):
        raise ValueError("共同九类必须都出现在原生 19 类里")
    if not REACHABLE_COMMON.all():
        missing = [name for name, ok in zip(COMMON9, REACHABLE_COMMON) if not ok]
        raise ValueError(f"共同类没有任何源类映射到它：{missing}")
    for index, source in enumerate(SOURCE16):
        native, common = SOURCE_TO_NATIVE[index], SOURCE_TO_COMMON[index]
        if native == OTHER:
            if common != OTHER:
                raise ValueError(f"{source}: 源类无原生对应却有共同类对应")
            continue
        if NATIVE19[native] not in COMMON9:
            if common != OTHER:
                raise ValueError(f"{source}: 原生目标不在共同类却映射到共同类")
            continue
        if NATIVE_TO_COMMON[native] != common:
            raise ValueError(f"{source}: 原生表与共同类表不一致")
    if len(set(COMMON9_NUSCENES_TRAIN_ID)) != len(COMMON9):
        raise ValueError("共同九类的 nuScenes 训练 ID 有重复")


_consistency()


def map_predictions(predicted, table, classes):
    """源类预测号（0..15）→ 目标类号或 ``OTHER``；越界源类直接报错，不做静默截断。"""
    predicted = _checked(predicted, "源类预测", None, classes)
    return table[predicted]


def _checked(values, name, length, classes):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} 必须是整数类别号，实际 {array.dtype}")
    if length is not None and array.shape != (length,):
        raise ValueError(f"{name} 长度 {array.shape} 与点数 {length} 不一致")
    if array.size and (array.min() < 0 or array.max() >= classes):
        raise ValueError(f"{name} 出现 {int(array.min())}..{int(array.max())}，"
                         f"超出 0..{classes - 1}")
    return array.astype(np.int64, copy=False)


def _checked_labels(values, name, length, classes):
    """真值：-1 表示不计分的点，其余必须落在 0..classes-1。"""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} 必须是整数类别号，实际 {array.dtype}")
    if array.shape != (length,):
        raise ValueError(f"{name} 长度 {array.shape} 与点数 {length} 不一致")
    if array.size and (array.min() < -1 or array.max() >= classes):
        raise ValueError(f"{name} 出现 {int(array.min())}..{int(array.max())}，"
                         f"超出 -1..{classes - 1}")
    return array.astype(np.int64, copy=False)


def _checked_predictions(values, name, length, classes):
    """预测：``OTHER`` 或 0..classes-1；-1 不允许（真值专用）。"""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} 必须是整数类别号，实际 {array.dtype}")
    if array.shape != (length,):
        raise ValueError(f"{name} 长度 {array.shape} 与点数 {length} 不一致")
    invalid = (array != OTHER) & ((array < 0) | (array >= classes))
    if invalid.any():
        values = sorted({int(v) for v in array[invalid]})
        raise ValueError(f"{name} 出现非法预测号 {values[:8]}（允许 {OTHER} 或 0..{classes - 1}）")
    return array.astype(np.int64, copy=False)


def _accumulate(matrix, label, prediction, classes):
    """混淆矩阵：行=真值，列=预测（最后一列是 ``OTHER``）。"""
    keep = label >= 0
    if not keep.any():
        return 0
    columns = np.where(prediction[keep] == OTHER, classes, prediction[keep])
    matrix += np.bincount((classes + 1) * label[keep] + columns,
                          minlength=classes * (classes + 1)).reshape(classes, classes + 1)
    return int(keep.sum())


def _score(matrix, names, reachable, exclude=()):
    """一个混淆矩阵的逐类与汇总分数。``exclude`` 只影响均值，不改任何逐类数字。"""
    matrix = np.asarray(matrix)
    classes = len(names)
    support = matrix.sum(1)
    tp = matrix.diagonal()
    predicted = matrix.sum(0)
    fp = predicted[:classes] - tp
    fn = support - tp
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.zeros(classes, float), where=union > 0)
    accuracy = np.divide(tp, support, out=np.zeros(classes, float), where=support > 0)
    scored = support > 0
    kept = np.asarray([index for index, name in enumerate(names)
                       if scored[index] and name not in exclude], dtype=np.int64)
    per_class = {}
    for index, name in enumerate(names):
        per_class[name] = {
            "iou_pct": float(100 * iou[index]),
            "accuracy_pct": float(100 * accuracy[index]),
            "tp": int(tp[index]), "fp": int(fp[index]), "fn": int(fn[index]),
            "support": int(support[index]), "predicted": int(predicted[index]),
            "reachable_from_source": bool(reachable[index]),
        }
    return {
        "classes": list(names),
        "miou_pct": float(100 * iou[kept].mean()) if kept.size else None,
        "macc_pct": float(100 * accuracy[kept].mean()) if kept.size else None,
        "oa_pct": float(100 * tp.sum() / max(int(support.sum()), 1)),
        "classes_scored": [names[index] for index in kept],
        "n_classes_scored": int(kept.size),
        "excluded_classes": sorted(exclude),
        "labelled_points": int(support.sum()),
        "other_predictions": int(matrix[:, classes].sum()),
        "per_class": per_class,
    }


def _strata(xyz):
    distance = np.linalg.norm(np.asarray(xyz, dtype=np.float64).reshape(-1, 3), axis=1)
    masks = {}
    for name, low, high in STRATA:
        mask = distance >= low
        if high is not None:
            mask &= distance < high
        masks[name] = mask
    return masks


class Tally:
    """逐帧累加的两套整数混淆矩阵、距离分层与点数分母。"""

    def __init__(self):
        self.frames = 0
        self.raw_points = 0
        self.native = np.zeros((len(NATIVE19), len(NATIVE19) + 1), dtype=np.int64)
        self.common = np.zeros((len(COMMON9), len(COMMON9) + 1), dtype=np.int64)
        self.strata = {}

    def add_frame(self, xyz, native_label, native_prediction, common_label, common_prediction):
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"坐标形状非法：{xyz.shape}（需要 N×3）")
        points = len(xyz)
        native_label = _checked_labels(native_label, "原生真值", points, len(NATIVE19))
        common_label = _checked_labels(common_label, "共同类真值", points, len(COMMON9))
        native_prediction = _checked_predictions(native_prediction, "原生预测", points,
                                                len(NATIVE19))
        common_prediction = _checked_predictions(common_prediction, "共同类预测", points,
                                                 len(COMMON9))
        # 共同九类只对共同类真值点计分；原生表只对原生有效标签点计分。
        outside = (native_label >= 0) & (common_label < 0)
        outside &= np.isin(native_label, [NATIVE19.index(name) for name in COMMON9])
        if outside.any():
            raise ValueError("共同类真值与原生真值不一致：有原生共同类点没有被标成共同类")

        self.frames += 1
        self.raw_points += points
        _accumulate(self.native, native_label, native_prediction, len(NATIVE19))
        _accumulate(self.common, common_label, common_prediction, len(COMMON9))

        masks = _strata(xyz)
        masks["all"] = np.ones(points, dtype=bool)
        for name, mask in masks.items():
            entry = self.strata.setdefault(name, {
                "raw_points": 0,
                "native": np.zeros((len(NATIVE19), len(NATIVE19) + 1), dtype=np.int64),
                "common": np.zeros((len(COMMON9), len(COMMON9) + 1), dtype=np.int64),
            })
            entry["raw_points"] += int(mask.sum())
            _accumulate(entry["native"], native_label[mask], native_prediction[mask],
                        len(NATIVE19))
            _accumulate(entry["common"], common_label[mask], common_prediction[mask],
                        len(COMMON9))
        return self

    def result(self):
        native = _score(self.native, NATIVE19, REACHABLE_NATIVE)
        common = _score(self.common, COMMON9, REACHABLE_COMMON)
        strata = {}
        for name in ("all", *(item[0] for item in STRATA)):
            entry = self.strata.get(name)
            if entry is None:
                continue
            strata[name] = {
                "raw_points": int(entry["raw_points"]),
                "native": _score(entry["native"], NATIVE19, REACHABLE_NATIVE),
                "common9": _score(entry["common"], COMMON9, REACHABLE_COMMON),
            }
        labelled = int(self.native.sum())
        common_points = int(self.common.sum())
        reachable_native = [name for name, ok in zip(NATIVE19, REACHABLE_NATIVE) if ok]
        unreachable_with_support = [name for name, ok in zip(NATIVE19, REACHABLE_NATIVE)
                                    if not ok and native["per_class"][name]["support"] > 0]
        return {
            "frames": int(self.frames),
            "raw_points": int(self.raw_points),
            "retention": {
                "raw_points": int(self.raw_points),
                "native_label_points": labelled,
                "native_retained_pct": float(100 * labelled / max(self.raw_points, 1)),
                "common9_label_points": common_points,
                "common9_retained_of_raw_pct": float(100 * common_points / max(self.raw_points, 1)),
                "common9_retained_of_native_pct": float(
                    100 * common_points / max(labelled, 1)),
            },
            "native": native,
            # 源类空间缺类的原生类不进均值时的读数（与上面含缺类的原生表分开列，不相减）。
            "native_reachable_only": _score(
                self.native, NATIVE19, REACHABLE_NATIVE,
                exclude=tuple(name for name, ok in zip(NATIVE19, REACHABLE_NATIVE) if not ok)),
            "common9": common,
            "common9_without_road": _score(self.common, COMMON9, REACHABLE_COMMON,
                                           exclude=("road",)),
            "strata": strata,
            "native_reachable_classes": reachable_native,
            "native_unreachable_classes": [name for name, ok in zip(NATIVE19, REACHABLE_NATIVE)
                                           if not ok],
            "native_unreachable_with_support": unreachable_with_support,
        }
