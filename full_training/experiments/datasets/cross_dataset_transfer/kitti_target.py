"""SemanticKITTI 序列 08：原始点/标签/强度读取、原生 19 类与共同 9 类真值、逐帧对齐核对。

只读取原始扫描与标签，不读图（源模型是纯点）。`image_2` 与 `calib.txt` 只用来逐帧核对
对齐与尺寸，不进入前向。

强度量纲（§9 明确要求逐库核实）：

- SemanticKITTI 原生 ``.bin`` 第 4 列是**已归一的 float 反射率**（[0,1]，原始分布），
  直接作源域强度通道，**不再除 255**。读取时断言实测范围，超出就报错而不是猜。
- 证据：``pointcloud_lab/semantic_kitti.py`` 的 ``read_frame`` 直接取 ``points[:, 3:4]``；
  ``docs/research/autonomous_baseline_202612/08_ditr_audit_and_existing_expts.md`` 记
  SemanticKITTI 用 ``[x, y, z, intensity]``（[0,1] 原始分布）。

原生 19 类的运动点合并（§9「原生 19 类按官方学习标签映射合并运动类」）直接用
``pointcloud_lab.semantic_kitti.LEARNING_MAP``：raw 252→car、253→bicyclist、254→person、
255→motorcyclist，另有 13/16/60/256/257/258/259 的别名。
"""
from pathlib import Path

import numpy as np
from PIL import Image

import metrics
from pointcloud_lab import semantic_kitti as sk
from pointcloud_lab.sensor_profile import SEMANTICKITTI

NAME = "semantickitti"
DATASET = "SemanticKITTI"
SPLIT = "val"
SEQUENCE = "08"
ROOT_KEY = "semantickitti_root"
EXPECTED_FRAMES = sk.SPLIT_FRAMES["val"]
NATIVE = tuple(sk.CLASSES)
REQUIRED_GROUPS = ()          # 本库没有天气分组
GROUP_LABEL = None
SMALL_GROUP = None

INTENSITY = {
    "column": 3,
    "divisor": 1.0,
    "expected_range": (0.0, 1.0),
    "rule": "SemanticKITTI 原生反射率已在 [0,1]，直接使用，不再除 255",
    "sources": (
        "pointcloud_lab/semantic_kitti.py:166（strength = points[:, 3:4]）",
        "docs/research/autonomous_baseline_202612/08_ditr_audit_and_existing_expts.md:50",
        "docs/research/sensor_heterogeneity_202611/05_DITR多数据集实现与局限分析.md:155",
    ),
}

# 官方 learning map 把运动点并入标准类（§9「合并运动类」）。
MOVING = {252: "car", 253: "bicyclist", 254: "person", 255: "motorcyclist"}


def check_contract():
    """类空间与读取格式的自检：任一不成立，后面所有数字都不成立。"""
    if NATIVE != metrics.NATIVE19:
        raise ValueError(f"SemanticKITTI 类顺序与 metrics.NATIVE19 不一致：{NATIVE}")
    if set(sk.SPLITS[SPLIT]) != {int(SEQUENCE)}:
        raise ValueError(f"SemanticKITTI 验证划分应为序列 {SEQUENCE}，实际 {sk.SPLITS[SPLIT]}")
    if (SEMANTICKITTI.point_columns, SEMANTICKITTI.front) != (4, "image_2"):
        raise ValueError(f"SemanticKITTI 传感器配置不符：{SEMANTICKITTI}")
    if {value for value in sk.LEARNING_MAP.values() if value >= 0} != set(range(len(NATIVE))):
        raise ValueError("官方 learning map 没有覆盖全部 19 个原生类")
    for raw in (252, 253, 254, 255):
        if sk.LEARNING_MAP.get(raw) != sk.CLASSES.index(MOVING[raw]):
            raise ValueError(f"运动点 raw {raw} 没有并入 {MOVING[raw]}")


check_contract()


def native_to_common(native):
    """原生 19 类真值 → 共同九类真值；不在共同类的点记 -1（不计九类分）。"""
    native = np.asarray(native, dtype=np.int64)
    return np.where(native >= 0, metrics.NATIVE_TO_COMMON[np.maximum(native, 0)], -1)


def _times(sequence, color_root):
    source = sequence / "times.txt"
    if color_root is not None and not source.is_file():
        source = color_root / sequence.name / "times.txt"
    return sk.sequence_times(source)


def check_intensity(values, name):
    """断言本库强度确实落在已归一的 [0,1]；超出就报错，不就地缩放。"""
    values = np.asarray(values)
    low, high = float(values.min()), float(values.max())
    expected_low, expected_high = INTENSITY["expected_range"]
    if not (low >= expected_low and high <= expected_high):
        raise ValueError(
            f"{name}: 强度实测范围 [{low:.6g}, {high:.6g}] 超出 SemanticKITTI 已归一的 "
            f"[{expected_low}, {expected_high}]。本库强度不得再除 255；若确为 0–255 原始值，"
            "先核实数据版本再改 INTENSITY 规则，不要就地缩放")
    return low, high


class Reader:
    """按官方顺序遍历 08 的全部帧，逐帧读原始点、标签、强度并核对 image_2 / 标定 / 时间表。"""

    def __init__(self, paths, limit=None):
        self.root = sk.sequences(paths["semantickitti_root"])
        color = paths.get("semantickitti_color_root")
        self.color_root = sk.sequences(color) if color else None
        frames = sk.scans(paths["semantickitti_root"], SPLIT)
        if limit is None:
            self._validate(frames)
        elif limit < 1:
            raise ValueError("limit 必须为正")
        self.limit = limit
        self.frames = frames[:limit] if limit is not None else frames
        self._cache_key, self._cache = None, None
        self.checks = {"frames": 0, "aligned": 0, "image_sizes": set(),
                       "ignored_points": 0, "raw_points": 0,
                       "intensity_min": float("inf"), "intensity_max": float("-inf")}

    # 官方完整划分的硬校验：帧数、帧号连续、时间表长度三者必须同时成立。
    def _validate(self, frames):
        if len(frames) != EXPECTED_FRAMES:
            raise ValueError(f"序列 {SEQUENCE} 扫描数 {len(frames)} 与官方 {EXPECTED_FRAMES} 不一致")
        stems = [frame.lidar.stem for frame in frames]
        if stems != [f"{index:06d}" for index in range(EXPECTED_FRAMES)]:
            raise ValueError("序列 08 扫描帧号不是连续的 000000..004070")
        times = _times(frames[0].lidar.parents[1], self.color_root)
        if len(times) != EXPECTED_FRAMES:
            raise ValueError(f"times.txt 有 {len(times)} 个时间，官方 {EXPECTED_FRAMES}")

    def handles(self):
        return self.frames

    def group(self, scan):
        return None

    def read(self, scan):
        if self._cache_key == str(scan.lidar):
            return self._cache
        points = SEMANTICKITTI.read_points(scan.lidar)
        native = sk.labels(scan, len(points))
        low, high = check_intensity(points[:, 3], scan.name)
        sequence = scan.lidar.parents[1]
        sk.calibration(sequence / "calib.txt")
        image = scan.image(self.color_root)
        if not image.is_file():
            raise FileNotFoundError(f"{scan.name}: 缺少 image_2 {image}（需要 color_root 时显式给出）")
        with Image.open(image) as handle:
            height, width = handle.size[::-1]
        frame = {
            "name": scan.name,
            "coord": np.ascontiguousarray(points[:, :3], dtype=np.float32),
            "strength": np.ascontiguousarray(points[:, 3:4], dtype=np.float32),
            "native": native.astype(np.int64),
            "common": native_to_common(native),
            "image_hw": (int(height), int(width)),
            "weather": None,
        }
        self.checks["frames"] += 1
        self.checks["aligned"] += 1
        self.checks["image_sizes"].add(frame["image_hw"])
        self.checks["raw_points"] += int(len(points))
        self.checks["ignored_points"] += int((frame["native"] < 0).sum())
        self.checks["intensity_min"] = min(self.checks["intensity_min"], low)
        self.checks["intensity_max"] = max(self.checks["intensity_max"], high)
        self._cache_key, self._cache = str(scan.lidar), frame
        return frame

    def provenance(self):
        return {
            "dataset": DATASET,
            "split": SPLIT,
            "sequence": SEQUENCE,
            "expected_frames": EXPECTED_FRAMES,
            "frames": int(self.checks["frames"]),
            "subset": self.limit is not None,
            "native_classes": len(NATIVE),
            "native_class_names": list(NATIVE),
            "common9_classes": list(metrics.COMMON9),
            "native_label_mapping": "官方 learning map（pointcloud_lab.semantic_kitti.LEARNING_MAP）",
            "moving_class_merge": {str(raw): name for raw, name in MOVING.items()},
            "image_2_alignment": {
                "frames_checked": int(self.checks["aligned"]),
                "image_hw": sorted(self.checks["image_sizes"]),
                "calibration": "逐帧解析 calib.txt 的 P2 与 Tr",
                "note": "纯点前向不使用图像；此处只证明 image_2 / 激光 / 标定逐帧齐备",
            },
            "intensity": {
                **{"column": INTENSITY["column"], "divisor": INTENSITY["divisor"],
                   "rule": INTENSITY["rule"], "sources": list(INTENSITY["sources"])},
                "observed_min": None if self.checks["frames"] == 0
                else float(self.checks["intensity_min"]),
                "observed_max": None if self.checks["frames"] == 0
                else float(self.checks["intensity_max"]),
            },
            "raw_points": int(self.checks["raw_points"]),
            "ignored_label_points": int(self.checks["ignored_points"]),
        }
