"""SemanticSTF 验证集：读取原始点/标签/强度、共同九类、天气分组与逐帧核对。

沿用已核实的**校正左相机**标定（``pointcloud_lab.semanticstf.calibration``）与共同九类定义：
nuScenes 训练 ID 3/1/5/9/6/10/12/15/13 ↔ STF 原始 ID 1/2/3/4/6/9/11/15/17。
源模型是纯点，前向不读图；标定只在初始化时解析一次，用来证明这份名单仍是已核实的相机与尺寸。

强度量纲（§9 要求逐库核实）：

- SemanticSTF 五字段 ``.bin`` 第 4 列是**原始 0–255 强度**，除以 255 后与源域 [0,1] 同量纲。
  读取时断言实测范围，超出就报错而不是猜。
- 证据：``pointcloud_lab/semanticstf.py`` 的 ``read_frame`` 用 ``points[:, 3:4] / 255.``；
  ``docs/research/sensor_heterogeneity_202611/09_多数据集适配规划.md`` 记 semanticstf
  intensity_divisor=255.0。

天气分组来自官方 ``val/val.txt`` 的第二个字段（雪/雨/轻雾/浓雾）。雨组只有 16 帧，分组结果
单独标注不确定度，不参与跨天气排序。
"""
from pathlib import Path

import numpy as np

import metrics
from pointcloud_lab import semanticstf as stf
from pointcloud_lab.sensor_profile import SEMANTICSTF

NAME = "semanticstf"
DATASET = "SemanticSTF"
SPLIT = "val"
ROOT_KEY = "semanticstf_root"
EXPECTED_FRAMES = stf.SPLITS["val"]
NATIVE = tuple(stf.NATIVE_CLASSES)
REQUIRED_GROUPS = tuple(stf.WEATHER)
GROUP_LABEL = "weather"
# 官方名单逐天气帧数（records/experiments/het_d1_semanticstf_val_20261201/summary.json）。
EXPECTED_WEATHER_FRAMES = {"snow": 78, "light_fog": 78, "rain": 16, "dense_fog": 78}
SMALL_GROUP = ("rain", 16)

INTENSITY = {
    "column": 3,
    "divisor": 255.0,
    "expected_range": (0.0, 255.0),
    "rule": "SemanticSTF 原始 0–255 强度除 255 到源域 [0,1]",
    "sources": (
        "pointcloud_lab/semanticstf.py:119（strength = points[:, 3:4] / 255.）",
        "docs/research/sensor_heterogeneity_202611/09_多数据集适配规划.md（semanticstf intensity_divisor=255.0）",
    ),
}


def raw_to_common_table():
    """STF 原始标签号 → 共同九类下标；表外（0、2 之外的未映射号）保持 -1。"""
    table = np.full(21, -1, dtype=np.int64)
    for raw, train_id in stf.COMMON.items():
        table[raw] = metrics.COMMON9_NUSCENES_TRAIN_ID.index(train_id)
    return table


RAW_TO_COMMON = raw_to_common_table()


def check_contract():
    if NATIVE != metrics.NATIVE19:
        raise ValueError(f"SemanticSTF 类顺序与 metrics.NATIVE19 不一致：{NATIVE}")
    if tuple(stf.WEATHER) != REQUIRED_GROUPS:
        raise ValueError(f"天气标签变了：{stf.WEATHER}")
    if set(stf.COMMON.values()) != set(metrics.COMMON9_NUSCENES_TRAIN_ID):
        raise ValueError("共同九类的 nuScenes 训练 ID 与 §9 不一致")
    if sum(EXPECTED_WEATHER_FRAMES.values()) != EXPECTED_FRAMES:
        raise ValueError("天气帧数之和与官方验证帧数不一致")
    # 双向一致：STF 原始 ID → 共同类下标，必须与「原生 19 类 → 共同九类」按类名推出的表相同。
    for raw in stf.COMMON:
        from_native = metrics.NATIVE_TO_COMMON[raw - 1]
        if RAW_TO_COMMON[raw] != from_native:
            raise ValueError(f"raw {raw}: 原始 ID 映射与原生 19 类按类名的映射不一致")
    if SEMANTICSTF.front != "CAM_FRONT":
        raise ValueError(f"SemanticSTF 前视相机名不符：{SEMANTICSTF.front}")


check_contract()


def native_to_common(native):
    """原生 19 类真值 → 共同九类真值；不在共同类的点记 -1。"""
    native = np.asarray(native, dtype=np.int64)
    return np.where(native >= 0, metrics.NATIVE_TO_COMMON[np.maximum(native, 0)], -1)


def check_intensity(values, name):
    """断言本库强度是原始 0–255；已经被归一化到 [0,1] 的数据直接报错（不得再除 255）。"""
    values = np.asarray(values)
    low, high = float(values.min()), float(values.max())
    expected_low, expected_high = INTENSITY["expected_range"]
    if high > expected_high + 1e-3 or low < expected_low:
        raise ValueError(
            f"{name}: 强度实测范围 [{low:.6g}, {high:.6g}] 超出 SemanticSTF 的原始 "
            f"[{expected_low}, {expected_high}]，先核实数据版本再改 INTENSITY 规则")
    if high <= 1.0:
        raise ValueError(
            f"{name}: 强度实测最大 {high:.6g} ≤ 1，看起来已经是 [0,1] 归一化数据，"
            "不能再除以 255；先核实数据版本再改 INTENSITY 规则")
    return low, high


class Reader:
    """按官方 val.txt 顺序遍历验证帧，逐帧读原始点、标签、强度并给出天气分组。"""

    def __init__(self, paths, limit=None):
        self.root = Path(paths["semanticstf_root"])
        if not self.root.is_absolute():
            raise ValueError("SemanticSTF 需要绝对的 semanticstf_root")
        self.weather = stf.manifest(self.root)
        if limit is None:
            tokens = stf.validation_tokens(self.root)
            counts = {}
            for token in tokens:
                counts[self.weather[token]] = counts.get(self.weather[token], 0) + 1
            if counts != EXPECTED_WEATHER_FRAMES:
                raise ValueError(f"验证名单天气计数 {counts} 与已核实的 {EXPECTED_WEATHER_FRAMES} 不一致")
        elif limit < 1:
            raise ValueError("limit 必须为正")
        else:
            tokens = list(self.weather)[:limit]
        self.limit = limit
        self.tokens = tokens
        cameras, (height, width) = stf.calibration(self.root)
        self.camera_hw = (int(height), int(width))
        self.camera_intrinsics = np.asarray(cameras[SEMANTICSTF.front]["camera_intrinsics"])
        self._cache_key, self._cache = None, None
        self.checks = {"frames": 0, "raw_points": 0, "ignored_points": 0,
                       "intensity_min": float("inf"), "intensity_max": float("-inf"),
                       "weather_frames": {}}

    def handles(self):
        return self.tokens

    def group(self, token):
        return self.weather[token]

    def read(self, token):
        if self._cache_key == token:
            return self._cache
        points, raw = stf.raw_scan(self.root, token, SPLIT)
        low, high = check_intensity(points[:, INTENSITY["column"]], token)
        native = stf.train_labels(raw, "native19")
        common = RAW_TO_COMMON[np.clip(raw, 0, 20)]
        if not np.array_equal(common, native_to_common(native)):
            raise ValueError(f"{token}: 原始 ID 映射与原生类名映射不一致")
        frame = {
            "name": token,
            "coord": np.ascontiguousarray(points[:, :3], dtype=np.float32),
            "strength": np.ascontiguousarray(
                points[:, INTENSITY["column"]:INTENSITY["column"] + 1]
                / INTENSITY["divisor"], dtype=np.float32),
            "native": native.astype(np.int64),
            "common": common.astype(np.int64),
            "image_hw": self.camera_hw,
            "weather": self.weather[token],
        }
        self.checks["frames"] += 1
        self.checks["raw_points"] += int(len(points))
        self.checks["ignored_points"] += int((frame["native"] < 0).sum())
        self.checks["weather_frames"][frame["weather"]] = (
            self.checks["weather_frames"].get(frame["weather"], 0) + 1)
        self.checks["intensity_min"] = min(self.checks["intensity_min"], low)
        self.checks["intensity_max"] = max(self.checks["intensity_max"], high)
        self._cache_key, self._cache = token, frame
        return frame

    def provenance(self):
        return {
            "dataset": DATASET,
            "split": SPLIT,
            "expected_frames": EXPECTED_FRAMES,
            "frames": int(self.checks["frames"]),
            "subset": self.limit is not None,
            "weather_frames_expected": dict(EXPECTED_WEATHER_FRAMES),
            "weather_frames_read": dict(self.checks["weather_frames"]),
            "small_group": {"name": SMALL_GROUP[0], "frames": SMALL_GROUP[1],
                            "note": "雨组只有 16 帧，分组数字的标准误明显更大，不与其它天气组排序"},
            "native_classes": len(NATIVE),
            "native_class_names": list(NATIVE),
            "common9_classes": list(metrics.COMMON9),
            "common9_raw_ids": {metrics.COMMON9[RAW_TO_COMMON[raw]]: raw for raw in stf.COMMON},
            "camera": {
                "front": SEMANTICSTF.front,
                "rectified_left_image_hw": list(self.camera_hw),
                "camera_intrinsics": self.camera_intrinsics.tolist(),
                "note": "沿用已核实的校正左相机与共同九类；纯点前向不读图",
            },
            "intensity": {
                "column": INTENSITY["column"], "divisor": INTENSITY["divisor"],
                "rule": INTENSITY["rule"], "sources": list(INTENSITY["sources"]),
                "observed_min": None if not self.checks["frames"]
                else float(self.checks["intensity_min"]),
                "observed_max": None if not self.checks["frames"]
                else float(self.checks["intensity_max"]),
            },
            "raw_points": int(self.checks["raw_points"]),
            "ignored_label_points": int(self.checks["ignored_points"]),
        }
