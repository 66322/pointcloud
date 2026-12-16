"""§5.1 大图推理 —— 路径解析与协议常量。

只做两件事：把 `configs/paths.local.json` 解析成绝对路径；把本组固定的内部尺寸、
patch、角度、帧数与类别名集中在一处，避免 evaluate.py / preprocess.py / smoke.py 各写一份。

`paths.local.json` 需要：`ditr_root`、`data_root`、`config`（DITR 配置）、
`l2_control_weight`（EXP-L2 四层 control 末轮权重绝对路径，也接受旧键名 `weight`）、
`hf_cache`。运行时可用 `--weight` 覆盖权重，不改文件。
"""
import json
from pathlib import Path

EXPERIMENT_ID = "image_large_image_inference"

# 图像输入：基线（已有三项）与两种大图最终都落到同一 patch 网格。
BASELINE_HW = (378, 672)      # 已有三项的输入尺寸，27×48 个 14×14 块
TARGET_HW = (518, 924)        # 本组大图输入尺寸，37×66 个 14×14 块
PATCH = 14                    # DINOv2-L/14
BASELINE_GRID = (27, 48)
TARGET_GRID = (37, 66)

# A 复用已有三项，不重跑；B/C 是本组新增。
VARIANTS = ("a_baseline", "b_upsampled", "c_direct")
CONDITIONS = ("clean", "yaw_m3", "yaw_p3")
ANGLE_DEGREES = {"clean": 0.0, "yaw_m3": -3.0, "yaw_p3": 3.0}

VALIDATION_FRAMES = 6019
SEED = 20261101
BATCH_SIZE = 1
EXPECTED_CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
                    "CAM_BACK_LEFT", "CAM_FRONT_LEFT")

# 三维距离分层（与历史回执 range_lt20 / range_20_40 / range_ge40 一致）。
DISTANCE_BANDS = (("range_lt20", 0.0, 20.0),
                  ("range_20_40", 20.0, 40.0),
                  ("range_ge40", 40.0, float("inf")))

CLASSES = 16
IGNORE = 255
CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
# 必报的远距细类。
DETAIL_CLASSES = ("pedestrian", "bicycle", "traffic_cone")


def absolute(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def load_paths(path):
    """解析 paths.local.json；权重键名只认 `l2_control_weight`（兼容旧 `weight`）。"""
    source = absolute(path)
    if not source.is_file():
        raise SystemExit(f"找不到路径配置：{source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    for key in ("ditr_root", "data_root", "config"):
        if not raw.get(key):
            raise SystemExit(f"{source} 缺少必需的键：{key}")
    weight_key = "l2_control_weight" if raw.get("l2_control_weight") else "weight"
    if not raw.get(weight_key):
        raise SystemExit(f"{source} 缺少 L2 control 末轮权重键：l2_control_weight")
    resolved = {"config": str(absolute(raw["config"])),
                "ditr_root": str(absolute(raw["ditr_root"])),
                "data_root": str(absolute(raw["data_root"])),
                "weight": str(absolute(raw[weight_key])),
                "weight_key": weight_key,
                "hf_cache": (str(absolute(raw["hf_cache"])) if raw.get("hf_cache") else None),
                "source": str(source)}
    return resolved


def input_hw(variant):
    """A 用基线尺寸；B/C 用大图尺寸。"""
    if variant not in VARIANTS:
        raise ValueError(f"未知变体：{variant}")
    return BASELINE_HW if variant == "a_baseline" else TARGET_HW
