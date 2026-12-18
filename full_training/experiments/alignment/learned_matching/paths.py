"""路径解析、协议常量、复用加载器（train / evaluate / data / smoke 共用一处）。

上游依据：``docs/EXPERIMENT_PROPOSALS.md`` §5.2（数据与监督、两种解法、训练计划、计分防偏）、
§5.1（几何口径与像素坐标两套约定）、§10.1 / §10.3（记录字段与固定分母）。

``paths.local.json``（服务器本地，不入库；键名与 ``configs/paths.server.example.json`` 同源，
与 ``experiments/image/_rgb_base/paths.py`` 的必需键一致）：

| 键 | 必需 | 内容 |
|---|---|---|
| ``data_root`` | 是 | nuScenes 预处理根：``raw/samples/...``、``raw/lidar/...``、``info/*.pkl`` |
| ``train_info`` | 是 | nuScenes **官方 train** 帧 info 索引（pickle，list-of-frame-dicts，28,130 帧） |
| ``val_info`` | 是 | nuScenes **官方 val** 帧 info 索引（6,019 帧）；历史键名 ``info`` 亦可 |
| ``hf_cache`` | 是 | DINOv2-L/14 的 HF 缓存目录（``HF_HOME``；``HF_HUB_OFFLINE=1`` 离线加载） |
| ``ditr_root`` | 否 | 只写进快照；本包不 import pointcept，不依赖它 |

**不混 SemanticKITTI**（§5.2「使用 nuScenes 官方训练帧，不把 SemanticKITTI 的序列 08 混入训练」）。

本文件同时是协议的唯一数值来源：``configs/matching_40ep.json`` 与本文件常量由
:func:`verify_protocol` 逐项核对，改协议必须两边同时改。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]                     # repos/pointcloud（pointcloud_lab 所在）
if str(REPO_ROOT) not in sys.path:              # 复用 pointcloud_lab 的读写与口径
    sys.path.insert(0, str(REPO_ROOT))

from pointcloud_lab.eval_conditions import RING  # noqa: E402  六路顺序，与库内 ALIGN 口径同源

# ---------------------------------------------------------------- 复用位置（不重写）
GEOMETRY_DIR = HERE.parent / "geometry_calibration"        # projection.py：camera_geometry 用法
RGB_BASE_DIR = HERE.parents[1] / "image" / "_rgb_base"     # model.py::FrozenDino / sample_at
MODULES: dict[str, object] = {}


def load_module(key, path):
    """按文件路径加载同仓库的既有实现，**不复制源码**。

    导入期间的 ``sys.path`` 副作用（被加载文件自己 insert）在退出时完整恢复，避免把兄弟包的
    目录留在搜索路径上、让 ``import evaluate`` 之类解析到别的包。
    """
    if key in MODULES:
        return MODULES[key]
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"复用模块不存在：{path}")
    saved = list(sys.path)
    spec = importlib.util.spec_from_file_location(f"_learned_matching_{key}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载复用模块：{path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    MODULES[key] = module
    return module


def projection_module():
    """``geometry_calibration/projection.py``：扰动 / 投影 / 内参缩放的薄封装。"""
    return load_module("projection", GEOMETRY_DIR / "projection.py")


# ---------------------------------------------------------------- 相机与图像（§5.1 / §5.2）
INPUT_HW = (378, 672)                    # 网络输入；**全部像素指标属于这一套坐标**
NATIVE_HW = (900, 1600)                  # nuScenes 原生 1600×900（本机未验证，见 README）
PATCH = 14
GRID = (27, 48)                          # 378/14 × 672/14，正好整除
DINO_NAME = "vit_large_patch14_reg4_dinov2"   # timm 的 DINOv2-L/14（与仓库既有图像实验同名）
DINO_CHANNELS = 1024
HIDDEN = 128                             # 线性投到 128 维
GEOMETRY_CHANNELS = (32, 64, 96, 128)    # 稀疏深度/强度/掩码四层 3×3 卷积
GEOMETRY_STRIDES = (2, 2, 2, 1)          # 步幅依次 2、2、2、1
DEPTH_SCALE_M = 80.0                     # 深度通道归一化除数（设计选择，见 README）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- 扰动与抽样（§5.2）
CLEAN_PROBABILITY = 0.20                 # 以 20% 概率用原标定
YAW_MAX_DEG = 4.0                        # 相机系 y 轴偏航 ±4°
TX_MAX_M = 0.30                          # 相机系 x 轴横移 ±0.30 m
PITCH_VALIDATION_DEG = (1.0, 2.0)        # **未训练**的俯仰偏差（泛化，只据实报告）
MAX_POINTS = 2048                        # 每帧至多 2048 个按距离分层的点
DISTANCE_EDGES = (0.0, 20.0, 40.0)       # §10.3 距离档 [0,20) / [20,40) / [40,∞) m
BAND_NAMES = ("0-20", "20-40", "40+")

# ---------------------------------------------------------------- 方法 A：局部像素目标
CANDIDATE_ROWS = 3                       # 3×7 候选
CANDIDATE_COLUMNS = 7
CANDIDATE_STRIDE_PX = 14                 # 间隔 14 像素
FINE_RANGE_PX = 7.0                      # 细偏移限制在 ±7 像素
SMOOTH_L1_BETA_PX = 2.0                  # 像素 Smooth L1 的过渡点（设计选择）
REJECT_BCE_WEIGHT = 0.1                  # 图外点单列拒绝目标 + 0.1 倍 BCE
REJECT_THRESHOLD = 0.5

# ---------------------------------------------------------------- 方法 B：相机坐标目标
COORD_SMOOTH_L1_BETA_M = 0.5             # 米制 Smooth L1 的过渡点（设计选择）

# ---------------------------------------------------------------- 共享求解器（Kabsch）
ROBUST_TRIM = 0.8                        # 稳健刚体最小二乘每轮保留的最低内点比例
ROBUST_ITERATIONS = 3
MIN_FIT_POINTS = 3                       # 少于 3 个点无法定刚体变换

# ---------------------------------------------------------------- 计分防偏（§5.2）
CLIP_PX = 64.0                           # 单点误差上限；拒绝/无输出记 64
HIT_PIXELS = (2, 5, 10)                  # 命中率阈值（网络输入像素）
CLEAN_FALSE_CORRECTION_DEG = 0.5         # 正常条件「误修」的帧级判据（角度，设计选择）
CLEAN_FALSE_CORRECTION_M = 0.05          # 正常条件「误修」的帧级判据（平移）

# ---------------------------------------------------------------- 训练计划（§5.2）
EPOCHS = 40
BATCH_SIZE = 4                           # 单卡每批 4 对
SEED = 20261101                          # 候选种子：复用 L2 的数据干预参照，**不是作者种子**
OPTIMIZER = "Adam"
MAX_LR = 0.0002
WEIGHT_DECAY = 0.000001
FINAL_LR = 0.000002
SCHEDULER = "cosine"
WORKERS = 6
PREFETCH_FACTOR = 2
TRAIN_FRAMES = 28130                     # nuScenes-lidarseg 官方 train（与其它包登记值一致）
VALIDATION_FRAMES = 6019                 # 官方 val
OBSERVATION_EPOCHS = (2, 6, 10, 20, 40)  # §10.2 方便横向读表，其他轮仍完整记录

# ---------------------------------------------------------------- 验证条件（§5.2）
VALIDATION_CONDITIONS = ("clean", "yaw_m1", "yaw_p1", "yaw_m3", "yaw_p3",
                         "tx_m020", "tx_p020")
GENERALIZATION_CONDITIONS = ("pitch_m1", "pitch_p1", "pitch_m2", "pitch_p2",
                             "combo_p3_tx020_pitch15")
# 条件名 → (偏航°, 横移 m, 俯仰°)。训练只采样偏航与横移；俯仰只在泛化里出现。
CONDITION_VALUES = {
    "clean": (0.0, 0.0, 0.0),
    "yaw_m1": (-1.0, 0.0, 0.0), "yaw_p1": (1.0, 0.0, 0.0),
    "yaw_m3": (-3.0, 0.0, 0.0), "yaw_p3": (3.0, 0.0, 0.0),
    "tx_m020": (0.0, -0.20, 0.0), "tx_p020": (0.0, 0.20, 0.0),
    "pitch_m1": (0.0, 0.0, -1.0), "pitch_p1": (0.0, 0.0, 1.0),
    "pitch_m2": (0.0, 0.0, -2.0), "pitch_p2": (0.0, 0.0, 2.0),
    "combo_p3_tx020_pitch15": (3.0, 0.20, 1.5),
}
CONDITION_ORDER = VALIDATION_CONDITIONS + GENERALIZATION_CONDITIONS

# ---------------------------------------------------------------- 增强（只颜色，无几何）
AUGMENTATION = {"brightness": 0.4, "contrast": 0.4, "saturation": 0.2, "hue": 0.1,
                "geometric": False}
TREATMENT = {
    "local": "方法 A：3×7 候选 softmax 权重 + ±7 px 细偏移 + 拒绝头",
    "coords": "方法 B：相机系三维坐标残差 + 米制 Smooth L1",
}

PATH_KEYS = ("data_root", "train_info", "val_info", "info", "hf_cache", "ditr_root")
REQUIRED = ("data_root", "train_info", "hf_cache")
PROTOCOL_CONFIG = HERE / "configs" / "matching_40ep.json"


# ---------------------------------------------------------------- paths 解析
def absolute(path):
    """相对路径以**调用者当前工作目录**为基准解析（与仓库其它入口一致）。"""
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def load(paths_file):
    source = absolute(paths_file)
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    values = json.loads(source.read_text(encoding="utf-8"))
    data = {key: values[key] for key in PATH_KEYS
            if isinstance(values.get(key), str) and values[key].strip()}
    data = {key: str(absolute(value)) for key, value in data.items()}
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise SystemExit(f"paths 缺少必需键 {missing}（{source}）："
                         "需要 data_root / train_info / val_info（或历史键 info）/ hf_cache")
    if "val_info" not in data:
        if "info" not in data:
            raise SystemExit(f"paths 需要 val_info（或历史键 info）：{source}")
        data["val_info"] = data["info"]
        data["val_info_source"] = "paths.info"
    else:
        data["val_info_source"] = "paths.val_info"
    for key in ("data_root", "hf_cache"):
        if not Path(data[key]).is_dir():
            raise SystemExit(f"paths.{key} 不是目录：{data[key]}")
    for key in ("train_info", "val_info"):
        if not Path(data[key]).is_file():
            raise SystemExit(f"paths.{key} 不是文件：{data[key]}")
    data["paths_file"] = str(source)
    return data


def prepare_output(path, resume):
    """新运行不得覆盖已有目录；只有 ``--resume`` 才复用原目录。"""
    path = absolute(path)
    if resume:
        if not path.is_dir():
            raise SystemExit(f"--resume 但目录不存在：{path}")
        return path
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"输出目录已存在，拒绝覆盖：{path}（续训请加 --resume）") from None
    return path


def check_subset(limit, allow_subset, what="帧"):
    """``--limit`` 只用于调试：必须显式 ``--allow-subset``（结果不得当协议成绩）。"""
    if limit is None:
        return None
    if limit < 1:
        raise SystemExit(f"--limit 必须是正整数，实际 {limit}")
    if not allow_subset:
        raise SystemExit(f"--limit {limit} {what} 只是调试子集，必须同时给 --allow-subset；"
                         "整段协议训练/评测不允许使用子集")
    return int(limit)


# ---------------------------------------------------------------- 协议核对
def protocol_values(protocol):
    """把 ``configs/matching_40ep.json`` 摊平成训练/评测直接使用的值。"""
    body = protocol["protocol"]
    model, matching = protocol["model"], protocol["matching"]
    sampling, validation = protocol["sampling"], protocol["validation"]
    augmentation = protocol["augmentation"]
    return {
        "epochs": int(body["epochs"]),
        "batch_size": int(body["batch_size"]),
        "seed": int(body["seed"]),
        "optimizer": str(body["optimizer"]),
        "max_lr": float(body["max_lr"]),
        "weight_decay": float(body["weight_decay"]),
        "scheduler": str(body["scheduler"]),
        "final_lr": float(body["final_lr"]),
        "amp": bool(body["amp"]),
        "workers": int(body["workers"]),
        "prefetch_factor": int(body["prefetch_factor"]),
        "device": str(body["device"]),
        "dino": str(model["dino"]),
        "dino_frozen": bool(model["dino_frozen"]),
        "image_channels": int(model["image_channels"]),
        "hidden": int(model["hidden"]),
        "geometry_channels": tuple(int(v) for v in model["geometry_channels"]),
        "geometry_strides": tuple(int(v) for v in model["geometry_strides"]),
        "max_points": int(model["max_points"]),
        "candidate_rows": int(matching["candidate_rows"]),
        "candidate_columns": int(matching["candidate_columns"]),
        "candidate_stride_px": int(matching["stride_px"]),
        "fine_range_px": float(matching["fine_range_px"]),
        "clip_px": float(matching["clip_px"]),
        "hits": tuple(int(v) for v in matching["hits"]),
        "smooth_l1_beta_px": float(matching["smooth_l1_beta_px"]),
        "smooth_l1_beta_m": float(matching["smooth_l1_beta_m"]),
        "reject_bce_weight": float(matching["reject_bce_weight"]),
        "reject_threshold": float(matching["reject_threshold"]),
        "clean_probability": float(sampling["clean_probability"]),
        "yaw_max_deg": float(sampling["yaw_max_deg"]),
        "tx_max_m": float(sampling["tx_max_m"]),
        "distance_edges": tuple(float(v) for v in sampling["distance_edges"]),
        "validation_frames": int(validation["frames"]),
        "validation_conditions": tuple(validation["conditions"]),
        "generalization_conditions": tuple(validation["generalization_conditions"]),
        "augmentation": {key: float(augmentation[key]) for key in
                         ("brightness", "contrast", "saturation", "hue")},
        "geometric_augmentation": bool(augmentation["geometric"]),
        "input_hw": tuple(int(v) for v in protocol["image"]["input_hw"]),
        "cameras": tuple(protocol["image"]["cameras"]),
    }


def verify_protocol(protocol):
    """协议 JSON 与本文件常量逐项核对；不一致直接报错（不允许悄悄改协议）。"""
    values = protocol_values(protocol)
    expected = {
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "seed": SEED, "optimizer": OPTIMIZER,
        "max_lr": MAX_LR, "weight_decay": WEIGHT_DECAY, "scheduler": SCHEDULER,
        "final_lr": FINAL_LR, "workers": WORKERS, "prefetch_factor": PREFETCH_FACTOR,
        "dino": DINO_NAME, "dino_frozen": True, "image_channels": DINO_CHANNELS,
        "hidden": HIDDEN, "geometry_channels": GEOMETRY_CHANNELS,
        "geometry_strides": GEOMETRY_STRIDES, "max_points": MAX_POINTS,
        "candidate_rows": CANDIDATE_ROWS, "candidate_columns": CANDIDATE_COLUMNS,
        "candidate_stride_px": CANDIDATE_STRIDE_PX, "fine_range_px": FINE_RANGE_PX,
        "clip_px": CLIP_PX, "hits": HIT_PIXELS, "smooth_l1_beta_px": SMOOTH_L1_BETA_PX,
        "smooth_l1_beta_m": COORD_SMOOTH_L1_BETA_M, "reject_bce_weight": REJECT_BCE_WEIGHT,
        "reject_threshold": REJECT_THRESHOLD, "clean_probability": CLEAN_PROBABILITY,
        "yaw_max_deg": YAW_MAX_DEG, "tx_max_m": TX_MAX_M, "distance_edges": DISTANCE_EDGES,
        "validation_frames": VALIDATION_FRAMES,
        "validation_conditions": VALIDATION_CONDITIONS,
        "generalization_conditions": GENERALIZATION_CONDITIONS,
        "augmentation": {key: AUGMENTATION[key] for key in
                         ("brightness", "contrast", "saturation", "hue")},
        "geometric_augmentation": AUGMENTATION["geometric"],
        "input_hw": INPUT_HW, "cameras": RING,
    }
    mismatches = {key: (wanted, values[key]) for key, wanted in expected.items()
                  if values[key] != wanted}
    if mismatches:
        detail = "；".join(f"{key}: 配置={actual} 常量={wanted}"
                           for key, (wanted, actual) in mismatches.items())
        raise SystemExit(f"协议与 paths.py 常量不一致，拒绝按未核对协议运行：{detail}")
    return values
