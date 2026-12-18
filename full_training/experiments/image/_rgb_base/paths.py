"""路径解析 + 协议常量 + 输出目录（train / evaluate / labels / smoke 共用一处）。

本行（RGB 独立语义分割）**只读图像**，训练与推理都不输入点云；点云只在离线生成稀疏目标
（``labels.py``）与评测口径里出现。因此本包不 import pointcept / spconv，也不需要 DITR 的
配置树：只需要 nuScenes 预处理根（含 ``raw/`` 与 ``info/``）与 DINOv2 的 HF 缓存。

``paths.local.json``（服务器本地，不入库；键名与 ``configs/paths.server.example.json`` 同源）：

| 键 | 必需 | 内容 |
|---|---|---|
| ``data_root`` | 是 | nuScenes 预处理根：``raw/samples/...``、``raw/lidarseg/...``、``info/*.pkl`` |
| ``train_info`` | 是 | 训练集 info 索引（pickle，list-of-frame-dicts，28,130 帧） |
| ``val_info`` | 是* | 验证集 info 索引（6,019 帧官方 val）；未给时回退读 ``info`` |
| ``hf_cache`` | 是 | DINOv2-L/14 的 HF 缓存目录（``HF_HOME``；``HF_HUB_OFFLINE=1`` 离线加载） |
| ``info`` | 否 | ``val_info`` 的历史键名（``configs/paths.server.example.json`` 用这个名字） |
| ``ditr_root`` | 否 | 只写进 summary 做执行快照；本包不 import pointcept，不依赖它 |
| ``nuscenes_samples`` | 否 | ``v1.0-trainval/sample.json``：仅在 info 缺 scene 字段时做 lidar→sample→scene 映射 |

协议常量来自 ``docs/EXPERIMENT_PROPOSALS.md`` §4.1「自定义完整周期建议」；
``configs/rgb_sparse_50ep.json`` 记录同一协议，二者由 :func:`verify_protocol` 逐项核对，
改协议必须两边同时改（不允许悄悄改协议）。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:      # pointcloud_lab 复用（CLASS_NAMES/LEARNING_MAP/读原始帧）
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------- 数据协议（§4.1）
CAMERA = "CAM_FRONT"                     # 唯一使用的相机：只读单张前视 RGB
RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
INPUT_HW = (378, 672)                    # 网络输入（§4.1：378×672）
NATIVE_HW = (900, 1600)                  # nuScenes CAM_FRONT 原图（README「未验证」列）
PATCH = 14
GRID = (27, 48)                          # 378/14 × 672/14，正好整除
CLASSES = 16                             # nuScenes-lidarseg 16 类（pointcloud_lab.metrics）
# 与 DITR 服务器实际缓存一致的 timm 标识。旧的
# ``vit_large_patch14_dinov2`` 在当前离线缓存/版本中不是可构建入口，
# 会在 timm/huggingface 的 LocalEntryNotFoundError 处失败。
DINO_NAME = "vit_large_patch14_reg4_dinov2"
DINO_CHANNELS = 1024
HIDDEN = 128                             # 末层 1024 → 128 → GELU → 16
IGNORE = -1                              # 稀疏目标忽略值
DEPTH_TIE_TOLERANCE_M = 0.001            # 「距离并列」的判定容差（1 mm，见 README）

# ---------------------------------------------------------------- 训练协议（§4.1）
EPOCHS = 50
BATCH_SIZE = 12                          # 单卡全局 12 张
SEED = 24549500
LEARNING_RATE = 0.001                    # AdamW 峰值
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05                      # 前 5% 步线性预热
FINAL_LR = 0.00001                       # 之后余弦衰减到 1e-5
AMP = True                               # 冻结编码器前向 bf16 autocast（头 fp32，无 GradScaler）
WORKERS = 12
PREFETCH_FACTOR = 2
TRAIN_FRAMES = 28130                     # nuScenes-lidarseg 官方 train（§4.1 的 2344 步×12）
VALIDATION_FRAMES = 6019                 # 官方 val（与仓库其它实验登记值一致）
AUGMENTATION = {"brightness": 0.4, "contrast": 0.4, "saturation": 0.2, "hue": 0.1, "flip": 0.5}
OBSERVATION_EPOCHS = (2, 6, 10, 20, 50)
TREATMENT = "rgb_original_patch"         # 组名：原块语义（§4.1 第一行）
VARIANTS = ("multilayer_equal_capacity", "semantic_detail", "intra_patch_rgb")  # §4.2，本包不实现
METRIC_SCOPE = ("稀疏 mIoU：只在投影到的 nuScenes-lidarseg 标注像素上计算；"
                "不是密集图像 mIoU，也不是点云全场 mIoU")
FORBIDDEN_CONTROLS = ("不使用点云网络或 DITR 作为本线对照；本线只与自建 RGB 基线比较")
PROTOCOL_CONFIG = HERE / "configs" / "rgb_sparse_50ep.json"

PATH_KEYS = ("data_root", "train_info", "val_info", "info", "hf_cache",
             "ditr_root", "nuscenes_samples")
REQUIRED = ("data_root", "train_info", "hf_cache")


def absolute(path):
    """相对路径以调用者当前目录为基准解析（与仓库其它入口一致）。"""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def load(paths_file):
    """读 ``paths.local.json``：解析为绝对路径并检查必需键与文件存在性。"""
    source = absolute(paths_file)
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    values = json.loads(source.read_text(encoding="utf-8"))
    data = {key: values[key] for key in PATH_KEYS
            if isinstance(values.get(key), str) and values[key].strip()}
    data = {key: str(absolute(value)) for key, value in data.items()}
    if "data_root" in data and "train_info" not in data:
        data["train_info"] = str(Path(data["data_root"]) / "info/nuscenes_infos_10sweeps_train.pkl")
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise SystemExit(f"paths 缺少必需键 {missing}（{source}）：需要 data_root / train_info / "
                         "val_info（或历史键 info）/ hf_cache")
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
    if "ditr_root" in data and not Path(data["ditr_root"]).is_dir():
        raise SystemExit(f"paths.ditr_root 不是目录：{data['ditr_root']}"
                         "（本包不依赖它，只做快照；写错了请直接删掉这个键）")
    data["paths_file"] = str(source)
    return data


def configure_offline_environment(paths):
    """Make the paths file the single source of truth for offline HF loading."""
    cache = Path(paths["hf_cache"]).resolve()
    hub = cache / "hub"
    if not hub.is_dir():
        # Some historical runs stored the hub cache itself in ``hf_cache``.
        hub = cache
    import os

    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(hub)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    return {"hf_home": str(cache), "hf_hub_cache": str(hub),
            "hf_hub_offline": True, "transformers_offline": True}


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


def scene_samples_path(paths):
    """nuScenes 原始 sample.json：只在 info 缺 scene 字段时用于 lidar→sample→scene。"""
    if paths.get("nuscenes_samples"):
        return paths["nuscenes_samples"]
    candidate = Path(paths["data_root"]) / "raw" / "v1.0-trainval" / "sample.json"
    return str(candidate) if candidate.is_file() else None


def protocol_values(protocol_json):
    """把 ``configs/rgb_sparse_50ep.json`` 摊平成训练/评测直接使用的值。"""
    block = protocol_json["protocol"]
    if protocol_json["model"]["name"] != DINO_NAME:
        raise SystemExit(f"配置里的 DINO 模型名 {protocol_json['model']['name']} "
                         f"与本包常量 {DINO_NAME} 不一致")
    return {
        "epochs": int(block["epochs"]),
        "batch_size": int(block["batch_size"]),
        "seed": int(block["seed"]),
        "max_lr": float(block["optimizer"]["max_lr"]),
        "weight_decay": float(block["optimizer"]["weight_decay"]),
        "warmup_ratio": float(block["scheduler"]["warmup_ratio"]),
        "final_lr": float(block["scheduler"]["final_lr"]),
        "amp": str(block["amp"]["dtype"]),
        "workers": int(block["workers"]),
        "prefetch_factor": int(block["prefetch_factor"]),
        "input_hw": tuple(int(value) for value in protocol_json["data"]["input_hw"]),
        "camera": str(protocol_json["data"]["camera"]),
        "hidden": int(protocol_json["model"]["hidden"]),
        "classes": int(protocol_json["model"]["classes"]),
        "train_frames": int(protocol_json["data"]["train_frames"]),
        "validation_frames": int(protocol_json["data"]["validation_frames"]),
        "tie_tolerance_m": float(protocol_json["labels"]["depth_tie_tolerance_m"]),
        "augmentation": {key: float(protocol_json["augmentation"][key])
                         for key in AUGMENTATION},
        "variants": tuple(protocol_json["variants"]["deferred"]),
    }


def verify_protocol(protocol_json):
    """协议 JSON 与本文件常量逐项核对；不一致直接报错（不允许悄悄改协议）。"""
    values = protocol_values(protocol_json)
    expected = {
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "seed": SEED,
        "max_lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO, "final_lr": FINAL_LR,
        "workers": WORKERS, "prefetch_factor": PREFETCH_FACTOR,
        "input_hw": INPUT_HW, "camera": CAMERA, "hidden": HIDDEN, "classes": CLASSES,
        "train_frames": TRAIN_FRAMES, "validation_frames": VALIDATION_FRAMES,
        "tie_tolerance_m": DEPTH_TIE_TOLERANCE_M, "augmentation": AUGMENTATION,
        "variants": VARIANTS,
    }
    mismatches = {key: (expected[key], values[key]) for key in expected
                  if values[key] != expected[key]}
    if mismatches:
        detail = "；".join(f"{key}: 配置={actual} 常量={wanted}"
                           for key, (wanted, actual) in mismatches.items())
        raise SystemExit(f"协议与 paths.py 常量不一致，拒绝按未核对协议运行：{detail}")
    return values
