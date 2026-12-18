"""D0（DITR 完整复现）的 paths.local.json 解析与上游运行环境装配。

必需键（训练与评测都会检查）：

    ditr_root   DITR 源码目录（固定 f66d1da；pointcept 从这里 import）
    config      作者 nuScenes image 配置（模型结构、增强、损失、优化器的唯一来源）
    data_root   nuScenes 预处理根（覆盖到 train/val/test 三个 split）
    hf_cache    DINOv2 ViT-L/14 权重缓存（HF_HOME；训练与评测都离线加载它）
    info        nuScenes val info pkl（lidar_token -> sample_token，用于场景混淆矩阵）

可选键：

    nuscenes_samples          sample.json；缺省用 data_root/v1.0-trainval/sample.json
    weight                    历史兼容权重。单卡实测只取其中的视觉编码器。
                              正式 D0 训练不读取此文件。
    expected_upstream_commit  上游提交（记录用；按 AGENTS §7 不做例行哈希/认证）

不做配置继承、不做默认值补位、不静默回退：缺键或路径不存在直接报错。
相对路径以**调用者当前工作目录**为准解析（必须在 os.chdir(ditr_root) 之前调用）。
"""
import json
import os
from pathlib import Path
import sys

REQUIRED = ("ditr_root", "config", "data_root", "hf_cache", "info")
PATH_KEYS = ("ditr_root", "config", "data_root", "hf_cache", "info", "nuscenes_samples", "weight")


def absolute(path):
    """相对路径按调用者当前工作目录解析（不能按 ditr_root 解析）。"""
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def load(path):
    """读 paths 文件：检查必需键、把已知键解析成绝对路径并检查存在性。"""
    source = absolute(path)
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    paths = json.loads(source.read_text(encoding="utf-8"))
    for key in REQUIRED:
        value = paths.get(key)
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(f"paths 缺少必需键 {key}：{source}")
    missing = []
    for key in PATH_KEYS:
        value = paths.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        resolved = absolute(value)
        paths[key] = str(resolved)
        if key != "weight" and not resolved.exists():
            missing.append(f"{key}={resolved}")
    if missing:
        raise SystemExit("paths 指向的路径不存在：" + "；".join(missing))
    paths["_file"] = str(source)
    return paths


def samples_file(paths):
    """sample.json 路径：显式给就校验，否则用 data_root 下的 NuScenes 标准位置。"""
    saved = paths.get("nuscenes_samples")
    source = absolute(saved) if saved else absolute(
        Path(paths["data_root"]) / "v1.0-trainval/sample.json")
    if not source.is_file() and not saved:
        source = Path(paths["data_root"]) / "raw/v1.0-trainval/sample.json"
    if not source.is_file():
        raise SystemExit(f"场景映射需要 sample.json，但找不到：{source}（可给 paths.nuscenes_samples）")
    return source


def enter_upstream(paths):
    """装配上游运行环境：HF 离线缓存、sys.path、工作目录。必须在解析完自身路径后调用。

    返回 dict 供 config.py / summary.json 记录来源（不做文件哈希）。
    """
    if paths.get("hf_cache"):
        cache = Path(paths["hf_cache"]).resolve()
        hub = cache / "hub" if (cache / "hub").is_dir() else cache
        # The paths file is the run's source of truth.  ``setdefault`` could
        # silently reuse a stale user's HF_HOME and load a different DINO.
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(hub)
    # 离线：DINOv2 预训练只允许从 hf_cache 读，缺缓存会直接报错，不会联网
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if paths["ditr_root"] not in sys.path:
        sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])
    return {
        "paths_file": paths.get("_file"),
        "ditr_root": paths["ditr_root"],
        "config": paths["config"],
        "data_root": paths["data_root"],
        "hf_cache": paths["hf_cache"],
        "info": paths["info"],
        "nuscenes_samples": str(samples_file(paths)),
        "expected_upstream_commit": paths.get("expected_upstream_commit"),
        "initial_weight": "empty（不以整网权重初始化，视觉来源见训练记录）",
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
        "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
        "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
    }
