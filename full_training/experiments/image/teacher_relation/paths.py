"""`paths.local.json` 解析与运行环境准备。

本实验刻意**两份上游配置**（见 README「代码分工」）：

| 键 | 内容 | 用途 |
|---|---|---|
| `ptv3_config` | 官方 PTv3 nuScenes base 配置，例 `.../DITR/configs/nuscenes/semseg-pt-v3m1-0-base.py` | 学生模型（纯点 PTv3） |
| `config` | DITR 图像配置，例 `.../DITR/configs/nuscenes/semseg-pt-v3m1-0-image.py` | 数据读取与增强（需要 image / image_coord 供教师使用） |
| `teacher_hf_cache` | DINOv2-L/14 的本地 HF 缓存目录（缺省回退 `hf_cache`） | 冻结教师离线加载 |

其余键沿用仓库其它实验：`ditr_root`、`data_root`。本文件只做路径解析与
环境准备，不建立配置继承、不做审批框架（AGENTS §6/§7）。
"""
import json
import os
import sys
from pathlib import Path

REQUIRED = ("ditr_root", "data_root", "config", "ptv3_config")
PATH_KEYS = ("ditr_root", "data_root", "config", "ptv3_config", "weight", "hf_cache",
             "teacher_hf_cache", "info")
REPO_ROOT = Path(__file__).resolve().parents[4]


def absolute(path):
    """相对路径以调用者目录为准解析；必须在 os.chdir(ditr_root) 之前调用。"""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def load(path):
    """读 `paths.local.json`：解析路径、检查必填键、缺文件立刻报清楚。"""
    source = absolute(path)
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    paths = dict(raw)
    for key in PATH_KEYS:
        if isinstance(paths.get(key), str) and paths[key]:
            paths[key] = str(absolute(paths[key]))
    missing = [key for key in REQUIRED if not paths.get(key)]
    if missing:
        raise SystemExit(f"paths 缺少必填键：{missing}（见 README「paths.local.json」）")
    if not paths.get("teacher_hf_cache"):
        paths["teacher_hf_cache"] = paths.get("hf_cache")
    for key in ("ditr_root", "data_root"):
        if not Path(paths[key]).is_dir():
            raise SystemExit(f"paths.{key} 不是目录：{paths[key]}")
    for key in ("config", "ptv3_config"):
        if not Path(paths[key]).is_file():
            raise SystemExit(f"paths.{key} 不是文件：{paths[key]}")
    if not (Path(paths["ditr_root"]) / "pointcept").is_dir():
        raise SystemExit(f"paths.ditr_root 下没有 pointcept/：{paths['ditr_root']}"
                         "（需要 DITR 源码树，本实验 import 其 pointcept）")
    if not paths.get("teacher_hf_cache"):
        raise SystemExit("paths 需要 teacher_hf_cache 或 hf_cache（DINOv2-L/14 本地缓存）")
    if not Path(paths["teacher_hf_cache"]).is_dir():
        raise SystemExit(f"paths.teacher_hf_cache 不是目录：{paths['teacher_hf_cache']}")
    paths["_source"] = str(source)
    return paths


def prepare(paths):
    """设置离线环境、把仓库根与 DITR 源码放进 sys.path，并切到 ditr_root。

    必须在 `import pointcept` 之前调用（上游配置里有相对路径）。
    """
    os.environ.setdefault("HF_HOME", paths["teacher_hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if paths["ditr_root"] not in sys.path:
        sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])
    return paths


def checkout_state(paths):
    """记录执行快照（只写进回执，不阻断运行）。"""
    from pointcloud_lab.common import git_state
    return {"repo": git_state(REPO_ROOT), "ditr": git_state(Path(paths["ditr_root"]))}
