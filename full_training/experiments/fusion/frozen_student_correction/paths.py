"""paths.local.json 解析：所需键、相对路径解析与学生权重定位。

所需键（真实训练/评测都会检查）：

    ditr_root   DITR 源码目录（f66d1da；pointcept 从这里 import）
    data_root   nuScenes 预处理根（含 raw/ 与 info/）
    config      DITR nuScenes semseg-ptv3_dino-L 配置（图像预处理与图像/点变换的唯一来源）
    hf_cache    DINOv2-L/14 权重缓存（HF_HOME；离线加载冻结图像编码器）
    t0_weight   T0 自训纯点 PTv3 最佳权重（reproduction/ptv3/README.md「自训权重定位」）

可选键：

    t3_weight            T3 对齐视觉学生最佳权重。未就绪时 `--student t3` 必须显式报错退出。
    nuscenes_samples     nuScenes sample.json；缺省用 data_root/v1.0-trainval/sample.json
                         （评测写逐场景 16x16 混淆矩阵需要）。

不做配置继承、不做默认值补位、不静默回退：缺键直接报错，缺权重直接报错。
"""
import json
from pathlib import Path

REQUIRED = ("ditr_root", "data_root", "config", "hf_cache", "t0_weight")
OPTIONAL = ("t3_weight",)
PATH_KEYS = ("ditr_root", "data_root", "config", "hf_cache", "t0_weight", "t3_weight",
             "nuscenes_samples")


def load(path, *, require_hf_cache=True):
    """读 paths 文件；相对路径以**调用者当前工作目录**为准解析（与 P1 模板一致）。

    ``require_hf_cache=False`` 只用于纯 0-Cam 评测：此时不加载 DINO，因此不要求 hf_cache
    目录存在（键仍须登记，避免悄悄换成别的缓存）。
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    paths = json.loads(source.read_text(encoding="utf-8"))
    for key in REQUIRED:
        if not isinstance(paths.get(key), str) or not paths[key].strip():
            raise SystemExit(f"paths 缺少必需键 {key}：{source}")
    missing = []
    for key in PATH_KEYS:
        value = paths.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        resolved = absolute(value)
        paths[key] = str(resolved)
        if key == "hf_cache" and not require_hf_cache:
            continue
        if not resolved.exists():
            missing.append(f"{key}={resolved}")
    if missing:
        raise SystemExit("paths 指向的路径不存在：" + "；".join(missing))
    return paths


def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def student_weight(paths, student):
    """取学生权重；T3 未就绪时显式退出，绝不回退到 T0 或其它文件。"""
    if student == "t0":
        weight = absolute(paths["t0_weight"])
    elif student == "t3":
        saved = paths.get("t3_weight")
        if not saved:
            raise SystemExit("T3 学生未就绪：t3_weight 需要指向 T3 对齐视觉学生的最佳权重。")
        weight = absolute(saved)
    else:
        raise SystemExit(f"未知学生：{student}（可选 t0 / t3）")
    if not weight.is_file():
        raise SystemExit(f"{student} 权重不存在：{weight}（不回退到其它权重）")
    return weight
