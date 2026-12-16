"""paths.local.json 解析：只取本方案需要的键，缺键或路径不存在都直接报错。

复用项目已有的键（不改名、不新增别名）：

    ditr_root               DITR 源码目录（f66d1da；pointcept 从这里 import）
    config                  源模型所在的 DITR nuScenes 16 类配置（模型壳与测试期变换的唯一来源）
    hf_cache                DINOv2-L/14 权重缓存（HF_HOME；冻结图像编码器只建结构、不联网取权重）
    t0_weight               T0 自训纯点 PTv3 最佳权重（reproduction/ptv3/README.md「自训权重定位」）
    semantickitti_root      SemanticKITTI 根（sequences 或其上级）
    semantickitti_color_root  可选。`image_2` 与 times.txt 在单独颜色目录时使用
    semanticstf_root        SemanticSTF 根（含 val/val.txt、val/velodyne、calib）

`t0_weight` 与 `experiments/fusion/frozen_student_correction/paths.py` 是同一个键、同一个产物，
本方案不另起键名。缺任何必需键都不补默认值、不回退到别的权重。
"""
import json
from pathlib import Path

REQUIRED = ("ditr_root", "config", "hf_cache", "t0_weight",
            "semantickitti_root", "semanticstf_root")
OPTIONAL = ("semantickitti_color_root",)
KINDS = {
    "ditr_root": "dir", "config": "file", "hf_cache": "dir", "t0_weight": "file",
    "semantickitti_root": "dir", "semanticstf_root": "dir",
    "semantickitti_color_root": "dir",
}


def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def load(path):
    """读 paths 文件；相对路径以调用者当前工作目录为准解析（与项目其它评测入口一致）。"""
    source = Path(path).expanduser()
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    paths = json.loads(source.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED
               if not isinstance(paths.get(key), str) or not paths[key].strip()]
    if missing:
        raise SystemExit(f"paths 缺少必需键：{', '.join(missing)}（{source}）")
    absent, wrong = [], []
    for key in (*REQUIRED, *OPTIONAL):
        value = paths.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        resolved = absolute(value)
        paths[key] = str(resolved)
        if not resolved.exists():
            absent.append(f"{key}={resolved}")
        elif KINDS[key] == "dir" and not resolved.is_dir():
            wrong.append(f"{key}={resolved} 不是目录")
        elif KINDS[key] == "file" and not resolved.is_file():
            wrong.append(f"{key}={resolved} 不是文件")
    if absent or wrong:
        raise SystemExit("paths 指向的路径不可用：" + "；".join(absent + wrong))
    for key in OPTIONAL:
        if key not in paths or not isinstance(paths.get(key), str):
            paths.pop(key, None)
    return paths
