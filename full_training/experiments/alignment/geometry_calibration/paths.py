"""paths 解析：只读真实上游路径，不补默认值、不做配置继承。

必需键
    data_root         nuScenes 预处理根（含 raw/ 与 info/；raw 下是 v1.0-trainval 的 .pcd.bin）
    info              DITR 验证集 info 索引（pickle，list-of-frame-dicts）

可选键
    nuscenes_samples  v1.0-trainval/sample.json（timesync 需要 prev 链接；缺则 timesync 记缺失）
    tracking          nuScenes tracking 导出 JSON（timesync 的静态/动态拆分；缺则动态记缺失）

键名与 ``configs/paths.server.example.json``、``experiments/analysis/instance_size`` 一致。
相对路径以**调用者当前工作目录**为基准解析（与 P1 模板一致）。

上游键的来源核对（写进 README「待核对」）：
    info["cams"]              六路相机字典（顺序即 CAM_FRONT..CAM_FRONT_LEFT 的 RING 顺序）
    cams[*]["sensor2lidar_rotation" / "sensor2lidar_translation" / "camera_intrinsics" / "data_path"]
                              ``pointcloud_lab/geometry.project``、``proposal_data.camera_geometry`` 同款读取
    info["lidar_path" / "timestamp" / "ref_from_car" / "car_from_global" / "lidar_token" / "token"]
                              ``pointcloud_lab/view_coverage.py`` 同款读取
    点云 5 列 + 第 5 列线号   ``pointcloud_lab/sensor_profile.py``：NUSCENES.point_columns=5、ring_column=4
"""
import json
from pathlib import Path

REQUIRED = ("data_root", "info")
OPTIONAL = ("nuscenes_samples", "tracking")
PATH_KEYS = REQUIRED + OPTIONAL


def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def load(path):
    source = Path(path).expanduser()
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    values = json.loads(source.read_text(encoding="utf-8"))
    for key in REQUIRED:
        if not isinstance(values.get(key), str) or not values[key].strip():
            raise SystemExit(f"paths 缺少必需键 {key}：{source}")
    resolved = {}
    missing = []
    for key in PATH_KEYS:
        value = values.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        resolved[key] = str(absolute(value))
        if not Path(resolved[key]).exists():
            missing.append(f"{key}={resolved[key]}")
    if missing:
        raise SystemExit("paths 指向的路径不存在：" + "；".join(missing))
    return resolved
