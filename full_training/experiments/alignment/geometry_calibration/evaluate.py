"""主入口：五个**无需训练**的几何研究（§5.1）。

    python experiments/alignment/geometry_calibration/evaluate.py
        --study yaw --paths configs/paths.local.json --out runs/geometry_50/yaw

``--study`` 取 ``yaw`` / ``translation`` / ``visibility`` / ``timesync`` / ``multicam``，
或 ``all`` 一次跑完（同一遍逐帧循环，图像按需解码）。全部只输出几何指标，
**不填语义 mIoU**，不训练、不写权重。

逐帧共享量由 ``Frame`` 提供（六路顺序 = ``info["cams"]`` 插入顺序 = RING）：

    info / previous / data_root / names / cams（已缩放到网络尺寸的内参）/ hw / ring / xyz
    reference = {"uv", "depth", "mask", "camera_xyz"}   未扰动标定下的基准投影
    intrinsics (C,3,3) / radius（激光系欧氏距离）/ bands（近/中/远）/ groups（§10.3 三组互斥）
    distance_map(name)     Canny 距离变换（懒加载；缺图返回 None）
    scanline_ids(channel)  (扫描线号, 是否近似)；缺真线号时用预先分好的竖条分区
    tracking()             当前帧 tracking 框（无导出返回 None → 动态记缺失）

像素口径：全部指标属于 378×672 网络输入像素（``pixel_space.network_hw``），
原生 1600×900 下的等价阈值见 README。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import edges  # noqa: E402
import multicam  # noqa: E402
import paths as paths_module  # noqa: E402
import projection  # noqa: E402
import timesync  # noqa: E402
import translation  # noqa: E402
import visibility  # noqa: E402
import yaw  # noqa: E402
from pointcloud_lab.common import (fresh_dir, git_state, load_infos, read_json,  # noqa: E402
                                   resolve_raw, select_infos, timestamp, write_json)
from pointcloud_lab.eval_conditions import RING  # noqa: E402
from pointcloud_lab.sensor_profile import NUSCENES  # noqa: E402
from pointcloud_lab.tracked_motion import read_tracking  # noqa: E402

STUDIES = {"yaw": yaw, "translation": translation, "visibility": visibility,
           "timesync": timesync, "multicam": multicam}
_MISSING = object()


class Histogram:
    """固定分箱直方图：只保留覆盖分位数所需的信息，不保存逐点值。"""

    def __init__(self, high, width, low=0.0):
        if width <= 0 or high <= low:
            raise ValueError("直方图要求 width > 0 且 high > low")
        self.low, self.high, self.width = float(low), float(high), float(width)
        self.bins = np.zeros(max(1, int(round((high - low) / width))), dtype=np.int64)
        self.count, self.total = 0, 0.0

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        if not values.size:
            return
        bounded = np.clip(np.where(np.isfinite(values), values, self.low), self.low, self.high)
        index = np.clip(((bounded - self.low) / self.width).astype(np.int64), 0, len(self.bins) - 1)
        self.bins += np.bincount(index, minlength=len(self.bins))
        self.count += int(values.size)
        self.total += float(bounded.sum())

    def mean(self):
        return None if not self.count else self.total / self.count

    def quantile(self, level):
        if not self.count:
            return None
        cumulative = np.cumsum(self.bins)
        target = float(level) * self.count
        index = int(min(np.searchsorted(cumulative, target, side="left"), len(self.bins) - 1))
        before = cumulative[index - 1] if index else 0
        fraction = (target - before) / max(int(self.bins[index]), 1)
        return self.low + (index + float(np.clip(fraction, 0.0, 1.0))) * self.width


class Accumulator:
    """五个研究共用的累计器：计数器 / 求和 / 直方图。"""

    def __init__(self):
        self.counters, self.sums, self.histograms = {}, {}, {}

    def count(self, name, amount=1):
        self.counters[name] = self.counters.get(name, 0) + int(amount)

    def counter(self, name):
        return self.counters.get(name, 0)

    def add(self, name, value):
        self.sums[name] = self.sums.get(name, 0.0) + float(value)

    def value(self, name):
        return self.sums.get(name, 0.0)

    def histogram(self, name, high, width, low=0.0):
        if name not in self.histograms:
            self.histograms[name] = Histogram(high, width, low)
        return self.histograms[name]

    def stats(self, name):
        histogram = self.histograms.get(name)
        if histogram is None or not histogram.count:
            return {"count": 0}
        return {"count": histogram.count,
                "mean": round(float(histogram.mean()), 5),
                "median": round(float(histogram.quantile(0.5)), 5),
                "p90": round(float(histogram.quantile(0.9)), 5),
                "resolution": histogram.width}

    @staticmethod
    def rate(numerator, denominator):
        if denominator in (0, None) or numerator is None:
            return None
        return float(numerator) / float(denominator)


def native_sizes(info, data_root, config):
    """六路原生图像尺寸 (H, W)；读不到图时用配置里的 nuScenes 常量并计数。"""
    from PIL import Image

    fallback = tuple(config["pixel_space"]["native_fallback_hw"])
    sizes, missing = [], 0
    for camera in info["cams"].values():
        try:
            with Image.open(resolve_raw(data_root, camera["data_path"])) as image:
                width, height = image.size
        except (KeyError, OSError, ValueError):
            height, width = int(fallback[0]), int(fallback[1])
            missing += 1
        sizes.append((height, width))
    return sizes, missing


def group_masks(names, mask):
    """§10.3 固定分母：前视内 / 仅其他相机可投影 / 全部无投影（互斥）。"""
    front = names.index("CAM_FRONT")
    visible = mask.any(axis=1)
    front_in = mask[:, front]
    return {"front_in": front_in, "other_only": ~front_in & visible, "no_view": ~visible}


class Frame:
    """一帧（一个 lidar 关键帧）的逐帧共享几何量；边缘与线号按需懒加载。"""

    def __init__(self, info, previous, config, data_root, tracking_rows):
        self.info, self.previous, self.config = info, previous, config
        self.data_root, self.tracking_rows = data_root, tracking_rows
        points = NUSCENES.read_points(resolve_raw(data_root, info["lidar_path"]))
        column = int(config["scanline"]["ring_column"])
        if points.shape[1] <= column:
            raise ValueError("点云列数不足，取不到线号列（README「待核对」项）")
        self.xyz = np.asarray(points[:, :3], dtype=np.float64)
        self.ring = np.asarray(points[:, column], dtype=np.int64)
        self.names = tuple(info["cams"])
        if set(self.names) != set(RING):
            raise ValueError("要求六路命名相机与 eval_conditions.RING 一致")
        network = config["pixel_space"]["network_hw"]
        self.hw = (int(network[0]), int(network[1]))
        sizes, self.missing_image = native_sizes(info, data_root, config)
        self.cams = projection.scaled_cameras(info["cams"], sizes, self.hw)
        self.intrinsics = projection.intrinsics(self.cams)
        self.reference = projection.reference_geometry(self.xyz, self.cams, self.hw)
        self.radius = np.linalg.norm(self.xyz, axis=1)
        limits, names = config["bands"]["limits_m"], config["bands"]["names"]
        self.bands = {names[0]: self.radius < float(limits[0]),
                      names[1]: (self.radius >= float(limits[0])) & (self.radius < float(limits[1])),
                      names[2]: self.radius >= float(limits[1])}
        self.groups = group_masks(self.names, self.reference["mask"])
        self._distance, self._ids, self._tracking = {}, {}, _MISSING

    def distance_map(self, name):
        if name not in self._distance:
            relative = (self.info["cams"].get(name) or {}).get("data_path")
            gray = None
            if relative:
                gray = edges.read_gray(resolve_raw(self.data_root, relative), self.hw)
            self._distance[name] = None if gray is None else edges.edge_distance(
                gray, self.config["edges"])[1]
        return self._distance[name]

    def scanline_ids(self, channel):
        if channel not in self._ids:
            self._ids[channel] = edges.scanline_ids(
                self.reference["uv"][:, channel], self.ring, self.hw,
                self.config["scanline"]["stripe_count"])
        return self._ids[channel]

    def tracking(self):
        if self._tracking is _MISSING:
            self._tracking = self.tracking_rows
        return self._tracking


def previous_map(values):
    """sample.json 的 prev 链接；缺文件返回空表（timesync 记缺失）。"""
    source = values.get("nuscenes_samples")
    if not source:
        return {}
    table = {}
    for sample in read_json(source):
        token, previous = str(sample["token"]), sample.get("prev")
        table[token] = str(previous) if previous else None
    return table


def previous_info(info, table, by_token):
    token = table.get(str(info.get("token")))
    if not token:
        token = info.get("prev")
    return by_token.get(str(token)) if token else None


def accumulate_denominators(frame, acc):
    """运行级固定分母：点数、§10.3 三组互斥、三档距离、可投影视角数。"""
    mask = frame.reference["mask"]
    acc.count("points/total", len(frame.xyz))
    for group, values in frame.groups.items():
        acc.count(f"points/{group}", int(values.sum()))
    for band, values in frame.bands.items():
        acc.count(f"points/{band}", int(values.sum()))
    acc.count("points/reference_visible", int(mask.any(axis=1).sum()))
    acc.count("points/reference_in_image_views", int(mask.sum()))
    acc.add("points/views_sum", float(mask.sum(axis=1).sum()))


def parse(argv=None):
    parser = argparse.ArgumentParser(description="无需训练的跨模态几何标定研究（§5.1）")
    parser.add_argument("--study", required=True, choices=[*STUDIES, "all"])
    parser.add_argument("--paths", default="configs/paths.local.json")
    parser.add_argument("--config", default=str(HERE / "configs" / "geometry_50.json"))
    parser.add_argument("--out", required=True, help="新的输出目录")
    parser.add_argument("--limit", type=int, help="只调试用；必须同时给 --allow-subset")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--tracking", help="nuScenes tracking 导出 JSON（timesync 静态/动态拆分）")
    parser.add_argument("--coverage", type=float, help="覆盖 visibility.fixed_coverage")
    return parser.parse_args(argv)


def run(args):
    if args.limit is not None and not args.allow_subset:
        raise SystemExit("--limit 只用于调试，必须同时显式 --allow-subset")
    config = read_json(args.config)
    if args.coverage is not None:
        config["visibility"]["fixed_coverage"] = float(args.coverage)
    values = paths_module.load(args.paths)
    if args.tracking:
        values["tracking"] = str(Path(args.tracking).expanduser().resolve())
    studies = list(STUDIES) if args.study == "all" else [args.study]
    infos = load_infos(values["info"])
    by_token = {str(info["token"]): info for info in infos}
    selected = select_infos(infos, limit=args.limit, seed=int(config["seed"]))
    table = previous_map(values)
    tracking = None
    if "timesync" in studies and values.get("tracking"):
        tokens = tuple(str(info.get("token")) for info in selected)
        tracking = read_tracking(values["tracking"], tokens,
                                 float(config["timesync"]["tracking_min_confidence"]))
    acc = Accumulator()
    started = time.time()
    for position, info in enumerate(selected):
        rows = tracking.get(str(info.get("token"))) if tracking is not None else None
        frame = Frame(info, previous_info(info, table, by_token), config, values["data_root"], rows)
        acc.count("frames/selected")
        acc.count("frames/missing_image", frame.missing_image)
        accumulate_denominators(frame, acc)
        for name in studies:
            STUDIES[name].study(frame, config, acc)
        if position and position % 200 == 0:
            print(f"[{position}/{len(selected)}] {time.time() - started:.0f}s", file=sys.stderr,
                  flush=True)
    seconds = time.time() - started
    output = {
        "id": config["id"],
        "study": studies,
        "frames": {"expected": int(config["frames"]), "index": len(infos),
                   "selected": len(selected), "subset": len(selected) != int(config["frames"]),
                   "limit": args.limit, "seed": int(config["seed"]),
                   "seed_use": config["seed_use"]},
        "batch": int(config["batch"]),
        "pixel_space": config["pixel_space"],
        "denominators": {
            "points_total": acc.counter("points/total"),
            "reference_visible": acc.counter("points/reference_visible"),
            "front_in": acc.counter("points/front_in"),
            "other_only": acc.counter("points/other_only"),
            "no_view": acc.counter("points/no_view"),
            "bands": {band: acc.counter(f"points/{band}") for band in config["bands"]["names"]},
            "mean_views_per_point": acc.rate(acc.value("points/views_sum"),
                                             acc.counter("points/total")),
            "definition": ("以未扰动原始标定分前视内 / 仅其他相机可投影 / 全部无投影，三组互斥；"
                           "距离按激光系欧氏距离分档（§10.3）")},
        "studies": {name: STUDIES[name].summary(config, acc) for name in studies},
        "limitations": [
            "全部可见性判据都是几何代理，本包不构造遮挡真值",
            "时差补偿用相邻关键帧位姿线性外推，不是真值 ego_pose 插值",
            "跨视角语义一致性需要图像特征，不在本包范围",
            "标定估计器结构上不读取注入角、真实扰动、真值类别或评测结果"],
        "execution": {"started_at": timestamp(), "seconds": round(seconds, 1),
                      "git": git_state(ROOT), "command": " ".join(sys.argv),
                      "python": sys.version.split()[0]}
    }
    output_dir = fresh_dir(args.out)
    write_json(output_dir / "summary.json", output)
    write_json(output_dir / "config_used.json", config)
    write_json(output_dir / "status.json", {"status": "completed", "ended_at": timestamp(),
                                            "frames": len(selected), "seconds": round(seconds, 1)})
    print(output_dir / "summary.json")
    return output_dir


def main():
    run(parse())


if __name__ == "__main__":
    main()
