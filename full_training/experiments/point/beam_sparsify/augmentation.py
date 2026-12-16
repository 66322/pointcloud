"""整束 / 等点数均匀回波稀疏（docs/EXPERIMENT_PROPOSALS.md §3.4 第三行、§3.6 第 1 条）。

**不建新网络、不改数据格式**：本模块只做三件事 ——
1. 用项目既有的 `pointcloud_lab.phase4_data.PointMetadataReader` 从**原始点**读真实线号
   （nuScenes `ring` 列，列号/线数取自 `pointcloud_lab.sensor_profile.NUSCENES`）；
   没有原始 ring 列时按**相邻俯仰带**近似，并逐帧写 `approx_ring=true`（不冒充真实束序）。
2. 按线号分层抽样：`beam` = 整束移除，`uniform` = 同帧等点数随机移除；两组的
   帧级 0.5 概率与移除点数量都相同，唯一差别是“结构性 vs 一般正则化”。
3. 把抽样结果**同步到采样索引**：掩码作用在 `dataset.get_data(index)` 的返回值上，
   即任何几何增强、5 cm 体素化、测试分片**之前**，因此上游随后建立的 `index`/`inverse`
   全部基于稀疏后的点集（不存在过期索引）；被保留点的“帧内原始点号”由 `ORIGIN_KEY`
   随增强链透传（GridSample/Collect 的 `keys`），Mix3D（collate）之前被摘下并核对。

**插入位置（唯一）**：`dataset.get_data` 覆盖（与 `pointcloud_lab/train.py` 的
`dataset.get_data = PointMetadataReader(...)`、`raw_cache.attach_raw_cache` 同一手法）。
上游 `__getitem__` 随后照原样跑官方 transform 链，所以稀疏发生在几何增强前、Mix3D 前。
若上游 `__getitem__` 换了取值路径（不再走 `get_data`），本模块会**显式报错**而不是静默训练。

**RNG**：`seed=28024989` 派生 (epoch, index, tag)，numpy PCG64；`coin`（帧是否稀疏）、
`beam`（整束前缀抽样）、`uniform`（等点数随机）三路独立，互不消耗。同一 (seed, epoch, index)
在任何进程/机器上可复现。
"""
import copy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]      # 仓库根目录（pointcloud_lab 所在处）

# 协议常量（改这里必须同步 configs/beam_50ep.json，smoke 核对）
PROB = 0.5
RATIO = 0.2
EVAL_PHASE = 1000            # 评测阶段伪 epoch（训练 epoch 为 0..49，不冲突）
TAG_COIN = 11
TAG_BEAM = 12
TAG_UNIFORM = 13
METHODS = ("beam", "uniform")
RING_METHOD = "b7_frnet_1x3_ring"    # pointcloud_lab.phase4_methods.RING_METHODS 成员
STATUS_KEY = "_beam_sparse"          # 帧级稀疏统计（collate 前摘掉，不进上游批）
ORIGIN_KEY = "sparse_origin_index"   # 保留点的帧内原始点号（随增强链透传）
TREATMENTS = {"beam": "beam_sparsify_beam", "uniform": "beam_sparsify_uniform"}


class FixedEpoch:
    """评测/单帧场景的 epoch 替身（与训练用的 mp.Value 同接口）。"""

    def __init__(self, value):
        self.value = int(value)


def treatment(method):
    if method not in TREATMENTS:
        raise ValueError(f"未知稀疏方法：{method}（只支持 {METHODS}）")
    return TREATMENTS[method]


def sample_seed(*parts):
    """与底座 `_ptv3_base/pipeline.sample_seed` 同一混合式（smoke 交叉核对一致性）。"""
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


def settings_from_protocol(protocol_json):
    """从协议 JSON 的 `sparsity` 段取出稀疏设置，并与本模块常量逐项核对。"""
    block = protocol_json.get("sparsity")
    if not isinstance(block, dict):
        raise SystemExit("协议 JSON 缺少 sparsity 段（概率/比例/线号来源/透传开关）")
    checks = {"prob": PROB, "ratio": RATIO, "eval_phase": EVAL_PHASE}
    mismatches = {key: (block.get(key), wanted) for key, wanted in checks.items()
                  if block.get(key) != wanted}
    if mismatches:
        detail = "；".join(f"{key}: 配置={actual} 模块={wanted}"
                           for key, (actual, wanted) in mismatches.items())
        raise SystemExit(f"sparsity 段与 augmentation.py 常量不一致：{detail}")
    methods = tuple(block.get("methods") or ())
    if methods != METHODS:
        raise SystemExit(f"sparsity.methods 应为 {METHODS}，实际 {methods}")
    ring_source = str(block.get("ring_source", "auto"))
    if ring_source not in ("auto", "raw", "approx"):
        raise SystemExit(f"sparsity.ring_source 只支持 auto|raw|approx，实际 {ring_source}")
    return {
        "prob": PROB, "ratio": RATIO, "ring_source": ring_source,
        "passthrough_origin_index": bool(block.get("passthrough_origin_index", True)),
        "eval_sparsities": tuple(float(value) for value in block.get("eval_sparsities") or ()),
        "eval_prob": float(block.get("eval_prob", 1.0)),
        "eval_phase": EVAL_PHASE,
        "lidar_lines": int(block.get("lidar_lines", 0)),
        "ring_column": int(block.get("ring_column", -1)),
    }


def sensor_profile():
    """nuScenes 线数与 ring 列号只认 pointcloud_lab.sensor_profile（不重复声明）。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from pointcloud_lab.sensor_profile import NUSCENES
    if NUSCENES.ring_column is None or NUSCENES.lidar_lines is None:
        raise SystemExit("pointcloud_lab.sensor_profile.NUSCENES 没有声明 ring 列/线数")
    return NUSCENES


def metadata_reader(dataset):
    """项目既有的原始点 ring 读取器（读取方式以它为准，本模块不另写解析）。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from pointcloud_lab.phase4_data import PointMetadataReader
    return PointMetadataReader(dataset, RING_METHOD)


def approximate_rings(coord, lines):
    """只有角度时的近似线号：按俯仰角等宽分带（相邻俯仰带），**不是**真实束序。"""
    xyz = np.asarray(coord, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError("近似线号需要有限坐标")
    elevation = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
    low, high = float(elevation.min()), float(elevation.max())
    if not high - low > 1e-9:
        raise ValueError(f"俯仰角范围退化（{low:.6f}..{high:.6f}），无法分带")
    step = (high - low) / lines
    band = np.floor((elevation - low) / step).astype(np.int64)
    return np.clip(band, 0, lines - 1)


def _beam_prefix(rings, ratio, rng, lines):
    """按束上点数累加抽样：随机束序的前缀里选最接近 ratio×N 的那个（确定性）。"""
    counts = np.bincount(rings, minlength=lines)
    present = np.flatnonzero(counts)
    total_points = int(counts.sum())
    target = float(ratio) * total_points
    order = rng.permutation(present)
    best_prefix, best_removed, best_gap = 0, 0, abs(target)
    removed = 0
    for position, beam in enumerate(order, start=1):
        removed += int(counts[beam])
        gap = abs(removed - target)
        if gap < best_gap:          # 严格小于：并列时保留更少点数的前缀
            best_prefix, best_removed, best_gap = position, removed, gap
    return order[:best_prefix], best_removed


def sample_frame(rings, *, method, ratio, prob, seed, epoch, index):
    """单帧抽样：返回 (保留掩码, 统计)。同一 (seed, epoch, index) 完全可复现。"""
    if method not in METHODS:
        raise ValueError(f"未知稀疏方法：{method}")
    rings = np.asarray(rings).reshape(-1)
    if rings.size and rings.dtype.kind not in "iu":
        raise ValueError("线号必须是整数数组")
    points = int(rings.size)
    lines = int(rings.max()) + 1 if points else 0
    meta = {"index": int(index), "method": method, "applied": False,
            "points": points, "kept": points, "removed": 0, "removed_ratio": 0.0,
            "beams_present": int(np.unique(rings).size) if points else 0,
            "beams_removed": 0, "beams_touched": 0, "beams_fully_removed": 0,
            "removed_beams": [], "origin_index_synced": False}
    if points == 0:
        return np.zeros(0, dtype=bool), meta
    if not bool(np.random.default_rng(sample_seed(seed, epoch, index, TAG_COIN)).random() < prob):
        return np.ones(points, dtype=bool), meta

    removed_beams, beam_count = _beam_prefix(
        rings, ratio, np.random.default_rng(sample_seed(seed, epoch, index, TAG_BEAM)), lines)
    if beam_count == 0 or beam_count >= points:      # 20% 不会取满，防御性分支
        return np.ones(points, dtype=bool), meta

    if method == "beam":
        keep = ~np.isin(rings, removed_beams)
        touched = fully = int(removed_beams.size)
    else:                                            # uniform：与束组**同帧等点数**
        rng = np.random.default_rng(sample_seed(seed, epoch, index, TAG_UNIFORM))
        removal = rng.choice(points, size=beam_count, replace=False)
        keep = np.ones(points, dtype=bool)
        keep[removal] = False
        removed_rings = np.unique(rings[removal])
        touched = int(removed_rings.size)
        counts = np.bincount(rings, minlength=lines)
        fully = int(sum(1 for beam in removed_rings if keep[rings == beam].sum() == 0))
    removed = int(points - keep.sum())
    meta.update(applied=True, kept=int(keep.sum()), removed=removed,
                removed_ratio=float(removed) / points,
                beams_removed=int(removed_beams.size) if method == "beam" else 0,
                beams_touched=touched, beams_fully_removed=fully,
                removed_beams=[int(beam) for beam in removed_beams])
    return keep, meta


def subset_points(data, mask):
    """把逐点字段（numpy，第 0 维 = 点数）按掩码同步裁剪；其它字段原样保留。"""
    points = int(np.asarray(mask).size)
    kept, keys, rejected = {}, [], []
    for key, value in data.items():
        if isinstance(value, (list, tuple)) and len(value) == points:
            raise TypeError(f"raw 字段 {key} 是逐点 {type(value).__name__}，无法按掩码同步"
                            "（本模块只支持 numpy 逐点字段，不猜结构）")
        ndim = getattr(value, "ndim", 0)
        if ndim >= 1 and getattr(value, "shape", (0,))[0] == points:
            if not isinstance(value, np.ndarray):
                raise TypeError(f"raw 字段 {key} 不是 numpy 数组，无法按掩码同步（{type(value)}）")
            kept[key] = value[mask]
            keys.append(key)
        else:
            kept[key] = value
            if ndim >= 1 and getattr(value, "shape", (0,))[0] != points:
                rejected.append(key)
    return kept, keys, rejected


class SparseReader:
    """`dataset.get_data` 的替代：读原始点（含真实 ring）→ 按线号抽样 → 裁剪逐点字段。

    与 `pointcloud_lab.raw_cache.CachedRawReader` 同一手法：**存无绑定原函数**
    （`type(dataset).get_data`），避免 unpickle 时经实例属性递归回自己。
    """

    def __init__(self, dataset, settings, *, seed, epoch_value):
        self.dataset = dataset
        self.settings = dict(settings)
        self.seed = int(seed)
        self.epoch_value = epoch_value
        self.original = type(dataset).get_data
        self.ring_reader = metadata_reader(dataset)
        self.lines = int(sensor_profile().lidar_lines)
        self.ring_column = int(sensor_profile().ring_column)
        self.ring_source = str(settings["ring_source"])
        self.raw_error = None
        self.last = {"index": None}

    def _raw(self, index):
        """原始点 + 线号；ring_source=auto 时真实列读不到就退回俯仰带近似并记原因。"""
        if self.ring_source in ("auto", "raw"):
            try:
                raw = self.ring_reader(index)
                rings = np.asarray(raw.pop("lab_ring")).reshape(-1)
                raw.pop("lab_scan_index", None)
                return raw, rings, "raw", False
            except Exception as error:       # 缺 raw/*.bin、非 5 列或 ring 越界
                if self.ring_source == "raw":
                    raise
                if self.raw_error is None:
                    self.raw_error = f"{type(error).__name__}: {error}"
        raw = self.original(self.dataset, index)
        return raw, approximate_rings(raw["coord"], self.lines), "approx", True

    def __call__(self, index):
        raw, rings, source, approx = self._raw(index)
        meta = {"ring_source": source, "approx_ring": bool(approx)}
        if len(rings) != len(raw["coord"]):
            raise ValueError(f"线号与原始点数不一致（{len(rings)} vs {len(raw['coord'])}）："
                             f"get_data 可能已抽样，稀疏必须落在原始点上")
        keep, frame_meta = sample_frame(
            rings, method=self.settings["method"], ratio=self.settings["ratio"],
            prob=self.settings["prob"], seed=self.seed,
            epoch=int(self.epoch_value.value), index=index)
        meta.update(frame_meta)
        meta["raw_error"] = self.raw_error
        if keep.all():
            kept, keys, rejected = raw, [], []
        else:
            kept, keys, rejected = subset_points(raw, keep)
        meta["subset_keys"] = keys
        meta["unsampled_keys"] = rejected
        if self.settings["passthrough_origin_index"]:
            kept[ORIGIN_KEY] = np.flatnonzero(keep).astype(np.int64)
        self.last = meta
        return kept


class SparseView:
    """包在（已替换 get_data 的）数据集外层：返回增强后的样本 + 帧级稀疏统计。"""

    def __init__(self, dataset, reader, settings):
        self.dataset = dataset
        self.reader = reader
        self.settings = dict(settings)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data = self.dataset[index]
        meta = dict(self.reader.last)
        if meta.get("index") != int(index):
            raise RuntimeError(
                "稀疏统计缺失：上游 __getitem__ 没有经过 get_data（本模块的插入点失效）。"
                "不得在未知位置继续训练；请核对上游 NuScenesDataset.__getitem__ 取值路径")
        origin = data.pop(ORIGIN_KEY, None)
        if self.settings["passthrough_origin_index"]:
            if origin is None:
                raise RuntimeError(
                    f"原点号透传键 {ORIGIN_KEY} 在增强链后丢失：请确认训练 transform 的 "
                    "GridSample/Collect keys 已由 enable_origin_index_passthrough 扩展，"
                    "或在协议 JSON 里显式关闭 sparsity.passthrough_origin_index")
            origin = np.asarray(origin).reshape(-1)
            meta["points_after_transform"] = int(origin.size)
            meta["kept_points"] = int(meta["kept"])
            if np.unique(origin).size != origin.size:
                raise RuntimeError("透传的帧内原始点号有重复：采样索引与稀疏索引不同步")
            if origin.size and (origin.min() < 0 or origin.max() >= meta["points"]):
                raise RuntimeError(f"透传的帧内原始点号越界（0..{meta['points'] - 1}）")
            coord = data.get("coord")
            if coord is not None and len(coord) != origin.size:
                raise RuntimeError(
                    f"透传点号数 {origin.size} 与增强后点数 {len(coord)} 不一致："
                    "上游 transform 没有按 keys 同步抽样")
            meta["origin_index_synced"] = True
            meta["origin_index_span"] = [int(origin.min()), int(origin.max())] if origin.size else []
        data[STATUS_KEY] = meta
        return data


def attach_sparsity(dataset, settings, *, seed, epoch_value):
    """在数据集浅副本上覆盖 get_data，返回喂给底座 PairedDataset 的稀疏视图。"""
    settings = dict(settings)
    if settings.get("method") not in METHODS:
        raise ValueError(f"settings 缺少合法 method：{settings.get('method')}")
    view = copy.copy(dataset)
    reader = SparseReader(view, settings, seed=seed, epoch_value=epoch_value)
    view.get_data = reader
    return SparseView(view, reader, settings)


def enable_origin_index_passthrough(transform, key=ORIGIN_KEY):
    """把原点号键加进训练 transform 的 GridSample/Collect `keys`（与项目 §3.3/§3.4 同机制）。

    返回报告；没有 GridSample/Collect 或没有 keys 字段时**报错**，不静默丢掉同步能力。
    """
    steps = list(transform or [])
    hits = {"grid_sample": 0, "collect": 0}
    for step in steps:
        kind = str(step.get("type", ""))
        if kind not in ("GridSample", "Collect"):
            continue
        keys = step.get("keys")
        if keys is None:
            raise SystemExit(f"训练 transform 的 {kind} 步骤没有 keys 字段，"
                             f"无法把 {key} 随采样索引透传；请在协议里关闭该透传")
        step["keys"] = tuple(dict.fromkeys((*keys, key)))
        hits["grid_sample" if kind == "GridSample" else "collect"] += 1
    if not hits["grid_sample"] or not hits["collect"]:
        raise SystemExit(f"训练 transform 缺少 GridSample/Collect（{hits}），"
                         f"无法把 {key} 随采样索引透传；请在协议里关闭该透传")
    hits["key"] = key
    return hits


def merge_batch(metas):
    """一批（= batch 内各帧）的稀疏统计：小数组 + 计数，跨进程传回主进程。"""
    frames = len(metas)
    applied = [meta for meta in metas if meta.get("applied")]
    sources = {}
    for meta in metas:
        sources[str(meta.get("ring_source"))] = sources.get(str(meta.get("ring_source")), 0) + 1
    return {
        "frames": frames,
        "sparse_frames": len(applied),
        "points": int(sum(int(meta.get("points", 0)) for meta in metas)),
        "removed": int(sum(int(meta.get("removed", 0)) for meta in metas)),
        "ratios": np.asarray([float(meta["removed_ratio"]) for meta in applied], dtype=np.float64),
        "beam_counts": np.asarray([int(meta.get("beams_removed", 0)) for meta in applied],
                                  dtype=np.int64),
        "touched_counts": np.asarray([int(meta.get("beams_touched", 0)) for meta in applied],
                                     dtype=np.int64),
        "approx_frames": int(sum(1 for meta in metas if meta.get("approx_ring"))),
        "synced_frames": int(sum(1 for meta in metas if meta.get("origin_index_synced"))),
        "ring_sources": sources,
    }


class SparseCollator:
    """先摘掉帧级稀疏统计，再交给底座 PairedCollator（内含 Mix3D）；批内容不变。"""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, batch):
        metas = [item.pop(STATUS_KEY) for item in batch]
        packed = self.inner(batch)
        packed.sparse = merge_batch(metas)
        return packed


def empty_epoch_stats():
    return {"frames": 0, "sparse_frames": 0, "points": 0, "removed": 0,
            "approx_frames": 0, "synced_frames": 0, "ratios": [], "beam_counts": [],
            "touched_counts": [], "ring_sources": {}}


def accumulate_epoch_stats(stats, batch_meta):
    """把一批统计累加进本轮统计（每轮写一行 sparsity 记录）。"""
    if batch_meta is None:
        raise RuntimeError("批次缺少稀疏统计：SparseCollator 未生效")
    stats["frames"] += int(batch_meta["frames"])
    stats["sparse_frames"] += int(batch_meta["sparse_frames"])
    stats["points"] += int(batch_meta["points"])
    stats["removed"] += int(batch_meta["removed"])
    stats["approx_frames"] += int(batch_meta["approx_frames"])
    stats["synced_frames"] += int(batch_meta["synced_frames"])
    stats["ratios"].extend(np.asarray(batch_meta["ratios"]).tolist())
    stats["beam_counts"].extend(np.asarray(batch_meta["beam_counts"]).tolist())
    stats["touched_counts"].extend(np.asarray(batch_meta["touched_counts"]).tolist())
    for name, count in batch_meta["ring_sources"].items():
        stats["ring_sources"][name] = stats["ring_sources"].get(name, 0) + int(count)
    return stats


RATIO_BINS = tuple(round(0.05 * step, 2) for step in range(0, 9))      # 0.00..0.40


def epoch_stats_row(epoch, stats):
    """一轮的稀疏记录（每轮一行 JSONL）：总点数/总移除数/每帧移除比分布/整束数分布。"""
    ratios = np.asarray(stats["ratios"], dtype=np.float64)
    beams = np.asarray(stats["beam_counts"], dtype=np.int64)
    touched = np.asarray(stats["touched_counts"], dtype=np.int64)
    row = {
        "epoch": int(epoch),
        "frames": int(stats["frames"]),
        "sparse_frames": int(stats["sparse_frames"]),
        "sparse_frame_fraction": (float(stats["sparse_frames"]) / stats["frames"]
                                  if stats["frames"] else 0.0),
        "points": int(stats["points"]),
        "removed_points": int(stats["removed"]),
        "removed_fraction": (float(stats["removed"]) / stats["points"] if stats["points"] else 0.0),
        "approx_ring_frames": int(stats["approx_frames"]),
        "ring_sources": dict(sorted(stats["ring_sources"].items())),
        "origin_index_synced_frames": int(stats["synced_frames"]),
    }
    if ratios.size:
        row["frame_removed_ratio"] = {
            "mean": float(ratios.mean()), "min": float(ratios.min()),
            "p05": float(np.percentile(ratios, 5)), "p50": float(np.percentile(ratios, 50)),
            "p95": float(np.percentile(ratios, 95)), "max": float(ratios.max()),
        }
        edges = np.asarray([*RATIO_BINS, 1.01])
        counts, _ = np.histogram(ratios, bins=edges)
        histogram = {f"{edges[index]:.2f}-{edges[index + 1]:.2f}": int(counts[index])
                     for index in range(len(edges) - 2)}
        histogram[f">={RATIO_BINS[-1]:.2f}"] = int(counts[-1])
        row["frame_removed_ratio_hist"] = histogram
    if beams.size:
        row["whole_beams_removed"] = {
            "mean": float(beams.mean()), "min": int(beams.min()), "max": int(beams.max()),
            "p50": int(np.percentile(beams, 50))}
    else:
        row["whole_beams_removed"] = None
    row["beams_touched_mean"] = float(touched.mean()) if touched.size else None
    return row
