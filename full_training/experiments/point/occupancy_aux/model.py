"""单帧能否学到补密度的几何（`occupancy_aux`）—— `docs/EXPERIMENT_PROPOSALS.md` §3.4 第五行。

三组（§2 纯点协议：单卡 12、50 轮、seed 28024989）：

| 组 | 训练期附加任务 | 入口 |
|---|---|---|
| `p0` | 无（原始单帧，复用已有自训权重，**不训练**） | `evaluate.py --method p0` 复评 |
| `self` | 重建**本帧被遮挡体素**：同帧内按射线/视线遮挡近似构造未知体素，只把已知被遮挡的体素当正例 | `train.py --method self` |
| `history` | 重建**过去三帧配准占据**：自车位姿把历史帧变到当前帧，历史点只给目标，未知空间不当负例 | `train.py --method history` |

两组**同一个占据头、同一查询数、同一 0.1 倍占据 BCE**；主损失仍是配置自带的 CE + Lovász。
占据头只在训练期用，**推理不使用**（`evaluate.py` 只从 `seg_logits` 出结果）。

## 口径（逐条在 `build_targets` 里落实，不靠 README 口头约定）

1. **坐标用自车位姿**：几何全部换算到**当前帧自车坐标系**。历史帧用
   `view_coverage.previous_coordinates`（`ref_from_car`/`car_from_global` 自车位姿链）配准到当前帧；
   查询的坐标编码是相对代表点的偏移（除以占据体素）+ 两个量程，不含全局坐标。
2. **已知空格按射线采样**：从传感器原点沿已观测方向步进占据体素，命中前的格子（再退一个余量）算已知空；
   命中前的空格是负例。
3. **未知空间不当负例**：射线命中之后的空间（遮挡阴影之外）默认未知，只有 `valid=True` 的查询进损失；
   未知体素既不进正例也不进负例，只统计占比（`unknown_ratio`）。
4. **正例来源随方法变，其余全同**：
   - `self`：命中体素后 1..`shadow_depth_voxels` 格（遮挡阴影）且未被本帧观测到 → 正例；
   - `history`：过去三帧配准后的占据体素中，本帧**既未观测也未判空**的部分 → 正例。
     本帧已判空、历史却说占据的格子 = 目标已离开，作为**拖影探针**单独统计，**不进训练**（自由空间优先）。
5. **动态区域单列**：按当前帧语义类别近似（`dynamic_classes`/`static_classes`）给查询打标；
   最近已标注点超出 `tag_radius_m` 或标签为 -1 → `unclassified`。
6. **固定查询数 / 固定正负比 / 确定性 RNG**：每帧只取 `queries_per_frame` 个查询，先按
   `positive_ratio` 分正负，池子不够时从另一侧补齐并记录实际值；随机数来自
   `pipeline.sample_seed(seed, epoch, index, stream)`，跨进程可复现。

## 数据侧接线（照 `scan_neighborhood` 已验证的做法）

上游训练变换先旋转/缩放/翻转/抖动再 `GridSample`，增强后的坐标不能反推未增强坐标。
因此 `RawOccupancyFields` 包装 `dataset.get_data`（在 `transform` 之前）挂 `lab_occ_raw_xyz`，
`register_occupancy_keys` 只把该键加进 `GridSample`/`Collect` 的 `keys`；`OccupancyDataset` 在
**网格采样之后、Mix3D 之前**按帧构造目标，把查询挂到最近的 5 cm 代表点上（逐点一行，长度 = 点数），
`OccupancyCollator` 在上游 collate 之前取出这些键、之后按批顺序拼回去
（上游 `point_collate_fn` 只处理它认识的键；Mix3D 只合并 `offset`、不改点序）。

## 不编造上游字段

历史帧/位姿只读 `PastFrameReader` 出现过的键：`token`/`prev`/`scene_token`/`lidar_path`/`timestamp`
（`dataset.data_list` 与 `sample.json`）与 `ref_from_car`/`car_from_global`（帧位姿）。缺任何一个
直接报错并点名缺什么，不做字段猜测。复用而非重写：`phase4_data.previous_in_scene`（同场景前一关键帧）、
`view_coverage.previous_coordinates`（自车位姿配准）。`PastFrameReader` 本身只读 1 帧且只返回
不变量标量（距离/强度/量程），本组需要 3 帧三维坐标，因此按它的读取与位姿惯例扩展到 3 跳。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:                                    # 缺失 scipy 时只允许小规模暴力路径（自检/冒烟）
    from scipy.spatial import cKDTree
except Exception:                       # pragma: no cover - 环境缺依赖时
    cKDTree = None

TREATMENT = "occupancy_aux"
METHODS = ("self", "history")
HISTORY_METHODS = ("history",)

# 逐点键（长度 = 代表点数，随 `coord` 一起被 collate 按批顺序拼接）
RAW_KEY = "lab_occ_raw_xyz"             # 未做三维增强的当前帧传感器坐标（float32, N×3）
MASK_KEY = "lab_occ_mask"               # 该行是否承载一个查询（bool, N）
REL_KEY = "lab_occ_rel"                 # 查询坐标 − 代表点坐标（m, float32, N×3）
LABEL_KEY = "lab_occ_label"             # 1=占据 / 0=已知空（float32, N）
VALID_KEY = "lab_occ_valid"             # 该查询是否进损失（未知空间 = False，bool, N）
PROBE_KEY = "lab_occ_probe"             # 0=训练查询 / 1=拖影探针(动态归属) / 2=拖影探针(静态归属)
DYN_KEY = "lab_occ_dyn"                 # 1=动态 / 0=静态 / -1=unclassified（int8, N）
POINT_KEYS = (MASK_KEY, REL_KEY, LABEL_KEY, VALID_KEY, PROBE_KEY, DYN_KEY)
STATS_KEY = "lab_occ_stats"             # 每帧统计（dict；collate 时聚成 list）

QUERY_ENCODING = 5                      # rel/voxel (3) + ‖q‖/max_range (1) + ‖anchor‖/max_range (1)
UNKNOWN_ESTIMATE_SAMPLES = 50000        # 未知占比估计时深层射线样本的降采样上限
PROBE_TRAIN, PROBE_DYNAMIC, PROBE_STATIC = 0, 1, 2
DYNAMIC, STATIC, UNCLASSIFIED = 1, 0, -1

# 与 `record.CLASS_NAMES` 同名；train/evaluate 用 `with_class_indices` 核对并换成下标
DEFAULT_DYNAMIC_CLASSES = ("bicycle", "bus", "car", "construction_vehicle", "motorcycle",
                           "pedestrian", "trailer", "truck")
DEFAULT_STATIC_CLASSES = ("barrier", "driveable_surface", "manmade", "other_flat",
                          "sidewalk", "terrain", "traffic_cone", "vegetation")

DEFAULT_SETTINGS = {
    "voxel_m": 0.2, "queries_per_frame": 1024, "positive_ratio": 0.5,
    "ray_count": 1536, "ray_steps": 200, "max_range_m": 40.0,
    "free_margin_voxels": 1, "shadow_depth_voxels": 2, "probe_queries_per_frame": 256,
    "tag_radius_m": 1.0, "bce_weight": 0.1, "hidden": 128, "feature_channels": 64,
    "zero_init_output": True,
    "history": {"hops": 3, "max_age_s": 1.5, "max_points": 60000},
    "dynamic_classes": list(DEFAULT_DYNAMIC_CLASSES),
    "static_classes": list(DEFAULT_STATIC_CLASSES),
}
SETTINGS_KEYS = tuple(DEFAULT_SETTINGS)


# ---------------------------------------------------------------- 协议
def treatment_for(method):
    """检查点里的 treatment 名（每个方法一个；评测按它核对权重来源）。"""
    if method not in METHODS:
        raise SystemExit(f"未知方法 {method}（可选 {METHODS}）")
    return f"{TREATMENT}_{method}"


def settings_from_protocol(protocol_json):
    """从协议 JSON 的 `occupancy` 段取参数并核对类型/范围（不猜缺省值）。"""
    block = protocol_json.get("occupancy")
    if not isinstance(block, dict):
        raise SystemExit("协议 JSON 缺少 occupancy 段：无法确定查询数/体素/BCE 权重")
    # 动态/静态类名允许直接放在 occupancy 下，也允许放在 occupancy.dynamic_split 里（只登记一处）
    split = block.get("dynamic_split") if isinstance(block.get("dynamic_split"), dict) else {}
    class_keys = ("dynamic_classes", "static_classes")
    missing = [key for key in SETTINGS_KEYS
               if key not in block and not (key in class_keys and key in split)]
    if missing:
        raise SystemExit(f"协议 occupancy 缺少参数：{missing}")
    dynamic_classes = block.get("dynamic_classes", split.get("dynamic_classes"))
    static_classes = block.get("static_classes", split.get("static_classes"))
    if not dynamic_classes or not static_classes:
        raise SystemExit("协议 occupancy 缺少 dynamic_classes/static_classes（动态/静态拆分必须登记）")
    history = block["history"]
    if not isinstance(history, dict):
        raise SystemExit("协议 occupancy.history 必须是对象")
    settings = {
        "voxel_m": float(block["voxel_m"]),
        "queries_per_frame": int(block["queries_per_frame"]),
        "positive_ratio": float(block["positive_ratio"]),
        "ray_count": int(block["ray_count"]),
        "ray_steps": int(block["ray_steps"]),
        "max_range_m": float(block["max_range_m"]),
        "free_margin_voxels": int(block["free_margin_voxels"]),
        "shadow_depth_voxels": int(block["shadow_depth_voxels"]),
        "probe_queries_per_frame": int(block["probe_queries_per_frame"]),
        "tag_radius_m": float(block["tag_radius_m"]),
        "bce_weight": float(block["bce_weight"]),
        "hidden": int(block["hidden"]),
        "feature_channels": int(block["feature_channels"]),
        "zero_init_output": bool(block["zero_init_output"]),
        "history": {"hops": int(history["hops"]), "max_age_s": float(history["max_age_s"]),
                    "max_points": int(history["max_points"])},
        "dynamic_classes": tuple(str(name) for name in dynamic_classes),
        "static_classes": tuple(str(name) for name in static_classes),
    }
    if settings["voxel_m"] <= 0 or settings["queries_per_frame"] < 1:
        raise SystemExit(f"占据体素/查询数非法：{settings['voxel_m']} / "
                         f"{settings['queries_per_frame']}")
    if not 0.0 <= settings["positive_ratio"] <= 1.0:
        raise SystemExit(f"positive_ratio 必须在 [0,1]：{settings['positive_ratio']}")
    if settings["ray_count"] < 1 or settings["ray_steps"] < 2 or settings["max_range_m"] <= 0:
        raise SystemExit("射线采样参数非法：ray_count/ray_steps/max_range_m")
    if settings["free_margin_voxels"] < 0 or settings["shadow_depth_voxels"] < 1:
        raise SystemExit("free_margin_voxels 需 ≥0、shadow_depth_voxels 需 ≥1")
    if settings["bce_weight"] < 0 or settings["hidden"] < 1 or settings["feature_channels"] < 1:
        raise SystemExit("bce_weight/hidden/feature_channels 非法")
    if settings["probe_queries_per_frame"] < 0 or settings["tag_radius_m"] <= 0:
        raise SystemExit("probe_queries_per_frame/tag_radius_m 非法")
    if not 1 <= settings["history"]["hops"] <= 5:
        raise SystemExit(f"history.hops 需在 1..5：{settings['history']['hops']}")
    if settings["history"]["max_age_s"] <= 0 or settings["history"]["max_points"] < 1:
        raise SystemExit(f"history 参数非法：{settings['history']}")
    return settings


def with_class_indices(settings, class_names):
    """把协议里的类名换成 `record.CLASS_NAMES` 的下标；未知类名直接报错（不静默丢类）。"""
    names = tuple(str(name) for name in class_names)
    dynamic, static = settings["dynamic_classes"], settings["static_classes"]
    unknown = [name for name in (*dynamic, *static) if name not in names]
    if unknown:
        raise SystemExit(f"协议里的类别名不在 16 类里：{unknown}（核对 record.CLASS_NAMES）")
    overlap = set(dynamic) & set(static)
    if overlap:
        raise SystemExit(f"动态/静态类别重名：{sorted(overlap)}")
    missing = [name for name in names if name not in (*dynamic, *static)]
    if missing:
        raise SystemExit(f"这 16 类里还有未归入动态/静态的：{missing}")
    resolved = dict(settings)
    resolved["class_names"] = names
    resolved["dynamic_indices"] = tuple(names.index(name) for name in dynamic)
    resolved["static_indices"] = tuple(names.index(name) for name in static)
    return resolved


# ---------------------------------------------------------------- 复用上游已有实现
def _lab_functions():
    """延迟导入 `pointcloud_lab` 里已有的历史帧配对与自车位姿配准（不重写）。"""
    from pointcloud_lab.phase4_data import previous_in_scene
    from pointcloud_lab.view_coverage import previous_coordinates
    return previous_in_scene, previous_coordinates


def _base_pipeline():
    """底座 `pipeline`（复用它的 `sample_seed`、`pack` 与 collate 包装，不重写 RNG 派生）。"""
    base = Path(__file__).resolve().parent.parent / "_ptv3_base"
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    import pipeline
    return pipeline


def repo_root():
    """仓库根（`pointcloud_lab` 与 `configs/` 所在）。"""
    return Path(__file__).resolve().parents[4]


def ensure_repo_root():
    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def _require(container, key, where):
    if not isinstance(container, dict) or key not in container:
        raise SystemExit(f"{where} 缺少字段 `{key}`：本实现只读 PastFrameReader 出现过的键"
                         "（token/prev/scene_token/lidar_path/timestamp/ref_from_car/car_from_global），"
                         "不猜字段名")
    return container[key]


def history_chain(current, by_sample, metadata, hops, max_age_s):
    """沿 `prev` 链取过去 `hops` 个同场景关键帧（每跳 0 < Δt < max_age_s，同 PastFrameReader）。

    返回项里 `age_s` 是这一跳的间隔、`age_total_s` 是相对当前帧的累计帧龄（诊断用）。
    配准用各自帧的位姿直接到当前帧，不靠累乘，避免多跳误差。
    """
    previous_in_scene, _ = _lab_functions()
    chain, cursor, total = [], current, 0.0
    for _ in range(int(hops)):
        previous = previous_in_scene(cursor, by_sample, metadata)
        if previous is None:
            break
        age = float(cursor["timestamp"]) - float(previous["timestamp"])
        if not 0.0 < age < float(max_age_s):
            break
        total += age
        chain.append({"info": previous, "age_s": age, "age_total_s": total})
        cursor = previous
    return chain


def resolve_lidar_path(raw_root, lidar_path):
    """当前/历史帧原始点文件：`raw_root` 与 `raw_root/raw` 两种布局都试，失败点名尝试过的路径。"""
    root = Path(raw_root)
    if not root.is_dir():
        raise SystemExit(f"raw_root 不是目录：{root}（历史帧与原始点需要原始 nuScenes 根目录，"
                         "见 README「缺失条件」）")
    relative = Path(str(lidar_path))
    if relative.is_absolute():
        raise SystemExit(f"lidar_path 是绝对路径，不符合上游索引约定：{relative}")
    tried = []
    for candidate in (root / relative, root / "raw" / relative):
        tried.append(candidate)
        if candidate.is_file():
            return candidate
    raise SystemExit("找不到原始点文件，已尝试：\n  " + "\n  ".join(str(path) for path in tried))


def read_history_points(chain, current, raw_root, max_points):
    """把过去帧原始点用自车位姿配准到**当前帧自车坐标系**；返回 (points, ages, points_total)。

    - 读取惯例同 `PastFrameReader`：`np.memmap(path, float32).reshape(-1, 5)`，取前三维；
    - 配准直接调用 `view_coverage.previous_coordinates(points, previous, current)`（不重写位姿变换）；
    - 超过 `max_points` 时按固定步长均匀抽稀（确定性，不用随机数）。
    """
    if not chain:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.float32), 0
    _, previous_coordinates = _lab_functions()
    for key in ("ref_from_car", "car_from_global", "timestamp"):
        _require(current, key, "当前帧")
    blocks, ages, total = [], [], 0
    for entry in chain:
        info = entry["info"]
        for key in ("lidar_path", "ref_from_car", "car_from_global", "timestamp"):
            _require(info, key, f"历史帧（age={entry['age_s']:.3f}s）")
        path = resolve_lidar_path(raw_root, info["lidar_path"])
        raw = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, 5)
        xyz = np.asarray(raw[:, :3], dtype=np.float64)
        total += len(xyz)
        if len(xyz):
            moved = np.asarray(previous_coordinates(xyz, info, current), dtype=np.float32)
            blocks.append(moved)
            # 帧龄用相对当前帧的累计值（诊断看的是「多旧」），配准仍用该帧自身的位姿
            age = float(entry.get("age_total_s", entry["age_s"]))
            ages.append(np.full(len(moved), age, dtype=np.float32))
    if not blocks:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.float32), total
    points = np.concatenate(blocks, axis=0)
    ages = np.concatenate(ages, axis=0)
    if len(points) > int(max_points):
        stride = int(np.ceil(len(points) / int(max_points)))
        keep = np.arange(0, len(points), stride)[:int(max_points)]
        points, ages = points[keep], ages[keep]
    return points, ages, total


# ---------------------------------------------------------------- 增强 ⇄ 未增强 的对应
def fit_affine(raw_xyz, aug_xyz):
    """最小二乘拟合 `raw → aug` 的仿射（M 3×3, t 3）；返回 (M, t, rms_m)。

    上游三维增强是绕原点的旋转/均匀缩放/翻转/平动（Mix3D 不改坐标也不改点序，见
    `scan_neighborhood` 与 `pointcept/datasets/utils.py`），因此仿射对该点序是精确的；
    逐点抖动（σ=0.005 m、clip 0.02 m）只留下毫米级残差，写进 `rms_m` 供核对。
    """
    raw = np.asarray(raw_xyz, dtype=np.float64)
    aug = np.asarray(aug_xyz, dtype=np.float64)
    if raw.shape != aug.shape or raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 8:
        raise ValueError(f"拟合仿射需要同形状的 ≥8 个三维对应点：{raw.shape} vs {aug.shape}")
    design = np.concatenate((raw, np.ones((len(raw), 1), dtype=np.float64)), axis=1)
    solution, *_ = np.linalg.lstsq(design, aug, rcond=None)
    matrix, offset = solution[:3].T, solution[3]
    residual = aug - (raw @ matrix.T + offset)
    return matrix, offset, float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def apply_affine(points, matrix, offset):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        return np.zeros((0, 3), dtype=np.float32)
    return (points @ np.asarray(matrix, dtype=np.float64).T
            + np.asarray(offset, dtype=np.float64)).astype(np.float32)


# ---------------------------------------------------------------- 体素与射线
class VoxelIndex:
    """占据体素编号：`codes` 是整数格坐标，`keys` 是合成一维键（集合运算用，int64 不溢出）。"""

    def __init__(self, voxel, span):
        self.voxel = float(voxel)
        self.span = int(span)
        self.base = 2 * self.span + 3

    @classmethod
    def covering(cls, points, voxel, reach=None, extra=2):
        """按点云与（可选）最远量程确定格坐标范围，保证编码不越界。"""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        largest = float(np.max(np.abs(points))) if len(points) else 0.0
        if reach is not None:
            largest = max(largest, float(reach))
        return cls(voxel, int(np.ceil(largest / float(voxel))) + int(extra))

    def codes(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            return np.zeros((0, 3), dtype=np.int64)
        return np.floor(points / self.voxel).astype(np.int64)

    def keys(self, codes):
        shifted = np.asarray(codes, dtype=np.int64) + self.span
        return (shifted[..., 0] * self.base + shifted[..., 1]) * self.base + shifted[..., 2]

    def keys_of(self, points):
        return self.keys(self.codes(points))

    def centers(self, codes):
        return (np.asarray(codes, dtype=np.float64).reshape(-1, 3) + 0.5) * self.voxel

    def decode(self, keys):
        """一维键 → 格坐标（与 `keys` 互逆）。"""
        flat = np.asarray(keys, dtype=np.int64).reshape(-1)
        if not len(flat):
            return np.zeros((0, 3), dtype=np.int64)
        z = flat % self.base
        y = (flat // self.base) % self.base
        x = flat // (self.base * self.base)
        return np.stack((x, y, z), axis=-1) - self.span


def unique_voxels(index, keys):
    """按键去重，返回 (唯一键升序, 对应格坐标)。"""
    flat = np.asarray(keys, dtype=np.int64).reshape(-1)
    if not len(flat):
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    codes = index.decode(flat)
    order = np.argsort(flat, kind="stable")
    ordered = flat[order]
    first = np.ones(len(ordered), dtype=bool)
    first[1:] = ordered[1:] != ordered[:-1]
    return ordered[first], codes[order][first]


def _contains(sorted_keys, keys):
    """`keys` 的每个元素是否落在升序的 `sorted_keys` 里（二分，不排序大数组）。"""
    sorted_keys = np.asarray(sorted_keys, dtype=np.int64).reshape(-1)
    flat = np.asarray(keys, dtype=np.int64).reshape(-1)
    if not len(sorted_keys):
        return np.zeros(flat.shape, dtype=bool)
    if len(sorted_keys) > 1 and not bool(np.all(sorted_keys[1:] >= sorted_keys[:-1])):
        sorted_keys = np.sort(sorted_keys)          # 传进来不是升序就先排序（防御性）
    position = np.searchsorted(sorted_keys, flat)
    clipped = np.minimum(position, len(sorted_keys) - 1)
    return (position < len(sorted_keys)) & (sorted_keys[clipped] == flat)


def sample_rays(coord_aug, rng, settings):
    """射线方向 = 已观测代表点的方向（射向传感器真正看过的方向）；按固定 RNG 抽样。

    独立成函数是为了让冒烟能用同一入口重算（不复制内部采样逻辑）。
    """
    coord_aug = np.asarray(coord_aug, dtype=np.float32).reshape(-1, 3)
    rows = rng.integers(0, len(coord_aug), size=int(settings["ray_count"]))
    rays = coord_aug[rows].astype(np.float64)
    norms = np.linalg.norm(rays, axis=1)
    directions = np.zeros_like(rays)
    good = norms > settings["voxel_m"]
    directions[good] = rays[good] / norms[good, None]
    if not good.any():
        directions = np.tile(np.array([[1.0, 0.0, 0.0]]), (len(rays), 1))
    return directions


def ray_march(index, origin, directions, occupied_keys, settings):
    """从原点沿已观测方向步进：返回 (free, hit, shadow, deep) 四个**未去重**键数组。

    - `free`  ：命中体素之前的格子再退 `free_margin_voxels` 格 → 已知空（负例池）；
    - `hit`   ：第一个被占据的格子 → 本帧已观测；
    - `shadow`：命中之后 1..`shadow_depth_voxels` 格 → 遮挡阴影（`self` 的正例池）；
    - `deep`  ：命中之后更深处 → 未知（不进损失）。

    没有命中的射线整条都算已知空（视线到量程尽头都没有遮挡）。
    """
    steps = int(settings["ray_steps"])
    margin = int(settings["free_margin_voxels"])
    depth = int(settings["shadow_depth_voxels"])
    directions = np.asarray(directions, dtype=np.float32).reshape(-1, 3)
    distances = (np.arange(1, steps + 1, dtype=np.float32) * index.voxel).reshape(1, -1, 1)
    positions = (np.asarray(origin, dtype=np.float32).reshape(1, 1, 3)
                 + directions[:, None, :] * distances)                       # (R, K, 3)
    keys = index.keys_of(positions.reshape(-1, 3)).reshape(len(directions), steps)
    occupied_keys = np.asarray(occupied_keys, dtype=np.int64)
    # 命中判定：排序键上二分（比 np.isin 少一次大数组排序）
    occupied = _contains(occupied_keys, keys).reshape(len(directions), steps)
    hit_any = occupied.any(axis=1)
    first = np.where(hit_any, occupied.argmax(axis=1), steps)               # 无命中 → steps
    raster = np.arange(steps)[None, :]
    free_mask = raster < np.maximum(first - margin, 0)[:, None]
    hit_mask = hit_any[:, None] & (raster == first[:, None])
    shadow_mask = (hit_any[:, None] & (raster > first[:, None])
                   & (raster <= first[:, None] + depth))
    deep_mask = hit_any[:, None] & (raster > first[:, None] + depth)
    return {"free": keys[free_mask], "hit": keys[hit_mask],
            "shadow": keys[shadow_mask], "deep": keys[deep_mask]}


# ---------------------------------------------------------------- 目标构造
def _set_difference(keys, *others):
    keys = np.asarray(keys, dtype=np.int64).reshape(-1)
    for other in others:
        other = np.asarray(other, dtype=np.int64).reshape(-1)
        if len(keys) and len(other):
            keys = keys[~np.isin(keys, other)]
    return keys


def _intersection(keys, other):
    keys = np.asarray(keys, dtype=np.int64).reshape(-1)
    other = np.asarray(other, dtype=np.int64).reshape(-1)
    if not len(keys) or not len(other):
        return np.zeros(0, dtype=np.int64)
    return keys[np.isin(keys, other)]


def dynamic_tags(index, query_xyz, labeled_xyz, labeled_class, settings):
    """按当前帧类别近似给查询打动态/静态标签；最近标注点超半径或无标注 → unclassified。"""
    tags = np.full(len(query_xyz), UNCLASSIFIED, dtype=np.int8)
    if not len(query_xyz) or not len(labeled_xyz):
        return tags
    if cKDTree is None:
        raise SystemExit("需要 scipy（cKDTree）来给查询打动态标签")
    tree = cKDTree(np.asarray(labeled_xyz, dtype=np.float64))
    distance, position = tree.query(np.asarray(query_xyz, dtype=np.float64),
                                    distance_upper_bound=float(settings["tag_radius_m"]))
    found = np.isfinite(distance)
    if not found.any():
        return tags
    classes = np.asarray(labeled_class, dtype=np.int64)[np.asarray(position)[found]]
    dynamic = np.isin(classes, np.asarray(settings["dynamic_indices"], dtype=np.int64))
    tags[found] = np.where(dynamic, DYNAMIC, STATIC).astype(np.int8)
    return tags


class QueryPool:
    """查询池（已知空 / 遮挡阴影 / 拖影体素）：KD 树只建一次，供排序与最近查询共用。

    池子超过 `POOL_LIMIT` 时按固定步长抽稀（确定性）：最近体素只需近似，
    抽稀能把每帧的 KD 树开销限制住。
    """

    POOL_LIMIT = 20000

    def __init__(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
        if len(xyz) > self.POOL_LIMIT:
            step = int(np.ceil(len(xyz) / self.POOL_LIMIT))
            xyz = xyz[::step][:self.POOL_LIMIT]
        self.xyz = np.ascontiguousarray(xyz)
        if len(self.xyz) and cKDTree is None:
            raise SystemExit("需要 scipy（cKDTree）来把查询挂到最近的代表点")
        self.tree = cKDTree(self.xyz.astype(np.float64)) if len(self.xyz) else None

    def __len__(self):
        return len(self.xyz)

    def anchor_order(self, coord_aug, rng):
        """代表点按「到最近池体素的距离」升序排（同距离用固定 RNG 打破），rel 因此尽量小。"""
        count = len(coord_aug)
        if self.tree is None:
            return np.arange(count, dtype=np.int64)
        distance, _ = self.tree.query(np.asarray(coord_aug, dtype=np.float64))
        distance = np.where(np.isfinite(distance), distance, np.inf)
        return np.lexsort((rng.random(count), distance)).astype(np.int64)

    def nearest(self, anchor_xyz):
        """每个锚点找最近的池体素中心；返回 (查询坐标 (A,3), 命中掩码 (A,))。"""
        anchors = np.asarray(anchor_xyz, dtype=np.float64).reshape(-1, 3)
        if self.tree is None or not len(anchors):
            return (np.zeros((len(anchors), 3), dtype=np.float32),
                    np.zeros(len(anchors), dtype=bool))
        distance, position = self.tree.query(anchors)
        found = np.isfinite(distance)
        queries = np.zeros((len(anchors), 3), dtype=np.float32)
        queries[found] = self.xyz[np.asarray(position)[found]]
        return queries, found


def build_targets(coord_aug, raw_xyz, label, settings, method, rng, history_points=None,
                  history_stats=None):
    """按方法构造逐点查询与标签；返回 (点级数组 dict, 统计 dict)。

    - `coord_aug`：增强 + 5 cm 网格采样后的代表点坐标（米，当前帧自车坐标系）；
    - `raw_xyz`  ：同一批代表点**未做三维增强**的坐标（同点序，用于还原增强变换与传感器原点）；
    - `label`    ：代表点语义标签（-1 = 未标注）；
    - `history_points`：已配准到当前帧自车坐标系（未增强）的历史占据点，`history` 组必需；
    - `rng`      ：`np.random.Generator`，由 (seed, epoch, index) 派生，固定查询数与采样。
    """
    coord_aug = np.asarray(coord_aug, dtype=np.float32).reshape(-1, 3)
    raw_xyz = np.asarray(raw_xyz, dtype=np.float32).reshape(-1, 3)
    label = np.asarray(label).reshape(-1)
    if len(coord_aug) != len(raw_xyz) or len(coord_aug) != len(label):
        raise RuntimeError(f"代表点坐标/未增强坐标/标签行数不一致："
                           f"{len(coord_aug)} / {len(raw_xyz)} / {len(label)}")
    if not len(coord_aug):
        raise RuntimeError("空帧：没有代表点，无法构造占据查询")
    if method not in METHODS:
        raise SystemExit(f"未知方法 {method}（可选 {METHODS}）")
    if "dynamic_indices" not in settings:
        raise SystemExit("settings 还没有动态/静态类别下标：先按 record.CLASS_NAMES 调用 "
                         "with_class_indices(settings, class_names)")
    if method in HISTORY_METHODS and history_points is None:
        raise RuntimeError("history 组必须提供历史帧点；缺数据时报错，不静默退化成 self")

    matrix, offset, rms = fit_affine(raw_xyz, coord_aug)      # raw → aug（含原点平移）
    origin = np.asarray(offset, dtype=np.float64)             # 传感器原点在增强后坐标中的位置
    past_aug = np.zeros((0, 3), dtype=np.float32)
    if method in HISTORY_METHODS and len(history_points):
        past_aug = apply_affine(history_points, matrix, offset)

    stacked = np.concatenate((coord_aug, past_aug)) if len(past_aug) else coord_aug
    index = VoxelIndex.covering(stacked, settings["voxel_m"],
                                reach=float(np.linalg.norm(origin)) + settings["max_range_m"],
                                extra=4)
    occupied_keys, occupied_codes = unique_voxels(index, index.keys_of(coord_aug))

    count = len(coord_aug)
    marched = ray_march(index, origin, sample_rays(coord_aug, rng, settings), occupied_keys,
                        settings)
    free_keys, free_codes = unique_voxels(index, marched["free"])
    shadow_keys, shadow_codes = unique_voxels(index, marched["shadow"])

    free_keys = _set_difference(free_keys, occupied_keys)
    shadow_keys = _set_difference(shadow_keys, occupied_keys, free_keys)
    free_codes = index.decode(free_keys)
    shadow_codes = index.decode(shadow_keys)

    history_keys = np.zeros(0, dtype=np.int64)
    vacated_keys = np.zeros(0, dtype=np.int64)
    if method in HISTORY_METHODS:
        history_keys, _ = unique_voxels(index, index.keys_of(past_aug))
        # 历史先说占据、本帧既未观测也未判空 → 正例（本帧判空的另算拖影探针，自由空间优先）
        positive_keys = _set_difference(history_keys, occupied_keys, free_keys)
        vacated_keys = _set_difference(_intersection(history_keys, free_keys), occupied_keys)
    else:
        positive_keys = _set_difference(shadow_keys, occupied_keys)
    positive_codes = index.decode(positive_keys)
    vacated_codes = index.decode(vacated_keys)

    positive_pool = QueryPool(index.centers(positive_codes))
    negative_pool = QueryPool(index.centers(free_codes))
    probe_pool = QueryPool(index.centers(vacated_codes))
    negative_codes = free_codes

    # 固定查询数 + 固定正负比；锚点取不重复的代表点，查询 = 该锚点最近的池体素中心
    wanted = min(int(settings["queries_per_frame"]), count)
    want_positive = int(round(wanted * float(settings["positive_ratio"])))
    want_negative = wanted - want_positive
    if len(positive_pool) < want_positive:
        want_negative = min(len(negative_pool), wanted - len(positive_pool))
        want_positive = min(len(positive_pool), wanted - want_negative)
    if len(negative_pool) < want_negative:
        want_positive = min(len(positive_pool), wanted - len(negative_pool))
        want_negative = min(len(negative_pool), wanted - want_positive)
    want_probe = min(int(settings["probe_queries_per_frame"]), len(probe_pool),
                     max(0, count - want_positive - want_negative))

    anchor_rows, query_xyz, labels, valids, probes = [], [], [], [], []
    used = np.zeros(count, dtype=bool)

    def take(pool, count_wanted, label_value, probe_value, valid_value):
        if count_wanted <= 0 or not len(pool):
            return 0
        rows = pool.anchor_order(coord_aug, rng)
        rows = rows[~used[rows]][:count_wanted]      # 正例/负例/探针之间锚点不重复
        if not len(rows):
            return 0
        found_xyz, found = pool.nearest(coord_aug[rows])
        if not found.any():
            return 0
        rows = rows[found]
        used[rows] = True
        anchor_rows.append(rows)
        query_xyz.append(found_xyz[found])
        labels.append(np.full(len(rows), float(label_value), dtype=np.float32))
        valids.append(np.full(len(rows), bool(valid_value), dtype=bool))
        probes.append(np.full(len(rows), int(probe_value), dtype=np.int8))
        return int(len(rows))

    positives = take(positive_pool, want_positive, 1.0, PROBE_TRAIN, True)
    negatives = take(negative_pool, want_negative, 0.0, PROBE_TRAIN, True)
    probes_taken = take(probe_pool, want_probe, 0.0, PROBE_STATIC, False)

    arrays = {
        MASK_KEY: np.zeros(count, dtype=bool),
        REL_KEY: np.zeros((count, 3), dtype=np.float32),
        LABEL_KEY: np.zeros(count, dtype=np.float32),
        VALID_KEY: np.zeros(count, dtype=bool),
        PROBE_KEY: np.zeros(count, dtype=np.int8),
        DYN_KEY: np.full(count, UNCLASSIFIED, dtype=np.int8),
    }
    probe_dynamic = probe_static = 0
    if anchor_rows:
        rows = np.concatenate(anchor_rows).astype(np.int64)
        queries = np.concatenate(query_xyz).astype(np.float32)
        tags = np.full(len(rows), UNCLASSIFIED, dtype=np.int8)
        labeled = label >= 0
        if labeled.any():
            tags = dynamic_tags(index, queries, coord_aug[labeled], label[labeled], settings)
        kinds = np.concatenate(probes)
        is_probe = kinds != PROBE_TRAIN
        kinds = np.where(is_probe & (tags == DYNAMIC), PROBE_DYNAMIC,
                         np.where(is_probe, PROBE_STATIC, PROBE_TRAIN)).astype(np.int8)
        arrays[MASK_KEY][rows] = True
        arrays[REL_KEY][rows] = queries - coord_aug[rows]
        arrays[LABEL_KEY][rows] = np.concatenate(labels)
        arrays[VALID_KEY][rows] = np.concatenate(valids)
        arrays[PROBE_KEY][rows] = kinds
        arrays[DYN_KEY][rows] = tags
        probe_dynamic = int(((kinds == PROBE_DYNAMIC)).sum())
        probe_static = int(((kinds == PROBE_STATIC)).sum())

    query_count = positives + negatives
    lost = int(want_positive - positives) + int(want_negative - negatives)
    # 未知占比按**射线样本**估计（深层样本按固定步长降采样，避免几万×几百格的去重开销）：
    # 一条射线样本只可能是 已知空 / 命中 / 已知被遮挡(self) / 历史占据(history) / 未知。
    free_samples = len(marched["free"])
    hit_samples = len(marched["hit"])
    unobserved = np.concatenate((marched["shadow"], marched["deep"]))
    marched_total = free_samples + hit_samples + len(unobserved)
    if method in HISTORY_METHODS and len(unobserved):
        stride = max(1, int(np.ceil(len(unobserved) / UNKNOWN_ESTIMATE_SAMPLES)))
        probe_keys = unobserved[::stride]
        positive_samples = float(np.isin(probe_keys, history_keys).sum()) * (len(unobserved)
                                                                            / len(probe_keys))
        positive_samples = min(positive_samples, float(len(unobserved)))
    else:
        positive_samples = float(len(marched["shadow"]))
    unknown_samples = max(marched_total - free_samples - hit_samples - positive_samples, 0.0)
    unknown_ratio = unknown_samples / max(marched_total, 1)
    query_tags = arrays[DYN_KEY][arrays[MASK_KEY] & (arrays[PROBE_KEY] == PROBE_TRAIN)]
    rel_norms = np.linalg.norm(arrays[REL_KEY][arrays[MASK_KEY]], axis=1)
    stats = {
        "method": method,
        "query_count": query_count,
        "positive": int(positives),
        "negative": int(negatives),
        "probe": int(probes_taken),
        "rel_mean_m": float(rel_norms.mean()) if len(rel_norms) else None,
        "rel_p95_m": float(np.percentile(rel_norms, 95)) if len(rel_norms) else None,
        "lost_queries": lost,
        "observed_voxels": int(len(occupied_codes)),
        "free_voxels": int(len(free_codes)),
        "shadow_voxels": int(len(shadow_codes)),
        "positive_voxels": int(len(positive_codes)),
        "marched_samples": int(marched_total),
        "unknown_samples": int(round(unknown_samples)),
        "unknown_ratio": float(unknown_ratio),
        "history_voxels": int(len(history_keys)),
        "vacated_voxels": int(len(vacated_codes)),
        "dynamic_queries": int((query_tags == DYNAMIC).sum()),
        "static_queries": int((query_tags == STATIC).sum()),
        "unclassified_queries": int((query_tags == UNCLASSIFIED).sum()),
        "probe_dynamic": int(probe_dynamic),
        "probe_static": int(probe_static),
        "affine_rms_m": float(rms),
        "origin_norm_m": float(np.linalg.norm(origin)),
    }
    if history_stats:
        for key, value in history_stats.items():
            stats.setdefault(key, value)
    return arrays, stats


# ---------------------------------------------------------------- 数据侧接线
def register_occupancy_keys(split):
    """把未增强坐标登记进该 split 的 `GridSample`/`Voxelize`/`Collect` 的 keys（只改 keys 元组）。"""
    steps = list(split.get("transform") or [])
    if split.get("test_mode"):
        test = split["test_cfg"]
        steps.append(test["voxelize"])
        steps += list(test.get("post_transform") or [])
    hits = {"GridSample": 0, "Voxelize": 0, "Collect": 0}
    for step in steps:
        kind = str(step.get("type"))
        if kind not in hits:
            continue
        existing = tuple(step.get("keys", ()))
        step["keys"] = tuple(dict.fromkeys((*existing, RAW_KEY)))
        hits[kind] += 1
    if not (hits["GridSample"] or hits["Voxelize"]):
        raise ValueError(f"该 split 的变换链里没有 GridSample/Voxelize，无法承载未增强坐标：{hits}")
    return hits


class RawOccupancyFields:
    """包装 `dataset.get_data`：在三维增强之前挂上未增强坐标（同 `RawScanFields` 的做法）。"""

    def __init__(self):
        self.dataset = None
        self.original = None

    def install(self, dataset):
        if not hasattr(dataset, "get_data"):
            raise SystemExit("数据集没有 get_data：无法在三维增强前挂未增强坐标")
        if self.original is not None:
            raise SystemExit("RawOccupancyFields 已安装过，拒绝重复安装")
        self.dataset = dataset
        self.original = dataset.get_data
        dataset.get_data = self.get_data
        return dataset

    def get_data(self, index):
        raw = self.original(index)
        xyz = np.asarray(raw["coord"]).reshape(-1, 3)
        raw[RAW_KEY] = np.ascontiguousarray(xyz, dtype=np.float32)
        return raw


class HistoryReader:
    """历史帧读取器（迟建）：`sample.json` + `data_list` 索引 → 过去 `hops` 帧配准点。

    配对与配准分别复用 `phase4_data.previous_in_scene` 与 `view_coverage.previous_coordinates`；
    只读 `PastFrameReader` 出现过的键，缺键直接报错。
    """

    def __init__(self, dataset, raw_root, settings, sample_json):
        self.dataset = dataset
        self.raw_root = str(raw_root)
        self.settings = settings
        self.sample_json = Path(sample_json) if sample_json else None
        self.by_sample = None
        self.metadata = None

    def _prepare(self):
        if self.metadata is not None:
            return
        from pointcloud_lab.common import read_json
        if self.sample_json is None or not Path(self.sample_json).is_file():
            raise SystemExit("history 组需要 nuScenes sample.json（paths.nuscenes_samples 或 "
                             f"raw_root/v1.0-trainval/sample.json），实际：{self.sample_json}")
        self.metadata = {str(sample["token"]): sample for sample in read_json(self.sample_json)}
        self.by_sample = {str(info["token"]): info for info in self.dataset.data_list}

    def __call__(self, index):
        self._prepare()
        info = self.dataset.data_list[index % len(self.dataset.data_list)]
        for key in ("token", "prev", "timestamp", "lidar_path"):
            _require(info, key, "当前帧 data_list")
        chain = history_chain(info, self.by_sample, self.metadata,
                              self.settings["hops"], self.settings["max_age_s"])
        points, ages, total = read_history_points(chain, info, self.raw_root,
                                                  self.settings["max_points"])
        return {"points": points, "ages": ages, "frames": len(chain), "points_total": total,
                "hop_ages": [float(entry["age_s"]) for entry in chain],
                "nearest_age_s": float(chain[0]["age_s"]) if chain else float("nan")}


class OccupancyDataset:
    """网格采样之后、Mix3D 之前构造占据目标，并把查询挂到最近的 5 cm 代表点上。

    处在 `dataset` 与 `pipeline.PairedDataset` 之间（同 `scan_neighborhood.ScanDataset` 的位置），
    因此每帧的射线/遮挡/历史配准都在**未混合**的单帧上完成；Mix3D 只合并 `offset`、不改点序，
    逐点查询键随点一起被拼接，不需要在混合后再推断帧号。
    """

    def __init__(self, dataset, *, method, settings, seed, epoch_value=None, history_reader=None,
                 stream=7717):
        self.dataset = dataset
        self.method = method
        self.settings = settings
        self.seed = int(seed)
        self.epoch_value = epoch_value
        self.history_reader = history_reader
        self.stream = int(stream)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        import time

        pipeline = _base_pipeline()
        sample = dict(self.dataset[index])
        raw_xyz = sample.pop(RAW_KEY, None)
        if raw_xyz is None:
            raise RuntimeError(
                f"样本缺少 {RAW_KEY}：确认 register_occupancy_keys 已登记该 split 的 "
                "GridSample/Collect keys，且 RawOccupancyFields 已装在 get_data 之前")
        coord = np.asarray(sample["coord"], dtype=np.float32).reshape(-1, 3)
        label = np.asarray(sample.get("segment", -np.ones(len(coord)))).reshape(-1)
        epoch = int(self.epoch_value.value) if self.epoch_value is not None else 0
        rng = np.random.default_rng(pipeline.sample_seed(self.seed, epoch, index, self.stream))
        history_points, history_stats = None, {}
        if self.method in HISTORY_METHODS:
            if self.history_reader is None:
                raise RuntimeError("history 组缺少历史读取器（raw_root/sample.json 未配置）")
            started = time.perf_counter()
            loaded = self.history_reader(index)
            history_points = loaded["points"]
            history_stats = {"history_frames": int(loaded["frames"]),
                             "history_points": int(len(loaded["points"])),
                             "history_points_total": int(loaded["points_total"]),
                             "history_seconds": float(time.perf_counter() - started),
                             "history_nearest_age_s": float(loaded["nearest_age_s"])}
        arrays, stats = build_targets(coord, np.asarray(raw_xyz, dtype=np.float32), label,
                                      self.settings, self.method, rng,
                                      history_points=history_points,
                                      history_stats=history_stats)
        for key in POINT_KEYS:
            sample[key] = torch.from_numpy(arrays[key])
        sample[STATS_KEY] = stats
        return sample


class OccupancyCollator:
    """底座 collate + 占据键：上游 collate 只认得它自己的键，因此先取出、后按批顺序拼回。"""

    def __init__(self, original, mix_probability, seed):
        pipeline = _base_pipeline()
        self._base = pipeline.PairedCollator(original, mix_probability, seed)
        self._pack = pipeline.pack

    def __call__(self, batch):
        removed = {key: [item.pop(key) for item in batch] for key in POINT_KEYS}
        stats = [item.pop(STATS_KEY) for item in batch]
        packed = self._base(batch)
        for key, values in removed.items():
            packed.payload[key] = self._pack(
                torch.cat([torch.as_tensor(value) for value in values], dim=0))
        packed.payload[STATS_KEY] = stats
        return packed


def aggregate_stats(stats_list):
    """把一批 / 一轮的逐帧统计聚合成可记录的均值与合计。"""
    if not stats_list:
        return {"frames": 0}
    total = {"frames": len(stats_list)}
    sums = ("query_count", "positive", "negative", "probe", "lost_queries", "observed_voxels",
            "free_voxels", "shadow_voxels", "positive_voxels", "marched_samples",
            "unknown_samples", "history_voxels", "vacated_voxels", "dynamic_queries",
            "static_queries",
            "unclassified_queries", "probe_dynamic", "probe_static", "history_frames",
            "history_points", "history_points_total")
    for key in sums:
        if key in stats_list[0]:
            total[key] = int(sum(int(entry.get(key, 0) or 0) for entry in stats_list))
    means = ("unknown_ratio", "affine_rms_m", "origin_norm_m", "history_seconds",
             "history_nearest_age_s", "rel_mean_m", "rel_p95_m")
    for key in means:
        values = [float(entry[key]) for entry in stats_list
                  if entry.get(key) is not None and np.isfinite(float(entry[key]))]
        total[key] = float(np.mean(values)) if values else None
    if total.get("query_count"):
        total["positive_ratio_actual"] = total["positive"] / total["query_count"]
    return total


def merge_stats(entries):
    """合并若干 `aggregate_stats` 结果（整数键求和、浮点键按帧数加权平均）。"""
    entries = [entry for entry in entries if entry and entry.get("frames")]
    if not entries:
        return {"frames": 0}
    merged = {"frames": int(sum(entry["frames"] for entry in entries))}
    for key in entries[0]:
        if key == "frames":
            continue
        values = [entry[key] for entry in entries if entry.get(key) is not None]
        if not values:
            continue
        if all(isinstance(value, (int, np.integer)) for value in values):
            merged[key] = int(sum(int(value) for value in values))
        else:
            weights = np.asarray([entry["frames"] for entry in entries
                                  if entry.get(key) is not None], dtype=np.float64)
            numbers = np.asarray([float(value) for value in values], dtype=np.float64)
            merged[key] = float((numbers * weights).sum() / max(weights.sum(), 1.0))
    if merged.get("query_count"):
        merged["positive_ratio_actual"] = merged["positive"] / merged["query_count"]
    return merged


# ---------------------------------------------------------------- 占据头
class OccupancyHead(nn.Module):
    """代表点特征 + 查询坐标编码 → 占据 logit（`self`/`history` 共用同一结构）。"""

    def __init__(self, feature_channels, hidden=128, query_channels=QUERY_ENCODING,
                 zero_init_output=True):
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.hidden = int(hidden)
        self.query_channels = int(query_channels)
        wide = max(self.hidden // 2, 8)
        self.trunk = nn.Sequential(
            nn.Linear(self.feature_channels + self.query_channels, self.hidden), nn.GELU(),
            nn.Linear(self.hidden, wide), nn.GELU())
        self.out = nn.Linear(wide, 1)
        if zero_init_output:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, features, query):
        """`features` (Q,C)、`query` (Q,5)；小网络强制 float32（偏移是厘米级小量）。"""
        if features.shape[-1] != self.feature_channels:
            raise RuntimeError(f"代表点特征通道 {features.shape[-1]} 与占据头登记值 "
                               f"{self.feature_channels} 不一致")
        if query.shape[-1] != self.query_channels:
            raise RuntimeError(f"查询编码维度 {query.shape[-1]} 与登记值 {self.query_channels} "
                               "不一致")
        with torch.autocast(features.device.type, enabled=False):
            hidden = self.trunk(torch.cat((features.float(), query.float()), dim=-1))
            return self.out(hidden).squeeze(-1)


def head_parameter_count(feature_channels, hidden=128, query_channels=QUERY_ENCODING):
    """解析式参数量（供冒烟与记录交叉核对）。"""
    wide = max(int(hidden) // 2, 8)
    return ((int(feature_channels) + int(query_channels)) * int(hidden) + int(hidden)
            + int(hidden) * wide + wide + wide + 1)


def find_feature_module(model, name_hint="seg_head"):
    """找承接解码后代表点特征的子模块：优先名字以 `name_hint` 结尾的模块。"""
    found = [(name, module) for name, module in model.named_modules()
             if name.split(".")[-1] == name_hint]
    if not found:
        raise SystemExit(f"模型里找不到 `{name_hint}` 模块：占据头的输入是解码后的代表点特征，"
                         "上游 `DefaultSegmentorV2` 结构未在本机核对（README「未验证」第 1 条）")
    return found[0]


def feature_channels_of(module):
    """从 `seg_head` 推断输入通道；推断不出来返回 None（由协议登记值兜底）。"""
    if isinstance(module, nn.Linear):
        return int(module.in_features)
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            return int(layer.in_features)
    return None


def query_encoding(rel, query_xyz, anchor_xyz, settings):
    """查询坐标编码：相对偏移/体素（3）+ 查询量程/最大量程 + 代表点量程/最大量程。"""
    scale = 1.0 / float(settings["voxel_m"])
    reach = 1.0 / max(float(settings["max_range_m"]), 1e-6)
    return torch.cat((rel * scale,
                      (query_xyz.norm(dim=-1) * reach).unsqueeze(-1),
                      (anchor_xyz.norm(dim=-1) * reach).unsqueeze(-1)), dim=-1)


def weighted_bce(logits, label, valid):
    """占据 BCE（原值）：只在 `valid` 的查询上算，未知空间不当负例。返回 (scalar, count)。"""
    mask = valid.bool().reshape(-1)
    select = torch.nonzero(mask).flatten()
    if not select.numel():
        return logits.reshape(-1).sum() * 0.0, 0
    return F.binary_cross_entropy_with_logits(logits.reshape(-1)[select],
                                              label.reshape(-1)[select].float()), int(select.numel())


def _empty_statistics():
    return {"frames": 0, "frames_with_queries": 0, "queries": 0, "positive": 0, "negative": 0,
            "bce_sum": 0.0, "bce_count": 0,
            "dynamic": {"queries": 0, "positive": 0, "bce_sum": 0.0, "bce_count": 0},
            "static": {"queries": 0, "positive": 0, "bce_sum": 0.0, "bce_count": 0},
            "unclassified": {"queries": 0, "positive": 0, "bce_sum": 0.0, "bce_count": 0},
            "probe": {"queries": 0, "occupied": 0, "dynamic_queries": 0, "dynamic_occupied": 0,
                      "static_queries": 0, "static_occupied": 0}}


def occupancy_forward(head, features, coord, data, settings):
    """占据头的训练期前向 + 诊断（不参与推理）。返回 (loss_raw 或 None, report)。"""
    select = torch.nonzero(data[MASK_KEY].bool().reshape(-1)).flatten()
    report = {"queries": 0, "positive": 0, "negative": 0, "valid": 0, "bce_raw": None,
              "bce_weighted": 0.0, "dynamic": {}, "static": {}, "unclassified": {},
              "probe": {}}
    if not select.numel():
        return None, report
    if int(features.shape[0]) != int(coord.shape[0]):
        raise RuntimeError(f"代表点特征 {int(features.shape[0])} 行与输入点 "
                           f"{int(coord.shape[0])} 行不一致：占据头要求逐点对齐"
                           "（README「未验证」第 1 条）")
    rel = data[REL_KEY][select].float()
    label = data[LABEL_KEY][select].float()
    valid = data[VALID_KEY][select].bool()
    probe = data[PROBE_KEY][select].long()
    tag = data[DYN_KEY][select].long()
    anchor = coord[select].float()
    query_xyz = anchor + rel
    logits = head(features[select].float(), query_encoding(rel, query_xyz, anchor, settings))

    train_rows = probe == PROBE_TRAIN
    reported = {}
    with torch.no_grad():
        detached = logits.detach()
        probability = torch.sigmoid(detached)
        reported = {
            "queries": int(train_rows.sum()),
            "positive": int((label[train_rows] > 0.5).sum()),
            "negative": int((label[train_rows] <= 0.5).sum()),
            "valid": int((valid & train_rows).sum()),
        }
    loss, count = weighted_bce(logits, label, valid & train_rows)
    with torch.no_grad():
        report.update(reported)
        report["bce_raw"] = float(loss) if count else None
        report["bce_weighted"] = (float(settings["bce_weight"]) * report["bce_raw"]
                                  if report["bce_raw"] is not None else 0.0)
        for name, value in (("dynamic", DYNAMIC), ("static", STATIC),
                            ("unclassified", UNCLASSIFIED)):
            rows = train_rows & (tag == value)
            entry = {"queries": int(rows.sum()),
                     "positive": int((label[rows] > 0.5).sum()), "bce_raw": None,
                     "bce_count": 0}
            hit = valid & rows
            if hit.any():
                tag_loss, _ = weighted_bce(detached, label, hit)
                entry["bce_raw"] = float(tag_loss)
                entry["bce_count"] = int(hit.sum())
            report[name] = entry
        probe_rows = probe != PROBE_TRAIN
        report["probe"] = {
            "queries": int(probe_rows.sum()),
            "occupied": int((probability[probe_rows] > 0.5).sum()),
            "dynamic_queries": int((probe_rows & (tag == DYNAMIC)).sum()),
            "dynamic_occupied": int(((probability > 0.5) & probe_rows & (tag == DYNAMIC)).sum()),
            "static_queries": int((probe_rows & (tag == STATIC)).sum()),
            "static_occupied": int(((probability > 0.5) & probe_rows & (tag == STATIC)).sum()),
        }
    return loss, report


def _accumulate(statistics, report):
    if not report or not report.get("queries"):
        return
    statistics["frames"] += 1
    statistics["frames_with_queries"] += 1
    statistics["queries"] += int(report["queries"])
    statistics["positive"] += int(report["positive"])
    statistics["negative"] += int(report["negative"])
    if report.get("bce_raw") is not None and report.get("valid"):
        statistics["bce_sum"] += float(report["bce_raw"]) * int(report["valid"])
        statistics["bce_count"] += int(report["valid"])
    for name in ("dynamic", "static", "unclassified"):
        entry = report.get(name) or {}
        target = statistics[name]
        target["queries"] += int(entry.get("queries", 0))
        target["positive"] += int(entry.get("positive", 0))
        if entry.get("bce_raw") is not None and entry.get("bce_count"):
            target["bce_sum"] += float(entry["bce_raw"]) * int(entry["bce_count"])
            target["bce_count"] += int(entry["bce_count"])
    for key, value in (report.get("probe") or {}).items():
        statistics["probe"][key] += int(value)


def install_occupancy(model, protocol_json, method, class_names=None):
    """在 `build_model` 之后安装占据头 + 训练期附加损失；返回安装信息（入口写进 summary）。

    - 头挂成 `model.lab_occupancy_head`（进 `model.parameters()`，落在“其余参数组”0.002）；
    - 特征来自 `seg_head` 的输入（forward pre-hook），不复制骨干；
    - `model.forward` 包一层：没有占据键时**逐位等同**原模型（评测/推理路径）。
    """
    if method not in METHODS:
        raise SystemExit(f"未知方法 {method}（可选 {METHODS}）")
    settings = settings_from_protocol(protocol_json)
    if class_names is not None:
        settings = with_class_indices(settings, class_names)
    if getattr(model, "lab_occupancy", None) is not None:
        raise SystemExit("install_occupancy 已安装过，拒绝重复安装")
    name, module = find_feature_module(model)
    derived = feature_channels_of(module)
    if derived is not None and derived != settings["feature_channels"]:
        raise SystemExit(f"`{name}` 推断出的特征通道 {derived} 与协议登记 "
                         f"{settings['feature_channels']} 不一致：核对上游 base 配置的最后一层解码通道，"
                         f"把 configs/occupancy_50ep.json 的 occupancy.feature_channels 改成 {derived} "
                         "后再跑（不在代码里静默改用别的通道，否则权重与记录对不上）")
    head = OccupancyHead(settings["feature_channels"], hidden=settings["hidden"],
                         zero_init_output=settings["zero_init_output"])
    model.add_module("lab_occupancy_head", head)

    captured = {}

    def capture(module, arguments):          # forward pre-hook：拿 seg_head 的输入特征
        captured["features"] = arguments[0] if arguments else None

    handle = module.register_forward_pre_hook(capture)
    base_forward = model.forward
    statistics = _empty_statistics()

    def forward(data):
        captured["features"] = None
        result = base_forward(data)
        if not all(key in data for key in POINT_KEYS):
            result["occ"] = None
            return result
        features = captured.get("features")
        if features is None:
            raise RuntimeError(f"占据头没有捕获到 `{name}` 的输入特征："
                               "上游默认分割头被绕过或输入不是张量（README「未验证」第 1 条）")
        loss, report = occupancy_forward(head, features, data["coord"], data, settings)
        result["occ"] = report
        _accumulate(statistics, report)
        if loss is not None:
            result["loss"] = result["loss"] + float(settings["bce_weight"]) * loss
        return result

    model.forward = forward
    model.lab_occupancy = SimpleNamespace(
        method=method, treatment=treatment_for(method), settings=settings, head=head,
        feature_module=name, hook=handle, statistics=statistics, base_forward=base_forward)
    return {"method": method, "treatment": treatment_for(method), "feature_module": name,
            "settings": {key: settings[key] for key in SETTINGS_KEYS},
            "class_split": {"dynamic": list(settings["dynamic_classes"]),
                            "static": list(settings["static_classes"])},
            "head": {"feature_channels": settings["feature_channels"],
                     "hidden": settings["hidden"], "query_channels": QUERY_ENCODING,
                     "zero_init_output": settings["zero_init_output"],
                     "parameters": int(sum(p.numel() for p in head.parameters()))}}


def collect_occupancy_stats(model, reset=True):
    """汇总占据头的训练期统计（每轮写 `occ_stats.jsonl` 与 epochs.csv 用）。"""
    state = getattr(model, "lab_occupancy", None)
    if state is None:
        return None
    statistics = state.statistics
    weight = float(state.settings["bce_weight"])

    def ratio(value, total):
        return float(value) / total if total else None

    summary = {
        "method": state.method, "treatment": state.treatment, "weight": weight,
        "frames": statistics["frames"],
        "frames_with_queries": statistics["frames_with_queries"],
        "queries": statistics["queries"], "positive": statistics["positive"],
        "negative": statistics["negative"],
        "positive_ratio": ratio(statistics["positive"], statistics["queries"]),
        "bce_raw": ratio(statistics["bce_sum"], statistics["bce_count"]),
        "bce_weighted": (weight * ratio(statistics["bce_sum"], statistics["bce_count"])
                         if statistics["bce_count"] else None),
    }
    for name in ("dynamic", "static", "unclassified"):
        entry = statistics[name]
        summary[name] = {"queries": entry["queries"], "positive": entry["positive"],
                         "positive_ratio": ratio(entry["positive"], entry["queries"]),
                         "bce_raw": ratio(entry["bce_sum"], entry["bce_count"])}
    probe = statistics["probe"]
    summary["probe"] = {
        "queries": probe["queries"], "occupied": probe["occupied"],
        "occupied_rate": ratio(probe["occupied"], probe["queries"]),
        "dynamic_queries": probe["dynamic_queries"],
        "dynamic_occupied_rate": ratio(probe["dynamic_occupied"], probe["dynamic_queries"]),
        "static_queries": probe["static_queries"],
        "static_occupied_rate": ratio(probe["static_occupied"], probe["static_queries"]),
    }
    if reset:
        statistics.clear()
        statistics.update(_empty_statistics())
    return summary


OCC_EPOCH_COLUMNS = (
    "occ_method", "occ_queries", "occ_pos", "occ_neg", "occ_pos_ratio", "occ_bce_raw",
    "occ_bce_weighted", "occ_dyn_queries", "occ_dyn_pos", "occ_static_queries", "occ_static_pos",
    "occ_unclassified_queries", "occ_probe_queries", "occ_probe_occupied_rate",
    "occ_probe_dynamic_rate", "occ_probe_static_rate", "occ_unknown_ratio", "occ_history_seconds",
    "occ_history_frames", "occ_frames_with_queries")


def epoch_occupancy_row(summary, dataset_stats):
    """epochs.csv 的占据列（每轮一行；缺值写 None，不编造）。"""
    summary = summary or {}
    dataset_stats = dataset_stats or {}
    probe = summary.get("probe") or {}
    return {
        "occ_method": summary.get("method"),
        "occ_queries": summary.get("queries"),
        "occ_pos": summary.get("positive"),
        "occ_neg": summary.get("negative"),
        "occ_pos_ratio": summary.get("positive_ratio"),
        "occ_bce_raw": summary.get("bce_raw"),
        "occ_bce_weighted": summary.get("bce_weighted"),
        "occ_dyn_queries": (summary.get("dynamic") or {}).get("queries"),
        "occ_dyn_pos": (summary.get("dynamic") or {}).get("positive"),
        "occ_static_queries": (summary.get("static") or {}).get("queries"),
        "occ_static_pos": (summary.get("static") or {}).get("positive"),
        "occ_unclassified_queries": (summary.get("unclassified") or {}).get("queries"),
        "occ_probe_queries": probe.get("queries"),
        "occ_probe_occupied_rate": probe.get("occupied_rate"),
        "occ_probe_dynamic_rate": probe.get("dynamic_occupied_rate"),
        "occ_probe_static_rate": probe.get("static_occupied_rate"),
        "occ_unknown_ratio": dataset_stats.get("unknown_ratio"),
        "occ_history_seconds": dataset_stats.get("history_seconds"),
        "occ_history_frames": dataset_stats.get("history_frames"),
        "occ_frames_with_queries": summary.get("frames_with_queries"),
    }


def describe(install_info):
    """一行安装摘要（训练日志用）。"""
    head = install_info["head"]
    settings = install_info["settings"]
    return (f"method={install_info['method']} 特征来自={install_info['feature_module']} "
            f"头={settings['feature_channels']}→{head['hidden']}→1（{head['parameters']} 参数）"
            f" 查询/帧={settings['queries_per_frame']} 正比={settings['positive_ratio']} "
            f"体素={settings['voxel_m']}m BCE×{settings['bce_weight']}")
