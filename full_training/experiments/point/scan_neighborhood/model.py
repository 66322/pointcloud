"""扫描稀疏与三维近邻（`scan_neighborhood`）—— §3.4 第二行的四格实现。

研究方案见 docs/EXPERIMENT_PROPOSALS.md §3.4 第二行（"扫描稀疏和三维近邻跨物体"）。唯一结构改动
在 **32 维首阶段编码完成后、第一次池化前**（上游 f66d1da 源码里是 `backbone.enc.enc1.down`：
`SerializedPooling(32 -> 64)`；`enc0` 的 2 个 32 维块已经跑完）：

| 邻接 | 常规残差 | 分路调节 |
|---|---|---|
| 三维欧氏距离优先（`euclid`） | `e0` | `e1` |
| 回波方向角距优先（`direction`） | `s0` | `s1` |

四格共用同一套容量：`h`=中心特征、`u`=有效邻域均值；按方案 §3.4 原文，**同一 32 维投影**同时作用于
`u` 与中心输入（组内共享同一个 `32→32` 线性），随后两支**各自独立**过非线性（两个 `nn.GELU`
实例，无参数）；拼成 64 维经 `64→32` 线性加回 `h`，最后一层零初始化（每格 3136 参数）。
常规格中心输入 `h`，分路格中心输入 `h−u`（不是先拼接再一个线性）。无邻居的点残差恰为 0
（保留原特征），邻域只有自身时 `u=h`。

邻接规则（同帧内）：排除自身；三维距离 ≤ 1 m；量程差 ≤ `0.30 + 0.02 × 中心量程`；最多 8 个。
欧氏格按（距离，点号）排序；方向格按（传感器到点的单位方向夹角，距离，点号）排序。
方向来自 `coord / ‖coord‖`，**是方向近似，不能声称真实束序**（上游 `NuScenesDataset.get_data`
把 N×5 `.bin` 的第 5 列 ring 丢掉了，见 pointcept/datasets/nuscenes.py L65-69）。

原始坐标怎么来（数据侧接线）
    上游训练变换先旋转/缩放/翻转/抖动再 `GridSample`，增强后的坐标不能用于 1 m / 量程差/方向。
    因此 `RawScanFields` 包装 `dataset.get_data`（在 `transform` 之前调用），把**未做增强**的
    `coord` 与帧内原始点号挂成 `scan_raw_xyz` / `scan_raw_index`；`register_scan_keys` 只把这些键
    加进该 split 变换链里 `GridSample` / `Voxelize` / `Collect` 的 `keys`（不重写任何变换），
    于上游 `GridSample` 按 `idx_unique` / `idx_part` 采样时字段与点同步保留。
    `ScanDataset`（网格采样之后、Mix3D 之前）按帧建邻接；`join_neighbors` 在 collate 时把每帧的
    局部邻居号加上批内起始偏移 → 批内全局行号。因此训练期**不需要** Mix3D 之后再推断帧号
    （上游 Mix3D 只合并 `offset`、不改点序，见 pointcept/datasets/utils.py `point_collate_fn`）。

评测侧不依赖上面两个键：片段里直接带 `scan_raw_xyz`（同样的 `register_scan_keys`），按帧用
`scan_neighbor` 本文件的 `build_scan_neighbors` 造图，再按片段 `index` 限制到片段内。

本文件只含：邻接构建/统计、数据侧接线、四格模块、安装。上游属性都按 f66d1da 源码核对过
（README「已验证」），服务器检出是否同一版本仍需核对。
"""
import numpy as np
import torch
from torch import nn

try:                                    # scipy 缺失时只允许小规模暴力路径（自检/冒烟）
    from scipy.spatial import cKDTree
except Exception:                       # pragma: no cover - 环境缺依赖时
    cKDTree = None

TREATMENT = "scan_neighborhood"
METHODS = ("e0", "e1", "s0", "s1")
ADJACENCY_OF = {"e0": "euclid", "e1": "euclid", "s0": "direction", "s1": "direction"}
MERGE_OF = {"e0": "residual", "e1": "split", "s0": "residual", "s1": "split"}

RAW_XYZ_KEY = "scan_raw_xyz"            # 未做增强的传感器坐标（float32, N×3）
RAW_INDEX_KEY = "scan_raw_index"        # 帧内原始点号（int32, N）
NEIGHBOR_KEY = "scan_neighbor"          # 批内全局邻居行号（int64, N×K；-1 = 无邻居）

DEFAULT_RULES = {"radius_m": 1.0, "max_neighbors": 8, "range_base_m": 0.30,
                 "range_slope": 0.02}
BRUTE_FORCE_LIMIT = 2048                # 小于该点数用 O(N²) 暴力，结果与 KD 树路径逐位一致


# ---------------------------------------------------------------- 组别与规则
def treatment_for(method):
    """检查点里的 treatment 名（每个方法一个，评测按它核对权重来源）。"""
    if method not in METHODS:
        raise SystemExit(f"未知方法 {method}（可选 {METHODS}）")
    return f"{TREATMENT}_{method}"


def neighbor_rules(protocol):
    """从协议 JSON 取邻接参数并核对类型/范围（不猜缺省值）。"""
    mechanism = protocol["mechanism"]
    rules = mechanism.get("neighbor") or {}
    missing = [key for key in DEFAULT_RULES if key not in rules]
    if missing:
        raise SystemExit(f"协议 mechanism.neighbor 缺少参数：{missing}")
    values = {"radius_m": float(rules["radius_m"]),
              "max_neighbors": int(rules["max_neighbors"]),
              "range_base_m": float(rules["range_base_m"]),
              "range_slope": float(rules["range_slope"])}
    if values["radius_m"] <= 0 or values["max_neighbors"] < 1:
        raise SystemExit(f"邻接参数非法：{values}")
    if values["range_base_m"] < 0 or values["range_slope"] < 0:
        raise SystemExit(f"量程差参数非法：{values}")
    return values


def method_spec(protocol, method):
    """方法 → (邻接方式, 合并方式, 通道, 邻接规则)；与四格登记值不一致直接报错。"""
    if method not in METHODS:
        raise SystemExit(f"未知方法 {method}（可选 {METHODS}）")
    mechanism = protocol["mechanism"]
    methods = mechanism.get("methods") or {}
    if method not in methods:
        raise SystemExit(f"协议 mechanism.methods 缺少 {method}")
    spec = methods[method]
    wanted = {"adjacency": ADJACENCY_OF[method], "merge": MERGE_OF[method]}
    actual = {"adjacency": spec.get("adjacency"), "merge": spec.get("merge")}
    if actual != wanted:
        raise SystemExit(f"四格登记与代码不一致：{method} 配置={actual} 应为 {wanted}")
    channels = int(mechanism["channels"])
    if channels != 32:
        raise SystemExit(f"本方法只作用于 32 维首阶段编码，协议登记 channels={channels}")
    return {"method": method, "adjacency": wanted["adjacency"], "merge": wanted["merge"],
            "channels": channels, "rules": neighbor_rules(protocol)}


# ---------------------------------------------------------------- 邻接构建
def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _pairs_within(xyz, radius):
    """返回单帧内 (i<j) 且距离 ≤ radius 的候选对 (P,2) int64；KD 树与暴力逐位一致。"""
    count = len(xyz)
    if cKDTree is None and count > BRUTE_FORCE_LIMIT:
        raise SystemExit("需要 scipy（cKDTree）来构建邻接：点数 "
                         f"{count} > {BRUTE_FORCE_LIMIT} 且本机没有 scipy")
    if count <= BRUTE_FORCE_LIMIT or cKDTree is None:
        rows, cols = np.triu_indices(count, k=1)
        difference = xyz[rows] - xyz[cols]
        keep = np.einsum("ij,ij->i", difference, difference) <= radius * radius
        return np.stack((rows[keep], cols[keep]), axis=1).astype(np.int64)
    # query_pairs 的边界是严格小于；放大一点点后由调用方做一次精确的 ≤ radius 过滤
    pairs = cKDTree(xyz).query_pairs(r=radius * (1.0 + 1e-9), output_type="ndarray")
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def build_scan_neighbors(xyz, point_id=None, *, mode, radius_m=1.0, max_neighbors=8,
                         range_base_m=0.30, range_slope=0.02):
    """单帧邻接：返回 (N, max_neighbors) int32，`-1` 表示该槽位无邻居。

    规则（按方案 §3.4 第二行，顺序即筛选顺序）：
    1. 只在本帧内找（本函数一次一帧；调用方在网格采样后、Mix3D 之前按帧调用）；
    2. 排除自身；三维距离 ≤ `radius_m`；
    3. 量程差 `|‖x_j‖ − ‖x_i‖| ≤ range_base_m + range_slope × ‖x_i‖`（中心点的量程）；
    4. 最多 `max_neighbors` 个：`euclid` 按（距离，点号）升序；`direction` 按
       （单位方向夹角，距离，点号）升序。传感器原点上的点方向未定义，按无邻居处理。
    """
    if mode not in ("euclid", "direction"):
        raise SystemExit(f"未知邻接方式 {mode}（可选 euclid / direction）")
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    count = len(xyz)
    ids = (np.arange(count, dtype=np.int64) if point_id is None
           else np.asarray(point_id, dtype=np.int64).reshape(-1))
    if ids.shape != (count,):
        raise ValueError(f"point_id 数量 {ids.shape} 与点数 {count} 不一致")
    result = np.full((count, int(max_neighbors)), -1, dtype=np.int32)
    if count < 2:
        return result

    pairs = _pairs_within(xyz, float(radius_m))
    if not len(pairs):
        return result
    center = np.concatenate((pairs[:, 0], pairs[:, 1]))
    candidate = np.concatenate((pairs[:, 1], pairs[:, 0]))
    difference = xyz[candidate] - xyz[center]
    distance = np.sqrt(np.einsum("ij,ij->i", difference, difference))
    keep = distance <= float(radius_m)
    center, candidate, distance = center[keep], candidate[keep], distance[keep]

    ranges = np.linalg.norm(xyz, axis=1)
    center_range = ranges[center]
    tolerance = float(range_base_m) + float(range_slope) * center_range
    keep = np.abs(ranges[candidate] - center_range) <= tolerance
    # 传感器原点上的点方向未定义：既不作为中心也不作为邻居
    keep &= center_range > 1e-6
    keep &= ranges[candidate] > 1e-6
    center, candidate, distance = center[keep], candidate[keep], distance[keep]
    if not len(center):
        return result

    if mode == "direction":
        unit = xyz / np.maximum(ranges, 1e-12)[:, None]
        cosine = np.einsum("ij,ij->i", unit[center], unit[candidate]).clip(-1.0, 1.0)
        angle = np.arccos(cosine)
        order = np.lexsort((ids[candidate], distance, angle, center))
    else:
        order = np.lexsort((ids[candidate], distance, center))
    center, candidate = center[order], candidate[order]

    counts = np.bincount(center, minlength=count)
    starts = np.r_[0, np.cumsum(counts)]
    rank = np.arange(len(center)) - np.repeat(starts[:-1], counts)
    picked = rank < int(max_neighbors)
    result[center[picked], rank[picked]] = candidate[picked].astype(np.int32)
    return result


def join_neighbors(neighbors, sizes):
    """把每帧局部邻居号拼成批内全局行号（collate 用；单帧时就是原值）。

    `neighbors[i]`：(n_i, K) 的局部行号（-1 = 无邻居），`sizes[i]` = n_i。
    """
    if len(neighbors) != len(sizes):
        raise ValueError(f"邻居块数 {len(neighbors)} 与样本数 {len(sizes)} 不一致")
    blocks, offset = [], 0
    for block, size in zip(neighbors, sizes):
        local = torch.as_tensor(block).long()
        if local.dim() != 2:
            raise ValueError(f"邻居块应为二维 (n,K)，实际 {tuple(local.shape)}")
        if local.shape[0] != int(size):
            raise ValueError(f"邻居块点数 {local.shape[0]} 与样本点数 {int(size)} 不一致")
        if int(local.max()) >= int(size):
            raise ValueError(f"邻居号越界：{int(local.max())} ≥ 点数 {int(size)}")
        blocks.append(torch.where(local >= 0, local + offset, torch.full_like(local, -1)))
        offset += int(size)
    return torch.cat(blocks, dim=0) if blocks else torch.zeros((0, 0), dtype=torch.long)


def neighbor_statistics(neighbor, label=None, centers=None):
    """邻接统计：孤点率、邻居数、跨真值类别边比例（按帧/按掩码累加）。

    `neighbor`：(N,K) 帧内局部邻居号；`label`：(N,) 逐点真值（-1 忽略）；`centers`：(N,) bool
    只统计被选中的中心点（边仍按整帧邻居号取标签）。返回可直接相加的计数与比例。
    """
    neighbor = np.asarray(neighbor)
    if neighbor.ndim != 2:
        raise ValueError(f"邻居表应为二维 (N,K)，实际 {neighbor.shape}")
    rows = (np.arange(len(neighbor)) if centers is None
            else np.flatnonzero(np.asarray(centers, dtype=bool)))
    valid = neighbor[rows] >= 0
    counts = valid.sum(1)
    edges = int(valid.sum())
    stats = {
        "points": int(len(rows)),
        "points_with_neighbor": int((counts > 0).sum()),
        "points_with_neighbor_pct": (100.0 * float((counts > 0).sum()) / len(rows))
        if len(rows) else None,
        "isolated_point_pct": (100.0 * float((counts == 0).sum()) / len(rows))
        if len(rows) else None,
        "edges": edges,
        "mean_degree": float(counts.mean()) if len(rows) else None,
        "max_neighbors": int(neighbor.shape[1]),
        "labelled_edges": 0, "cross_class_edges": 0, "cross_class_edge_pct": None,
    }
    if label is not None and edges:
        labels = np.asarray(label).reshape(-1)
        center_ids = np.repeat(rows, counts)
        candidate_ids = neighbor[rows][valid]
        observed = (labels[center_ids] >= 0) & (labels[candidate_ids] >= 0)
        if observed.any():
            different = labels[center_ids] != labels[candidate_ids]
            stats["labelled_edges"] = int(observed.sum())
            stats["cross_class_edges"] = int((different & observed).sum())
            stats["cross_class_edge_pct"] = 100.0 * float((different & observed).sum()) / int(
                observed.sum())
    return stats


# ---------------------------------------------------------------- 数据侧接线
def register_scan_keys(split):
    """把原始坐标/点号登记进该 split 的 `GridSample` / `Voxelize` / `Collect` 的 keys。

    只改上游变换的 `keys` 元组（保序去重），不重写变换。test_mode 时同时处理
    `test_cfg.voxelize` 与 `test_cfg.post_transform`（初始 2.5 cm 预采样与 5 cm 分片各自是一次
    GridSample）。返回各类命中的步数，由入口写进 summary 供服务器核对。
    """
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
        step["keys"] = tuple(dict.fromkeys((*existing, RAW_XYZ_KEY, RAW_INDEX_KEY)))
        hits[kind] += 1
    if not (hits["GridSample"] or hits["Voxelize"]):
        raise ValueError(f"该 split 的变换链里没有 GridSample/Voxelize，无法承载原始坐标：{hits}")
    return hits


class RawScanFields:
    """包装 `dataset.get_data`：在三维增强之前挂上未增强坐标与帧内原始点号。

    上游 `get_data` 每个样本都重新读盘/解码，因此这里每次克隆一份 `coord` 快照；随后变换链上的
    `GridSample`/`Collect` 按登记过的 keys 同步采样，字段与点严格对齐。
    """

    def __init__(self):
        self.dataset = None
        self.original = None

    def install(self, dataset):
        if not hasattr(dataset, "get_data"):
            raise SystemExit("数据集没有 get_data：无法在三维增强前挂原始坐标")
        if self.original is not None:
            raise SystemExit("RawScanFields 已安装过，拒绝重复安装")
        self.dataset = dataset
        self.original = dataset.get_data
        dataset.get_data = self.get_data
        return dataset

    def get_data(self, index):
        raw = self.original(index)
        xyz = np.asarray(raw["coord"]).reshape(-1, 3)
        raw[RAW_XYZ_KEY] = np.ascontiguousarray(xyz, dtype=np.float32)
        raw[RAW_INDEX_KEY] = np.arange(len(xyz), dtype=np.int32)
        return raw


class ScanDataset:
    """网格采样之后、Mix3D 之前按帧建邻接，并把邻居表挂成 `scan_neighbor`。

    上游 Pipeline 的样本顺序：`dataset[index]`（增强 + 5 cm 网格采样 + Collect）→
    `pipeline.PairedDataset`（隔离 RNG）→ `pipeline.PairedCollator`（Mix3D）。本包装处在
    `dataset` 与 `PairedDataset` 之间，因此邻接对同一帧的 5 cm 代表点**在混合场景前**建立。
    """

    def __init__(self, dataset, *, mode, rules):
        self.dataset = dataset
        self.mode = mode
        self.rules = dict(rules)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = dict(self.dataset[index])
        xyz = sample.pop(RAW_XYZ_KEY, None)
        point_id = sample.pop(RAW_INDEX_KEY, None)
        if xyz is None or point_id is None:
            raise RuntimeError(
                f"样本缺少 {RAW_XYZ_KEY}/{RAW_INDEX_KEY}：确认 register_scan_keys 已登记该 split 的 "
                "GridSample/Collect keys，且 RawScanFields 已装在 get_data 之前")
        neighbor = build_scan_neighbors(_as_numpy(xyz), _as_numpy(point_id),
                                        mode=self.mode, **self.rules)
        sample[NEIGHBOR_KEY] = torch.from_numpy(neighbor)
        return sample


class ScanCollator:
    """底座 `pipeline.PairedCollator` + 邻居表：collate 时把局部邻居号加成批内全局行号。

    邻居表在上游 collate **之前**从样本里取出（上游 `collate_fn` 只处理它认识的键），collate 结束后
    再塞回 `PipeBatch` 的 payload。上游 Mix3D 只合并 `offset`、不改点序，因此这里加一次批内起始偏移
    就够，不需要在 Mix3D 之后重新推断帧号。
    """

    def __init__(self, original, mix_probability, seed):
        import pipeline
        self._base = pipeline.PairedCollator(original, mix_probability, seed)
        self._pack = pipeline.pack

    def __call__(self, batch):
        neighbors = [item.pop(NEIGHBOR_KEY) for item in batch]
        sizes = [int(item["coord"].shape[0]) for item in batch]
        joined = join_neighbors(neighbors, sizes)
        packed = self._base(batch)
        packed.payload[NEIGHBOR_KEY] = self._pack(joined)
        return packed


# ---------------------------------------------------------------- 四格模块
class ScanNeighborhood(nn.Module):
    """邻域均值调节中心特征（四格共用同一容量，只有输入/邻接不同）。

    前向::

        u = mean(有效邻居特征)（无邻居时 u = h）
        p_u = W u；p_c = W (h 或 h−u)                  # 同一 32→32 投影 W（§3.4 原文）
        a = GELU_u(p_u)；b = GELU_c(p_c)               # 两支各自独立的非线性实例
        feat = h + mask · W_out [a ‖ b]（64→32）       # W_out 零初始化；mask = 有邻居

    投影按方案 §3.4 原文"同一 32 维投影作用于中心与邻域均值"：同一格内两支**共用同一个
    `nn.Linear` 实例**；随后合并前的非线性保持各自独立（两个不同 `nn.GELU` 实例，无参数）。
    `merge="residual"`（常规残差，`e0`/`s0`）中心输入用 `h`；`merge="split"`（分路调节，
    `e1`/`s1`）用 `h−u`。邻接方式只影响数据侧邻居表，本模块参数与四格完全相同。
    """

    def __init__(self, channels=32, merge="residual", max_neighbors=8,
                 zero_init_output=True):
        super().__init__()
        if merge not in ("residual", "split"):
            raise SystemExit(f"未知合并方式 {merge}（可选 residual / split）")
        self.channels = int(channels)
        self.merge = merge
        self.max_neighbors = int(max_neighbors)
        self._batch_neighbor = None     # 同一批的邻居表兜底（见 install_scan 的前向 pre-hook）
        self.proj = nn.Linear(self.channels, self.channels)    # 组内共享投影（u 与中心输入共用）
        self.neighbor_act = nn.GELU()                          # 两支非线性各自独立（无参数）
        self.center_act = nn.GELU()
        self.out = nn.Linear(2 * self.channels, self.channels)
        if zero_init_output:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, point):
        feat = point["feat"]
        try:
            neighbor = point[NEIGHBOR_KEY]
        except (KeyError, TypeError):
            # 上游 Point 是 dict 子类，正常会带上批内所有键；万一某版 Point 过滤了未知键，
            # 用模型 forward pre-hook 记下的同一批邻居表兜底（点序在编码器里保持一致）。
            neighbor = self._batch_neighbor
            if neighbor is None:
                raise KeyError(f"Point 缺少 '{NEIGHBOR_KEY}'：数据侧没有登记原始坐标，或 collate 丢失了"
                               "邻居表（README「未验证」第 2 条）")
        if neighbor is None:
            raise KeyError(f"Point 的 '{NEIGHBOR_KEY}' 为空：collate 没有注入邻居表")
        if int(neighbor.shape[0]) != int(feat.shape[0]):
            raise ValueError(f"邻居表点数 {neighbor.shape[0]} 与当前特征点数 {feat.shape[0]} 不一致："
                             "Mix3D/分片可能改变了点序或点数")
        if int(neighbor.shape[1]) != self.max_neighbors:
            raise ValueError(f"邻居表列数 {neighbor.shape[1]} 与本层登记的 max_neighbors "
                             f"{self.max_neighbors} 不一致")
        index = neighbor.long()
        valid = index >= 0
        gathered = feat[index.clamp_min(0)]
        weights = valid.to(feat.dtype).unsqueeze(-1)
        counts = weights.sum(1)
        mean = (gathered * weights).sum(1) / counts.clamp_min(1.0)
        present = (counts > 0).to(feat.dtype)
        neighborhood_mean = feat * (1.0 - present) + mean * present     # 无邻居 → u = h
        projected_neighbor = self.proj(neighborhood_mean)
        center_input = feat if self.merge == "residual" else feat - neighborhood_mean
        projected_center = self.proj(center_input)
        residual = self.out(torch.cat((self.neighbor_act(projected_neighbor),
                                       self.center_act(projected_center)), dim=-1))
        point["feat"] = feat + residual * present       # present 已是 (N,1)，按通道广播
        return point


# ---------------------------------------------------------------- 安装
def _first_pooling(enc):
    """按注册顺序找第一个 `SerializedPooling`（f66d1da：`backbone.enc.enc1.down`，32→64）。"""
    found = [(path, module) for path, module in enc.named_modules()
             if type(module).__name__ == "SerializedPooling"]
    if not found:
        raise SystemExit("编码器里找不到 SerializedPooling：本安装函数只支持上游 PTv3 结构")
    return found[0]


def _replace(root, path, replacement):
    parent_path, _, name = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, name, replacement)


def _wrap_pooling(api, scan, pooling):
    """把「先 scan 再原池化」包成上游 `PointModule` 子类（PointSequential 只对 PointModule 调 point）。"""
    point_module = getattr(api, "PointModule", None)
    if point_module is None:
        raise SystemExit("上游 api 模块没有 PointModule：无法包装首个池化（f66d1da 在其模型文件里"
                         "import 了 PointModule，应可取到）")

    class ScanBeforePooling(point_module):
        """先做邻域残差、再执行原 `SerializedPooling`；残差在池化前加回 32 维特征。"""

        def __init__(self):
            super().__init__()
            self.scan_neighborhood = scan
            self.original_pooling = pooling

        def forward(self, point):
            point = self.scan_neighborhood(point)
            return self.original_pooling(point)

    return ScanBeforePooling()


def install_scan(model, api, protocol, method):
    """在首个池化前安装四格之一，返回安装信息（入口打印并写进 summary / eval summary）。"""
    if getattr(model, "lab_scan", None) is not None:
        raise SystemExit("install_scan 已安装过，拒绝重复安装")
    spec = method_spec(protocol, method)
    backbone = getattr(model, "backbone", None)
    enc = getattr(backbone, "enc", None)
    if backbone is None or enc is None:
        raise SystemExit("模型没有 model.backbone.enc：本安装函数只支持上游 PTv3 结构")
    path, pooling = _first_pooling(enc)
    in_channels = getattr(pooling, "in_channels", None)
    out_channels = getattr(pooling, "out_channels", None)
    if in_channels is not None and int(in_channels) != spec["channels"]:
        raise SystemExit(f"首个池化输入通道 {in_channels} 与协议 {spec['channels']} 不一致")
    channels = spec["channels"]
    channels_cfg = [int(value) for value in protocol["mechanism"]["channels_enc"]]
    if out_channels is not None and int(out_channels) != channels_cfg[1]:
        raise SystemExit(f"首个池化输出通道 {out_channels} 与协议 {channels_cfg[1]} 不一致")

    scan = ScanNeighborhood(channels, merge=spec["merge"],
                            max_neighbors=spec["rules"]["max_neighbors"],
                            zero_init_output=bool(protocol["mechanism"]["zero_init_output"]))
    wrapper = _wrap_pooling(api, scan, pooling)
    _replace(enc, path, wrapper)

    def capture_neighbor(_module, inputs):
        """把本批的邻居表记到 scan 上，作为 Point 未知键被过滤时的兜底。"""
        batch = inputs[0] if inputs else None
        if isinstance(batch, dict) and batch.get(NEIGHBOR_KEY) is not None:
            scan._batch_neighbor = batch[NEIGHBOR_KEY]

    model.register_forward_pre_hook(capture_neighbor)

    info = {
        "treatment": treatment_for(method),
        "method": method,
        "adjacency": spec["adjacency"],
        "merge": spec["merge"],
        "capacity": {
            "center_channels": channels,
            "shared_projection": "32→32 线性，组内两支共用同一实例（§3.4 原文）",
            "nonlinearities": "两支各自独立的 GELU 实例（无参数）",
            "concat_channels": 2 * channels,
            "output": f"{2 * channels}→{channels} 线性（零初始化）",
            "params": int(sum(parameter.numel() for parameter in scan.parameters())),
        },
        "neighbor": spec["rules"],
        "insertion": {
            "position": "32 维首阶段编码完成后、第一次池化前",
            "module_path": f"backbone.enc.{path}",
            "module_type": type(pooling).__name__,
            "in_channels": None if in_channels is None else int(in_channels),
            "out_channels": None if out_channels is None else int(out_channels),
        },
    }
    model.lab_scan = info
    return info


def describe(info):
    """一行安装摘要（训练日志/summary 用）。"""
    capacity = info["capacity"]
    insert = info["insertion"]
    return (f"方法={info['method']} 邻接={info['adjacency']} 合并={info['merge']} "
            f"插入={insert['module_path']}({insert['module_type']}, "
            f"{insert['in_channels']}→{insert['out_channels']}) 参数量={capacity['params']}")
