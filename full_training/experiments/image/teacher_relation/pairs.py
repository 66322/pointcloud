"""§7「构造」第 3–4 步：块置换表（T2）与锚点/候选块对（T1–T3 **完全相同**的候选集合）。

第 3 步（可置换块）
    按每块合格点的**中位深度**按 5 m 分档；每帧每档把档内块随机排列后循环移一位，
    保证没有原地映射。只有一个块的档不参与置换，并且该档的块在 T1–T3 里**都不使用**
    （否则 T2 有、T1/T3 没有，候选集合就不一致了）。
    置换由（配对种子, 轮次, 帧号）确定；本文件只吃 `seed`，不碰全局随机流。

第 4 步（点对与重复回波）
    在当次网格采样保留下来的点里，用**未做三维增强的原始坐标**找同帧 2 m 内其它块的点；
    每块只取最近一点，按距离留至多 8 个块，距离相同时按原点号升序；少于 2 个候选块的
    锚点不计。Mix3D 之前建好点对，拼接时只平移索引（见 model.py 的 slot 键映射）。

实现口径（可核对，不写死魔法数）：
  * `probe_neighbors`：用 cKDTree 的最近 K 邻点聚合出「每块最近一点」。2 m 内的候选点数
    远多于 K 时，可能拿到少于 8 个块（`max_blocks` 是上界）；每块取的仍是最远不超过 2 m
    的最近一点，且 T1–T3 共用同一集合，因此不改变组间对照。
  * 可用点集合 = 可见 & 块号有效 & 标签有效 & 所在深度档至少两块。三组同集合。
    锚点与**候选**都从这个集合里出（`cKDTree` 只建在可用点上），所以「只有一个块的档」
    在两个方向上都被三组共同排除，T2 的置换块号对候选也一定有定义（不会出现 -1）。
"""
import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError as error:  # pragma: no cover - 服务器与本机都装了 scipy
    raise ImportError("pairs.py 需要 scipy（cKDTree）") from error

_LOCK = 0xA511E9B3


def sample_seed(*parts):
    """与 `pipeline.sample_seed` 同源同式的 32 位混合，用于派生子随机流。"""
    value = _LOCK
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


def block_depth_bins(block, depth, qualified, *, bin_m):
    """每块合格点的中位深度 → 5 m 分档。

    返回 `(bin_of_block, bin_size)`，长度 = 最大块号 + 1；没有合格点的块记 -1 / 0。
    """
    size = int(block.max()) + 1 if len(block) else 0
    bin_of_block = np.full(size, -1, dtype=np.int64)
    bin_size = np.zeros(size, dtype=np.int64)
    if not size:
        return bin_of_block, bin_size
    valid = np.flatnonzero(qualified & (block >= 0))
    if not len(valid):
        return bin_of_block, bin_size
    blocks = block[valid].astype(np.int64)
    depths = depth[valid].astype(np.float64)
    order = np.argsort(blocks, kind="stable")
    blocks, depths = blocks[order], depths[order]
    starts = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    counts = np.diff(np.r_[starts, len(blocks)])
    for start, count in zip(starts.tolist(), counts.tolist()):
        median = float(np.median(depths[start:start + count]))
        if np.isfinite(median) and median >= 0:
            bin_of_block[blocks[start]] = int(median // bin_m)
    observed = bin_of_block >= 0
    population = np.bincount(bin_of_block[observed])
    bin_size[observed] = population[bin_of_block[observed]]
    return bin_of_block, bin_size


def block_permutation(bin_of_block, bin_size, *, seed):
    """每档内随机排列 + 循环移一位；返回 old→new 的块号映射，-1 表示不可置换。

    循环移一位作用在**排列后的块号列表**上（`mapping[cycled] = shuffled`），
    因此档内至少两块时映射没有不动点，且仍是档内双射。
    """
    mapping = np.full(len(bin_of_block), -1, dtype=np.int64)
    usable = bin_size >= 2
    if not usable.any():
        return mapping
    rng = np.random.default_rng(seed)
    for bin_id in np.unique(bin_of_block[usable]).tolist():
        blocks = np.flatnonzero(bin_of_block == bin_id)
        shuffled = blocks[rng.permutation(len(blocks))]
        mapping[np.roll(shuffled, 1)] = shuffled
    return mapping


def build(frame, *, seed, pairing, classes):
    """构造一帧的点对与置换字段。

    `frame` 是**变换之后、Mix3D 之前**的单帧样本（numpy）：
        `origin_xyz` N×3 未增强原始坐标、`raw_index` 帧内原始点号、
        `block` 原位置块号、`visible` 可见掩码、`depth` 前视深度、`label` 语义标签。

    返回逐点字段（长度 N）：
        `block_t2` int32   置换后块号（-1 = 不可置换 / 不在可用集合）
        `cand_index` int32 N×max_blocks  候选点的**原始点号**（0 占位，看 cand_valid）
        `cand_valid` bool  N×max_blocks
    以及统计字典 `stats`（只进回执，不进模型）。
    """
    max_blocks = int(pairing["max_blocks"])
    min_blocks = int(pairing["min_blocks"])
    radius = float(pairing["radius_m"])
    probe = int(pairing["probe_neighbors"])
    raw = np.asarray(frame["raw_index"]).astype(np.int64).reshape(-1)
    n = len(raw)
    block_t2 = np.full(n, -1, dtype=np.int32)
    cand_index = np.zeros((n, max_blocks), dtype=np.int32)
    cand_valid = np.zeros((n, max_blocks), dtype=bool)
    stats = {"points": n, "eligible": 0, "anchors": 0, "pairs": 0,
             "anchors_few_blocks": 0, "blocks_permuted": 0, "blocks_in_bins": 0,
             "points_singleton_bin": 0}

    label = np.asarray(frame["label"]).reshape(-1)
    visible = np.asarray(frame["visible"]).astype(bool).reshape(-1)
    block = np.asarray(frame["block"]).astype(np.int64).reshape(-1)
    depth = np.asarray(frame["depth"], dtype=np.float64).reshape(-1)
    label_ok = (label >= 0) & (label < classes)
    qualified = visible & (block >= 0) & label_ok
    if not n:
        return block_t2, cand_index, cand_valid, stats

    bin_of_block, bin_size = block_depth_bins(block, depth, qualified,
                                              bin_m=float(pairing["depth_bin_m"]))
    mapping = block_permutation(bin_of_block, bin_size, seed=seed)
    permuted = mapping[np.maximum(block, 0)]
    usable = qualified & (permuted >= 0)
    block_t2 = np.where(usable, permuted, -1).astype(np.int32)
    stats["blocks_permuted"] = int((mapping >= 0).sum())
    stats["blocks_in_bins"] = int((bin_size > 0).sum())
    stats["eligible"] = int(usable.sum())
    # 可见但「所在 5 m 档只有一个块」的点：三组都不用于关系监督（§7）
    stats["points_singleton_bin"] = int(
        (qualified & (mapping[np.maximum(block, 0)] < 0)).sum())
    eligible = np.flatnonzero(usable)
    if len(eligible) < 2:
        return block_t2, cand_index, cand_valid, stats

    points = np.asarray(frame["origin_xyz"], dtype=np.float64).reshape(-1, 3)[eligible]
    blocks = block[eligible]
    tree = cKDTree(points)
    k = int(min(probe, len(eligible)))
    distance, neighbor = _query(tree, points, k, radius)

    anchor_pos = np.repeat(np.arange(len(eligible), dtype=np.int64), k)
    cand_pos = neighbor.reshape(-1)
    dist = distance.reshape(-1)
    found = np.isfinite(dist) & (cand_pos < len(eligible))
    anchor_point = eligible[anchor_pos]
    safe_pos = np.minimum(cand_pos, len(eligible) - 1)
    cand_point = eligible[safe_pos]
    found &= cand_point != anchor_point
    found &= block[cand_point] != blocks[anchor_pos]
    if not found.any():
        return block_t2, cand_index, cand_valid, stats
    anchor_point, cand_point, dist = anchor_point[found], cand_point[found], dist[found]

    # 第一遍：按 (锚点, 候选块, 距离, 原点号) 排序，取每个 (锚点, 块) 的首个 → 「每块最近一点」。
    raw_of_candidate = raw[cand_point]
    order = np.lexsort((raw_of_candidate, dist, block[cand_point], anchor_point))
    anchor_point, cand_point = anchor_point[order], cand_point[order]
    cand_blocks = block[cand_point]
    first_of_block = np.ones(len(anchor_point), dtype=bool)
    first_of_block[1:] = ((cand_blocks[1:] != cand_blocks[:-1])
                          | (anchor_point[1:] != anchor_point[:-1]))
    kept = np.flatnonzero(first_of_block)
    kept_anchor = anchor_point[kept]
    kept_cand = cand_point[kept]
    kept_distance = dist[order][kept]
    # 第二遍：按（距离, 原点号）还原成块级距离顺序，rank 即「第几个块」。
    order = np.lexsort((raw[kept_cand], kept_distance, kept_anchor))
    kept_anchor, kept_cand = kept_anchor[order], kept_cand[order]
    rank = _rank_within(kept_anchor)
    unique_anchor, inverse = np.unique(kept_anchor, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique_anchor))
    enough = counts[inverse] >= min_blocks
    take = (rank < max_blocks) & enough
    stats["anchors_few_blocks"] = int((counts < min_blocks).sum())
    if not take.any():
        return block_t2, cand_index, cand_valid, stats
    rows = kept_anchor[take]
    cols = rank[take]
    cand_index[rows, cols] = raw[kept_cand[take]].astype(np.int32)
    cand_valid[rows, cols] = True
    stats["anchors"] = int(len(np.unique(rows)))
    stats["pairs"] = int(len(rows))
    return block_t2, cand_index, cand_valid, stats


def _rank_within(rows):
    """已按锚点排序的行号 → 每个元素在其锚点内的 0 起序号。"""
    if not len(rows):
        return np.zeros(0, dtype=np.int64)
    first = np.ones(len(rows), dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    start = np.maximum.accumulate(np.where(first, np.arange(len(rows)), 0))
    return np.arange(len(rows)) - start


def _query(tree, points, k, radius):
    """cKDTree 半径截断的 K 近邻（`workers` 参数新旧 scipy 兼容）。

    `distance_upper_bound` 是**开界**（恰好等于半径的点会被丢掉），而「2 m 内」按闭区间处理，
    所以把上界抬到下一个可表示浮点数。
    """
    bound = float(np.nextafter(float(radius), np.inf))
    try:
        return tree.query(points, k=k, distance_upper_bound=bound, workers=-1)
    except TypeError:  # scipy < 1.6 没有 workers
        return tree.query(points, k=k, distance_upper_bound=bound)
