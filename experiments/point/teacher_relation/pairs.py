"""训练期图像教师的点对构造与关系损失（T1/T2/T3 共用的唯一实现）。

对应 codex20261213@871b7fd `EXPERIMENT_PROPOSALS.md` §3.2 的 5 条规则。纯函数件：
不读图像、不建模型，可在本机用合成数据自检；真实数据入口见同目录 README 的未落地说明。

规则（不得自改）：
1. 用未做三维增强的坐标与原标定投影到前视，保留帧 ID 与帧内点号。
2. 只保留正深度、有限、在图内的点；用 3×3 像素最小原始深度做遮挡近似，
   超出最近值 `0.30 m + 0.01 × z` 的候选剔除。
3. 按每块合格点中位深度分 5 m 档；每帧每档循环移位一个位置，单块档不用（T2）。
4. 同帧 2 m 内、其他图像块的点，每块只取最近一点，按距离留至多 8 个块，平距按原点号定序。
5. 学生取最后 64 维解码特征；T1 目标为 0/1，T2/T3 为视觉余弦；只沿邻点维度 softmax，
   温度 0.1；先按锚点 KL(q||p)，同块锚点取均值，再按"帧、块"平均；空集合取零。
"""
import numpy as np
import torch

PATCH = 14
DEPTH_TOL = 0.30
DEPTH_SCALE = 0.01
BAND_WIDTH = 5.0
RADIUS_M = 2.0
MAX_BLOCKS = 8
TEMPERATURE = 0.1
WEIGHT = 0.1
EPS = 1e-8


def front_view_projection(coord, points2cam, intrinsics, image_size):
    """原始点 → 前视相机系深度与像素坐标。返回 (z, uv, inside)。"""
    points_cam = coord @ points2cam[:3, :3].T + points2cam[:3, 3]
    z = points_cam[:, 2]
    uv = points_cam @ intrinsics.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uv[:, :2] / uv[:, 2:]
    height, width = image_size
    inside = (z > 0) & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) \
        & (uv[:, 0] < width) & (uv[:, 1] < height)
    return z, uv, inside


def depth_buffer(z, uv, inside, image_size):
    """把点云撒成逐像素最小深度图（遮挡近似用的原始深度）。"""
    height, width = image_size
    buffer = np.full((height, width), np.inf, dtype=np.float32)
    if inside.any():
        columns = uv[inside, 0].astype(int)
        rows = uv[inside, 1].astype(int)
        np.minimum.at(buffer, (rows, columns), z[inside].astype(np.float32))
    return buffer


def minimum_filter(buffer, size=3):
    """3×3 最小深度；无穷（无点）保持无穷。"""
    padded = np.pad(buffer, size // 2, mode="edge")
    height, width = buffer.shape
    stacked = np.stack([padded[dy:dy + height, dx:dx + width]
                        for dy in range(size) for dx in range(size)])
    return stacked.min(0)


def supervised_mask(uv, inside, z, image_size, tolerance_scale=DEPTH_SCALE, tolerance=DEPTH_TOL):
    """正深度 + 在图内 + 深度不超过 3×3 最小深度 `tol + scale·z` 的监督点。"""
    buffer = minimum_filter(depth_buffer(z, uv, inside, image_size))
    reference = buffer[np.clip(uv[:, 1], 0, image_size[0] - 1).astype(int),
                       np.clip(uv[:, 0], 0, image_size[1] - 1).astype(int)]
    close = np.abs(z - reference) <= tolerance + tolerance_scale * np.abs(z)
    return inside & np.isfinite(reference) & close


def patch_ids(uv, patch=PATCH):
    """像素 → 图像块编号（行优先），供"块"级规则使用。"""
    columns = np.floor(uv[:, 0] / patch).astype(np.int64)
    rows = np.floor(uv[:, 1] / patch).astype(np.int64)
    return rows * 10_000 + columns


def depth_bands(z, valid, blocks, width=BAND_WIDTH):
    """按每块合格点中位深度分档；返回逐点档号（无效点为 -1）。"""
    bands = np.full(len(z), -1, dtype=np.int64)
    for block in np.unique(blocks[valid]):
        members = valid & (blocks == block)
        bands[members] = int(np.median(z[members]) // width)
    return bands


def block_permutation(blocks, bands, valid, seed):
    """每帧每档循环移位一位；单块档返回空映射（该档不参与 T2）。"""
    mapping = {}
    for band in np.unique(bands[valid]):
        members = np.unique(blocks[valid & (bands == band)])
        if len(members) < 2:
            continue
        order = np.sort(members)
        rng = np.random.default_rng([seed, int(band)])
        order = order[rng.permutation(len(order))]
        mapping.update({int(source): int(target) for source, target in
                        zip(order, np.roll(order, 1))})
    return mapping


def build_pairs(coords, blocks, valid, *, radius=RADIUS_M, max_blocks=MAX_BLOCKS):
    """同帧、2 m 内、其他块的最近一点；返回 (锚点索引, 候选索引 [A, K], 候选掩码 [A, K])。"""
    index = np.flatnonzero(valid)
    anchors, candidates, masks = [], [], []
    position = coords[index]
    for offset, anchor in enumerate(index):
        distance = np.linalg.norm(position - position[offset], axis=1)
        near = (distance <= radius) & (blocks[index] != blocks[anchor]) & (distance > 0)
        if not near.any():
            continue
        best = {}
        for other in np.flatnonzero(near):
            block = int(blocks[index[other]])
            key = (distance[other], int(index[other]))
            if block not in best or key < best[block][0]:
                best[block] = (key, int(index[other]))
        chosen = [value[1] for value in sorted(best.values(), key=lambda item: item[0])][:max_blocks]
        if len(chosen) < 2:
            continue
        anchors.append(int(anchor))
        slots = chosen + [chosen[-1]] * (max_blocks - len(chosen))
        candidates.append(slots)
        masks.append([True] * len(chosen) + [False] * (max_blocks - len(chosen)))
    return (np.asarray(anchors, dtype=np.int64),
            np.asarray(candidates, dtype=np.int64).reshape(-1, max_blocks),
            np.asarray(masks, dtype=bool).reshape(-1, max_blocks))


def target_scores(targets, anchors, candidates, masks, *, mode="visual",
                  temperature=TEMPERATURE, eps=EPS):
    """把目标向量转成锚点-邻点的 softmax 分布 q；mode="binary" 时同类为 1、异类为 0。"""
    if mode == "binary":
        score = (targets[anchors][:, None] == targets[candidates]).astype(np.float64)
    else:
        left = torch.nn.functional.normalize(torch.as_tensor(targets[anchors]), dim=-1)
        right = torch.nn.functional.normalize(torch.as_tensor(targets[candidates]), dim=-1)
        score = (left[:, None, :] * right).sum(-1).numpy()
    score = np.where(masks, score, -np.inf)
    score = score / temperature
    score = score - score.max(1, keepdims=True)
    probability = np.exp(score) * masks
    return probability / np.maximum(probability.sum(1, keepdims=True), eps)


def relation_loss(student_feature, targets, anchors, candidates, masks, blocks, *, mode="visual",
                  temperature=TEMPERATURE, eps=EPS):
    """0.1 × KL(q || p)：q 不回传梯度；先按锚点、同块取均值，再按"帧、块"平均。"""
    if len(anchors) == 0:
        return student_feature.sum() * 0
    with torch.no_grad():
        target = torch.as_tensor(target_scores(targets, anchors, candidates, masks, mode=mode,
                                               temperature=temperature, eps=eps))
    feature = torch.nn.functional.normalize(student_feature, dim=-1)
    score = (feature[anchors][:, None, :] * feature[candidates]).sum(-1) / temperature
    score = score.masked_fill(~torch.as_tensor(masks), -float("inf"))
    log_probability = torch.log_softmax(score, dim=1)
    per_anchor = -(target * torch.where(torch.isfinite(log_probability), log_probability,
                                         torch.zeros_like(log_probability))).sum(1)
    anchor_blocks = torch.as_tensor(blocks[anchors])
    per_block = torch.stack([per_anchor[anchor_blocks == block].mean()
                             for block in torch.unique(anchor_blocks)])
    return WEIGHT * per_block.mean()


def _selftest():
    rng = np.random.default_rng(20261101)
    coord = rng.normal(scale=1.5, size=(400, 3)) + np.array([0.0, 0.0, 8.0])
    points2cam = np.eye(4)
    intrinsics = np.array([[1000.0, 0, 320.0], [0, 1000.0, 180.0], [0, 0, 1.0]])
    size = (378, 672)
    z, uv, inside = front_view_projection(coord, points2cam, intrinsics, size)
    valid = supervised_mask(uv, inside, z, size)
    assert valid.dtype == bool and inside.any() and valid.sum() <= inside.sum()
    blocks = patch_ids(np.clip(uv, 0, np.array(size)[::-1] - 1))
    bands = depth_bands(z, valid, blocks)
    mapping = block_permutation(blocks, bands, valid, seed=20261101)
    assert all(source != target for source, target in mapping.items()), "T2 不得出现原地映射"
    anchors, pairs, masks = build_pairs(coord, blocks, valid)
    if len(anchors):
        assert pairs.shape[1] == MAX_BLOCKS and masks.any()
        assert (blocks[anchors][:, None] != blocks[pairs])[masks].all(), "锚点不得把自身块当候选"
        assert masks.sum(1).min() >= 2, "少于两个候选块的锚点必须被剔除"
    feature = torch.nn.functional.normalize(torch.randn(len(coord), 64), dim=-1)
    targets = torch.nn.functional.normalize(torch.randn(len(coord), 64), dim=-1)
    loss = relation_loss(feature, targets, anchors, pairs, masks, blocks)
    assert loss.ndim == 0 and torch.isfinite(loss), "关系损失必须是有限标量"
    empty = relation_loss(feature, targets, np.zeros((0,), dtype=np.int64),
                          np.zeros((0, MAX_BLOCKS), dtype=np.int64),
                          np.zeros((0, MAX_BLOCKS), dtype=bool), blocks)
    assert torch.equal(empty, feature.sum() * 0), "空集合的关系项必须为零"
    print("teacher_relation pairs self-check ok", {"anchors": int(len(anchors)),
                                                   "supervised": int(valid.sum())})


if __name__ == "__main__":
    _selftest()
