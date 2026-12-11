"""F0 评测的几何分层（可见性 / 相机数 / 距离 / 密度 / 语义边界）。

定义逐字对齐原版：

- ``pointcloud_lab/geometry.py::group_masks``：camera_0/1/ge2、range_0_20m/20_40m/ge40m
- ``pointcloud_lab/diagnostics_suite.py::compute_strata_masks``：visible/invisible、
  cam_0/1/multi、dist_0_15/15_35/35_plus、density_sparse/medium/dense、boundary/interior

F0 的评测管线没有逐点相机系深度，因此**不实现** depth_jump 与传播前后对照（原版中它们依赖
depth 字段与 ``lab_direct_support``）；这里只保留 F0 适用的分层，并在输出中注明未实现项。
"""
import numpy as np

CLASSES = 16
IGNORE = 255


def compute_strata(xyz, valid, label, *, cell_size=1.0):
    """返回 分层名 -> 布尔掩码。

    ``xyz``：(N, 3) 原始点坐标；``valid``：(N, V) 逐点逐相机的有效投影掩码；
    ``label``：(N,) 原始点标签（0..15，-1/255 为忽略）。
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    label = np.asarray(label)
    counts = np.asarray(valid).astype(np.int32).sum(1)
    distance = np.linalg.norm(xyz[:, :3], axis=1)

    cells = np.floor(xyz / cell_size).astype(np.int64)
    _, inverse, cell_counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    density = cell_counts[inverse]

    masks = {
        "all": np.ones(len(xyz), dtype=bool),
        "visible": counts > 0,
        "invisible": counts == 0,
        "cam_0": counts == 0,
        "cam_1": counts == 1,
        "cam_multi": counts >= 2,
        "dist_0_15": distance < 15.0,
        "dist_15_35": (distance >= 15.0) & (distance < 35.0),
        "dist_35_plus": distance >= 35.0,
        "density_sparse": density <= 3,
        "density_medium": (density > 3) & (density <= 15),
        "density_dense": density > 15,
    }

    boundary = np.zeros(len(xyz), dtype=bool)
    observed = label >= 0
    if observed.any() and len(cell_counts):
        lo = np.full(len(cell_counts), np.iinfo(np.int64).max, dtype=np.int64)
        hi = np.full(len(cell_counts), -1, dtype=np.int64)
        np.minimum.at(lo, inverse[observed], label[observed])
        np.maximum.at(hi, inverse[observed], label[observed])
        boundary = (hi > lo)[inverse]
    masks["boundary"] = boundary
    masks["interior"] = ~boundary
    return masks


def check_labels(label):
    """标签合法范围检查：只允许 0..15 与 -1/255；其余直接报错，不静默丢弃。"""
    label = np.asarray(label)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE))
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE}）：{values[:8]}")
    return label


def accumulate(matrices, masks, predicted, label):
    """把逐帧预测累加进"分层名 -> 混淆矩阵"。"""
    label = check_labels(label)
    for name, mask in masks.items():
        matrix = matrices.setdefault(name, np.zeros((CLASSES, CLASSES), dtype=np.int64))
        target = label[mask]
        keep = (target >= 0) & (target < CLASSES)
        if not keep.any():
            continue
        matrix += np.bincount(CLASSES * target[keep] + np.asarray(predicted)[mask][keep],
                             minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return matrices
