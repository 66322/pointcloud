"""合成数据冒烟：验证框分配、体积分档、重叠优先级、混淆矩阵与标签映射。

不需要 nuScenes 数据，不需要 GPU，不导入 `pointcloud_lab`。
判据：全部断言通过并打印一行 `OK`。

用法：`python experiments/analysis/instance_size/smoke_test.py`
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import (  # noqa: E402
    CLASS_NAMES, LEARNING_MAP, VOLUME_LABELS, VOLUME_LIMITS, assign_boxes, confusion, scores,
)


def box(token, center, size, train_id, quat=(1.0, 0.0, 0.0, 0.0)):
    return {"token": token, "translation": list(center), "size": list(size),
            "rotation": list(quat), "train_id": train_id}


def main():
    # 1) 轴对齐框 size=(width=2, length=4, height=2) -> 半轴 (length/2=2, width/2=1, height/2=1)
    xyz = np.array([
        [0.0, 0.0, 0.0],   # 框内
        [1.9, 0.0, 0.0],   # 框内（x 沿 length）
        [0.0, 0.9, 0.0],   # 框内（y 沿 width）
        [2.1, 0.0, 0.0],   # 框外
        [0.0, 1.1, 0.0],   # 框外
    ])
    labels = np.array([3, 3, 3, 3, 3])
    assigned, volumes = assign_boxes(xyz, labels, [box("a", (0, 0, 0), (2, 4, 2), 3)])
    assert assigned.tolist() == [0, 0, 0, -1, -1], assigned.tolist()
    assert volumes.tolist() == [16.0], volumes.tolist()

    # 2) 标签不兼容的点不分配
    assigned2, _ = assign_boxes(xyz[:1], np.array([1]), [box("a", (0, 0, 0), (2, 4, 2), 3)])
    assert assigned2.tolist() == [-1]

    # 3) 体积分档边界（右闭）
    edges = np.array([0.5, 1.0, 3.9, 4.0, 12.0, 20.0])
    bins = np.searchsorted(VOLUME_LIMITS, edges, side="right")
    assert [VOLUME_LABELS[i] for i in bins] == [
        "below_1", "1_to_4", "1_to_4", "4_to_12", "at_least_12", "at_least_12"]

    # 4) 重叠时体积更小的框优先
    big = box("big", (0, 0, 0), (10, 10, 10), 3)     # 1000 m³
    small = box("small", (0, 0, 0), (2, 2, 2), 3)    # 8 m³
    assigned3, _ = assign_boxes(np.array([[0.0, 0.0, 0.0]]), np.array([3]), [big, small])
    assert assigned3.tolist() == [1], assigned3.tolist()  # 命中 small（列表索引 1）

    # 5) 混淆矩阵只统计有标签点（target=-1 忽略）
    cm = confusion(np.array([0, 0, 1, 1]), np.array([0, 1, 1, -1]))
    assert cm.sum() == 3, cm.sum()
    metrics = scores(cm)
    assert 0.0 <= metrics["miou_fixed16_pct"] <= 100.0
    assert metrics["labelled_points"] == 3

    # 6) 标签映射口径
    assert LEARNING_MAP.shape == (32,)
    assert int(LEARNING_MAP[0]) == -1
    assert int(LEARNING_MAP.max()) == 15

    print("OK: instance_size smoke passed (%d classes, %d volume bins)" %
          (len(CLASS_NAMES), len(VOLUME_LABELS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
