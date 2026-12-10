"""迁移期一致性守卫（旧模块删除后本文件一并移除）。

`experiments/analysis/instance_size/audit.py` 是从 `pointcloud_lab/instance_audit.py`
复制出来的独立实现。迁移期间两者并存，本测试保证它们**同口径**，避免复制品悄悄漂移。
"""
import importlib.util
from pathlib import Path

import numpy as np

from pointcloud_lab import instance_audit as old
from pointcloud_lab import metrics

PATH = Path(__file__).resolve().parents[1] / "experiments/analysis/instance_size/audit.py"
SPEC = importlib.util.spec_from_file_location("instance_size_audit", PATH)
new = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(new)


def test_label_mapping_matches_old_module():
    assert new.CLASS_NAMES == metrics.CLASS_NAMES
    assert np.array_equal(new.LEARNING_MAP, metrics.LEARNING_MAP)
    assert new.LABEL_MAPPING_VERSION == metrics.LABEL_MAPPING_VERSION


def test_confusion_and_scores_match_old_module():
    rng = np.random.default_rng(20261101)
    pred = rng.integers(0, 16, 500)
    target = rng.integers(-1, 16, 500)
    cm_new = new.confusion(pred, target)
    assert np.array_equal(cm_new, old.confusion(pred, target))
    assert new.scores(cm_new) == old.scores(old.confusion(pred, target))


def test_assign_boxes_matches_old_module():
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(200, 3)) * 3
    labels = rng.integers(0, 16, 200)
    boxes = [{
        "token": f"t{i}",
        "translation": rng.normal(size=3).tolist(),
        "size": rng.uniform(1, 6, 3).tolist(),
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "train_id": int(rng.integers(0, 16)),
    } for i in range(4)]
    assigned_new, volumes_new = new.assign_boxes(xyz, labels, boxes)
    assigned_old, volumes_old = old.assign_boxes(xyz, labels, boxes)
    assert np.array_equal(assigned_new, assigned_old)
    assert np.allclose(volumes_new, volumes_old)
