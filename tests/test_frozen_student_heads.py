"""冻结学生修正头：参数规模、零初始化恒等性、邻域均值与 PCA 的本地检查。

对应 docs/EXEC_20261214.md §2：头本身可离线验证；数据侧与训练入口未落地（见 README）。
"""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/fusion/frozen_student_correction"
TAG = "frozen_student_correction"


def _module(name):
    unique = f"{TAG}_{name}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


def test_head_parameter_budget_and_identity_at_init():
    heads = _module("heads")
    assert heads.head_parameters() == 9296
    head = heads.CorrectionHead()
    point_feature = torch.randn(7, 64)
    context = torch.randn(7, 64)
    logits = torch.randn(7, 16)
    delta = head(point_feature, context)
    assert torch.equal(delta, torch.zeros_like(delta)), "末层零初始化后 δ 必须为零"
    corrected = heads.apply_correction(logits, delta, torch.ones(7, dtype=torch.bool))
    assert torch.equal(corrected, logits), "初始化时 V/P 必须与 O 逐点相同"


def test_correction_only_touches_masked_points():
    heads = _module("heads")
    logits = torch.zeros(3, 16)
    delta = torch.ones(3, 16)
    mask = torch.tensor([True, False, True])
    corrected = heads.apply_correction(logits, delta, mask)
    assert corrected[1].abs().sum() == 0
    assert corrected[0].sum() == 16


def test_neighbor_mean_uses_same_frame_radius_and_falls_back_to_self():
    heads = _module("heads")
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [9.0, 9.0]])
    coords = torch.tensor([[0.0, 0, 0], [0.5, 0, 0], [3.0, 0, 0], [9.0, 0, 0]])
    context = heads.neighbor_mean(features, coords, torch.tensor([3, 4]))
    assert torch.allclose(context[0], torch.tensor([0.0, 1.0]))
    assert torch.allclose(context[2], features[2]), "无 1 m 内邻居时退回自身"
    assert torch.allclose(context[3], features[3]), "跨帧不得互相作为邻居"
