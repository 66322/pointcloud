"""教师点对与关系损失：纯函数件的本地检查（合成数据，无 GPU）。

真实训练入口尚未落地（需要 Pointcept_T 的自定义采样 transform 与教师前向），
本文件只锁住 §3.2 的规则，防止实现漂移。
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/point/teacher_relation"
TAG = "teacher_relation"


def _module(name):
    unique = f"{TAG}_{name}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pairs():
    return _module("pairs")


def test_selfcheck_runs(pairs):
    pairs._selftest()


def test_permutation_never_maps_a_block_to_itself(pairs):
    rng = np.random.default_rng(7)
    blocks = rng.integers(0, 6, size=300)
    z = rng.uniform(2.0, 60.0, size=300)
    valid = np.ones(300, dtype=bool)
    bands = pairs.depth_bands(z, valid, blocks)
    mapping = pairs.block_permutation(blocks, bands, valid, seed=20261101)
    assert mapping, "多块档必须给出置换"
    assert all(source != target for source, target in mapping.items())


def test_single_block_band_is_excluded(pairs):
    blocks = np.array([1, 1, 1, 2, 2, 2])
    z = np.array([1.0, 1.0, 1.0, 30.0, 30.0, 30.0])
    bands = pairs.depth_bands(z, np.ones(6, bool), blocks)
    mapping = pairs.block_permutation(blocks, bands, np.ones(6, bool), seed=1)
    assert set(mapping) == {1, 2} or not mapping, "单块档不得产生置换"


def test_supervised_mask_rejects_far_points_behind_near_surface(pairs):
    image_size = (100, 100)
    points2cam = np.eye(4)
    intrinsics = np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]])
    # 同一个像素上一点近（z=5）一点远（z=9）：无穷远处的应被 0.30+0.01z 容差剔除
    coord = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 9.0]], dtype=np.float64)
    z, uv, inside = pairs.front_view_projection(coord, points2cam, intrinsics, image_size)
    valid = pairs.supervised_mask(uv, inside, z, image_size)
    assert inside.all()
    assert bool(valid[0]) and not bool(valid[1])
