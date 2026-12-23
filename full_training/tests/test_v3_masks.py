"""V3 掩码/投影/深度/F05a 逐票回退/F01a 空统计/F04b 合法视角与 vision_init 的 CPU 单测。

运行（工作目录 full_training）::

    python -B tests/test_v3_masks.py

只用标准库 unittest + torch/numpy；不依赖上游 pointcept、真实数据、GPU 或训练服务器。
"""
from __future__ import annotations

import ast
import contextlib
import csv
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
FUSION = ROOT / "experiments" / "fusion"
BASE = FUSION / "_ditr_base"
DIR_A = FUSION / "point_independent_correction"
DIR_B = FUSION / "invalid_visual_isolation"
DIR_C = FUSION / "scale_division"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3 import depth as v3_depth  # noqa: E402
from experiments.v3 import masks as v3_masks  # noqa: E402

RING = v3_masks.CAMERA_ORDER
PATCH = 14
GRID = (27, 48)
IMAGE_HW = (378, 672)
EXPECTED_SIX = [True, False, False, False, True, False]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fips_model = _load("v3_test_fips_model", DIR_A / "model.py")
fivi_model = _load("v3_test_fivi_model", DIR_B / "model.py")
sd_model = _load("v3_test_sd_model", DIR_C / "model.py")
pipeline = _load("v3_test_pipeline", BASE / "pipeline.py")
record_mod = _load("v3_test_record", BASE / "record.py")


def _six_point_inputs():
    """协议 03 §一 的六点样例：前五点仅第 0 路为真，最后一点全关；UV 形状 6×6×2。"""
    mask = torch.zeros(6, 6, dtype=torch.bool)
    mask[:5, 0] = True
    coord = torch.zeros(6, 6, 2, dtype=torch.float32)
    coord[0, 0] = torch.tensor([100.0, 100.0])
    coord[0, 5, 0] = float("nan")          # 掩码关闭的第 5 路 u=NaN，前视有效
    coord[1, 0] = torch.tensor([672.0, 10.0])
    coord[2, 0] = torch.tensor([-1.0, 10.0])
    coord[3, 0] = torch.tensor([10.0, 378.0])
    coord[4, 0] = torch.tensor([671.99, 377.99])
    features = torch.zeros(1, 6, 1, *GRID)
    return coord, mask, features


@contextlib.contextmanager
def fake_collate_identity():
    """让 ``pointcept.datasets.utils.collate_fn`` 对单片段原样返回（不依赖上游）。"""
    created = []
    try:
        try:
            utils = importlib.import_module("pointcept.datasets.utils")
        except Exception:
            for name in ("pointcept.datasets.utils", "pointcept.datasets", "pointcept"):
                sys.modules.pop(name, None)
            for name in ("pointcept", "pointcept.datasets", "pointcept.datasets.utils"):
                module = type(sys)(name)
                sys.modules[name] = module
                created.append(name)
            sys.modules["pointcept"].datasets = sys.modules["pointcept.datasets"]
            sys.modules["pointcept.datasets"].utils = sys.modules["pointcept.datasets.utils"]
            utils = sys.modules["pointcept.datasets.utils"]
        original = getattr(utils, "collate_fn", None)
        utils.collate_fn = lambda batch: batch[0]
        try:
            yield
        finally:
            if original is not None:
                utils.collate_fn = original
            elif hasattr(utils, "collate_fn"):
                del utils.collate_fn
    finally:
        for name in created:
            sys.modules.pop(name, None)


def _load_evaluate_a():
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(BASE))
        sys.path.insert(0, str(DIR_A))
        importlib.import_module("record")       # evaluate.py 顶层 import record（_ditr_base）
        return _load("v3_test_fips_evaluate", DIR_A / "evaluate.py")
    finally:
        sys.path[:] = saved


# ====================================================================== 六点样例
class TestSixPointSample(unittest.TestCase):
    def test_v3_masks_legal_views(self):
        coord, mask, _ = _six_point_inputs()
        legal = v3_masks.legal_views(coord, mask, PATCH, GRID)
        self.assertEqual(legal.any(-1).tolist(), EXPECTED_SIX)
        self.assertEqual(legal[0].tolist(), [True, False, False, False, False, False])
        self.assertEqual(legal[4].tolist(), [True, False, False, False, False, False])
        self.assertEqual(legal[5].tolist(), [False] * 6)

    def test_f05a_point_validity(self):
        coord, mask, features = _six_point_inputs()
        views = fips_model.point_validity(coord, mask, features, PATCH)
        self.assertEqual(views.shape, (6, 6))
        self.assertEqual(views.any(-1).tolist(), EXPECTED_SIX)
        # 逐视角：关闭列上的 NaN 只使该列非法；p0 的第 0 路仍合法
        self.assertEqual(views[0].tolist(), [True, False, False, False, False, False])
        with self.assertRaises(ValueError):
            fips_model.point_validity(coord, mask, torch.zeros(6, 6, 2), PATCH)
        with self.assertRaises(ValueError):
            fips_model.point_validity(coord, mask, features, 0)

    def test_f01a_point_validity(self):
        coord, mask, features = _six_point_inputs()
        data = {"image_mask": mask, "image_coord": coord}
        views = fivi_model.view_validity(mask, coord, PATCH, GRID[0], GRID[1])
        self.assertEqual(views.any(-1).tolist(), EXPECTED_SIX)
        self.assertEqual(
            fivi_model.point_validity(data, patch_size=PATCH, height=GRID[0], width=GRID[1]).tolist(),
            EXPECTED_SIX)
        # 与 F05a 同形的 (coord, mask, features, patch) 调用形态
        self.assertEqual(fivi_model.point_validity(coord, mask, features, PATCH).tolist(),
                         EXPECTED_SIX)
        # 旧口径无边界参数：逐视角有限性（p0 关闭列 NaN 不再连坐；p1..p4 仍“有限”）
        legacy = fivi_model.point_validity(data).tolist()
        self.assertEqual(legacy, [True, True, True, True, True, False])
        # 形状/参数校验
        with self.assertRaises(ValueError):
            fivi_model.view_validity(mask, coord, PATCH, GRID[0], None)
        with self.assertRaises(ValueError):
            fivi_model.view_validity(mask, coord[:, :5], PATCH, GRID[0], GRID[1])

    def test_f04b_view_validity(self):
        coord, mask, _ = _six_point_inputs()
        views = sd_model.view_validity(mask, coord, PATCH, GRID[0], GRID[1])
        self.assertEqual(views.any(-1).tolist(), EXPECTED_SIX)
        self.assertEqual(sd_model.own_validity(views).tolist(), EXPECTED_SIX)
        self.assertEqual(sd_model.own_camera(views).tolist(), [0, -1, -1, -1, 0, -1])
        with self.assertRaises(ValueError):
            sd_model.view_validity(mask, coord, PATCH, 0, GRID[1])

    def test_reordered_cameras_within_cv(self):
        """列序乱序：按相机名校准后结果不变（不把 u=672 等误当成别的相机）。"""
        coord, mask, features = _six_point_inputs()
        perm = [3, 0, 5, 1, 4, 2]
        names = tuple(RING[index] for index in perm)
        shuffled_mask = mask[:, perm].contiguous()
        shuffled_coord = coord[:, perm, :].contiguous()
        self.assertTrue(torch.equal(v3_masks.canonicalize_views(shuffled_mask, names), mask))
        legal = v3_masks.legal_views(shuffled_coord, shuffled_mask, PATCH, GRID)
        # legal 按输入列序（乱序）逐视角判断；any 与相机顺序无关
        self.assertEqual(legal.any(-1).tolist(), EXPECTED_SIX)
        # 模型逐视角函数对列序不敏感（同一 any 结果）
        self.assertEqual(fivi_model.view_validity(shuffled_mask, shuffled_coord, PATCH, *GRID)
                         .any(-1).tolist(), EXPECTED_SIX)
        self.assertEqual(sd_model.view_validity(shuffled_mask, shuffled_coord, PATCH, *GRID)
                         .any(-1).tolist(), EXPECTED_SIX)
        # 特征/坐标/掩码整体按同一相机置换时，F05a 的 any 结果也不变
        shuffled_features = features[:, perm, :, :, :].contiguous()
        self.assertEqual(fips_model.point_validity(shuffled_coord, shuffled_mask,
                                                   shuffled_features, PATCH).any(-1).tolist(),
                         EXPECTED_SIX)


# ====================================================================== 掩码
class TestViewMasks(unittest.TestCase):
    def test_regions_mutually_exclusive_and_overlap_independent(self):
        raw = torch.zeros(6, 6, dtype=torch.bool)
        raw[0, 0] = True                       # 仅前视
        raw[1, 0] = raw[1, 1] = True           # 前视 + 前右（两有效相机）
        raw[2, 1] = raw[2, 4] = True           # 仅其他两路
        raw[3] = False                         # 全空
        raw[4, 0] = raw[4, 5] = True           # 前视 + 前左
        raw[5] = True                          # 六路全开
        parts = v3_masks.regions(raw)
        self.assertEqual(set(parts), {"front", "other", "outside", "overlap"})
        self.assertEqual(parts["front"].tolist(), [True, True, False, False, True, True])
        # other = any(raw6) & ~front：含前视的点归 front，不同时进 other；overlap 独立另记
        self.assertEqual(parts["other"].tolist(), [False, False, True, False, False, False])
        self.assertEqual(parts["outside"].tolist(), [False, False, False, True, False, False])
        self.assertEqual(parts["overlap"].tolist(), [False, True, True, False, True, True])
        # 三区互斥且和为全场
        front, other, outside = parts["front"], parts["other"], parts["outside"]
        self.assertFalse(bool((front & other).any()))
        self.assertFalse(bool((front & outside).any()))
        self.assertFalse(bool((other & outside).any()))
        self.assertTrue(bool((front | other | outside).all()))
        self.assertEqual(int(front.sum() + other.sum() + outside.sum()), 6)
        # overlap 不是第四区：可与 front/other 同时为真，也不参与三区之和
        self.assertNotIn("overlap", v3_masks.REGIONS)
        self.assertTrue(bool((parts["overlap"] & front).any()))
        self.assertTrue(bool((parts["overlap"] & other).any()))
        self.assertTrue(bool((parts["overlap"] & ~front & ~other).any()) is False)
        report = v3_masks.partition_report(raw)
        self.assertEqual((report["front"], report["other"], report["outside"]), (4, 1, 1))
        self.assertEqual(report["overlap"], 4)
        self.assertEqual(report["front_plus_other_plus_outside"], 6)
        self.assertTrue(report["pairwise_disjoint"] and report["exhaustive"])
        self.assertEqual(report["camera_counts"], [4, 3, 1, 1, 2, 2])
        # numpy 输入同结果
        parts_np = v3_masks.regions(raw.numpy())
        self.assertEqual(parts_np["front"].tolist(), parts["front"].tolist())
        self.assertEqual(v3_masks.partition_report(raw.numpy()), report)

    def test_raw6_unchanged_across_conditions(self):
        generator = torch.Generator().manual_seed(7)
        raw = torch.rand(64, 6, generator=generator) > 0.45
        baseline = raw.clone()
        region_base = v3_masks.regions(raw)
        for condition, keep in (("clean", [1, 1, 1, 1, 1, 1]),
                                ("only_front", [1, 0, 0, 0, 0, 0]),
                                ("none", [0, 0, 0, 0, 0, 0])):
            available = v3_masks.available_views(raw, condition, names=RING)
            self.assertTrue(torch.equal(raw, baseline), "raw6 不得被工况改写")
            self.assertTrue(torch.equal(available, raw & torch.tensor(keep, dtype=torch.bool)))
            for name in ("front", "other", "outside", "overlap"):
                self.assertTrue(torch.equal(v3_masks.regions(raw)[name], region_base[name]))
        # 仅前视：只留 CAM_FRONT；全关：available 全假；raw6 仍保留原六路
        self.assertTrue(torch.equal(v3_masks.available_views(raw, "only_front", RING),
                                    raw & torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.bool)))
        self.assertFalse(bool(v3_masks.available_views(raw, "none", RING).any()))
        self.assertTrue(torch.equal(raw, baseline))

    def test_raw6_condition_bytes_identical_with_permuted_names(self):
        generator = torch.Generator().manual_seed(11)
        raw_canonical = torch.rand(48, 6, generator=generator) > 0.5
        perm = [4, 2, 0, 5, 1, 3]
        names = tuple(RING[index] for index in perm)
        raw_named = raw_canonical[:, perm].contiguous()
        results = []
        for condition in ("clean", "only_front", "none"):
            canonical = v3_masks.canonicalize_views(raw_named, names)
            self.assertTrue(torch.equal(canonical, raw_canonical))
            available = v3_masks.available_views(raw_named, condition, names=names)
            results.append((canonical.clone(), available.clone()))
        for canonical, _ in results[1:]:
            self.assertTrue(torch.equal(canonical, results[0][0]))
        self.assertTrue(torch.equal(results[0][1], raw_canonical))
        self.assertTrue(torch.equal(results[1][1], raw_canonical
                                    & torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.bool)))
        self.assertFalse(bool(results[2][1].any()))

    def test_two_valid_cameras_missing_one_and_all_empty(self):
        raw = torch.zeros(4, 6, dtype=torch.bool)
        raw[0, 0] = raw[0, 1] = True           # 前视+前右：front 与 other 同时真、overlap 真
        raw[1, 2] = True                       # 仅后右：other，不 front，不 overlap
        raw[2, 3] = raw[2, 4] = True           # 缺 CAM_FRONT：other + overlap
        raw[3] = False                         # 全空：outside
        parts = v3_masks.regions(raw)
        self.assertEqual(parts["front"].tolist(), [True, False, False, False])
        self.assertEqual(parts["other"].tolist(), [False, True, True, False])
        self.assertEqual(parts["outside"].tolist(), [False, False, False, True])
        self.assertEqual(parts["overlap"].tolist(), [True, False, True, False])
        missing_back = tuple(name for name in RING if name != "CAM_BACK")
        available = v3_masks.available_views(raw, missing_back, names=RING)
        self.assertFalse(bool(available[:, 3].any()))
        self.assertTrue(torch.equal(available[:, [0, 1, 2, 4, 5]], raw[:, [0, 1, 2, 4, 5]]))
        # 全空
        empty = torch.zeros(5, 6, dtype=torch.bool)
        empty_parts = v3_masks.regions(empty)
        self.assertTrue(bool(empty_parts["outside"].all()))
        self.assertFalse(bool(empty_parts["front"].any() or empty_parts["other"].any()
                              or empty_parts["overlap"].any()))
        coord = torch.zeros(5, 6, 2)
        legal = v3_masks.legal_views(coord, empty, PATCH, GRID)
        self.assertFalse(bool(legal.any()))
        self.assertFalse(bool(v3_masks.write_views(legal).any()))
        self.assertEqual(v3_masks.partition_report(empty)["outside"], 5)

    def test_invalid_camera_sets_raise(self):
        raw = torch.zeros(3, 6, dtype=torch.bool)
        for bad in (("CAM_FRONT", "CAM_NOPE"), ("CAM_FRONT", "CAM_FRONT")):
            with self.assertRaises(ValueError):
                v3_masks.keep_camera_mask(bad, RING)
        # 合法集合：缺一路（五路）是临时掉线工况，不应报错；缺的那一路 available 为假
        five = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT")
        keep_five = v3_masks.keep_camera_mask(five, RING)
        self.assertEqual(keep_five.tolist(), [True, True, True, True, True, False])
        with self.assertRaises(ValueError):
            v3_masks.keep_camera_mask([1, 0, 1], RING)
        with self.assertRaises(ValueError):
            v3_masks.keep_camera_mask([1, 0, 1, 0, 0, 2], RING)
        with self.assertRaises(ValueError):
            v3_masks.keep_camera_mask("bogus", RING)
        with self.assertRaises(ValueError):
            v3_masks.available_views(raw, "clean", names=RING[:5])
        with self.assertRaises(ValueError):
            v3_masks.available_views(raw, "clean", names=("CAM_FRONT",) * 6)
        with self.assertRaises(ValueError):
            v3_masks.regions(torch.zeros(3, 5, dtype=torch.bool))
        with self.assertRaises(ValueError):
            v3_masks.canonicalize_views(raw, ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                                              "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")[:5])

    def test_write_views_optional_filter(self):
        legal = torch.tensor([[True, True, False, False, False, False],
                              [True, False, True, True, False, False],
                              [False, False, False, False, False, False]])
        default = v3_masks.write_views(legal)
        self.assertTrue(torch.equal(default, legal))
        self.assertIsNot(default, legal)
        accepted = torch.tensor([[True, False, True, True, True, True],
                                 [False, False, True, False, True, True],
                                 [True, True, True, True, True, True]])
        written = v3_masks.write_views(legal, accepted)
        self.assertEqual(written.tolist(), [[True, False, False, False, False, False],
                                            [False, False, True, False, False, False],
                                            [False, False, False, False, False, False]])
        self.assertTrue(torch.equal(written, legal & accepted))
        with self.assertRaises(ValueError):
            v3_masks.write_views(legal, accepted[:, :5])
        with self.assertRaises(ValueError):
            v3_masks.write_views(legal[:, :5])
        with self.assertRaises(ValueError):
            v3_masks.write_views(torch.tensor([[True, True]]), torch.tensor([[True, True]]))

    def test_layer_masks_stack(self):
        coord, raw6, _ = _six_point_inputs()
        coord = coord.clone()
        # p4 前视外再打开第 2 路并给合法坐标：两层都合法 → 两有效相机
        raw6 = raw6.clone()
        raw6[4, 2] = True
        coord[4, 2] = torch.tensor([14.0, 14.0])
        stack = v3_masks.layer_masks(raw6, coord, names=RING, keep_camera="clean",
                                     patch_size=PATCH, feature_hw=GRID)
        self.assertEqual(stack["legal"].any(-1).tolist(), EXPECTED_SIX)
        self.assertEqual(stack["legal"][4].nonzero().reshape(-1).tolist(), [0, 2])
        self.assertTrue(torch.equal(stack["write_views"], stack["legal"]))
        self.assertEqual(stack["raw6"].sum().item(), 5 + 1)
        # 固定区只看 raw6（未施加工况、未经 legal 过滤）：p1/p2/p3 前视原掩码为真即归 front
        self.assertEqual(stack["regions"]["front"].tolist(), [True, True, True, True, True, False])
        self.assertEqual(stack["regions"]["other"].tolist(), [False] * 6)
        self.assertEqual(stack["regions"]["outside"].tolist(), [False, False, False, False, False, True])
        self.assertEqual(stack["overlap"].tolist(), [False, False, False, False, True, False])
        accepted = torch.zeros_like(stack["legal"])
        accepted[0, 0] = True
        filtered = v3_masks.layer_masks(raw6, coord, keep_camera="only_front",
                                        patch_size=PATCH, feature_hw=GRID, accepted=accepted)
        self.assertEqual(filtered["legal"].any(-1).tolist(),
                         [True, False, False, False, True, False])
        self.assertEqual(filtered["write_views"].nonzero().tolist(), [[0, 0]])
        self.assertTrue(torch.equal(filtered["raw6"], raw6))


# ====================================================================== 深度
class TestDepth(unittest.TestCase):
    def test_tau_and_gap_formula(self):
        z = torch.tensor([0.0, 5.0, 10.0, 50.0, 100.0], dtype=torch.float64)
        tau = v3_depth.tau(z)
        for actual, expected in zip(tau.tolist(), [0.30, 0.35, 0.40, 0.80, 1.30]):
            self.assertTrue(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12))
        self.assertTrue(math.isclose(float(v3_depth.tau(50.0)), 0.80, abs_tol=1e-12))
        # gap = max(0, z - zmin)
        g = v3_depth.gap(torch.tensor([5.0, 3.0, 4.0, 4.0]),
                         torch.tensor([4.0, 4.0, 4.0, 3.0]))
        self.assertEqual(g.tolist(), [1.0, 0.0, 0.0, 1.0])
        self.assertTrue(bool(torch.isnan(v3_depth.gap(5.0, float("nan")))))
        self.assertEqual(v3_depth.positive_depth(torch.tensor([5.0, 0.0, -1.0, float("nan"),
                                                               float("inf")])).tolist(),
                         [True, False, False, False, False])

    def test_depth_map_min_positive_window_and_border_clip(self):
        height, width = 8, 16
        z = torch.tensor([5.0, 4.0, 0.0, -1.0, float("nan"), float("inf"), 2.0, 2.0,
                          7.0, 9.0])
        u = torch.tensor([10.2, 11.2, 3.2, 3.2, 3.2, 3.2, 0.5, 0.5, 20.2, 10.9])
        v = torch.tensor([2.2, 3.2, 3.2, 3.2, 3.2, 3.2, 1.2, 1.2, 1.2, 30.0])
        zmin, support = v3_depth.depth_map(z, u, v, height, width, window=3)
        self.assertEqual(tuple(zmin.shape), (height, width))
        self.assertEqual(tuple(support.shape), (height, width))
        # 有限正 z 才进图：0/-1/NaN/inf 与越界回波不产生支持
        self.assertEqual(int(support.sum()), 20)
        self.assertTrue(math.isclose(float(zmin[2, 10]), 4.0))    # 同格 5 与邻格 4 → 3×3 最小取 4
        self.assertTrue(math.isclose(float(zmin[2, 9]), 5.0))     # 3×3 内只有 (2,10) 的 5
        self.assertTrue(math.isclose(float(zmin[3, 10]), 4.0))
        self.assertTrue(math.isclose(float(zmin[0, 0]), 2.0))     # 裁边：边界格仍取到 (1,0) 的 2
        self.assertTrue(math.isclose(float(zmin[2, 1]), 2.0))
        self.assertTrue(math.isclose(float(zmin[4, 12]), 4.0))
        # 窗口外/越界/非正回波处为 unknown：support=False 且 zmin=NaN（不是 0/inf）
        for row, col in ((0, 0 + 3), (0, 8), (2, 8), (4, 9), (2, 15), (7, 10)):
            if not bool(support[row, col]):
                self.assertTrue(math.isnan(float(zmin[row, col])), (row, col, float(zmin[row, col])))
        self.assertFalse(bool(support[2, 8]))
        self.assertFalse(bool(support[4, 9]))
        self.assertFalse(bool(support[2, 15]))
        self.assertTrue(math.isnan(float(zmin[2, 8])))
        self.assertTrue(math.isnan(float(zmin[4, 9])))
        # 用户给的 u=20.2/v=1.2 越界回波 (7.0/9.0) 不得进入任何格
        self.assertTrue(bool(torch.isnan(zmin[:, 14:]).all()) or float(zmin[:, 14:][support[:, 14:]].min()) >= 4.0)
        # window=1 不做邻域：只取本格最小
        raw_min, raw_support = v3_depth.depth_map(z, u, v, height, width, window=1)
        self.assertTrue(math.isclose(float(raw_min[2, 10]), 5.0))
        self.assertTrue(math.isclose(float(raw_min[3, 11]), 4.0))
        self.assertFalse(bool(raw_support[2, 11]))
        for bad in (0, 2, 4, -1):
            with self.assertRaises(ValueError):
                v3_depth.depth_map(z, u, v, height, width, window=bad)
        stats = v3_depth.depth_stats(zmin, support)
        self.assertEqual(stats["cells"], 128)
        self.assertEqual(stats["supported_cells"], 20)
        self.assertEqual(stats["empty_cells"], 108)
        self.assertTrue(math.isclose(stats["support_ratio"], 20 / 128))

    def test_unknown_and_boundary_strictness(self):
        # 单格深度图（window=1）便于精确控制：只放一个回波在像素 (2,2)，z=4.0
        z_echo = torch.tensor([4.0], dtype=torch.float64)
        u_echo = torch.tensor([2.5], dtype=torch.float64)
        v_echo = torch.tensor([2.5], dtype=torch.float64)
        zmin_map, support_map = v3_depth.depth_map(z_echo, u_echo, v_echo, 6, 6, window=1)
        self.assertTrue(bool(support_map[2, 2]))
        # 已知且 gap>tau → reject；gap<tau → accept；gap 被 clamp 到 0
        zq = torch.tensor([5.0, 4.2, 4.0, 3.0], dtype=torch.float64)
        uq = torch.tensor([2.5, 2.5, 2.5, 2.5], dtype=torch.float64)
        vq = torch.tensor([2.5, 2.5, 2.5, 2.5], dtype=torch.float64)
        res = v3_depth.depth_residuals(zq, uq, vq, 6, 6, window=1,
                                       zmin_map=zmin_map, support_map=support_map)
        self.assertEqual(res["known"].tolist(), [True, True, True, True])
        for actual, expected in zip(res["gap"].tolist(), [1.0, 0.2, 0.0, 0.0]):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(float(res["tau"][0]), 0.35, places=12)
        self.assertEqual(res["reject"].tolist(), [True, False, False, False])
        self.assertEqual(res["accepted"].tolist(), [False, True, True, True])
        self.assertEqual(res["unknown"].tolist(), [False, False, False, False])
        # 边界：gap 与 tau 极接近/相等时不误拒（严格大于才拒）
        zmin_map2 = torch.full((6, 6), float("nan"), dtype=torch.float64)
        support_map2 = torch.zeros(6, 6, dtype=torch.bool)
        zmin_map2[1, 1] = 3.66          # z=4.0: gap=0.33999999999999986 <= tau=0.34
        support_map2[1, 1] = True
        edge = v3_depth.depth_residuals(torch.tensor([4.0]), torch.tensor([1.5]),
                                        torch.tensor([1.5]), 6, 6, window=1,
                                        zmin_map=zmin_map2, support_map=support_map2)
        self.assertLessEqual(float(edge["gap"][0]), float(edge["tau"][0]) + 1e-15)
        self.assertFalse(bool(edge["reject"][0]))
        # 超过 tau 一点点 → 拒
        zmin_map3 = torch.full((6, 6), float("nan"), dtype=torch.float64)
        support_map3 = torch.zeros(6, 6, dtype=torch.bool)
        zmin_map3[1, 1] = 3.65          # gap=0.35 > tau=0.34
        support_map3[1, 1] = True
        over = v3_depth.depth_residuals(torch.tensor([4.0]), torch.tensor([1.5]),
                                        torch.tensor([1.5]), 6, 6, window=1,
                                        zmin_map=zmin_map3, support_map=support_map3)
        self.assertTrue(bool(over["reject"][0]))
        # unknown：查询像素 (4,4) 无任何回波 → 不按 0 填；accepted=True（保留）、reject=False
        zq2 = torch.tensor([5.0, 0.0, float("nan")], dtype=torch.float64)
        uq2 = torch.tensor([4.5, 2.5, 2.5], dtype=torch.float64)
        vq2 = torch.tensor([4.5, 2.5, 2.5], dtype=torch.float64)
        unknown = v3_depth.depth_residuals(zq2, uq2, vq2, 6, 6, window=1,
                                           zmin_map=zmin_map2, support_map=support_map2)
        self.assertEqual(unknown["known"].tolist(), [False, False, False])
        self.assertEqual(unknown["unknown"].tolist(), [True, True, True])
        self.assertTrue(bool(torch.isnan(unknown["gap"]).all()))
        self.assertTrue(bool(torch.isnan(unknown["tau"]).all()))
        self.assertTrue(bool(torch.isnan(unknown["zmin"]).all()))
        self.assertEqual(unknown["reject"].tolist(), [False, False, False])
        self.assertEqual(unknown["accepted"].tolist(), [True, True, True])
        summary = v3_depth.residual_summary(unknown)
        self.assertEqual((summary["total"], summary["known"], summary["unknown"]), (3, 0, 3))
        self.assertIsNone(summary["gap_median_m"])
        self.assertIsNone(summary["gap_p95_m"])
        self.assertIsNone(summary["tau_median_m"])
        self.assertEqual(summary["accepted"], 3)
        # JSON 安全：NaN/inf → None → null；allow_nan=False 可序列化
        payload = {"median": v3_depth.safe_number(float("nan")),
                   "p95": v3_depth.safe_number(torch.tensor(float("inf"))),
                   "ok": v3_depth.safe_number(torch.tensor(0.3434343434), digits=4),
                   "summary": summary}
        text = json.dumps(payload, allow_nan=False)
        loaded = json.loads(text)
        self.assertIsNone(loaded["median"])
        self.assertIsNone(loaded["p95"])
        self.assertEqual(loaded["ok"], 0.3434)
        self.assertNotIn("NaN", text)

    def test_unlabelled_echoes_participate_but_do_not_score(self):
        # 同一像素三个回波：-1 与 255 为无标签，3 为有标签；无标签更近 → 必须参与深度竞争
        labels = torch.tensor([-1, 255, 3])
        labelled = v3_depth.labelled_mask(labels)
        self.assertEqual(labelled.tolist(), [False, False, True])
        z = torch.tensor([2.0, 3.0, 5.0])
        u = torch.tensor([4.5, 4.5, 4.5])
        v = torch.tensor([4.5, 4.5, 4.5])
        zmin, support = v3_depth.depth_map(z, u, v, 10, 10, window=3)
        self.assertTrue(bool(support[4, 4]))
        self.assertTrue(math.isclose(float(zmin[4, 4]), 2.0), "无标签近回波必须进入 3×3 最小深度")
        # 查询有标签点 z=5：gap=3.0 > tau=0.35 → 判跳变；若无标签回波被错误剔除，zmin 会是 5 或 3
        # 复用含无标签回波的深度图（生产路径同帧同相机建一次图再逐查询点采样）
        res = v3_depth.depth_residuals(torch.tensor([5.0], dtype=torch.float64),
                                       torch.tensor([4.5], dtype=torch.float64),
                                       torch.tensor([4.5], dtype=torch.float64), 10, 10, window=3,
                                       zmin_map=zmin, support_map=support)
        self.assertTrue(math.isclose(float(res["gap"][0]), 3.0))
        self.assertTrue(bool(res["reject"][0]))
        # 只对计分侧：三个回波中只有一个带标签；深度图不看标签
        self.assertEqual(int(labelled.sum()), 1)
        self.assertFalse(bool(labelled[0]) or bool(labelled[1]))
        # 若不传无标签回波（错误做法），zmin 变为 5 → gap=0 不拒；对照说明无标签回波确实起作用
        zmin_only, _ = v3_depth.depth_map(torch.tensor([5.0]), torch.tensor([4.5]),
                                          torch.tensor([4.5]), 10, 10, window=3)
        self.assertTrue(math.isclose(float(zmin_only[4, 4]), 5.0))

    def test_depth_filter_write_views_unknown_retained(self):
        z = torch.tensor([[5.0, 3.0, 0.0, 9.0, 3.0, 3.0],
                          [4.0, 3.0, 3.0, 3.0, 3.0, 3.0]])
        u = torch.tensor([[2.2, 7.2, 40.2, 15.2, 20.2, 20.2],
                          [2.2, 30.2, 30.2, 30.2, 30.2, 30.2]])
        v = torch.tensor([[2.2, 7.2, 40.2, 15.2, 20.2, 20.2],
                          [2.2, 30.2, 30.2, 30.2, 30.2, 30.2]])
        legal = torch.tensor([[True, True, True, False, True, True],
                              [True, True, False, True, True, True]])
        filtered = v3_depth.depth_filter(legal, z, u, v, height=64, width=64)
        written = filtered["write_views"]
        self.assertEqual(written.tolist(), [[False, True, True, False, True, True],
                                            [True, True, False, True, True, True]])
        self.assertEqual(filtered["rejected_views"].tolist(), [[True, False, False, False, False, False],
                                                               [False] * 6])
        self.assertEqual(filtered["unknown_views"].tolist(), [[False, False, True, False, False, False],
                                                              [False] * 6])
        counts = filtered["counts"]
        self.assertEqual(counts["legal_views"], 10)
        self.assertEqual(counts["known_legal_views"], 9)
        self.assertEqual(counts["unknown_legal_views"], 1)
        self.assertEqual(counts["rejected_views"], 1)
        self.assertEqual(counts["accepted_legal_views"], 9)
        self.assertTrue(math.isclose(counts["rejected_ratio"], 0.1))
        self.assertTrue(math.isclose(counts["unknown_ratio"], 0.1))
        self.assertTrue(torch.equal(written, v3_masks.write_views(legal, filtered["accepted"])))
        # 不跨相机借深度：view1 的 p1 在 (30,30)，不能支持 view2 p0 在 (40,40)；p0 view2 自身 z=0 非正 → unknown
        self.assertTrue(bool(filtered["unknown_views"][0, 2]))
        # 全空 legal：比值为 None，不写 NaN
        empty = v3_depth.depth_filter(torch.zeros(2, 6, dtype=torch.bool), z, u, v, height=64, width=64)
        self.assertIsNone(empty["counts"]["rejected_ratio"])
        self.assertIsNone(empty["counts"]["unknown_ratio"])
        self.assertFalse(bool(empty["write_views"].any()))
        with self.assertRaises(ValueError):
            v3_depth.depth_filter(legal[:, :5], z, u, v, height=64, width=64)


# ====================================================================== pipeline.NamedCameraReader
class FakeDataset:
    """最小 data_root 数据集替身：get_data 每次返回新鲜数组，模拟上游原始帧。"""

    def __init__(self, cams=RING):
        self.data_list = [{"cams": tuple(cams), "scene_token": "scene_a", "sample_token": "sample_a",
                           "lidar_token": "lidar_tok_0"} for _ in range(2)]
        self.raw_coord = np.arange(15, dtype=np.float32).reshape(5, 3)
        self.raw_segment = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        self.raw_mask, self.raw_image_coord = self._raw(cams)
        # 上游 NuScenesDataset.get_data 的原始帧契约：np.stack(images) -> (CAM, H, W, 3)。
        # 回归：曾按特征批 (V, C, H, W) 取最后两维，把 W 读成 3，几乎所有合法视角被判越界。
        self.raw_image = np.zeros((6, IMAGE_HW[0], IMAGE_HW[1], 3), dtype=np.uint8)
        self.calls = 0

    @staticmethod
    def _raw(cams):
        """规范化列序下的 raw6/coord，再按 cams 列序重排。"""
        mask = torch.zeros(5, 6, dtype=torch.bool)
        mask[0, 0] = True                        # 仅前视
        mask[1, 0] = mask[1, 1] = True           # 前视+前右
        mask[2, 3] = True                        # 仅后视
        mask[4, :] = True                        # 六路全开
        coord = torch.zeros(5, 6, 2, dtype=torch.float32)
        coord[..., 0] = 20.0
        coord[..., 1] = 10.0
        coord[0, 5, 0] = float("nan")            # 关闭的第 5 路 NaN
        coord[1, 0, 0] = 672.0                   # 前视越界 u=672
        coord[2, 1, 0] = -5.0                    # 关闭列负值
        coord[4, 3, 1] = 378.0                   # 后视 v=378 越界
        coord[4, 5, 0] = float("nan")            # 第 5 路 NaN
        perm = [RING.index(name) for name in cams]
        return mask[:, perm].numpy().copy(), coord[:, perm, :].numpy().copy()

    def get_data(self, index):
        self.calls += 1
        return {"name": f"lidar_tok_{index}", "coord": self.raw_coord.copy(),
                "segment": self.raw_segment.copy(), "image_mask": self.raw_mask.copy(),
                "image_coord": self.raw_image_coord.copy(), "image": self.raw_image.copy()}


class TestNamedCameraReader(unittest.TestCase):
    def test_original_semantics_unchanged(self):
        dataset = FakeDataset()
        reader = pipeline.NamedCameraReader(dataset, dataset.get_data, "clean")
        frame = reader(0)
        coords, frustum, labels = reader.original
        self.assertTrue(np.array_equal(coords, dataset.raw_coord))
        self.assertTrue(np.array_equal(frustum, dataset.raw_mask.any(-1)))
        self.assertTrue(np.array_equal(labels, dataset.raw_segment))
        self.assertIsNot(coords, dataset.raw_coord)
        self.assertTrue(np.array_equal(frame["image_mask"], dataset.raw_mask))
        # raw6 规范列序、逐位等于原始未切换掩码
        self.assertTrue(np.array_equal(reader.raw6, dataset.raw_mask))
        self.assertEqual(reader.raw6.dtype, np.bool_)
        self.assertTrue(np.array_equal(reader.origin_index, np.arange(5)))
        self.assertTrue(np.array_equal(reader.origin_coord, dataset.raw_coord))
        self.assertTrue(np.array_equal(reader.origin_labels, dataset.raw_segment))
        self.assertEqual(reader.origin_identity["frame_name"], "lidar_tok_0")
        self.assertEqual(reader.origin_identity["n_origin"], 5)
        self.assertEqual(reader.origin_identity["condition"], "clean")
        self.assertEqual(reader.origin_meta["scene_token"], "scene_a")
        self.assertTrue(reader.origin_legal_bounds_checked)

    def test_raw_channel_last_and_feature_channel_first_shapes(self):
        """原始 (CAM,H,W,3) 与合成 (V,C,H,W) 都能取到正确 H/W；坐标边界判定不变。"""
        dataset = FakeDataset()
        self.assertEqual(dataset.raw_image.shape, (6, IMAGE_HW[0], IMAGE_HW[1], 3))
        expected = [[True, False, False, False, False, False],
                    [False, True, False, False, False, False],
                    [False, False, False, True, False, False],
                    [False] * 6,
                    [True, True, True, False, True, False]]
        for shape in ((6, IMAGE_HW[0], IMAGE_HW[1], 3), (6, 3, IMAGE_HW[0], IMAGE_HW[1])):
            with self.subTest(shape=shape):
                dataset.raw_image = np.zeros(shape, dtype=np.uint8)
                reader = pipeline.NamedCameraReader(dataset, dataset.get_data, "clean")
                reader(0)
                self.assertTrue(reader.origin_legal_bounds_checked)
                self.assertEqual(reader.origin_legal_views.tolist(), expected)

    def test_legal_views_and_raw6_across_conditions(self):
        dataset = FakeDataset()
        raws, originals, legals = {}, {}, {}
        for condition in ("clean", "only_front", "none"):
            reader = pipeline.NamedCameraReader(dataset, dataset.get_data, condition)
            frame = reader(0)
            raws[condition] = reader.raw6.copy()
            originals[condition] = (reader.original[0].copy(), reader.original[1].copy(),
                                    reader.original[2].copy(), frame["image_mask"].copy())
            legals[condition] = reader.origin_legal_views.copy()
        # raw6 对正常/仅前视/关图字节一致
        self.assertTrue(np.array_equal(raws["clean"], raws["only_front"]))
        self.assertTrue(np.array_equal(raws["clean"], raws["none"]))
        self.assertTrue(np.array_equal(raws["clean"], dataset.raw_mask))
        # 旧 original 仍是"切换后 mask.any"：三种工况不同
        self.assertEqual(originals["clean"][1].tolist(), [True, True, True, False, True])
        self.assertEqual(originals["only_front"][1].tolist(), [True, True, False, False, True])
        self.assertEqual(originals["none"][1].tolist(), [False] * 5)
        self.assertEqual(originals["only_front"][3].tolist(),
                         [[True, False, False, False, False, False],
                          [True, False, False, False, False, False],
                          [False] * 6, [False] * 6, [True, False, False, False, False, False]])
        self.assertFalse(bool(originals["none"][3].any()))
        # 原点身份/坐标/标签三种工况逐位一致
        for condition in ("only_front", "none"):
            self.assertTrue(np.array_equal(originals[condition][0], originals["clean"][0]))
            self.assertTrue(np.array_equal(originals[condition][2], originals["clean"][2]))
        # origin_legal_views（规范列序）：
        expected_clean = [[True, False, False, False, False, False],    # p0: 前视有效；第5路 NaN/关
                          [False, True, False, False, False, False],    # p1: 前视 u=672 越界；前右有效
                          [False, False, False, True, False, False],    # p2: 仅后视有效
                          [False] * 6,                                   # p3: 全空
                          [True, True, True, False, True, False]]        # p4: 后视 v=378 越界、第5路 NaN
        self.assertEqual(legals["clean"].tolist(), expected_clean)
        expected_front = [[True, False, False, False, False, False],
                          [False] * 6,                                   # 前视越界且只有前视可用
                          [False] * 6, [False] * 6,
                          [True, False, False, False, False, False]]
        self.assertEqual(legals["only_front"].tolist(), expected_front)
        self.assertFalse(bool(legals["none"].any()))
        # origin_available 规范列序：前视=raw6 第0列；全关全假
        reader_front = pipeline.NamedCameraReader(dataset, dataset.get_data, "only_front")
        reader_front(0)
        self.assertTrue(np.array_equal(reader_front.origin_available,
                                       raws["clean"] & np.array([True, False, False, False, False, False])))
        reader_none = pipeline.NamedCameraReader(dataset, dataset.get_data, "none")
        reader_none(0)
        self.assertFalse(bool(reader_none.origin_available.any()))

    def test_permuted_camera_names_and_extras(self):
        cams = tuple(reversed(RING))
        dataset = FakeDataset(cams=cams)
        reader = pipeline.NamedCameraReader(dataset, dataset.get_data, "clean", attach_extras=True)
        frame = reader(1)
        # raw6 按相机名校准回 RING 列序，与规范构造的 raw 一致
        canonical_mask, canonical_coord = FakeDataset._raw(RING)
        self.assertTrue(np.array_equal(reader.raw6, canonical_mask))
        # 返回给上游的 image_mask 仍按 data_list 的列序（上游按自己的 cams 列序赋图）
        self.assertTrue(np.array_equal(frame["image_mask"], dataset.raw_mask))
        expected_legal = v3_masks.legal_views(
            torch.from_numpy(canonical_coord), torch.from_numpy(canonical_mask),
            PATCH, GRID).numpy()
        self.assertTrue(np.array_equal(reader.origin_legal_views, expected_legal))
        extras = frame["v3_frame_info"]
        self.assertTrue(np.array_equal(extras["raw6"], reader.raw6))
        self.assertTrue(np.array_equal(extras["origin_index"], np.arange(5)))
        self.assertTrue(np.array_equal(extras["origin_coord"], dataset.raw_coord))
        self.assertTrue(np.array_equal(extras["origin_legal_views"], expected_legal))
        self.assertEqual(extras["frame_name"], "lidar_tok_1")
        self.assertEqual(extras["condition"], "clean")
        # 默认 attach_extras=False 不引入未知键
        plain = pipeline.NamedCameraReader(dataset, dataset.get_data, "clean")(0)
        self.assertNotIn("v3_frame_info", plain)

    def test_invalid_cameras_and_condition_raise(self):
        dataset = FakeDataset(cams=("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                                    "CAM_BACK", "CAM_BACK_LEFT"))
        # 构造时列数不符：get_data 返回 6 列而 cams 5 个 → 列校验报错
        reader = pipeline.NamedCameraReader(dataset, dataset.get_data, "clean")
        with self.assertRaises(ValueError):
            reader(0)
        with self.assertRaises(ValueError):
            pipeline.NamedCameraReader(FakeDataset(), FakeDataset().get_data, "bogus")
        # 相机集合是六路但名字不在协议集合 → selected_views/条件实现报错（only_front 找 CAM_FRONT 仍在却 set 不等）
        bad = FakeDataset()
        bad.data_list[0]["cams"] = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                                    "CAM_BACK", "CAM_BACK_LEFT", "CAM_NOPE")
        reader_bad = pipeline.NamedCameraReader(bad, bad.get_data, "clean")
        with self.assertRaises(ValueError):
            reader_bad(0)


# ====================================================================== F01a（B）
class CaptureModel(nn.Module):
    """记录 install_forward 写入的 data 键；不执行真实骨干。"""

    def __init__(self, patch=14):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.img_enc = types.SimpleNamespace(patch_size=patch) if patch is not None \
            else types.SimpleNamespace()
        self.seen = None

    def forward(self, data):
        self.seen = dict(data)
        return {"ok": True}


class TestF01aStatsAndMaskPassing(unittest.TestCase):
    def test_tensor_summary_empty_is_null(self):
        summary = fivi_model._tensor_summary(torch.empty(0, 32))
        self.assertEqual(summary, {"mean": None, "var": None})
        text = json.dumps(summary, allow_nan=False)
        self.assertEqual(text, '{"mean": null, "var": null}')
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        summary = fivi_model._tensor_summary(values)
        self.assertAlmostEqual(summary["mean"], 2.5, places=6)
        self.assertAlmostEqual(summary["var"], 1.25, places=6)
        # 非空却非有限：报错，不静默换 NaN/0
        for bad in (torch.tensor([[float("nan"), 1.0]]), torch.tensor([[float("inf"), 1.0]])):
            with self.assertRaises(RuntimeError):
                fivi_model._tensor_summary(bad)

    def test_empty_projection_stats_null_json_and_csv_blank(self):
        stats = fivi_model.LevelStats(enabled=True)
        layer = types.SimpleNamespace(lab_stats=stats, lab_level=0,
                                      proj_image_feat=nn.Sequential(nn.Linear(4, 8)))
        # 情形 1：整批零行（rows=0）
        fivi_model._record_injection(layer, torch.empty(0, 4), torch.empty(0, 8),
                                     torch.zeros(0, dtype=torch.bool))
        snap_zero = stats.snapshot()
        self.assertEqual(snap_zero["dec0_rows"], 0.0)
        self.assertEqual(snap_zero["dec0_proj_rows"], 0.0)
        self.assertIsNone(snap_zero["dec0_proj_in_mean"])
        self.assertIsNone(snap_zero["dec0_proj_in_var"])
        self.assertIsNone(snap_zero["dec0_valid_ratio"])
        json.dumps(snap_zero, allow_nan=False)
        # 情形 2：有行但整批无有效行（valid_rows 空投影）：proj_rows=0、统计 null、无效残差 0
        applied = torch.zeros(3, 8)
        fivi_model._record_injection(layer, torch.empty(0, 4), applied,
                                     torch.zeros(3, dtype=torch.bool))
        snap = stats.snapshot()
        self.assertEqual(snap["dec0_rows"], 3.0)
        self.assertEqual(snap["dec0_proj_rows"], 0.0)
        self.assertIsNone(snap["dec0_proj_in_mean"])
        self.assertIsNone(snap["dec0_proj_in_var"])
        self.assertEqual(snap["dec0_valid_ratio"], 0.0)
        self.assertEqual(snap["dec0_invalid_res_norm"], 0.0)
        self.assertNotIn("dec0_invalid_proj_norm", snap)
        # 多步合并：空步的 null 不被当作 0；全空 → None；有数值步 → 数值均值
        accumulator = {}
        fivi_model.merge_snapshot(accumulator, snap)
        fivi_model.merge_snapshot(accumulator, snap)
        merged = fivi_model.merged_mean(accumulator)
        self.assertIsNone(merged["dec0_proj_in_mean"])
        self.assertIsNone(merged["dec0_proj_in_var"])
        self.assertEqual(merged["dec0_proj_rows"], 0.0)
        # JSON：null（allow_nan=False 可序列化）；CSV：空字符串
        payload = {"last_epoch_level_stats": merged}
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        loaded = json.loads(text)
        self.assertIsNone(loaded["last_epoch_level_stats"]["dec0_proj_in_mean"])
        self.assertIsNone(loaded["last_epoch_level_stats"]["dec0_proj_in_var"])
        self.assertNotIn("NaN", text)
        fivi_model.merge_snapshot(accumulator, {"dec0_proj_rows": 4.0, "dec0_proj_in_mean": 2.0,
                                                "dec0_proj_in_var": 1.0})
        merged = fivi_model.merged_mean(accumulator)
        self.assertAlmostEqual(merged["dec0_proj_rows"], 4.0 / 3.0)
        self.assertAlmostEqual(merged["dec0_proj_in_mean"], 2.0)
        self.assertAlmostEqual(merged["dec0_proj_in_var"], 1.0)
        # 有数值观测的步之后按数值求均值，不再写 null
        self.assertEqual(json.loads(json.dumps({"stats": merged}, allow_nan=False))["stats"]
                         ["dec0_proj_in_mean"], 2.0)
        columns = ["epoch", "dec0_rows", "dec0_proj_rows", "dec0_proj_in_mean", "dec0_proj_in_var"]
        row = {"epoch": 1, **snap}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epochs.csv"
            record_mod.ensure_epochs_csv(path, columns)
            record_mod.append_epoch_row(path, columns, row)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[0], columns)
        self.assertEqual(rows[1][0], "1")
        self.assertEqual(rows[1][2], "0.0")
        self.assertEqual(rows[1][3], "")      # 均值空
        self.assertEqual(rows[1][4], "")      # 方差空
        # 数值步的 CSV 仍写数值
        row2 = {"epoch": 2, **fivi_model.LevelStats(enabled=False).snapshot()}
        row2.update({"dec0_proj_rows": 4.0, "dec0_proj_in_mean": 2.5, "dec0_proj_in_var": 1.25})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epochs.csv"
            record_mod.ensure_epochs_csv(path, columns)
            record_mod.append_epoch_row(path, columns, row2)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[1][2:], ["4.0", "2.5", "1.25"])

    def test_single_valid_row_batch_norm_running_stats(self):
        torch.manual_seed(0)
        layer = types.SimpleNamespace(training=True,
                                      proj_image_feat=nn.Sequential(nn.Linear(4, 8),
                                                                    nn.BatchNorm1d(8)))
        bn = layer.proj_image_feat[1]
        before = {key: value.detach().clone() for key, value in bn.state_dict().items()
                  if key.startswith("running_") or key == "num_batches_tracked"}
        rows = torch.randn(1, 4, requires_grad=True)
        out = fivi_model._project_rows(layer, rows)
        self.assertEqual(tuple(out.shape), (1, 8))
        self.assertTrue(bool(torch.isfinite(out).all()))
        after = {key: value.detach().clone() for key, value in bn.state_dict().items()
                 if key.startswith("running_") or key == "num_batches_tracked"}
        for key in before:
            self.assertTrue(torch.equal(before[key], after[key]), f"单行训练前向不得更新 {key}")
        # 与"running stats 前向"的手算一致（eval 语义，momentum=0）
        manual = layer.proj_image_feat[0](rows)
        manual = F.batch_norm(manual, bn.running_mean, bn.running_var, bn.weight, bn.bias,
                              False, 0.0, bn.eps)
        self.assertTrue(torch.allclose(out, manual, atol=1e-6))
        # 两行训练前向仍正常更新 running stats（单行特例不破坏常规路径）
        fivi_model._project_rows(layer, torch.randn(2, 4))
        self.assertNotEqual(int(bn.num_batches_tracked.item()), int(before["num_batches_tracked"]))
        # eval 态单行直接走模块（不更新）
        layer_eval = types.SimpleNamespace(training=False,
                                           proj_image_feat=nn.Sequential(nn.Linear(4, 8),
                                                                         nn.BatchNorm1d(8)))
        layer_eval.proj_image_feat[1].eval()
        out_eval = fivi_model._project_rows(layer_eval, torch.randn(1, 4))
        self.assertTrue(bool(torch.isfinite(out_eval).all()))

    def test_install_forward_passes_legal_views_and_sanitizes_invalid_coords(self):
        coord, mask, _ = _six_point_inputs()
        data = {"image_mask": mask, "image_coord": coord,
                "image": torch.zeros(1, 6, 3, IMAGE_HW[0], IMAGE_HW[1]),
                "coord": torch.randn(6, 3), "offset": torch.tensor([6])}
        model = CaptureModel(patch=14)
        fivi_model.install_forward(model)
        model(data)
        seen = model.seen
        expected_views = v3_masks.legal_views(coord, mask, PATCH, GRID)
        self.assertTrue(torch.equal(seen["image_mask"], expected_views),
                        "合法视角必须真正传给赋值函数（image_mask 换成逐视角 legal）")
        self.assertEqual(seen["lab_image_valid"].tolist(), EXPECTED_SIX)
        # 非法视角坐标安全化：全部有限；合法视角坐标原样
        self.assertTrue(bool(torch.isfinite(seen["image_coord"]).all()))
        self.assertTrue(torch.equal(seen["image_coord"][0, 0], coord[0, 0]))
        self.assertTrue(torch.equal(seen["image_coord"][4, 0], coord[4, 0]))
        self.assertEqual(seen["image_coord"][0, 5].tolist(), [0.0, 0.0])
        self.assertEqual(seen["image_coord"][1, 0].tolist(), [0.0, 0.0])
        # 原始 data 不被就地修改
        self.assertTrue(bool(torch.isnan(coord[0, 5, 0])))
        # 编码器自报 patch_size 也可（不显式传）
        model2 = CaptureModel(patch=14)
        fivi_model.install_forward(model2, patch_size=None)
        model2(data)
        self.assertTrue(torch.equal(model2.seen["image_mask"], expected_views))
        # 有 image 但无法确定 patch → 报错，不静默跳过图内检查
        model3 = CaptureModel(patch=None)
        fivi_model.install_forward(model3)
        with self.assertRaises(RuntimeError) as context:
            model3(data)
        self.assertIn("patch_size", str(context.exception))
        # 图像尺寸不能被 patch 整除 → 报错
        model4 = CaptureModel(patch=14)
        fivi_model.install_forward(model4)
        bad = dict(data, image=torch.zeros(1, 6, 3, 378, 670))
        with self.assertRaises(RuntimeError):
            model4(bad)
        # 协议解析 patch_size=14（dino.name=vit_large_patch14_dinov2）
        protocol = json.loads((DIR_B / "configs/f0_50ep.json").read_text(encoding="utf-8"))
        self.assertEqual(fivi_model.protocol_patch_size(protocol), 14)
        self.assertEqual(fivi_model.resolve_patch_size(types.SimpleNamespace(patch_size=14), None), 14)
        self.assertIsNone(fivi_model.resolve_patch_size(types.SimpleNamespace(), None))


# ====================================================================== F04b（C）
class TestF04bImageAndProbe(unittest.TestCase):
    def _data(self, image, points=4, mask=None, coord=None, offset=(4,), cams=6):
        if mask is None:
            mask = torch.ones(points, cams, dtype=torch.bool)
        if coord is None:
            coord = torch.zeros(points, cams, 2, dtype=torch.float32)
            coord[..., 0] = 20.0
            coord[..., 1] = 10.0
        return {"image": image, "image_mask": mask, "image_coord": coord,
                "coord": torch.randn(points, 3), "offset": torch.tensor(list(offset))}

    def test_flat_image_adaptation_proves_frame_ownership(self):
        # 训练/评测真实 collate：每样本 [V,3,H,W] 沿第 0 维 cat → [B*V,3,H,W]。batch1 = [6,3,H,W]
        flat_one = torch.zeros(6, 3, IMAGE_HW[0], IMAGE_HW[1])
        model = CaptureModel(patch=14)
        state = {"grid": None, "patch_size": None}
        sd_model.install_forward(model, state=state)
        model(self._data(flat_one, offset=(4,)))
        self.assertEqual(state["grid"], [27, 48])
        self.assertEqual(state["patch_size"], 14)
        # batch 2：12 行 + offset 两个原帧
        flat_two = torch.zeros(12, 3, IMAGE_HW[0], IMAGE_HW[1])
        model2 = CaptureModel(patch=14)
        state2 = {"grid": None, "patch_size": None}
        sd_model.install_forward(model2, state=state2)
        model2(self._data(flat_two, points=8, offset=(4, 8)))
        self.assertEqual(state2["grid"], [27, 48])
        # Mix3D：unmix3d_offset 优先作为原帧数（2 帧），offset 是混合后的分段
        model3 = CaptureModel(patch=14)
        state3 = {"grid": None, "patch_size": None}
        sd_model.install_forward(model3, state=state3)
        data = self._data(flat_two, points=8, offset=(8,))
        data["unmix3d_offset"] = torch.tensor([4, 8])
        model3(data)
        self.assertEqual(state3["grid"], [27, 48])
        # 5 维 (B,V,C,H,W) 仍接受（旧自检/合成路径）
        model4 = CaptureModel(patch=14)
        state4 = {"grid": None, "patch_size": None}
        sd_model.install_forward(model4, state=state4)
        model4(self._data(torch.zeros(2, 6, 3, IMAGE_HW[0], IMAGE_HW[1]), points=8, offset=(4, 8)))
        self.assertEqual(state4["grid"], [27, 48])

    def test_ambiguous_or_bad_image_rejected(self):
        bad_cases = []
        # 扁平 12 行（B=2）但只有 1 个 offset 帧 → 帧归属不能证明
        bad_cases.append((self._data(torch.zeros(12, 3, IMAGE_HW[0], IMAGE_HW[1]),
                                     points=8, offset=(8,)), (ValueError,), "帧归属"))
        # 扁平行数不是 6 的倍数
        bad_cases.append((self._data(torch.zeros(7, 3, IMAGE_HW[0], IMAGE_HW[1]),
                                     points=4, offset=(4,)), (ValueError,), "整数倍"))
        # 被压扁的 3 维单图：拒绝猜 B/V
        bad_cases.append((self._data(torch.zeros(3, IMAGE_HW[0], IMAGE_HW[1]),
                                     points=4, offset=(4,)), (ValueError,), "5 维"))
        # 5 维但视角维不是 6
        bad_cases.append((self._data(torch.zeros(1, 5, 3, IMAGE_HW[0], IMAGE_HW[1]),
                                     points=4, offset=(4,)), (ValueError,), "视角维"))
        # 缺 offset/unmix3d_offset：无法证明扁平输入帧归属
        bad_cases.append(({"image": torch.zeros(6, 3, IMAGE_HW[0], IMAGE_HW[1]),
                           "image_mask": torch.ones(4, 6, dtype=torch.bool),
                           "image_coord": torch.zeros(4, 6, 2)}, (ValueError,), "offset"))
        # 缺 image
        bad_cases.append(({"coord": torch.randn(4, 3), "offset": torch.tensor([4]),
                           "image_mask": torch.ones(4, 6, dtype=torch.bool),
                           "image_coord": torch.zeros(4, 6, 2)}, (ValueError,), "image"))
        # 图像尺寸不能被 patch 整除
        bad_cases.append((self._data(torch.zeros(6, 3, 378, 670), points=4, offset=(4,)),
                          (RuntimeError,), "整除"))
        for data, errors, token in bad_cases:
            model = CaptureModel(patch=14)
            sd_model.install_forward(model)
            with self.assertRaises(errors, msg=token) as context:
                model(data)
            self.assertIn(token, str(context.exception))

    def test_install_forward_passes_legal_views(self):
        points = 4
        mask = torch.ones(points, 6, dtype=torch.bool)
        mask[0, :] = False                                # p0 只有前视可用
        mask[0, 0] = True
        coord = torch.zeros(points, 6, 2, dtype=torch.float32)
        coord[..., 0] = 20.0
        coord[..., 1] = 10.0
        coord[0, 0] = torch.tensor([672.0, 10.0])        # 前视越界
        coord[1, 0] = torch.tensor([671.99, 377.99])     # 图内（边界前）
        coord[1, 5] = torch.tensor([671.99, 377.99])     # 本点最后有效相机=第5路，边界前仍在图内
        coord[2, 5, 1] = 378.0                           # 第5路 v 越界
        coord[3, 5, 0] = float("nan")                    # 第5路 NaN
        data = self._data(torch.zeros(1, 6, 3, IMAGE_HW[0], IMAGE_HW[1]), points=points,
                          mask=mask, coord=coord, offset=(4,))
        model = CaptureModel(patch=14)
        sd_model.install_forward(model)
        model(data)
        seen = model.seen
        expected_views = sd_model.view_validity(mask, coord, PATCH, *GRID)
        self.assertTrue(torch.equal(seen["image_mask"], expected_views))
        self.assertEqual(seen["lab_image_valid"].tolist(), [False, True, True, True])
        # 最后有效相机：p0 仅前视但越界→-1；p1 六路均合法→5；p2/p3 第5路非法→4
        self.assertEqual(seen["lab_own_camera"].tolist(), [-1, 5, 4, 4])
        # 非法视角坐标安全化，合法视角原样
        self.assertTrue(bool(torch.isfinite(seen["image_coord"]).all()))
        self.assertTrue(torch.equal(seen["image_coord"][1, 0], coord[1, 0]))
        self.assertEqual(seen["image_coord"][0, 0].tolist(), [0.0, 0.0])
        self.assertEqual(seen["image_coord"][2, 5].tolist(), [0.0, 0.0])
        self.assertEqual(seen["image_coord"][3, 5].tolist(), [0.0, 0.0])
        # 帧分组与块：p1 在像素 (671.99,377.99) → col=47,row=26 → 26*48+47=1295
        self.assertEqual(seen["lab_frame_group"].tolist(), [0, 0, 0, 0])
        self.assertEqual(int(seen["lab_block"][1]), 26 * GRID[1] + 47)
        self.assertEqual(int(seen["lab_block"][2]), 0 * GRID[1] + 1)   # 像素(20,10)→row0,col1
        self.assertEqual(int(seen["lab_block"][0]), -1)
        # 原始 data 不被就地修改
        self.assertTrue(bool(torch.isnan(coord[3, 5, 0])))

    def test_f04b_train_finish_probe_real_vision_init(self):
        """静态核对：F04b train.py 用 setup.build_training_model 取得真实 vision_init，
        finish_probe 以 8 个实参调用（与 _ditr_base/record.py 签名绑定一致）。"""
        source = (DIR_C / "train.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        assigned = False
        dino_from_vision_init = False
        probe_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "finish_probe":
                    probe_calls.append(node)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                func = node.value.func
                if isinstance(func, ast.Attribute) and func.attr == "build_training_model" \
                        and isinstance(func.value, ast.Name) and func.value.id == "setup":
                    targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
                    for target in node.targets:
                        if isinstance(target, ast.Tuple):
                            targets += [element.id for element in target.elts
                                        if isinstance(element, ast.Name)]
                    if targets == ["model", "vision_init"]:
                        assigned = True
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if isinstance(key, ast.Constant) and key.value == "dino" \
                            and isinstance(value, ast.Name) and value.id == "vision_init":
                        dino_from_vision_init = True
        self.assertTrue(assigned, "F04b train.py 必须用 setup.build_training_model 取得真实 vision_init")
        self.assertTrue(dino_from_vision_init, "init_info.dino 必须来自真实 vision_init，而非协议元数据")
        self.assertEqual(len(probe_calls), 1)
        call = probe_calls[0]
        self.assertEqual(len(call.args), 8, "finish_probe 必须传 8 个实参（含真实 vision_init）")
        self.assertIsInstance(call.args[-1], ast.Name)
        self.assertEqual(call.args[-1].id, "vision_init")
        parameters = list(inspect.signature(record_mod.finish_probe).parameters)
        self.assertEqual(len(parameters), 8)
        self.assertEqual(parameters[-1], "vision_init")
        # 实参个数可绑定到当前签名（不依赖 torch.cuda 的本地调用）
        bound = inspect.signature(record_mod.finish_probe).bind(*range(8))
        self.assertEqual(bound.arguments["vision_init"], 7)
        # D0/F05a/F01a 仍按 8 参调用（未回归）
        for path in (BASE / "train.py", DIR_A / "train.py", DIR_B / "train.py"):
            sub = ast.parse(path.read_text(encoding="utf-8"))
            calls = [node for node in ast.walk(sub) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "finish_probe"]
            self.assertEqual(len(calls), 1, str(path))
            self.assertEqual(len(calls[0].args), 8, str(path))


# ====================================================================== F05a 逐票回退
class TestC0GridWiring(unittest.TestCase):
    def test_grid_width_precision_matches_upstream(self):
        from experiments.v3.condition_data import OriginTestVoxel

        class GridSample:
            return_inverse = False

            def __call__(self, data):
                # Same np.array scalar division and test fragment cycling as
                # Pointcept GridSample; substitute tuple uniqueness for FNV.
                grid = np.floor(data["coord"] / np.array(.05)).astype(np.int64)
                _, inverse, count = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
                order = np.argsort(inverse)
                starts = np.r_[0, np.cumsum(count)[:-1]]
                fragments = []
                for part in range(count.max()):
                    rows = order[starts + part % count]
                    fragments.append({"index": rows, "coord": data["coord"][rows], "inverse": inverse})
                return fragments

        coords = np.arange(-1000, 1001, dtype=np.float32)[:, None] * np.array([[.05, 0, 0]], np.float32)
        coords *= .9
        grid = np.floor(coords / np.array(.05)).astype(np.int64)
        frame = {"coord": coords, "v3_raw_coord": coords, "v3_raw_strength": np.ones(len(coords)),
                 "v3_raw_to_presampled": np.arange(len(coords))}
        for fragment in OriginTestVoxel(GridSample())(frame):
            self.assertEqual(fragment["v3_origin_global"].tolist(), list(range(len(coords))))
            np.testing.assert_array_equal(grid, grid[fragment["index"]][fragment["v3_origin_rep"]])

    def test_test_voxel_uses_upstream_inverse_and_preserves_full_context(self):
        from experiments.v3.condition_data import OriginTestVoxel

        class GridSample:
            return_inverse = False

            def __call__(self, data):
                if not self.return_inverse:
                    raise AssertionError("C0 must request the actual GridSample inverse")
                return [{"index": idx, "inverse": np.array([0, 0, 1]),
                         "coord": data["coord"][idx]}
                        for idx in (np.array([0, 2]), np.array([1, 2]))]

        raw = np.array([[.001, 0, 0], [.01, 0, 0], [.04, 0, 0], [.08, 0, 0]])
        underlying = np.array([0, 0, 1, 2])
        frame = {"coord": raw[[0, 2, 3]], "v3_raw_coord": raw,
                 "v3_raw_strength": np.arange(4), "v3_raw_to_presampled": underlying}
        fragments = OriginTestVoxel(GridSample())(frame)
        for fragment in fragments:
            self.assertEqual(fragment["v3_origin_rep"].tolist(), [0, 0, 0, 1])
            self.assertEqual(fragment["v3_origin_global"].tolist(), [0, 1, 2, 3])
            np.testing.assert_array_equal(fragment["v3_origin_coord"], raw)
            # H's 2.5cm vote support is not all of the C0 context rows.
            selected = np.isin(underlying, fragment["index"])
            np.testing.assert_array_equal(fragment["index"][fragment["v3_origin_rep"][selected]], underlying[selected])


class _FakeTicketModel(nn.Module):
    """按片段/票返回固定 logits 与逐视角掩码的假模型（只用于 frame_outputs 单测）。"""

    def __init__(self, table):
        super().__init__()
        self.table = table          # ticket -> {frame_point: (fused_class, point_class, views)}

    def forward(self, data):
        ticket = int(data["ticket"])
        index = data["index"].long().reshape(-1).tolist()
        rows = self.table[ticket]
        logits_fused = torch.zeros(len(index), 16)
        logits_point = torch.zeros(len(index), 16)
        views = torch.zeros(len(index), 6, dtype=torch.bool)
        for row, point in enumerate(index):
            fused_class, point_class, view = rows[point]
            logits_fused[row, fused_class] = 4.0
            logits_point[row, point_class] = 3.0
            views[row] = torch.tensor(view, dtype=torch.bool)
        return {"seg_logits": logits_fused, "point_logits": logits_point,
                "correction_mask": views.any(-1), "correction_views": views}


def _views(*cameras):
    value = [False] * 6
    for camera in cameras:
        value[camera] = True
    return value


class TestF05aPerTicketFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluate = _load_evaluate_a()

    def _run(self, frame, model, **kwargs):
        with fake_collate_identity():
            return self.evaluate.frame_outputs(model, frame, torch.device("cpu"), **kwargs)

    def test_c0_zero_residual_preserves_original_fragment_votes(self):
        # Two distinct 2.5cm rows occupy the same 5cm cell, with different
        # semantic logits. Each fragment contains one of those rows and both
        # original points as C0 geometry context. Only the selected 2.5cm row votes.
        table = {0: {0: (0, 2, _views(0))}, 1: {1: (1, 3, _views(0))}}

        class Recovery(_FakeTicketModel):
            def forward(self, data):
                result = super().forward(data)
                inverse = torch.zeros(2, dtype=torch.long)
                result.update(v3_origin_global=torch.arange(2), v3_origin_rep=inverse,
                              v3_origin_logits=result["seg_logits"][inverse],
                              v3_origin_point_logits=result["point_logits"][inverse])
                return result

        frame = {"name": "c0-vote-invariance", "segment": np.array([0, 1]),
                 "origin_segment": np.array([0, 1]), "inverse": np.array([0, 1]),
                 "original_mask": np.array([True, True]),
                 "fragment_list": [{"index": torch.tensor([i]), "ticket": i,
                                    "v3_origin_global": torch.arange(2)} for i in range(2)]}
        expected = self._run(frame, _FakeTicketModel(table))
        actual = self._run(frame, Recovery(table))
        self.assertTrue(torch.equal(actual["fused"], expected["fused"]))
        self.assertTrue(torch.equal(actual["point"], expected["point"]))
        self.assertEqual(actual["ticket_stats"], expected["ticket_stats"])
        with fake_collate_identity():
            actual_main = record_mod.frame_probabilities(Recovery(table), frame, "cpu", with_loss=False)[0]
            plain = dict(frame, fragment_list=[{"index": torch.tensor([i]), "ticket": i} for i in range(2)])
            expected_main = record_mod.frame_probabilities(_FakeTicketModel(table), plain, "cpu", with_loss=False)[0]
        self.assertTrue(torch.equal(actual_main, expected_main))

    def test_c0_validation_uses_recovered_prediction_only_on_sampled_rows(self):
        class Recovery(nn.Module):
            def forward(self, data):
                self.assert_label_free = "segment" not in data
                logits = torch.zeros(3, 16)
                logits[0, 7], logits[1, 1], logits[2, 2] = 6., 6., 6.
                return {"seg_logits": torch.zeros(2, 16), "point_logits": torch.zeros(2, 16),
                        "v3_origin_logits": logits, "v3_origin_point_logits": logits.clone()}

        sample = {"segment": torch.tensor([1, 2]), "v3_sample_origin_index": torch.tensor([1, 2])}
        model = Recovery()
        with fake_collate_identity():
            result, target, ce, count = record_mod.validation_predictions(model, sample, "cpu")
        self.assertTrue(model.assert_label_free)
        self.assertEqual(target.tolist(), [1, 2])
        self.assertEqual(result["seg_logits"].argmax(-1).tolist(), [1, 2])
        self.assertEqual(result["point_logits"].argmax(-1).tolist(), [1, 2])
        self.assertEqual(count, 2)
        self.assertLess(ce, .1)

    def test_grid_sample_repeats_points_across_fragments(self):
        # GridSample(test) repeats singleton voxels while cycling larger voxels.
        table = {0: {0: (0, 1, _views(0)), 1: (2, 1, _views(0))},
                 1: {0: (3, 4, _views(1)), 2: (5, 1, _views(0))}}
        origin_views = np.array([_views(0), _views(1), _views(0), _views(0)])
        frame = {"name": "repeated-representative", "segment": np.array([0, 1, 2]),
                 "origin_segment": np.array([0, 0, 1, 2]), "inverse": np.array([0, 0, 1, 2]),
                 "original_views": origin_views, "original_mask": origin_views.any(-1),
                 "fragment_list": [{"index": torch.tensor([0, 1]), "ticket": 0},
                                   {"index": torch.tensor([0, 2]), "ticket": 1}]}
        outputs = self._run(frame, _FakeTicketModel(table))

        def probability(label, logit):
            values = torch.zeros(16)
            values[label] = logit
            return values.softmax(-1)

        torch.testing.assert_close(outputs["fused"][0],
                                   (probability(0, 4.0) + probability(4, 3.0)) / 2)
        torch.testing.assert_close(outputs["fused"][1],
                                   (probability(1, 3.0) + probability(3, 4.0)) / 2)
        self.assertEqual(outputs["ticket_stats"]["tickets_total"], 6)
        self.assertEqual(outputs["ticket_stats"]["accepted_tickets"], 4)
        self.assertEqual(outputs["ticket_stats"]["fallback_illegal_tickets"], 2)

    def test_single_ticket_multi_fragment_no_borrowing(self):
        # 一票（TTA=1）含两个片段：[0,1] 与 [2,3]；原点 inverse=[0,0,1,2,3,3]
        # 代表点可见视角：p0={0,1} p1={2,3} p2={0,1} p3={0,1}
        table = {0: {0: (0, 1, _views(0, 1)), 1: (2, 1, _views(2, 3)),
                     2: (3, 1, _views(0, 1)), 3: (4, 1, _views(0, 1))}}
        # 原点自身合法视角：o0={0} o1={1} o2={1} o3={0} o4={2} o5={}
        origin_views = torch.tensor([_views(0), _views(1), _views(1), _views(0),
                                     _views(2), _views()], dtype=torch.bool)
        frame = {
            "name": "synthetic-single-ticket",
            "segment": np.array([0, 1, 2, 3]),
            "origin_segment": np.array([0, 1, 1, 2, 3, -1]),
            "inverse": np.array([0, 0, 1, 2, 3, 3]),
            "original_views": origin_views.numpy(),
            "original_mask": origin_views.any(-1).numpy(),
            "fragment_list": [
                {"index": torch.tensor([0, 1]), "ticket": 0},
                {"index": torch.tensor([2, 3]), "ticket": 0},
            ],
        }
        outputs = self._run(frame, _FakeTicketModel(table))
        fused = outputs["fused"].argmax(-1).tolist()
        point = outputs["point"].argmax(-1).tolist()
        # o0←p0 共同视角{0}→F=0；o1←p0 共同{1}→F=0；o2←p1 无共同视角→点头1；
        # o3←p2 共同{0}→F=3；o4←p3 无共同视角→点头1；o5 自身无图→点头1
        self.assertEqual(fused, [0, 0, 1, 3, 1, 1])
        self.assertEqual(point, [1, 1, 1, 1, 1, 1])
        self.assertEqual(outputs["mask"].tolist(), [True, True, False, True, False, False])
        # 禁止借代表点：无共同视角/无图原点取到的融合概率与点头概率逐位相同
        for origin in (2, 4, 5):
            self.assertTrue(torch.equal(outputs["fused"][origin], outputs["point"][origin]),
                            f"原点 {origin} 不得借代表点写入")
        # o0/o1 取代表 p0 的融合概率；o3 取代表 p2 的融合概率
        self.assertTrue(torch.equal(outputs["fused"][0].float(), outputs["fused_transformed"][0]))
        self.assertTrue(torch.equal(outputs["fused"][1].float(), outputs["fused_transformed"][0]))
        self.assertTrue(torch.equal(outputs["fused"][3].float(), outputs["fused_transformed"][2]))
        self.assertTrue(torch.equal(outputs["closed"], outputs["point"]))
        # 旧帧点级输出保持不变（融合帧点仍为 p0..p3 的融合概率）
        self.assertEqual(outputs["fused_transformed"].argmax(-1).tolist(), [0, 2, 3, 4])
        self.assertEqual(outputs["point_transformed"].argmax(-1).tolist(), [1, 1, 1, 1])
        self.assertEqual(outputs["mask_transformed"].tolist(), [True, True, True, True])
        stats = outputs["ticket_stats"]
        # 6 原点 × 1 票：代表点可写 6 票；接受 3 票；代表点可写但无共同视角被拦 3 票（o2,o4,o5）
        self.assertEqual(stats["tickets_total"], 6)
        self.assertEqual(stats["rep_writable_tickets"], 6)
        self.assertEqual(stats["accepted_tickets"], 3)
        self.assertEqual(stats["fallback_illegal_tickets"], 3)
        self.assertEqual(stats["native_fallback_tickets"], 0)
        # 旧 any-mask 会写 5 票（o0..o4），其中 o2,o4 两票被逐票拦下 → 不得借代表点
        self.assertEqual(stats["native_would_write_tickets"], 5)
        self.assertEqual(stats["native_blocked_tickets"], 2)
        # 锥外改动硬约束：改动只发生在 mask=True 的 o0,o1,o3
        changes = self.evaluate.change_counts(outputs["fused"].argmax(-1).numpy(),
                                              outputs["point"].argmax(-1).numpy(),
                                              outputs["mask"].numpy())
        self.assertEqual(changes["changed_inside"], 3)
        self.assertEqual(changes["changed_outside"], 0)

    def test_multi_ticket_accumulate_and_normalize_with_matched_point_tickets(self):
        # 两票（两组 TTA 变换）各含一个片段覆盖帧点 0,1；原点 inverse=[0,0,1]
        # 票0：p0 F=0/P=1 views{0,1}；p1 F=2/P=1 views{0}
        # 票1：p0 F=3/P=1 views{1}； p1 F=4/P=1 views{1}
        table = {0: {0: (0, 1, _views(0, 1)), 1: (2, 1, _views(0))},
                 1: {0: (3, 1, _views(1)), 1: (4, 1, _views(1))}}
        # 原点自身合法视角：o0={0} o1={1} o2={0}
        origin_views = torch.tensor([_views(0), _views(1), _views(0)], dtype=torch.bool)
        frame = {
            "name": "synthetic-two-tickets",
            "segment": np.array([0, 1]),
            "origin_segment": np.array([0, 0, 1]),
            "inverse": np.array([0, 0, 1]),
            "original_views": origin_views.numpy(),
            "original_mask": origin_views.any(-1).numpy(),
            "fragment_list": [
                {"index": torch.tensor([0, 1]), "ticket": 0},
                {"index": torch.tensor([0, 1]), "ticket": 1},
            ],
        }
        outputs = self._run(frame, _FakeTicketModel(table))
        fused = outputs["fused"]
        point = outputs["point"]
        self.assertEqual(point.argmax(-1).tolist(), [1, 1, 1])
        # 逐票：o0 票0接受 F(p0,t0)+票1回退 P(p0,t1)；o1 两票都接受 F(p0,t0)+F(p0,t1)；
        #       o2 票0接受 F(p1,t0)+票1回退 P(p1,t1)
        def softmax_vec(class_index, logit):
            logits = torch.zeros(16)
            logits[class_index] = logit
            return logits.softmax(-1)
        expected_o0 = 0.5 * (softmax_vec(0, 4.0) + softmax_vec(1, 3.0))
        expected_o1 = 0.5 * (softmax_vec(0, 4.0) + softmax_vec(3, 4.0))
        expected_o2 = 0.5 * (softmax_vec(2, 4.0) + softmax_vec(1, 3.0))
        self.assertTrue(torch.allclose(fused[0].float(), expected_o0, atol=1e-6))
        self.assertTrue(torch.allclose(fused[1].float(), expected_o1, atol=1e-6))
        self.assertTrue(torch.allclose(fused[2].float(), expected_o2, atol=1e-6))
        # 票1 对 o0/o2 非法 → 该票改用同一票的点头概率；票0 仍为融合票，故最终是两票的加权平均，
        # 既不等于纯点头（只有票1回退、票0仍是融合），也不等于“全部票都用代表点融合”。
        self.assertFalse(torch.allclose(fused[0], point[0], atol=1e-6))
        self.assertFalse(torch.allclose(fused[2], point[2], atol=1e-6))
        # o1 两票都接受融合：平均两票融合概率，不等于任一点头
        self.assertFalse(torch.allclose(fused[1], point[1], atol=1e-6))
        # 票1 的点头票来自同一代表行：若错误地整段用票0融合，o0 会是 softmax(0,4) 而非上述平均；
        # 若错误地用票0的点头票，期望值会不同。上面的逐元素期望已锁定“同一票”。
        self.assertEqual(outputs["mask"].tolist(), [True, True, True])
        stats = outputs["ticket_stats"]
        self.assertEqual(stats["tickets_total"], 6)          # 3 原点 × 2 票
        self.assertEqual(stats["rep_writable_tickets"], 6)
        self.assertEqual(stats["accepted_tickets"], 4)       # t0: o0,o1,o2；t1: o1
        self.assertEqual(stats["fallback_illegal_tickets"], 2)   # t1 的 o0,o2
        self.assertEqual(stats["native_would_write_tickets"], 6)
        self.assertEqual(stats["native_blocked_tickets"], 2)
        self.assertEqual(stats["native_fallback_tickets"], 0)
        # 概率质量归一：每个原点融合概率和为 1（两票平均）
        self.assertTrue(torch.allclose(fused.float().sum(-1), torch.ones(3), atol=1e-5))

    def test_all_none_condition_equals_point_head(self):
        # clean 下两原点无共同视角、一条自身无图：全部回退 → fused 与 point 逐位相同
        table = {0: {0: (0, 1, _views(0)), 1: (2, 1, _views(1))}}
        origin_views = torch.tensor([_views(2), _views()], dtype=torch.bool)
        frame = {
            "name": "synthetic-none",
            "segment": np.array([0, 1]),
            "origin_segment": np.array([0, 1]),
            "inverse": np.array([0, 1]),
            "original_views": origin_views.numpy(),
            "original_mask": origin_views.any(-1).numpy(),
            "fragment_list": [{"index": torch.tensor([0, 1]), "ticket": 0}],
        }
        outputs = self._run(frame, _FakeTicketModel(table))
        self.assertTrue(torch.equal(outputs["fused"], outputs["point"]))
        self.assertFalse(bool(outputs["mask"].any()))
        self.assertEqual(outputs["ticket_stats"]["accepted_tickets"], 0)
        self.assertEqual(outputs["ticket_stats"]["fallback_illegal_tickets"], 2)
        self.assertEqual(outputs["fused"].argmax(-1).tolist(), [1, 1])

    def test_permuted_camera_columns_are_aligned_before_intersection(self):
        """模型 correction_views 的原始列序与 origin_legal_views 的规范列序按相机名对齐。

        原始列序取上游预处理写入 info['cams'] 的顺序：FRONT, FRONT_RIGHT, FRONT_LEFT,
        BACK, BACK_LEFT, BACK_RIGHT；它把规范列序 CAMERA_ORDER 的第 2 列 BACK_RIGHT
        与第 5 列 FRONT_LEFT 对调。原点自身合法视角为规范第 2 列 BACK_RIGHT。
        代表 p0 原始第 2 列实为 CAM_FRONT_LEFT：与原点无共同视角，必须回退点头；
        代表 p1 原始第 5 列实为 CAM_BACK_RIGHT：重排后是规范第 2 列，接受融合。
        """
        cams = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
        self.assertEqual((cams[2], cams[5]), ("CAM_FRONT_LEFT", "CAM_BACK_RIGHT"))
        table = {0: {0: (0, 1, _views(2)), 1: (2, 1, _views(5))}}
        origin_views = torch.tensor([_views(2), _views(2)], dtype=torch.bool)
        frame = {
            "name": "synthetic-permuted-cameras",
            "segment": np.array([0, 1]),
            "origin_segment": np.array([0, 1]),
            "inverse": np.array([0, 1]),
            "original_views": origin_views.numpy(),
            "original_mask": origin_views.any(-1).numpy(),
            "fragment_list": [{"index": torch.tensor([0, 1]), "ticket": 0}],
        }
        outputs = self._run(frame, _FakeTicketModel(table), camera_names=cams)
        point = outputs["point"].argmax(-1).tolist()
        fused = outputs["fused"].argmax(-1).tolist()
        self.assertEqual(point, [1, 1])
        # p0 原始列 2 是 CAM_FRONT_LEFT，与原点 BACK_RIGHT 无交集 → 回退；p1 原始列 5 是
        # CAM_BACK_RIGHT → 重排后接受。若按列号直接相与，两个结果会正好相反（[0, 1]）。
        self.assertEqual(fused, [1, 2])
        self.assertTrue(torch.equal(outputs["fused"][0], outputs["point"][0]))
        self.assertFalse(torch.equal(outputs["fused"][1], outputs["point"][1]))
        self.assertEqual(outputs["mask"].tolist(), [False, True])
        stats = outputs["ticket_stats"]
        self.assertEqual((stats["accepted_tickets"], stats["fallback_illegal_tickets"]), (1, 1))
        self.assertEqual(stats["native_blocked_tickets"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
