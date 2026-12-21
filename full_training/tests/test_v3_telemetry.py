"""V3 三张底表 / 训练遥测 / 双头梯度诊断 / 短步基准 的纯 CPU 单测。

无 pytest 依赖，运行::

    python -B full_training/tests/test_v3_telemetry.py -v

不连接服务器、不读真实数据/权重、不启动训练；只用合成小张量与微小 CPU 模型。
"""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve()
FULL_TRAINING = HERE.parents[1]
V3_DIR = FULL_TRAINING / "experiments" / "v3"
OLD_BASE = FULL_TRAINING / "experiments" / "fusion" / "_ditr_base"
for _path in (str(V3_DIR),):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import benchmark  # noqa: E402
import diagnostics  # noqa: E402
import tables  # noqa: E402
import telemetry  # noqa: E402
from benchmark import (  # noqa: E402
    Benchmark, UpdateBenchmark, fingerprint_batch, logging_consistency, run_update_benchmark)
from diagnostics import (  # noqa: E402
    DEEP_EPOCHS, DEEP_TRAINING_BATCHES, DualHeadGradientProbe, deep_check_due, isolated_forward)
from telemetry import (  # noqa: E402
    DeviceAccumulator, GradientProbe, dumps_json, json_safe, write_json, write_jsonl)


def _load_old_module(name, filename):
    """按唯一模块名加载旧实现，验证新表口径与旧 record.py 一致（不改旧文件）。"""
    spec = importlib.util.spec_from_file_location(name, OLD_BASE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD_RECORD = _load_old_module("_v3_test_old_record", "record.py")
OLD_SETUP = _load_old_module("_v3_test_old_setup", "setup.py")


def strict_loads(text):
    """严格 JSON 解析：遇到 NaN/Infinity/-Infinity 直接失败。"""
    def reject(token):
        raise AssertionError(f"严格 JSON 不允许常量 {token}")
    return json.loads(text, parse_constant=reject)


def assert_no_nan_tokens(testcase, text):
    for token in ("NaN", "Infinity", "-Infinity"):
        testcase.assertNotIn(token, text)
    return strict_loads(text)


# ====================================================================== JSON 安全
class JsonSafetyTests(unittest.TestCase):
    def test_nonfinite_never_serialized(self):
        payload = {
            "a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": 1.5,
            "nested": {"x": [float("nan"), np.float32("inf"), np.float64(2.25)]},
            "tensor": torch.tensor([1.0, float("nan")]), "array": np.array([np.inf, 3.0]),
            "int": np.int64(7), "bool": True, "none": None,
        }
        safe = json_safe(payload)
        self.assertIsNone(safe["a"])
        self.assertIsNone(safe["b"])
        self.assertIsNone(safe["c"])
        self.assertEqual(safe["d"], 1.5)
        self.assertEqual(safe["nested"]["x"], [None, None, 2.25])
        self.assertEqual(safe["tensor"], [1.0, None])
        self.assertEqual(safe["array"], [None, 3.0])
        self.assertIs(safe["bool"], True)
        self.assertIs(type(safe["int"]), int)
        text = dumps_json(payload)
        parsed = assert_no_nan_tokens(self, text)
        self.assertIsNone(parsed["a"])
        self.assertEqual(parsed["array"], [None, 3.0])
        with self.assertRaises(TypeError):
            json_safe(object())

    def test_write_json_and_jsonl_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "summary.json"
            write_json(path, {"loss": float("nan"), "ok": 1.0})
            text = path.read_text(encoding="utf-8")
            parsed = assert_no_nan_tokens(self, text)
            self.assertIsNone(parsed["loss"])
            self.assertFalse(path.with_name("summary.json.tmp").exists())
            lines_path = Path(tmp) / "first.jsonl"
            count = write_jsonl(lines_path, [{"x": float("inf")}, {"x": 1.0}])
            self.assertEqual(count, 2)
            lines = lines_path.read_text(encoding="utf-8").strip().splitlines()
            parsed_lines = [assert_no_nan_tokens(self, line) for line in lines]
            self.assertIsNone(parsed_lines[0]["x"])
            self.assertEqual(parsed_lines[1]["x"], 1.0)
            write_jsonl(lines_path, [{"x": 2.0}])
            self.assertEqual(len(lines_path.read_text(encoding="utf-8").strip().splitlines()), 3)


# ====================================================================== 表①：分割与覆盖
class SegmentationTableTests(unittest.TestCase):
    def test_legacy_record_parity(self):
        rng = np.random.default_rng(20261220)
        cases = [
            np.zeros((16, 16), dtype=np.int64),
            np.diag([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]).astype(np.int64),
        ]
        for _ in range(5):
            cases.append(rng.integers(0, 50, size=(16, 16)).astype(np.int64))
        cases.append(np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] + [[0] * 16] * 14,
                              dtype=np.int64) + np.eye(16, dtype=np.int64) * 0)
        for matrix in cases:
            new = tables.scores(matrix)
            old = OLD_RECORD.scores(matrix)
            self.assertEqual(new, old)
            self.assertEqual(new["labelled_points"], int(matrix.sum()))
        # matrix_from / check_labels 与旧实现一致
        labels = np.array([0, 1, 2, 3, -1, 255, 15, 7, 7, -1], dtype=np.int64)
        predicted = np.array([0, 2, 2, 3, 5, 5, 14, 7, 7, 0], dtype=np.int64)
        self.assertTrue(np.array_equal(tables.matrix_from(predicted, labels),
                                       OLD_RECORD.matrix_from(predicted, labels)))
        self.assertEqual(tables.matrix_from(predicted, labels).dtype, np.int64)
        for bad in (-2, 16, 17, 254, 256):
            bad_labels = labels.copy()
            bad_labels[0] = bad
            with self.assertRaises(ValueError) as new_error:
                tables.check_labels(bad_labels)
            with self.assertRaises(ValueError) as old_error:
                OLD_RECORD.check_labels(bad_labels)
            self.assertEqual(type(new_error.exception), type(old_error.exception))
        with self.assertRaises(ValueError):
            tables.matrix_from(np.array([0, 16]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            tables.check_labels(np.array([1.0, 2.0]))
        empty = tables.scores(np.zeros((16, 16), dtype=np.int64))
        self.assertEqual((empty["miou_pct"], empty["macc_pct"], empty["oa_pct"]), (0.0, 0.0, 0.0))
        self.assertTrue(all(entry["iou_pct"] is None for entry in empty["per_class"].values()))
        self.assertIsNone(empty["per_class"]["car"]["iou_pct"])

    def test_regions_from_raw6_exclusive_and_overlap(self):
        raw6 = np.zeros((6, 6), dtype=bool)
        raw6[0, 0] = True                       # 仅前视 -> front
        raw6[1, 0] = raw6[1, 3] = True          # 前视+后视 -> front, overlap
        raw6[2, 3] = True                       # 仅其他 -> other
        # 行 3 全关 -> outside
        raw6[4, 3] = raw6[4, 4] = True          # 其他两路 -> other, overlap
        raw6[5, 0] = True                       # 仅前视
        codes, overlap = tables.regions_from_raw6(raw6)
        self.assertEqual(codes.tolist(), [0, 0, 1, 2, 1, 0])
        self.assertEqual(overlap.tolist(), [False, True, False, False, True, False])
        # 列序按相机名查找 CAM_FRONT，而不是写死第 0 列
        reordered = list(reversed(tables.CAMERA_NAMES))
        raw6_scrambled = raw6[:, list(reversed(range(6)))]
        codes2, overlap2 = tables.regions_from_raw6(raw6_scrambled, reordered)
        self.assertEqual(codes2.tolist(), codes.tolist())
        self.assertEqual(overlap2.tolist(), overlap.tolist())
        with self.assertRaises(ValueError):
            tables.regions_from_raw6(raw6, ("CAM_FRONT",) * 6)
        with self.assertRaises(ValueError):
            tables.regions_from_raw6(raw6[:, :5])
        with self.assertRaises(ValueError):
            tables.regions_from_raw6(raw6.astype(int) * 2)

    def _build_small_table(self):
        """两帧两场景两条件两头的手算样例。"""
        table = tables.SegmentationTable()
        raw6 = np.zeros((6, 6), dtype=bool)
        raw6[0, 0] = True
        raw6[1, 0] = raw6[1, 3] = True
        raw6[2, 3] = True
        raw6[4, 3] = raw6[4, 4] = True
        raw6[5, 0] = True
        labels = np.array([0, 1, 2, 3, 4, -1], dtype=np.int64)
        predicted = np.array([0, 1, 0, 3, 4, 2], dtype=np.int64)
        legal = raw6.copy()
        write = raw6.copy()
        write[1, :] = raw6[1, :]          # 行1 前视+后视两票 -> duplicate 1
        write[5, 0] = False               # 行5 有合法票但不可写 -> uncovered
        write[2, 3] = False               # 行2 有合法票但不可写 -> uncovered（other）
        common = dict(scene="scene_a", labels=labels, predicted=predicted, raw6=raw6,
                      legal_views=legal, write_views=write)
        table.add_frame(condition="clean", head="fused", frame_id="f1", **common)
        # 同一帧另一输出头（覆盖相同，类别不同）
        table.add_frame(condition="clean", head="point", frame_id="f1", scene="scene_a",
                        labels=labels, predicted=np.array([0, 1, 1, 3, 4, 0], dtype=np.int64),
                        raw6=raw6, legal_views=legal, write_views=write)
        # 同一帧 none 条件：raw6 仍是未加工况原始掩码，只把可写票全关
        table.add_frame(condition="none", head="fused", frame_id="f1", scene="scene_a",
                        labels=labels, predicted=predicted, raw6=raw6, legal_views=legal,
                        write_views=np.zeros_like(write))
        # scene_a 第二帧：两个 front 点、全正确
        raw6_b = np.zeros((2, 6), dtype=bool)
        raw6_b[:, 0] = True
        table.add_frame(scene="scene_a", condition="clean", head="fused", frame_id="f2",
                        labels=np.array([0, 1], dtype=np.int64),
                        predicted=np.array([0, 1], dtype=np.int64), raw6=raw6_b,
                        legal_views=raw6_b.copy(), write_views=raw6_b.copy())
        # 同一第二帧的 none 条件：raw6 不变，可写票全关（两帧各条件点数一致）
        table.add_frame(scene="scene_a", condition="none", head="fused", frame_id="f2",
                        labels=np.array([0, 1], dtype=np.int64),
                        predicted=np.array([0, 1], dtype=np.int64), raw6=raw6_b,
                        legal_views=raw6_b.copy(), write_views=np.zeros_like(raw6_b))
        # scene_b 第一帧：一个点仅后视，other，预测错
        raw6_c = np.zeros((1, 6), dtype=bool)
        raw6_c[0, 3] = True
        table.add_frame(scene="scene_b", condition="clean", head="fused", frame_id="f3",
                        labels=np.array([5], dtype=np.int64), predicted=np.array([6], dtype=np.int64),
                        raw6=raw6_c, legal_views=raw6_c.copy(), write_views=raw6_c.copy())
        return table

    def _row(self, table, scene, condition, head, region):
        rows = table.rows(scene=scene, condition=condition, head=head, region=region)
        self.assertEqual(len(rows), 1)
        return rows[0]

    def test_hand_computed_regions_coverage_and_metrics(self):
        table = self._build_small_table()
        front = self._row(table, "scene_a", "clean", "fused", "front")
        self.assertEqual((front["n_raw"], front["n_label"], front["n_pred"], front["n_uncovered"],
                          front["duplicate_votes"]), (5, 4, 4, 1, 1))
        self.assertAlmostEqual(front["write_coverage"], 4 / 5)
        self.assertAlmostEqual(front["legal_coverage"], 1.0)
        self.assertEqual(front["n_legal_views"], 6)  # f1: 行0 1票+行1 2票+行5 1票; f2: 2票
        self.assertEqual(front["cam0_legal"], 5)
        self.assertEqual(front["n_write_views"], 5)  # f1: 行0 1票+行1 2票+行5 0票; f2: 2票
        self.assertEqual(front["cam0_raw"], 5)
        self.assertEqual(front["cam3_raw"], 1)
        self.assertEqual(front["cam0_write"], 4)   # f1: 行0 1票+行1 1票; f2: 2票
        self.assertEqual(front["cam3_write"], 1)
        expected_front = np.zeros((16, 16), dtype=np.int64)
        expected_front[0, 0] = 2   # f1 行0 + f2 行0
        expected_front[1, 1] = 2   # f1 行1 + f2 行1
        self.assertTrue(np.array_equal(front["confusion"], expected_front))
        self.assertEqual(front["confusion"].dtype, np.int64)
        self.assertEqual(front["tp_total"], 4)
        self.assertEqual(front["n_supported_classes"], 2)
        self.assertEqual(front["supported_classes"], ["barrier", "bicycle"])
        self.assertAlmostEqual(front["miou_pct"], 100 * 2 / 16)
        self.assertAlmostEqual(front["macc_pct"], 100 * 2 / 16)
        self.assertAlmostEqual(front["oa_pct"], 100.0)
        self.assertIsNone(front["iou_bus"])  # 空并集类 IoU null，mIoU 中按 0 计
        self.assertIsNone(front["iou_truck"])

        other = self._row(table, "scene_a", "clean", "fused", "other")
        self.assertEqual((other["n_raw"], other["n_label"], other["n_pred"], other["n_uncovered"],
                          other["duplicate_votes"]), (2, 2, 1, 1, 1))
        self.assertAlmostEqual(other["write_coverage"], 0.5)
        expected_other = np.zeros((16, 16), dtype=np.int64)
        expected_other[2, 0] = 1
        expected_other[4, 4] = 1
        self.assertTrue(np.array_equal(other["confusion"], expected_other))
        self.assertEqual((other["tp_total"], other["fp_total"], other["fn_total"]), (1, 1, 1))
        self.assertEqual(other["iou_bus"], 0.0)
        self.assertAlmostEqual(other["iou_construction_vehicle"], 100.0)
        self.assertAlmostEqual(other["miou_pct"], 100 * 1 / 16)
        self.assertAlmostEqual(other["macc_pct"], 100 * 1 / 16)
        self.assertAlmostEqual(other["oa_pct"], 50.0)
        self.assertEqual(other["cam3_write"], 1)
        self.assertEqual(other["cam4_write"], 1)
        self.assertEqual(other["cam0_write"], 0)

        outside = self._row(table, "scene_a", "clean", "fused", "outside")
        self.assertEqual((outside["n_raw"], outside["n_label"], outside["n_pred"],
                          outside["n_uncovered"], outside["duplicate_votes"]), (1, 1, 0, 1, 0))
        self.assertEqual(outside["write_coverage"], 0.0)
        self.assertEqual(outside["legal_coverage"], 0.0)
        self.assertEqual(outside["miou_pct"], 100 * 1 / 16)
        self.assertAlmostEqual(outside["oa_pct"], 100.0)
        self.assertEqual(outside["cam0_raw"], 0)
        self.assertEqual(outside["tp_total"], 1)

        # 重叠旁路：行1（front+back）与行4（back+left），不计入任何区域矩阵；
        # 重叠是全帧旁路（同帧所有区域行带同一份），不是 front/other 各自切分
        for row in (front, other, outside):
            self.assertEqual((row["n_overlap_raw"], row["n_overlap_label"], row["n_overlap_pred"],
                              row["duplicate_votes_overlap"]), (2, 2, 2, 2))
        overlap_matrix = front["overlap_confusion"]
        self.assertTrue(np.array_equal(overlap_matrix, other["overlap_confusion"]))
        self.assertEqual(int(overlap_matrix.sum()), 2)
        self.assertEqual(int(overlap_matrix[1, 1]), 1)
        self.assertEqual(int(overlap_matrix[4, 4]), 1)

        # 三区互斥回和：行数/标签/预测/矩阵均等于全场直接合并；重叠不参与
        clean = table.rows(scene="scene_a", condition="clean", head="fused")
        self.assertEqual([row["region"] for row in clean], ["front", "other", "outside"])
        self.assertEqual(sum(row["n_raw"] for row in clean), 8)
        self.assertEqual(sum(row["n_label"] for row in clean), 7)
        self.assertEqual(sum(row["n_pred"] for row in clean), 5)
        self.assertEqual(sum(row["duplicate_votes"] for row in clean), 2)
        summed = sum(row["confusion"] for row in clean)
        full = table.total_confusion(scene="scene_a", condition="clean", head="fused")
        self.assertTrue(np.array_equal(summed, full))
        self.assertEqual(int(full.sum()), 7)
        # 逐场景再加和回到总表
        for condition in ("clean", "none"):
            for head in ("fused", "point"):
                scenes = sorted({row["scene"] for row in table.rows(condition=condition, head=head)})
                if not scenes:
                    continue
                matrix = sum(table.total_confusion(scene=scene, condition=condition, head=head)
                             for scene in scenes)
                self.assertTrue(np.array_equal(matrix, table.total_confusion(condition=condition, head=head)))

    def test_conditions_heads_and_none_condition(self):
        table = self._build_small_table()
        # none 条件：raw6 未加工况不变 -> 区域划分与 clean 完全一致；合法票仍在，但可写票为 0
        for region in ("front", "other", "outside"):
            clean = self._row(table, "scene_a", "clean", "fused", region)
            none = self._row(table, "scene_a", "none", "fused", region)
            self.assertEqual(clean["n_raw"], none["n_raw"])
            self.assertEqual(clean["n_label"], none["n_label"])
            self.assertEqual(clean["cam0_raw"], none["cam0_raw"])
            self.assertEqual(clean["legal_coverage"], none["legal_coverage"])
            self.assertEqual(none["n_pred"], 0)
            self.assertEqual(none["n_uncovered"], none["n_raw"])
            self.assertEqual(none["write_coverage"], 0.0)
            self.assertTrue(np.array_equal(clean["confusion"], none["confusion"]))
        # point 头与 fused 头分开：行2 由 2→0 改为 2→1
        fused_front = self._row(table, "scene_a", "clean", "fused", "front")
        point_front = self._row(table, "scene_a", "clean", "point", "front")
        self.assertEqual(fused_front["head"], "fused")
        self.assertEqual(point_front["head"], "point")
        point_full = table.total_confusion(scene="scene_a", condition="clean", head="point")
        fused_full = table.total_confusion(scene="scene_a", condition="clean", head="fused")
        self.assertEqual(int(point_full[2, 1]), 1)
        self.assertEqual(int(fused_full[2, 0]), 1)
        self.assertEqual(int(point_full.sum()), 5)     # point 头只有 f1 的 5 个已知标签点
        self.assertEqual(int(fused_full.sum()), 7)     # fused 含 f1+f2 的 7 个已知标签点
        self.assertEqual(point_front["n_pred"], 2)
        # scene_a 第二帧累加：front n_raw 3+2=5, n_label 2+2=4, n_pred 2+2=4, 矩阵 TP=4
        front = self._row(table, "scene_a", "clean", "fused", "front")
        self.assertEqual((front["n_raw"], front["n_label"], front["n_pred"], front["n_uncovered"]),
                         (5, 4, 4, 1))
        self.assertEqual((front["tp_total"], front["fp_total"], front["fn_total"]), (4, 0, 0))
        self.assertAlmostEqual(front["miou_pct"], 100 * 2 / 16)  # 仍只有类0、1有支持
        # scene_b 独立
        scene_b = table.total_confusion(scene="scene_b", condition="clean", head="fused")
        self.assertEqual(int(scene_b[5, 6]), 1)
        self.assertEqual(len(table.rows(scene="scene_b")), 3)

    def test_native_pure_point_mode_and_region_codes(self):
        table = tables.SegmentationTable()
        labels = np.array([0, 1, 2, 3, 4, -1, 255, 7], dtype=np.int64)
        predicted = np.array([0, 2, 2, 3, 4, 0, 1, 6], dtype=np.int64)
        # 离线帧号投影旁表给出的分区（纯点不向网络送图）
        region_codes = ["front", "front", "other", "outside", "other", "front", "outside", "front"]
        table.add_frame(scene="scene_p", condition="clean", head="fused", labels=labels,
                        predicted=predicted, region_codes=region_codes, frame_id="p1")
        rows = table.rows()
        self.assertEqual([row["region"] for row in rows], ["front", "other", "outside"])
        front, other, outside = rows
        self.assertEqual((front["n_raw"], front["n_label"], front["n_pred"], front["n_uncovered"],
                          front["duplicate_votes"]), (4, 3, 4, 0, 0))
        self.assertEqual((other["n_raw"], other["n_pred"]), (2, 2))
        self.assertEqual((outside["n_raw"], outside["n_label"], outside["n_pred"]), (2, 1, 2))
        # 原生覆盖：write/legal 视图字段为 null（不适用），不是 0
        for row in rows:
            for key in ("legal_coverage", "write_coverage", "n_legal_views", "n_write_views",
                        "n_points_any_legal", "n_points_any_write", "cam0_raw", "cam0_write",
                        "n_overlap_raw", "overlap_confusion"):
                self.assertIsNone(row[key], key)
        # 原生覆盖 n_pred 按 n_raw 计；矩阵仍只计已知标签
        self.assertEqual(front["n_pred"], front["n_raw"])
        self.assertEqual(sum(row["n_raw"] for row in rows), len(labels))
        self.assertEqual(sum(int(row["confusion"].sum()) for row in rows), 6)
        # overlap_mask 可与 region_codes 一起给
        table2 = tables.SegmentationTable()
        table2.add_frame(scene="scene_p", condition="clean", labels=labels[:4],
                         predicted=predicted[:4], region_codes=[0, 0, 1, 2],
                         overlap_mask=[False, True, False, False], frame_id="p2")
        row = table2.rows(region="front")[0]
        self.assertEqual(row["n_overlap_raw"], 1)
        self.assertEqual(row["n_overlap_label"], 1)
        self.assertEqual(row["n_overlap_pred"], 1)
        self.assertEqual(int(row["overlap_confusion"][1, 2]), 1)
        # 同一张表先加入无重叠信息的离线分区帧、再加入 raw6 帧：重叠旁路从 None 起累计
        table3 = tables.SegmentationTable()
        table3.add_frame(scene="s", condition="clean", labels=np.array([0, 1]),
                         predicted=np.array([0, 1]), region_codes=[0, 1], frame_id="offline")
        self.assertIsNone(table3.rows(region="front")[0]["n_overlap_raw"])
        raw_mixed = np.zeros((2, 6), dtype=bool)
        raw_mixed[0, 0] = raw_mixed[0, 3] = True
        raw_mixed[1, 0] = True
        table3.add_frame(scene="s", condition="clean", labels=np.array([0, 1]),
                         predicted=np.array([0, 1]), raw6=raw_mixed, frame_id="raw")
        front3 = table3.rows(region="front")[0]
        self.assertEqual((front3["n_overlap_raw"], front3["n_overlap_pred"]), (1, 1))
        self.assertEqual(int(front3["overlap_confusion"].sum()), 1)
        # 反向：先 raw6 后有重叠的 region_codes 帧也累计
        table4 = tables.SegmentationTable()
        table4.add_frame(scene="s", condition="clean", labels=np.array([0]), predicted=np.array([0]),
                         region_codes=[0], overlap_mask=[True], frame_id="a")
        table4.add_frame(scene="s", condition="clean", labels=np.array([0, 1]),
                         predicted=np.array([0, 1]), region_codes=[0, 1],
                         overlap_mask=[False, False], frame_id="b")
        row4 = table4.rows(region="front")[0]
        self.assertEqual((row4["n_overlap_raw"], row4["n_overlap_label"]), (1, 1))
        self.assertEqual(int(row4["overlap_confusion"].sum()), 1)

    def test_validation_and_duplicate_protection(self):
        base = dict(scene="s", condition="clean", head="fused",
                    labels=np.array([0, 1], dtype=np.int64),
                    predicted=np.array([0, 1], dtype=np.int64),
                    raw6=np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]], dtype=bool))
        table = tables.SegmentationTable()
        table.add_frame(frame_id="f1", **base)
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f1", **base)  # 同帧重复
        # 同帧不同头/条件允许
        table.add_frame(frame_id="f1", **{**base, "head": "point"})
        table.add_frame(frame_id="f1", **{**base, "condition": "none"})
        no_raw = {key: value for key, value in base.items() if key != "raw6"}
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **{**base, "raw6": None})  # 无分区
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **no_raw, region_codes=[0, 1], raw6=base["raw6"])  # 两者都给
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **no_raw, region_codes=[0, 3])
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **no_raw, region_codes=["front", "middle"])
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **{**base, "raw6": np.array([[1, 0], [0, 1]])})
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **{**base, "predicted": np.array([0, 16])})
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **{**base, "predicted": np.array([0, -1])})
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **{**base, "labels": np.array([0, 99])})
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **{**base, "predicted": np.array([0, 1.0])})
        legal = np.zeros((2, 6), dtype=bool)
        legal[0, 0] = False
        write = np.zeros((2, 6), dtype=bool)
        write[0, 0] = True
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **base, legal_views=legal, write_views=write)  # 写非合法
        with self.assertRaises(ValueError):
            table.add_frame(frame_id="f2", **base, write_views=np.ones((3, 6), dtype=bool))
        with self.assertRaises(KeyError):
            table.matrix(scene="missing", condition="clean", head="fused", region="front")
        with self.assertRaises(KeyError):
            table.total_confusion(scene="missing")
        # 忽略点上的预测值不参与矩阵：允许越界/负值
        table3 = tables.SegmentationTable()
        table3.add_frame(frame_id="f9", scene="s", condition="clean", labels=np.array([-1, 255, 0]),
                         predicted=np.array([-5, 99, 0]),
                         raw6=np.array([[1] + [0] * 5] * 3, dtype=bool))
        self.assertEqual(int(table3.total_confusion(scene="s", condition="clean", head="fused").sum()), 1)
        # 忽略标签上的预测不写入矩阵，json 严格可序列化
        summary = {key: value for key, value in table3.rows()[0].items() if key not in ("confusion", "overlap_confusion")}
        parsed = assert_no_nan_tokens(self, dumps_json(summary))
        self.assertEqual(parsed["n_raw"], 3)
        self.assertEqual(parsed["region"], "front")

    def test_camera_order_alignment_and_csv(self):
        names = list(reversed(tables.CAMERA_NAMES))
        table = tables.SegmentationTable()  # 建表列序为默认 RING；本帧列序倒序，按名对齐
        raw6_named = np.zeros((3, 6), dtype=bool)
        raw6_named[:, names.index("CAM_FRONT")] = True
        raw6_named[2, :] = False
        table.add_frame(scene="s", condition="clean", labels=np.array([0, 1, 2]),
                        predicted=np.array([0, 1, 2]), raw6=raw6_named, frame_id="f",
                        camera_names=names)
        front = table.rows(region="front")[0]
        self.assertEqual(front["n_raw"], 2)
        self.assertEqual(front["cam0_raw"], 2)        # 建表列序 CAM_FRONT 在 cam0
        self.assertEqual(front["cam5_raw"], 0)
        outside = table.rows(region="outside")[0]
        self.assertEqual(outside["n_raw"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seg.csv"
            table.write_csv(path)
            with path.open(encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 3)
            self.assertNotIn("confusion", csv_rows[0])
            self.assertEqual(float(csv_rows[0]["miou_pct"]), front["miou_pct"])
            self.assertNotIn("nan", path.read_text(encoding="utf-8").lower())


# ====================================================================== 表②：父链几何
class GeometryTableTests(unittest.TestCase):
    @staticmethod
    def _chain_kwargs(**overrides):
        kwargs = dict(
            raw_labels=[0, 0, 1, 1, 2, 255],
            raw_to_rep=[0, 0, 1, 2, 2, -1], rep_labels=[0, 1, 1],
            rep_to_5=[0, 0, 1], labels_5=[0, 1],
            to10=[0, 0], labels_10=[0],
            to20=[0], labels_20=[0],
        )
        kwargs.update(overrides)
        return kwargs

    def _by_level(self, rows):
        return {row["level_cm"]: row for row in rows}

    def test_hand_chain_levels_mixed_and_cross_frame(self):
        table = tables.GeometryTable()
        # 帧来源：raw0-2 为原帧0(bit1)，raw3-4 为原帧1(bit2)，raw5 原帧0 但被采样丢弃
        rows = table.add_frame("f1", scene="scene_a", frame_bits={"raw": [1, 1, 1, 2, 2, 1]},
                               **self._chain_kwargs())
        self.assertEqual(len(rows), 3)
        by = self._by_level(rows)
        self.assertEqual(sorted(by), [5, 10, 20])
        for level, row in by.items():
            self.assertEqual(row["frame_id"], "f1")
            self.assertEqual(row["scene"], "scene_a")
            self.assertEqual(row["level_cm"], level)
            self.assertAlmostEqual(row["voxel_size_m"], level / 100.0)
            self.assertEqual(row["chain_source"], "real")
            self.assertTrue(row["is_real_chain"])
            self.assertEqual(row["raw_count"], 6)
            self.assertEqual(row["mapped_raw_count"], 5)
            self.assertEqual(row["unmapped_raw_count"], 1)
            self.assertEqual(row["mapping_unknown_raw_count"], 0)
            self.assertAlmostEqual(row["mapping_coverage"], 5 / 6)
            self.assertTrue(row["frame_provenance_known"])

        # 5 cm：格0={rep0(类0),rep1(类1)} 多子混类（C0：原始 5 cm 已合并）；格1={rep2} 单子
        five = by[5]
        self.assertEqual(five["child_level"], "rep")
        self.assertEqual(five["child_node_count"], 3)
        self.assertEqual((five["cell_count"], five["child_count"]), (2, 3))
        self.assertEqual((five["single_child_count"], five["multi_child_count"]), (1, 1))
        self.assertEqual((five["label_support_cells"], five["known_label_child_count"],
                          five["unknown_label_child_count"]), (2, 3, 0))
        self.assertEqual((five["same_class_count"], five["mixed_count"],
                          five["ambiguous_label_count"]), (0, 1, 0))
        self.assertAlmostEqual(five["mean_children_per_cell"], 1.5)
        self.assertAlmostEqual(five["single_child_ratio"], 0.5)
        self.assertAlmostEqual(five["multi_child_ratio"], 0.5)
        self.assertAlmostEqual(five["mixed_ratio"], 0.5)
        self.assertAlmostEqual(five["same_class_ratio"], 0.0)
        self.assertAlmostEqual(five["label_support_ratio"], 1.0)
        # 格0 两子女都来自原帧0 -> 同帧；格1 单子不计混帧
        self.assertEqual((five["cross_frame_count"], five["same_frame_count"],
                          five["mix_frame_unknown_count"]), (0, 1, 0))
        self.assertAlmostEqual(five["same_frame_ratio"], 1.0)
        self.assertAlmostEqual(five["cross_frame_ratio"], 0.0)

        # 10 cm：格0={5cm节点0(类0),5cm节点1(类1)}，同时混类且跨帧（bit1|bit2=3）
        ten = by[10]
        self.assertEqual(ten["child_level"], "5cm")
        self.assertEqual(ten["child_node_count"], 2)
        self.assertEqual((ten["cell_count"], ten["child_count"]), (1, 2))
        self.assertEqual((ten["single_child_count"], ten["multi_child_count"]), (0, 1))
        self.assertEqual((ten["same_class_count"], ten["mixed_count"],
                          ten["ambiguous_label_count"]), (0, 1, 0))
        self.assertEqual((ten["cross_frame_count"], ten["same_frame_count"],
                          ten["mix_frame_unknown_count"]), (1, 0, 0))
        self.assertAlmostEqual(ten["cross_frame_ratio"], 1.0)
        self.assertAlmostEqual(ten["same_frame_ratio"], 0.0)
        self.assertAlmostEqual(ten["mix_frame_unknown_ratio"], 0.0)

        # 20 cm：格0={10cm节点0} 单子；单子不参与混帧分类，比例为 null（分母 multi=0）
        twenty = by[20]
        self.assertEqual(twenty["child_level"], "10cm")
        self.assertEqual((twenty["cell_count"], twenty["child_count"]), (1, 1))
        self.assertEqual((twenty["single_child_count"], twenty["multi_child_count"]), (1, 0))
        self.assertEqual((twenty["same_class_count"], twenty["mixed_count"],
                          twenty["ambiguous_label_count"]), (0, 0, 0))
        self.assertEqual((twenty["cross_frame_count"], twenty["same_frame_count"],
                          twenty["mix_frame_unknown_count"]), (0, 0, 0))
        self.assertIsNone(twenty["cross_frame_ratio"])
        self.assertIsNone(twenty["same_frame_ratio"])
        self.assertIsNone(twenty["mix_frame_unknown_ratio"])

        # 边行：逐边映射覆盖
        edges = {row["edge"]: row for row in table.edge_rows()}
        self.assertEqual(sorted(edges), ["10cm_to_20cm", "5cm_to_10cm", "raw_to_rep", "rep_to_5"])
        self.assertEqual((edges["raw_to_rep"]["total"], edges["raw_to_rep"]["mapped"],
                          edges["raw_to_rep"]["dropped"]), (6, 5, 1))
        self.assertAlmostEqual(edges["raw_to_rep"]["coverage"], 5 / 6)
        self.assertEqual((edges["rep_to_5"]["total"], edges["rep_to_5"]["mapped"]), (3, 3))
        self.assertEqual((edges["5cm_to_10cm"]["total"], edges["5cm_to_10cm"]["mapped"]), (2, 2))
        self.assertEqual((edges["10cm_to_20cm"]["total"], edges["10cm_to_20cm"]["mapped"]), (1, 1))
        for row in edges.values():
            self.assertFalse(row["unknown"])
            self.assertTrue(row["is_real_chain"])
            self.assertEqual(row["chain_source"], "real")

        # 真实聚合
        aggregate = table.aggregate("real")
        self.assertEqual(sorted(aggregate), [5, 10, 20])
        self.assertEqual(aggregate[5]["frames"], 1)
        self.assertEqual(aggregate[5]["mapped_raw_count"], 5)
        self.assertEqual(aggregate[10]["mixed_count"], 1)
        self.assertEqual(aggregate[10]["cross_frame_count"], 1)
        self.assertTrue(aggregate[5]["is_real_chain"])

    def test_unknown_frame_provenance_not_filled_as_same_frame(self):
        # 未给任何 frame_bits：多子格全部记 mix_frame_unknown，不当作同帧
        table = tables.GeometryTable()
        rows = self._by_level(table.add_frame("f_no_bits", **self._chain_kwargs()))
        self.assertFalse(rows[5]["frame_provenance_known"])
        self.assertEqual((rows[5]["cross_frame_count"], rows[5]["same_frame_count"],
                          rows[5]["mix_frame_unknown_count"]), (0, 0, 1))
        self.assertEqual((rows[10]["cross_frame_count"], rows[10]["same_frame_count"],
                          rows[10]["mix_frame_unknown_count"]), (0, 0, 1))
        self.assertEqual(rows[20]["mix_frame_unknown_count"], 0)  # 单子格不可能混帧
        self.assertIsNone(rows[5]["cross_frame_ratio"])
        self.assertAlmostEqual(rows[5]["mix_frame_unknown_ratio"], 1.0)
        # 显式 -1 来源位：只要有一个子女来源未知，父格就记 unknown
        table2 = tables.GeometryTable()
        rows2 = self._by_level(table2.add_frame(
            "f_partial_bits", frame_bits={"raw": [1, 1, -1, 2, 2, 1]}, **self._chain_kwargs()))
        self.assertTrue(rows2[5]["frame_provenance_known"])
        self.assertEqual((rows2[5]["cross_frame_count"], rows2[5]["same_frame_count"],
                          rows2[5]["mix_frame_unknown_count"]), (0, 0, 1))
        self.assertEqual((rows2[10]["cross_frame_count"], rows2[10]["same_frame_count"],
                          rows2[10]["mix_frame_unknown_count"]), (0, 0, 1))
        self.assertEqual(rows2[20]["mix_frame_unknown_count"], 0)
        # 显式给 5cm 层来源位（覆盖推导）：节点0来自帧0、节点1来自帧0 -> 10cm 同帧
        table3 = tables.GeometryTable()
        rows3 = self._by_level(table3.add_frame(
            "f_explicit", frame_bits={"5cm": [1, 1]}, **self._chain_kwargs()))
        self.assertEqual((rows3[5]["cross_frame_count"], rows3[5]["same_frame_count"],
                          rows3[5]["mix_frame_unknown_count"]), (0, 0, 1))  # rep 层无 bits
        self.assertEqual((rows3[10]["cross_frame_count"], rows3[10]["same_frame_count"],
                          rows3[10]["mix_frame_unknown_count"]), (0, 1, 0))
        self.assertAlmostEqual(rows3[10]["same_frame_ratio"], 1.0)

    def test_label_ambiguity_and_partial_drop(self):
        # 多子但只有一个已知标签子女 -> 不可判同/异类，单列 ambiguous，不填 same_class/mixed
        table = tables.GeometryTable()
        rows = self._by_level(table.add_frame(
            "f_ambiguous", raw_labels=[0, 255, 0, 0],
            raw_to_rep=[0, 0, 1, 1], rep_labels=[0, 255], rep_to_5=[0, 0], labels_5=[0]))
        five = rows[5]
        self.assertEqual((five["child_count"], five["cell_count"]), (2, 1))
        self.assertEqual((five["known_label_child_count"], five["unknown_label_child_count"]), (1, 1))
        self.assertEqual(five["label_support_cells"], 1)
        self.assertEqual((five["same_class_count"], five["mixed_count"],
                          five["ambiguous_label_count"]), (0, 0, 1))
        self.assertAlmostEqual(five["ambiguous_label_ratio"], 1.0)
        self.assertEqual(five["mapped_raw_count"], 4)  # 标签忽略不影响映射覆盖
        # 10/20 cm 链缺失 -> 显式未知，不写 0
        for level in (10, 20):
            self.assertIsNone(rows[level]["mapped_raw_count"])
            self.assertEqual(rows[level]["mapping_unknown_raw_count"], 4)
            self.assertIsNone(rows[level]["mapping_coverage"])
            self.assertIsNone(rows[level]["cell_count"])
            self.assertIsNone(rows[level]["child_count"])
            self.assertIsNone(rows[level]["mixed_count"])

        # 三子：类0、类1、忽略标签 -> 至少两个已知类即 mixed；忽略子女计入 child_count/unknown
        table2 = tables.GeometryTable()
        rows2 = self._by_level(table2.add_frame(
            "f_three", raw_labels=[0, 0, 0, 0, 0],
            raw_to_rep=[0, 0, 1, 2, 2], rep_labels=[0, 1, 255], rep_to_5=[0, 0, 0], labels_5=[0]))
        five2 = rows2[5]
        self.assertEqual((five2["child_count"], five2["known_label_child_count"],
                          five2["unknown_label_child_count"]), (3, 2, 1))
        self.assertEqual((five2["same_class_count"], five2["mixed_count"],
                          five2["ambiguous_label_count"]), (0, 1, 0))

        # rep2 在 rep_to_5 被丢弃：raw3/raw4 到不了 5cm；5cm 只剩节点0的 rep0/rep1
        table3 = tables.GeometryTable()
        rows3 = self._by_level(table3.add_frame(
            "f_drop", raw_labels=[0, 0, 1, 1, 2, 255],
            raw_to_rep=[0, 0, 1, 2, 2, -1], rep_labels=[0, 1, 1],
            rep_to_5=[0, 0, -1], labels_5=[0, 1], to10=[0, 0], labels_10=[0]))
        five3 = rows3[5]
        self.assertEqual((five3["mapped_raw_count"], five3["unmapped_raw_count"],
                          five3["mapping_unknown_raw_count"]), (3, 3, 0))
        self.assertAlmostEqual(five3["mapping_coverage"], 0.5)
        self.assertEqual((five3["cell_count"], five3["child_count"]), (1, 2))
        self.assertEqual((five3["mixed_count"], five3["same_class_count"]), (1, 0))
        # 10 cm：只有可达的 5cm 节点0(标签0) 进入；5cm 节点1 不可达被排除
        ten3 = rows3[10]
        self.assertEqual((ten3["mapped_raw_count"], ten3["unmapped_raw_count"]), (3, 3))
        self.assertEqual((ten3["cell_count"], ten3["child_count"]), (1, 1))
        self.assertEqual((ten3["single_child_count"], ten3["multi_child_count"],
                          ten3["mixed_count"]), (1, 0, 0))
        self.assertIsNone(rows3[20]["mapped_raw_count"])

    def test_partial_real_chain_unknown_levels(self):
        table = tables.GeometryTable()
        kwargs = self._chain_kwargs()
        kwargs.pop("to20")
        kwargs.pop("labels_20")
        rows = self._by_level(table.add_frame("f_partial", **kwargs))
        # 5/10 cm 真实可算
        self.assertEqual((rows[5]["mapped_raw_count"], rows[5]["cell_count"]), (5, 2))
        self.assertEqual((rows[10]["mapped_raw_count"], rows[10]["mixed_count"]), (5, 1))
        # 20 cm 缺 to20：覆盖/格/混类全 null，unknown 点数为 raw_count
        twenty = rows[20]
        self.assertIsNone(twenty["mapped_raw_count"])
        self.assertIsNone(twenty["unmapped_raw_count"])
        self.assertEqual(twenty["mapping_unknown_raw_count"], 6)
        self.assertIsNone(twenty["mapping_coverage"])
        self.assertIsNone(twenty["cell_count"])
        self.assertIsNone(twenty["child_count"])
        self.assertIsNone(twenty["mixed_count"])
        self.assertIsNone(twenty["mix_frame_unknown_count"])
        self.assertFalse(twenty["frame_provenance_known"])
        edges = {row["edge"]: row for row in table.edge_rows()}
        self.assertTrue(edges["10cm_to_20cm"]["unknown"])
        self.assertIsNone(edges["10cm_to_20cm"]["mapped"])
        self.assertEqual(edges["10cm_to_20cm"]["total"], 1)
        self.assertFalse(edges["5cm_to_10cm"]["unknown"])
        # 只有 raw_to_rep：5cm 起全未知，但 raw_to_rep 边仍报告
        table2 = tables.GeometryTable()
        rows2 = self._by_level(table2.add_frame(
            "f_only_rep", raw_labels=[0, 1, 2], raw_to_rep=[0, 1, -1], rep_labels=[0, 1]))
        for level in (5, 10, 20):
            self.assertIsNone(rows2[level]["mapped_raw_count"])
            self.assertEqual(rows2[level]["mapping_unknown_raw_count"], 3)
            self.assertIsNone(rows2[level]["cell_count"])
        edges2 = {row["edge"]: row for row in table2.edge_rows()}
        self.assertFalse(edges2["raw_to_rep"]["unknown"])
        self.assertEqual((edges2["raw_to_rep"]["total"], edges2["raw_to_rep"]["mapped"],
                          edges2["raw_to_rep"]["dropped"]), (3, 2, 1))
        self.assertTrue(edges2["rep_to_5"]["unknown"])
        self.assertIsNone(edges2["rep_to_5"]["mapped"])
        self.assertEqual(edges2["rep_to_5"]["total"], 2)

    def test_proxy_and_unknown_never_counted_as_real_chain(self):
        table = tables.GeometryTable()
        table.add_frame("real1", frame_bits={"raw": [1, 1, 1, 2, 2, 1]}, **self._chain_kwargs())
        proxy_rows = table.add_frame("proxy1", chain_source="proxy", **self._chain_kwargs())
        unknown_rows = table.add_frame("unknown1", raw_labels=[0, 1, 2, 3], chain_source="unknown")
        for row in proxy_rows:
            self.assertEqual(row["chain_source"], "proxy")
            self.assertFalse(row["is_real_chain"])
            # 代理口径能算，但只属于 proxy 账
            self.assertEqual(row["mapped_raw_count"], 5)
            self.assertAlmostEqual(row["mapping_coverage"], 5 / 6)
            self.assertIsNotNone(row["cell_count"])
        for row in unknown_rows:
            self.assertEqual(row["chain_source"], "unknown")
            self.assertFalse(row["is_real_chain"])
            self.assertEqual(row["raw_count"], 4)
            self.assertIsNone(row["mapped_raw_count"])
            self.assertIsNone(row["mapping_coverage"])
            self.assertEqual(row["mapping_unknown_raw_count"], 4)
            self.assertIsNone(row["cell_count"])
            self.assertIsNone(row["child_count"])
            self.assertIsNone(row["mixed_count"])
            self.assertIsNone(row["same_class_count"])
            self.assertIsNone(row["mix_frame_unknown_count"])
            self.assertIsNone(row["single_child_count"])
            self.assertIsNone(row["label_support_cells"])
            self.assertFalse(row["frame_provenance_known"])
        real_only = table.rows(real_only=True)
        self.assertEqual(len(real_only), 3)
        self.assertTrue(all(row["frame_id"] == "real1" and row["is_real_chain"] for row in real_only))
        self.assertEqual(len(table.rows(chain_source="proxy")), 3)
        self.assertEqual(len(table.rows(chain_source="unknown")), 3)
        self.assertEqual(len(table.rows()), 9)
        real = table.aggregate("real")
        self.assertEqual(real[5]["frames"], 1)
        self.assertEqual(real[5]["mapped_raw_count"], 5)
        self.assertEqual(real[5]["mixed_count"], 1)
        self.assertEqual(real[10]["cross_frame_count"], 1)
        proxy = table.aggregate("proxy")
        self.assertFalse(proxy[5]["is_real_chain"])
        self.assertEqual(proxy[5]["frames"], 1)
        self.assertEqual(proxy[5]["mapped_raw_count"], 5)
        unknown = table.aggregate("unknown")
        self.assertIsNone(unknown[5]["mapped_raw_count"])
        self.assertIsNone(unknown[5]["mapping_coverage"])
        self.assertIsNone(unknown[5]["mix_frame_unknown_count"])
        self.assertEqual(unknown[5]["frames"], 1)
        # 只有 proxy/unknown 时 real 聚合为空：代理永远不会被当成真实链
        table2 = tables.GeometryTable()
        table2.add_frame("proxy_only", chain_source="proxy", **self._chain_kwargs())
        self.assertEqual(table2.aggregate("real"), {})
        self.assertEqual(table2.rows(real_only=True), [])
        self.assertEqual(len(table2.aggregate("proxy")), 3)
        # 边行同样分账
        edge_real = table.edge_rows(real_only=True)
        self.assertEqual(len(edge_real), 4)
        self.assertTrue(all(row["frame_id"] == "real1" and row["is_real_chain"] for row in edge_real))
        edge_proxy = table.edge_rows(chain_source="proxy")
        self.assertEqual(len(edge_proxy), 4)
        self.assertTrue(all(not row["is_real_chain"] for row in edge_proxy))
        self.assertTrue(all(row["unknown"] for row in table.edge_rows(chain_source="unknown")))
        with self.assertRaises(ValueError):
            table.aggregate("fake")
        with self.assertRaises(ValueError):
            table.rows(chain_source="fake")

    def test_geometry_validation_and_csv(self):
        table = tables.GeometryTable()
        with self.assertRaises(ValueError):
            table.add_frame("bad_labels", raw_labels=[0, 16], chain_source="unknown")
        with self.assertRaises(ValueError):
            table.add_frame("bad_source", raw_labels=[0], chain_source="estimated")
        with self.assertRaises(ValueError):
            table.add_frame("unknown_with_map", raw_labels=[0], raw_to_rep=[0],
                            rep_labels=[0], chain_source="unknown")
        with self.assertRaises(ValueError):
            table.add_frame("missing_rep_labels", raw_labels=[0], raw_to_rep=[0])
        with self.assertRaises(ValueError):
            table.add_frame("missing_l5", raw_labels=[0], raw_to_rep=[0], rep_labels=[0],
                            rep_to_5=[0])
        with self.assertRaises(ValueError):
            table.add_frame("missing_l10", raw_labels=[0], raw_to_rep=[0], rep_labels=[0],
                            rep_to_5=[0], labels_5=[0], to10=[0])
        with self.assertRaises(ValueError):
            table.add_frame("missing_l20", raw_labels=[0], raw_to_rep=[0], rep_labels=[0],
                            rep_to_5=[0], labels_5=[0], to10=[0], labels_10=[0], to20=[0])
        with self.assertRaises(ValueError):  # 越界父索引
            table.add_frame("oob", raw_labels=[0, 0], raw_to_rep=[0, 2], rep_labels=[0, 1],
                            rep_to_5=[0, 0], labels_5=[0])
        with self.assertRaises(ValueError):  # 非法负索引（只允许 -1）
            table.add_frame("neg", raw_labels=[0, 0], raw_to_rep=[0, -2], rep_labels=[0, 1],
                            rep_to_5=[0, 0], labels_5=[0])
        with self.assertRaises(ValueError):  # 浮点映射
            table.add_frame("float", raw_labels=[0, 0], raw_to_rep=[0.0, 1.0], rep_labels=[0, 1],
                            rep_to_5=[0, 0], labels_5=[0])
        with self.assertRaises(ValueError):  # 长度不匹配
            table.add_frame("length", raw_labels=[0, 0, 0], raw_to_rep=[0, 0], rep_labels=[0],
                            rep_to_5=[0], labels_5=[0])
        with self.assertRaises(ValueError):  # frame_bits 长度不符
            table.add_frame("bits_len", frame_bits={"raw": [1, 1]}, **self._chain_kwargs())
        with self.assertRaises(ValueError):  # frame_bits 未知层
            table.add_frame("bits_key", frame_bits={"40cm": [1]}, **self._chain_kwargs())
        with self.assertRaises(ValueError):  # frame_bits 负值只允许 -1
            table.add_frame("bits_neg", frame_bits={"raw": [1, -2, 1, 1, 1, 1]}, **self._chain_kwargs())
        with self.assertRaises(ValueError):
            table.add_frame("", **self._chain_kwargs())
        # 校验失败不应留下半成品
        self.assertEqual(table.rows(), [])
        self.assertEqual(table.edge_rows(), [])
        # 成功一帧后重复同来源报错；同帧 proxy 分账允许
        table.add_frame("f1", **self._chain_kwargs())
        with self.assertRaises(ValueError):
            table.add_frame("f1", **self._chain_kwargs())
        table.add_frame("f1", chain_source="proxy", **self._chain_kwargs())
        self.assertEqual(len(table.rows()), 6)
        self.assertEqual(len(table.rows(real_only=True)), 3)
        # 空 raw 标签（0 个原始点）不崩溃，覆盖为 null
        empty = tables.GeometryTable()
        rows = empty.add_frame("empty", raw_labels=[])
        for row in rows:
            self.assertEqual(row["raw_count"], 0)
            self.assertIsNone(row["mapping_coverage"])
            self.assertIsNone(row["cell_count"])
        with tempfile.TemporaryDirectory() as tmp:
            geometry_csv = Path(tmp) / "geometry.csv"
            edge_csv = Path(tmp) / "geometry_edges.csv"
            table.write_csv(geometry_csv)
            table.write_edge_csv(edge_csv)
            text = geometry_csv.read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            parsed = list(csv.DictReader(text.splitlines()))
            self.assertEqual(len(parsed), 6)
            self.assertEqual(float(parsed[0]["mapping_coverage"]), 5 / 6)
            edge_rows = list(csv.DictReader(edge_csv.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(edge_rows), 8)


# ====================================================================== 表③：14×14 块混类与深度
class ImageProjectionTableTests(unittest.TestCase):
    SMALL_HW = (56, 84)  # 4×6 个 14×14 块

    def test_depth_map_min_positive_and_gap_tau(self):
        # 默认固定网格 378×672 -> 27×48
        self.assertEqual((tables.IMAGE_H, tables.IMAGE_W, tables.GRID_H, tables.GRID_W), (378, 672, 27, 48))
        empty_map = tables.depth_map_min_positive(np.zeros((0, 2)), np.zeros(0))
        self.assertEqual(empty_map.shape, (378, 672))
        self.assertTrue(np.isinf(empty_map).all())
        # 小网格：同像素取最小正 z，再裁边 3×3 最小；NaN/非正/越界不参与
        uv = np.array([[3.2, 3.2], [4.2, 3.2], [4.2, 4.2], [0.2, 0.2], [1.2, 0.2],
                       [9.5, 7.5], [8.2, 2.2], [0.5, 0.5], [2.0, 0.5], [2.0, 0.5]], dtype=np.float64)
        z = np.array([5.0, 2.0, 1.0, 2.0, 1.0, 4.0, np.nan, -1.0, 0.0, np.inf], dtype=np.float64)
        zmin = tables.depth_map_min_positive(uv, z, image_hw=(8, 10), window=3)
        self.assertEqual(zmin.shape, (8, 10))
        self.assertAlmostEqual(zmin[3, 3], 1.0)    # (3,3) 的 3×3 邻域含 (4,4)=1.0
        self.assertAlmostEqual(zmin[3, 4], 1.0)    # 裁边窗口
        self.assertAlmostEqual(zmin[0, 0], 1.0)    # 左上角：(0,0)=2.0 与 (1,0)=1.0
        self.assertAlmostEqual(zmin[7, 9], 4.0)    # 右下孤点
        self.assertAlmostEqual(zmin[6, 8], 4.0)    # (9,7) 的 3×3 影响范围：行 6..8、列 8..9
        self.assertTrue(np.isinf(zmin[2, 8]))      # 影响范围之外
        self.assertTrue(np.isinf(zmin[7, 0]))      # 无支持像素
        self.assertTrue(np.isinf(zmin[5, 9]))
        # gap=max(0,z-zmin), tau=0.30+0.01z
        gap, tau = tables.depth_gap_tau(np.array([2.0, 1.0, 5.0]), np.array([1.0, 2.0, 1.0]))
        self.assertAlmostEqual(gap[0], 1.0)
        self.assertAlmostEqual(gap[1], 0.0)        # z < zmin 时 gap 截为 0
        self.assertAlmostEqual(gap[2], 4.0)
        self.assertTrue(np.allclose(tau, [0.32, 0.31, 0.35]))
        gap_inf, tau_inf = tables.depth_gap_tau(2.0, np.inf)
        self.assertTrue(np.isnan(gap_inf))  # 无支持时 gap 为未知 NaN，不能当 0 或超阈值
        self.assertAlmostEqual(float(tau_inf), 0.32)
        with self.assertRaises(ValueError):
            tables.depth_map_min_positive(uv, z, image_hw=(8, 10), window=2)
        with self.assertRaises(ValueError):
            tables.depth_map_min_positive(uv[:, :1], z, image_hw=(8, 10))
        with self.assertRaises(ValueError):
            tables.depth_map_min_positive(uv, z[:-1], image_hw=(8, 10))

    def test_hand_frame_mixed_blocks_near_jump_mid_unknown(self):
        table = tables.ImageProjectionTable()
        uv = np.array([
            [2.0, 2.0], [4.0, 2.0], [8.0, 8.0],        # 0,1,2 块(0,0)：类0,1,2
            [2.0, 16.0], [5.0, 16.0],                  # 3,4 块(1,0)：类0,1，dz=1.5 jump
            [2.0, 30.0], [5.0, 30.0],                  # 5,6 块(2,0)：类0,1，dz=0.6 mid
            [2.0, 44.0], [5.0, 44.0],                  # 7,8 块(3,0)：同类0 -> not_mixed
            [16.0, 2.0],                               # 9 块(0,1)：单类0 -> not_mixed
            [20.0, 5.0],                               # 10 块(0,1) 已知类1 但 z=NaN -> unknown
            [30.0, 30.0],                              # 11 块(2,2) 已知类2 但 z=-1 -> unknown
            [100.0, 2.0],                              # 12 u 越界 -> unknown
            [2.5, 2.5],                                # 13 无标签近点 z=0.5：参与深度竞争不计分
        ], dtype=np.float64)
        z = np.array([2.0, 2.2, 4.0, 2.0, 3.5, 2.0, 2.6, 2.0, 5.0, 2.0,
                      np.nan, -1.0, 2.0, 0.5], dtype=np.float64)
        labels = np.array([0, 1, 2, 0, 1, 0, 1, 0, 0, 0, 1, 2, 3, 255], dtype=np.int64)
        row, blocks = table.add_frame("f1", "CAM_FRONT", uv, z, labels,
                                      image_hw=self.SMALL_HW, max_examples=8)
        # 元数据/版本/代理标记
        self.assertEqual(row["table"], "projection")
        self.assertEqual(row["version"], tables.PROJECTION_TABLE_VERSION)
        self.assertEqual((row["frame_id"], row["camera"]), ("f1", "CAM_FRONT"))
        self.assertEqual((row["image_h"], row["image_w"], row["patch"]), (56, 84, 14))
        self.assertEqual((row["grid_h"], row["grid_w"]), (4, 6))
        self.assertEqual((row["depth_window"], row["near_m"], row["jump_m"], row["pair_radius_px"]),
                         (3, 0.30, 1.00, 7.0))
        self.assertEqual(row["tau_intercept_m"], 0.30)
        self.assertEqual(row["tau_slope"], 0.01)
        self.assertTrue(row["near_is_proxy"])
        self.assertEqual(row["depth_policy"], "diagnostic_only")
        # 分母与未知计数
        self.assertEqual((row["n_raw"], row["n_labelled"], row["n_label_unknown"]), (14, 13, 1))
        self.assertEqual((row["n_in_image"], row["n_uv_outside_or_invalid"]), (13, 1))
        self.assertEqual(row["n_depth_nonpositive_or_nonfinite"], 2)
        self.assertEqual((row["n_valid_depth_echoes"], row["n_labelled_valid_depth"],
                          row["n_unknown_depth"]), (11, 10, 3))
        # 风险桶手算：near=0,1；jump=3,4；mid=5,6；no_neighbour=2；not_mixed=7,8,9；unknown=10,11,12
        self.assertEqual((row["n_near_depth"], row["n_jump_depth"], row["n_mid_depth"],
                          row["n_no_neighbour"], row["n_not_mixed"], row["n_unknown_depth"]),
                         (2, 2, 2, 1, 3, 3))
        self.assertEqual(row["n_mixed_block_labelled"], 7)
        self.assertEqual((row["n_mixed_blocks"], row["n_nonempty_blocks"]), (3, 5))
        # 无标签近点只参与深度竞争：不计入标签/块支持/混类，但把 r0 的 zmin 拉低到 0.5
        self.assertEqual(row["n_gap_known"], 10)
        self.assertEqual(row["n_gap_over_tau"], 1)     # 仅 r0: gap=2.0-0.5=1.5 > tau=0.32
        self.assertEqual(row["n_gap_within_tau"], 9)
        self.assertEqual(row["n_gap_unknown"], 3)
        self.assertEqual((row["n_echo_gap_known"], row["n_echo_gap_over_tau"]), (11, 1))
        # 样例只保留原始行号，按行号升序；无标签点 13 不出现在任何标签桶
        self.assertEqual(row["examples"]["near_depth"], [0, 1])
        self.assertEqual(row["examples"]["jump_depth"], [3, 4])
        self.assertEqual(row["examples"]["mid_depth"], [5, 6])
        self.assertEqual(row["examples"]["no_neighbour"], [2])
        self.assertEqual(row["examples"]["not_mixed"], [7, 8, 9])
        self.assertEqual(row["examples"]["unknown_depth"], [10, 11, 12])
        self.assertEqual(row["examples"]["gap_over_tau"], [0])
        for values in row["examples"].values():
            self.assertNotIn(13, values)
        # 块行：只列有已知标签有效深度的块；raw_echo_count 含无标签回波；混类只按已知标签
        by_block = {(item["block_row"], item["block_col"]): item for item in blocks}
        self.assertEqual(sorted(by_block), [(0, 0), (0, 1), (1, 0), (2, 0), (3, 0)])
        b00 = by_block[(0, 0)]
        self.assertEqual((b00["labelled_count"], b00["known_class_count"], b00["mixed"]), (3, 3, True))
        self.assertEqual((b00["raw_echo_count"], b00["ignored_label_echo_count"]), (4, 1))
        b01 = by_block[(0, 1)]
        self.assertEqual((b01["labelled_count"], b01["known_class_count"], b01["mixed"]), (1, 1, False))
        self.assertEqual((b01["raw_echo_count"], b01["ignored_label_echo_count"]), (1, 0))
        b10 = by_block[(1, 0)]
        self.assertEqual((b10["labelled_count"], b10["known_class_count"], b10["mixed"]), (2, 2, True))
        self.assertEqual((b10["raw_echo_count"], b10["ignored_label_echo_count"]), (2, 0))
        b20 = by_block[(2, 0)]
        self.assertEqual((b20["labelled_count"], b20["known_class_count"], b20["mixed"]), (2, 2, True))
        b30 = by_block[(3, 0)]
        self.assertEqual((b30["labelled_count"], b30["known_class_count"], b30["mixed"]), (2, 1, False))
        self.assertEqual(b30["raw_echo_count"], 2)
        # 恒等式：已知标签 = 六个互斥桶之和；原始 = 已知 + 忽略
        self.assertEqual(row["n_labelled"], sum(row[key] for key in (
            "n_near_depth", "n_jump_depth", "n_mid_depth", "n_no_neighbour",
            "n_not_mixed", "n_unknown_depth")))
        self.assertEqual(row["n_raw"], row["n_labelled"] + row["n_label_unknown"])
        self.assertEqual(row["n_labelled_valid_depth"],
                         row["n_near_depth"] + row["n_jump_depth"] + row["n_mid_depth"]
                         + row["n_no_neighbour"] + row["n_not_mixed"])
        self.assertEqual(row["n_labelled_valid_depth"], row["n_gap_known"] + 0)
        # 行可严格 JSON 序列化（无 NaN）
        parsed = assert_no_nan_tokens(self, dumps_json(row))
        self.assertEqual(parsed["examples"]["near_depth"], [0, 1])
        # 第二帧同一表；重复帧+相机报错
        with self.assertRaises(ValueError):
            table.add_frame("f1", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)

    def test_tie_break_by_original_row_id(self):
        table = tables.ImageProjectionTable()
        # 目标行号10(z=2.0,类0)；两个异类邻居等距 3 px：行号20(z=2.1) 与行号5(z=4.0)
        # 等距取最小原始行号 5 -> 目标与行5 深度差 2.0 记 jump；行20 仍与目标近 -> near
        uv = np.array([[5.0, 5.0], [2.0, 5.0], [8.0, 5.0]])
        z = np.array([2.0, 2.1, 4.0])
        labels = np.array([0, 1, 2])
        row, _ = table.add_frame("tie", "CAM_FRONT", uv, z, labels,
                                 row_ids=[10, 20, 5], image_hw=self.SMALL_HW)
        self.assertEqual((row["n_near_depth"], row["n_jump_depth"], row["n_mid_depth"],
                          row["n_no_neighbour"]), (1, 2, 0, 0))
        self.assertEqual(row["examples"]["near_depth"], [20])
        self.assertEqual(row["examples"]["jump_depth"], [5, 10])
        # 行号顺序不影响等距规则（输入顺序打乱、row_ids 随行）
        row2, _ = table.add_frame("tie_perm", "CAM_FRONT", uv[[2, 0, 1]], z[[2, 0, 1]],
                                  labels[[2, 0, 1]], row_ids=[5, 10, 20], image_hw=self.SMALL_HW)
        self.assertEqual((row2["n_near_depth"], row2["n_jump_depth"]), (1, 2))
        self.assertEqual(row2["examples"]["near_depth"], [20])
        self.assertEqual(row2["examples"]["jump_depth"], [5, 10])

    def test_thresholds_radius_and_same_block_scope(self):
        table = tables.ImageProjectionTable()
        # 边界：dz=0.30 记 near；dz=1.00 记 jump（不同块互不干扰）
        uv = np.array([[2.0, 2.0], [5.0, 2.0], [2.0, 16.0], [5.0, 16.0]])
        z = np.array([2.0, 2.3, 2.0, 3.0])
        labels = np.array([0, 1, 0, 1])
        row, _ = table.add_frame("bounds", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)
        self.assertEqual((row["n_near_depth"], row["n_jump_depth"], row["n_mid_depth"],
                          row["n_no_neighbour"]), (2, 2, 0, 0))
        self.assertEqual(row["examples"]["near_depth"], [0, 1])
        self.assertEqual(row["examples"]["jump_depth"], [2, 3])
        # 半径 7 px 含边界：距离恰 7.0 的异类入选(near)；7.01 不入选 -> 该点 no_neighbour
        # 目标 r0=(13,7) 类0 z2.0；r1=(13,0) 类1 z2.1 距离7.0；r2=(5.99,7) 类2 z5.0 距离7.01
        uv = np.array([[13.0, 7.0], [13.0, 0.0], [5.99, 7.0]])
        z = np.array([2.0, 2.1, 5.0])
        labels = np.array([0, 1, 2])
        row, _ = table.add_frame("radius", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)
        self.assertEqual((row["n_near_depth"], row["n_jump_depth"], row["n_mid_depth"],
                          row["n_no_neighbour"], row["n_not_mixed"]), (2, 0, 0, 1, 0))
        self.assertEqual(row["examples"]["near_depth"], [0, 1])
        self.assertEqual(row["examples"]["no_neighbour"], [2])
        # 同块限制：相邻块各只有一个类 -> 两块都不算混类，跨块近邻不借用
        uv = np.array([[13.0, 5.0], [14.0, 5.0]])
        z = np.array([2.0, 2.1])
        labels = np.array([0, 1])
        row, blocks = table.add_frame("cross_block", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)
        self.assertEqual((row["n_near_depth"], row["n_jump_depth"], row["n_mid_depth"],
                          row["n_no_neighbour"], row["n_not_mixed"]), (0, 0, 0, 0, 2))
        self.assertEqual(row["n_mixed_blocks"], 0)
        self.assertEqual({(item["block_row"], item["block_col"]): item["mixed"] for item in blocks},
                         {(0, 0): False, (0, 1): False})
        # 半径内但同块没有异类（同类）-> not_mixed；块内异类但全在 7px 外 -> no_neighbour
        uv = np.array([[2.0, 2.0], [13.0, 2.0]])
        z = np.array([2.0, 2.1])
        labels = np.array([0, 1])
        row, _ = table.add_frame("far_in_block", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)
        self.assertEqual((row["n_near_depth"], row["n_jump_depth"], row["n_mid_depth"],
                          row["n_no_neighbour"], row["n_not_mixed"]), (0, 0, 0, 2, 0))
        self.assertEqual(row["examples"]["no_neighbour"], [0, 1])

    def test_camera_handling_examples_cap_and_csv(self):
        table = tables.ImageProjectionTable()
        uv = np.array([[2.0, 2.0], [4.0, 2.0], [6.0, 2.0]])
        z = np.array([2.0, 2.1, 2.2])
        labels = np.array([0, 1, 2])
        row, _ = table.add_frame("cap", "CAM_BACK", uv, z, labels, image_hw=self.SMALL_HW,
                                 max_examples=2)
        self.assertEqual(row["n_near_depth"], 3)
        self.assertEqual(row["examples"]["near_depth"], [0, 1])  # 封顶 2 个，按行号升序
        self.assertEqual(row["examples"]["jump_depth"], [])
        # 另一相机同帧合法
        row2, _ = table.add_frame("cap", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)
        self.assertEqual(row2["camera"], "CAM_FRONT")
        self.assertEqual(len(table.camera_rows(frame_id="cap")), 2)
        self.assertEqual(len(table.camera_rows(camera="CAM_BACK")), 1)
        self.assertEqual(table.row("cap", "CAM_FRONT")["n_near_depth"], 3)
        with self.assertRaises(KeyError):
            table.row("cap", "CAM_FRONT_LEFT")
        with self.assertRaises(ValueError):
            table.add_frame("cap", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW)
        # 校验
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_TOP", uv, z, labels, image_hw=self.SMALL_HW)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z[:2], labels, image_hw=self.SMALL_HW)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, np.array([0, 1, 77]), image_hw=self.SMALL_HW)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, labels, image_hw=(55, 84))
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW,
                            near_m=1.2, jump_m=1.0)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW,
                            pair_radius_px=0.0)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW,
                            depth_window=4)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, labels, row_ids=[1, 1, 2],
                            image_hw=self.SMALL_HW)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv, z, labels, image_hw=self.SMALL_HW,
                            max_examples=-1)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", uv[:, :1], z, labels, image_hw=self.SMALL_HW)
        with self.assertRaises(ValueError):
            table.add_frame("bad", "CAM_FRONT", np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64),
                            image_hw=self.SMALL_HW)
        with tempfile.TemporaryDirectory() as tmp:
            camera_csv = Path(tmp) / "projection.csv"
            block_csv = Path(tmp) / "projection_blocks.csv"
            table.write_csv(camera_csv)
            table.write_block_csv(block_csv)
            camera_rows = list(csv.DictReader(camera_csv.read_text(encoding="utf-8").splitlines()))
            block_rows = list(csv.DictReader(block_csv.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(camera_rows), 2)
            self.assertEqual(len(block_rows), 2)
            self.assertNotIn("NaN", camera_csv.read_text(encoding="utf-8"))
            parsed_examples = strict_loads(camera_rows[0]["examples"])
            self.assertEqual(parsed_examples["near_depth"], [0, 1])
            self.assertEqual(block_rows[0]["mixed"], "1")

    def test_neighbor_search_matches_bruteforce_on_random_points(self):
        """随机乱序点集（跨多个空间桶）上与 O(n²) 手算最近异类逐点一致；含等距行号规则。"""
        rng = np.random.default_rng(20261220)
        radius = 7.0
        checked = hits = 0
        for _ in range(6):
            count = 90
            uv = rng.uniform(0.0, 84.0, size=(count, 2))
            z = rng.uniform(1.0, 8.0, size=count)
            labels = rng.integers(0, 5, size=count)
            row_ids = rng.permutation(5000)[:count].astype(np.int64)
            block_ids = (np.floor(uv[:, 1] / 14.0).astype(np.int64) * 6
                         + np.floor(uv[:, 0] / 14.0).astype(np.int64))
            got_idx, got_dist, got_dz = tables._nearest_different_class(
                uv, z, labels, row_ids, radius, block_ids=block_ids)
            for i in range(count):
                best = None
                for j in range(count):
                    if j == i or labels[j] == labels[i] or block_ids[j] != block_ids[i]:
                        continue
                    distance = float(np.hypot(*(uv[i] - uv[j])))
                    if distance <= radius + 1e-9:
                        key = (distance, int(row_ids[j]), j)
                        if best is None or key < best:
                            best = key
                checked += 1
                if best is None:
                    self.assertEqual(got_idx[i], -1)
                    self.assertTrue(np.isinf(got_dist[i]))
                    self.assertTrue(np.isinf(got_dz[i]))
                else:
                    hits += 1
                    self.assertEqual(got_idx[i], best[2])
                    self.assertAlmostEqual(got_dist[i], best[0], places=10)
                    self.assertAlmostEqual(got_dz[i], abs(float(z[i] - z[best[2]])), places=10)
        self.assertGreater(hits, 40)
        self.assertLess(hits, checked)  # 同时覆盖无邻居分支


# ====================================================================== 设备端累积
class DeviceAccumulatorTests(unittest.TestCase):
    def test_d0_single_loss_ce_lovasz_null_not_fabricated(self):
        acc = DeviceAccumulator(progress_every=None)
        # D0 上游 forward 只回总损失：只有 loss 可观测；CE/Lovász/点头项全部 null
        for value in (1.0, 3.0):
            acc.add({"loss": torch.tensor(value), "seg_logits": torch.zeros(4, 16)},
                    successful=True, samples=4, data_wait_s=0.5)
        summary = acc.epoch_merge()
        self.assertEqual(summary["attempts"], 2)
        self.assertEqual(summary["updates"], 2)
        self.assertEqual(summary["samples"], 8)
        self.assertAlmostEqual(summary["data_wait_s"], 1.0)
        loss = summary["losses"]["loss"]
        self.assertEqual((loss["sum"], loss["count"], loss["mean"], loss["missing"], loss["nonfinite"]),
                         (4.0, 2, 2.0, 0, 0))
        self.assertTrue(loss["available"])
        for name in ("fused_loss", "point_loss", "point_loss_weighted", "ce", "lovasz",
                     "point_ce", "point_lovasz"):
            entry = summary["losses"][name]
            self.assertIsNone(entry["sum"], name)
            self.assertIsNone(entry["mean"], name)
            self.assertEqual(entry["count"], 0, name)
            self.assertEqual(entry["missing"], 2, name)
            self.assertFalse(entry["available"], name)
        self.assertEqual(summary["scalars"], {})
        self.assertEqual(summary["counters"], {})
        self.assertEqual(summary["histograms"], {})
        # 关键：没有把 loss 拆成 CE+Lovász，也没有把 fused/point 填成总损失
        self.assertNotIn("ce", summary["scalars"])
        self.assertNotIn("lovasz", summary["scalars"])
        parsed = assert_no_nan_tokens(self, dumps_json(summary))
        self.assertIsNone(parsed["losses"]["ce"]["mean"])
        self.assertIsNone(parsed["losses"]["fused_loss"]["sum"])

    def test_f05a_actual_components_and_aux_scalars(self):
        acc = DeviceAccumulator(progress_every=None)
        # 旧 A/F05a result 形态：lab_fused_loss 是 CE+Lovász 合并值，无真实分项键
        results = [
            {"loss": torch.tensor(2.0, requires_grad=True) * 1,  # 带图输入也必须被 detach
             "lab_fused_loss": torch.tensor(1.2), "lab_point_loss": torch.tensor(1.6),
             "lab_point_loss_weighted": torch.tensor(0.8),
             "lab_gate_mean": torch.tensor(0.55), "lab_corrected_points": torch.tensor(7.0),
             "lab_outside_changes": torch.tensor(0.0), "lab_layer_valid_5cm": torch.tensor(4.0),
             "lab_layer_rows_40cm": torch.tensor(11.0), "seg_logits": torch.randn(5, 16)},
            {"loss": torch.tensor(4.0), "lab_fused_loss": torch.tensor(2.4),
             "lab_point_loss": torch.tensor(3.2), "lab_point_loss_weighted": torch.tensor(1.6),
             "lab_gate_mean": torch.tensor(0.65), "lab_corrected_points": torch.tensor(9.0),
             "lab_outside_changes": torch.tensor(1.0), "lab_layer_valid_5cm": torch.tensor(6.0),
             "lab_layer_rows_40cm": torch.tensor(13.0)},
        ]
        acc.add(results[0], successful=True, samples=5)
        # 带图 input 没有保留 graph：内部缓冲 requires_grad 必须全 False
        self.assertTrue(all(not buffer.requires_grad for buffer in acc._win_loss["loss"].values()))
        acc.add(results[1], successful=True, samples=5)
        summary = acc.epoch_merge()
        losses = summary["losses"]
        self.assertEqual(losses["loss"]["sum"], 6.0)
        self.assertEqual(losses["loss"]["count"], 2)
        self.assertAlmostEqual(losses["fused_loss"]["sum"], 3.6, places=5)
        self.assertAlmostEqual(losses["fused_loss"]["mean"], 1.8, places=5)
        self.assertAlmostEqual(losses["point_loss"]["sum"], 4.8, places=5)
        self.assertAlmostEqual(losses["point_loss_weighted"]["sum"], 2.4, places=5)
        # F05a 的融合项本身不可拆 -> ce/lovasz/point_ce/point_lovasz 仍为 null，不反推
        for name in ("ce", "lovasz", "point_ce", "point_lovasz"):
            entry = losses[name]
            self.assertIsNone(entry["sum"], name)
            self.assertIsNone(entry["mean"], name)
            self.assertEqual(entry["count"], 0, name)
            self.assertFalse(entry["available"], name)
        # 自动辅助标量：仅未被损失字段消费的标量 lab_*；非标量 seg_logits 跳过
        scalars = summary["scalars"]
        self.assertEqual(set(scalars), {"lab_gate_mean", "lab_corrected_points",
                                        "lab_outside_changes", "lab_layer_valid_5cm",
                                        "lab_layer_rows_40cm"})
        self.assertAlmostEqual(scalars["lab_gate_mean"]["mean"], 0.6)
        self.assertEqual(scalars["lab_corrected_points"]["sum"], 16.0)
        self.assertEqual(scalars["lab_outside_changes"]["sum"], 1.0)
        self.assertEqual(scalars["lab_layer_valid_5cm"]["sum"], 10.0)
        self.assertEqual(scalars["lab_layer_rows_40cm"]["mean"], 12.0)
        for consumed in ("lab_fused_loss", "lab_point_loss", "lab_point_loss_weighted"):
            self.assertNotIn(consumed, scalars)
        self.assertNotIn("seg_logits", scalars)
        self.assertNotIn("loss", scalars)
        # 显式 scalars 可覆盖自动值、追加新键；loss_fields 可自定义真实键
        acc2 = DeviceAccumulator(progress_every=None,
                                 loss_fields={"total": ("loss",), "head": "aux_loss"})
        acc2.add({"loss": torch.tensor(1.0), "aux_loss": torch.tensor(2.0),
                  "lab_gate_mean": torch.tensor(0.2), "lab_other": torch.tensor(5.0)},
                 successful=True, scalars={"lab_gate_mean": torch.tensor(0.8), "custom": 4})
        summary2 = acc2.epoch_merge()
        self.assertEqual(list(summary2["losses"]), ["total", "head"])
        self.assertEqual(summary2["losses"]["total"]["mean"], 1.0)
        self.assertEqual(summary2["losses"]["head"]["mean"], 2.0)
        self.assertAlmostEqual(summary2["scalars"]["lab_gate_mean"]["mean"], 0.8, places=6)
        self.assertEqual(summary2["scalars"]["lab_other"]["mean"], 5.0)
        self.assertEqual(summary2["scalars"]["custom"]["mean"], 4.0)

    def test_missing_and_nonfinite_loss_means(self):
        acc = DeviceAccumulator(progress_every=None)
        # 第1次：loss 缺失；第2次：loss=NaN，另给真实 CE；第3次：loss=4.0
        self.assertIsNone(acc.add({"other": 1}, successful=False, samples=2))
        acc.add({"loss": torch.tensor(float("nan")), "lab_ce_loss": torch.tensor(1.5)},
                successful=True, samples=2)
        acc.add({"loss": torch.tensor(4.0)}, successful=True, samples=2)
        summary = acc.epoch_merge()
        self.assertEqual((summary["attempts"], summary["updates"], summary["successful"],
                          summary["skipped"], summary["scheduler_steps"]), (3, 2, 2, 1, 2))
        loss = summary["losses"]["loss"]
        self.assertEqual((loss["sum"], loss["count"], loss["mean"]), (4.0, 1, 4.0))
        self.assertEqual((loss["missing"], loss["nonfinite"]), (1, 1))
        self.assertTrue(loss["available"])
        ce = summary["losses"]["ce"]
        self.assertEqual((ce["sum"], ce["count"], ce["mean"], ce["missing"], ce["nonfinite"]),
                         (1.5, 1, 1.5, 2, 0))
        self.assertTrue(ce["available"])
        # 全部非有限 -> sum/mean null，但 nonfinite 计数保留，绝无 NaN 进 JSON
        acc2 = DeviceAccumulator(progress_every=None)
        acc2.add({"loss": torch.tensor(float("inf"))}, successful=True)
        acc2.add({"loss": torch.tensor(float("-inf"))}, successful=True)
        summary2 = acc2.epoch_merge()
        loss2 = summary2["losses"]["loss"]
        self.assertIsNone(loss2["sum"])
        self.assertIsNone(loss2["mean"])
        self.assertEqual((loss2["count"], loss2["nonfinite"], loss2["missing"]), (0, 2, 0))
        self.assertFalse(loss2["available"])
        parsed = assert_no_nan_tokens(self, dumps_json(summary2))
        self.assertIsNone(parsed["losses"]["loss"]["mean"])
        self.assertEqual(parsed["losses"]["loss"]["nonfinite"], 2)
        # 大分母/小值精度：float64 设备累积
        acc3 = DeviceAccumulator(progress_every=None)
        for _ in range(1000):
            acc3.add({"loss": torch.tensor(0.1, dtype=torch.float64)}, successful=True)
        mean = acc3.epoch_merge()["losses"]["loss"]["mean"]
        self.assertAlmostEqual(mean, 0.1, places=12)
        # 非标量 loss 报错
        with self.assertRaises(ValueError):
            DeviceAccumulator(progress_every=None).add({"loss": torch.zeros(3)}, successful=True)

    def test_counters_scalars_histogram_and_json(self):
        acc = DeviceAccumulator(progress_every=None)
        class_counts = np.array([1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        acc.add({"loss": torch.tensor(1.0)}, successful=True, samples=4,
                counters={"projection_rows": 10, "total_rows": 12, "empty_clusters": 3,
                          "class_count": class_counts},
                scalars={"gate_mean": torch.tensor(0.25)},
                gate_values=torch.tensor([0.0, 0.005, 0.01, 0.999, 1.0, -0.1, 1.1, float("nan")],
                                         dtype=torch.float64))
        acc.add({"loss": torch.tensor(1.0)}, successful=True, samples=4,
                counters={"projection_rows": 5, "total_rows": 7,
                          "empty_clusters": np.array(1, dtype=np.int64),
                          "class_count": torch.tensor([0, 1] + [0] * 14, dtype=torch.int64)},
                scalars={"gate_mean": torch.tensor(0.75)},
                histograms={"gate": torch.tensor([0.5, -1.0, float("inf")]),
                            "entropy": np.array([0.0, 1.0, 0.5], dtype=np.float32)})
        summary = acc.epoch_merge()
        counters = summary["counters"]
        self.assertEqual(counters["projection_rows"], 15)
        self.assertEqual(counters["total_rows"], 19)
        self.assertEqual(counters["empty_clusters"], 4)
        self.assertEqual(counters["class_count"], [1, 3] + [0] * 14)
        self.assertAlmostEqual(summary["scalars"]["gate_mean"]["mean"], 0.5)
        gate = summary["histograms"]["gate"]
        self.assertEqual(gate["bin_count"], 100)
        self.assertEqual(len(gate["bins"]), 100)
        self.assertEqual(sum(gate["bins"]), gate["in_range"])
        self.assertEqual((gate["in_range"], gate["out_of_range"], gate["nonfinite"]), (6, 3, 2))
        self.assertEqual(gate["bins"][0], 2)     # 0.0、0.005 落入桶0
        self.assertEqual(gate["bins"][1], 1)     # 0.01 -> 桶1
        self.assertEqual(gate["bins"][99], 2)    # 0.999、1.0 归最后一桶
        self.assertEqual(gate["bins"][50], 1)    # 第二次的 0.5
        entropy = summary["histograms"]["entropy"]
        self.assertEqual((entropy["in_range"], entropy["out_of_range"], entropy["nonfinite"]), (3, 0, 0))
        self.assertEqual(entropy["bins"][0], 1)
        self.assertEqual(entropy["bins"][50], 1)
        self.assertEqual(entropy["bins"][99], 1)
        parsed = assert_no_nan_tokens(self, dumps_json(summary))
        self.assertEqual(len(parsed["histograms"]["gate"]["bins"]), 100)
        # 非法计数类型/形状/负等待/调度一致性
        acc_bad = DeviceAccumulator(progress_every=None)
        with self.assertRaises(TypeError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, counters={"x": 1.5})
        with self.assertRaises(TypeError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, counters={"x": True})
        with self.assertRaises(TypeError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True,
                        counters={"x": torch.tensor(1.0)})
        self.assertIsNone(acc_bad.add({"loss": torch.tensor(1.0)}, successful=True,
                                      counters={"x": 2}, samples=1))
        with self.assertRaises(ValueError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, counters={"x": [1, 2]})
        with self.assertRaises(ValueError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, data_wait_s=-0.1)
        with self.assertRaises(ValueError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=False, scheduler_step=True)
        with self.assertRaises(TypeError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=1)
        with self.assertRaises(TypeError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, samples="x")
        with self.assertRaises(ValueError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, samples=-1)
        with self.assertRaises(TypeError):
            acc_bad.add({"loss": torch.tensor(1.0)}, successful=True, samples=True)
        with self.assertRaises(TypeError):
            acc_bad.add([1, 2], successful=True)
        self.assertEqual(acc_bad.epoch_merge()["counters"], {"x": 2})

    def test_progress_at_every_100_attempts_and_counter_separation(self):
        acc = DeviceAccumulator(progress_every=100)
        progress = None
        scheduler_paused = 51
        for index in range(1, 101):
            successful = index % 10 != 0      # 10 次 AMP 跳步 -> 90 次成功更新
            scheduler_step = False if index == scheduler_paused else None
            result = {
                "loss": torch.tensor(index * 0.1, dtype=torch.float64),
                "lab_fused_loss": torch.tensor(index * 0.05, dtype=torch.float64),
                "lab_point_loss": torch.tensor(index * 0.02, dtype=torch.float64),
                "lab_point_loss_weighted": torch.tensor(index * 0.01, dtype=torch.float64),
                "lab_gate_mean": torch.tensor(0.25, dtype=torch.float64),
                "seg_logits": torch.zeros(2, 16),
            }
            returned = acc.add(result, successful=successful, scheduler_step=scheduler_step,
                               samples=index, data_wait_s=0.25, epoch=1,
                               gate_values=torch.tensor([0.5]))
            if index < 100:
                self.assertIsNone(returned)
            else:
                progress = returned
        self.assertIsNotNone(progress)
        self.assertEqual(progress["event"], "progress")
        self.assertEqual(progress["attempt"], 100)
        self.assertEqual(progress["epoch"], 1)
        self.assertEqual((progress["attempts"], progress["updates"], progress["successful"],
                          progress["skipped"], progress["scheduler_steps"]), (100, 90, 90, 10, 89))
        self.assertEqual(progress["samples"], sum(range(1, 101)))
        self.assertAlmostEqual(progress["data_wait_s"], 25.0)
        self.assertAlmostEqual(progress["losses"]["loss"]["mean"], 5.05)
        self.assertAlmostEqual(progress["losses"]["fused_loss"]["mean"], 2.525)
        self.assertEqual(progress["losses"]["ce"]["mean"], None)
        self.assertNotIn("histograms", progress)       # 轻量进度不带 100 桶直方图
        self.assertEqual(progress["scalars"]["lab_gate_mean"]["mean"], 0.25)
        # 第100次尝试时的自动 flush 已把窗口并入本轮；轮末完整摘要含直方图且计数不重复
        self.assertEqual(acc.pending_attempts, 0)
        epoch = acc.epoch_merge()
        self.assertEqual(epoch["event"], "epoch")
        self.assertEqual((epoch["attempts"], epoch["successful"], epoch["skipped"],
                          epoch["scheduler_steps"], epoch["samples"]), (100, 90, 10, 89, 5050))
        self.assertAlmostEqual(epoch["data_wait_s"], 25.0)
        self.assertIn("gate", epoch["histograms"])
        self.assertEqual(epoch["histograms"]["gate"]["in_range"], 100)
        self.assertEqual(epoch["histograms"]["gate"]["bins"][50], 100)
        # epoch_merge 默认清空本轮；全程累计保留
        self.assertEqual(acc.pending_attempts, 0)
        self.assertIsNone(acc.add({"loss": torch.tensor(2.0)}, successful=True, samples=1,
                                  gate_values=torch.tensor([0.5])))
        next_epoch = acc.epoch_merge()
        self.assertEqual((next_epoch["attempts"], next_epoch["successful"], next_epoch["samples"]),
                         (1, 1, 1))
        self.assertEqual(next_epoch["histograms"]["gate"]["in_range"], 1)
        self.assertEqual(next_epoch["histograms"]["gate"]["bins"][50], 1)
        self.assertAlmostEqual(next_epoch["losses"]["loss"]["mean"], 2.0)
        total = acc.total_summary()
        self.assertEqual((total["attempts"], total["successful"], total["skipped"], total["samples"]),
                         (101, 91, 10, 5051))
        self.assertEqual(total["histograms"]["gate"]["in_range"], 101)
        # 续训偏移：从第 95 次起算，第 5 次本地 add 命中全局第 100 次进度
        resumed = DeviceAccumulator(progress_every=100, initial_attempts=95)
        hit = None
        for local in range(1, 6):
            hit = resumed.add({"loss": torch.tensor(1.0)}, successful=True)
            if local < 5:
                self.assertIsNone(hit)
        self.assertIsNotNone(hit)
        self.assertEqual((hit["attempt"], hit["attempts"]), (100, 5))

    def test_flush_window_and_state_roundtrip(self):
        acc = DeviceAccumulator(progress_every=None)
        self.assertEqual(acc.flush()["attempts"], 0)
        acc.add({"loss": torch.tensor(1.0)}, successful=True, samples=2,
                counters={"seen": 1}, gate_values=torch.tensor([0.25]))
        self.assertEqual(acc.pending_attempts, 1)
        window = acc.flush()
        self.assertEqual(window["event"], "flush")
        self.assertEqual((window["attempts"], window["updates"], window["samples"]), (1, 1, 2))
        self.assertEqual(window["losses"]["loss"]["mean"], 1.0)
        self.assertEqual(window["histograms"]["gate"]["in_range"], 1)
        self.assertEqual(acc.pending_attempts, 0)
        self.assertEqual(acc.flush()["attempts"], 0)   # 空窗口
        acc.add({"loss": torch.tensor(3.0)}, successful=True, samples=2,
                counters={"seen": 1}, gate_values=torch.tensor([0.75]))
        state = acc.state_dict()
        self.assertEqual(state["schema"], "v3_device_accumulator_state_1")
        self.assertEqual(acc.pending_attempts, 0)
        # 状态本身可严格 JSON 序列化
        parsed_state = assert_no_nan_tokens(self, dumps_json(state))
        self.assertEqual(parsed_state["epoch"]["attempts"], 2)
        # 新实例恢复后继续累计
        restored = DeviceAccumulator(progress_every=None, initial_attempts=state["attempt_counter"])
        restored.load_state_dict(parsed_state)
        self.assertEqual(restored.attempt_counter, 2)
        self.assertIsNone(restored.add({"loss": torch.tensor(5.0)}, successful=True,
                                       samples=1, counters={"seen": 2},
                                       gate_values=torch.tensor([0.875])))
        summary = restored.epoch_merge()
        self.assertEqual((summary["attempts"], summary["successful"], summary["samples"],
                          summary["counters"]["seen"]), (3, 3, 5, 4))
        self.assertEqual((summary["losses"]["loss"]["sum"], summary["losses"]["loss"]["count"]),
                         (9.0, 3))
        self.assertEqual(summary["histograms"]["gate"]["in_range"], 3)
        self.assertEqual(summary["histograms"]["gate"]["bins"][25], 1)
        self.assertEqual(summary["histograms"]["gate"]["bins"][75], 1)
        self.assertEqual(summary["histograms"]["gate"]["bins"][87], 1)
        # 不兼容状态/非空窗口不可加载
        with self.assertRaises(ValueError):
            DeviceAccumulator(progress_every=None).load_state_dict({"schema": "other"})
        with self.assertRaises(ValueError):
            DeviceAccumulator(progress_every=None, gate_bins=10).load_state_dict(state)
        with self.assertRaises(ValueError):
            DeviceAccumulator(progress_every=None, loss_fields={"loss": ("loss",)}).load_state_dict(state)
        dirty = DeviceAccumulator(progress_every=None)
        dirty.add({"loss": torch.tensor(1.0)}, successful=True)
        with self.assertRaises(RuntimeError):
            dirty.load_state_dict(state)
        # epoch_reset 丢弃本轮但保留全程
        acc.epoch_reset()
        self.assertEqual(acc.epoch_merge()["attempts"], 0)
        self.assertEqual(acc.total_summary()["attempts"], 2)


# ====================================================================== 首 5 成功更新探针
class _FakeScaler:
    """模拟 AMP GradScaler 的 scale/unscale/skip/update 语义，与旧 apply_optimizer_step 兼容。"""

    def __init__(self, skip_attempts=()):
        self._scale = 1024.0
        self.skip_attempts = set(skip_attempts)
        self.attempt = 0
        self._skipped = False

    def get_scale(self):
        return self._scale

    def scale(self, loss):
        return loss * self._scale

    def unscale_(self, optimizer):
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    param.grad.div_(self._scale)

    def step(self, optimizer):
        self.attempt += 1
        self._skipped = self.attempt in self.skip_attempts
        if not self._skipped:
            optimizer.step()

    def update(self):
        if self._skipped:
            self._scale *= 0.5
        self._skipped = False


class _ProbeNet(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(11)
        self.backbone = nn.Linear(4, 6)
        self.seg_head = nn.Linear(6, 3)
        self.lab_correction = nn.Module()
        self.lab_correction.delta = nn.Linear(6, 3)
        self.frozen_branch = nn.Linear(2, 2)
        for parameter in self.frozen_branch.parameters():
            parameter.requires_grad_(False)
        self.unused = nn.Parameter(torch.ones(2))

    def forward(self, inputs):
        hidden = torch.tanh(self.backbone(inputs))
        return self.seg_head(hidden) + self.lab_correction.delta(hidden)


def _probe_attempt(model, optimizer, scheduler, probe, scaler, inputs, target, *,
                   attempt, update, clip=0.05, lr_override=None, valid_inputs=None,
                   has_image_support=None, epoch=0, batch=0, loss_override=None, extra=None):
    """复刻旧 A/train.py 的反向 → unscale → 裁剪 → 更新 → 记录顺序。"""
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(inputs), target)
    if scaler is not None:
        scaler.scale(loss).backward()
        probe.capture_pre_unscale(scaler=scaler)
        scaler.unscale_(optimizer)
    else:
        loss.backward()
        probe.capture_pre_unscale(scaler=None)
    probe.capture_unscaled(scaler=scaler)
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip) if clip is not None else None
    lr_now = [group["lr"] for group in optimizer.param_groups]
    probe.capture_clipped(total_norm, lr=lr_now)
    successful, before_scale, after_scale = OLD_SETUP.apply_optimizer_step(scaler, optimizer, scheduler)
    record = probe.finish_attempt(
        successful=successful, attempt=attempt, update=update, optimizer=optimizer, scaler=scaler,
        before_scale=before_scale, after_scale=after_scale, lr=lr_override if lr_override is not None else lr_now,
        valid_inputs=valid_inputs, has_image_support=has_image_support, epoch=epoch, batch=batch,
        loss=loss_override if loss_override is not None else loss.detach(), extra=extra)
    return record, successful, lr_now


class GradientProbeTests(unittest.TestCase):
    def _make(self, watched=None, **probe_kwargs):
        model = _ProbeNet()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=0.01, weight_decay=0.005)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        if watched is None:
            watched = {"backbone.weight": model.backbone.weight,
                       "lab_correction.delta.weight": model.lab_correction.delta.weight}
        probe = GradientProbe(model, watched=watched, **probe_kwargs)
        inputs = torch.randn(8, 4)
        target = torch.randint(0, 3, (8,))
        return model, optimizer, scheduler, probe, inputs, target

    def test_amp_skips_first5_and_unscale_clip_stages(self):
        model, optimizer, scheduler, probe, inputs, target = self._make()
        scaler = _FakeScaler(skip_attempts={2, 4})
        torch.manual_seed(123)
        attempts = updates = 0
        records = []
        for _ in range(8):
            attempts += 1
            before = {name: tensor.detach().clone() for name, tensor in probe.watched.items()}
            before_l2 = {name: float(tensor.float().pow(2).sum().sqrt().item())
                         for name, tensor in before.items()}
            record, successful, lr_now = _probe_attempt(
                model, optimizer, scheduler, probe, scaler, inputs, target,
                attempt=attempts, update=updates + 1, clip=0.05, epoch=0, batch=attempts - 1)
            if successful:
                updates += 1
            if record is None:
                continue
            records.append(record)
            # 实际 LR：step 前实测值；StepLR 只在成功更新后推进
            self.assertEqual(record["lr"], lr_now)
            self.assertTrue(math.isclose(record["lr"][0], 0.01 * (0.5 ** (updates - 1)), rel_tol=1e-6))
            self.assertTrue(math.isclose(optimizer.param_groups[0]["lr"], 0.01 * (0.5 ** updates),
                                         rel_tol=1e-6))
            # 观察张量 step 前后参数变化与手算一致
            for name, tensor in probe.watched.items():
                expected_diff = float((tensor.detach() - before[name]).float().pow(2).sum().sqrt().item())
                entry = record["watched"][name]
                self.assertAlmostEqual(entry["update_l2"], expected_diff, places=7)
                self.assertAlmostEqual(entry["parameter_l2_before"], before_l2[name], places=5)
                self.assertAlmostEqual(entry["relative_update"], entry["update_l2"] / (before_l2[name] + 1e-12),
                                       places=8)
                self.assertTrue(entry["changed"])
            # 梯度阶段：pre_unscale(缩放后) = scale * post_unscale(反缩放后)
            gradients = record["gradients"]
            self.assertTrue(math.isclose(
                gradients["pre_unscale"]["grad_l2"],
                gradients["post_unscale"]["grad_l2"] * record["amp"]["scale_before"], rel_tol=1e-4))
            self.assertEqual(gradients["pre_unscale"]["amp_scale"], record["amp"]["scale_before"])
            self.assertEqual(gradients["post_unscale"]["amp_scale"], record["amp"]["scale_before"])
            self.assertTrue(math.isclose(gradients["post_clip"]["total_norm"],
                                         gradients["post_unscale"]["grad_l2"],
                                         rel_tol=1e-4, abs_tol=1e-6))
            self.assertLessEqual(gradients["post_clip"]["post_clip_grad_l2"], 0.05 + 1e-5)
            self.assertLessEqual(gradients["post_clip"]["post_clip_grad_l2"],
                                 gradients["post_unscale"]["grad_l2"] + 1e-7)
            self.assertLess(gradients["post_clip"]["post_clip_grad_l2"],
                            gradients["post_unscale"]["grad_l2"])  # 裁剪确实生效
            for stage in ("pre_unscale", "post_unscale", "post_clip"):
                stage_summary = gradients[stage]
                self.assertTrue(stage_summary["finite"])
                self.assertEqual(stage_summary["param_count"], 7)  # 6 个可训练 + unused
                self.assertEqual(stage_summary["grad_none_count"], 1)  # unused 无梯度
                self.assertEqual(stage_summary["grad_present_count"], 6)
                self.assertEqual(stage_summary["grad_zero_count"], 0)
                self.assertEqual(set(stage_summary["modules"]),
                                 {"backbone", "seg_head", "lab_correction", "unused"})
            for module_name in ("backbone", "seg_head", "lab_correction"):
                self.assertIn("parameter_l2", gradients["post_unscale"]["modules"][module_name])
                self.assertNotIn("parameter_l2", gradients["pre_unscale"]["modules"][module_name])
                self.assertEqual(gradients["post_unscale"]["modules"][module_name]["grad_none_count"], 0)
            self.assertEqual(gradients["post_unscale"]["modules"]["unused"]["grad_none_count"], 1)
            self.assertEqual(gradients["post_unscale"]["modules"]["unused"]["grad_l2"], 0.0)
            self.assertEqual(gradients["post_unscale"]["modules"]["unused"]["parameter_l2"], math.sqrt(2.0))
            self.assertTrue(record["frozen"]["passed"])
            self.assertEqual(record["frozen"]["with_grad"], [])
            self.assertGreaterEqual(record["frozen"]["params"], 2)
            self.assertEqual(record["frozen"]["model_frozen_parameters"], 2)
            self.assertEqual(record["frozen"]["model_trainable_parameters"], 7)
            self.assertEqual(record["alarms"], [])
        # 尝试 8 次：第 2、4 次 AMP 跳步 -> 6 次成功更新，但只记录前 5 个成功更新
        self.assertEqual(len(records), 5)
        self.assertEqual([record["attempt"] for record in records], [1, 3, 5, 6, 7])
        self.assertEqual([record["update"] for record in records], [1, 2, 3, 4, 5])
        self.assertEqual([record["attempts_observed"] for record in records], [1, 3, 5, 6, 7])
        self.assertEqual([record["successful_observed"] for record in records], [1, 2, 3, 4, 5])
        self.assertEqual([record["skipped_observed"] for record in records], [0, 1, 2, 2, 2])
        self.assertEqual([record["scheduler_steps_observed"] for record in records], [1, 2, 3, 4, 5])
        self.assertEqual([record["amp"]["scale_before"] for record in records],
                         [1024.0, 512.0, 256.0, 256.0, 256.0])
        self.assertEqual([record["amp"]["scale_after"] for record in records],
                         [1024.0, 512.0, 256.0, 256.0, 256.0])
        for record in records:
            self.assertTrue(record["amp"]["enabled"])
            self.assertTrue(record["optimizer_step"]["successful"])
            self.assertFalse(record["optimizer_step"]["amp_skipped"])
            self.assertTrue(record["scheduler_step"])
            self.assertEqual(record["kind"], "first_update")
            self.assertIsInstance(record["loss"], float)
        self.assertTrue(probe.done)
        self.assertFalse(probe.active)
        summary = probe.summary()
        self.assertEqual((summary["attempts"], summary["successful"], summary["skipped"],
                          summary["scheduler_steps"], summary["recorded_updates"]),
                         (8, 6, 2, 6, 5))
        self.assertEqual(scheduler.last_epoch, 6)  # 只随 6 次成功更新推进
        self.assertEqual(len(probe.alarms), 0)
        # 严格 JSONL 落盘：无 NaN/Infinity
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "first_updates.jsonl"
            self.assertEqual(probe.dump_jsonl(path), 5)
            text = path.read_text(encoding="utf-8")
            lines = text.strip().splitlines()
            self.assertEqual(len(lines), 5)
            for line in lines:
                assert_no_nan_tokens(self, line)
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)

    def test_non_amp_flow_valid_inputs_and_missing_capture_error(self):
        model, optimizer, scheduler, probe, inputs, target = self._make(max_updates=3)
        torch.manual_seed(5)
        records = []
        lr_history = []
        for attempt in range(1, 4):
            record, successful, lr_now = _probe_attempt(
                model, optimizer, scheduler, probe, None, inputs, target,
                attempt=attempt, update=attempt, clip=None,
                valid_inputs={"image_points": 8, "layer_valid": {"5cm": 3, "10cm": 2}},
                epoch=2, batch=attempt - 1, loss_override=torch.tensor(1.25))
            self.assertTrue(successful)
            records.append(record)
            lr_history.append(lr_now)
        for index, (record, lr_now) in enumerate(zip(records, lr_history), start=1):
            self.assertEqual((record["attempt"], record["update"]), (index, index))
            self.assertFalse(record["amp"]["enabled"])
            self.assertIsNone(record["amp"]["scale_before"])
            self.assertIsNone(record["amp"]["scale_after"])
            gradients = record["gradients"]
            self.assertIsNotNone(gradients["pre_unscale"])
            # 无 AMP：unscale 前后梯度相同（没有缩放）
            self.assertAlmostEqual(gradients["pre_unscale"]["grad_l2"],
                                   gradients["post_unscale"]["grad_l2"], places=6)
            # 无裁剪：total_norm 记 null；后裁剪范数等于未裁剪梯度总范数
            self.assertIsNone(gradients["post_clip"]["total_norm"])
            self.assertAlmostEqual(gradients["post_clip"]["post_clip_grad_l2"],
                                   gradients["post_unscale"]["grad_l2"], places=6)
            self.assertEqual(record["lr"], lr_now)
            self.assertEqual(record["epoch"], 2)
            self.assertEqual(record["batch"], index - 1)
            self.assertEqual(record["loss"], 1.25)
            self.assertEqual(record["valid_inputs"],
                             {"image_points": 8, "layer_valid": {"5cm": 3, "10cm": 2}})
            self.assertIs(record["image_support"], True)  # 由 image_points=8>0 推断
            self.assertEqual(record["image_branch"]["supported"], True)
            self.assertEqual(record["missing"], [])
            self.assertEqual(record["alarms"], [])
        self.assertTrue(probe.done)
        # 缺阶段采集：成功更新时明确报错，不写半条记录
        model2, optimizer2, scheduler2, probe2, inputs2, target2 = self._make()
        optimizer2.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model2(inputs2), target2)
        loss.backward()
        probe2.capture_unscaled()
        optimizer2.step()
        with self.assertRaises(RuntimeError) as error:
            probe2.finish_attempt(successful=True, attempt=1, update=1, optimizer=optimizer2,
                                  lr=[0.01], loss=loss.detach())
        self.assertIn("pre_unscale", str(error.exception))
        self.assertIn("post_clip", str(error.exception))
        self.assertEqual(probe2.records, [])
        self.assertIsNone(probe2._pending)
        self.assertTrue(probe2.active)

    def test_missing_image_support_and_backfill_once(self):
        # 前 5 次成功更新全无有图支持 -> 每条记缺失；之后首个有支持批补采一次
        model, optimizer, scheduler, probe, inputs, target = self._make(max_updates=5)
        torch.manual_seed(9)
        supports = [False, False, False, False, False, True, True]
        records = []
        for index, support in enumerate(supports, start=1):
            valid_inputs = {"image_points": 8 if support else 0,
                            "layer_valid": {"5cm": 3 if support else 0}}
            record, successful, _ = _probe_attempt(
                model, optimizer, scheduler, probe, None, inputs, target,
                attempt=index, update=index, clip=1.0, valid_inputs=valid_inputs,
                has_image_support=None, epoch=0, batch=index - 1)
            self.assertTrue(successful)
            if record is not None:
                records.append(record)
        self.assertEqual(len(records), 6)
        self.assertEqual([record["kind"] for record in records],
                         ["first_update"] * 5 + ["support_backfill"])
        self.assertEqual([record["update"] for record in records], [1, 2, 3, 4, 5, 6])
        self.assertEqual([record["attempt"] for record in records], [1, 2, 3, 4, 5, 6])
        for record in records[:5]:
            self.assertIs(record["image_support"], False)
            self.assertIsNone(record["valid_inputs"])
            self.assertIsNone(record["image_branch"])
            self.assertEqual(record["missing"], ["image_branch:no_support"])
        # 第 6 次成功更新补采：真实有图分支输入，非缺失；第 7 次不再记录
        backfill = records[5]
        self.assertIs(backfill["image_support"], True)
        self.assertEqual(backfill["valid_inputs"],
                         {"image_points": 8, "layer_valid": {"5cm": 3}})
        self.assertEqual(backfill["image_branch"]["supported"], True)
        self.assertEqual(backfill["missing"], [])
        self.assertTrue(probe.done)
        self.assertFalse(probe.active)
        self.assertFalse(probe.summary()["pending_support_backfill"])
        self.assertEqual(probe.summary()["recorded_updates"], 5)
        self.assertEqual(probe.summary()["successful"], 7)
        self.assertEqual(probe.summary()["attempts"], 7)
        # 中途恢复：第 1 条缺失，第 2 条起有支持 -> 后续正常记录即补齐，不额外补采
        model2, optimizer2, scheduler2, probe2, inputs2, target2 = self._make(max_updates=5)
        torch.manual_seed(9)
        second_records = []
        for index, support in enumerate([False, True, True, True, True, True], start=1):
            record, _, _ = _probe_attempt(
                model2, optimizer2, scheduler2, probe2, None, inputs2, target2,
                attempt=index, update=index, clip=1.0,
                valid_inputs={"image_points": 8 if support else 0}, epoch=0, batch=index - 1)
            if record is not None:
                second_records.append(record)
        self.assertEqual(len(second_records), 5)
        self.assertTrue(all(record["kind"] == "first_update" for record in second_records))
        self.assertEqual(second_records[0]["missing"], ["image_branch:no_support"])
        self.assertEqual(second_records[1]["missing"], [])
        self.assertEqual(second_records[1]["valid_inputs"], {"image_points": 8})
        self.assertTrue(probe2.done)
        self.assertFalse(probe2.summary()["pending_support_backfill"])

    def test_zero_init_last_projection_warns_only_on_persistent_zero_update(self):
        class ZeroInitNet(nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(5)
                self.backbone = nn.Linear(4, 6)
                self.seg_head = nn.Linear(6, 3)
                self.lab_correction = nn.Module()
                self.lab_correction.point_proj = nn.Linear(6, 4)
                self.lab_correction.delta = nn.Linear(4, 3)
                nn.init.zeros_(self.lab_correction.delta.weight)
                nn.init.zeros_(self.lab_correction.delta.bias)

            def forward(self, inputs):
                hidden = torch.tanh(self.backbone(inputs))
                point_logits = self.seg_head(hidden)
                correction = self.lab_correction.delta(torch.tanh(self.lab_correction.point_proj(hidden)))
                return point_logits + correction

        torch.manual_seed(21)
        model = ZeroInitNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)
        probe = GradientProbe(model, watched={"lab_correction.point_proj.weight":
                                              model.lab_correction.point_proj.weight},
                              zero_update_alarm_after=2, max_updates=2)
        inputs = torch.randn(8, 4)
        target = torch.randint(0, 3, (8,))
        first, _, _ = _probe_attempt(model, optimizer, scheduler, probe, None, inputs, target,
                                     attempt=1, update=1, clip=None, epoch=0, batch=0)
        # 零末投影：第 1 步上游 point_proj 梯度为 0 -> 参数未动，但只算首次，不报警
        self.assertEqual(first["watched"]["lab_correction.point_proj.weight"]["update_l2"], 0.0)
        self.assertFalse(first["watched"]["lab_correction.point_proj.weight"]["changed"])
        self.assertEqual(first["alarms"], [])
        self.assertGreaterEqual(first["gradients"]["post_unscale"]["modules"]["lab_correction"]
                                ["grad_zero_count"], 2)
        self.assertGreater(model.lab_correction.delta.weight.detach().abs().sum().item(), 0.0)
        second, _, _ = _probe_attempt(model, optimizer, scheduler, probe, None, inputs, target,
                                      attempt=2, update=2, clip=None, epoch=0, batch=1)
        # 末投影已非零：第 2 步上游恢复更新 -> 不报警
        self.assertGreater(second["watched"]["lab_correction.point_proj.weight"]["update_l2"], 0.0)
        self.assertTrue(second["watched"]["lab_correction.point_proj.weight"]["changed"])
        self.assertEqual(second["alarms"], [])
        self.assertEqual(probe.alarms, [])
        self.assertTrue(probe.done)
        # 连续有支持仍零更新（unused 参数无梯度）：第一次不报，第二次报警一次，之后不重复
        model2, optimizer2, scheduler2, _, inputs2, target2 = self._make()
        probe2 = GradientProbe(model2, watched={"unused": model2.unused,
                                                "backbone.weight": model2.backbone.weight},
                               zero_update_alarm_after=2)
        torch.manual_seed(31)
        alarm_records = []
        for index in range(1, 4):
            record, _, _ = _probe_attempt(model2, optimizer2, scheduler2, probe2, None,
                                          inputs2, target2, attempt=index, update=index,
                                          clip=None, epoch=0, batch=index - 1)
            alarm_records.append(record)
        self.assertEqual(alarm_records[0]["alarms"], [])
        self.assertEqual(len(alarm_records[1]["alarms"]), 1)
        alarm = alarm_records[1]["alarms"][0]
        self.assertEqual(alarm["type"], "zero_update_persists")
        self.assertEqual(alarm["parameter"], "unused")
        self.assertEqual(alarm["consecutive_supported_updates"], 2)
        self.assertEqual(alarm["update"], 2)
        self.assertEqual(alarm_records[2]["alarms"], [])  # 同一次连零只报一次
        self.assertEqual(len(probe2.alarms), 1)
        unused = alarm_records[1]["watched"]["unused"]
        self.assertEqual(unused["update_l2"], 0.0)
        self.assertFalse(unused["changed"])
        self.assertGreater(alarm_records[1]["watched"]["backbone.weight"]["update_l2"], 0.0)
        # 文档：无支持更新不计入连零；若支持位未知(None)则按有支持处理

    def test_frozen_branch_audit_violation_and_explicit_parameters(self):
        model, optimizer, scheduler, probe, inputs, target = self._make()
        external_weight = nn.Parameter(torch.ones(3, 3), requires_grad=False)
        external_bias = nn.Parameter(torch.zeros(3), requires_grad=False)
        probe._frozen = probe._resolve_frozen({"img_enc": [external_weight, external_bias]},
                                             model)
        torch.manual_seed(3)
        record, _, _ = _probe_attempt(model, optimizer, scheduler, probe, None, inputs, target,
                                      attempt=1, update=1, clip=None, epoch=0, batch=0)
        self.assertEqual(record["frozen"]["params"], 4)  # 2 自动冻结 + 2 显式 img_enc
        self.assertEqual(record["frozen"]["with_grad"], [])
        self.assertEqual(record["frozen"]["trainable_in_frozen"], [])
        self.assertTrue(record["frozen"]["passed"])
        self.assertTrue(record["frozen"]["strict"])
        # 冻结支路被写入 .grad -> strict 默认直接 RuntimeError，不产生第 2 条记录
        frozen_weight = model.frozen_branch.weight
        frozen_weight.grad = torch.ones_like(frozen_weight)
        with self.assertRaises(RuntimeError) as error:
            _probe_attempt(model, optimizer, scheduler, probe, None, inputs, target,
                           attempt=2, update=2, clip=None, epoch=0, batch=1)
        self.assertIn("冻结支路", str(error.exception))
        self.assertEqual(len(probe.records), 1)
        self.assertTrue(probe.active)
        # 清除违规梯度后探针仍可继续并完成第 2 条记录
        frozen_weight.grad = None
        record2, _, _ = _probe_attempt(model, optimizer, scheduler, probe, None, inputs, target,
                                       attempt=3, update=2, clip=None, epoch=0, batch=2)
        self.assertIsNotNone(record2)
        # strict_frozen=False：只记录违规审计，不中止
        model3, optimizer3, scheduler3, _, inputs3, target3 = self._make(strict_frozen=False)
        probe3 = GradientProbe(model3, watched={"backbone.weight": model3.backbone.weight},
                               strict_frozen=False)
        model3.frozen_branch.bias.grad = torch.ones_like(model3.frozen_branch.bias)
        record3, _, _ = _probe_attempt(model3, optimizer3, scheduler3, probe3, None, inputs3,
                                       target3, attempt=1, update=1, clip=None, epoch=0, batch=0)
        self.assertFalse(record3["frozen"]["passed"])
        self.assertEqual(record3["frozen"]["with_grad"], ["frozen_branch.bias"])
        self.assertEqual(record3["frozen"]["with_grad_count"], 1)
        self.assertFalse(record3["frozen"]["strict"])
        # frozen_parameters   非映射/非张量报错；watch 冻结参数报错
        with self.assertRaises(TypeError):
            GradientProbe(model3, frozen_parameters=[external_weight])
        with self.assertRaises(ValueError):
            GradientProbe(model3, watched={"frozen_branch.weight": model3.frozen_branch.weight})
        with self.assertRaises(KeyError):
            GradientProbe(model3, watched=["no.such.parameter"])
        with self.assertRaises(ValueError):
            GradientProbe(model3, max_updates=0)
        with self.assertRaises(ValueError):
            GradientProbe(model3, zero_update_alarm_after=0)

    def test_watched_default_initial_offsets_and_extra_sanitized(self):
        model = _ProbeNet()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.SGD(trainable, lr=0.05)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100)
        probe = GradientProbe(model, initial_attempts=10, initial_updates=4,
                              initial_scheduler_steps=4, max_updates=2, strict_frozen=True)
        # 缺省 watched：named_parameters() 顺序的首个与最后一个可训练张量
        # （_ProbeNet 的直接参数 unused 先于子模块，末个为 lab_correction.delta.bias）
        self.assertEqual(list(probe.watched), ["unused", "lab_correction.delta.bias"])
        inputs = torch.randn(6, 4)
        target = torch.randint(0, 3, (6,))
        record, _, _ = _probe_attempt(model, optimizer, scheduler, probe, None, inputs, target,
                                      attempt=11, update=5, clip=None, epoch=3, batch=4,
                                      valid_inputs={"image_points": 6, "has_image_support": True},
                                      extra={"note": "fixed", "bad": float("nan"),
                                             "nested": [float("inf"), 2]})
        self.assertEqual((record["attempt"], record["update"]), (11, 5))
        self.assertEqual((record["attempts_observed"], record["successful_observed"],
                          record["scheduler_steps_observed"]), (11, 5, 5))
        self.assertEqual(record["watched"]["unused"]["update_l2"], 0.0)
        self.assertGreater(record["watched"]["lab_correction.delta.bias"]["update_l2"], 0.0)
        # 首条记录不因初始偏移误判连零
        self.assertEqual(record["alarms"], [])
        self.assertEqual(record["extra"], {"note": "fixed", "bad": None, "nested": [None, 2]})
        self.assertEqual(record["valid_inputs"], {"image_points": 6, "has_image_support": True})
        self.assertIs(record["image_support"], True)
        parsed = assert_no_nan_tokens(self, dumps_json(record))
        self.assertIsNone(parsed["extra"]["bad"])
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / "probe.jsonl"
            self.assertEqual(probe.dump_jsonl(scratch, mode="w"), 1)
            assert_no_nan_tokens(self, scratch.read_text(encoding="utf-8").strip())

    def test_probe_watched_validation(self):
        model = _ProbeNet()
        with self.assertRaises(ValueError):
            GradientProbe(model, watched={"unused": model.unused}, zero_update_alarm_after=0)
        with self.assertRaises(KeyError):
            GradientProbe(model, watched=["missing.weight"])
        with self.assertRaises(ValueError):
            GradientProbe(model, watched={"frozen_branch.weight": model.frozen_branch.weight})
        with self.assertRaises(TypeError):
            GradientProbe(model, watched={"backbone.weight": 3})
        with self.assertRaises(TypeError):
            GradientProbe(model, watched=[123])
        probe = GradientProbe(model, watched=["backbone.weight", ("unused", model.unused)])
        self.assertEqual(list(probe.watched), ["backbone.weight", "unused"])
        # 采集阶段乱序/重复报错
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
        inputs = torch.randn(4, 4)
        target = torch.randint(0, 3, (4,))
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(inputs), target).backward()
        probe.capture_pre_unscale()
        with self.assertRaises(RuntimeError):
            probe.capture_pre_unscale()
        probe.capture_unscaled()
        with self.assertRaises(RuntimeError):
            probe.capture_unscaled()
        probe.capture_clipped(None)
        with self.assertRaises(RuntimeError):
            probe.capture_clipped(None)
        optimizer.step()
        with self.assertRaises(ValueError):
            probe.finish_attempt(successful=False, scheduler_step=True, attempt=1, update=1)
        with self.assertRaises(TypeError):
            probe.finish_attempt(successful=1, attempt=1, update=1)


# ====================================================================== 双头梯度诊断
def _tiny_criteria(logits, target):
    """同一个可求导 criteria：CE + 0.05*logits² 均值（只用于验证采集，不是训练损失）。"""
    return F.cross_entropy(logits, target) + 0.05 * (logits ** 2).mean()


class _DualTinyNet(nn.Module):
    """带 BatchNorm（train 前向会改 running stats）与 Dropout（消耗 RNG）的微小双头模型。"""

    def __init__(self, loss_weight=0.5):
        super().__init__()
        torch.manual_seed(7)
        self.stem = nn.Linear(6, 8)
        self.bn = nn.BatchNorm1d(8)
        self.dec2 = nn.Linear(8, 8)
        self.dec3 = nn.Linear(8, 8)
        self.drop = nn.Dropout(0.25)
        self.point_head = nn.Linear(8, 4)
        self.correction = nn.Linear(8, 4)
        nn.init.normal_(self.correction.weight, std=0.2)
        nn.init.normal_(self.correction.bias, std=0.05)
        self.unused = nn.Parameter(torch.tensor([0.3, -0.2]))
        self.frozen_scalar = nn.Parameter(torch.ones(2), requires_grad=False)
        self.loss_weight = float(loss_weight)
        self.criteria = _tiny_criteria

    def _logits(self, inputs):
        hidden = torch.tanh(self.stem(inputs))
        hidden = self.bn(hidden)
        hidden = torch.relu(self.dec2(hidden))
        hidden = torch.relu(self.dec3(hidden))
        hidden = self.drop(hidden)
        point = self.point_head(hidden)
        fused = point + self.correction(hidden)
        return fused, point

    def forward(self, inputs, target):
        fused, point = self._logits(inputs)
        fused_loss = self.criteria(fused, target)
        point_loss = self.criteria(point, target)
        return {
            "seg_logits": fused, "point_logits": point,
            "loss": fused_loss + self.loss_weight * point_loss,
            "lab_fused_loss": fused_loss.detach(), "lab_point_loss": point_loss.detach(),
            "lab_point_loss_weighted": (self.loss_weight * point_loss).detach(),
            "target": target,
        }

    def components(self, inputs, target):
        """未来隔离诊断前向的接口示例：直接暴露带计算图的分项损失。"""
        fused, point = self._logits(inputs)
        fused_loss = self.criteria(fused, target)
        point_loss = self.criteria(point, target)
        return {"fused_loss": fused_loss, "point_loss": point_loss,
                "loss": fused_loss + self.loss_weight * point_loss,
                "seg_logits": fused, "point_logits": point}

    def single_head(self, inputs, target):
        fused, _ = self._logits(inputs)
        loss = self.criteria(fused, target)
        return {"seg_logits": fused, "loss": loss}


_SHARED_NAMES = ("dec2.weight", "dec2.bias", "dec3.weight", "dec3.bias")


def _consume_all_rng():
    _ = np.random.rand()
    _ = random.random()


def _manual_dual_grads(model, inputs, target, shared_names, weight, seed):
    """独立手算参考：同 seed 的只读副本前向 + 同一 criteria 重算 + autograd.grad。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    clone = copy.deepcopy(model)
    clone.train()
    _consume_all_rng()
    result = clone(inputs, target)
    fused_loss = clone.criteria(result["seg_logits"], target)
    point_loss = clone.criteria(result["point_logits"], target)
    weighted = weight * point_loss
    named = dict(clone.named_parameters())
    params = [named[name] for name in shared_names]
    grads_fused = torch.autograd.grad(fused_loss, params, retain_graph=True, allow_unused=True)
    grads_point = torch.autograd.grad(weighted, params, retain_graph=False, allow_unused=True)

    def flatten(grads):
        present = any(grad is not None for grad in grads)
        chunks = [torch.zeros(p.numel(), dtype=torch.float64) if g is None
                  else g.detach().reshape(-1).double() for g, p in zip(grads, params)]
        return present, torch.cat(chunks)

    present_f, flat_f = flatten(grads_fused)
    present_p, flat_p = flatten(grads_point)
    norm_f = float(flat_f.norm().item()) if present_f else None
    norm_p = float(flat_p.norm().item()) if present_p else None
    dot = float(torch.dot(flat_f, flat_p).item()) if (present_f and present_p) else None
    cosine = dot / (norm_f * norm_p) if (dot is not None and norm_f and norm_p) else None
    return {
        "clone": clone, "result": result, "fused_loss": float(fused_loss.detach().item()),
        "point_loss": float(point_loss.detach().item()),
        "reference": float(result["loss"].detach().item()),
        "norm_f": norm_f, "norm_p": norm_p, "dot": dot, "cosine": cosine,
        "grads_f": grads_fused, "grads_p": grads_point,
    }


def _numpy_state_equal(first, second):
    if first[0] != second[0] or not np.array_equal(first[1], second[1]):
        return False
    return first[2:] == second[2:]


class DualHeadGradientProbeTests(unittest.TestCase):
    def _setup(self, loss_weight=0.5, **probe_kwargs):
        model = _DualTinyNet(loss_weight=loss_weight)
        model.train()
        torch.manual_seed(100)
        inputs = torch.randn(12, 6)
        target = torch.randint(0, 4, (12,))
        kwargs = dict(shared_params=list(_SHARED_NAMES), criteria=model.criteria,
                      loss_weight=probe_kwargs.pop("probe_weight", loss_weight))
        kwargs.update(probe_kwargs)
        probe = DualHeadGradientProbe(model, **kwargs)
        return model, inputs, target, probe

    def test_criteria_recompute_matches_manual_and_isolates_state(self):
        model, inputs, target, probe = self._setup()
        seed = 20261220
        manual = _manual_dual_grads(model, inputs, target, _SHARED_NAMES, 0.5, seed)
        # 证明副本在训练态前向确实更新了 BN running stats（因此隔离恢复不是空操作）
        self.assertFalse(torch.equal(manual["clone"].bn.running_mean, model.bn.running_mean))
        # 在原模型上放哨兵梯度：诊断不得读写/替换它们，也不得更新参数
        sentinel_refs = {}
        sentinel_values = {}
        for name, parameter in model.named_parameters():
            parameter.grad = torch.full_like(parameter, 0.375)
            sentinel_refs[name] = parameter.grad
            sentinel_values[name] = parameter.grad.clone()
        params_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        buffers_before = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}
        flags_before = {module: module.training for module in model.modules()}
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        saved_torch = torch.get_rng_state().clone()
        saved_numpy = np.random.get_state()
        saved_random = random.getstate()

        def forward_fn():
            _consume_all_rng()
            return model(inputs, target)

        record = probe.run(forward_fn, epoch=15, batch=3, update=9,
                           extra={"phase": "deep", "bad": float("nan")})
        # ---- 状态隔离：RNG、BN buffer、training 标志、.grad 引用与数值、参数全部原样
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_torch))
        self.assertTrue(_numpy_state_equal(np.random.get_state(), saved_numpy))
        self.assertEqual(random.getstate(), saved_random)
        for name, buffer in model.named_buffers():
            self.assertTrue(torch.equal(buffer.detach(), buffers_before[name]), name)
        for module, flag in flags_before.items():
            self.assertEqual(module.training, flag)
        for name, parameter in model.named_parameters():
            self.assertIs(parameter.grad, sentinel_refs[name], name)
            self.assertTrue(torch.equal(parameter.grad, sentinel_values[name]), name)
            self.assertTrue(torch.equal(parameter.detach(), params_before[name]), name)
        # RNG 确实在诊断前向中被消耗过：恢复后下一次抽样应与从保存状态重新开始相同
        next_torch = torch.rand(3)
        torch.set_rng_state(saved_torch)
        self.assertTrue(torch.equal(next_torch, torch.rand(3)))
        next_numpy = np.random.rand(3)
        np.random.set_state(saved_numpy)
        self.assertTrue(np.array_equal(next_numpy, np.random.rand(3)))
        next_random = random.random()
        random.setstate(saved_random)
        self.assertEqual(next_random, random.random())
        # ---- 记录字段
        self.assertEqual(record["table"], "dual_head_gradient")
        self.assertEqual(record["mode"], "criteria_recompute")
        self.assertEqual(record["observation"], "fixed_batch_read_only_diagnostic")
        self.assertIs(record["optimizer_touched"], False)
        self.assertEqual((record["epoch"], record["batch"], record["update"]), (15, 3, 9))
        self.assertEqual(record["extra"], {"phase": "deep", "bad": None})
        self.assertEqual(record["loss_weight"], 0.5)
        self.assertEqual((record["shared_param_count"], record["shared_numel"]), (4, 8 * 8 + 8 + 8 * 8 + 8))
        isolation = record["isolation"]
        self.assertTrue(isolation["restored"])
        self.assertTrue(isolation["grad_refs_preserved"])
        self.assertGreater(isolation["buffers_saved"], 0)
        self.assertEqual(set(isolation["rng_streams_saved"]), {"torch", "random", "numpy"})
        # ---- 损失先核对加权和再求梯度
        losses = record["losses"]
        self.assertAlmostEqual(losses["fused"], manual["fused_loss"], places=6)
        self.assertAlmostEqual(losses["point"], manual["point_loss"], places=6)
        self.assertAlmostEqual(losses["point_weighted"], 0.5 * manual["point_loss"], places=6)
        self.assertAlmostEqual(losses["weighted_sum"], manual["reference"], places=6)
        self.assertAlmostEqual(losses["reference"], manual["reference"], places=6)
        self.assertTrue(losses["reference_checked"])
        self.assertIs(losses["matches_reference"], True)
        # ---- 梯度范数/点积/余弦/两者比与独立手算一致
        grad = record["grad"]
        self.assertTrue(grad["fused_present"])
        self.assertTrue(grad["point_present"])
        self.assertAlmostEqual(grad["fused_norm"], manual["norm_f"], places=5)
        self.assertAlmostEqual(grad["point_norm"], manual["norm_p"], places=5)
        self.assertAlmostEqual(grad["dot"], manual["dot"], places=5)
        self.assertAlmostEqual(grad["cosine"], manual["cosine"], places=5)
        self.assertAlmostEqual(grad["cosine"], grad["dot"] / (grad["fused_norm"] * grad["point_norm"]), places=10)
        self.assertAlmostEqual(grad["norm_ratio_point_over_fused"], grad["point_norm"] / grad["fused_norm"], places=10)
        self.assertAlmostEqual(grad["norm_ratio_fused_over_point"], grad["fused_norm"] / grad["point_norm"], places=10)
        self.assertFalse(grad["zero_norm"])
        self.assertEqual([entry["name"] for entry in record["per_parameter"]], list(_SHARED_NAMES))
        for entry, gf, gp, name in zip(record["per_parameter"], manual["grads_f"], manual["grads_p"], _SHARED_NAMES):
            self.assertTrue(entry["fused_present"] and entry["point_present"])
            self.assertAlmostEqual(entry["fused_norm"], float(gf.detach().double().norm().item()), places=5)
            self.assertAlmostEqual(entry["point_norm"], float(gp.detach().double().norm().item()), places=5)
            expected_cos = float(torch.dot(gf.detach().double().reshape(-1),
                                           gp.detach().double().reshape(-1)).item()) / (
                float(gf.detach().double().norm().item()) * float(gp.detach().double().norm().item()))
            self.assertAlmostEqual(entry["cosine"], expected_cos, places=5)
            self.assertGreater(entry["fused_norm"], 0.0)
        # 严格 JSON 落盘：extra 里 NaN -> null
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diagnostics.jsonl"
            self.assertEqual(probe.dump_jsonl(path, mode="w"), 1)
            text = path.read_text(encoding="utf-8")
            parsed = assert_no_nan_tokens(self, text.strip())
            self.assertIsNone(parsed["extra"]["bad"])
            self.assertEqual(len(probe.records), 1)

    def test_direct_differentiable_components_and_detached_rejected(self):
        model, inputs, target, _ = self._setup()
        seed = 77
        manual = _manual_dual_grads(model, inputs, target, _SHARED_NAMES, 0.5, seed)
        # 1) 直接提供带图 fused_loss/point_loss：不调用 criteria 也能采集
        direct_probe = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES), criteria=None,
                                             loss_weight=0.5)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        direct = direct_probe.run(lambda: model.components(inputs, target))
        self.assertEqual(direct["mode"], "direct_components")
        self.assertTrue(direct["losses"]["matches_reference"])
        self.assertAlmostEqual(direct["grad"]["fused_norm"], manual["norm_f"], places=5)
        self.assertAlmostEqual(direct["grad"]["point_norm"], manual["norm_p"], places=5)
        self.assertAlmostEqual(direct["grad"]["cosine"], manual["cosine"], places=5)
        self.assertAlmostEqual(direct["losses"]["fused"], manual["fused_loss"], places=6)
        # 2) 对已 detach 的分项日志值求梯度：必须明确报错，不能“成功”产出假梯度
        detached_probe = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES), criteria=None,
                                               loss_weight=0.5)

        def detached_components():
            result = model(inputs, target)
            return {"fused_loss": result["lab_fused_loss"].detach(),
                    "point_loss": result["lab_point_loss"].detach(),
                    "loss": (result["lab_fused_loss"] + 0.5 * result["lab_point_loss"]).detach()}

        buffers_before = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}
        sentinel = torch.full_like(model.dec2.weight, 0.125)
        model.dec2.weight.grad = sentinel
        with self.assertRaises(RuntimeError) as error:
            detached_probe.run(detached_components)
        message = str(error.exception)
        self.assertIn("日志值", message)
        self.assertIn("detach", message)
        self.assertEqual(detached_probe.records, [])
        # 失败时隔离同样恢复：BN、哨兵梯度、RNG 均原样
        for name, buffer in model.named_buffers():
            self.assertTrue(torch.equal(buffer.detach(), buffers_before[name]), name)
        self.assertIs(model.dec2.weight.grad, sentinel)
        self.assertTrue(torch.equal(model.dec2.weight.grad, torch.full_like(sentinel, 0.125)))
        # 3) 只有 detach 的 lab_* 日志、没有可求导 logits/分项：明确拒绝（不读日志值 backward）
        log_only_probe = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES),
                                               criteria=model.criteria, loss_weight=0.5)

        def log_only():
            result = model(inputs, target)
            return {"lab_fused_loss": result["lab_fused_loss"],
                    "lab_point_loss": result["lab_point_loss"],
                    "lab_point_loss_weighted": result["lab_point_loss_weighted"],
                    "loss": result["loss"].detach()}

        with self.assertRaises(ValueError) as error2:
            log_only_probe.run(log_only)
        self.assertIn("单损失模型", str(error2.exception))
        self.assertEqual(log_only_probe.records, [])
        model.dec2.weight.grad = None

    def test_reference_mismatch_missing_reference_and_recovery(self):
        model, inputs, target, probe = self._setup()
        sentinel = torch.full_like(model.dec3.weight, 0.5)
        model.dec3.weight.grad = sentinel
        buffers_before = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}
        torch.manual_seed(999)
        np.random.seed(999)
        random.seed(999)
        saved_torch = torch.get_rng_state().clone()
        saved_numpy = np.random.get_state()
        saved_random = random.getstate()

        def mismatched():
            result = model(inputs, target)
            return {"seg_logits": result["seg_logits"], "point_logits": result["point_logits"],
                    "loss": (result["lab_fused_loss"] + 0.25 * result["lab_point_loss"]),
                    "target": target}

        with self.assertRaises(RuntimeError) as error:
            probe.run(mismatched)
        self.assertIn("加权和", str(error.exception))
        self.assertEqual(probe.records, [])
        # 核对失败发生在求梯度之前：梯度哨兵、BN、RNG 均未被改动
        self.assertIs(model.dec3.weight.grad, sentinel)
        for name, buffer in model.named_buffers():
            self.assertTrue(torch.equal(buffer.detach(), buffers_before[name]), name)
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_torch))
        self.assertTrue(_numpy_state_equal(np.random.get_state(), saved_numpy))
        self.assertEqual(random.getstate(), saved_random)
        # 同一探针随后对正确 forward 仍可正常采集（不残留 pending/错误状态）
        torch.manual_seed(5)
        good = probe.run(lambda: model(inputs, target), epoch=5, batch=0)
        self.assertEqual(good["mode"], "criteria_recompute")
        self.assertTrue(good["losses"]["matches_reference"])
        self.assertGreater(good["grad"]["fused_norm"], 0.0)
        self.assertEqual(len(probe.records), 1)
        self.assertIs(model.dec3.weight.grad, sentinel)
        # 缺原 loss：默认报错；显式 require_reference=False 才允许不核对
        strict_probe = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES),
                                             criteria=model.criteria, loss_weight=0.5)

        def without_reference():
            return {key: value for key, value in model(inputs, target).items() if key != "loss"}

        with self.assertRaises(RuntimeError) as error2:
            strict_probe.run(without_reference)
        self.assertIn("缺少原 loss 参照", str(error2.exception))
        self.assertEqual(strict_probe.records, [])
        loose_probe = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES),
                                            criteria=model.criteria, loss_weight=0.5,
                                            require_reference=False)
        loose = loose_probe.run(without_reference)
        self.assertFalse(loose["losses"]["reference_checked"])
        self.assertIsNone(loose["losses"]["matches_reference"])
        self.assertIsNone(loose["losses"]["reference"])
        self.assertGreater(loose["grad"]["fused_norm"], 0.0)

    def test_zero_norm_empty_gradient_and_single_head(self):
        # 1) loss_weight=0：加权点头项梯度为 0 -> 范数 0.0、点积 0.0、余弦/比值为 null
        model0, inputs, target, probe0 = self._setup(loss_weight=0.0)
        record0 = probe0.run(lambda: model0(inputs, target), epoch=5, batch=1)
        grad0 = record0["grad"]
        self.assertTrue(grad0["fused_present"])
        self.assertTrue(grad0["point_present"])
        self.assertGreater(grad0["fused_norm"], 0.0)
        self.assertEqual(grad0["point_norm"], 0.0)
        self.assertEqual(grad0["dot"], 0.0)
        self.assertIsNone(grad0["cosine"])
        self.assertIsNone(grad0["norm_ratio_point_over_fused"])
        self.assertIsNone(grad0["norm_ratio_fused_over_point"])
        self.assertTrue(grad0["zero_norm"])
        self.assertTrue(record0["losses"]["matches_reference"])
        self.assertEqual(record0["losses"]["point_weighted"], 0.0)
        for entry in record0["per_parameter"]:
            self.assertEqual(entry["point_norm"], 0.0)
            self.assertIsNone(entry["cosine"])
        # 明确：零范数不产生 0/0，余弦/比值在 JSON 中为 null
        parsed0 = assert_no_nan_tokens(self, dumps_json(record0))
        self.assertIsNone(parsed0["grad"]["cosine"])

        # 2) 共享参数全未被使用：空梯度 -> 两范数/点积/余弦/比值全部 null
        model, inputs, target, _ = self._setup()
        unused_probe = DualHeadGradientProbe(model, shared_params={"unused": model.unused},
                                             criteria=model.criteria, loss_weight=0.5)
        unused = unused_probe.run(lambda: model(inputs, target))
        grad_u = unused["grad"]
        self.assertFalse(grad_u["fused_present"])
        self.assertFalse(grad_u["point_present"])
        for key in ("fused_norm", "point_norm", "dot", "cosine",
                    "norm_ratio_point_over_fused", "norm_ratio_fused_over_point"):
            self.assertIsNone(grad_u[key], key)
        self.assertFalse(grad_u["zero_norm"])
        self.assertEqual(len(unused["per_parameter"]), 1)
        self.assertFalse(unused["per_parameter"][0]["fused_present"])
        self.assertIsNone(unused["per_parameter"][0]["fused_norm"])
        self.assertTrue(unused["losses"]["matches_reference"])
        parsed_u = assert_no_nan_tokens(self, dumps_json(unused))
        self.assertIsNone(parsed_u["grad"]["dot"])

        # 3) 混合：共享列表同时含已用 dec3 与未用 unused；缺失梯度按 0 对齐，范数只来自 dec3
        mixed_probe = DualHeadGradientProbe(
            model, shared_params=["dec3.weight", "dec3.bias", ("unused", model.unused)],
            criteria=model.criteria, loss_weight=0.5)
        only_probe = DualHeadGradientProbe(model, shared_params=["dec3.weight", "dec3.bias"],
                                           criteria=model.criteria, loss_weight=0.5)
        torch.manual_seed(444)
        np.random.seed(444)
        random.seed(444)
        mixed = mixed_probe.run(lambda: model(inputs, target))
        torch.manual_seed(444)
        np.random.seed(444)
        random.seed(444)
        only = only_probe.run(lambda: model(inputs, target))
        self.assertAlmostEqual(mixed["grad"]["fused_norm"], only["grad"]["fused_norm"], places=5)
        self.assertAlmostEqual(mixed["grad"]["point_norm"], only["grad"]["point_norm"], places=5)
        self.assertAlmostEqual(mixed["grad"]["cosine"], only["grad"]["cosine"], places=5)
        by_name = {entry["name"]: entry for entry in mixed["per_parameter"]}
        self.assertEqual(by_name["unused"]["fused_norm"], None)
        self.assertEqual(by_name["unused"]["point_norm"], None)
        self.assertFalse(by_name["unused"]["fused_present"])
        self.assertIsNone(by_name["unused"]["cosine"])
        self.assertAlmostEqual(by_name["dec3.weight"]["fused_norm"],
                               only["per_parameter"][0]["fused_norm"], places=5)
        self.assertEqual(mixed["shared_param_count"], 3)

        # 3b) 单边空梯度：correction 只参与融合头，不参与点头损失 -> gP 全空 -> 范数/余弦 null
        one_sided = DualHeadGradientProbe(
            model, shared_params={"correction.weight": model.correction.weight},
            criteria=model.criteria, loss_weight=0.5)
        record_one = one_sided.run(lambda: model(inputs, target))
        grad_one = record_one["grad"]
        self.assertTrue(grad_one["fused_present"])
        self.assertFalse(grad_one["point_present"])
        self.assertGreater(grad_one["fused_norm"], 0.0)
        self.assertIsNone(grad_one["point_norm"])
        self.assertIsNone(grad_one["dot"])
        self.assertIsNone(grad_one["cosine"])
        self.assertIsNone(grad_one["norm_ratio_point_over_fused"])
        self.assertIsNone(grad_one["norm_ratio_fused_over_point"])
        self.assertFalse(grad_one["zero_norm"])
        only_param = record_one["per_parameter"][0]
        self.assertTrue(only_param["fused_present"])
        self.assertFalse(only_param["point_present"])
        self.assertGreater(only_param["fused_norm"], 0.0)
        self.assertIsNone(only_param["point_norm"])
        self.assertIsNone(only_param["cosine"])
        assert_no_nan_tokens(self, dumps_json(record_one))

        # 4) 单头模型：不填双头夹角，明确报错
        single_probe = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES),
                                             criteria=model.criteria, loss_weight=0.5)
        with self.assertRaises(ValueError) as error:
            single_probe.run(lambda: model.single_head(inputs, target))
        self.assertIn("单损失模型", str(error.exception))
        self.assertEqual(single_probe.records, [])
        no_criteria = DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES),
                                            criteria=None, loss_weight=0.5)
        with self.assertRaises(ValueError) as error2:
            no_criteria.run(lambda: model.single_head(inputs, target))
        self.assertIn("没有双头可求导来源", str(error2.exception))
        self.assertEqual(no_criteria.records, [])
        # 5) shared_params/criteria 校验
        with self.assertRaises(ValueError):
            DualHeadGradientProbe(model, shared_params=[], criteria=model.criteria)
        with self.assertRaises(ValueError):
            DualHeadGradientProbe(model, shared_params=["frozen_scalar"], criteria=model.criteria)
        with self.assertRaises(KeyError):
            DualHeadGradientProbe(model, shared_params=["no.such"], criteria=model.criteria)
        with self.assertRaises(ValueError):
            DualHeadGradientProbe(model, shared_params=["dec2.weight", "dec2.weight"],
                                  criteria=model.criteria)
        with self.assertRaises(TypeError):
            DualHeadGradientProbe(model, shared_params={"dec2.weight": 3}, criteria=model.criteria)
        with self.assertRaises(TypeError):
            DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES), criteria=123)
        with self.assertRaises(ValueError):
            DualHeadGradientProbe(model, shared_params=list(_SHARED_NAMES), loss_weight=-0.1)

    def test_deep_epochs_and_isolated_forward_exception_restores(self):
        self.assertEqual(DEEP_EPOCHS, (5, 15, 30, 50))
        self.assertEqual(DEEP_TRAINING_BATCHES, 2)
        for epoch in (5, 15, 30, 50):
            self.assertTrue(deep_check_due(epoch))
        for epoch in (0, 1, 4, 6, 14, 16, 29, 31, 49, 51, 100):
            self.assertFalse(deep_check_due(epoch))
        model = _DualTinyNet()
        model.train()
        model.point_head.eval()  # 混合子模块训练态也必须逐一恢复；BN 保持训练态以验证 buffer 恢复
        torch.manual_seed(321)
        inputs = torch.randn(8, 6)
        target = torch.randint(0, 4, (8,))
        sentinel = torch.full_like(model.dec2.bias, 0.75)
        model.dec2.bias.grad = sentinel
        buffers_before = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}
        flags_before = {module: module.training for module in model.modules()}
        saved_torch = torch.get_rng_state().clone()
        saved_numpy = np.random.get_state()
        saved_random = random.getstate()
        with self.assertRaises(ValueError):
            with isolated_forward(model) as info:
                _ = model(inputs, target)
                _ = np.random.rand()
                _ = random.random()
                _ = torch.rand(4)
                # 诊断内部确实进入了梯度模式且 BN 已更新
                self.assertTrue(torch.is_grad_enabled())
                self.assertFalse(torch.equal(model.bn.running_mean, buffers_before["bn.running_mean"]))
                raise ValueError("boom")
        self.assertTrue(info["restored"])
        self.assertTrue(info["grad_refs_preserved"])
        for name, buffer in model.named_buffers():
            self.assertTrue(torch.equal(buffer.detach(), buffers_before[name]), name)
        for module, flag in flags_before.items():
            self.assertEqual(module.training, flag)
        self.assertTrue(model.training)
        self.assertTrue(model.bn.training)
        self.assertFalse(model.point_head.training)
        self.assertIs(model.dec2.bias.grad, sentinel)
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_torch))
        self.assertTrue(_numpy_state_equal(np.random.get_state(), saved_numpy))
        self.assertEqual(random.getstate(), saved_random)
        # 正常退出时同样恢复；isolate=False 的探针不做隔离（记录 isolation=None）
        with isolated_forward(model) as info2:
            _ = model(inputs, target)
        self.assertTrue(info2["restored"])
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_torch))


# ====================================================================== 10+50 短步基准 & 监控开关一致性
def _tiny_benchmark_step(*, skip_every=0, log_bytes=0, seed=0):
    """微小 CPU 线性模型的一次训练尝试；按需模拟 AMP 跳步与日志字节。"""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    inputs = torch.randn(16, 6)
    target = torch.randint(0, 3, (16,))
    state = {"attempt": 0}

    def step(logging):
        state["attempt"] += 1
        if skip_every and state["attempt"] % skip_every == 0:
            # 模拟 AMP 溢出跳步：不更新参数
            return {"successful": False, "samples": 16, "data_wait_s": 0.0001,
                    "log_bytes": min(log_bytes, 8) if logging else 0}
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), target)
        loss.backward()
        optimizer.step()
        return {"successful": True, "samples": 16, "data_wait_s": 0.0002,
                "log_bytes": log_bytes if logging else 0}

    return model, optimizer, step, state


class BenchmarkTests(unittest.TestCase):
    def test_default_10_warmup_50_timed_successful_updates_cpu(self):
        model, optimizer, step, state = _tiny_benchmark_step(skip_every=7)
        report = run_update_benchmark(step, device="cpu", logging=False)
        # 10 预热 + 50 计时，均按成功更新计数；AMP 跳步不占名额
        self.assertEqual(report["config"], {"warmup_updates": 10, "timed_updates": 50,
                                            "first_updates": 5, "max_attempts": 1300})
        self.assertEqual(report["device"], "cpu")
        self.assertIs(report["logging"], False)
        self.assertEqual(report["evidence_scope"], "cpu_self_test_no_gpu_claim")
        first, warmup, timed = report["first_updates"], report["warmup"], report["timed"]
        self.assertEqual((first["updates"], first["attempts"], first["skipped"]), (5, 5, 0))
        self.assertEqual(warmup["updates"], 10)
        self.assertEqual((warmup["attempts"], warmup["skipped"]), (11, 1))   # 第 7 次尝试跳步
        self.assertEqual(timed["updates"], 50)
        self.assertEqual(timed["attempts"] - timed["updates"], timed["skipped"])
        self.assertGreaterEqual(timed["skipped"], 7)
        self.assertEqual(timed["attempts"], 58)  # 50 成功 + 窗口内 8 次跳步（14,21,…,63）
        self.assertEqual(timed["skipped"], 8)
        self.assertEqual(report["attempts_total"], warmup["attempts"] + timed["attempts"])
        self.assertEqual(state["attempt"], report["attempts_total"])
        self.assertEqual(report["skipped_total"], warmup["skipped"] + timed["skipped"])
        self.assertEqual(timed["samples"], 16 * timed["attempts"])
        self.assertEqual(warmup["samples"], 16 * warmup["attempts"])
        self.assertEqual(first["samples"], 16 * 5)
        # 墙钟/数据等待/吞吐：纯 CPU 自测，GPU 字段必须为 null
        for phase in (first, warmup, timed):
            self.assertGreater(phase["wall_s"], 0.0)
            self.assertGreaterEqual(phase["data_wait_s"], 0.0)
            self.assertIsNotNone(phase["updates_per_s"])
            self.assertGreater(phase["updates_per_s"], 0.0)
            self.assertGreater(phase["frames_per_s"], 0.0)
            self.assertEqual(phase["log_bytes"], 0)
            self.assertIsNone(phase["gpu_time_ms"])
            self.assertIsNone(phase["peak_allocated_bytes"])
            self.assertIsNone(phase["peak_reserved_bytes"])
            self.assertAlmostEqual(phase["data_wait_fraction"], phase["data_wait_s"] / phase["wall_s"],
                                   places=12)
        self.assertAlmostEqual(first["updates_per_s"], 5 / first["wall_s"], places=9)
        self.assertAlmostEqual(timed["frames_per_s"], timed["samples"] / timed["wall_s"], places=9)
        self.assertAlmostEqual(warmup["wall_s"], first["wall_s"] + (warmup["wall_s"] - first["wall_s"]),
                               places=12)
        self.assertGreater(warmup["wall_s"], 0.0)
        self.assertGreater(timed["wall_s"], 0.0)
        self.assertIsNone(warmup["gpu_time_ms"])
        # 报告可严格 JSON 落盘
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.json"
            report2 = UpdateBenchmark().run(step, device="cpu", report_path=path, logging=False)
            parsed = assert_no_nan_tokens(self, path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["timed"]["updates"], 50)
            self.assertIsNone(parsed["timed"]["gpu_time_ms"])
            self.assertEqual(report2["timed"]["updates"], 50)

    def test_logging_on_bytes_and_input_fingerprints(self):
        _, _, step, _ = _tiny_benchmark_step(log_bytes=128)
        report = run_update_benchmark(step, logging=True, device="cpu")
        self.assertIs(report["logging"], True)
        timed, warmup, first = report["timed"], report["warmup"], report["first_updates"]
        self.assertEqual(timed["log_bytes"], 128 * timed["attempts"])
        self.assertEqual(warmup["log_bytes"], 128 * warmup["attempts"])
        self.assertEqual(first["log_bytes"], 128 * first["attempts"])
        self.assertEqual(report["attempts_total"], warmup["attempts"] + timed["attempts"])
        self.assertEqual(timed["log_bytes"], 128 * 50)
        self.assertEqual(warmup["log_bytes"], 128 * 10)
        # 输入指纹：同输入稳定、键序无关；改一个值即变化
        batch = {"a": torch.arange(6, dtype=torch.float32), "b": torch.tensor([1, 2, 3]),
                 "meta": "clean"}
        fingerprint = fingerprint_batch(batch)
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(fingerprint, fingerprint_batch({"meta": "clean", "b": batch["b"], "a": batch["a"]}))
        self.assertNotEqual(fingerprint, fingerprint_batch({**batch, "a": batch["a"] + 1}))
        self.assertNotEqual(fingerprint, fingerprint_batch({**batch, "meta": "only_front"}))
        self.assertNotEqual(fingerprint, fingerprint_batch({**batch, "b": batch["b"].int()}))
        self.assertEqual(fingerprint_batch(np.arange(3)), fingerprint_batch(torch.arange(3)))
        with self.assertRaises(TypeError):
            fingerprint_batch([1, 2, 3])

    def test_max_attempts_and_outcome_validation(self):
        calls = {"n": 0}

        def always_skip(logging):
            calls["n"] += 1
            return {"successful": False}

        with self.assertRaises(RuntimeError) as error:
            run_update_benchmark(always_skip, warmup_updates=1, timed_updates=1, first_updates=0,
                                 max_attempts=5, device="cpu")
        self.assertIn("max_attempts=5", str(error.exception))
        self.assertEqual(calls["n"], 5)
        # 非法 step 返回
        with self.assertRaises(ValueError):
            run_update_benchmark(lambda logging: {"samples": 1}, warmup_updates=0, timed_updates=1)
        with self.assertRaises(ValueError):
            run_update_benchmark(lambda logging: {"successful": True, "samples": -1},
                                 warmup_updates=0, timed_updates=1)
        with self.assertRaises(ValueError):
            run_update_benchmark(lambda logging: {"successful": True, "data_wait_s": float("nan")},
                                 warmup_updates=0, timed_updates=1)
        with self.assertRaises(ValueError):
            run_update_benchmark(lambda logging: {"successful": True, "log_bytes": 1.5},
                                 warmup_updates=0, timed_updates=1)
        with self.assertRaises(TypeError):
            run_update_benchmark(lambda logging: {"successful": 1}, warmup_updates=0, timed_updates=1)
        with self.assertRaises(TypeError):
            run_update_benchmark(None)
        with self.assertRaises(TypeError):
            run_update_benchmark(lambda logging: {"successful": True}, logging=1)
        # 自定义小窗口、无预热、无 first：合法且字段为 null / 0
        small = UpdateBenchmark(warmup_updates=0, timed_updates=3, first_updates=5, max_attempts=10)
        report = small.run(lambda logging: {"successful": True, "samples": 2}, device="cpu")
        self.assertIsNone(report["first_updates"])
        self.assertEqual(report["warmup"]["updates"], 0)
        self.assertEqual(report["warmup"]["attempts"], 0)
        self.assertIsNone(report["warmup"]["updates_per_s"])
        self.assertEqual(report["timed"]["updates"], 3)
        self.assertAlmostEqual(report["timed"]["updates_per_s"], 3 / report["timed"]["wall_s"], places=9)
        self.assertAlmostEqual(report["timed"]["frames_per_s"], 6 / report["timed"]["wall_s"], places=9)
        # 参数校验
        with self.assertRaises(ValueError):
            UpdateBenchmark(timed_updates=0)
        with self.assertRaises(ValueError):
            UpdateBenchmark(warmup_updates=-1)
        with self.assertRaises(ValueError):
            UpdateBenchmark(max_attempts=10)
        with self.assertRaises(TypeError):
            UpdateBenchmark(warmup_updates=True)
        self.assertIs(Benchmark, UpdateBenchmark)
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                run_update_benchmark(lambda logging: {"successful": True}, warmup_updates=0,
                                     timed_updates=1, device="cuda")

    def test_logging_consistency_with_device_accumulator_and_gradient_probe(self):
        """同一随机种子/输入：开/关新增监控，参数更新、损失、输入指纹与后续 RNG 完全一致。"""

        def run_once(logging):
            torch.manual_seed(20261220)
            np.random.seed(7)
            random.seed(7)
            model = _ProbeNet()
            model.train()
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)
            inputs = torch.randn(8, 4)
            target = torch.randint(0, 3, (8,))
            accumulator = DeviceAccumulator(progress_every=None) if logging else None
            probe = (GradientProbe(model, watched={"backbone.weight": model.backbone.weight,
                                                   "lab_correction.delta.weight":
                                                       model.lab_correction.delta.weight})
                     if logging else None)
            losses, fingerprints = [], []
            for index in range(3):
                fingerprints.append(fingerprint_batch({"inputs": inputs, "target": target}))
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = F.cross_entropy(logits, target)
                loss.backward()
                if logging:
                    probe.capture_pre_unscale()
                    probe.capture_unscaled()
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    lr_now = [group["lr"] for group in optimizer.param_groups]
                    probe.capture_clipped(total_norm, lr=lr_now)
                optimizer.step()
                if logging:
                    probe.finish_attempt(successful=True, attempt=index + 1, update=index + 1,
                                         optimizer=optimizer, lr=lr_now, epoch=0, batch=index,
                                         valid_inputs={"image_points": 8}, has_image_support=True,
                                         loss=loss.detach())
                    accumulator.add({"loss": loss.detach(),
                                     "lab_fused_loss": loss.detach() * 0.5,
                                     "lab_gate_mean": torch.tensor(0.5)},
                                    successful=True, samples=8, data_wait_s=0.001)
                losses.append(float(loss.detach()))
            params = {name: parameter.detach().clone()
                      for name, parameter in model.named_parameters()}
            # 后续随机流也不得被监控改变
            params["rng_torch"] = torch.rand(3)
            params["rng_numpy"] = torch.from_numpy(np.random.rand(3))
            params["rng_random"] = torch.tensor([random.random()])
            if accumulator is not None:
                summary = accumulator.epoch_merge()
                self.assertEqual((summary["attempts"], summary["successful"]), (3, 3))
                self.assertEqual(probe.summary()["recorded_updates"], 3)
            return {"params": params, "losses": losses, "input_fingerprints": fingerprints}

        report = logging_consistency(run_once)
        self.assertTrue(report["consistent"], report)
        self.assertTrue(report["params_allclose"])
        self.assertTrue(report["params_bitwise_equal"])
        self.assertEqual(report["params_max_abs_diff"], 0.0)
        self.assertTrue(report["losses_allclose"])
        self.assertEqual(report["losses_max_abs_diff"], 0.0)
        self.assertTrue(report["input_fingerprints_equal"])
        self.assertEqual(report["losses_count"], 3)
        self.assertEqual(report["input_fingerprints_count"], 3)
        parsed = assert_no_nan_tokens(self, dumps_json(report))
        self.assertIs(parsed["consistent"], True)
        # 反例：若“监控打开”偷偷改了参数，一致性检查必须报告不一致
        reference = run_once(False)

        def tainted(logging):
            outcome = run_once(False)
            if logging:
                outcome["params"]["backbone.weight"] = (
                    outcome["params"]["backbone.weight"] + 1e-3)
            return outcome

        bad = logging_consistency(tainted)
        self.assertFalse(bad["consistent"])
        self.assertFalse(bad["params_allclose"])
        self.assertFalse(bad["params_bitwise_equal"])
        self.assertAlmostEqual(bad["params_max_abs_diff"], 1e-3, places=6)
        self.assertEqual(len(reference["losses"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
