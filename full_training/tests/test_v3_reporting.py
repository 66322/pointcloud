"""V3 报表链自检：同点配对、残余交叉与 U、决策规则 T10、六表/场景矩阵/原子写/CLI。

运行（cwd = ``full_training``）::

    python -B -m unittest discover -s tests -p test_v3_reporting.py -v

全部为 CPU、合成小样例；不训练、不连服务器、不读写真实数据或权重。
验收对照《03_代码改动与验收》T09、T10 及《02_采集与评测协议》§3--§5。
"""
from __future__ import annotations

import contextlib
import copy
import csv
import dataclasses
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments.v3 import decision, pairing, reports, route

SEED1 = 24549500
SEED2 = 24549501
U = 625
CLASS_NAMES = pairing.CLASS_NAMES
PROTECTED = ("truck", "bicycle", "traffic_cone", "sidewalk", "pedestrian",
             "motorcycle", "construction_vehicle")
TOKENS = tuple(f"scene-{i:04d}" for i in range(1, 151))
SCENE_FRAMES = tuple([41] * 19 + [40] * 131)
assert sum(SCENE_FRAMES) == 6019
NONFINITE_PATTERN = re.compile(r"(?i)(?<![a-z])(nan|inf|infinity|-inf)(?![a-z])")


# ================================================================ 合成工具
def template_matrix(k=0, *, a=375, u=U, drop=0, truck=True):
    """16x16 整数合成场景矩阵。

    ref(k=0)：class0 tp=a、union=u；class1 无真值；class2..15 对角=u（IoU=1）。
    k 个 class0 错分（truth0→pred1）被修正 → mIoU 增量 = 6.25*k/u；u=625 时每 k 增加 0.01 pp。
    drop>0：truck(索引9) 对角减少 drop、错分去向 class1（class1 IoU 仍为 0，不牵连其他类），
    truck IoU 下降 100*drop/u。truck=False 时该场景无 truck 真值/预测（用于低支持反例）。
    """
    matrix = np.zeros((16, 16), dtype=np.int64)
    matrix[0, 0] = a + k
    matrix[0, 1] = u - a - k
    for index in range(2, 16):
        matrix[index, index] = u
    if truck:
        matrix[9, 9] = u - drop
        matrix[9, 1] += drop
    else:
        matrix[9, 9] = 0
        matrix[9, 1] = 0
    return matrix


def const_matrices(k=0, *, a=375, drop=0, truck_scenes=None):
    """返回 scene_index -> matrix 的函数；truck_scenes=N 时仅前 N 个场景含 truck 真值。"""
    def build(index):
        truck = truck_scenes is None or index < truck_scenes
        return template_matrix(k, a=a, drop=drop, truck=truck)
    return build


def eval_record(run, role, condition, matrices, *, seed=SEED1, tta=1, head="final",
                tokens=TOKENS, scene_frames=SCENE_FRAMES, model=None, epoch=None,
                regions=None, extra=None, slot=None, protocol=None):
    """用内嵌 scene_confusion（token->256 整数）构造评测回执并走 ingest_eval_summary。"""
    matrices = [np.asarray(matrix, dtype=np.int64) for matrix in matrices]
    assert len(matrices) == len(tokens)
    total = np.zeros((16, 16), dtype=np.int64)
    mapping = {}
    for token, matrix in zip(tokens, matrices):
        total += matrix
        mapping[token] = matrix.reshape(-1).tolist()
    if epoch is None:
        epoch = 50 if role == "last" else 34
    if model is None:
        model = "D0" if "D0" in run or "d0" in run.lower() else "F05a"
    summary = {
        "run_id": run, "slot": slot or run.split("_")[0], "model": model,
        "treatment": "test_treatment", "train_view": "six", "seed": int(seed),
        "protocol_hash": "ph_v3_reporting_test", "role": role, "epoch": epoch,
        "condition": condition, "tta": tta, "head": head,
        "frames": int(sum(scene_frames)), "scenes": list(tokens),
        "scene_frames": list(scene_frames), "scene_confusion": mapping,
        "overall": {"miou_pct": float(pairing.miou_pct(total))},
        "timing": {"mean_ms": 12.5}, "peak_gpu_mb": 1024.0,
        "weight_hash": "wh_" + run,
    }
    if extra:
        summary.update(extra)
    return reports.ingest_eval_summary(summary, regions=regions, protocol=protocol)


def make_bundle(run, last_fn, best_fn, *, extra=None, seed=SEED1, model=None,
                tokens=TOKENS, scene_frames=SCENE_FRAMES):
    """构建评测束 {(role,condition): EvalRecord}；extra 为 {(role,cond): fn}。"""
    bundle = {}
    for role, fn in (("last", last_fn), ("best", best_fn)):
        matrices = [fn(index) for index in range(len(tokens))]
        bundle[(role, "clean")] = eval_record(
            run, role, "clean", matrices, seed=seed, model=model, tokens=tokens,
            scene_frames=scene_frames)
    for (role, condition), fn in (extra or {}).items():
        matrices = [fn(index) for index in range(len(tokens))]
        bundle[(role, condition)] = eval_record(
            run, role, condition, matrices, seed=seed, model=model, tokens=tokens,
            scene_frames=scene_frames)
    return bundle


_D0_CACHE = {}


def d0_bundle(seed=SEED1, conditions=("clean", "only_front", "none")):
    key = (int(seed), tuple(conditions))
    if key not in _D0_CACHE:
        extra = {}
        for condition in conditions:
            if condition != "clean":
                extra[("last", condition)] = const_matrices(0)
                extra[("best", condition)] = const_matrices(0)
        _D0_CACHE[key] = make_bundle("E01_D0-V3", const_matrices(0), const_matrices(0),
                                     extra=extra, seed=seed, model="D0-V3")
    return dict(_D0_CACHE[key])


def frame_payload(truth, prediction, *, raw6=None, condition=None, scene="scene-0001",
                  frame="lidar-0001", indices=None, data_version="v1.0-trainval"):
    n = len(truth)
    payload = {
        "data_version": data_version, "scene_token": scene,
        "lidar_frame_token": frame,
        "original_index": (np.arange(n, dtype=np.int64) if indices is None
                           else np.asarray(indices, dtype=np.int64)),
        "labels": np.asarray(truth, dtype=np.int64),
        "prediction": np.asarray(prediction, dtype=np.int64),
    }
    if raw6 is not None:
        payload["raw6"] = np.asarray(raw6, dtype=bool)
    if condition is not None:
        payload["condition"] = condition
    return payload


# ================================================================ T09 同点配对
class PairingTests(unittest.TestCase):
    def setUp(self):
        # T09 固定样例：cc=70, wc=15, cw=5, ww=10
        self.truth = [0] * 70 + [1] * 15 + [2] * 5 + [3] * 10
        self.ref_pred = [0] * 70 + [2] * 15 + [2] * 5 + [0] * 10   # 真值1错→2；真值3错→0
        self.cand_pred = [0] * 70 + [1] * 15 + [3] * 5 + [1] * 10  # 真值2对→3；真值3错→1

    def test_t09_two_way_counts_rates_and_matrix_crosscheck(self):
        ref = frame_payload(self.truth, self.ref_pred)
        cand = frame_payload(self.truth, self.cand_pred)
        result = pairing.pair_frame_predictions(ref, cand)
        counts = result["counts"]
        self.assertEqual((counts["cc"], counts["wc"], counts["cw"], counts["ww"]),
                         (70, 15, 5, 10))
        self.assertEqual(counts["valid"], 100)
        self.assertEqual(counts["net"], 10)
        self.assertEqual(counts["reference_correct"], 75)
        self.assertEqual(counts["candidate_correct"], 85)
        self.assertAlmostEqual(counts["rescue_rate"], 0.60, places=15)
        self.assertAlmostEqual(counts["harm_rate"], 5 / 75, places=15)
        self.assertEqual(counts["valid"], sum(counts[name] for name in ("cc", "wc", "cw", "ww")))
        self.assertEqual(counts["net"], counts["wc"] - counts["cw"])
        self.assertEqual(result["n_raw"], 100)
        self.assertEqual(result["n_valid"], 100)
        self.assertEqual(result["n_ignored"], 0)
        self.assertEqual(result["partitions"]["all"]["counts"], counts)
        self.assertEqual(result["overlap"], None)
        # 逐类四格之和 = 总体四格；逐类净数 = 该类 wc-cw
        rows = result["partitions"]["all"]["by_class"]
        self.assertEqual(len(rows), 16)
        for cell in ("cc", "wc", "cw", "ww", "valid", "net"):
            self.assertEqual(sum(row[cell] for row in rows), counts[cell])
        truth1 = rows[1]
        self.assertEqual((truth1["cc"], truth1["wc"], truth1["cw"], truth1["ww"]), (0, 15, 0, 0))
        self.assertAlmostEqual(truth1["rescue_rate"], 1.0)
        self.assertIsNone(truth1["harm_rate"])
        truth2 = rows[2]
        self.assertEqual((truth2["cc"], truth2["wc"], truth2["cw"], truth2["ww"]), (0, 0, 5, 0))
        self.assertAlmostEqual(truth2["harm_rate"], 1.0)
        self.assertIsNone(truth2["rescue_rate"])
        truth3 = rows[3]
        self.assertEqual((truth3["cc"], truth3["wc"], truth3["cw"], truth3["ww"]), (0, 0, 0, 10))
        self.assertEqual(truth3["net"], 0)
        # ww 子集：两边都错但错类不同（真值3：参照0、候选1）已计入样例键。
        ww_examples = [item for item in result["examples"] if item["transition"] == "ww"]
        self.assertTrue(ww_examples)
        self.assertTrue(all(item["truth"] == 3 and item["reference_prediction"] == 0
                            and item["candidate_prediction"] == 1 for item in ww_examples))
        # 与真实逐点预测导出的两张矩阵核对：四格和=有效点、净数=两迹差
        ref_matrix = pairing.matrix_from_predictions(self.ref_pred, self.truth)
        cand_matrix = pairing.matrix_from_predictions(self.cand_pred, self.truth)
        self.assertEqual(int(np.trace(ref_matrix)), 75)
        self.assertEqual(int(np.trace(cand_matrix)), 85)
        checked = pairing.verify_pair_against_matrices(result, ref_matrix, cand_matrix)
        self.assertTrue(checked["ok"] and checked["exact_matrix_match"])
        self.assertEqual(checked["four_cell_sum"], 100)
        self.assertEqual(checked["trace_difference"], 10)
        self.assertEqual(checked["net"], 10)
        # JSON 可序列化；只含整数/计数/少量样例键
        text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertIn('"cc": 70', text)
        self.assertEqual(len(result["examples"]), min(8, 15) + min(8, 5) + min(8, 10))

    def test_t09_zero_denominators_are_null_not_zero(self):
        # 全对：wc=ww=0 → 救回率 null；误伤率 0/(cc) = 0
        ref = frame_payload([0, 1, 2], [0, 1, 2])
        cand = frame_payload([0, 1, 2], [0, 1, 2])
        counts = pairing.pair_frame_predictions(ref, cand)["counts"]
        self.assertEqual((counts["cc"], counts["wc"], counts["cw"], counts["ww"]), (3, 0, 0, 0))
        self.assertIsNone(counts["rescue_rate"])
        self.assertEqual(counts["harm_rate"], 0.0)
        # 全错且未被救回：救回率分母 wc+ww=2>0 → 0.0；误伤分母 cc+cw=0 → null
        ref = frame_payload([0, 1], [1, 0])
        cand = frame_payload([0, 1], [1, 0])
        counts = pairing.pair_frame_predictions(ref, cand)["counts"]
        self.assertEqual((counts["cc"], counts["wc"], counts["cw"], counts["ww"]), (0, 0, 0, 2))
        self.assertEqual(counts["rescue_rate"], 0.0)
        self.assertIsNone(counts["harm_rate"])
        # 全部误伤且无人可救：救回分母 0 → null；误伤率 cw/(cc+cw)=1
        ref = frame_payload([0, 1], [0, 1])
        cand = frame_payload([0, 1], [1, 0])
        counts = pairing.pair_frame_predictions(ref, cand)["counts"]
        self.assertEqual((counts["cc"], counts["wc"], counts["cw"], counts["ww"]), (0, 0, 2, 0))
        self.assertIsNone(counts["rescue_rate"])
        self.assertEqual(counts["harm_rate"], 1.0)
        # 忽略标签 -1/255 不计分；没有有效点时四格全 0、比率为 null、n_raw 仍记录
        ref = frame_payload([-1, 255, -1], [5, 6, 7])
        cand = frame_payload([-1, 255, -1], [1, 2, 3])
        result = pairing.pair_frame_predictions(ref, cand)
        counts = result["counts"]
        self.assertEqual((counts["cc"], counts["wc"], counts["cw"], counts["ww"], counts["valid"]),
                         (0, 0, 0, 0, 0))
        self.assertIsNone(counts["rescue_rate"])
        self.assertIsNone(counts["harm_rate"])
        self.assertEqual(result["n_raw"], 3)
        self.assertEqual(result["n_valid"], 0)
        self.assertEqual(result["n_ignored"], 3)

    def test_t09_fixed_regions_and_overlap_not_fourth_region(self):
        # 10 点：front rows0-4 + row5(重叠); other=any&~front → rows6-8; outside row9。
        truth = [0, 0, 0, 1, 1, 2, 3, 3, 0, 1]
        ref_pred = [0, 0, 0, 2, 2, 2, 0, 0, 0, 2]
        cand_pred = [0, 0, 0, 1, 1, 3, 1, 1, 0, 1]
        # 四格：cc rows0,1,2,8 =4? 逐点核对：row0-2 cc; row3-4 wc; row5 cw; row6-7 ww; row8 cc; row9 wc
        raw6 = np.zeros((10, 6), dtype=bool)
        raw6[0:5, 0] = True
        raw6[5, 0] = True
        raw6[5, 1] = True       # 重叠：front+other
        raw6[6:8, 1] = True
        raw6[8, 2] = True
        # row9 全关 = outside
        ref = frame_payload(truth, ref_pred, raw6=raw6)
        cand = frame_payload(truth, cand_pred, raw6=raw6.copy())
        result = pairing.pair_frame_predictions(ref, cand)
        self.assertEqual(set(result["partitions"]), {"all", "front", "other", "outside"})
        all_counts = result["counts"]
        self.assertEqual((all_counts["cc"], all_counts["wc"], all_counts["cw"], all_counts["ww"],
                          all_counts["valid"], all_counts["net"]), (4, 3, 1, 2, 10, 2))
        front = result["partitions"]["front"]["counts"]
        other = result["partitions"]["other"]["counts"]
        outside = result["partitions"]["outside"]["counts"]
        self.assertEqual((front["cc"], front["wc"], front["cw"], front["ww"], front["valid"]),
                         (3, 2, 1, 0, 6))
        # row5 虽重叠但含前视 → 归 front；other 只有 rows6-8（ww,ww,cc）
        self.assertEqual((other["cc"], other["wc"], other["cw"], other["ww"], other["valid"]),
                         (1, 0, 0, 2, 3))
        # row9（无图）：truth1 参照错→2、候选对→1 → wc
        self.assertEqual((outside["cc"], outside["wc"], outside["cw"], outside["ww"], outside["valid"]),
                         (0, 1, 0, 0, 1))
        # 三互斥区四格逐项相加 = 全场；重叠另记、绝不当第四区
        for cell in ("cc", "wc", "cw", "ww", "valid", "net"):
            self.assertEqual(front[cell] + other[cell] + outside[cell], all_counts[cell])
        self.assertNotIn("overlap", result["partitions"])
        overlap = result["overlap"]
        self.assertFalse(overlap["exclusive"])
        self.assertEqual((overlap["counts"]["cc"], overlap["counts"]["wc"],
                          overlap["counts"]["cw"], overlap["counts"]["ww"],
                          overlap["counts"]["valid"]), (0, 0, 1, 0, 1))
        self.assertLessEqual(overlap["counts"]["valid"], all_counts["valid"])
        self.assertTrue(result["checks"]["regions_sum_to_all"])
        self.assertTrue(result["checks"]["overlap_subset_of_union"])
        # 逐区逐类四格之和 = 该区四格
        for name in ("all", "front", "other", "outside"):
            for cell in ("cc", "wc", "cw", "ww"):
                self.assertEqual(sum(row[cell] for row in result["partitions"][name]["by_class"]),
                                 result["partitions"][name]["counts"][cell])

    def test_confusion_matrices_cannot_determine_four_cells(self):
        # 相同两张混淆矩阵、不同逐点对应 → 四格不同；证明不能由矩阵反推。
        ref_pred = [0, 0, 1, 1]
        truth = [0, 0, 0, 0]
        cand_a = [0, 1, 0, 1]
        cand_b = [1, 1, 0, 0]
        ref_matrix = pairing.matrix_from_predictions(ref_pred, truth)
        matrix_a = pairing.matrix_from_predictions(cand_a, truth)
        matrix_b = pairing.matrix_from_predictions(cand_b, truth)
        self.assertTrue(np.array_equal(matrix_a, matrix_b))
        self.assertTrue(np.array_equal(ref_matrix, matrix_a))  # 两张矩阵甚至完全相同
        result_a = pairing.pair_frame_predictions(
            frame_payload(truth, ref_pred), frame_payload(truth, cand_a))
        result_b = pairing.pair_frame_predictions(
            frame_payload(truth, ref_pred), frame_payload(truth, cand_b))
        ca, cb = result_a["counts"], result_b["counts"]
        self.assertEqual((ca["cc"], ca["wc"], ca["cw"], ca["ww"]), (1, 1, 1, 1))
        self.assertEqual((cb["cc"], cb["wc"], cb["cw"], cb["ww"]), (0, 2, 2, 0))
        self.assertAlmostEqual(ca["rescue_rate"], 0.5)
        self.assertAlmostEqual(cb["rescue_rate"], 1.0)
        # 只给矩阵没有逐点预测/原点/标签 → 直接失败；不提供反推接口
        matrix_only = {"matrix": ref_matrix.tolist(), "role": "last"}
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(matrix_only, matrix_only)
        accumulator = pairing.PairAccumulator()
        with self.assertRaises(pairing.PairingError):
            accumulator.add_frame(matrix_only, matrix_only)
        self.assertFalse(hasattr(pairing, "transitions_from_confusions"))
        self.assertFalse(hasattr(pairing, "four_cells_from_matrices"))

    def test_mismatch_failures_are_hard_errors(self):
        ref = frame_payload(self.truth, self.ref_pred)
        cand = frame_payload(self.truth, self.cand_pred)

        def mutate(payload, **changes):
            new = copy.deepcopy(payload)
            new.update(changes)
            return new

        cases = {}
        cases["original_index_reordered"] = (
            mutate(cand, original_index=np.arange(100, dtype=np.int64)[::-1].copy()), "行序")
        cases["original_index_shifted"] = (
            mutate(cand, original_index=np.arange(1, 101, dtype=np.int64)), "行号")
        cases["missing_point"] = (
            mutate(cand, labels=cand["labels"][:-1], prediction=cand["prediction"][:-1],
                   original_index=cand["original_index"][:-1]), "行号")
        labels = cand["labels"].copy()
        labels[5] = 1
        cases["label_differ"] = (mutate(cand, labels=labels), "标签")
        labels = cand["labels"].copy()
        labels[5] = 16
        cases["invalid_label_value"] = (mutate(cand, labels=labels), "合法范围")
        labels = cand["labels"].copy()
        labels[5] = -2
        cases["invalid_label_negative"] = (mutate(cand, labels=labels), "合法范围")
        prediction = cand["prediction"].copy()
        prediction[0] = 16
        cases["prediction_out_of_range"] = (mutate(cand, prediction=prediction), "0..15")
        prediction = cand["prediction"].copy()
        prediction[0] = -1
        cases["prediction_negative_on_valid"] = (mutate(cand, prediction=prediction), "0..15")
        prediction = cand["prediction"].astype(np.float64)
        cases["prediction_float"] = (mutate(cand, prediction=prediction), "整数")
        cases["scene_token_differ"] = (mutate(cand, scene_token="scene-9999"), "帧身份")
        cases["frame_token_differ"] = (mutate(cand, lidar_frame_token="lidar-9999"), "帧身份")
        cases["data_version_differ"] = (mutate(cand, data_version="v2"), "帧身份")
        cases["missing_origin"] = (
            {key: value for key, value in cand.items()
             if key not in ("data_version", "scene_token", "lidar_frame_token", "original_index")},
            "原点身份")
        for name, (mutated, needle) in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(pairing.PairingError) as caught:
                    pairing.pair_frame_predictions(ref, mutated)
                self.assertIn(needle, str(caught.exception))
        # 重复行号
        indices = np.arange(100, dtype=np.int64)
        indices[1] = 0
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(
                ref, mutate(cand, original_index=indices))
        # 固定分区 / 摘要 / 条件
        raw6 = np.zeros((100, 6), dtype=bool)
        raw6[:, 0] = True
        ref_raw = mutate(ref, raw6=raw6)
        cand_raw = mutate(cand, raw6=raw6.copy())
        self.assertEqual(pairing.pair_frame_predictions(ref_raw, cand_raw)["counts"]["net"], 10)
        cand_bad = raw6.copy()
        cand_bad[3, 1] = True
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_raw, mutate(cand, raw6=cand_bad))
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_raw, cand)  # 只有一边 raw6
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(mutate(ref, partition_digest="d1"),
                                           mutate(cand, partition_digest="d2"))
        # 条件不同必须显式声明；声明必须与实际一致；raw6 仍逐点一致
        ref_clean = mutate(ref_raw, condition="clean")
        cand_front = mutate(cand_raw, condition="only_front")
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_clean, cand_front)
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_clean, cand_front,
                                           declared_condition_change=("none", "only_front"))
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_clean, cand_front,
                                           declared_condition_change=("clean",))
        paired = pairing.pair_frame_predictions(
            ref_clean, cand_front, declared_condition_change=("clean", "only_front"))
        self.assertEqual(paired["declared_condition_change"], ["clean", "only_front"])
        self.assertEqual(paired["conditions"], {"reference": "clean", "candidate": "only_front"})
        self.assertEqual(paired["counts"]["net"], 10)
        # 压力配对中 raw6 仍须逐点一致
        cand_bad_cond = mutate(cand_raw, condition="only_front", raw6=cand_bad)
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_clean, cand_bad_cond,
                                           declared_condition_change=("clean", "only_front"))
        # 一边缺 condition、条件不同未声明
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(mutate(ref_raw, condition="clean"), cand_raw)
        # 条件变化声明但帧缺 condition
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frame_predictions(ref_raw, cand_raw,
                                           declared_condition_change=("clean", "only_front"))

    def test_pair_frames_order_duplicates_and_accumulator(self):
        truth_a = [0, 0, 1, 1, 2, 2]
        ref_a = [0, 1, 1, 0, 2, 0]
        cand_a = [0, 0, 2, 1, 2, 2]
        frames_ref = []
        frames_cand = []
        for index in range(3):
            scene = f"scene-{index:04d}"
            frame = f"lidar-{index}"
            frames_ref.append(frame_payload(truth_a, ref_a, scene=scene, frame=frame))
            frames_cand.append(frame_payload(truth_a, cand_a, scene=scene, frame=frame))
        result = pairing.pair_frames(frames_ref, frames_cand, max_examples=2)
        single = pairing.pair_frame_predictions(frames_ref[0], frames_cand[0], max_examples=2)
        for key in ("cc", "wc", "cw", "ww", "valid", "net"):
            self.assertEqual(result["counts"][key], 3 * single["counts"][key])
        self.assertEqual(result["n_frames"], 3)
        self.assertEqual(result["n_scenes"], 3)
        self.assertEqual(result["scene_order"], ["scene-0000", "scene-0001", "scene-0002"])
        self.assertEqual(len(result["scenes"]), 3)
        for scene in result["scenes"]:
            self.assertEqual(scene["n_frames"], 1)
            self.assertTrue(np.array_equal(scene["confusion_reference"],
                                           single["partitions"]["all"]["confusion_reference"]))
        # max_examples 是每个转移格的总上限（不是每帧上限）：wc 2、cw 2、ww 0
        self.assertEqual(len(result["examples"]), 4)
        self.assertEqual(sum(1 for item in result["examples"] if item["transition"] == "wc"), 2)
        self.assertEqual(sum(1 for item in result["examples"] if item["transition"] == "cw"), 2)
        self.assertEqual(sum(1 for item in result["examples"] if item["transition"] == "ww"), 0)
        for row, single_row in zip(result["partitions"]["all"]["by_class"],
                                   single["partitions"]["all"]["by_class"]):
            for cell in ("cc", "wc", "cw", "ww", "valid", "net"):
                self.assertEqual(row[cell], 3 * single_row[cell])
        # 流式累加器与整批一致
        accumulator = pairing.PairAccumulator(max_examples=2)
        for ref, cand in zip(frames_ref, frames_cand):
            accumulator.add_frame(ref, cand)
        streamed = accumulator.result()
        self.assertEqual(streamed["counts"], result["counts"])
        self.assertEqual(streamed["partitions"]["all"]["by_class"],
                         result["partitions"]["all"]["by_class"])
        self.assertEqual(streamed["n_frames"], 3)
        # 重复加同一帧失败
        with self.assertRaises(pairing.PairingError):
            accumulator.add_frame(frames_ref[0], frames_cand[0])
        # 帧数/顺序/场景不齐即失败
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frames(frames_ref[:2], frames_cand)
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frames(frames_ref, frames_cand[::-1])
        with self.assertRaises(pairing.PairingError):
            pairing.pair_frames([], [])
        # 同一配对内条件不一致
        mixed_ref = [dict(frames_ref[0], condition="clean"), dict(frames_ref[1], condition="clean")]
        mixed_cand = [dict(frames_cand[0], condition="clean"), dict(frames_cand[1], condition="clean")]
        mixed = pairing.PairAccumulator()
        mixed.add_frame(mixed_ref[0], mixed_cand[0])
        with self.assertRaises(pairing.PairingError):
            mixed.add_frame(dict(mixed_ref[1], condition="only_front"),
                            dict(mixed_cand[1], condition="only_front"),
                            ) if False else mixed.add_frame(
                dict(mixed_ref[1], condition="clean"), dict(mixed_cand[1], condition="only_front"))
        # 空累计器不能出结果
        with self.assertRaises(pairing.PairingError):
            pairing.PairAccumulator().result()
        # 不返回逐点预测数组：所有值可 JSON 序列化且 examples 只有元数据键
        json.dumps(result, allow_nan=False)
        allowed_example_keys = {"transition", "data_version", "scene_token", "lidar_frame_token",
                                "original_index", "truth", "truth_name", "reference_prediction",
                                "candidate_prediction", "region", "overlap"}
        for example in result["examples"]:
            self.assertEqual(set(example), allowed_example_keys)
            self.assertIsInstance(example["original_index"], int)

    def test_matrix_validation_metrics_and_empty_union(self):
        with self.assertRaises(pairing.PairingError):
            pairing.as_count_matrix(np.zeros((16, 16), dtype=np.float64))
        with self.assertRaises(pairing.PairingError):
            pairing.as_count_matrix(np.zeros((16, 15), dtype=np.int64))
        with self.assertRaises(pairing.PairingError):
            pairing.as_count_matrix(-np.ones((16, 16), dtype=np.int64))
        with self.assertRaises(pairing.PairingError):
            pairing.as_count_matrix(np.zeros((16, 16), dtype=bool))
        zero = pairing.as_count_matrix(np.zeros((16, 16), dtype=np.int64))
        self.assertEqual(pairing.miou_fraction(zero), 0)
        self.assertEqual(pairing.miou_pct(zero), 0.0)
        zero_metrics = pairing.matrix_metrics(zero)
        self.assertEqual(zero_metrics["miou_pct"], 0.0)
        self.assertTrue(all(item["iou_pct"] is None for item in zero_metrics["per_class"]))
        self.assertIsNone(zero_metrics["oa_pct"])
        # 空并集按仓库口径记 0、不把无样本当满分；mIoU 固定 16 类均值
        only_class0 = np.zeros((16, 16), dtype=np.int64)
        only_class0[0, 0] = 10
        self.assertEqual(pairing.miou_fraction(only_class0), Fraction(100, 16))
        metrics = pairing.matrix_metrics(only_class0)
        self.assertAlmostEqual(metrics["miou_pct"], 6.25)
        self.assertEqual(metrics["per_class"][0]["iou_pct"], 100.0)
        self.assertIsNone(metrics["per_class"][1]["iou_pct"])
        self.assertEqual(metrics["macc_pct"], 6.25)
        self.assertEqual(metrics["oa_pct"], 100.0)
        # 每 k 个修正 = 0.01 pp（U=625 构造），验证精确增量
        base = template_matrix(0)
        self.assertEqual(pairing.miou_fraction(template_matrix(20)) - pairing.miou_fraction(base),
                         Fraction(1, 5))
        self.assertEqual(pairing.class_iou_delta_pp(base, template_matrix(20), 0),
                         Fraction(100) * (Fraction(395, 625) - Fraction(375, 625)))
        zero_matrix = np.zeros((16, 16), dtype=np.int64)
        self.assertIsNone(pairing.class_iou_delta_pp(zero_matrix, zero_matrix, 15))

    def test_verify_against_matrices_rejects_tamper(self):
        ref = frame_payload(self.truth, self.ref_pred)
        cand = frame_payload(self.truth, self.cand_pred)
        result = pairing.pair_frame_predictions(ref, cand)
        ref_matrix = pairing.matrix_from_predictions(self.ref_pred, self.truth)
        cand_matrix = pairing.matrix_from_predictions(self.cand_pred, self.truth)
        # 用另一批预测矩阵冒充：精确匹配失败
        wrong = pairing.matrix_from_predictions(self.ref_pred, self.truth)
        wrong[0, 0] += 1
        wrong[1, 1] += 1
        with self.assertRaises(pairing.PairingError):
            pairing.verify_pair_against_matrices(result, wrong, cand_matrix)
        # 篡改四格净数：与两迹差不再一致
        tampered = copy.deepcopy(result)
        tampered["partitions"]["all"]["counts"]["wc"] += 1
        tampered["partitions"]["all"]["counts"]["cw"] -= 1
        tampered["partitions"]["all"]["counts"]["net"] += 2
        with self.assertRaises(pairing.PairingError):
            pairing.verify_pair_against_matrices(tampered, ref_matrix, cand_matrix)
        # 两矩阵真值支持不同：报错
        other_cand = pairing.matrix_from_predictions(self.cand_pred[:-1], self.truth[:-1])
        with self.assertRaises(pairing.PairingError):
            pairing.verify_pair_against_matrices(result, ref_matrix, other_cand, require_exact=False)
        # 非配对结果不能核对
        with self.assertRaises(pairing.PairingError):
            pairing.verify_pair_against_matrices({"counts": {}}, ref_matrix, cand_matrix)


# ================================================================ 残余交叉、U 与触发线
class ResidualRouteTests(unittest.TestCase):
    def test_cross_known_hit_unknown_and_proxy(self):
        # 6 个错点 + 4 个正确点（正确点证据不应进入错点交叉）
        # 错点按 truth0→pred1；正确点 truth2→pred2。
        labels = np.array([0] * 6 + [2] * 4, dtype=np.int64)
        prediction = np.array([1] * 6 + [2] * 4, dtype=np.int64)
        known_masks = [15, 3, 11, 0, 15, 12]      # A B C D 位权 1,2,4,8
        hit_masks = [5, 2, 0, 0, 8, 12]           # 每点只进一个 (known,hit) 格；允许一位多点命中
        known = np.zeros((10, 4), dtype=bool)
        hit = np.zeros((10, 4), dtype=bool)
        for index in range(6):
            for bit in range(4):
                known[index, bit] = bool(known_masks[index] & (1 << bit))
                hit[index, bit] = bool(hit_masks[index] & (1 << bit))
        known[6:, :] = True  # 正确点即使证据全知也不进交叉/命中
        proxy = np.zeros(10, dtype=bool)
        proxy[0] = True  # D_none_proxy 单独切片：只命中错点 e0
        res = route.residuals_from_frames([dict(
            labels=labels, prediction=prediction, known_bits=known, hit_bits=hit,
            slices={"D_none_proxy": proxy}, scene_token="scene-0001")])
        self.assertEqual(res["n_errors"], 6)
        self.assertEqual(res["n_valid"], 10)
        cross = {(km, hm): int(res["cross"][km][hm]) for km in range(16) for hm in range(16)
                 if res["cross"][km][hm]}
        self.assertEqual(cross, {(15, 5): 1, (3, 2): 1, (11, 0): 1, (0, 0): 1,
                                 (15, 8): 1, (12, 12): 1})
        self.assertEqual(sum(cross.values()), 6)
        # known 掩码 [15,3,11,0,15,12]：A=e0,e1,e2,e4；B=e0,e1,e2,e4；C=e0,e4,e5；D=e0,e2,e4,e5
        self.assertEqual(res["known_counts"], {"A": 4, "B": 4, "C": 3, "D": 4})
        self.assertEqual(res["hit_counts"], {"A": 1, "B": 1, "C": 2, "D": 2})
        self.assertEqual(res["unknown_counts"], {"A": 2, "B": 2, "C": 3, "D": 2})
        for name in ("A", "B", "C", "D"):
            self.assertEqual(res["known_counts"][name] + res["unknown_counts"][name], 6)
            known_negative = res["known_counts"][name] - res["hit_counts"][name]
            self.assertGreaterEqual(known_negative, 0)
        # unknown 覆盖：e0,e4 全知；e1,e2,e3,e5 至少一位未知
        self.assertEqual(res["unknown_coverage"]["all_known"], 2)
        self.assertEqual(res["unknown_coverage"]["any_unknown"], 4)
        self.assertEqual(res["unknown_coverage"]["hit_any"], 4)
        # 未见命中且全知 → 确认未解释；未见命中但有未知位 → 可能未解释，不按负例填
        self.assertEqual(res["unexplained"]["confirmed_all_known_no_hit"], 0)
        self.assertEqual(res["unexplained"]["possible_no_hit_with_unknown"], 2)
        # 逐切片命中与 S：A/B/C/D 各自独立，不重计为同一格
        slices = res["slices"]
        self.assertEqual(slices["A"]["hit_errors"], 1)
        self.assertEqual(slices["B"]["hit_errors"], 1)
        self.assertEqual(slices["C"]["hit_errors"], 2)
        self.assertEqual(slices["D"]["hit_errors"], 2)
        self.assertEqual(slices["A"]["S"][0][1], 1)
        self.assertEqual(slices["B"]["S"][0][1], 1)
        self.assertEqual(slices["C"]["S"][0][1], 2)
        self.assertEqual(slices["D"]["S"][0][1], 2)
        self.assertEqual(slices["A"]["known_errors"], 4)
        self.assertEqual(slices["A"]["unknown_errors"], 2)
        # none 代理单独命名：D 的命中仍只有直接位，代理另计
        self.assertEqual(slices["D_none_proxy"]["hit_errors"], 1)
        self.assertEqual(slices["D_none_proxy"]["S"][0][1], 1)
        self.assertEqual(slices["D"]["mechanism_readings"]["none_proxy_errors"], 1)
        self.assertIn("单独命名", slices["D_none_proxy"]["abandon_reason"])
        self.assertFalse(slices["D_none_proxy"]["route_eligible"])
        # rows 覆盖交叉/unknown/unknown_coverage/slice；不含 NaN
        kinds = {row["row_kind"] for row in res["rows"]}
        self.assertEqual(kinds, {"cross", "unknown", "unknown_coverage", "slice"})
        cross_rows = [row for row in res["rows"] if row["row_kind"] == "cross"]
        self.assertEqual(len(cross_rows), 6)
        for row in res["rows"]:
            for value in row.values():
                if isinstance(value, float):
                    self.assertTrue(math.isfinite(value))
        json.dumps(res, ensure_ascii=False, allow_nan=False)
        # 行列 formula：cross 行合计 = errors
        self.assertEqual(sum(row["error_points"] for row in cross_rows), 6)
        # 未知位不按零填：同一像素但一位未知时，unknown 计数改变而命中/U 不凭空增加
        known2 = known.copy()
        known2[2, 0] = False  # e2 A 位由已知负例改为未知
        res2 = route.residuals_from_frames([dict(
            labels=labels, prediction=prediction, known_bits=known2, hit_bits=hit,
            scene_token="scene-0001")])
        self.assertEqual(res2["known_counts"]["A"], 3)
        self.assertEqual(res2["unknown_counts"]["A"], 3)
        self.assertEqual(res2["hit_counts"], res["hit_counts"])
        self.assertEqual(res2["slices"]["A"]["U_exact_pp"], res["slices"]["A"]["U_exact_pp"])

    def test_oracle_formula_exact_and_errors(self):
        # 200 个 truth0：100 对、100 错→class1；修正全部 100 错点。
        labels = np.array([0] * 200, dtype=np.int64)
        prediction = np.array([0] * 100 + [1] * 100, dtype=np.int64)
        matrix = pairing.matrix_from_predictions(prediction, labels)
        self.assertEqual(matrix[0, 0], 100)
        self.assertEqual(matrix[0, 1], 100)
        error_matrix = np.zeros((16, 16), dtype=np.int64)
        error_matrix[0, 1] = 100
        corrected = route.oracle_corrected_matrix(matrix, error_matrix)
        expected = np.zeros((16, 16), dtype=np.int64)
        expected[0, 0] = 200
        self.assertTrue(np.array_equal(corrected, expected))
        self.assertEqual(pairing.miou_fraction(matrix), Fraction(100, 16) * Fraction(1, 2))
        self.assertEqual(pairing.miou_fraction(corrected), Fraction(100, 16))
        self.assertEqual(route.oracle_gain_pp(matrix, error_matrix), Fraction(25, 8))
        # S 对角线非零、S>M、形状/类型非法 → 报错
        with self.assertRaises(route.ResidualError):
            route.oracle_gain_pp(matrix, np.eye(16, dtype=np.int64))
        bad = np.zeros((16, 16), dtype=np.int64)
        bad[0, 1] = 101
        with self.assertRaises(route.ResidualError):
            route.oracle_gain_pp(matrix, bad)
        with self.assertRaises(route.ResidualError):
            route.oracle_gain_pp(matrix, np.zeros((16, 16), dtype=np.float64))
        with self.assertRaises(route.PairingError):
            route.oracle_gain_pp(np.zeros((15, 16), dtype=np.int64), error_matrix)

    def test_slice_trigger_boundaries_exact(self):
        # 构造：class0 真值 tp 正确 + e 个错→class1；S 只修正这些错。class1 无真值。
        # U = 6.25 * e/(tp+e)（仅 class0 变化；class1 IoU 0→0）。e=1000, tp=30250 → U=0.2 恰好。
        def matrix(e=1000, tp=30250):
            m = np.zeros((16, 16), dtype=np.int64)
            m[0, 0] = tp
            m[0, 1] = e
            return m

        def errors(e=1000):
            s = np.zeros((16, 16), dtype=np.int64)
            s[0, 1] = e
            return s

        counts_ok = {f"scene-{i:03d}": 100 for i in range(10)}
        boundary = route.slice_statistics(matrix(), errors(), counts_ok)
        self.assertEqual(boundary["U_exact_pp"], "1/5")
        self.assertEqual(boundary["U_pp"], 0.2)
        self.assertEqual(boundary["actionable_errors"], 1000)
        self.assertEqual(boundary["scene_count"], 10)
        self.assertAlmostEqual(boundary["max_scene_share"], 0.1)
        self.assertEqual(boundary["checks"], {"scenes_ok": True, "actionable_ok": True,
                                              "concentration_ok": True, "oracle_ok": True})
        self.assertTrue(boundary["triggered"])
        # U 刚好低于 0.20（tp=30251）→ oracle_ok=False，仅此一项失败
        below = route.slice_statistics(matrix(tp=30251), errors(), counts_ok)
        self.assertLess(below["U_pp"], 0.20)
        self.assertEqual(below["checks"], {"scenes_ok": True, "actionable_ok": True,
                                           "concentration_ok": True, "oracle_ok": False})
        self.assertFalse(below["triggered"])
        # 场景数 9 < 10
        counts_9 = {f"scene-{i:03d}": count for i, count in enumerate([112] + [111] * 8)}
        self.assertEqual(sum(counts_9.values()), 1000)
        nine = route.slice_statistics(matrix(), errors(), counts_9)
        self.assertEqual(nine["scene_count"], 9)
        self.assertFalse(nine["checks"]["scenes_ok"])
        self.assertTrue(nine["checks"]["actionable_ok"] and nine["checks"]["concentration_ok"]
                        and nine["checks"]["oracle_ok"])
        self.assertFalse(nine["triggered"])
        # 可作用错点 999 < 1000（tp=20000 保证 U 足够大，只让 actionable 失败）
        counts_999 = {"scene-000": 99, **{f"scene-{i:03d}": 100 for i in range(1, 10)}}
        self.assertEqual(sum(counts_999.values()), 999)
        few = route.slice_statistics(matrix(e=999, tp=20000), errors(999), counts_999)
        self.assertEqual(few["actionable_errors"], 999)
        self.assertGreaterEqual(few["U_pp"], 0.20)
        self.assertEqual(few["checks"], {"scenes_ok": True, "actionable_ok": False,
                                         "concentration_ok": True, "oracle_ok": True})
        self.assertFalse(few["triggered"])
        # 单场景份额恰为 50% → 不满足严格 <50%；只让 concentration 失败
        counts_half = {"scene-A": 500, **{f"scene-B{i}": 56 for i in range(5)},
                       **{f"scene-C{i}": 55 for i in range(4)}}
        self.assertEqual(sum(counts_half.values()), 1000)
        self.assertEqual(len(counts_half), 10)
        half = route.slice_statistics(matrix(), errors(), counts_half)
        self.assertEqual(half["max_scene_share_exact"], "1/2")
        self.assertEqual(half["max_scene_token"], "scene-A")
        self.assertEqual(half["checks"], {"scenes_ok": True, "actionable_ok": True,
                                          "concentration_ok": False, "oracle_ok": True})
        self.assertFalse(half["triggered"])
        # 单场景 49.9% < 50% → 过线
        counts_below_half = {"scene-A": 499, **{f"scene-B{i}": 57 for i in range(5)},
                             **{f"scene-C{i}": 54 for i in range(4)}}
        self.assertEqual(sum(counts_below_half.values()), 1000)
        below_half = route.slice_statistics(matrix(), errors(), counts_below_half)
        self.assertTrue(below_half["checks"]["concentration_ok"])
        self.assertTrue(below_half["triggered"])
        # 场景计数之和与 S 不一致 → 报错，不静默按比例缩放
        with self.assertRaises(route.RouteError):
            route.slice_statistics(matrix(), errors(), {"scene-A": 999})
        # 空切片：全 0 检查、份额 null
        empty = route.slice_statistics(matrix(), np.zeros((16, 16), dtype=np.int64), {})
        self.assertEqual(empty["actionable_errors"], 0)
        self.assertIsNone(empty["max_scene_share"])
        self.assertEqual(empty["U_exact_pp"], "0")
        self.assertFalse(empty["triggered"])

    def _trigger_frames(self, hit_signal="A", scenes=12, errors_per_scene=100,
                        known_all=True, extra_slices=None, teacher=None, readouts=None):
        frames = []
        for scene_index in range(scenes):
            labels = np.array([0] * (errors_per_scene + 100), dtype=np.int64)
            prediction = np.array([0] * 100 + [1] * errors_per_scene, dtype=np.int64)
            known = np.zeros((len(labels), 4), dtype=bool)
            if known_all:
                known[:, :] = True
            else:
                known[:, 0] = True
            hit = np.zeros((len(labels), 4), dtype=bool)
            bit = route.BIT_INDEX[hit_signal]
            hit[100:, bit] = True
            frame = dict(labels=labels, prediction=prediction, known_bits=known, hit_bits=hit,
                         scene_token=f"scene-{scene_index:03d}")
            if extra_slices is not None:
                frame["slices"] = extra_slices
            frames.append(frame)
        return route.residuals_from_frames(frames, readouts=readouts,
                                           teacher_availability=teacher)

    def test_accumulator_route_next_training_and_abandon_reason(self):
        # A 达线：12 场景×100 错=1200，U=3.125≥0.20，最大份额 1/12<0.5
        res = self._trigger_frames("A", readouts={"block_vector_identical_ratio": 0.6})
        a = res["slices"]["A"]
        self.assertTrue(a["triggered"])
        self.assertEqual(a["U_exact_pp"], "25/8")
        self.assertEqual(a["actionable_errors"], 1200)
        self.assertEqual(a["scene_count"], 12)
        self.assertIn("浅层连续 RGB", a["next_training"])
        self.assertIsNone(a["abandon_reason"])
        # 块内同值率 <50% → I08a；未给读数 → 待补读数
        res_low = self._trigger_frames("A", readouts={"block_vector_identical_ratio": 0.3})
        self.assertIn("I08a", res_low["slices"]["A"]["next_training"])
        res_unknown = self._trigger_frames("A")
        self.assertIn("先补", res_unknown["slices"]["A"]["next_training"])
        self.assertFalse(res_unknown["slices"]["A"]["triggered"] is False)
        # B 未触发：无命中、无 U；必须给放弃理由（场景/错点/份额/U 不过线）
        b = res["slices"]["B"]
        self.assertFalse(b["triggered"])
        self.assertIsNone(b["next_training"])
        self.assertIn("B 未过触发线", b["abandon_reason"])
        self.assertIn("可作用错点 0 < 1000", b["abandon_reason"])
        self.assertIn("U=0.0000 pp < 0.20 pp", b["abandon_reason"])
        # B 达线但缺教师可用性 → 不直接路由 B3，给待核/放弃理由
        res_b = self._trigger_frames("B")
        b = res_b["slices"]["B"]
        self.assertTrue(b["triggered"])
        self.assertIn("待核教师可用性", b["next_training"])
        self.assertIn("教师可用性未提供", b["abandon_reason"])
        self.assertFalse(any(item["slice"] == "B" for item in res_b["route"]["next_training"]))
        # 教师可用性不足 / 充足
        res_b_low = self._trigger_frames(
            "B", teacher={"train_anchor_scenes": 9, "anchor_pairs_with_ge2_candidates": 2000})
        self.assertIsNone(res_b_low["slices"]["B"]["next_training"])
        self.assertIn("教师可用性不足", res_b_low["slices"]["B"]["abandon_reason"])
        res_b_ok = self._trigger_frames(
            "B", teacher={"train_anchor_scenes": 10, "anchor_pairs_with_ge2_candidates": 1000})
        self.assertIn("E08/B3", res_b_ok["slices"]["B"]["next_training"])
        self.assertIsNone(res_b_ok["slices"]["B"]["abandon_reason"])
        self.assertTrue(any(item["slice"] == "B" for item in res_b_ok["route"]["next_training"]))
        # C / C0 / 临时掉线 / 可见碎裂 达线时分别给固定候选
        for name, needle in (("C", "E05/P10c"), ("C0", "E05/C0"),
                             ("temporary_dropout", "E08/F07a"),
                             ("visible_fragmentation", "E06/I：分层语义")):
            # C 用四位正位；C0/临时掉线/可见碎裂用附加切片（同样只命中错点）。
            if name == "C":
                res_x = self._trigger_frames("C")
            else:
                res_x = self._trigger_frames("C", extra_slices={
                    name: (np.ones(200, dtype=bool), np.array([False] * 100 + [True] * 100))})
            entry = res_x["slices"][name]
            self.assertTrue(entry["triggered"], name)
            self.assertIn(needle, entry["next_training"], name)
            self.assertIsNone(entry["abandon_reason"], name)
        # D 达线且 Z 达线 → F05a-Z；D 达线但 Z 未达线 → D2/回放定位
        res_d = self._trigger_frames("D", extra_slices={
            "Z": (np.ones(200, dtype=bool), np.array([False] * 100 + [True] * 100))})
        self.assertIn("F05a-Z", res_d["slices"]["D"]["next_training"])
        self.assertTrue(res_d["slices"]["Z"]["triggered"])
        res_d_only = self._trigger_frames("D")
        self.assertIn("D2", res_d_only["slices"]["D"]["next_training"])
        self.assertFalse(res_d_only["slices"]["Z"]["triggered"])
        self.assertIn("Z 未过触发线", res_d_only["slices"]["Z"]["abandon_reason"])
        # 每切片都有 mechanism_readings/next_training 或 abandon_reason
        for name in route.ALL_SLICES:
            entry = res["slices"][name]
            self.assertIn("mechanism_readings", entry)
            self.assertTrue(entry["abandon_reason"] or entry["next_training"] or name == "D_none_proxy")
        summary = route.summarize_route(res)
        self.assertEqual([item["slice"] for item in summary["next_training"]], ["A"])
        self.assertIn("B", summary["abandoned"])
        json.dumps(res, ensure_ascii=False, allow_nan=False)

    def test_teacher_availability_thresholds(self):
        ok = route.teacher_availability_status(
            {"train_anchor_scenes": 10, "anchor_pairs_with_ge2_candidates": 1000})
        self.assertTrue(ok["available"] and ok["ok"])
        low_scenes = route.teacher_availability_status(
            {"train_anchor_scenes": 9, "anchor_pairs_with_ge2_candidates": 1000})
        self.assertTrue(low_scenes["available"] and not low_scenes["ok"])
        self.assertIn("< 10", low_scenes["reason"])
        low_anchors = route.teacher_availability_status(
            {"train_anchor_scenes": 10, "anchor_pairs_with_ge2_candidates": 999})
        self.assertTrue(low_anchors["available"] and not low_anchors["ok"])
        self.assertIn("< 1000", low_anchors["reason"])
        missing = route.teacher_availability_status(None)
        self.assertFalse(missing["available"])
        self.assertFalse(missing["ok"])

    def test_residual_evidence_validation(self):
        labels = np.array([0, 0, 1], dtype=np.int64)
        prediction = np.array([0, 1, 1], dtype=np.int64)  # 点1错
        base = dict(labels=labels, prediction=prediction, scene_token="scene-0001")
        # 命中落在正确点
        hit = np.zeros((3, 4), dtype=bool)
        hit[0, 0] = True
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, known_bits=np.ones((3, 4), bool), hit_bits=hit)])
        # hit 不是 known 子集
        known = np.zeros((3, 4), dtype=bool)
        known[1, 0] = True
        hit = np.zeros((3, 4), dtype=bool)
        hit[1, 1] = True
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, known_bits=known, hit_bits=hit)])
        # 位掩码越界 / 形状不符 / 类型不符
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, known_bits=np.array([0, 16, 1]))])
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, known_bits=np.zeros((2, 4), bool))])
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, known_bits=np.zeros((3, 4), float))])
        # 未登记附加切片
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, slices={"A": np.zeros(3, bool)})])
        # 附加切片命中落在正确点 / hit 不在 known
        known_s = np.ones(3, dtype=bool)
        hit_s = np.array([True, True, False])
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, slices={"C0": (known_s, hit_s)})])
        hit_bad = np.array([False, True, False])
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, slices={"C0": (np.zeros(3, bool), hit_bad)})])
        # 缺 scene_token / 标签非法 / 预测越界
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(labels=labels, prediction=prediction)])
        with self.assertRaises(route.PairingError):
            route.residuals_from_frames([dict(base, labels=np.array([0, 16, 1]))])
        with self.assertRaises(route.ResidualError):
            route.residuals_from_frames([dict(base, prediction=np.array([0, 1, 16]))])
        # 空累计器
        with self.assertRaises(route.ResidualError):
            route.ResidualAccumulator().result()
        # 空帧（无错点）合法：全 0，不伪造触发
        res = route.residuals_from_frames([dict(
            labels=np.array([0, 1]), prediction=np.array([0, 1]),
            known_bits=np.ones((2, 4), bool), hit_bits=np.zeros((2, 4), bool),
            scene_token="scene-0001")])
        self.assertEqual(res["n_errors"], 0)
        self.assertEqual(res["slices"]["A"]["U_exact_pp"], "0")
        self.assertFalse(res["slices"]["A"]["triggered"])
        self.assertTrue(all(value == 0 for row in res["cross"] for value in row))


# ================================================================ T10 决策规则
class DecisionRuleTests(unittest.TestCase):
    def assert_clean_result(self, result):
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertIn(result["decision"], ("promote", "special", "return", "invalid"))
        self.assertEqual(result["decision_label_zh"], decision.OUTCOME_LABELS_ZH[result["decision"]])

    def test_t10_boundary_020_promotes_and_below_001_returns(self):
        cand = make_bundle("E02_F05a-V3", const_matrices(20), const_matrices(6))
        ref = d0_bundle()
        result = decision.decide(cand, ref, used_slots=[f"E{i:02d}" for i in range(1, 9)])
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["decision_label_zh"], "晋级")
        self.assertTrue(result["is_promoted"] and result["valid"])
        self.assertEqual(result["L_exact_pp"], "1/5")       # 恰好 +0.20 pp
        self.assertEqual(result["L_pp"], 0.2)
        self.assertAlmostEqual(result["B_pp"], 0.06, places=12)
        self.assertEqual(result["failed_checks"], [])
        checks = result["promotion"]["versus_reference"]["checks"]
        self.assertTrue(checks["L_ge_primary_min"]["passed"])
        self.assertEqual(checks["L_ge_primary_min"]["threshold_pp"], 0.2)
        self.assertEqual(checks["L_ge_primary_min"]["actual_exact_pp"], "1/5")
        self.assertTrue(checks["B_strictly_positive"]["passed"])
        self.assertTrue(checks["loo_min_positive"]["passed"])
        self.assertTrue(checks["positive_blocks_ge_min"]["passed"])
        self.assertTrue(checks["protected_classes_pass"]["passed"])
        self.assertTrue(result["reference_is_d0"])
        self.assertTrue(result["promotion"]["versus_d0"]["passed"])
        self.assertEqual(result["d0_id"], "E01_D0-V3")
        # 五个固定组 / 留一 / 配对重采样
        blocks = result["scene_blocks"]
        self.assertEqual(blocks["seed"], 20261101)
        self.assertEqual(blocks["generator"], "PCG64")
        self.assertEqual(blocks["sort"], "scene_token")
        self.assertTrue(blocks["reset_before_permutation"])
        self.assertEqual(len(blocks["blocks"]), 5)
        self.assertTrue(all(len(group) == 30 for group in blocks["blocks"]))
        flat = [token for group in blocks["blocks"] for token in group]
        self.assertEqual(sorted(flat), list(TOKENS))
        self.assertEqual(blocks, decision.scene_blocks(TOKENS))
        last = result["stability"]["last"]
        self.assertEqual(last["positive_blocks"], 5)
        self.assertEqual(last["loo_min_exact_pp"], "1/5")
        self.assertEqual(last["loo_min_pp"], 0.2)
        self.assertEqual(len(last["blocks_pp"]), 5)
        self.assertTrue(all(abs(value - 0.2) < 1e-12 for value in last["blocks_pp"]))
        boot = last["bootstrap"]
        self.assertEqual(boot["seed"], 20261101)
        self.assertEqual(boot["generator"], "PCG64")
        self.assertEqual(boot["repeats"], 2000)
        self.assertEqual(boot["quantiles"], [0.025, 0.975])
        self.assertTrue(boot["share_resample_within_pair"])
        self.assertLessEqual(boot["low_pp"], boot["high_pp"])
        self.assertAlmostEqual(boot["low_pp"], 0.2, places=10)
        self.assertEqual(boot["contains_zero"], False)
        self.assertEqual(boot["exploratory"], False)
        self.assertEqual(result["next_training"]["remaining_full_starts"], 5)
        # 低 0.01 pp（+0.19）→ 不晋级（精确未舍入比较）
        below = make_bundle("E02_F05a-V3", const_matrices(19), const_matrices(6))
        result_below = decision.decide(below, ref)
        self.assert_clean_result(result_below)
        self.assertEqual(result_below["decision"], "return")
        self.assertEqual(result_below["L_exact_pp"], "19/100")
        self.assertIn("L_ge_primary_min", result_below["failed_checks"])
        self.assertNotIn("B_strictly_positive", result_below["failed_checks"])
        self.assertFalse(result_below["promotion"]["passed"])
        self.assertFalse(result_below["next_training"]["allowed"])
        self.assertIn("无第九次", result_below["next_training"]["reason"])

    def test_t10_B_zero_is_not_positive(self):
        cand = make_bundle("E02_F05a-V3", const_matrices(30), const_matrices(0))
        result = decision.decide(cand, d0_bundle())
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "return")
        self.assertAlmostEqual(result["L_pp"], 0.30, places=12)
        self.assertEqual(result["B_pp"], 0.0)
        self.assertEqual(result["failed_checks"], ["B_strictly_positive"])
        checks = result["promotion"]["versus_reference"]["checks"]
        self.assertTrue(checks["L_ge_primary_min"]["passed"])
        self.assertFalse(checks["B_strictly_positive"]["passed"])
        self.assertTrue(checks["loo_min_positive"]["passed"])
        self.assertTrue(checks["positive_blocks_ge_min"]["passed"])
        self.assertTrue(checks["protected_classes_pass"]["passed"])
        self.assertTrue(result["special"]["conditions"]["only_front"]["available"] is False)
        self.assertFalse(result["special"]["passed"])
        self.assertIn("B_not_strictly_positive", " ".join(result["reasons"]))

    def test_t10_031_minus_004_not_promoted(self):
        cand = make_bundle("E02_F05a-V3", const_matrices(31), const_matrices(-4))
        result = decision.decide(cand, d0_bundle())
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "return")
        self.assertAlmostEqual(result["L_pp"], 0.31, places=12)
        self.assertAlmostEqual(result["B_pp"], -0.04, places=12)
        self.assertEqual(result["L_exact_pp"], "31/100")
        self.assertEqual(result["B_exact_pp"], "-1/25")
        self.assertEqual(result["failed_checks"], ["B_strictly_positive"])
        self.assertIn("方向相反", " ".join(result["reasons"]))
        self.assertFalse(result["is_promoted"])
        self.assertFalse(result["special"]["passed"])
        self.assertFalse(result["next_training"]["allowed"])

    def test_t10_protected_class_blocks_but_low_support_does_not(self):
        ref = d0_bundle()
        # 全部 150 场景有 truck 真值；last +0.30-0.10=+0.20，best +0.16-0.10=+0.06；
        # truck IoU 1→0.984（-1.6 pp）两权重均下降 ≥1.00 pp → 阻断默认晋级。
        cand = make_bundle("E02_F05a-V3", const_matrices(30, drop=10),
                           const_matrices(16, drop=10))
        result = decision.decide(cand, ref)
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "return")
        self.assertAlmostEqual(result["L_pp"], 0.20, places=12)
        self.assertAlmostEqual(result["B_pp"], 0.06, places=12)
        self.assertEqual(result["failed_checks"],
                         ["protected_classes_pass", "special.clean.protected_classes_pass"])
        protection = result["protection"]
        self.assertTrue(protection["available"])
        self.assertTrue(protection["triggered"])
        self.assertEqual(protection["blocked_classes"], ["truck"])
        truck = next(item for item in protection["classes"] if item["class_name"] == "truck")
        self.assertEqual(truck["gt_scenes"], 150)
        self.assertAlmostEqual(truck["delta_last_pp"], -1.6, places=12)
        self.assertAlmostEqual(truck["delta_best_pp"], -1.6, places=12)
        self.assertTrue(truck["blocked"])
        # 低支持类 bicycle 无真值覆盖：即使 IoU 为 0 也不阻断
        bicycle = next(item for item in protection["classes"] if item["class_name"] == "bicycle")
        self.assertEqual(bicycle["gt_scenes"], 0)
        self.assertFalse(bicycle["blocked"])
        checks = result["promotion"]["versus_reference"]["checks"]
        self.assertTrue(checks["L_ge_primary_min"]["passed"])
        self.assertTrue(checks["B_strictly_positive"]["passed"])
        self.assertTrue(checks["loo_min_positive"]["passed"])
        self.assertTrue(checks["positive_blocks_ge_min"]["passed"])
        self.assertFalse(checks["protected_classes_pass"]["passed"])
        self.assertEqual(checks["protected_classes_pass"]["blocked_classes"], ["truck"])
        # 低支持反例：truck 真值仅 9 个场景；IoU 仍降 1.6 pp 但覆盖 <10 → 不阻断
        low_ref = d0_bundle()   # 参考仍旧全场景；改用定制 bundle 时需同真值，故重建参考
        ref_low = make_bundle("E01_D0-V3", const_matrices(0, truck_scenes=9),
                              const_matrices(0, truck_scenes=9))
        cand_low = make_bundle("E02_F05a-V3", const_matrices(30, drop=10, truck_scenes=9),
                               const_matrices(16, drop=10, truck_scenes=9))
        low = decision.decide(cand_low, ref_low)
        self.assert_clean_result(low)
        self.assertEqual(low["decision"], "promote")
        self.assertAlmostEqual(low["L_pp"], 0.20, places=12)
        self.assertAlmostEqual(low["B_pp"], 0.06, places=12)
        low_truck = next(item for item in low["protection"]["classes"]
                         if item["class_name"] == "truck")
        self.assertEqual(low_truck["gt_scenes"], 9)
        self.assertLessEqual(low_truck["delta_last_pp"], -1.0)
        self.assertLessEqual(low_truck["delta_best_pp"], -1.0)
        self.assertFalse(low_truck["blocked"])
        self.assertFalse(low["protection"]["triggered"])
        self.assertIn("gt_scenes=9<10", low_truck["non_blocking_reasons"])

    def test_t10_special_only_when_clean_within_floor_and_gap_condition_passes(self):
        # clean L=-0.12,B=-0.08；only_front last +0.74,best +0.32；none 不达标。
        extra_ref = {("last", "only_front"): const_matrices(0),
                     ("best", "only_front"): const_matrices(0),
                     ("last", "none"): const_matrices(0),
                     ("best", "none"): const_matrices(0)}
        extra_cand = {("last", "only_front"): const_matrices(74),
                      ("best", "only_front"): const_matrices(32),
                      ("last", "none"): const_matrices(10),
                      ("best", "none"): const_matrices(10)}
        ref = make_bundle("E01_D0-V3", const_matrices(0), const_matrices(0), extra=extra_ref)
        cand = make_bundle("E02_F05a-V3", const_matrices(-12), const_matrices(-8),
                           extra=extra_cand)
        result = decision.decide(cand, ref)
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "special")
        self.assertEqual(result["decision_label_zh"], "专项保留")
        self.assertTrue(result["is_special"] and not result["is_promoted"])
        self.assertAlmostEqual(result["L_pp"], -0.12, places=12)
        self.assertAlmostEqual(result["B_pp"], -0.08, places=12)
        self.assertEqual(result["special"]["selected_condition"], "only_front")
        only_front = result["special"]["conditions"]["only_front"]
        self.assertTrue(only_front["available"] and only_front["passed"])
        self.assertEqual(only_front["L_exact_pp"], "37/50")   # +0.74
        self.assertEqual(only_front["B_exact_pp"], "8/25")    # +0.32
        self.assertAlmostEqual(only_front["L_pp"], 0.74, places=12)
        self.assertAlmostEqual(only_front["B_pp"], 0.32, places=12)
        self.assertTrue(all(item["passed"] for item in only_front["checks"].values()))
        none_entry = result["special"]["conditions"]["none"]
        self.assertTrue(none_entry["available"])
        self.assertFalse(none_entry["passed"])
        self.assertIn("special.none.L_ge_special_min", none_entry["failed_checks"])
        # 未晋级：失败检查仍列主口径不符合项；仅记专项，不新增探索
        self.assertIn("L_ge_primary_min", result["failed_checks"])
        self.assertIn("B_strictly_positive", result["failed_checks"])
        self.assertFalse(result["promotion"]["passed"])
        self.assertFalse(result["next_training"]["exploration_allowed"])
        self.assertIn("专项", result["next_training"]["action"])
        # 反例：only_front 全场涨幅 >+0.50、best 也为正，但收益集中在 1 个场景/1 组：
        # 留一最小=0、仅 1/5 组为正 → 不满足“该工况相同场景条件” → 不记专项。
        # 用 a=0、首个场景权重 U0=20000（其余 149×625）构造：Δ=6.25*20000/113125≈1.105 pp。
        def chain_ref(index):
            u = 20000 if index == 0 else U
            m = np.zeros((16, 16), dtype=np.int64)
            m[0, 1] = u
            for class_index in range(2, 16):
                m[class_index, class_index] = u
            return m

        def chain_cand(index):
            m = chain_ref(index)
            if index == 0:
                u = 20000
                m[0, 0] = u
                m[0, 1] = 0
            return m

        extra_bad_cand = {("last", "only_front"): chain_cand,
                          ("best", "only_front"): const_matrices(32),
                          ("last", "none"): const_matrices(10),
                          ("best", "none"): const_matrices(10)}
        cand_bad = make_bundle("E02_F05a-V3", const_matrices(-12), const_matrices(-8),
                               extra=extra_bad_cand)
        ref_chain = make_bundle("E01_D0-V3", const_matrices(0), const_matrices(0),
                                extra={("last", "only_front"): chain_ref,
                                       ("best", "only_front"): const_matrices(0),
                                       ("last", "none"): const_matrices(0),
                                       ("best", "none"): const_matrices(0)})
        bad = decision.decide(cand_bad, ref_chain)
        self.assert_clean_result(bad)
        self.assertEqual(bad["decision"], "return")
        only = bad["special"]["conditions"]["only_front"]
        self.assertTrue(only["available"])
        self.assertFalse(only["passed"])
        self.assertGreater(only["L_pp"], 0.50)
        self.assertGreater(only["B_pp"], 0.0)
        self.assertTrue(only["checks"]["L_ge_special_min"]["passed"])
        self.assertTrue(only["checks"]["B_strictly_positive"]["passed"])
        self.assertIn("special.only_front.positive_blocks_ge_min", only["failed_checks"])
        self.assertIn("special.only_front.loo_min_positive", only["failed_checks"])
        self.assertIsNone(bad["special"]["selected_condition"])

    def test_t10_main_example_023_006_loo002_three_blocks_promotes(self):
        # 构造 L=+0.23、B=+0.06、last 留一最小恰 +0.02、五组恰好 3 组为正。
        # a=0 模板：ΔmIoU = 6.25 * K / U_tot；取 U_tot=623*625, K=23*623。
        # 主影响场景 j: U_j=21*625=13125, k_j=13125（全修正），LOO_j = 6.25*(K-k_j)/(U_tot-U_j)=0.02。
        partition = decision.scene_blocks(TOKENS)
        block_of = {}
        for block_index, group in enumerate(partition["blocks"]):
            for token in group:
                block_of[token] = block_index
        j_index = 0
        j_token = TOKENS[j_index]
        j_block = block_of[j_token]
        other_blocks = [index for index in range(5) if index != j_block]
        block_a, block_b = other_blocks[0], other_blocks[1]
        U_j = 21 * 625
        U_other_default = 2525
        u_values = {}
        for index, token in enumerate(TOKENS):
            if index == j_index:
                u_values[token] = U_j
            else:
                u_values[token] = U_other_default
        # 其余 149 场景 U 和 = 148*2525 + 2550 = 376250 = 602*625
        first_other = next(index for index in range(150) if index != j_index)
        u_values[TOKENS[first_other]] += 25
        self.assertEqual(sum(u_values.values()), 389375)
        k_last = {token: 0 for token in TOKENS}
        k_last[j_token] = U_j
        gain_scenes_a = [token for token in partition["blocks"][block_a]][:8]
        gain_scenes_b = [token for token in partition["blocks"][block_b]][:4]
        for token in gain_scenes_a:
            k_last[token] = 100
        for token in gain_scenes_b:
            k_last[token] = 100
        k_last[partition["blocks"][block_b][4]] = 4
        self.assertEqual(sum(k_last.values()), 14329)
        # 正 k：主影响场景 + 两受益组 8+4 个 + 尾数 4 的 1 个 = 14 个场景
        self.assertEqual(sum(1 for value in k_last.values() if value > 0), 14)
        # best: 总 K'=3738=6*623 → B=+0.06
        k_best = {token: 0 for token in TOKENS}
        remaining = 3738
        for token in TOKENS:
            take = min(u_values[token], remaining)
            k_best[token] = take
            remaining -= take
            if remaining == 0:
                break
        self.assertEqual(remaining, 0)
        self.assertEqual(sum(k_best.values()), 3738)
        self.assertTrue(all(k_best[token] <= u_values[token] for token in TOKENS))

        def matrix_for(k_by_token, token):
            u = u_values[token]
            k = k_by_token[token]
            self.assertGreaterEqual(k, 0)
            self.assertLessEqual(k, u)
            m = np.zeros((16, 16), dtype=np.int64)
            m[0, 0] = k
            m[0, 1] = u - k
            for class_index in range(2, 16):
                m[class_index, class_index] = u
            return m

        def last_fn(index):
            token = TOKENS[index]
            return matrix_for(k_last, token)

        def best_fn(index):
            token = TOKENS[index]
            return matrix_for(k_best, token)

        def ref_fn(index):
            token = TOKENS[index]
            return matrix_for({name: 0 for name in TOKENS}, token)

        ref = make_bundle("E01_D0-V3", ref_fn, ref_fn)
        cand = make_bundle("E02_F05a-V3", last_fn, best_fn)
        result = decision.decide(cand, ref)
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["L_exact_pp"], "23/100")
        self.assertEqual(result["B_exact_pp"], "3/50")
        self.assertAlmostEqual(result["L_pp"], 0.23, places=12)
        self.assertAlmostEqual(result["B_pp"], 0.06, places=12)
        last = result["stability"]["last"]
        self.assertEqual(last["loo_min_exact_pp"], "1/50")
        self.assertEqual(last["loo_min_pp"], 0.02)
        self.assertEqual(last["loo_min_scene"], j_token)
        self.assertEqual(last["positive_blocks"], 3)
        self.assertEqual(last["blocks_total"], 5)
        self.assertEqual(len(last["blocks_pp"]), 5)
        self.assertEqual(sum(1 for value in last["blocks_pp"] if value > 0), 3)
        self.assertEqual(last["influence_scene"], j_token)
        self.assertAlmostEqual(last["influence_drop_pp"], 0.21, places=12)
        checks = result["promotion"]["versus_reference"]["checks"]
        self.assertTrue(all(item["passed"] for item in checks.values()))
        self.assertEqual(checks["positive_blocks_ge_min"]["actual"], 3)
        self.assertEqual(checks["loo_min_positive"]["actual_exact_pp"], "1/50")
        boot = last["bootstrap"]
        self.assertEqual(boot["repeats"], 2000)
        self.assertEqual(boot["exploratory"], boot["contains_zero"])
        if boot["contains_zero"]:
            self.assertIn("interval_contains_zero", " ".join(result["reasons"]))

    def test_invalid_eligibility_roles_seeds_and_frames(self):
        cand = make_bundle("E02_F05a-V3", const_matrices(20), const_matrices(6))
        ref = d0_bundle()
        # 显式资格失败：错权重 / 无图回退失效 / 新模块没生效 / 非有限
        for validity, expected in (
            ({"weight_valid": False}, "weight_valid"),
            ({"none_fallback_ok": False}, "none_fallback_ok"),
            ({"module_effective": False}, "module_effective"),
            ({"finite": False}, "finite"),
            (["truth_order_aligned"], "truth_order_aligned"),
        ):
            with self.subTest(validity=validity):
                result = decision.decide(cand, ref, validity=validity)
                self.assert_clean_result(result)
                self.assertEqual(result["decision"], "invalid")
                self.assertEqual(result["decision_label_zh"], "无效")
                self.assertFalse(result["valid"])
                self.assertIn(expected, result["failed_checks"])
                self.assertFalse(result["next_training"]["allowed"])
                self.assertIn("故障不是负结果", result["next_training"]["reason"])
        # 记录自身携带 validity_failures
        flagged = dict(cand)
        flagged[("last", "clean")] = dataclasses.replace(
            cand[("last", "clean")], validity_failures=("region_partition_complete",))
        result = decision.decide(flagged, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("region_partition_complete", result["failed_checks"])
        # 角色错配：把 best 回执放到 last 键
        swapped = dict(cand)
        swapped[("last", "clean")], swapped[("best", "clean")] = (
            cand[("best", "clean")], cand[("last", "clean")])
        result = decision.decide(swapped, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("role_mismatch", result["failed_checks"])
        # 非白名单 seed 与不一致 seed
        bad_seed = dict(cand)
        good_last = cand[("last", "clean")]
        bad_seed[("last", "clean")] = dataclasses.replace(good_last, seed=24549502)
        bad_seed[("best", "clean")] = dataclasses.replace(cand[("best", "clean")], seed=24549502)
        result = decision.decide(bad_seed, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("seed_mismatch", result["failed_checks"])  # 候选 24549502 vs 参照 s1
        # 候选与参照同为非白名单 seed → seed_not_allowed
        ref_bad_seed = {key: dataclasses.replace(value, seed=24549502)
                        for key, value in ref.items()}
        result = decision.decide(bad_seed, ref_bad_seed)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("seed_not_allowed", result["failed_checks"])
        mixed_seed = dict(cand)
        mixed_seed[("best", "clean")] = dataclasses.replace(cand[("best", "clean")], seed=SEED2)
        result = decision.decide(mixed_seed, ref)
        self.assertIn("seed_mismatch", result["failed_checks"])
        # 少帧（frames 不是 6019）
        short = dict(cand)
        short[("last", "clean")] = dataclasses.replace(good_last, frames=6018)
        short[("best", "clean")] = dataclasses.replace(cand[("best", "clean")], frames=6018)
        result = decision.decide(short, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("candidate_frames_incomplete", result["failed_checks"])
        # 少场景（150→149；同步改矩阵和帧数，仍应因场景数被拒）
        short_scenes = dict(cand)
        for role in ("last", "best"):
            record = cand[(role, "clean")]
            short_scenes[(role, "clean")] = dataclasses.replace(
                record, scene_ids=record.scene_ids[:-1],
                scene_matrices=record.scene_matrices[:-1],
                matrix=sum(record.scene_matrices[:-1]),
                scene_frames=record.scene_frames[:-1] if record.scene_frames else None,
                frames=record.frames - record.scene_frames[-1])
        result = decision.decide(short_scenes, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("candidate_scenes_incomplete", result["failed_checks"])
        # 逐场景真值支持不同（修改一个场景的 class0 行支持）
        bad_truth = dict(cand)
        record = cand[("last", "clean")]
        changed = record.scene_matrices[0].copy()
        changed[0, 0] += 1
        changed[0, 1] += 1  # 行支持 +2；总矩阵随之更新，场景/帧数不变
        new_mats = (changed,) + record.scene_matrices[1:]
        bad_truth[("last", "clean")] = dataclasses.replace(
            record, scene_matrices=new_mats, matrix=sum(new_mats))
        result = decision.decide(bad_truth, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("truth_support_mismatch", result["failed_checks"])
        # 候选与参照同一 run
        result = decision.decide(cand, cand)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("candidate_equals_reference", result["failed_checks"])
        # tta10 用于 best 角色被拒
        tta10 = {}
        for role in ("last", "best"):
            tta10[(role, "clean")] = dataclasses.replace(cand[(role, "clean")], tta=10)
        result = decision.decide(tta10, ref, tta=10)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("tta10_best_role_forbidden", result["failed_checks"])
        # 缺 best 角色
        missing_best = {key: value for key, value in cand.items() if key[0] != "best"}
        result = decision.decide(missing_best, ref)
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("missing_candidate_best_clean", result["failed_checks"])

    def test_cross_model_head_names_allowed_but_mixed_within_model_rejected(self):
        # 系统比较：D0 主头 main、F05a 主头 fused，名称不同但各自束内唯一 → 允许晋级。
        cand = make_bundle("E02_F05a-V3", const_matrices(20), const_matrices(6))
        ref = d0_bundle()
        cand_fused = {key: dataclasses.replace(value, head="fused") for key, value in cand.items()}
        ref_main = {key: dataclasses.replace(value, head="main") for key, value in ref.items()}
        result = decision.decide(cand_fused, ref_main)
        self.assert_clean_result(result)
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["head"], "fused")
        self.assertEqual(result["reference_head"], "main")
        self.assertEqual(result["heads"], {"candidate": "fused", "reference": "main", "d0": None})
        # 显式 head=point_head 要求候选头匹配 → 拒绝
        mismatch = decision.decide(cand_fused, ref_main, head="point_head")
        self.assertEqual(mismatch["decision"], "invalid")
        self.assertIn("head_mismatch", mismatch["failed_checks"])
        # 同一模型束内 last/best 头不同 → 拒绝（不能混头）
        mixed = dict(cand_fused)
        mixed[("best", "clean")] = dataclasses.replace(mixed[("best", "clean")], head="point_head")
        result_mixed = decision.decide(mixed, ref_main)
        self.assertEqual(result_mixed["decision"], "invalid")
        self.assertIn("candidate_head_mismatch", result_mixed["failed_checks"])
        # 不同模型的 protocol_hash 本就覆盖 model/treatment，允许不同；记录两侧哈希。
        ref_other_protocol = {key: dataclasses.replace(value, protocol_hash="ph_other_model")
                              for key, value in ref_main.items()}
        result_hash = decision.decide(cand_fused, ref_other_protocol)
        self.assertEqual(result_hash["decision"], "promote")
        self.assertIn("ph_v3_reporting_test", result_hash["protocol_hashes"]["candidate"])
        self.assertEqual(result_hash["protocol_hashes"]["reference"], ["ph_other_model"])
        # 同一模型束内 last/best 协议哈希不同 → 拒绝
        mixed_protocol = dict(cand_fused)
        mixed_protocol[("best", "clean")] = dataclasses.replace(
            mixed_protocol[("best", "clean")], protocol_hash="ph_inconsistent")
        result_protocol = decision.decide(mixed_protocol, ref_main)
        self.assertEqual(result_protocol["decision"], "invalid")
        self.assertIn("candidate_protocol_hash_mismatch", result_protocol["failed_checks"])
        # 跨模型数据摘要不一致 → 拒绝；train_view 不同 → 拒绝
        cand_with_dm = {key: dataclasses.replace(value, data_manifest_hash="dm_six")
                        for key, value in cand_fused.items()}
        ref_bad_data = {key: dataclasses.replace(value, data_manifest_hash="dm_other")
                        for key, value in ref_main.items()}
        self.assertIn("data_manifest_hash_mismatch",
                      decision.decide(cand_with_dm, ref_bad_data)["failed_checks"])
        self.assertEqual(decision.decide(cand_with_dm, ref_main)["decision"], "promote")
        ref_bad_view = {key: dataclasses.replace(value, train_view="only_front")
                        for key, value in ref_main.items()}
        self.assertIn("train_view_mismatch",
                      decision.decide(cand_fused, ref_bad_view)["failed_checks"])

    def test_original_d0_and_component_requirements(self):
        # 直接参照 R=E03（比 D0 略强），候选对 R 过线；还须对原 D0 过同一规则。
        ref_r = make_bundle("E03_F01a-V3", const_matrices(10), const_matrices(5))
        cand = make_bundle("E02_F05a-V3", const_matrices(30), const_matrices(15))
        d0_weak = make_bundle("E01_D0-V3", const_matrices(0), const_matrices(0))
        # 无 D0 证据 → 不可晋级，失败原因 d0_comparison
        no_d0 = decision.decide(cand, ref_r)
        self.assertEqual(no_d0["decision"], "return")
        self.assertFalse(no_d0["reference_is_d0"])
        self.assertGreaterEqual(no_d0["L_pp"], 0.2)
        self.assertIn("d0_comparison_missing", no_d0["failed_checks"])
        self.assertIn("d0_comparison", no_d0["failed_checks"])
        self.assertFalse(no_d0["promotion"]["versus_d0"]["available"])
        # D0 证据存在且候选也过 D0 → 晋级
        with_weak = decision.decide(cand, ref_r, d0_weak)
        self.assertEqual(with_weak["decision"], "promote")
        self.assertTrue(with_weak["promotion"]["versus_d0"]["passed"])
        self.assertAlmostEqual(with_weak["L_pp"], 0.20, places=12)
        self.assertAlmostEqual(with_weak["promotion"]["versus_d0"]["comparison"]["L_pp"], 0.30, places=12)
        self.assertIn("vs_d0", " ".join(with_weak["reasons"]))
        # 候选对 R 过线但对 D0 不过（D0 与候选同分）→ 不可晋级
        d0_strong = make_bundle("E01_D0-V3", const_matrices(30), const_matrices(15))
        fail_d0 = decision.decide(cand, ref_r, d0_strong)
        self.assertEqual(fail_d0["decision"], "return")
        self.assertFalse(fail_d0["promotion"]["versus_d0"]["passed"])
        self.assertIn("d0.L_ge_primary_min", fail_d0["failed_checks"])
        self.assertIn("d0.B_strictly_positive", fail_d0["failed_checks"])
        self.assertLess(fail_d0["promotion"]["versus_d0"]["comparison"]["L_pp"], 0.20)
        # 组合项还须对已登记组成项通过：对 R 与 D0 都过，但对更强组成项不过 → 退回
        component = make_bundle("E04_StrongComponent", const_matrices(25), const_matrices(12))
        with_component = decision.decide(cand, ref_r, d0_weak,
                                         components=[("strong_component", component)])
        self.assertEqual(with_component["decision"], "return")
        self.assertTrue(with_component["promotion"]["versus_d0"]["passed"])
        vs_components = with_component["promotion"]["versus_components"]
        self.assertEqual(len(vs_components), 1)
        self.assertFalse(vs_components[0]["passed"])
        self.assertTrue(any(name.startswith("component[strong_component].")
                            for name in with_component["failed_checks"]))
        self.assertIn("vs_component_failed", " ".join(with_component["reasons"]))

    def test_final_review_two_seed_rules(self):
        # 真实两 seed：s1 +0.20/+0.06，s2 +0.25/+0.08 → 均值 +0.225，两次 last/best 均正，s2 无阻断
        ref1 = d0_bundle(SEED1)
        ref2 = d0_bundle(SEED2)
        cand1 = make_bundle("E02_F05a-V3", const_matrices(20), const_matrices(6), seed=SEED1)
        cand2 = make_bundle("E02_F05a-V3", const_matrices(25), const_matrices(8), seed=SEED2)
        r1 = decision.decide(cand1, ref1)
        r2 = decision.decide(cand2, ref2)
        self.assertEqual((r1["decision"], r2["decision"]), ("promote", "promote"))
        review = decision.final_review({SEED1: r1, SEED2: r2})
        self.assertEqual(review["status"], "two_seed_consistent_pass")
        self.assertEqual(review["label_zh"], "两种子方向一致并通过复核")
        self.assertTrue(review["passed"] and review["s1_promoted"])
        self.assertEqual(review["mean_last_exact_pp"], "9/40")
        self.assertAlmostEqual(review["mean_last_pp"], 0.225, places=12)
        self.assertEqual(review["range_last_pp"], [0.2, 0.25])
        self.assertTrue(review["both_last_positive"] and review["both_best_positive"])
        self.assertEqual(review["s2_scene_blockers"], [])
        self.assertEqual(review["s2_category_blockers"], [])
        json.dumps(review, ensure_ascii=False, allow_nan=False)

        # 规则级反例（构造已有 decide 结果形状的纯数值样例）
        def fake(seed, L, B, *, decision_code="promote", loo="0.02", blocks=5,
                 protected=False, blocked=None):
            L_exact = Fraction(L) if isinstance(L, str) else Fraction(str(L))
            B_exact = Fraction(B) if isinstance(B, str) else Fraction(str(B))
            loo_exact = Fraction(loo) if isinstance(loo, str) else Fraction(str(loo))
            return {
                "seed": seed, "decision": decision_code, "valid": True,
                "L_pp": float(L_exact), "B_pp": float(B_exact),
                "L_exact_pp": str(L_exact), "B_exact_pp": str(B_exact),
                "stability": {"last": {"loo_min_pp": float(loo_exact),
                                       "loo_min_exact_pp": str(loo_exact),
                                       "positive_blocks": blocks,
                                       "bootstrap": {"contains_zero": False}}},
                "protection": {"triggered": protected,
                               "blocked_classes": list(blocked or [])},
            }

        # 均值不足 +0.20（.10 与 .12，均正）→ 未通过最终复核
        low = decision.final_review({SEED1: fake(SEED1, "1/10", "1/50"),
                                     SEED2: fake(SEED2, "3/25", "1/20")})
        self.assertEqual(low["status"], "not_passed")
        self.assertFalse(low["passed"])
        self.assertTrue(low["both_last_positive"] and low["both_best_positive"])
        self.assertFalse(low["mean_last_ge_floor"])
        # 任一次 best 方向相反 → 训练敏感
        sensitive = decision.final_review({SEED1: fake(SEED1, "1/5", "3/50"),
                                           SEED2: fake(SEED2, "1/4", "-1/50")})
        self.assertEqual(sensitive["status"], "training_sensitive")
        self.assertTrue(sensitive["training_sensitive"])
        self.assertFalse(sensitive["passed"])
        self.assertIn("训练敏感", sensitive["label_zh"])
        # s2 场景阻断（留一最小 ≤0 或正组不足）→ 未通过
        scene_block = decision.final_review({SEED1: fake(SEED1, "1/5", "3/50"),
                                             SEED2: fake(SEED2, "1/4", "2/25", loo="0")})
        self.assertEqual(scene_block["status"], "not_passed")
        self.assertIn("loo_min_not_positive", scene_block["s2_scene_blockers"])
        low_blocks = decision.final_review({SEED1: fake(SEED1, "1/5", "3/50"),
                                            SEED2: fake(SEED2, "1/4", "2/25", blocks=2)})
        self.assertIn("positive_blocks_below_min", low_blocks["s2_scene_blockers"])
        # s2 类别阻断（重点类触发）
        protected_block = decision.final_review({
            SEED1: fake(SEED1, "1/5", "3/50"),
            SEED2: fake(SEED2, "1/4", "2/25", protected=True, blocked=["truck"])})
        self.assertEqual(protected_block["status"], "not_passed")
        self.assertEqual(protected_block["s2_category_blockers"], ["truck"])
        # 缺 s2 / s2 无效 → incomplete
        incomplete = decision.final_review({SEED1: fake(SEED1, "1/5", "3/50")})
        self.assertEqual(incomplete["status"], "incomplete")
        self.assertFalse(incomplete["passed"])
        # s1 未晋级的 C*：只报告复核结果，不标通过/获胜
        c_star = decision.final_review({SEED1: fake(SEED1, "1/10", "1/50",
                                                    decision_code="return"),
                                        SEED2: fake(SEED2, "31/100", "2/25")})
        self.assertEqual(c_star["status"], "c_star_review_only")
        self.assertFalse(c_star["passed"])
        self.assertFalse(c_star["s1_promoted"])
        self.assertIn("C*", c_star["label_zh"])

    def test_no_winner_c_star_and_multiple_qualified_tiebreak(self):
        def fake(cid, decision_code, last, *, slot=None, p50=None, active=None, ratio=None):
            last_exact = Fraction(last) if isinstance(last, str) else Fraction(str(last))
            return {
                "id": cid, "slot": slot or cid, "p50_ms": p50, "active_params": active,
                "p50_increase_ratio_vs_d0": ratio,
                "decision_result": {
                    "candidate_id": cid, "candidate_slot": slot or cid,
                    "decision": decision_code, "valid": decision_code != "invalid",
                    "candidate_clean_last_miou_exact": str(last_exact),
                    "candidate_clean_last_miou_pct": float(last_exact),
                    "reference_is_d0": True,
                },
            }
        # 无胜者：主模型仍 D0；C* 取有效非 D0 中优先专项、再按 clean last 最高；无效的高分不算
        winner = decision.choose_winner([
            fake("E02", "return", "915/10"),
            fake("E03", "special", "92"),
            fake("E04", "invalid", "99"),
            fake("E05", "return", "93"),
            fake("E06", "special", "925/10"),
        ])
        self.assertEqual(winner["status"], "no_winner")
        self.assertFalse(winner["has_winner"])
        self.assertEqual(winner["winner"], "D0")
        self.assertEqual(winner["main_model"], "D0")
        self.assertEqual(winner["c_star"], "E06")       # 专项组最高 clean last
        self.assertFalse(winner["c_star_is_winner"])
        self.assertNotEqual(winner["c_star"], winner["winner"])
        self.assertEqual(winner["special_candidates"], ["E03", "E06"])
        self.assertIn("不能标作获胜模型", " ".join(winner["notes"]))
        # 无专项候选：有效非 D0 中 clean last 最高
        no_special = decision.choose_winner([fake("E02", "return", "91"), fake("E03", "return", "93"),
                                             fake("E04", "invalid", "99")])
        self.assertEqual(no_special["c_star"], "E03")
        # 同分按编号早；无有效非 D0 → C* 空，暂停相关对照
        tied_return = decision.choose_winner([fake("E04", "return", "93"), fake("E02", "return", "93")])
        self.assertEqual(tied_return["c_star"], "E02")
        none_valid = decision.choose_winner([fake("E02", "invalid", "99")])
        self.assertEqual(none_valid["status"], "no_winner")
        self.assertIsNone(none_valid["c_star"])
        self.assertIn("暂停相关对照", " ".join(none_valid["notes"]))
        self.assertEqual(decision.choose_winner([])["status"], "no_candidates")
        # 多个合格者：唯一最高（差不 <=0.05 才并列）
        unique = decision.choose_winner([fake("E02", "promote", "92.50", p50=112, active=200),
                                         fake("E03", "promote", "92.40", p50=101, active=100)],
                                        d0_p50_ms=100)
        self.assertEqual(unique["status"], "selected")
        self.assertEqual(unique["winner"], "E02")
        self.assertEqual(unique["tied"], ["E02"])
        # 并列窗内（差 0.04<=0.05）：优先 P50 增幅<=15%；E02 超 15% 高代价、E03 12% 内 → E03
        budget = decision.choose_winner([fake("E02", "promote", "92.50", p50=120, active=200, ratio=0.20),
                                         fake("E03", "promote", "92.46", p50=112, active=100, ratio=0.12)],
                                        d0_p50_ms=100)
        self.assertEqual(budget["status"], "selected")
        self.assertEqual(budget["winner"], "E03")
        self.assertEqual(set(budget["tied"]), {"E02", "E03"})
        self.assertEqual(budget["within_p50_budget"], ["E03"])
        self.assertEqual(budget["over_p50_budget"], ["E02"])
        # 都在 15% 内：P50 更低者优先（即使 last 略低）
        faster = decision.choose_winner([fake("E02", "promote", "92.50", p50=112, active=100, ratio=0.12),
                                         fake("E03", "promote", "92.46", p50=108, active=900, ratio=0.08)],
                                        d0_p50_ms=100)
        self.assertEqual(faster["winner"], "E03")
        # P50 相同：活跃参数更少优先
        fewer = decision.choose_winner([fake("E02", "promote", "92.50", p50=110, active=200, ratio=0.10),
                                        fake("E03", "promote", "92.46", p50=110, active=150, ratio=0.10)],
                                       d0_p50_ms=100)
        self.assertEqual(fewer["winner"], "E03")
        # P50 与活跃参数都相同：编号更早优先
        earliest = decision.choose_winner([fake("E04", "promote", "92.50", p50=110, active=150, ratio=0.10),
                                           fake("E02", "promote", "92.46", p50=110, active=150, ratio=0.10)],
                                          d0_p50_ms=100)
        self.assertEqual(earliest["winner"], "E02")
        # 并列窗边界 0.05 恰好包含（<=）；0.06 不包含
        boundary = decision.choose_winner([fake("E02", "promote", "9250/100", p50=110, active=200, ratio=0.10),
                                           fake("E03", "promote", "92.45", p50=105, active=100, ratio=0.05)],
                                          d0_p50_ms=100)
        self.assertEqual(boundary["tied"], ["E02", "E03"])
        self.assertEqual(boundary["winner"], "E03")
        outside = decision.choose_winner([fake("E02", "promote", "9250/100", p50=110, active=200, ratio=0.10),
                                          fake("E03", "promote", "92.44", p50=105, active=100, ratio=0.05)],
                                         d0_p50_ms=100)
        self.assertEqual(outside["tied"], ["E02"])
        self.assertEqual(outside["winner"], "E02")
        # 缺时延先测：不猜、不按其他项替代
        needs_latency = decision.choose_winner([fake("E02", "promote", "92.50", p50=110, active=200, ratio=0.10),
                                                fake("E03", "promote", "92.48", p50=None, active=100)],
                                               d0_p50_ms=100)
        self.assertEqual(needs_latency["status"], "needs_latency_measurement")
        self.assertFalse(needs_latency["has_winner"])
        self.assertIsNone(needs_latency["winner"])
        self.assertIn("E03", needs_latency["missing"])
        # 专项、退回、无效都不是合格获胜候选
        special_only = decision.choose_winner([fake("E02", "special", "99"),
                                               fake("E03", "return", "98")])
        self.assertEqual(special_only["status"], "no_winner")
        self.assertEqual(special_only["winner"], "D0")

    def test_ninth_training_refused_and_quota_rules(self):
        eight = [f"E{i:02d}" for i in range(1, 9)]
        # 第九次探索：E09 / 新探索名一律拒绝
        for slot, purpose in (("E09", None), ("new_exploration", "exploration"), ("E08", None)):
            result = decision.authorize_training(slot, eight, purpose=purpose)
            self.assertFalse(result["allowed"])
            self.assertIn(result["code"], ("no_ninth_exploration", "slot_already_started"))
            if slot != "E08":
                self.assertEqual(result["code"], "no_ninth_exploration")
                self.assertIn("拒绝第九次探索", result["reason"])
        self.assertEqual(decision.authorize_training("E08", eight)["code"], "slot_already_started")
        self.assertEqual(decision.authorize_training("E09", eight)["code"], "no_ninth_exploration")
        # 未触发不补：E03–E08 必须 triggered=True；E01/E02 无条件
        seven = eight[:7]
        untriggered = decision.authorize_training("E08", seven)
        self.assertFalse(untriggered["allowed"])
        self.assertEqual(untriggered["code"], "untriggered_slot_not_allowed")
        untriggered_false = decision.authorize_training("E08", seven, triggered=False)
        self.assertEqual(untriggered_false["code"], "untriggered_slot_not_allowed")
        allowed = decision.authorize_training("E08", seven, triggered=True)
        self.assertTrue(allowed["allowed"])
        self.assertEqual(allowed["code"], "ok")
        self.assertEqual(allowed["counts"]["exploration_used"], 7)
        self.assertEqual(allowed["counts"]["full_starts_used"], 7)
        self.assertTrue(decision.authorize_training("E02", ["E01"])["allowed"])
        self.assertEqual(decision.authorize_training("E03", [])["code"], "untriggered_slot_not_allowed")
        # 已占满 8 探索后，确认位/前视位仍可用（各自独立名额，总正式启动≤13）
        self.assertTrue(decision.authorize_training("C01", eight)["allowed"])
        self.assertTrue(decision.authorize_training("C03", eight + ["C01"])["allowed"])
        self.assertTrue(decision.authorize_training("V01", eight)["allowed"])
        self.assertTrue(decision.authorize_training("V02", eight)["allowed"])
        # 确认位上限 3：已用满拒绝
        used_conf = eight + ["C01", "C02", "C03"]
        self.assertEqual(decision.authorize_training("C04", used_conf)["code"],
                         "confirmation_budget_exhausted")
        self.assertEqual(decision.authorize_training("C01", used_conf)["code"], "slot_already_started")
        # 永久前视上限 2
        used_v = eight + ["V01", "V02"]
        self.assertEqual(decision.authorize_training("V03", used_v)["code"],
                         "permanent_front_budget_exhausted")
        # 总名额 13 用满：任何新启动拒绝
        all_used = eight + ["C01", "C02", "C03", "V01", "V02"]
        self.assertEqual(len(all_used), 13)
        for slot, expected in (("E09", "full_start_budget_exhausted"),
                               ("C01", "slot_already_started"),
                               ("V02", "slot_already_started"),
                               ("Z99", "unregistered_slot")):
            result = decision.authorize_training(slot, all_used)
            self.assertFalse(result["allowed"])
            self.assertEqual(result["code"], expected)
        self.assertEqual(decision.authorize_training("E09", all_used)["code"],
                         "full_start_budget_exhausted")
        # 未登记位 / 重复占位
        self.assertEqual(decision.authorize_training("X99", [])["code"], "unregistered_slot")
        # 超出 E01–E08 的探索编号（E09/E10…）都按“无第九次探索”拒绝
        self.assertEqual(decision.authorize_training("E10", ["E01"])["code"], "no_ninth_exploration")
        self.assertEqual(decision.authorize_training("C04", eight)["code"], "unregistered_slot")
        self.assertEqual(decision.authorize_training("V03", eight)["code"], "unregistered_slot")
        self.assertEqual(decision.authorize_training("", [])["code"], "slot_missing")
        # 触发可用 {slot: bool} 映射
        mapping = decision.authorize_training("E08", seven, triggered={"E08": True})
        self.assertTrue(mapping["allowed"])
        # 预算统计只读
        counts = decision.budget_counts(eight + ["C01", "V01"])
        self.assertEqual((counts["exploration_used"], counts["confirmation_used"],
                          counts["permanent_front_used"], counts["full_starts_used"]), (8, 1, 1, 10))
        self.assertEqual(counts["max_full_starts"], 13)
        self.assertFalse(counts["allow_untriggered_fill"])


# ================================================================ 报表、原子写与 CLI
class ReportsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_reporting_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    # ---------- 工具：写文件型评测回执
    def write_eval_dir(self, root, run, role, condition, matrices, *, seed=SEED1, tta=1,
                       head="final", model=None, external="npz", regions=None, extra=None,
                       tokens=TOKENS, scene_frames=SCENE_FRAMES, epoch=None):
        matrices = [np.asarray(m, dtype=np.int64) for m in matrices]
        total = np.zeros((16, 16), dtype=np.int64)
        for matrix in matrices:
            total += matrix
        if epoch is None:
            epoch = 50 if role == "last" else 34
        if model is None:
            model = "D0" if "D0" in run else "F05a"
        out = Path(root) / run / role / f"tta{tta}" / condition / head
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_id": run, "slot": run.split("_")[0], "model": model,
            "treatment": "test_treatment", "train_view": "six", "seed": seed,
            "protocol_hash": "ph_v3_reporting_test", "role": role, "epoch": epoch,
            "condition": condition, "tta": tta, "output_head": head,
            "frames": sum(scene_frames), "scenes": list(tokens),
            "scene_frames": list(scene_frames),
            "overall": {"miou_pct": float(pairing.miou_pct(total))},
            "timing": {"mean_ms": 11.0}, "peak_gpu_bytes": 1073741824,
            "weight_hash": "wh_" + run, "tta_pipelines": [{"name": "identity"}] if tta == 1 else None,
        }
        if external == "npz":
            np.savez_compressed(out / "scene_confusion.npz", scenes=np.array(tokens),
                                matrices=np.stack(matrices), scene_frames=np.array(scene_frames))
            summary["scene_confusion_path"] = "scene_confusion.npz"
        elif external == "npz_flat":
            np.savez_compressed(out / "scene_confusion.npz", scenes=np.array(tokens),
                                matrices=np.stack(matrices).reshape(len(matrices), 256),
                                scene_frames=np.array(scene_frames))
            summary["scene_confusion_path"] = "scene_confusion.npz"
        elif external == "json":
            (out / "scene_matrices.json").write_text(json.dumps({
                "scenes": list(tokens),
                "matrices": [[m.tolist() for m in matrices]][0],
            }, ensure_ascii=False), encoding="utf-8")
            summary["scene_matrix_path"] = "scene_matrices.json"
        elif external == "embedded":
            summary["scene_confusion"] = {token: m.reshape(-1).tolist()
                                          for token, m in zip(tokens, matrices)}
        elif external == "none":
            pass
        else:
            raise ValueError(external)
        if regions is not None:
            summary["regions"] = {name: np.asarray(value, dtype=np.int64).tolist()
                                  for name, value in regions.items()}
        if extra:
            summary.update(extra)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        return out / "summary.json"

    def candidate_files(self, root, *, seed=SEED1, last_k=20, best_k=6):
        files = []
        for role, k in (("last", last_k), ("best", best_k)):
            matrices = [template_matrix(k) for _ in range(150)]
            files.append(self.write_eval_dir(root, "E02_F05a-V3", role, "clean", matrices,
                                             seed=seed, model="F05a-V3"))
        for condition, k in (("only_front", 30), ("none", -10)):
            files.append(self.write_eval_dir(root, "E02_F05a-V3", "last", condition,
                                             [template_matrix(k) for _ in range(150)],
                                             seed=seed, model="F05a-V3"))
            files.append(self.write_eval_dir(root, "E02_F05a-V3", "best", condition,
                                             [template_matrix(k - 4) for _ in range(150)],
                                             seed=seed, model="F05a-V3"))
        return files

    def reference_files(self, root, *, seed=SEED1):
        files = []
        for role in ("last", "best"):
            files.append(self.write_eval_dir(root, "E01_D0-V3", role, "clean",
                                             [template_matrix(0) for _ in range(150)],
                                             seed=seed, model="D0-V3"))
        for condition in ("only_front", "none"):
            for role in ("last", "best"):
                files.append(self.write_eval_dir(root, "E01_D0-V3", role, condition,
                                                 [template_matrix(0) for _ in range(150)],
                                                 seed=seed, model="D0-V3"))
        return files

    # ---------- ingest
    def test_ingest_variants_preserve_raw_order_int64_and_validate(self):
        # 原始场景行序故意不是字典序：反转；结果必须原样保留，不得排序。
        raw_tokens = tuple(reversed(TOKENS))
        raw_frames = tuple(reversed(SCENE_FRAMES))
        matrices = [template_matrix(index % 7) for index in range(150)]
        for external in ("embedded", "npz", "npz_flat", "json", "none"):
            with self.subTest(external=external):
                path = self.write_eval_dir(self.tmp / external, "E02_F05a-V3", "last", "clean",
                                           matrices, external=external, tokens=raw_tokens,
                                           scene_frames=raw_frames, regions=None)
                extra_arg = None
                if external == "none":
                    extra_arg = self.tmp / external / "E02_F05a-V3" / "last" / "tta1" / "clean" / "final" / "scene_confusion.npz"
                    # 文件不存在，验证缺矩阵报错
                    with self.assertRaises(reports.IngestError):
                        reports.ingest_eval_summary(path)
                    continue
                record = reports.ingest_eval_summary(path)
                self.assertEqual(record.run_id, "E02_F05a-V3")
                self.assertEqual(record.role, "last")
                self.assertEqual(record.condition, "clean")
                self.assertEqual(record.tta, 1)
                self.assertEqual(record.head, "final")
                self.assertEqual(record.seed, SEED1)
                self.assertEqual(record.epoch, 50)
                self.assertEqual(record.frames, 6019)
                self.assertEqual(record.scene_ids, raw_tokens)
                self.assertEqual(record.scene_frames, raw_frames)
                self.assertEqual(len(record.scene_matrices), 150)
                for token, expected in zip(raw_tokens, matrices):
                    index = list(raw_tokens).index(token)
                    got = record.scene_matrices[index]
                    self.assertEqual(got.dtype, np.int64)
                    self.assertTrue(np.array_equal(got, expected))
                self.assertEqual(record.matrix.dtype, np.int64)
                self.assertTrue(np.array_equal(record.matrix, sum(matrices)))
                self.assertEqual(record.miou_exact, pairing.miou_fraction(sum(matrices)))
                self.assertEqual(record.metrics["labelled_points"], int(sum(m.sum() for m in matrices)))
        # 外部 scene_matrix 参数（摘要不内嵌/不写路径）
        matrices2 = [template_matrix(3) for _ in range(150)]
        path = self.write_eval_dir(self.tmp / "external", "E02_F05a-V3", "last", "clean",
                                   matrices2, external="none", tokens=raw_tokens,
                                   scene_frames=raw_frames)
        npz_path = self.tmp / "external_matrices.npz"
        np.savez_compressed(npz_path, scenes=np.array(raw_tokens), matrices=np.stack(matrices2))
        record = reports.ingest_eval_summary(path, scene_matrix=npz_path)
        self.assertEqual(record.scene_ids, raw_tokens)
        self.assertTrue(np.array_equal(record.matrix, sum(matrices2)))
        # 多个来源一致才接受；不一致报错
        record2 = reports.ingest_eval_summary(path, scene_matrix={"scenes": list(raw_tokens),
                                                                    "matrices": [m.tolist() for m in matrices2]})
        self.assertEqual(record2.scene_ids, raw_tokens)
        bad_matrix = np.stack(matrices2)
        bad_matrix[0, 0, 0] += 1
        with self.assertRaises(reports.IngestError):
            reports.ingest_eval_summary(path, scene_matrix={"scenes": list(raw_tokens),
                                                              "matrices": bad_matrix.tolist()})
        # 显式 role/tta 参数可覆盖缺失；冲突则报错
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary.pop("role")
        summary["scene_confusion_path"] = str(npz_path)
        summary["scenes"] = None
        summary["scene_frames"] = None
        record3 = reports.ingest_eval_summary(summary, role="last")
        self.assertEqual(record3.role, "last")
        self.assertEqual(record3.scene_ids, raw_tokens)
        with self.assertRaises(reports.IngestError):
            reports.ingest_eval_summary(summary, role="last", tta=10)

    def test_ingest_real_v3_evaluate_shape_v3_weight_and_dual_head(self):
        # 与当前融合 evaluate.py 实际回执同形：无顶层 seed/model/protocol_hash；
        # 身份在顶层 v3_weight（checkpoint.validate_weight_for_eval 返回）与 protocol.v3；
        # scenes 是整数计数，scene_confusion 是 token->256 字典；无 scene_frames/regions。
        tokens = list(TOKENS)
        fused_mats = [template_matrix(0) for _ in range(150)]
        point_mats = [template_matrix(20) for _ in range(150)]
        fused_total = sum(fused_mats)
        point_total = sum(point_mats)
        fused_map = {token: matrix.reshape(-1).tolist()
                     for token, matrix in zip(tokens, fused_mats)}
        point_map = {token: matrix.reshape(-1).tolist()
                     for token, matrix in zip(tokens, point_mats)}
        weight_meta = {
            "schema": "v3_weight", "role": "last", "epoch": 50, "seed": SEED1,
            "model": "F05a-V3", "family": "fusion", "treatment": "f05a_v3",
            "train_view": "six", "protocol_hash": "ph_real_v3", "run_id": "E02_F05a-V3",
            "slot": "E02", "tta": 1, "weight_hash": "wh_real",
            "weight": "runs/v3/E02_F05a-V3/model/model_last.pth",
        }
        summary = {
            "condition": "clean", "weight": "runs/v3/E02_F05a-V3/model/model_last.pth",
            "frames": 6019, "test_aug_count": 1, "tta": 1, "tta_pipelines": [{"name": "identity"}],
            "best_epoch": 34, "epoch": 50, "role": "last", "weight_role": "last",
            "v3_weight": weight_meta, "run_id": "E02_F05a-V3", "protocol_id": "v3_e02",
            "head": "fused",
            "outputs": {
                "fused": {"overall": {"miou_pct": float(pairing.miou_pct(fused_total)),
                                      "macc_pct": 1.0}},
                "point_head": {"overall": {"miou_pct": float(pairing.miou_pct(point_total)),
                                           "macc_pct": 1.0}},
            },
            "scenes": 150, "scene_confusion": fused_map,
            "scene_confusion_point_head": point_map,
            "timing": {"frames": 6019, "mean_ms": 11.0}, "peak_gpu_bytes": 123,
            "protocol": {"id": "v3_e02", "protocol": {"seed": SEED1, "dino": "dinov2"},
                         "v3": {"run_id": "E02_F05a-V3", "seed": SEED1,
                                "data_manifest_hash": "dm_hash", "protocol_hash": "ph_real_v3",
                                "model": "F05a-V3", "treatment": "f05a_v3", "train_view": "six",
                                "slot": "E02"}},
        }
        fused = reports.ingest_eval_summary(summary)
        self.assertEqual(fused.head, "fused")
        self.assertEqual(fused.role, "last")
        self.assertEqual(fused.seed, SEED1)
        self.assertEqual(fused.epoch, 50)
        self.assertEqual(fused.protocol_hash, "ph_real_v3")
        self.assertEqual(fused.data_manifest_hash, "dm_hash")
        self.assertEqual((fused.model, fused.treatment, fused.train_view, fused.slot),
                         ("F05a-V3", "f05a_v3", "six", "E02"))
        self.assertEqual(fused.weight_hash, "wh_real")
        self.assertEqual(fused.scene_ids, TOKENS)
        self.assertIsNone(fused.scene_frames)
        self.assertIsNone(fused.regions)
        self.assertTrue(np.array_equal(fused.matrix, fused_total))
        # 显式 head=point_head：优先取 scene_confusion_point_head 并用 outputs.point_head.overall 复算核对
        point = reports.ingest_eval_summary(summary, head="point_head")
        self.assertEqual(point.head, "point_head")
        self.assertTrue(np.array_equal(point.matrix, point_total))
        self.assertEqual(point.miou_exact, pairing.miou_fraction(point_total))
        # 顶层 role 缺失时回退 v3_weight.role
        no_role = {key: value for key, value in summary.items() if key not in ("role", "weight_role")}
        self.assertEqual(reports.ingest_eval_summary(no_role).role, "last")
        # 若 head=point_head 却拿融合 overall 核对 → 复算不一致，拒绝混用
        bad = copy.deepcopy(summary)
        bad["outputs"]["point_head"]["overall"]["miou_pct"] = float(pairing.miou_pct(fused_total))
        with self.assertRaises(reports.IngestError):
            reports.ingest_eval_summary(bad, head="point_head")
        # 两份真实形回执可组成 decision 的干净 bundle（仅核对身份/decision 入口，不在此重复完整 T10）
        self.assertEqual(fused.protocol_hash, point.protocol_hash)

    def test_ingest_t0_new_evaluate_shape(self):
        # 纯点 PTv3 evaluate.py 真实回执同形：tta 是 tta_info 映射；场景矩阵在 scene.confusion；
        # 逐场景帧数在 scene.frame_count；指标摊平在顶层 miou_pct；无顶层 head（目录主头 main）。
        tokens = list(TOKENS)
        matrices = [template_matrix(0) for _ in range(150)]
        total = sum(matrices)
        frames_map = {token: frames for token, frames in zip(tokens, SCENE_FRAMES)}
        summary = {
            "schema": "ptv3_base_eval_v1", "status": "completed", "treatment": "t0_new",
            "role": "last", "weight_role": "last", "epoch": 50,
            "v3_weight": {"role": "last", "epoch": 50, "seed": SEED1, "model": "T0-new",
                          "family": "ptv3_base", "treatment": "t0_new", "train_view": "none",
                          "protocol_hash": "ph_t0", "run_id": "C03_T0new", "slot": "C03",
                          "tta": 1, "weight_hash": "wh_t0"},
            "weight": "runs/v3/C03_T0new/model/model_last.pth",
            "protocol": {"id": "v3_c03", "validation_frames": 6019},
            "frames": 6019, "batch_size": 1, "subset": False, "condition": "none",
            "miou_pct": float(pairing.miou_pct(total)), "macc_pct": 90.0, "oa_pct": 99.0,
            "per_class": [],
            "scene": {"scenes": 150, "source": "scene", "frame_count": frames_map,
                      "confusion": {token: matrix.reshape(-1).tolist()
                                    for token, matrix in zip(tokens, matrices)}},
            "test_aug_count": 1,
            "tta": {"test_aug_count": 1, "tta_groups": [], "tta_spec_verified": True},
            "timing": {"frames": 6019}, "peak_gpu_bytes": 100,
        }
        record = reports.ingest_eval_summary(summary)
        self.assertEqual((record.run_id, record.role, record.seed, record.epoch),
                         ("C03_T0new", "last", SEED1, 50))
        self.assertEqual((record.condition, record.head, record.model, record.treatment,
                          record.train_view, record.slot),
                         ("none", "main", "T0-new", "t0_new", "none", "C03"))
        self.assertEqual(record.protocol_hash, "ph_t0")
        self.assertEqual(record.weight_hash, "wh_t0")
        self.assertEqual(record.tta, 1)
        self.assertEqual(record.frames, 6019)
        self.assertEqual(record.scene_ids, TOKENS)
        self.assertEqual(record.scene_frames, SCENE_FRAMES)
        self.assertTrue(np.array_equal(record.matrix, total))
        # TTA=10：(tta_info.test_aug_count=10, tta_groups 长度 10) 被正确识别
        tta10 = copy.deepcopy(summary)
        tta10["test_aug_count"] = 10
        tta10["tta"] = {"test_aug_count": 10, "tta_groups": [{"group": i} for i in range(10)],
                        "tta_spec_verified": True}
        self.assertEqual(reports.ingest_eval_summary(tta10).tta, 10)
        # best 角色 TTA=10 仍拒绝
        tta10_best = copy.deepcopy(tta10)
        tta10_best["role"] = "best"
        tta10_best["v3_weight"]["role"] = "best"
        with self.assertRaises(reports.IngestError):
            reports.ingest_eval_summary(tta10_best)
        # 顶层 miou_pct 与矩阵复算不一致 → 拒绝
        bad = copy.deepcopy(summary)
        bad["miou_pct"] = 99.0
        with self.assertRaises(reports.IngestError):
            reports.ingest_eval_summary(bad)

    def test_ingest_rejects_bad_receipts(self):
        base_matrices = [template_matrix(0) for _ in range(150)]

        def path_for(name, matrices=None, **kwargs):
            return self.write_eval_dir(self.tmp / name, "E02_F05a-V3", kwargs.pop("role", "last"),
                                       kwargs.pop("condition", "clean"),
                                       base_matrices if matrices is None else matrices, **kwargs)

        good = path_for("good")
        raw = json.loads(good.read_text(encoding="utf-8"))
        base_dir = good.parent
        # 内存中改写的摘要改用内嵌矩阵，避免相对路径解析到 cwd。
        raw["scene_confusion"] = {token: matrix.reshape(-1).tolist()
                                  for token, matrix in zip(TOKENS, base_matrices)}
        raw.pop("scene_confusion_path", None)

        def summary_with(**changes):
            copy_raw = copy.deepcopy(raw)
            copy_raw.update(changes)
            return copy_raw

        def assert_rejected(name, summary, needle=None, **kwargs):
            with self.subTest(case=name):
                with self.assertRaises(reports.IngestError) as caught:
                    reports.ingest_eval_summary(summary, **kwargs)
                if needle:
                    self.assertIn(needle, str(caught.exception))

        # role 缺失 / resume / 非法；seed 缺失/非法；epoch 角色不符
        broken = summary_with()
        broken.pop("role")
        assert_rejected("role_missing", broken, "role")
        assert_rejected("role_resume", summary_with(role="resume"), "resume")
        assert_rejected("role_other", summary_with(role="both"), "last/best")
        broken = summary_with()
        broken.pop("seed")
        broken["protocol"] = {"protocol": {"seed": None}}
        broken["protocol"] = {"train": {}}
        assert_rejected("seed_missing", broken, "seed")
        assert_rejected("seed_not_allowed", summary_with(seed=24549502), "24549502")
        assert_rejected("epoch_last_not_50", summary_with(epoch=49), "50")
        assert_rejected("epoch_best_over_50", summary_with(role="best", epoch=51), "1..50")
        # tta 非法 / best TTA10 / 与参数冲突 / pipelines 数量不符
        assert_rejected("tta_2", summary_with(tta=2), "tta")
        assert_rejected("tta_missing", {k: v for k, v in raw.items() if k not in ("tta", "test_aug_count")}, "tta")
        assert_rejected("tta10_best", summary_with(role="best", tta=10), "TTA=10")
        assert_rejected("tta_conflict", raw, "冲突", tta=10)
        assert_rejected("tta_pipelines_len", summary_with(tta=10, test_aug_count=10,
                                                         tta_pipelines=[{"x": 1}]), "tta_pipelines")
        # 少帧 / 少场景 / 帧数与逐场景不一致
        assert_rejected("frames_6000", summary_with(frames=6000, scene_frames=[40] * 150), "6019")
        short_tokens = list(TOKENS[:149])
        short_frames = list(SCENE_FRAMES[:149])
        short_conf = {token: raw["scene_confusion"][token] for token in short_tokens}
        assert_rejected("scenes_149", summary_with(
            scenes=short_tokens, scene_frames=short_frames, scene_confusion=short_conf,
            frames=sum(short_frames)), "150")
        assert_rejected("frames_sum_mismatch", summary_with(scene_frames=[41] * 150), "逐场景帧数")
        # overall 与矩阵复算不一致 / 非有限
        assert_rejected("overall_mismatch", summary_with(overall={"miou_pct": 99.0}), "不一致")
        assert_rejected("overall_nonfinite", summary_with(overall={"miou_pct": float("nan")}), "非有限")
        assert_rejected("overall_finite_false", summary_with(overall={"miou_pct": raw["overall"]["miou_pct"], "finite": False}), "finite")
        # 场景 token 行序不一致 / 重复 / 缺矩阵 / 缺 token
        swapped = dict(reversed(list(raw["scene_confusion"].items())))
        assert_rejected("row_order_mismatch", summary_with(scene_confusion=swapped), "行序")
        tokens_dup = list(TOKENS)
        tokens_dup[1] = tokens_dup[0]
        dup_conf = {"scenes": tokens_dup,
                    "matrices": [matrix.tolist() for matrix in base_matrices]}
        assert_rejected("duplicate_scene", summary_with(
            scenes=tokens_dup, scene_frames=list(SCENE_FRAMES), scene_confusion=dup_conf), "重复")
        no_matrix = {k: v for k, v in raw.items()
                     if k not in ("scene_confusion", "scene_confusion_path")}
        assert_rejected("missing_matrices", no_matrix, "混淆矩阵")
        no_tokens = {k: v for k, v in raw.items() if k not in ("scenes", "scene_ids")}
        no_tokens["scene_confusion"] = {token: value for token, value in raw["scene_confusion"].items()}
        # 仅有 dict 时 token 可从键获得，应合法
        ok = reports.ingest_eval_summary(no_tokens)
        self.assertEqual(ok.scene_ids, TOKENS)
        # 浮点/负数/形状不符矩阵
        float_conf = copy.deepcopy(raw["scene_confusion"])
        float_conf[TOKENS[0]] = [0.0] * 256
        assert_rejected("float_matrix", summary_with(scene_confusion=float_conf), "整数")
        bad = copy.deepcopy(raw["scene_confusion"])
        bad[TOKENS[0]] = [0] * 256
        bad[TOKENS[0]][0] = -1
        assert_rejected("negative_matrix", summary_with(scene_confusion=bad), "负计数")
        short_conf = {token: value[:-1] for token, value in raw["scene_confusion"].items()}
        assert_rejected("short_matrix", summary_with(scene_confusion=short_conf), "形状")
        # 固定区不相加等于全场 / 缺区
        front = np.zeros((16, 16), dtype=np.int64)
        assert_rejected("regions_missing", raw, "regions", regions={"front": front.tolist(),
                                                                    "other": front.tolist()})
        assert_rejected("regions_undercount", raw, "相加不等于全场",
                        regions={"front": front.tolist(), "other": front.tolist(),
                                 "outside": front.tolist()})
        # JSON 里的 NaN/Infinity 常量直接拒绝（从文件读取）
        text = good.read_text(encoding="utf-8").replace('"mean_ms": 11.0', '"mean_ms": NaN')
        bad_path = base_dir / "bad_nan.json"
        bad_path.write_text(text, encoding="utf-8")
        with self.assertRaises(reports.IngestError):
            reports.ingest_eval_summary(bad_path)

    def test_ingest_validates_regions_and_build_regions_recomputes_non_front_with_t0new(self):
        # 设计三个互斥区矩阵；非前视 = other+outside 相加后重算（不等于区域 mIoU 平均）。
        def build_regions(scale=1):
            front = np.zeros((16, 16), dtype=np.int64)
            front[0, 0] = 100 * scale
            other = np.zeros((16, 16), dtype=np.int64)
            other[0, 0] = 50 * scale
            other[0, 1] = 50 * scale
            outside = np.zeros((16, 16), dtype=np.int64)
            outside[0, 0] = 75 * scale
            outside[0, 1] = 225 * scale
            return {"front": front, "other": other, "outside": outside}

        def full_of(regions):
            return regions["front"] + regions["other"] + regions["outside"]

        # 每个场景矩阵/区域矩阵相同，聚合=150×单场景；回执里的 regions 是聚合后的整数矩阵。
        cand_base = build_regions(1)
        cand_full = full_of(cand_base)
        ref_base = build_regions(1)
        ref_base["other"] = np.zeros((16, 16), dtype=np.int64)
        ref_base["other"][0, 0] = 60
        ref_base["other"][0, 1] = 40
        ref_full = full_of(ref_base)
        t0_base = {"front": np.zeros((16, 16), dtype=np.int64),
                   "other": np.zeros((16, 16), dtype=np.int64),
                   "outside": np.zeros((16, 16), dtype=np.int64)}
        t0_base["front"][0, 0] = 500
        t0_full = full_of(t0_base)
        cand_regions = {name: value * 150 for name, value in cand_base.items()}
        ref_regions = {name: value * 150 for name, value in ref_base.items()}
        t0_regions = {name: value * 150 for name, value in t0_base.items()}
        for name in ("front", "other", "outside"):
            self.assertTrue(np.array_equal((cand_regions["front"] + cand_regions["other"]
                                            + cand_regions["outside"]),
                                           150 * cand_full))
        cand_last = eval_record("E02_F05a-V3", "last", "clean", [cand_full] * 150,
                                regions=cand_regions, model="F05a-V3")
        cand_best = eval_record("E02_F05a-V3", "best", "clean", [cand_full] * 150,
                                regions=cand_regions, model="F05a-V3")
        ref_last = eval_record("E01_D0-V3", "last", "clean", [ref_full] * 150,
                               regions=ref_regions, model="D0-V3")
        ref_best = eval_record("E01_D0-V3", "best", "clean", [ref_full] * 150,
                               regions=ref_regions, model="D0-V3")
        t0_last = eval_record("C03_T0new", "last", "clean", [t0_full] * 150,
                              regions=t0_regions, model="T0new")
        self.assertEqual(cand_last.metrics["miou_pct"], 2.8125)
        self.assertEqual(ref_last.metrics["miou_pct"], 2.9375)
        rows = reports.build_regions_rows([cand_last, cand_best], [ref_last, ref_best], [],
                                          [t0_last])
        self.assertEqual(len(rows), 2 * 5)   # 两角色 × (all/front/other/outside/non_front)
        index = {(row["role"], row["region"]): row for row in rows}
        # 逐区绝对 mIoU（单帧与聚合比例相同）
        expected = {"all": 2.8125, "front": 6.25, "other": 3.125, "outside": 1.5625,
                    "non_front": 100 / 16 * 0.3125}
        for region, value in expected.items():
            row = index[("last", region)]
            self.assertAlmostEqual(row["miou_pct"], value, places=12, msg=region)
            base_points = {"all": 500, "front": 100, "other": 100, "outside": 300,
                           "non_front": 400}[region]
            self.assertEqual(row["labelled_points"], 150 * base_points)
            self.assertEqual(row["exclusive"], region in ("all", "front", "other", "outside"))
            self.assertEqual(row["derived"], region == "non_front")
            self.assertEqual(row["scenes"], 150)
            self.assertEqual(row["t0new_run_id"], "C03_T0new")
        # 非前视必须是相加后重算，不是两区 mIoU 平均
        avg_other_outside = (index[("last", "other")]["miou_pct"] + index[("last", "outside")]["miou_pct"]) / 2
        self.assertAlmostEqual(avg_other_outside, 2.34375, places=12)
        self.assertAlmostEqual(index[("last", "non_front")]["miou_pct"], 1.953125, places=12)
        self.assertNotAlmostEqual(index[("last", "non_front")]["miou_pct"], avg_other_outside)
        self.assertEqual(index[("last", "front")]["delta_vs_reference_pp"], 0.0)
        self.assertAlmostEqual(index[("last", "all")]["delta_vs_reference_pp"], -0.125, places=12)
        self.assertAlmostEqual(index[("last", "non_front")]["delta_vs_reference_pp"],
                               (100 / 16) * (0.3125 - 0.3375), places=12)
        # T0-new 仅 s1 对照：给候选加 s2 记录时，s2 行 delta_vs_t0new 为 None
        cand_s2 = eval_record("E02_F05a-V3", "last", "clean", [cand_full] * 150,
                              seed=SEED2, regions=cand_regions, model="F05a-V3")
        rows2 = reports.build_regions_rows([cand_last, cand_s2], [ref_last], [], [t0_last])
        s2_rows = [row for row in rows2 if row["seed"] == SEED2]
        self.assertTrue(s2_rows)
        self.assertTrue(all(row["delta_vs_t0new_pp"] is None for row in s2_rows))
        s1_rows = [row for row in rows2 if row["seed"] == SEED1]
        self.assertTrue(all(row["t0new_run_id"] == "C03_T0new" for row in s1_rows))
        # build_reports/CLI 的 regions 覆盖：字符串键或元组键附上固定区；不等于全场则拒绝
        plain = eval_record("E02_F05a-V3", "last", "clean", [cand_full] * 150, model="F05a-V3")
        self.assertIsNone(plain.regions)
        key_tuple = ("E02_F05a-V3", "last", 1, "clean", "final")
        key_text = "E02_F05a-V3|last|tta1|clean|final"
        attached = reports.apply_region_overrides([plain], {key_text: cand_regions})
        self.assertIsNotNone(attached[0].regions)
        self.assertTrue(np.array_equal(attached[0].regions["front"], cand_regions["front"]))
        region_rows = reports.build_regions_rows(attached, [ref_last], [], [t0_last])
        got = {(row["role"], row["region"]): row for row in region_rows}
        self.assertAlmostEqual(got[("last", "non_front")]["miou_pct"], 1.953125, places=12)
        self.assertEqual(got[("last", "all")]["labelled_points"], 150 * 500)
        attached_tuple = reports.apply_region_overrides(
            [plain], {key_tuple: {"regions": {"front": cand_regions["front"],
                                               "other": cand_regions["other"],
                                               "outside": cand_regions["outside"]}}})
        self.assertTrue(np.array_equal(attached_tuple[0].regions["outside"], cand_regions["outside"]))
        with self.assertRaises(reports.ReportError):
            reports.apply_region_overrides([plain], {key_text: {"front": cand_regions["front"],
                                                                 "other": cand_regions["other"],
                                                                 "outside": np.zeros((16, 16), dtype=np.int64)}})
        # T0-new 用 s2 → build_reports 直接拒绝（在决策前校验）
        t0_bad = eval_record("C03_T0new", "last", "clean", [t0_full] * 150, seed=SEED2,
                             regions=t0_regions, model="T0new")
        with self.assertRaises(reports.ReportError):
            reports.build_reports([cand_last, cand_best], [ref_last, ref_best],
                                  t0new=[t0_bad], output_root=self.tmp / "bad_t0", allow_partial=False)

    # ---------- CSV / 原子写
    def test_csv_format_and_atomic_write_discipline(self):
        self.assertEqual(reports.csv_cell(None), "")
        self.assertEqual(reports.csv_cell(True), "true")
        self.assertEqual(reports.csv_cell(False), "false")
        self.assertEqual(reports.csv_cell(np.bool_(True)), "true")
        self.assertEqual(reports.csv_cell(3), "3")
        self.assertEqual(reports.csv_cell(np.int64(7)), "7")
        self.assertEqual(reports.csv_cell(0.2), "0.2")
        self.assertEqual(reports.csv_cell(-0.0), "0")
        self.assertEqual(reports.csv_cell(float("nan")), "") if False else None
        for bad in (float("nan"), float("inf"), float("-inf"), np.float32("nan")):
            with self.assertRaises(reports.ReportError):
                reports.csv_cell(bad)
        text = reports.csv_text(("a", "b", "c"), [{"a": None, "b": True, "c": 0.25},
                                                  {"a": "x,y", "b": False, "c": None}])
        self.assertEqual(text, 'a,b,c\n,true,0.25\n"x,y",false,\n')
        root = self.tmp / "atomic"
        root.mkdir()
        target = root / "file.txt"
        size = reports.atomic_write_text(target, "第一版\n")
        self.assertEqual(size, len("第一版\n".encode("utf-8")))
        self.assertEqual(target.read_text(encoding="utf-8"), "第一版\n")
        self.assertEqual([p.name for p in root.iterdir()], ["file.txt"])
        # 写入失败（模拟 os.replace 失败）不破坏旧文件、不遗留临时文件
        with mock.patch("experiments.v3.reports.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                reports.atomic_write_text(target, "第二版\n")
        self.assertEqual(target.read_text(encoding="utf-8"), "第一版\n")
        self.assertEqual([p.name for p in root.iterdir()], ["file.txt"])
        # 非有限 JSON 拒绝写出，旧文件不变
        with self.assertRaises(reports.ReportError):
            reports.atomic_write_json(target, {"x": float("nan")})
        self.assertEqual(target.read_text(encoding="utf-8"), "第一版\n")
        # 嵌套 numpy/非有限也拒绝
        with self.assertRaises(reports.ReportError):
            reports.atomic_write_json(target, {"x": [np.float32("inf")]})
        self.assertEqual([p.name for p in root.iterdir()], ["file.txt"])
        reports.atomic_write_json(target, {"x": np.int64(3), "ok": True})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"x": 3, "ok": True})
        self.assertEqual([p.name for p in root.iterdir()], ["file.txt"])
        # CSV 原子写无 NaN
        csv_path = root / "t.csv"
        reports.atomic_write_csv(csv_path, ("a", "b"), [{"a": 1, "b": None}])
        self.assertEqual(csv_path.read_text(encoding="utf-8"), "a,b\n1,\n")
        with self.assertRaises(reports.ReportError):
            reports.atomic_write_csv(csv_path, ("a",), [{"a": float("nan")}])
        self.assertEqual(csv_path.read_text(encoding="utf-8"), "a,b\n1,\n")

    def test_report_output_dir_layout_and_validation(self):
        root = self.tmp / "reports_root"
        base = reports.report_output_dir(root, run_id="E02_F05a-V3", role="last", tta=1,
                                         condition="clean", head="final")
        self.assertEqual(base, root / "E02_F05a-V3" / "last" / "tta1" / "clean" / "final")
        paths = {
            reports.report_output_dir(root, run_id="E02_F05a-V3", role="last", tta=1,
                                      condition="clean", head="final"),
            reports.report_output_dir(root, run_id="E02_F05a-V3", role="best", tta=1,
                                      condition="clean", head="final"),
            reports.report_output_dir(root, run_id="E02_F05a-V3", role="last", tta=10,
                                      condition="clean", head="final"),
            reports.report_output_dir(root, run_id="E02_F05a-V3", role="last", tta=1,
                                      condition="only_front", head="final"),
            reports.report_output_dir(root, run_id="E02_F05a-V3", role="last", tta=1,
                                      condition="clean", head="point_head"),
            reports.report_output_dir(root, run_id="E03_F01a-V3", role="last", tta=1,
                                      condition="clean", head="final"),
        }
        self.assertEqual(len(paths), 6)
        for bad_role in ("both", "resume", ""):
            with self.assertRaises(reports.ReportError):
                reports.report_output_dir(root, run_id="E02", role=bad_role, tta=1,
                                          condition="clean", head="final")
        with self.assertRaises(reports.ReportError):
            reports.report_output_dir(root, run_id="E02", role="best", tta=10,
                                      condition="clean", head="final")
        for tta in (0, 2, "x"):
            with self.assertRaises(reports.ReportError):
                reports.report_output_dir(root, run_id="E02", role="last", tta=tta,
                                          condition="clean", head="final")
        for kwargs in ({"run_id": "../escape"}, {"run_id": "a/b"}, {"condition": ".."},
                       {"head": "a\\b"}, {"head": ""}):
            params = dict(run_id="E02", role="last", tta=1, condition="clean", head="final")
            params.update(kwargs)
            with self.assertRaises(reports.ReportError):
                reports.report_output_dir(root, **params)

    # ---------- 同点配对 -> transitions
    def test_transitions_top5_harm_protected_and_rates(self):
        truth = []
        ref_pred = []
        cand_pred = []
        for class_index in range(16):
            truth += [class_index] * 20
            if class_index < 8:
                ref_pred += [class_index] * 10 + [(class_index + 1) % 16] * 10
                cand_pred += [class_index] * 18 + [(class_index + 1) % 16] * 2
            else:
                ref_pred += [class_index] * 10 + [(class_index + 1) % 16] * 10
                cand_pred += [class_index] * 2 + [(class_index + 1) % 16] * 18
        n = len(truth)
        raw6 = np.zeros((n, 6), dtype=bool)
        raw6[:, 0] = True  # 全前视：front=all，other/outside=0；仍输出四个互斥分区
        ref = frame_payload(truth, ref_pred, raw6=raw6)
        cand = frame_payload(truth, cand_pred, raw6=raw6.copy())
        pair = pairing.pair_frame_predictions(ref, cand, max_examples=0)
        self.assertEqual(pair["counts"]["valid"], 320)
        entries = [{"pair_id": "E02_vs_D0_last_clean", "pair_kind": "candidate_vs_reference",
                    "candidate_run_id": "E02_F05a-V3", "reference_run_id": "E01_D0-V3",
                    "role": "last", "tta": 1, "condition": "clean", "head": "final",
                    "pair": pair}]
        rows = reports.build_transitions_rows(entries)
        self.assertEqual(len(rows), 4 * 16)   # all/front/other/outside × 16 类
        self.assertEqual({row["partition"] for row in rows}, {"all", "front", "other", "outside"})
        all_rows = {row["class_name"]: row for row in rows if row["partition"] == "all"}
        # 四格逐类：cc+wc+cw+ww=20 且与配对 by_class 一致
        for class_index, name in enumerate(CLASS_NAMES):
            row = all_rows[name]
            source = pair["partitions"]["all"]["by_class"][class_index]
            self.assertEqual((row["cc"], row["wc"], row["cw"], row["ww"]),
                             (source["cc"], source["wc"], source["cw"], source["ww"]))
            self.assertEqual(row["valid"], 20)
            self.assertEqual(row["net"], row["wc"] - row["cw"])
            self.assertEqual(row["cc"] + row["wc"] + row["cw"] + row["ww"], row["valid"])
            self.assertAlmostEqual(row["rescue_rate"], row["wc"] / (row["wc"] + row["ww"]))
            self.assertAlmostEqual(row["harm_rate"], row["cw"] / (row["cc"] + row["cw"]))
        # 前五受益：positive Δ 中最高 5 个；前五受损：negative Δ 中最低 5 个
        expected_benefit = {"bicycle", "bus", "car", "construction_vehicle", "motorcycle"}
        expected_harm = {"truck", "driveable_surface", "other_flat", "sidewalk", "terrain"}
        got_benefit = {row["class_name"] for row in rows
                       if row["partition"] == "all" and row["is_top5_benefit"]}
        got_harm = {row["class_name"] for row in rows
                    if row["partition"] == "all" and row["is_top5_harm"]}
        self.assertEqual(got_benefit, expected_benefit)
        self.assertEqual(got_harm, expected_harm)
        for name, row in all_rows.items():
            self.assertEqual(row["benefit_rank"] is not None, name in expected_benefit)
            self.assertEqual(row["harm_rank"] is not None, name in expected_harm)
            if name in expected_benefit:
                self.assertGreater(row["delta_iou_pp"], 0)
                self.assertIn("top5_benefit", row["highlight"])
            if name in expected_harm:
                self.assertLess(row["delta_iou_pp"], 0)
                self.assertIn("top5_harm", row["highlight"])
            # 重点类逐行标明，即使不在前五
            self.assertEqual(row["is_protected"], name in PROTECTED)
        self.assertIn(";protected", all_rows["truck"]["highlight"])
        self.assertEqual(all_rows["pedestrian"]["highlight"], "protected")
        self.assertEqual(all_rows["barrier"]["highlight"], "other")
        self.assertFalse(all_rows["barrier"]["is_top5_benefit"])  # Δ>0 但排第 6
        # 其他分区：全前视下 front 与 all 相同；other/outside 全零 → 比率 null、不误标受益
        front_rows = {row["class_name"]: row for row in rows if row["partition"] == "front"}
        for name, row in front_rows.items():
            self.assertEqual(row["delta_iou_pp"], all_rows[name]["delta_iou_pp"])
        other_rows = [row for row in rows if row["partition"] == "other"]
        self.assertTrue(all(row["valid"] == 0 for row in other_rows))
        self.assertTrue(all(row["rescue_rate"] is None and row["harm_rate"] is None
                            and row["delta_iou_pp"] is None for row in other_rows))
        self.assertTrue(all(not row["is_top5_benefit"] and not row["is_top5_harm"]
                            for row in other_rows))
        # 输入校验：缺身份/重复 pair_id/非配对结构被拒
        with self.assertRaises(reports.ReportError):
            reports.normalize_pair_evidence([{"pair": pair}])
        with self.assertRaises(reports.ReportError):
            reports.normalize_pair_evidence([{"pair": {"counts": {}}}])
        with self.assertRaises(reports.ReportError):
            reports.build_transitions_rows(entries + entries)
        self.assertEqual(reports.build_transitions_rows([]), [])

    # ---------- residuals / cost 行
    def test_residual_rows_and_cost_validation(self):
        # 12 场景×100 个 truth0→pred1 错点=1200≥1000；A 命中全部错点，U=3.125≥0.20 → 过触发线
        truth = [0] * 200
        pred = [0] * 100 + [1] * 100
        err = np.asarray(pred) != np.asarray(truth)
        hit = np.zeros((200, 4), dtype=bool)
        hit[err, 0] = True
        residuals = route.residuals_from_frames(
            [dict(labels=truth, prediction=pred, known_bits=np.ones((200, 4), dtype=bool),
                  hit_bits=hit, scene_token=f"scene-{i:04d}") for i in range(12)],
            readouts={"block_vector_identical_ratio": 0.6})
        rows = reports.build_residuals_rows(residuals)
        self.assertEqual(len(rows), len(residuals["rows"]))
        self.assertEqual(tuple(rows[0].keys()), route.RESIDUAL_COLUMNS)
        self.assertTrue(any(row["row_kind"] == "slice" and row["slice"] == "A"
                            and row["triggered"] is True for row in rows))
        self.assertTrue(any(row["row_kind"] == "slice" and row["slice"] == "B"
                            and row["triggered"] is False and row["abandon_reason"] for row in rows))
        with self.assertRaises(reports.ReportError):
            reports.build_residuals_rows({"not_rows": []})
        # cost 行：有效两行；相对参照/D0 增幅
        d0_cost = {"run_id": "E01_D0-V3", "label": "d0", "model": "D0", "machine": "H100",
                   "precision": "bf16", "batch": 1, "warmup_frames": 50, "timed_frames": 600,
                   "order": "AB/BA", "e2e_p50_ms": 100.0, "e2e_p95_ms": 120.0,
                   "network_p50_ms": 70.0, "network_p95_ms": 80.0, "peak_gpu_mb": 1000.0,
                   "params_total": 1000, "params_active": 100, "image_calls": 6,
                   "gpu_seconds": 12.0, "diagnostics_enabled": False}
        cand_cost = {"run_id": "E02_F05a-V3", "label": "candidate", "model": "F05a",
                     "machine": "H100", "precision": "bf16", "batch": 1, "warmup_frames": 50,
                     "timed_frames": 600, "order": "BA/AB", "end_to_end": {"p50_ms": 112.0, "p95_ms": 130.0},
                     "pure_network": {"p50_ms": 75.0, "p95_ms": 85.0}, "peak_gpu_bytes": 1100 * 1024 ** 2,
                     "params_total": 1200, "params_active": 120, "image_calls": 6,
                     "gpu_seconds": 13.0, "diagnostics_enabled": False}
        cost_rows = reports.build_cost_rows([d0_cost, cand_cost], candidate_run_id="E02_F05a-V3",
                                            reference_run_id="E01_D0-V3", d0_run_id="E01_D0-V3")
        self.assertEqual(len(cost_rows), 2)
        d0_row = next(row for row in cost_rows if row["run_id"] == "E01_D0-V3")
        cand_row = next(row for row in cost_rows if row["run_id"] == "E02_F05a-V3")
        self.assertAlmostEqual(d0_row["p50_increase_vs_d0_ratio"], 0.0)
        self.assertAlmostEqual(cand_row["p50_increase_vs_d0_ratio"], 0.12)
        self.assertAlmostEqual(cand_row["p50_increase_vs_d0_pct"], 12.0)
        self.assertAlmostEqual(cand_row["p50_increase_vs_reference_ratio"], 0.12)
        self.assertAlmostEqual(cand_row["p50_increase_vs_reference_pct"], 12.0)
        self.assertEqual(cand_row["peak_gpu_mb"], 1100.0)
        self.assertEqual(cand_row["network_p50_ms"], 75.0)
        self.assertFalse(cand_row["diagnostics_enabled"])
        # 计时纪律：batch≠1 / 预热<50 / 计时<500 / 诊断开启 / 同机精度不一致 / 非有限 → 报错
        for key, value, needle in (("batch", 2, "batch=1"), ("warmup_frames", 49, "50"),
                                   ("timed_frames", 499, "500"),
                                   ("diagnostics_enabled", True, "关闭诊断"),
                                   ("machine", "H200", "同机"), ("precision", "fp16", "同精度"),
                                   ("e2e_p50_ms", float("nan"), "非有限")):
            bad = copy.deepcopy(cand_cost)
            bad[key] = value
            with self.subTest(case=key):
                with self.assertRaises(reports.ReportError) as caught:
                    reports.build_cost_rows([d0_cost, bad], candidate_run_id="E02_F05a-V3",
                                            reference_run_id="E01_D0-V3", d0_run_id="E01_D0-V3")
                self.assertIn(needle, str(caught.exception))
        with self.assertRaises(reports.ReportError):
            reports.build_cost_rows([{"run_id": "E02"}])
        self.assertEqual(reports.build_cost_rows(None), [])

    # ---------- 端到端：六表 + 场景矩阵 + 决定 + 冲突 + CLI
    def test_build_reports_cross_model_head_names(self):
        # D0 主头 main vs F05a 主头 fused：不同模型头名可比较，条件/区域/稳定性需正确配对。
        cand = [
            eval_record("E02_F05a-V3", "last", "clean", [template_matrix(20)] * 150,
                        head="fused", model="F05a-V3"),
            eval_record("E02_F05a-V3", "best", "clean", [template_matrix(6)] * 150,
                        head="fused", model="F05a-V3"),
        ]
        ref = [
            eval_record("E01_D0-V3", "last", "clean", [template_matrix(0)] * 150,
                        head="main", model="D0-V3"),
            eval_record("E01_D0-V3", "best", "clean", [template_matrix(0)] * 150,
                        head="main", model="D0-V3"),
        ]
        result = reports.build_reports(cand, ref, output_root=self.tmp / "cross_head")
        out_dir = Path(result["output_dir"])
        self.assertEqual(out_dir, self.tmp / "cross_head" / "E02_F05a-V3" / "last" / "tta1"
                         / "clean" / "fused")
        self.assertEqual(result["decision"]["decision"], "promote")
        self.assertEqual(result["decision"]["reference_head"], "main")
        manifest = json.loads((out_dir / "report_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["identity"]["head"], "fused")
        self.assertEqual(manifest["identity"]["reference_head"], "main")
        self.assertEqual(manifest["identity"]["d0_head"], "main")
        self.assertEqual(manifest["decision"], "promote")
        rows = list(csv.DictReader(io.StringIO((out_dir / "conditions.csv").read_text(encoding="utf-8"))))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["head"], "fused")
            self.assertEqual(row["reference_run_id"], "E01_D0-V3")
            self.assertEqual(row["d0_run_id"], "E01_D0-V3")
            self.assertAlmostEqual(float(row["delta_vs_reference_pp"]),
                                   0.20 if row["role"] == "last" else 0.06, places=12)
        region_rows = list(csv.DictReader(io.StringIO((out_dir / "regions.csv").read_text(encoding="utf-8"))))
        self.assertTrue(all(row["reference_run_id"] == "E01_D0-V3" for row in region_rows))
        stab = list(csv.DictReader(io.StringIO((out_dir / "stability.csv").read_text(encoding="utf-8"))))
        self.assertEqual({row["role"] for row in stab}, {"last", "best"})
        self.assertTrue(all(row["seed_decision"] == "promote" for row in stab))
        # 参照记录同时含多主头时优先候选头（精确匹配）；只含一个头时回退唯一头。
        ref_both = ref + [
            eval_record("E01_D0-V3", "last", "clean", [template_matrix(0)] * 150,
                        head="point_head", model="D0-V3"),
        ]
        exact = reports._resolve_record(*reports._lookup_index(ref_both, "ref"),
                                        cand[0])
        self.assertEqual(exact.head, "main")

    def test_build_reports_end_to_end_atomic_isolation_and_cli(self):
        source = self.tmp / "evals"
        cand_files = self.candidate_files(source)
        ref_files = self.reference_files(source)
        # 同点配对证据：T09 三帧 + raw6 分区；保留少量样例键
        truth = [0] * 70 + [1] * 15 + [2] * 5 + [3] * 10
        ref_pred = [0] * 70 + [2] * 15 + [2] * 5 + [0] * 10
        cand_pred = [0] * 70 + [1] * 15 + [3] * 5 + [1] * 10
        raw6 = np.zeros((100, 6), dtype=bool)
        raw6[:, 0] = True
        raw6[90:, 0] = False
        raw6[90:, 1] = True
        raw6[95:, 2] = True
        ref_frames, cand_frames = [], []
        for index in range(3):
            scene = f"scene-{index:04d}"
            frame = f"lidar-{index:04d}"
            ref_frames.append(frame_payload(truth, ref_pred, raw6=raw6, condition="clean",
                                            scene=scene, frame=frame))
            cand_frames.append(frame_payload(truth, cand_pred, raw6=raw6.copy(), condition="clean",
                                             scene=scene, frame=frame))
        pair = pairing.pair_frames(ref_frames, cand_frames, max_examples=2)
        pair_entry = {"pair_id": "E02_vs_D0_last_clean", "pair_kind": "candidate_vs_reference",
                      "candidate_run_id": "E02_F05a-V3", "reference_run_id": "E01_D0-V3",
                      "role": "last", "tta": 1, "condition": "clean", "head": "final",
                      "seed": SEED1, "pair": pair}
        # 残余切片证据与配对证据独立：12 场景×100 个 truth0→pred1 错点；A 命中全部 → 过线。
        residual_labels = [0] * 200
        residual_pred = [0] * 100 + [1] * 100
        residual_hit = np.zeros((200, 4), dtype=bool)
        residual_hit[100:, 0] = True
        residuals = route.residuals_from_frames(
            [dict(labels=residual_labels, prediction=residual_pred,
                  known_bits=np.ones((200, 4), dtype=bool), hit_bits=residual_hit,
                  scene_token=f"scene-{i:04d}") for i in range(12)],
            readouts={"block_vector_identical_ratio": 0.6})
        cost = [
            {"run_id": "E01_D0-V3", "label": "d0", "machine": "H100", "precision": "bf16",
             "batch": 1, "warmup_frames": 50, "timed_frames": 600, "order": "AB/BA",
             "e2e_p50_ms": 100.0, "e2e_p95_ms": 120.0, "network_p50_ms": 70.0,
             "network_p95_ms": 80.0, "peak_gpu_mb": 1000.0, "params_total": 1000,
             "params_active": 100, "image_calls": 6, "gpu_seconds": 12.0,
             "diagnostics_enabled": False},
            {"run_id": "E02_F05a-V3", "label": "candidate", "machine": "H100",
             "precision": "bf16", "batch": 1, "warmup_frames": 50, "timed_frames": 600,
             "order": "BA/AB", "e2e_p50_ms": 112.0, "e2e_p95_ms": 130.0,
             "network_p50_ms": 75.0, "network_p95_ms": 85.0, "peak_gpu_mb": 1100.0,
             "params_total": 1200, "params_active": 120, "image_calls": 6,
             "gpu_seconds": 13.0, "diagnostics_enabled": False},
        ]
        output_root = self.tmp / "reports_root"
        result = reports.build_reports(cand_files, ref_files, output_root=output_root,
                                       pairs=[pair_entry], residuals=residuals, cost=cost)
        out_dir = Path(result["output_dir"])
        self.assertEqual(out_dir, output_root / "E02_F05a-V3" / "last" / "tta1" / "clean" / "final")
        decision_result = result["decision"]
        self.assertEqual(decision_result["decision"], "promote")
        self.assertEqual(decision_result["L_exact_pp"], "1/5")
        self.assertEqual(result["table_status"], {
            "conditions.csv": "written", "regions.csv": "written",
            "transitions.csv": "written", "residuals.csv": "written",
            "stability.csv": "written", "cost.csv": "written"})
        # 六份 CSV 存在、表头正确、行数、无 NaN/Inf、无临时文件
        expected_headers = {
            "conditions.csv": reports.CONDITION_COLUMNS, "regions.csv": reports.REGION_COLUMNS,
            "transitions.csv": reports.TRANSITION_COLUMNS, "residuals.csv": route.RESIDUAL_COLUMNS,
            "stability.csv": reports.STABILITY_COLUMNS, "cost.csv": reports.COST_COLUMNS}
        parsed = {}
        for name in reports.OUTPUT_FILES:
            path = out_dir / name
            self.assertTrue(path.is_file(), name)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\r", text)
            self.assertIsNone(NONFINITE_PATTERN.search(text), name)
            rows = list(csv.DictReader(io.StringIO(text)))
            header = next(csv.reader(io.StringIO(text)))
            self.assertEqual(tuple(header), expected_headers[name])
            self.assertEqual(len(rows), result["row_counts"][name])
            parsed[name] = rows
        self.assertEqual([p.name for p in out_dir.rglob("*.tmp")], [])
        # conditions.csv：6 行（last/best × clean/only_front/none）；对 D0 列同源已填
        self.assertEqual(len(parsed["conditions.csv"]), 6)
        cond = {(row["role"], row["condition"]): row for row in parsed["conditions.csv"]}
        clean_last = cond[("last", "clean")]
        self.assertEqual(clean_last["d0_run_id"], "E01_D0-V3")
        self.assertAlmostEqual(float(clean_last["delta_vs_d0_pp"]), 0.20, places=12)
        self.assertAlmostEqual(float(clean_last["delta_vs_reference_pp"]), 0.20, places=12)
        self.assertEqual(float(clean_last["drop_from_clean_pp"]), 0.0)
        front_last = cond[("last", "only_front")]
        self.assertAlmostEqual(float(front_last["miou_pct"]), 91.55, places=12)
        self.assertAlmostEqual(float(front_last["delta_vs_d0_pp"]), 0.30, places=12)
        self.assertAlmostEqual(float(front_last["drop_from_clean_pp"]), -0.10, places=12)
        self.assertAlmostEqual(float(front_last["reference_drop_from_clean_pp"]), 0.0, places=12)
        self.assertAlmostEqual(float(front_last["drop_difference_vs_reference_pp"]), -0.10, places=12)
        self.assertAlmostEqual(float(front_last["clean_miou_pct"]), 91.45, places=12)
        none_last = cond[("last", "none")]
        self.assertAlmostEqual(float(none_last["drop_from_clean_pp"]), 0.30, places=12)
        # regions.csv：无固定区回执 → 只含 all 行（6 条件×all）
        self.assertEqual(len(parsed["regions.csv"]), 6)
        self.assertTrue(all(row["region"] == "all" for row in parsed["regions.csv"]))
        self.assertTrue(all(row["exclusive"] == "true" for row in parsed["regions.csv"]))
        # transitions.csv：3 帧×4 互斥分区×16 类 = 192 行；每帧四格 70/15/5/10
        self.assertEqual(len(parsed["transitions.csv"]), 4 * 16)
        total_by_partition = {}
        for row in parsed["transitions.csv"]:
            partition = row["partition"]
            acc = total_by_partition.setdefault(partition, {"cc": 0, "wc": 0, "cw": 0, "ww": 0})
            for cell in acc:
                acc[cell] += int(row[cell])
        self.assertEqual(total_by_partition["all"],
                         {"cc": 210, "wc": 45, "cw": 15, "ww": 30})
        self.assertEqual(total_by_partition["front"],
                         {"cc": 210, "wc": 45, "cw": 15, "ww": 0})
        self.assertEqual(total_by_partition["other"], {"cc": 0, "wc": 0, "cw": 0, "ww": 30})
        self.assertEqual(total_by_partition["outside"], {"cc": 0, "wc": 0, "cw": 0, "ww": 0})
        for row in parsed["transitions.csv"]:
            self.assertEqual(int(row["valid"]), int(row["cc"]) + int(row["wc"])
                             + int(row["cw"]) + int(row["ww"]))
            self.assertEqual(int(row["net"]), int(row["wc"]) - int(row["cw"]))
            self.assertEqual(row["is_protected"] == "true",
                             row["class_name"] in PROTECTED)
            if row["rescue_rate"] == "":
                self.assertEqual(int(row["wc"]) + int(row["ww"]), 0)
        # residuals.csv：与 ResidualAccumulator.result() 行一致
        self.assertEqual(len(parsed["residuals.csv"]), len(residuals["rows"]))
        triggered_rows = [row for row in parsed["residuals.csv"]
                          if row["row_kind"] == "slice" and row["triggered"] == "true"]
        self.assertEqual([row["slice"] for row in triggered_rows], ["A"])
        self.assertEqual(triggered_rows[0]["U_exact_pp"], "25/8")
        self.assertIn("浅层连续 RGB", triggered_rows[0]["next_training"])
        # stability.csv：s1 两角色行；L/B/五组/留一/区间/保护/处置
        self.assertEqual(len(parsed["stability.csv"]), 2)
        stab = {row["role"]: row for row in parsed["stability.csv"]}
        self.assertEqual(set(stab), {"last", "best"})
        self.assertEqual(stab["last"]["L_exact_pp"], "1/5")
        self.assertEqual(stab["last"]["B_exact_pp"], "3/50")
        self.assertEqual(stab["last"]["seed_decision"], "promote")
        self.assertEqual(stab["last"]["seed_decision_label_zh"], "晋级")
        self.assertEqual(stab["last"]["final_disposition"], "晋级")
        self.assertEqual(stab["last"]["final_status"], "incomplete")
        self.assertEqual(stab["last"]["positive_blocks"], "5")
        self.assertEqual(stab["last"]["bootstrap_seed"], "20261101")
        self.assertEqual(stab["last"]["bootstrap_repeats"], "2000")
        self.assertEqual(stab["best"]["delta_pp"], stab["best"]["B_pp"])
        self.assertAlmostEqual(float(stab["last"]["delta_pp"]), 0.20, places=12)
        self.assertAlmostEqual(float(stab["best"]["delta_pp"]), 0.06, places=12)
        self.assertEqual(stab["last"]["protected_triggered"], "false")
        self.assertEqual(stab["last"]["protected_blocked_classes"], "")
        self.assertEqual(stab["last"]["bootstrap_contains_zero"], "false")
        # cost.csv：两行，相对 D0/参照 12% 增幅
        self.assertEqual(len(parsed["cost.csv"]), 2)
        cand_cost_row = next(row for row in parsed["cost.csv"] if row["run_id"] == "E02_F05a-V3")
        self.assertAlmostEqual(float(cand_cost_row["p50_increase_vs_d0_ratio"]), 0.12)
        self.assertAlmostEqual(float(cand_cost_row["p50_increase_vs_reference_pct"]), 12.0)
        # 场景矩阵：保留原始行序、int64 整数列表、包含配对与残余切片 S
        matrix_payload = json.loads((out_dir / "matrices" / "scene_matrices.json").read_text(encoding="utf-8"))
        self.assertEqual(matrix_payload["schema"], reports.MATRIX_SCHEMA)
        self.assertEqual(len(matrix_payload["records"]), 12)
        record0 = matrix_payload["records"][0]
        self.assertEqual(record0["scene_ids"], list(TOKENS))
        self.assertEqual(record0["dtype"], "int64")
        self.assertEqual(len(record0["matrices"]), 150)
        self.assertEqual(np.asarray(record0["matrices"][0]).dtype.kind, "i")
        self.assertEqual(len(matrix_payload["pairs"]), 1)
        self.assertEqual(matrix_payload["pairs"][0]["pair_id"], "E02_vs_D0_last_clean")
        self.assertEqual(matrix_payload["pairs"][0]["counts"]["valid"], 300)
        self.assertEqual(matrix_payload["residuals"]["slices"]["A"]["hit_errors"], 1200)
        self.assertEqual(len(matrix_payload["residuals"]["slices"]["A"]["error_matrix"]), 16)
        # 清单/决策/字节数/哈希/无 NaN
        manifest_text = (out_dir / "report_manifest.json").read_text(encoding="utf-8")
        self.assertIsNone(NONFINITE_PATTERN.search(manifest_text))
        manifest = json.loads(manifest_text)
        self.assertEqual(manifest["schema"], reports.SCHEMA)
        self.assertEqual(manifest["identity"]["run_id"], "E02_F05a-V3")
        self.assertEqual(manifest["identity"]["reference_run_id"], "E01_D0-V3")
        self.assertEqual(manifest["identity"]["d0_run_id"], "E01_D0-V3")
        self.assertEqual(manifest["identity"]["role"], "last")
        self.assertEqual(manifest["identity"]["tta"], 1)
        self.assertEqual(manifest["identity"]["condition"], "clean")
        self.assertEqual(manifest["identity"]["head"], "final")
        self.assertEqual(manifest["identity"]["protocol_hash"], "ph_v3_reporting_test")
        self.assertEqual(manifest["table_status"]["residuals.csv"], "written")
        self.assertIn("[晋级]", manifest["decision_summary"])
        self.assertEqual(manifest["decision"], "promote")
        self.assertEqual(manifest["decision_label_zh"], "晋级")
        self.assertTrue(any("precision_promotion" in line for line in manifest["decision_reasons"]))
        for rel, meta in manifest["files"].items():
            path = out_dir / rel
            self.assertTrue(path.is_file(), rel)
            data = path.read_bytes()
            self.assertEqual(meta["bytes"], len(data), rel)
            self.assertEqual(meta["sha256"], __import__("hashlib").sha256(data).hexdigest(), rel)
        decision_json = json.loads((out_dir / "decisions" / "reference_seed24549500.json").read_text(encoding="utf-8"))
        self.assertEqual(decision_json["decision"], "promote")
        self.assertEqual(decision_json["L_exact_pp"], "1/5")
        final_json = json.loads((out_dir / "final_review.json").read_text(encoding="utf-8"))
        self.assertEqual(final_json["reference"]["status"], "incomplete")
        # 幂等重跑同身份：允许覆盖同一目录，不产生额外目录
        again = reports.build_reports(cand_files, ref_files, output_root=output_root,
                                      pairs=[pair_entry], residuals=residuals, cost=cost)
        self.assertEqual(again["output_dir"], result["output_dir"])
        self.assertEqual(len(list(output_root.rglob("report_manifest.json"))), 1)
        # 同名不同身份：篡改清单身份后拒绝覆盖
        spoofed = copy.deepcopy(manifest)
        spoofed["identity"]["reference_run_id"] = "E99_OTHER"
        (out_dir / "report_manifest.json").write_text(json.dumps(spoofed, ensure_ascii=False),
                                                      encoding="utf-8")
        with self.assertRaises(reports.ReportConflictError):
            reports.build_reports(cand_files, ref_files, output_root=output_root)
        # 非空但没有清单 → 不覆盖未知来源
        unknown_dir = output_root / "E02_F05a-V3" / "last" / "tta1" / "clean" / "final"
        (unknown_dir / "report_manifest.json").unlink()
        with self.assertRaises(reports.ReportConflictError):
            reports.build_reports(cand_files, ref_files, output_root=output_root)
        # 恢复清单供 CLI 使用（同身份）
        (unknown_dir / "report_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False),
                                                          encoding="utf-8")
        # ---- CLI：同输入重跑（覆盖同身份），并写证据 JSON 文件供 CLI 读取
        evidence_dir = self.tmp / "evidence"
        evidence_dir.mkdir()
        (evidence_dir / "pairs.json").write_text(json.dumps([pair_entry], ensure_ascii=False),
                                                 encoding="utf-8")
        (evidence_dir / "residuals.json").write_text(json.dumps(residuals, ensure_ascii=False),
                                                     encoding="utf-8")
        (evidence_dir / "cost.json").write_text(json.dumps({"measurements": cost}, ensure_ascii=False),
                                                encoding="utf-8")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = reports.main(["--candidate", *[str(p) for p in cand_files],
                                 "--reference", *[str(p) for p in ref_files],
                                 "--output-root", str(output_root),
                                 "--pairs", str(evidence_dir / "pairs.json"),
                                 "--residuals", str(evidence_dir / "residuals.json"),
                                 "--cost", str(evidence_dir / "cost.json")])
        self.assertEqual(code, 0)
        printed = stdout.getvalue()
        self.assertIn("E02_F05a-V3", printed)
        self.assertIn("晋级", printed)
        self.assertIn("conditions.csv: 6 行（written）", printed)
        self.assertIn("transitions.csv: 64 行（written）", printed)
        # CLI 缺证据 → 三表只写表头并标 pending；六表仍齐全、不伪造四格/成本
        clean_files = []
        for role, k in (("last", 20), ("best", 6)):
            clean_files.append(self.write_eval_dir(
                self.tmp / "clean_only", "E02_F05a-V3", role, "clean",
                [template_matrix(k) for _ in range(150)], model="F05a-V3"))
        ref_clean_files = []
        for role in ("last", "best"):
            ref_clean_files.append(self.write_eval_dir(
                self.tmp / "clean_only", "E01_D0-V3", role, "clean",
                [template_matrix(0) for _ in range(150)], model="D0-V3"))
        pending_root = self.tmp / "pending_root"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = reports.main(["--candidate", *[str(p) for p in clean_files],
                                 "--reference", *[str(p) for p in ref_clean_files],
                                 "--output-root", str(pending_root)])
        self.assertEqual(code, 0)
        pending_out = pending_root / "E02_F05a-V3" / "last" / "tta1" / "clean" / "final"
        pending_manifest = json.loads((pending_out / "report_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(pending_manifest["table_status"]["transitions.csv"], "pending_no_same_point_pairs")
        self.assertEqual(pending_manifest["table_status"]["residuals.csv"], "pending_no_residual_evidence")
        self.assertEqual(pending_manifest["table_status"]["cost.csv"], "pending_no_cost_measurements")
        self.assertEqual(pending_manifest["table_status"]["conditions.csv"], "written")
        self.assertEqual(pending_manifest["table_status"]["stability.csv"], "written")
        for name in ("transitions.csv", "residuals.csv", "cost.csv"):
            lines = (pending_out / name).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1, name)   # 仅表头
        self.assertEqual(pending_manifest["row_counts"]["conditions.csv"], 2)
        # CLI 失败路径：缺摘要 → 退出码 1，stderr 报错
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = reports.main(["--candidate", str(self.tmp / "no_such.json"),
                                 "--reference", *[str(p) for p in ref_clean_files],
                                 "--output-root", str(self.tmp / "fail_root")])
        self.assertEqual(code, 1)
        self.assertIn("V3 reports 失败", stderr.getvalue())
        self.assertFalse((self.tmp / "fail_root").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
