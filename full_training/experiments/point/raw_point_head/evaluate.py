"""§3.4 第一行｜原始点回填头（zero / geom）—— 真实评测入口（6019 帧原始点）。

口径沿用底座评测（`_ptv3_base/evaluate.py`）：测试帧带 `fragment_list`，逐片段前向 → 按片段
`index` 把 softmax 累加回帧点 → 质量归一化 → 用 `origin_segment`/`inverse` 还原到**原始点**再计分；
批量 1，标签只允许 0..15/-1/255。`--tta 1`（默认）为单次恒等，`--tta 10` 为配置自带的
五尺度 × 原向/翻转。

本组额外给出（§3.4 的判别证据）：

1. **原点头**：代表点分数按 `inverse` 回填原始点后的全场 mIoU（与 P0 同口径，`--tta` 照常累加）；
2. **回填头**：代表点分数 + 残差头（68→32→16）后的全场 mIoU，与同一帧的「原点头」逐点对照；
3. **同格多类冲突点准确率**：按原始点坐标取 5 cm 格，用真值判单类/多类格，分别报两头的准确率；
4. **边界召回**：底座同口径的 1 m 语义边界分层（`boundary` 层 mAcc = 逐类召回平均）；
5. **净纠错**：回填头相对原点头的错转对/对转错（总数与逐真类）；
6. **锥外指标**：不适用（纯点实验没有相机视锥）。

每个变换都同步变换原始坐标。分片按帧点索引与采样逆映射定位原始点，
用同一代表点对应的原始点计算质心与均值强度。两头都累加全部变换。

用法（服务器，仓库根目录）：

    python experiments/point/raw_point_head/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/raw_point_head/configs/raw_head_50ep.json \\
        --weight runs/raw_point_head_geom_r01/model/model_best.pth --tta 1 --gpu 0 \\
        --out runs/raw_point_head_geom_r01/eval
    # 十组 TTA（与单次比较）：--tta 10 --compare-to runs/raw_point_head_geom_r01/eval/summary.json
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import model as modelmod
import paths as pathmod
import record

TREATMENT = modelmod.TREATMENT
CLASSES = record.CLASSES
CONFLICT_GRID = 0.05


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录同名文件混淆。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")
sys.path.insert(0, str(HERE))     # 底座 evaluate 会把自己的目录插到最前，这里恢复本目录优先


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weight", required=True, help="本组训练输出的 model/model_best.pth")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--compare-to", help="十组 TTA 时与单次评测 summary.json 核对差异")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


# ------------------------------------------------------------------ 原始点字段
def frame_origin(frame, method):
    """从测试帧取回填所需的原点字段；缺字段点名报错（不猜、不用代表点数据冒充原点）。

    坐标优先级：`frame["origin_coord"]`（上游直接给的真实原始点坐标，若有）
    → `frame["coord"][inverse]`（2.5 cm 预采样代表点近似，与底座分层同口径）。
    强度同理。行数既可能是帧点数（先按 inverse 取）也可能是原始点数（直接用），两种都接受。
    """
    where = f"评测帧 {frame.get('name')}"
    if "segment" not in frame:
        raise SystemExit(f"{where}：缺少 segment（帧点标签），无法确定帧点数")
    n_frame = len(np.asarray(frame["segment"]).reshape(-1))
    if "origin_segment" not in frame:
        raise SystemExit(f"{where}：缺少 origin_segment（原始点标签），无法按原始点评测")
    labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
    n_origin = len(labels)
    if "inverse" not in frame:
        raise SystemExit(f"{where}：缺少 inverse（原始点 → 帧点索引），无法回填到原始点")
    inverse = np.asarray(frame["inverse"])
    if (inverse.shape != (n_origin,) or not np.issubdtype(inverse.dtype, np.integer)
            or (inverse < 0).any() or (inverse >= n_frame).any()):
        raise SystemExit(f"{where}：inverse 映射非法（形状 {inverse.shape}，帧点 {n_frame}）")
    inverse = inverse.astype(np.int64)

    def rows(source, name, width):
        array = np.asarray(source, dtype=np.float64).reshape(-1, width)
        if array.shape[0] == n_origin:
            return array
        if array.shape[0] == n_frame:
            return array[inverse]
        raise SystemExit(f"{where}：{name} 行数 {array.shape[0]} 既不是原始点数 {n_origin} "
                         f"也不是帧点数 {n_frame}")

    if "origin_coord" in frame:
        coord = rows(frame["origin_coord"], "origin_coord", 3)
        coord_source = "frame['origin_coord']（上游真实原始点坐标）"
    elif "coord" in frame:
        coord = rows(frame["coord"], "coord", 3)
        coord_source = "frame['coord'][inverse]（2.5 cm 预采样代表点近似，与底座分层同口径）"
    elif method == "geom":
        raise SystemExit(f"{where}：缺少 frame['coord']（或 origin_coord）——geom 组需要原始点"
                         "坐标算格内偏移，代表点坐标会把偏移压成 0，本实现不静默降级")
    else:
        coord = np.zeros((n_origin, 3), dtype=np.float64)
        coord_source = "缺失（zero 组附加通道恒 0，坐标只影响格统计）"
    if "origin_strength" in frame:
        strength = rows(frame["origin_strength"], "origin_strength", 1).reshape(-1)
        strength_source = "frame['origin_strength']（处理后真实原始点强度）"
    elif "strength" in frame:
        strength = rows(frame["strength"], "strength", 1).reshape(-1)
        strength_source = "frame['strength'][inverse]（2.5 cm 代表点近似）"
    elif method == "geom":
        raise SystemExit(f"{where}：缺少 frame['strength']（或 origin_strength）——geom 组需要"
                         "处理后强度差通道，本实现不静默降级")
    else:
        strength = np.zeros(n_origin, dtype=np.float64)
        strength_source = "缺失（zero 组附加通道恒 0）"
    return {"labels": labels, "inverse": inverse, "coord": coord, "strength": strength,
            "coord_source": coord_source, "strength_source": strength_source,
            "n_origin": n_origin, "n_frame": n_frame}


def compose_origin_index(index, frame_inverse, n_rep, n_frame, where):
    """原点 → 代表点行：帧级 `inverse`（原点→帧点）复合分片 `index`（代表点→帧点）。"""
    index = np.asarray(index, dtype=np.int64).reshape(-1)
    if index.shape[0] != n_rep:
        raise SystemExit(f"{where}：分片 index 长度 {index.shape[0]} 与代表点数 {n_rep} 不一致")
    rep_of_frame = np.full(n_frame, -1, dtype=np.int64)
    rep_of_frame[index] = np.arange(n_rep, dtype=np.int64)     # 同一帧点有多个代表点时取最后一个
    origin_rep = rep_of_frame[frame_inverse]
    if (origin_rep < 0).any():
        raise SystemExit(f"{where}：有 {int((origin_rep < 0).sum())} 个原始点的帧点没有对应的"
                         "代表点（5 cm 分片未覆盖），无法回填；拒绝静默补零")
    return origin_rep


# ------------------------------------------------------------------ 同格冲突分层
def cell_conflict_masks(xyz, label, grid=CONFLICT_GRID):
    """按原始点坐标取 5 cm 格，用真值把点分为单类格/多类格；只用真值，不用预测。"""
    coord = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    label = np.asarray(label).reshape(-1)
    if len(coord) == 0:
        return {}, {}
    cells = np.floor(coord / float(grid)).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    total = len(counts)
    low = np.full(total, np.iinfo(np.int64).max, dtype=np.int64)
    high = np.full(total, -1, dtype=np.int64)
    observed = (label >= 0) & (label < CLASSES)
    if observed.any():
        np.minimum.at(low, inverse[observed], label[observed])
        np.maximum.at(high, inverse[observed], label[observed])
    labelled = high >= 0
    single = labelled & (low == high)
    multi = high > low
    masks = {"all": np.ones(len(coord), dtype=bool),
             "single_class_cell": single[inverse],
             "multi_class_cell": multi[inverse]}
    cell_counts = {
        "cells": int(total),
        "labelled_cells": int(labelled.sum()),
        "single_class_cells": int(single.sum()),
        "multi_class_cells": int(multi.sum()),
        "points_single_class_cell": int(single[inverse].sum()),
        "points_multi_class_cell": int(multi[inverse].sum()),
    }
    return masks, cell_counts


def new_head_cell():
    return {"matrix": record.new_matrix(), "fixed": 0, "worsened": 0,
            "both_right": 0, "both_wrong": 0,
            "fixed_by_true": np.zeros(CLASSES, dtype=np.int64),
            "worsened_by_true": np.zeros(CLASSES, dtype=np.int64),
            "labelled_points": 0}


def accumulate_head(cell, predicted, label, reference):
    """累计一个头（或某一分层）的指标，并在给定 reference（原点头）时统计净纠错。"""
    label = np.asarray(label).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    valid = (label >= 0) & (label < CLASSES)
    cell["matrix"] += np.bincount(CLASSES * label[valid] + predicted[valid],
                                  minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    cell["labelled_points"] += int(valid.sum())
    if reference is None:
        return cell
    reference = np.asarray(reference).reshape(-1)
    right = (predicted == label) & valid
    ref_right = (reference == label) & valid
    fixed = right & ~ref_right
    worsened = ref_right & ~right
    cell["fixed"] += int(fixed.sum())
    cell["worsened"] += int(worsened.sum())
    cell["both_right"] += int((right & ref_right).sum())
    cell["both_wrong"] += int((~right & ~ref_right & valid).sum())
    if fixed.any():
        cell["fixed_by_true"] += np.bincount(label[fixed], minlength=CLASSES)
    if worsened.any():
        cell["worsened_by_true"] += np.bincount(label[worsened], minlength=CLASSES)
    return cell


def head_report(cell, with_reference=True):
    scores = record.scores(cell["matrix"])
    report = {"miou_pct": scores["miou_pct"], "macc_pct": scores["macc_pct"],
              "oa_pct": scores["oa_pct"], "labelled_points": scores["labelled_points"],
              "per_class": scores["per_class"]}
    if with_reference:
        report["correction"] = {
            "fixed": cell["fixed"], "worsened": cell["worsened"],
            "net_fixed": cell["fixed"] - cell["worsened"],
            "both_right": cell["both_right"], "both_wrong": cell["both_wrong"],
            "fixed_by_true": {name: int(cell["fixed_by_true"][index])
                              for index, name in enumerate(record.CLASS_NAMES)},
            "worsened_by_true": {name: int(cell["worsened_by_true"][index])
                                 for index, name in enumerate(record.CLASS_NAMES)},
        }
    return report


# ------------------------------------------------------------------ 主流程
def main():
    args = parse_args()
    output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "treatment": TREATMENT, "gpu": args.gpu})
    try:
        _main(args, output)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "treatment": TREATMENT,
                           "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed", "treatment": TREATMENT})


def load_installed_model(cfg, state, device, settings):
    """构建模型 → 安装回填头（同一 method）→ 严格加载本组权重。"""
    from pointcept.models import build_model

    model = build_model(cfg.model)
    modelmod.install_raw_point_head(model, method=settings["method"],
                                    grid=settings["grid"], hidden=settings["hidden"])
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    return model.to(device).eval()


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    if protocol_json.get("treatment") != TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')}")
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None

    state = torch.load(weight, map_location="cpu", weights_only=False)
    lab = state.get("lab") or {}
    recorded = lab.get("treatment")
    if recorded != TREATMENT:
        raise SystemExit(f"权重不是本组的检查点（lab.treatment={recorded}，应为 {TREATMENT}）")
    method = (lab.get("protocol") or {}).get("method")
    if method not in modelmod.METHODS:
        raise SystemExit(f"权重的 lab.protocol.method={method} 不可识别（应为 {modelmod.METHODS}）；"
                         "训练时写入的 method 决定装哪种附加通道，不能猜")
    settings = modelmod.settings_from_protocol(protocol_json, method)

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset
    from pointcept.datasets import point_collate_fn
    from pointcept.utils.env import set_seed

    import setup

    cfg = setup.build_eval_config(paths, values, output)
    aug_groups, tta_info = base_eval.apply_test_augments(cfg.data.test.test_cfg, args.tta)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    cfg.dump(str(output / "eval_config.py"))

    import pipeline
    dataset = build_dataset(cfg.data.test)
    original = pipeline.TestOrigin(dataset.transform)
    dataset.transform = original
    frames = len(dataset)
    if frames != values["validation_frames"] and not args.allow_subset:
        raise SystemExit(f"测试集帧数 {frames} 与协议登记值 {values['validation_frames']} 不一致"
                         "（确需子集请加 --allow-subset，且不得当正式成绩）")
    scenes, scene_source = record.scene_ids(dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    print(f"评测：method={method} frames={frames} test_aug_count={tta_info['test_aug_count']} "
          f"tta_spec_verified={tta_info['tta_spec_verified']} "
          f"scene_ids={'ok' if scenes is not None else 'missing'}")

    device = torch.device("cuda")
    model = load_installed_model(cfg, state, device, settings)

    probe = dataset[0]
    probe_fragments = probe.get("fragment_list")
    if not probe_fragments:
        raise SystemExit("测试帧缺少 fragment_list：官方配置的 test_mode 未按预期分片，"
                         "无法按原始点回填评测（不得改用合成批）")

    matrix_origin = record.new_matrix()            # 原点头（--tta 累加口径，与底座可比）
    strata_origin, strata_backfill = {}, {}
    paired_origin = new_head_cell()              # 同一组增强上的原点头（逐点对照用）
    paired_backfill = new_head_cell()
    conflict = {"origin_head": {"all": new_head_cell(),
                                "single_class_cell": new_head_cell(),
                                "multi_class_cell": new_head_cell()},
                "backfill": {"all": new_head_cell(),
                             "single_class_cell": new_head_cell(),
                             "multi_class_cell": new_head_cell()},
                "counts": {}}
    scene_matrices, scene_frames = {}, {}
    frame_times, data_seconds, inference_seconds = [], 0.0, 0.0
    ratios, backfill_stats_sum = [], {"frames": 0, "origin_points": 0, "rep_points": 0,
                                      "multi_class_cells": 0, "labelled_cells": 0,
                                      "single_class_cells": 0}
    coord_sources, strength_sources = set(), set()
    support_total = np.zeros(CLASSES, dtype=np.int64)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(frames):
            frame_started = time.perf_counter()
            data_started = time.perf_counter()
            frame = dataset[index]
            data_seconds += time.perf_counter() - data_started
            inference_started = time.perf_counter()
            labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
            n_origin, n_frame = len(labels), len(frame["segment"])
            origin = dict(coord=original.coord, coord_source="pre_grid", strength_source="pre_grid")
            masks, cell_counts = cell_conflict_masks(original.coord, labels)
            for key, value in cell_counts.items():
                conflict["counts"][key] = int(conflict["counts"].get(key, 0) + value)
            base = torch.zeros((n_frame, CLASSES), device=device)
            corrected = torch.zeros((n_origin, CLASSES), device=device)
            for group, fragment in base_eval.fragment_groups(frame):
                data = {k: v.to(device) if torch.is_tensor(v) else v
                        for k, v in point_collate_fn([fragment]).items()}
                rows, fields = original.inputs(frame, fragment, aug_groups[group], device)
                result = model({**data, **fields})
                base.index_add_(0, data["index"].long(), result["seg_logits"].float().softmax(-1))
                corrected.index_add_(0, rows, result["origin_logits"].float().softmax(-1))
            if not bool(corrected.sum(1).gt(0).all()):
                raise ValueError("原始点未被分片完整覆盖")
            predicted_tta = base.argmax(-1).cpu().numpy()[np.asarray(frame["inverse"]).reshape(-1)]
            predicted_backfill = corrected.argmax(-1).cpu().numpy()
            record.accumulate(matrix_origin, predicted_tta, labels)
            ratios.append(n_origin / n_frame)
            backfill_stats_sum["frames"] += 1
            strata_masks = base_eval.strata_masks(origin["coord"], labels)
            base_eval.accumulate_strata(strata_origin, strata_masks, predicted_tta, labels)
            if predicted_tta is not None:
                base_eval.accumulate_strata(strata_backfill, strata_masks,
                                            predicted_backfill, labels)
                accumulate_head(paired_origin, predicted_tta, labels, None)
            if predicted_backfill is not None:
                accumulate_head(paired_backfill, predicted_backfill, labels,
                                predicted_tta)
            for name, mask in masks.items():
                target = labels[mask]
                if predicted_tta is not None:
                    accumulate_head(conflict["origin_head"][name],
                                    predicted_tta[mask], target, None)
                if predicted_backfill is not None:
                    accumulate_head(conflict["backfill"][name],
                                    predicted_backfill[mask], target, predicted_tta[mask])
            observed = (labels >= 0) & (labels < CLASSES)
            support_total += np.bincount(labels[observed], minlength=CLASSES)
            coord_sources.add(origin["coord_source"])
            strength_sources.add(origin["strength_source"])
            if scenes is not None:
                scene = scenes[index]
                frame_matrix = record.new_matrix()
                record.accumulate(frame_matrix, predicted_backfill, labels)
                scene_matrix = scene_matrices.setdefault(scene, record.new_matrix())
                scene_matrix += frame_matrix
                scene_frames[scene] = scene_frames.get(scene, 0) + 1
            inference_seconds += time.perf_counter() - inference_started
            frame_times.append(time.perf_counter() - frame_started)
            if (index + 1) % 500 == 0:
                print(f"  {index + 1}/{frames} frames  "
                      f"原点头 mIoU={record.scores(matrix_origin)['miou_pct']:.2f}  "
                      f"回填头 mIoU={record.scores(paired_backfill['matrix'])['miou_pct']:.2f}  "
                      f"{time.perf_counter() - started:.0f}s")
    total_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    frame_times = np.asarray(frame_times, dtype=np.float64)

    origin_scores = record.scores(matrix_origin)
    paired_origin_report = head_report(paired_origin, with_reference=False)
    paired_backfill_report = head_report(paired_backfill, with_reference=True)
    conflict_report = {
        name: {"origin_head": head_report(conflict["origin_head"][name], with_reference=False),
               "backfill": head_report(conflict["backfill"][name], with_reference=False)}
        for name in ("all", "single_class_cell", "multi_class_cell")}
    counts = conflict["counts"]
    if counts.get("labelled_cells"):
        counts["single_class_cell_ratio"] = counts["single_class_cells"] / counts["labelled_cells"]
        counts["multi_class_cell_ratio"] = counts["multi_class_cells"] / counts["labelled_cells"]
    strata_report = {
        "origin_head_tta": {name: record.scores(value)
                            for name, value in sorted(strata_origin.items())},
        "backfill": {name: record.scores(value)
                     for name, value in sorted(strata_backfill.items())},
    }
    diagnostics = {
        "schema": "ptv3_raw_point_head_diagnostics_v1",
        "treatment": TREATMENT, "method": method, "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "point_level": "原始点（2.5 cm 预采样 inverse 回原点号）",
        "backfill_geometry_groups": len(aug_groups),
        "backfill_geometry_source": "all transforms, original XYZI",
        "paired_heads": {"origin_head": paired_origin_report,
                     "backfill": paired_backfill_report},
        "delta_same_tta": {
            "miou_pt": paired_backfill_report["miou_pct"] - paired_origin_report["miou_pct"],
            "macc_pt": paired_backfill_report["macc_pct"] - paired_origin_report["macc_pct"],
            "oa_pt": paired_backfill_report["oa_pct"] - paired_origin_report["oa_pct"],
            "per_class_iou_pt": {
                name: paired_backfill_report["per_class"][name]["iou_pct"]
                - paired_origin_report["per_class"][name]["iou_pct"]
                for name in record.CLASS_NAMES},
        },
        "net_correction": paired_backfill_report["correction"],
        "conflict": {"cells": counts,
                     "heads": conflict_report,
                     "grid": CONFLICT_GRID},
        "strata": strata_report,
        "support": {"origin_points": int(support_total.sum()),
                    "per_class_origin_support": {name: int(support_total[index])
                                                 for index, name in enumerate(record.CLASS_NAMES)},
                    "origin_rep_ratio_mean": float(np.mean(ratios)) if ratios else None,
                    "frames": backfill_stats_sum["frames"]},
        "extra_channels": {"method": method,
                           "definition": protocol_json.get("raw_head", {}).get(
                               "extra_channel_definition"),
                           "nonzero": method == "geom"},
        "origin_coord_sources": sorted(coord_sources),
        "origin_strength_sources": sorted(strength_sources),
        "frames": frames,
        "test_aug_count": tta_info["test_aug_count"],
        "command": " ".join(sys.argv),
    }
    record.write_json(output / "backfill_diagnostics.json", diagnostics)

    report = {
        "schema": "ptv3_raw_point_head_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": TREATMENT,
        "method": method,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "model_config": paths["ptv3_config"],
        "data_root": paths["data_root"],
        "frames": frames,
        "batch_size": 1,
        "subset": frames != values["validation_frames"],
        "condition": values["conditions"][0],
        "point_level": "fragment index 累加 -> 2.5 cm inverse -> 原始点",
        "origin_head": origin_scores,
        "origin_head_point_level": "代表点分数按 inverse 回填原始点（与底座 P0 同口径）",
        "backfill_head": paired_backfill_report,
        "backfill_geometry_groups": len(aug_groups),
        "backfill_geometry_source": "all transforms, original XYZI",
        "delta_backfill_vs_origin_same_tta": diagnostics["delta_same_tta"],
        "net_correction": diagnostics["net_correction"],
        "conflict": diagnostics["conflict"]["cells"],
        "conflict_accuracy": conflict_report,
        "strata": strata_report,
        "support": diagnostics["support"],
        "cone_outside": {"applicable": False,
                         "reason": "纯点实验没有相机视锥，锥外/锥内指标不适用（§3.4 第一行只比纯点）"},
        "scene": {
            "scenes": len(scene_matrices),
            "source": scene_source,
            "frame_count": {scene: int(scene_frames[scene]) for scene in sorted(scene_matrices)},
            "confusion": {scene: scene_matrices[scene].tolist()
                          for scene in sorted(scene_matrices)},
        } if scenes is not None else {
            "scenes": 0, "source": scene_source, "frame_count": {}, "confusion": {},
            "degraded": "场景标识缺失，只在总体矩阵报告"},
        "test_aug_count": tta_info["test_aug_count"],
        "tta": tta_info,
        "backfill_diagnostics": str(output / "backfill_diagnostics.json"),
        "timing": {
            "total_seconds": total_seconds,
            "data_seconds": data_seconds,
            "inference_seconds": inference_seconds,
            "frame_mean_seconds": float(frame_times.mean()),
            "frame_p95_seconds": float(np.percentile(frame_times, 95)),
            "frames_per_second": float(frames / total_seconds),
        },
        "peak_gpu_bytes": int(peak),
        "peak_gpu_mb": record.peak_mb(peak),
        "torch": torch.__version__,
        "gpu": args.gpu,
        "command": " ".join(sys.argv),
    }
    if compare_to:
        if args.tta != 10:
            raise SystemExit("--compare-to 只用于十组 TTA 与单次评测的差异核对")
        baseline = json.loads(compare_to.read_text(encoding="utf-8"))
        if int(baseline.get("test_aug_count", -1)) != 1:
            raise SystemExit("--compare-to 指向的 summary 不是单次恒等评测（test_aug_count != 1）")
        if baseline.get("treatment") != TREATMENT or baseline.get("method") != method:
            raise SystemExit("--compare-to 指向的 summary 不是同一组（treatment/method 不一致）")
        report["comparison"] = {
            "delta_backfill_miou_pt": report["backfill_head"]["miou_pct"] - baseline["backfill_head"]["miou_pct"],
            "baseline_summary": str(compare_to),
            "baseline_test_aug_count": 1,
            "delta_miou_pt": report["origin_head"]["miou_pct"] - baseline["origin_head"]["miou_pct"],
            "delta_macc_pt": report["origin_head"]["macc_pct"] - baseline["origin_head"]["macc_pct"],
            "delta_oa_pt": report["origin_head"]["oa_pct"] - baseline["origin_head"]["oa_pct"],
            "note": "原点头和回填头均使用全部指定增强，分开报告",
        }
    else:
        report["comparison"] = None
        if args.tta == 10:
            report["comparison_note"] = "未提供 --compare-to；十组 TTA 与单次的差异未核对"

    record.write_json(output / "summary.json", report)
    print(f"[{TREATMENT}/{method}/tta{args.tta}] frames={frames} "
          f"原点头 mIoU={report['origin_head']['miou_pct']:.2f} "
          f"回填头(全部增强) mIoU={report['backfill_head']['miou_pct']:.2f} "
          f"net_fixed={report['net_correction']['net_fixed']} "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    print(f"已写入 {output / 'summary.json'} 与 {output / 'backfill_diagnostics.json'}")


if __name__ == "__main__":
    main()
