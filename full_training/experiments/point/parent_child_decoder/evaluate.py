"""U 组｜父子关系两级细节解码 —— 评测入口（底座口径 + §3.3 专项诊断）。

总体口径与同组底座 `experiments/point/_ptv3_base/evaluate.py` 完全一致（该模块直接复用）：
6019 帧、批量 1、逐片段前向 → 按片段 `index` 累加 softmax → 2.5 cm 预采样 `inverse` 回到
**原始点**再算指标；`--tta 1` 为单次恒等（`[[]]`），`--tta 10` 为五尺度 × 原向/翻转；
另报 `[0,20)/[20,40)/[40,∞)` m 距离分层与语义边界分层、场景混淆矩阵、耗时与显存。

本文件新增的只有 §3.3 专项诊断（**只在评测器里用真值**，不进训练、不进网络）：

- 两级父格：5 cm → 10 cm、10 cm → 20 cm；父格由原始点坐标按网格取整得到（原始点集）；
- 每个父格内：子格数（子点）、真值单类 / 多类 / 单子点；
- 另报“同一 5 cm 子格多类冲突”分层（§3.3 说的“同一 5 cm 格多类冲突”）；
- 每个分层给支持数、mIoU/mAcc/OA、逐类 TP/FP/FN，单列自行车、摩托车、行人、交通锥，
  以及植被→摩托车误报；
- 给了 `--reference-weight`（未装本解码的原上采样参照权重，例如底座 `model_best.pth`）时，
  逐点对照给出**错转对 / 对转错**（总、分层、逐真值类、植被→摩托车）。

用法（服务器，仓库根目录）：

    python experiments/point/parent_child_decoder/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/parent_child_decoder/configs/decoder_50ep.json \\
        --weight runs/parent_child_decoder_r01/model/model_best.pth --tta 1 --gpu 0 \\
        --out runs/parent_child_decoder_r01/eval \\
        --reference-weight runs/ptv3_base_r01/model/model_best.pth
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
# §3.3 诊断的两级父格：(子格, 父格)；5 cm 子格 → 10 cm 父格，10 cm 子格 → 20 cm 父格
U_LEVELS = ((0.05, 0.10), (0.10, 0.20))
U_STRATA = ("all", "single_class_parent", "multi_class_parent",
            "single_child_parent", "multi_class_child_cell")
FOCUS_CLASSES = ("bicycle", "motorcycle", "pedestrian", "traffic_cone")
FOCUS_PAIR = ("vegetation", "motorcycle")


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录（evaluate.py/train.py 同名文件）混淆。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weight", required=True, help="本组训练输出的 model/model_best.pth")
    parser.add_argument("--reference-weight",
                        help="未装父-子解码的原上采样参照权重（底座 model_best.pth）；"
                             "给了才统计错转对/对转错，评测时间约 ×2")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--compare-to", help="十组 TTA 时与单次评测 summary.json 核对差异")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


# ------------------------------------------------------------------ §3.3 专项诊断
def label_range(index, label, count):
    """每个格子内已标注点的最小/最大真值类别（用于判单类/多类）。"""
    low = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
    high = np.full(count, -1, dtype=np.int64)
    observed = label >= 0
    if observed.any():
        np.minimum.at(low, index[observed], label[observed])
        np.maximum.at(high, index[observed], label[observed])
    return low, high


def u_masks(xyz, label, child_grid, parent_grid):
    """按真值几何构造 §3.3 的分层掩码；返回 (每分层掩码, 父格统计)。只用真值，不用预测。"""
    coord = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    label = np.asarray(label).reshape(-1)
    if len(coord) == 0:
        return {}, {}
    child_cell = np.floor(coord / float(child_grid)).astype(np.int64)
    parent_cell = np.floor(coord / float(parent_grid)).astype(np.int64)
    _, child_index = np.unique(child_cell, axis=0, return_inverse=True)
    _, parent_index = np.unique(parent_cell, axis=0, return_inverse=True)
    child_index = child_index.reshape(-1).astype(np.int64)
    parent_index = parent_index.reshape(-1).astype(np.int64)
    num_child = int(child_index.max()) + 1
    num_parent = int(parent_index.max()) + 1
    # 每个父格内的子格数（= 子点数；不是原始点数，一个 5 cm 子格可能含多个 2.5 cm 预采样点）
    pairs = parent_index * num_child + child_index
    unique_pairs = np.unique(pairs)
    child_per_parent = np.bincount(unique_pairs // num_child, minlength=num_parent)
    low_parent, high_parent = label_range(parent_index, label, num_parent)
    low_child, high_child = label_range(child_index, label, num_child)
    single_class = (high_parent >= 0) & (high_parent == low_parent)
    multi_class = high_parent > low_parent
    masks = {
        "all": np.ones(len(coord), dtype=bool),
        "single_class_parent": single_class[parent_index],
        "multi_class_parent": multi_class[parent_index],
        "single_child_parent": (child_per_parent <= 1)[parent_index],
        "multi_class_child_cell": (high_child > low_child)[child_index],
    }
    counts = {
        "parents": num_parent,
        "parents_with_labels": int((high_parent >= 0).sum()),
        "single_class_parents": int(single_class.sum()),
        "multi_class_parents": int(multi_class.sum()),
        "single_child_parents": int((child_per_parent <= 1).sum()),
        "child_cells": num_child,
        "gap_child_cells": int((high_child < 0).sum()),
    }
    return masks, counts


def new_u_cell():
    return {"ours": record.new_matrix(), "reference": None,
            "fixed": 0, "worsened": 0, "both_right": 0, "both_wrong": 0,
            "fixed_by_true": np.zeros(CLASSES, dtype=np.int64),
            "worsened_by_true": np.zeros(CLASSES, dtype=np.int64),
            "pair": {"ours": 0, "reference": 0, "fixed": 0, "worsened": 0}}


def accumulate_u(level, masks, predicted, label, reference):
    """把一个帧的（分层掩码, 预测, 真值[, 参照预测]）累加进分层统计。"""
    label = np.asarray(label).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    valid = (label >= 0) & (label < CLASSES)
    right = (predicted == label) & valid
    ref_right = ((reference == label) & valid) if reference is not None else None
    pair_true = record.CLASS_NAMES.index(FOCUS_PAIR[0])
    pair_pred = record.CLASS_NAMES.index(FOCUS_PAIR[1])
    for name, mask in masks.items():
        target = label[mask]
        keep = (target >= 0) & (target < CLASSES)
        cell = level["strata"].setdefault(name, new_u_cell())
        if keep.any():
            chosen = predicted[mask][keep]
            cell["ours"] += np.bincount(CLASSES * target[keep] + chosen,
                                        minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
        if reference is None:
            continue
        if cell["reference"] is None:
            cell["reference"] = record.new_matrix()
        ref = reference[mask]
        if keep.any():
            cell["reference"] += np.bincount(CLASSES * target[keep] + ref[keep],
                                             minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
            ours_right = right[mask][keep]
            theirs_right = ref_right[mask][keep]
            chosen = predicted[mask][keep]
            fixed = ours_right & ~theirs_right
            worsened = theirs_right & ~ours_right
            cell["fixed"] += int(fixed.sum())
            cell["worsened"] += int(worsened.sum())
            cell["both_right"] += int((ours_right & theirs_right).sum())
            cell["both_wrong"] += int((~ours_right & ~theirs_right).sum())
            cell["fixed_by_true"] += np.bincount(target[keep][fixed], minlength=CLASSES)
            cell["worsened_by_true"] += np.bincount(target[keep][worsened], minlength=CLASSES)
            vegetation = target[keep] == pair_true
            ours_pair = vegetation & (chosen == pair_pred)
            theirs_pair = vegetation & (ref[keep] == pair_pred)
            cell["pair"]["ours"] += int(ours_pair.sum())
            cell["pair"]["reference"] += int(theirs_pair.sum())
            cell["pair"]["fixed"] += int((vegetation & ~theirs_pair & (chosen == pair_pred)).sum())
            cell["pair"]["worsened"] += int((vegetation & theirs_pair & (chosen != pair_pred)).sum())
    return level


def new_u_level(child_grid, parent_grid):
    return {"level": f"{child_grid:g}m->{parent_grid:g}m", "child_grid": float(child_grid),
            "parent_grid": float(parent_grid),
            "counts": {"parents": 0, "parents_with_labels": 0, "single_class_parents": 0,
                       "multi_class_parents": 0, "single_child_parents": 0,
                       "child_cells": 0, "gap_child_cells": 0},
            "strata": {}, "frames": 0}


def u_level_report(level, has_reference):
    counts = level["counts"]
    parents = counts["parents"]
    strata = {}
    for name in U_STRATA:
        cell = level["strata"].get(name)
        if cell is None:
            strata[name] = {"support": 0, "scores": None,
                            "note": "该分层没有样本（父格/子格为空），不当 0 分"}
            continue
        scores = record.scores(cell["ours"])
        entry = {"support": scores["labelled_points"], "scores": scores,
                 "focus_classes": {name_c: scores["per_class"][name_c] for name_c in FOCUS_CLASSES},
                 "focus_pair": {f"{FOCUS_PAIR[0]}->{FOCUS_PAIR[1]}": dict(cell["pair"])}}
        if has_reference and cell["reference"] is not None:
            reference_scores = record.scores(cell["reference"])
            # 参照判错的点 = fixed + both_wrong = 有标签点 - both_right - worsened
            reference_wrong = (scores["labelled_points"] - int(cell["both_right"])
                               - int(cell["worsened"]))
            entry["paired"] = {
                "reference_miou_pct": reference_scores["miou_pct"],
                "reference_support": reference_scores["labelled_points"],
                "fixed": int(cell["fixed"]), "worsened": int(cell["worsened"]),
                "both_right": int(cell["both_right"]), "both_wrong": int(cell["both_wrong"]),
                "fixed_by_true": {name_c: int(cell["fixed_by_true"][index])
                                  for index, name_c in enumerate(record.CLASS_NAMES)},
                "worsened_by_true": {name_c: int(cell["worsened_by_true"][index])
                                     for index, name_c in enumerate(record.CLASS_NAMES)},
                "reference_wrong": int(reference_wrong),
                "fixed_rate_of_reference_wrong": (float(cell["fixed"]) / reference_wrong
                                                  if reference_wrong > 0 else None),
            }
        strata[name] = entry
    report = {
        "level": level["level"], "child_grid": level["child_grid"],
        "parent_grid": level["parent_grid"], "frames": level["frames"],
        "parents": parents,
        "parents_with_labels": counts["parents_with_labels"],
        "single_class_parents": counts["single_class_parents"],
        "multi_class_parents": counts["multi_class_parents"],
        "single_child_parents": counts["single_child_parents"],
        "single_child_parent_ratio": (counts["single_child_parents"] / parents
                                      if parents else None),
        "multi_class_parent_ratio": (counts["multi_class_parents"]
                                     / max(counts["parents_with_labels"], 1)),
        "child_cells": counts["child_cells"],
        "labelled_child_cells_missing": counts["gap_child_cells"],
        "strata": strata,
        "note": ("支持数按原点号恢复后的原始点计；父格/子格用 2.5 cm 预采样代表点坐标近似，"
                 "不是严格原始坐标"),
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


def load_installed_model(cfg, state, device, u_settings):
    """构建模型 → 装父-子解码 → 严格加载本组权重。"""
    from pointcept.models import build_model

    model = build_model(cfg.model)
    modelmod.install_parent_child_decoder(
        model, modelmod.model_api(model), base_grid=u_settings["base_grid"],
        levels=u_settings["levels"], hidden=u_settings["hidden"])
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    return model.to(device).eval()


def load_reference_model(cfg, weight, device):
    """构建**未装**父-子解码的原上采样模型并严格加载参照权重。"""
    from pointcept.models import build_model

    state = torch.load(weight, map_location="cpu", weights_only=False)
    installed = [key for key in state["state_dict"] if "lab_child_unpool" in key]
    if installed:
        raise SystemExit(f"--reference-weight 指向的权重已含父-子解码层（{len(installed)} 个张量），"
                         "不能作为“原上采样”参照；请改用底座 _ptv3_base 的 model_best.pth")
    model = build_model(cfg.model)
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    return model.to(device).eval(), state


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    if protocol_json.get("treatment") != TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')}")
    u_settings = modelmod.settings_from_protocol(protocol_json)
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None
    reference_weight = (pathmod.absolute_path(args.reference_weight)
                        if args.reference_weight else None)
    if reference_weight is not None and not reference_weight.is_file():
        raise SystemExit(f"找不到参照权重：{reference_weight}")

    state = torch.load(weight, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded != TREATMENT:
        raise SystemExit(f"权重不是本组的检查点（lab.treatment={recorded}，应为 {TREATMENT}）")

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset
    from pointcept.utils.env import set_seed

    import setup

    cfg = setup.build_eval_config(paths, values, output)
    aug_groups, tta_info = base_eval.apply_test_augments(cfg.data.test.test_cfg, args.tta)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    cfg.dump(str(output / "eval_config.py"))

    dataset = build_dataset(cfg.data.test)
    frames = len(dataset)
    if frames != values["validation_frames"] and not args.allow_subset:
        raise SystemExit(f"测试集帧数 {frames} 与协议登记值 {values['validation_frames']} 不一致"
                         "（确需子集请加 --allow-subset，且不得当正式成绩）")
    scenes, scene_source = record.scene_ids(dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    print(f"评测：frames={frames} test_aug_count={tta_info['test_aug_count']} "
          f"tta_spec_verified={tta_info['tta_spec_verified']} "
          f"scene_ids={'ok' if scenes is not None else 'missing'} "
          f"reference={'yes' if reference_weight else 'no'}")

    device = torch.device("cuda")
    model = load_installed_model(cfg, state, device, u_settings)
    reference_model, reference_state = (load_reference_model(cfg, reference_weight, device)
                                        if reference_weight else (None, None))

    probe_fragments = dataset[0].get("fragment_list")
    if not probe_fragments:
        raise SystemExit("测试帧缺少 fragment_list：官方配置的 test_mode 未按预期分片，"
                         "无法按原始点回填评测（不得改用合成批）")
    identity_index = base_eval.identity_group_index(cfg.data.test.test_cfg)
    if identity_index is None:
        geometry_group = 0 if args.tta == 10 else None
        geometry_source = ("未在 aug_transform 中识别出恒等几何组，退回第 0 组坐标"
                           if args.tta == 10 else "单次恒等增强")
    else:
        geometry_group = identity_index
        geometry_source = f"aug_transform[{identity_index}]（恒等几何组）"

    matrix = record.new_matrix()
    strata = {}
    scene_matrices, scene_frames = {}, {}
    u_levels = {(child, parent): new_u_level(child, parent) for child, parent in U_LEVELS}
    frame_times, data_seconds, inference_seconds, reference_seconds = [], 0.0, 0.0, 0.0
    modelmod.collect_decoder_stats(model, reset=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(frames):
            frame_started = time.perf_counter()
            data_started = time.perf_counter()
            frame = dataset[index]
            data_seconds += time.perf_counter() - data_started
            inference_started = time.perf_counter()
            probabilities, labels, _, _ = base_eval.frame_probabilities(model, frame, device)
            inference_seconds += time.perf_counter() - inference_started
            predicted = probabilities.argmax(-1).cpu().numpy()
            reference_predicted = None
            if reference_model is not None:
                reference_started = time.perf_counter()
                reference_probabilities, reference_labels, _, _ = base_eval.frame_probabilities(
                    reference_model, frame, device)
                reference_seconds += time.perf_counter() - reference_started
                if not np.array_equal(reference_labels, labels):
                    raise SystemExit(f"参照与本组的原始点标签不一致：{frame.get('name')}")
                reference_predicted = reference_probabilities.argmax(-1).cpu().numpy()
            coords = base_eval.original_coords(frame, geometry_group)
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted, labels)
            matrix += frame_matrix
            base_eval.accumulate_strata(strata, base_eval.strata_masks(coords, labels),
                                        predicted, labels)
            # §3.3 诊断：两级父格（只用真值构造分层，预测只用于统计）
            for (child_grid, parent_grid), level in u_levels.items():
                masks, counts = u_masks(coords, labels, child_grid, parent_grid)
                for key, value in counts.items():
                    level["counts"][key] += int(value)
                level["frames"] += 1
                accumulate_u(level, masks, predicted, labels, reference_predicted)
            if scenes is not None:
                scene = scenes[index]
                scene_matrix = scene_matrices.setdefault(scene, record.new_matrix())
                scene_matrix += frame_matrix
                scene_frames[scene] = scene_frames.get(scene, 0) + 1
            frame_times.append(time.perf_counter() - frame_started)
            if (index + 1) % 500 == 0:
                print(f"  {index + 1}/{frames} frames  mIoU="
                      f"{record.scores(matrix)['miou_pct']:.2f}  "
                      f"{time.perf_counter() - started:.0f}s")
    total_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    frame_times = np.asarray(frame_times, dtype=np.float64)

    diagnostics = {
        "schema": "ptv3_u_decoder_diagnostics_v1",
        "treatment": TREATMENT,
        "weight": str(weight),
        "reference_weight": str(reference_weight) if reference_weight else None,
        "reference_weight_epoch": reference_state.get("epoch") if reference_state else None,
        "point_level": ("原始点集（2.5 cm 预采样 inverse 回原点号）；父格/子格用该坐标取整近似"),
        "levels": [u_level_report(u_levels[key], reference_model is not None)
                   for key in U_LEVELS],
        "decoder_stats": modelmod.collect_decoder_stats(model, reset=True),
        "frames": frames,
        "test_aug_count": tta_info["test_aug_count"],
        "geometry_group": geometry_group,
        "command": " ".join(sys.argv),
    }
    record.write_json(output / "u_diagnostics.json", diagnostics)

    report = {
        "schema": "ptv3_u_decoder_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": TREATMENT,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "u_method": protocol_json.get("u_method"),
        "model_config": paths["ptv3_config"],
        "data_root": paths["data_root"],
        "frames": frames,
        "batch_size": 1,
        "subset": frames != values["validation_frames"],
        "condition": values["conditions"][0],
        "point_level": "5cm fragment index accumulation -> 2.5cm inverse -> original points",
        **record.scores(matrix),
        "strata": {name: record.scores(value) for name, value in sorted(strata.items())},
        "scene": {
            "scenes": len(scene_matrices),
            "source": scene_source,
            "frame_count": {scene: int(scene_frames[scene]) for scene in sorted(scene_matrices)},
            "confusion": {scene: scene_matrices[scene].tolist()
                          for scene in sorted(scene_matrices)},
        } if scenes is not None else {
            "scenes": 0, "source": scene_source, "frame_count": {}, "confusion": {},
            "degraded": "场景标识缺失，只在总体矩阵报告",
        },
        "test_aug_count": tta_info["test_aug_count"],
        "tta": tta_info,
        "geometry_group": geometry_group,
        "geometry_group_source": geometry_source,
        "u_diagnostics": {
            "path": "u_diagnostics.json",
            "reference_weight": str(reference_weight) if reference_weight else None,
            "levels": [{"level": entry["level"], "child_grid": entry["child_grid"],
                        "parent_grid": entry["parent_grid"], "parents": entry["parents"],
                        "single_child_parent_ratio": entry["single_child_parent_ratio"],
                        "multi_class_parent_ratio": entry["multi_class_parent_ratio"],
                        "strata": {name: {"support": value["support"],
                                          "miou_pct": (value["scores"] or {}).get("miou_pct")}
                                   for name, value in entry["strata"].items()}}
                       for entry in diagnostics["levels"]],
        },
        "timing": {
            "total_seconds": total_seconds,
            "data_seconds": data_seconds,
            "inference_seconds": inference_seconds,
            "reference_seconds": reference_seconds,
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
        report["comparison"] = {
            "baseline_summary": str(compare_to),
            "baseline_test_aug_count": 1,
            "delta_miou_pt": report["miou_pct"] - baseline["miou_pct"],
            "delta_macc_pt": report["macc_pct"] - baseline["macc_pct"],
            "delta_oa_pt": report["oa_pct"] - baseline["oa_pct"],
            "delta_per_class_iou_pt": {
                name: report["per_class"][name]["iou_pct"]
                - (baseline.get("per_class", {}).get(name) or {}).get("iou_pct", 0.0)
                for name in record.CLASS_NAMES},
        }
    else:
        report["comparison"] = None
        if args.tta == 10:
            report["comparison_note"] = "未提供 --compare-to；十组 TTA 与单次的差异未核对"

    record.write_json(output / "summary.json", report)
    print(f"[{TREATMENT}/tta{args.tta}] frames={frames} "
          f"mIoU={report['miou_pct']:.2f} mAcc={report['macc_pct']:.2f} "
          f"OA={report['oa_pct']:.2f} test_aug_count={report['test_aug_count']} "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    for entry in diagnostics["levels"]:
        print(f"  {entry['level']}：父格={entry['parents']} "
              f"单子点比例={entry['single_child_parent_ratio']} "
              f"多类父格比例={entry['multi_class_parent_ratio']:.4f} "
              f"多类父格 mIoU={(entry['strata']['multi_class_parent']['scores'] or {}).get('miou_pct')}")
    if report["comparison"]:
        print(f"  与单次差异：mIoU {report['comparison']['delta_miou_pt']:+.2f} pt，"
              f"mAcc {report['comparison']['delta_macc_pt']:+.2f} pt，"
              f"OA {report['comparison']['delta_oa_pt']:+.2f} pt")
    print(f"已写入 {output / 'summary.json'} 与 {output / 'u_diagnostics.json'}")


if __name__ == "__main__":
    main()
