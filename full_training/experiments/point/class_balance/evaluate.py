"""类别均衡 / 背景误报组 —— 评测入口（底座口径 + 固定混淆对 + 置信分布）。

口径与同组底座 `experiments/point/_ptv3_base/evaluate.py` **完全一致**（该模块直接复用：
逐片段前向 → 按片段 `index` 累加 softmax → 2.5 cm 预采样 `inverse` 回到**原始点**再算指标；
`--tta 1` 单次恒等、`--tta 10` 五尺度 × 原向/翻转；另报距离/语义边界分层、场景混淆矩阵、
耗时与峰值显存）。本文件新增的只有**报告项**，不改评测口径：

- **固定混淆对**（事先写进协议，不按验证集挑）：植被→摩托车、人造物→挂车，两个方向都报
  （背景真值→前景预测 = 该前景类的 FP 来源；前景真值→背景预测 = 该前景类的 FN 来源），
  并给出该前景类 FP 中来自对应背景大类的比例；
- **置信分布**：前景真值点、背景真值点、背景真值被判前景、以及“类别对命中”点的
  “最高前景置信”（10 个前景类的最大 softmax）分位数（1000 桶直方图近似，误差 ≤ 1/1000）。

这两个新增项**只作评测诊断**，不回灌训练、不用于挑例（训练期挖例只用训练 batch 的概率与
训练真值，见 `model.py::select_background_points`）。

`--method p0` 用于复用已有自训 P0（不训练）：`--weight` 缺省取协议里登记的 P0 权重，
只记录其 `lab.treatment`，不做本组检查；`freq`/`bgfp` 必须精确匹配本组 treatment。

用法（服务器，仓库根目录）：

    python experiments/point/class_balance/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/class_balance/configs/class_balance_50ep.json \\
        --method bgfp --weight runs/class_balance_bgfp_r01/model/model_best.pth \\
        --tta 1 --gpu 0 --out runs/class_balance_bgfp_r01/eval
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

PROTOCOL_CONFIG = HERE / "configs" / "class_balance_50ep.json"
QUANTILES = (0.5, 0.9, 0.95, 0.99)


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录同名文件（evaluate.py）混淆。"""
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
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG))
    parser.add_argument("--method", required=True, choices=("p0",) + modelmod.METHODS,
                        help="p0=复用已有自训；freq/bgfp=本组训练产物")
    parser.add_argument("--weight", help="model/model_best.pth（p0 缺省取协议登记的 P0 权重）")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def histogram_quantiles(counts, edges, quantiles=QUANTILES):
    """由直方图取分位数（桶内线性插值；近似值，误差 ≤ 桶宽）。"""
    counts = np.asarray(counts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    total = counts.sum()
    result = {}
    for quantile in quantiles:
        key = f"p{int(round(quantile * 100))}"
        if total <= 0:
            result[key] = None
            continue
        target = quantile * total
        index = int(np.searchsorted(np.cumsum(counts), target, side="left"))
        index = min(max(index, 0), len(counts) - 1)
        before = float(np.cumsum(counts)[index] - counts[index])
        fraction = 1.0 if counts[index] <= 0 else min(max((target - before) / counts[index], 0.0),
                                                      1.0)
        result[key] = float(edges[index] + fraction * (edges[index + 1] - edges[index]))
    return result


def confidence_report(state, bins):
    """把逐帧累计的置信直方图/和/计数整理成可 JSON 化的分布报告。"""
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    report = {
        "definition": "置信 = 10 个前景类的最大 softmax 概率（“最高前景置信”）",
        "bins": bins,
        "quantile_method": f"{bins} 桶直方图 + 桶内线性插值（近似，误差 ≤ {1.0 / bins:.4f}）",
        "groups": {},
    }
    for name, entry in sorted(state.items()):
        total = int(round(entry["count"]))
        counts = np.asarray(entry["histogram"], dtype=np.float64)
        report["groups"][name] = {
            "points": total,
            "mean": (float(entry["sum"]) / total) if total else None,
            "quantiles": histogram_quantiles(counts, edges),
            "bin_counts": [int(value) for value in counts],
            "bin_edges": [float(value) for value in edges],
            "histogram_note": "bin_centers=%s" % np.round(centers[:3], 4).tolist(),
        }
    return report


def confusion_pair_report(matrix, pair_list, scores):
    """固定类别对的两个方向计数 + 该前景类 FP/FN 里这一来源的占比。"""
    per_class = scores["per_class"]
    report = []
    for background_name, foreground_name in pair_list:
        background, foreground = modelmod.class_index(background_name), modelmod.class_index(foreground_name)
        gt_background_pred_foreground = int(matrix[background, foreground])
        gt_foreground_pred_background = int(matrix[foreground, background])
        foreground_fp = int(per_class[foreground_name]["fp"])
        foreground_fn = int(per_class[foreground_name]["fn"])
        report.append({
            "pair": f"{background_name}->{foreground_name}",
            "background_class": background_name,
            "foreground_class": foreground_name,
            "gt_background_points": int(per_class[background_name]["support"]),
            "gt_foreground_points": int(per_class[foreground_name]["support"]),
            "gt_background_pred_foreground": gt_background_pred_foreground,
            "gt_foreground_pred_background": gt_foreground_pred_background,
            "share_of_foreground_fp": (gt_background_pred_foreground / foreground_fp)
            if foreground_fp else None,
            "share_of_foreground_fn": (gt_foreground_pred_background / foreground_fn)
            if foreground_fn else None,
            "background_iou_pct": per_class[background_name]["iou_pct"],
            "foreground_iou_pct": per_class[foreground_name]["iou_pct"],
            "foreground_fp": foreground_fp,
            "foreground_fn": foreground_fn,
        })
    return report


def main():
    args = parse_args()
    output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu, "method": args.method})
    try:
        _main(args, output)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed", "method": args.method})


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    settings = modelmod.settings_from_protocol(protocol_json)
    paths = pathmod.load(args.paths)
    if args.weight:
        weight = pathmod.absolute_path(args.weight)
    elif args.method == "p0":
        recorded_weight = ((protocol_json.get("direct_comparison") or {}).get("p0") or {}).get(
            "weight")
        if not recorded_weight:
            raise SystemExit("--method p0 需要 --weight，或协议里登记 P0 权重路径")
        weight = pathmod.absolute_path(recorded_weight)
    else:
        raise SystemExit(f"--method {args.method} 必须给 --weight（本组训练产出的 model_best.pth）")
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读 model_best.pth）")

    state = torch.load(weight, map_location="cpu", weights_only=False)
    if "state_dict" not in state:
        raise SystemExit(f"权重文件缺少 state_dict 键（实际键 {sorted(state)}）："
                         "本入口只读训练产出的 model_best.pth；p0 历史权重若结构不同需先核对")
    recorded_treatment = (state.get("lab") or {}).get("treatment")
    modelmod.check_weight_treatment(recorded_treatment, args.method)

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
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
    print(f"评测：method={args.method} frames={frames} "
          f"test_aug_count={tta_info['test_aug_count']} "
          f"tta_spec_verified={tta_info['tta_spec_verified']} "
          f"scene_ids={'ok' if scenes is not None else 'missing'}")

    model = build_model(cfg.model)
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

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

    bins = settings["evaluation"]["confidence_bins"]
    foreground = np.asarray(settings["foreground_index"], dtype=np.int64)
    background = np.asarray(settings["background_index"], dtype=np.int64)
    foreground_tensor = torch.as_tensor(foreground, dtype=torch.long, device=device)
    pair_background = [modelmod.class_index(background_name)
                       for background_name, _ in settings["method_pairs"]]
    confidence_state = {
        "foreground_gt": {"count": 0.0, "sum": 0.0, "histogram": np.zeros(bins, dtype=np.int64)},
        "background_gt": {"count": 0.0, "sum": 0.0, "histogram": np.zeros(bins, dtype=np.int64)},
        "bg_gt_pred_fg": {"count": 0.0, "sum": 0.0, "histogram": np.zeros(bins, dtype=np.int64)},
        "pair_gt_pred_paired_fg": {"count": 0.0, "sum": 0.0,
                                   "histogram": np.zeros(bins, dtype=np.int64)},
    }
    edges = np.linspace(0.0, 1.0, bins + 1)

    matrix = record.new_matrix()
    strata = {}
    scene_matrices, scene_frames = {}, {}
    frame_times, data_seconds, inference_seconds = [], 0.0, 0.0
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
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted, labels)
            matrix += frame_matrix
            base_eval.accumulate_strata(strata, base_eval.strata_masks(
                base_eval.original_coords(frame, geometry_group), labels), predicted, labels)
            if scenes is not None:
                scene = scenes[index]
                scene_matrix = scene_matrices.setdefault(scene, record.new_matrix())
                scene_matrix += frame_matrix
                scene_frames[scene] = scene_frames.get(scene, 0) + 1

            # 置信分布（只作诊断）：最高前景置信 = 10 个前景类最大 softmax
            highest_foreground = probabilities[:, foreground_tensor].max(-1).values.cpu().numpy()
            observed = (labels >= 0) & (labels < record.CLASSES)
            foreground_gt = observed & np.isin(labels, foreground)
            background_gt = observed & np.isin(labels, background)
            bg_pred_fg = background_gt & np.isin(predicted, foreground)
            paired = np.zeros(len(labels), dtype=bool)
            for background_name, foreground_name in settings["method_pairs"]:
                paired |= (labels == modelmod.class_index(background_name)) & (
                    predicted == modelmod.class_index(foreground_name))
            for name, mask in (("foreground_gt", foreground_gt),
                               ("background_gt", background_gt),
                               ("bg_gt_pred_fg", bg_pred_fg),
                               ("pair_gt_pred_paired_fg", paired)):
                if not mask.any():
                    continue
                values_here = highest_foreground[mask]
                entry = confidence_state[name]
                entry["count"] += float(values_here.size)
                entry["sum"] += float(values_here.sum())
                entry["histogram"] += np.histogram(values_here, bins=edges)[0]

            frame_times.append(time.perf_counter() - frame_started)
            if (index + 1) % 500 == 0:
                print(f"  {index + 1}/{frames} frames  mIoU="
                      f"{record.scores(matrix)['miou_pct']:.2f}  "
                      f"{time.perf_counter() - started:.0f}s")
    total_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    frame_times = np.asarray(frame_times, dtype=np.float64)
    scores = record.scores(matrix)
    pair_names = set(pair_background) | {modelmod.class_index(name)
                                         for _, name in settings["method_pairs"]}

    report = {
        "schema": "class_balance_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "method": args.method,
        "treatment": recorded_treatment,
        "weight_treatment_note": ("p0 组复用历史自训权重，不做本组 treatment 检查"
                                  if args.method == "p0" else "与本组 treatment 精确匹配"),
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
        "point_level": "5cm fragment index accumulation -> 2.5cm inverse -> original points",
        **scores,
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
        "confusion_pairs": {
            "pairs": settings["evaluation"]["confusion_pairs"],
            "directions": protocol_json["eval"]["confusion_pair_directions"],
            "fixed_before_training": True,
            "used_for": "只作评测报告；不用于训练挑例（训练期挖例只用训练 batch 与训练真值）",
            "detail": confusion_pair_report(matrix, settings["evaluation"]["confusion_pairs"],
                                            scores),
            "background_false_positive_total": int(
                matrix[np.ix_(background, foreground)].sum()),
            "foreground_false_negative_total": int(
                matrix[np.ix_(foreground, background)].sum()),
            "background_classes": list(settings["background_classes"]),
            "foreground_classes": list(settings["foreground_classes"]),
            "pair_class_indices": sorted(int(value) for value in pair_names),
        },
        "confidence": confidence_report(confidence_state, bins),
        "test_aug_count": tta_info["test_aug_count"],
        "tta": tta_info,
        "geometry_group": geometry_group,
        "geometry_group_source": geometry_source,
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
        "judgement_rule": protocol_json["protocol_source"]["judgement"],
    }
    record.write_json(output / "summary.json", report)
    print(f"[{args.method}/tta{args.tta}] frames={frames} "
          f"mIoU={report['miou_pct']:.2f} mAcc={report['macc_pct']:.2f} "
          f"OA={report['oa_pct']:.2f} test_aug_count={report['test_aug_count']} "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    for entry in report["confusion_pairs"]["detail"]:
        print(f"  {entry['pair']}：gt背景→前景={entry['gt_background_pred_foreground']}"
              f"（占该前景类 FP {entry['share_of_foreground_fp']}），"
              f"gt前景→背景={entry['gt_foreground_pred_background']}"
              f"（占该前景类 FN {entry['share_of_foreground_fn']}）")
    for name, entry in report["confidence"]["groups"].items():
        print(f"  置信[{name}] points={entry['points']} mean={entry['mean']} "
              f"quantiles={entry['quantiles']}")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
