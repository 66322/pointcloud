"""占据辅助任务（`occupancy_aux`）—— 真实评测入口（6019 帧原始点，单次恒等 / 十组 TTA）。

三组共用同一个评测器：

| `--method` | 权重 | 说明 |
|---|---|---|
| `p0` | 已有自训 PTv3 base 权重（**不训练**） | 原始单帧对照 |
| `self` | `train.py --method self` 的 `model_best.pth` | 加装的占据头**不参与推理** |
| `history` | `train.py --method history` 的 `model_best.pth` | 同上 |

口径（§2.2 / §10.2，与底座 `_ptv3_base/evaluate.py` 一致，直接复用它的片段前向与分层函数）：

- 测试帧带 `fragment_list`：逐片段前向 → 按片段 `index` 累加 softmax → 归一化 → `origin_segment`/`inverse`
  还原到**原始点**再算指标；批量 1；
- `--tta 1` 显式 `[[]]` 恒等；`--tta 10` 沿用配置十组（五尺度 × 原向/翻转）并核对；
- 追加三块 §3.4 第五行的证据：
  1. **静态表面**：静态类子集（`static_classes`）的 mIoU/mAcc/OA 与逐类；
  2. **动态目标**：动态类子集（`dynamic_classes`）的同一组指标（拖影的语义侧证据）；
  3. **拖影探针**（`--occ-frames N`，只在 `self`/`history`）：用 `data.val` 原样采样点重算占据头，
     报告「本帧已判空而历史说占据」的体素被预测为占据的比例（动态/静态/未分类分列）；
     **只作诊断，不参与推理**（seg 结果永远只来自 `seg_logits`）；
- 历史读取成本：`--occ-frames N` 时记录历史帧读取 + 配准的每帧耗时；
- `--compare-to <对方 summary.json>`：输出与对方的 mIoU/静态/动态差值（单帧 vs 历史对比用）。

用法（服务器，仓库根目录）：

    # p0（复用已有自训权重）
    python experiments/point/occupancy_aux/evaluate.py --method p0 --paths configs/paths.local.json \\
        --config experiments/point/occupancy_aux/configs/occupancy_50ep.json \\
        --weight runs/<p0>/model/model_best.pth --tta 1 --gpu 0 --out runs/occupancy_p0_eval
    # self / history（同一条命令换 --method 与权重目录；拖影探针加 --occ-frames 30）
    python experiments/point/occupancy_aux/evaluate.py --method history --paths configs/paths.local.json \\
        --config experiments/point/occupancy_aux/configs/occupancy_50ep.json \\
        --weight runs/occupancy_history_r01/model/model_best.pth --tta 1 --gpu 0 \\
        --occ-frames 30 --out runs/occupancy_history_r01/eval \\
        --compare-to runs/occupancy_p0_eval/summary.json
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
sys.path.insert(0, str(HERE.parents[3]))       # 仓库根（pointcloud_lab）

import numpy as np
import torch

import model as modelmod
import paths as pathmod
import record

PROTOCOL_CONFIG = HERE / "configs" / "occupancy_50ep.json"
METHODS = ("p0",) + modelmod.METHODS


def load_base_module(name, filename):
    """按文件名显式加载底座模块（本目录也有 evaluate.py，不能靠 import 名）。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=METHODS,
                        help="p0=原始单帧对照；self/history=本组两个训练方法")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG))
    parser.add_argument("--weight", required=True, help="训练输出的 model/model_best.pth")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--compare-to", help="与对方 summary.json 对比（单帧 vs 历史）")
    parser.add_argument("--occ-frames", type=int, default=0,
                        help="占据/拖影诊断的帧数（用 data.val 原样采样点；0=不诊断）")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--allow-foreign-weight", action="store_true",
                        help="p0 允许加载非本底座 treatment 的历史自训权重（会写进 summary）")
    return parser.parse_args()


def subset_scores(matrix, indices):
    """按类别子集（静态/动态）重算 mIoU/mAcc/OA 与逐类 IoU（用同一张 16×16 矩阵）。"""
    matrix = np.asarray(matrix, dtype=np.int64)
    indices = list(indices)
    support = matrix.sum(1)[indices]
    predicted = matrix.sum(0)[indices]
    true_positive = matrix.diagonal()[indices]
    false_positive = predicted - true_positive
    false_negative = support - true_positive
    union = true_positive + false_positive + false_negative
    iou = np.where(union > 0, true_positive / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, true_positive / np.maximum(support, 1), 0.0)
    return {
        "classes": [record.CLASS_NAMES[index] for index in indices],
        "miou_pct": float(100.0 * iou.mean()) if len(indices) else None,
        "macc_pct": float(100.0 * accuracy.mean()) if len(indices) else None,
        "oa_pct": (float(100.0 * true_positive.sum() / max(int(support.sum()), 1))
                   if int(support.sum()) else None),
        "labelled_points": int(support.sum()),
        "per_class": {record.CLASS_NAMES[index]: {
            "iou_pct": float(100.0 * iou[position]),
            "support": int(support[position]), "tp": int(true_positive[position]),
            "fp": int(false_positive[position]), "fn": int(false_negative[position]),
            "predicted": int(predicted[position])}
            for position, index in enumerate(indices)},
    }


def occupancy_diagnostic(model, dataset, frames, device, settings):
    """占据/拖影诊断：**只用训练期占据头做证据，不参与推理**。"""
    from pointcept.datasets import point_collate_fn

    frames = min(int(frames), len(dataset))
    statistics, frames_stats, reports = [], [], []
    model.eval()
    with torch.no_grad():
        for index in range(frames):
            sample = dataset[index]
            stats = sample.pop(modelmod.STATS_KEY, None)
            # 上游 collate 只处理它认识的键：逐点查询键先取出，单帧时行序一致，collate 后并回
            occupancy = {key: sample.pop(key) for key in modelmod.POINT_KEYS}
            data = point_collate_fn([sample])
            data.update(occupancy)
            data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                          else value) for key, value in data.items()}
            result = model(data)
            report = result.get("occ")
            if report is None:
                raise SystemExit("占据诊断拿不到占据结果：权重或数据侧接线不对"
                                 "（README「未验证」第 3/4 条）")
            reports.append(report)
            if stats:
                frames_stats.append(stats)
    if not reports:
        return None
    query_total = sum(int(report["queries"]) for report in reports)
    bce_weighted = sum((report["bce_raw"] or 0.0) * int(report["valid"]) for report in reports)
    valid_total = sum(int(report["valid"]) for report in reports)
    summary = {
        "frames": frames,
        "queries": query_total,
        "positive": int(sum(report["positive"] for report in reports)),
        "negative": int(sum(report["negative"] for report in reports)),
        "bce_raw": (bce_weighted / valid_total) if valid_total else None,
        "bce_weighted": (settings["bce_weight"] * bce_weighted / valid_total
                         if valid_total else None),
        "dynamic": {key: int(sum((report.get("dynamic") or {}).get(key, 0) for report in reports))
                    for key in ("queries", "positive")},
        "static": {key: int(sum((report.get("static") or {}).get(key, 0) for report in reports))
                   for key in ("queries", "positive")},
        "unclassified": {key: int(sum((report.get("unclassified") or {}).get(key, 0)
                                      for report in reports))
                         for key in ("queries", "positive")},
        "smear_probe": {key: int(sum((report.get("probe") or {}).get(key, 0) for report in reports))
                        for key in ("queries", "occupied", "dynamic_queries",
                                    "dynamic_occupied", "static_queries", "static_occupied")},
        "dataset": modelmod.merge_stats([modelmod.aggregate_stats(frames_stats)]
                                        if frames_stats else []),
        "note": "占据头只在训练期使用；推理只用 seg_logits，本块不改变任何分割指标",
    }
    probe = summary["smear_probe"]
    summary["smear_probe"]["occupied_rate"] = (
        probe["occupied"] / probe["queries"] if probe["queries"] else None)
    summary["smear_probe"]["dynamic_occupied_rate"] = (
        probe["dynamic_occupied"] / probe["dynamic_queries"]
        if probe["dynamic_queries"] else None)
    summary["smear_probe"]["static_occupied_rate"] = (
        probe["static_occupied"] / probe["static_queries"]
        if probe["static_queries"] else None)
    return summary


def main():
    args = parse_args()
    output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu, "method": args.method})
    try:
        _main(args, output)
    except BaseException as failure:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(failure).__name__}: {failure}"})
        raise
    record.write_json(status_path, {"status": "completed"})


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    settings = modelmod.with_class_indices(modelmod.settings_from_protocol(protocol_json),
                                           record.CLASS_NAMES)
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    if args.method == "p0" and args.occ_frames:
        raise SystemExit("p0 组没有占据头（不训练），--occ-frames 只用于 self/history")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None
    state = torch.load(weight, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    expected = "ptv3_base" if args.method == "p0" else modelmod.treatment_for(args.method)
    if recorded != expected:
        if args.method == "p0" and args.allow_foreign_weight:
            pass                       # 允许复用历史 P0 权重，来源写进 summary
        else:
            raise SystemExit(f"权重不是本组的检查点（lab.treatment={recorded}，应为 {expected}）；"
                             "复用历史 P0 权重时显式加 --allow-foreign-weight")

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
    diagnostic_keys = None
    if args.occ_frames:
        diagnostic_keys = modelmod.register_occupancy_keys(cfg.data.val)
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
    install_info = None
    if args.method != "p0":
        install_info = modelmod.install_occupancy(model, protocol_json, args.method,
                                                  class_names=record.CLASS_NAMES)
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
            frame_times.append(time.perf_counter() - frame_started)
            if (index + 1) % 500 == 0:
                print(f"  {index + 1}/{frames} frames  mIoU="
                      f"{record.scores(matrix)['miou_pct']:.2f}  "
                      f"{time.perf_counter() - started:.0f}s")
    total_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    frame_times = np.asarray(frame_times, dtype=np.float64)

    occupancy_report = None
    if args.occ_frames:
        diagnostic = build_dataset(cfg.data.val)
        if len(diagnostic) != values["validation_frames"]:
            raise SystemExit(f"占据诊断用的 data.val 帧数 {len(diagnostic)} 与协议登记值不一致")
        modelmod.RawOccupancyFields().install(diagnostic)
        history_reader = None
        if args.method in modelmod.HISTORY_METHODS:
            raw_root = paths.get("raw_root")
            if not raw_root:
                raise SystemExit("history 组的占据诊断需要 paths.local.json 的 raw_root")
            sample_json = paths.get("nuscenes_samples")
            if not sample_json:
                candidate = Path(raw_root) / "v1.0-trainval" / "sample.json"
                sample_json = str(candidate) if candidate.is_file() else None
            history_reader = modelmod.HistoryReader(diagnostic, raw_root, settings["history"],
                                                    sample_json)
        wrapped = modelmod.OccupancyDataset(diagnostic, method=args.method, settings=settings,
                                           seed=values["seed"], history_reader=history_reader)
        occupancy_report = occupancy_diagnostic(model, wrapped, args.occ_frames, device, settings)
        print(f"占据/拖影诊断：frames={occupancy_report['frames']} "
              f"queries={occupancy_report['queries']} "
              f"bce={occupancy_report['bce_raw']} "
              f"探针占据率={occupancy_report['smear_probe']['occupied_rate']}")

    scores = record.scores(matrix)
    report = {
        "schema": "ptv3_occupancy_aux_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "method": args.method,
        "treatment": ("ptv3_base" if args.method == "p0" else modelmod.treatment_for(args.method)),
        "personal_model": args.method != "p0",
        "occupancy_install": install_info,
        "inference_uses_occupancy_head": False,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_treatment": recorded,
        "weight_is_foreign": recorded != expected,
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
        "static_surface": subset_scores(matrix, settings["static_indices"]),
        "dynamic_objects": subset_scores(matrix, settings["dynamic_indices"]),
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
        "occupancy_diagnostic": occupancy_report,
        "diagnostic_keys_registered": diagnostic_keys,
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
    }
    if compare_to:
        reference = json.loads(compare_to.read_text(encoding="utf-8"))
        report["comparison"] = {
            "reference_summary": str(compare_to),
            "reference_method": reference.get("method"),
            "reference_miou_pct": reference.get("miou_pct"),
            "delta_miou_pt": scores["miou_pct"] - float(reference.get("miou_pct", 0.0)),
            "delta_macc_pt": scores["macc_pct"] - float(reference.get("macc_pct", 0.0)),
            "delta_oa_pt": scores["oa_pct"] - float(reference.get("oa_pct", 0.0)),
            "delta_static_miou_pt": (
                report["static_surface"]["miou_pct"]
                - float((reference.get("static_surface") or {}).get("miou_pct") or 0.0)),
            "delta_dynamic_miou_pt": (
                report["dynamic_objects"]["miou_pct"]
                - float((reference.get("dynamic_objects") or {}).get("miou_pct") or 0.0)),
            "delta_per_class_iou_pt": {
                name: report["per_class"][name]["iou_pct"]
                - float(((reference.get("per_class") or {}).get(name) or {}).get("iou_pct", 0.0))
                for name in record.CLASS_NAMES},
            "note": "单帧 vs 历史的口径差：两组同协议同评测，只差训练期附加任务",
        }
    else:
        report["comparison"] = None

    record.write_json(output / "summary.json", report)
    print(f"[{report['treatment']}/tta{args.tta}] frames={frames} "
          f"mIoU={report['miou_pct']:.2f} mAcc={report['macc_pct']:.2f} "
          f"OA={report['oa_pct']:.2f} 静态={report['static_surface']['miou_pct']:.2f} "
          f"动态={report['dynamic_objects']['miou_pct']:.2f} "
          f"test_aug_count={report['test_aug_count']} peak={report['peak_gpu_mb']}MB "
          f"total={total_seconds:.0f}s")
    if report["comparison"]:
        print(f"  与参考差异：mIoU {report['comparison']['delta_miou_pt']:+.2f} pt，"
              f"静态 {report['comparison']['delta_static_miou_pt']:+.2f} pt，"
              f"动态 {report['comparison']['delta_dynamic_miou_pt']:+.2f} pt")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
