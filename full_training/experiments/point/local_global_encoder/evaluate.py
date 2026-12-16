"""E 组真实评测入口 —— 薄封装：口径与 `_ptv3_base/evaluate.py` 完全共用，只多一步编码器安装。

评测口径（方案 §2.2、§10.2；全部复用底座函数，不另写一套）：
`fragment_list` 逐片段前向 → 按 `index` 累加 softmax → 归一化 → `origin_segment`/`inverse`
还原到**原始点** → 16×16 混淆矩阵 → mIoU/mAcc/OA/逐类/分层/场景矩阵/耗时/显存。
`--tta 1` 单次恒等（6019 帧原始点），`--tta 10` 五尺度 × 原向/翻转十组；`--compare-to` 与单次对比。

与底座唯一差别：`build_model` 之后调用 `model.install_encoder`（同一份 `model.py`），
再加 `mechanism` 与推理期机制统计（每帧摘要数、局部卷积/区域注意力计时）。

用法（服务器，仓库根目录）：

    python experiments/point/local_global_encoder/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/local_global_encoder/configs/encoder_50ep.json \\
        --weight runs/local_global_encoder_r01/model/model_best.pth --tta 1 --gpu 0 \\
        --out runs/local_global_encoder_r01/eval
"""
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

import model as encoder
import paths as pathmod
import record

CLASSES = record.CLASSES


def load_base_evaluate():
    """按文件加载底座评测模块（本目录的文件也叫 evaluate.py，显式按路径加载）。"""
    spec = importlib.util.spec_from_file_location("base_evaluate", BASE / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["base_evaluate"] = module
    spec.loader.exec_module(module)
    return module


evaluation = load_base_evaluate()


def main():
    args = evaluation.parse_args()          # CLI 与底座一致：--paths/--config/--weight/--tta/--gpu/--out
    output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu,
                                    "treatment": encoder.TREATMENT})
    try:
        _main(args, output)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed", "treatment": encoder.TREATMENT})


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None
    state = torch.load(weight, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded != encoder.TREATMENT:
        raise SystemExit(f"权重不是本实验组的检查点（lab.treatment={recorded}，"
                         f"应为 {encoder.TREATMENT}）")

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset
    from pointcept.utils.env import set_seed
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_base as api

    import setup

    cfg = setup.build_eval_config(paths, values, output)
    aug_groups, tta_info = evaluation.apply_test_augments(cfg.data.test.test_cfg, args.tta)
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
          f"scene_ids={'ok' if scenes is not None else 'missing'}")

    model = build_model(cfg.model)
    mechanism = encoder.install_encoder(model, api, protocol_json)
    print(f"编码器替换：{encoder.describe(mechanism)}")
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()
    encoder.reset_encoder_stats(model)

    probe_fragments = dataset[0].get("fragment_list")
    if not probe_fragments:
        raise SystemExit("测试帧缺少 fragment_list：官方配置的 test_mode 未按预期分片，"
                         "无法按原始点回填评测（不得改用合成批）")
    identity_index = evaluation.identity_group_index(cfg.data.test.test_cfg)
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
            probabilities, labels, _, _ = evaluation.frame_probabilities(model, frame, device)
            inference_seconds += time.perf_counter() - inference_started
            predicted = probabilities.argmax(-1).cpu().numpy()
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted, labels)
            matrix += frame_matrix
            evaluation.accumulate_strata(strata, evaluation.strata_masks(
                evaluation.original_coords(frame, geometry_group), labels), predicted, labels)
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

    report = {
        "schema": "local_global_encoder_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": encoder.TREATMENT,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "mechanism": mechanism,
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
        "encoder_stats": encoder.encoder_stats(model),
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
    print(f"[{encoder.TREATMENT}/tta{args.tta}] frames={frames} "
          f"mIoU={report['miou_pct']:.2f} mAcc={report['macc_pct']:.2f} "
          f"OA={report['oa_pct']:.2f} test_aug_count={report['test_aug_count']} "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    if report["comparison"]:
        print(f"  与单次差异：mIoU {report['comparison']['delta_miou_pt']:+.2f} pt，"
              f"mAcc {report['comparison']['delta_macc_pt']:+.2f} pt，"
              f"OA {report['comparison']['delta_oa_pt']:+.2f} pt")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
