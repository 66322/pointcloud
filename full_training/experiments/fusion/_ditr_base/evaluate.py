"""D0（DITR 完整复现）—— 评测入口：三条件（clean / only_front / none）+ 可选十组 TTA。

口径（与训练期验证、项目旧评测一致，不改写）：

- 读 ``model/model_best.pth``（验证最佳权重，不读恢复权重）；
- 全 6,019 帧、批量 1、默认单次恒等变换（``--tta 1``），逐 ``fragment_list`` 前向 ->
  ``index`` 累加概率 -> 质量归一化 -> ``origin_segment``/``inverse`` 回填**原始点**再计分；
- 相机条件只改 ``image_mask``：``only_front`` 只留 CAM_FRONT，``none`` 全关（点上无投影即走上游
  缺失向量）；模型结构与图像前向不跳过 —— ``--skip-vision``（真跳过视觉编码）**未实现**，见 README；
- ``--tta 10``：五尺度（0.9/0.95/1.0/1.05/1.1）× 原向/翻转，共十组，逐组回填到原始点后累加概率、
  最后取 argmax；``test_aug_count`` 记录实际组数；
- 分层：全点、0–20/20–40/≥40 m、语义边界/内部、视锥内/外；视锥按**当前条件**的投影掩码定义
  （clean = 六路原始视锥；none 下全部落在视锥外，如实记录）；
- 结果写 ``<out>/<condition>/summary.json`` + ``status.json`` + ``eval_config.py``。

用法（服务器，工作目录为仓库根）：

    python experiments/fusion/_ditr_base/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/_ditr_base/configs/ditr_nuscenes_50ep.json \\
        --weight runs/ditr_d0_nuscenes_r01/model/model_best.pth \\
        --condition clean --tta 10 --gpu 0 --out runs/ditr_d0_nuscenes_r01/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import record

DEFAULT_CONFIG = HERE / "configs/ditr_nuscenes_50ep.json"
UNIMPLEMENTED = {
    "skip_vision": "未实现：D0 的 none 条件仍走上游 get_image_feat（不跳视觉编码），"
                   "真跳过只作为分析项登记，本次不提供开关",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="协议 JSON")
    parser.add_argument("--condition", choices=("clean", "only_front", "none"),
                        help="输入条件")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="测试增强组数：1=单次恒等；10=五尺度×原/翻")
    parser.add_argument("--weight", help="待评权重，默认 <out 的训练目录>/model/model_best.pth")
    parser.add_argument("--train-out", help="训练输出目录；与 --weight 二选一")
    parser.add_argument("--out", help="评测根目录；结果写 <out>/<condition>/summary.json")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--allow-subset", action="store_true", help="允许少于 6019 帧（调试用）")
    parser.add_argument("--self-check", action="store_true",
                        help="无数据/GPU：import、常量、指标折算、TP/FP/FN 自检")
    return parser.parse_args()


def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


tta_pipelines = record.tta_pipelines


def strata_masks(coords, frustum, labels, *, cell_size=1.0):
    """原始点上的分层掩码：全点、距离三段、语义边界/内部、视锥内/外。"""
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels)
    distance = np.linalg.norm(coords[:, :3], axis=1)
    cells = np.floor(coords / cell_size).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    boundary = np.zeros(len(coords), dtype=bool)
    observed = (labels >= 0) & (labels < record.CLASSES)
    if observed.any() and len(counts):
        low = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full(len(counts), -1, dtype=np.int64)
        np.minimum.at(low, inverse[observed], labels[observed])
        np.maximum.at(high, inverse[observed], labels[observed])
        boundary = (high > low)[inverse]
    frustum = np.asarray(frustum, dtype=bool)
    return {
        "all": np.ones(len(coords), dtype=bool),
        "dist_0_20": distance < 20.0,
        "dist_20_40": (distance >= 20.0) & (distance < 40.0),
        "dist_40_plus": distance >= 40.0,
        "boundary": boundary,
        "interior": ~boundary,
        "frustum_in": frustum,
        "frustum_out": ~frustum,
    }


def accumulate_strata(matrices, masks, predicted, labels):
    labels = record.check_labels(labels)
    keep_all = (labels >= 0) & (labels < record.CLASSES)
    for name, mask in masks.items():
        matrix = matrices.setdefault(name, np.zeros((record.CLASSES, record.CLASSES),
                                                   dtype=np.int64))
        keep = mask & keep_all
        if not keep.any():
            continue
        matrix += record.matrix_from(predicted[keep], labels[keep])
    return matrices


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    if args.self_check:
        passed = record.self_check(config_path)
        print("自检通过：")
        for name in passed:
            print(f"  - {name}")
        return
    for name in ("paths", "out", "condition"):
        if getattr(args, name) is None:
            raise SystemExit(f"评测需要 --{name}（--self-check 除外）")
    if not args.weight and not args.train_out:
        raise SystemExit("评测需要 --weight（model_best.pth）或 --train-out（训练输出目录）")
    output_root = absolute(args.out)
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    import paths as paths_module

    paths = paths_module.load(args.paths)
    weight = (absolute(args.weight) if args.weight
              else absolute(Path(args.train_out) / "model/model_best.pth"))
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读 model_best.pth）")
    condition_out = output_root / args.condition
    condition_out.mkdir(parents=True, exist_ok=True)
    status_path = condition_out / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu,
                                       "condition": args.condition},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        summary = _main(args, protocol, paths, weight, condition_out, paths_module)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "condition": args.condition,
                                       "test_aug_count": summary["test_aug_count"]},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, protocol, paths, weight, output, paths_module):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import checkpoint
    import pipeline
    import setup

    state = checkpoint.load_best_state(weight)
    saved_run = (state.get("lab") or {}).get("run_id")
    if saved_run != protocol["id"]:
        raise SystemExit(f"权重记录的 run_id={saved_run} 与协议 {protocol['id']} 不一致")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    provenance = paths_module.enter_upstream(paths)

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    cfg, audit = setup.build_config(paths, protocol, output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    cfg.dump(str(output / "eval_config.py"))

    model = build_model(cfg.model)
    frozen = pipeline.freeze_vision(model)
    stripped = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    model.load_state_dict(stripped, strict=True)
    model.to(device).eval()

    pipelines = tta_pipelines(protocol, args.tta)
    cfg.data.test.test_cfg.aug_transform = pipelines
    dataset = pipeline.condition_dataset(build_dataset(cfg.data.test), args.condition)
    frames = len(dataset)
    if frames != record.VALIDATION_FRAMES and not args.allow_subset:
        raise SystemExit(f"评测帧数 {frames} 与协议登记值 {record.VALIDATION_FRAMES} 不一致"
                         "（确需子集请加 --allow-subset）")

    scene_mapping = record.frame_scene_map(paths, [dataset.get_data_name(i) for i in range(frames)])
    scene_tokens, scene_rows = record.scene_layout(
        scene_mapping, [dataset.get_data_name(i) for i in range(frames)])
    scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)

    matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    strata_matrices = {}
    frame_seconds = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(frames):
            started = time.perf_counter()
            frame = dataset[index]
            probabilities, labels, _, _, _, _ = record.frame_probabilities(
                model, frame, device, with_loss=False)
            coords, frustum, _ = dataset.get_data.original
            masks = strata_masks(coords, frustum, labels)
            predicted_original = probabilities.argmax(-1).cpu().numpy()
            confusion = record.matrix_from(predicted_original, labels)
            matrix += confusion
            scene_matrix[scene_rows[index]] += confusion.reshape(-1)
            accumulate_strata(strata_matrices, masks, predicted_original, labels)
            frame_seconds.append(time.perf_counter() - started)

    seconds = np.asarray(frame_seconds, dtype=np.float64)
    metrics = record.scores(matrix)
    summary = {
        "condition": args.condition, "weight": str(weight), "frames": frames,
        "test_aug_count": len(pipelines), "tta": args.tta,
        "tta_pipelines": pipelines,
        "best_epoch": state.get("epoch"),
        "best_validation_miou": (state.get("validation") or {}).get("miou_pct"),
        "run_id": saved_run, "protocol_id": protocol["id"],
        "point_level": "fragment_list 前向 -> index 累加概率 -> 质量归一化 -> origin_segment/inverse 回填原始点",
        "condition_semantics": {
            "clean": "六路相机原始掩码",
            "only_front": "只保留 CAM_FRONT，其余相机 image_mask 关闭；模型结构与图像前向不变",
            "none": "六路 image_mask 全关；点上无投影走上游缺失向量；不跳过视觉编码前向",
        }[args.condition],
        "skipped_vision": False, "unimplemented": UNIMPLEMENTED,
        "initialization": {
            "initial_weight": "empty（训练时）；本次评测加载 model_best.pth",
            "dino": protocol["protocol"]["dino"],
            "dino_config_switch": audit["dinov2_frozen_config"],
            "frozen": frozen,
        },
        "overall": metrics, "per_class": metrics["per_class"],
        "strata": {name: record.scores(value) for name, value in sorted(strata_matrices.items())},
        "strata_definition": {
            "dist": "原始点传感器坐标欧氏距离 [0,20) / [20,40) / [40,∞) m",
            "boundary": "1 m 体素内标签极差 > 0（同格异类）",
            "frustum": "按当前条件的逐点投影掩码（clean=六路原始视锥；none 全在视锥外）",
        },
        "scenes": len(scene_tokens),
        "scene_confusion": {token: scene_matrix[row].tolist()
                            for row, token in enumerate(scene_tokens)},
        "timing": {"frames": frames, "total_seconds": float(seconds.sum()),
                   "mean_ms": float(1000 * seconds.mean()),
                   "median_ms": float(1000 * np.median(seconds)),
                   "p95_ms": float(1000 * np.percentile(seconds, 95))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "protocol": protocol, "config_audit": audit, "provenance": provenance,
    }
    record.write_json(output / "summary.json", summary)
    print(f"[{args.condition}/tta{len(pipelines)}] frames={frames} "
          f"mIoU={metrics['miou_pct']:.2f} mAcc={metrics['macc_pct']:.2f} "
          f"OA={metrics['oa_pct']:.2f} 中位耗时={summary['timing']['median_ms']:.1f} ms/帧")
    return summary


if __name__ == "__main__":
    main()
