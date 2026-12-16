"""整束/均匀回波稀疏 —— 评测入口（底座口径 + `--sparsity/--sparsity-mode` 条件）。

口径与同组底座 `experiments/point/_ptv3_base/evaluate.py` **完全一致**（该模块直接复用：
逐片段前向 → 按片段 `index` 累加 softmax → 2.5 cm 预采样 `inverse` 回到**原始点**再算指标；
`--tta 1` 单次恒等、`--tta 10` 五尺度 × 原向/翻转；另报距离/语义边界分层、场景混淆矩阵、
耗时与峰值显存）。本文件新增的只有**输入条件**：评测时在 `dataset.get_data`（任何体素化、
分片、增强之前）对原始点施加与训练同一种稀疏，用于

    clean      正常全点（--sparsity 0，与底座评测同一口径，p0 直接复用底座）
    beam_0.2 / uniform_0.2   训练见过的稀疏度（beam 组的训练条件）
    beam_0.5 / uniform_0.5   未参与训练的稀疏度（目标雷达零适配）
    beam_0.7 / uniform_0.7   更极端的零适配

注意：稀疏条件只在**保留点**上算 mIoU/mAcc/OA（被移除点没有输入也没有预测），
逐类 support 必然下降，读数必须与 clean 分开；`summary.json.sparsity` 记录每帧移除比与
整束移除数分布，便于核对注入量。

用法（服务器，仓库根目录）：

    python experiments/point/beam_sparsify/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/beam_sparsify/configs/beam_50ep.json \\
        --weight runs/beam_sparsify_beam_r01/model/model_best.pth \\
        --sparsity 0.2 --sparsity-mode beam --tta 1 --gpu 0 \\
        --out runs/beam_sparsify_beam_r01/eval_beam_0.2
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

import augmentation
import paths as pathmod
import record

PROTOCOL_CONFIG = HERE / "configs" / "beam_50ep.json"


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
    parser.add_argument("--weight", required=True, help="本组训练的 model/model_best.pth")
    parser.add_argument("--sparsity", type=float, default=0.0,
                        help="移除比例：0（clean）/0.2（训练条件）/0.5/0.7（零适配）")
    parser.add_argument("--sparsity-mode", choices=augmentation.METHODS + ("none",),
                        default="none", help="beam=整束；uniform=同帧等点数随机；sparsity=0 时忽略")
    parser.add_argument("--sparsity-prob", type=float, default=None,
                        help="逐帧施加稀疏的概率（默认取协议 eval_prob=1.0：每帧都稀疏）")
    parser.add_argument("--ring-source", choices=("auto", "raw", "approx"), default=None,
                        help="线号来源（默认取协议 sparsity.ring_source）")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def condition_name(sparsity, mode):
    return "clean" if sparsity <= 0 else f"{mode}_{sparsity:g}"


def main():
    args = parse_args()
    output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu})
    try:
        _main(args, output)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed"})


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    settings = augmentation.settings_from_protocol(protocol_json)
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")

    # 稀疏条件核对：比例/模式必须落在协议登记集合内，避免临时改口径
    if args.sparsity < 0 or args.sparsity > 1:
        raise SystemExit(f"--sparsity 必须在 [0, 1]，实际 {args.sparsity}")
    if args.sparsity > 0:
        if args.sparsity_mode not in augmentation.METHODS:
            raise SystemExit("--sparsity>0 时必须给 --sparsity-mode beam|uniform")
        if args.sparsity not in settings["eval_sparsities"]:
            raise SystemExit(f"--sparsity {args.sparsity} 不在协议登记集合 "
                             f"{settings['eval_sparsities']} 内（新增条件请先写进协议 JSON）")
        if settings["ring_source"] and args.ring_source is None:
            args.ring_source = settings["ring_source"]
    elif args.sparsity_mode != "none":
        raise SystemExit("--sparsity 0 是 clean 条件，不能同时指定 --sparsity-mode")
    sparsity_prob = (settings["eval_prob"] if args.sparsity_prob is None
                     else float(args.sparsity_prob))

    state = torch.load(weight, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded not in augmentation.TREATMENTS.values():
        raise SystemExit(f"权重不是本组的检查点（lab.treatment={recorded}；"
                         f"应为 {sorted(augmentation.TREATMENTS.values())}）。"
                         "p0/clean 条件请用底座 experiments/point/_ptv3_base/evaluate.py")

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

    # 稀疏施加点：dataset.get_data（体素化/分片/增强之前），评测阶段用固定伪 epoch
    view = None
    sparse_settings = None
    if args.sparsity > 0:
        sparse_settings = dict(settings, method=args.sparsity_mode, ratio=float(args.sparsity),
                               prob=sparsity_prob, ring_source=args.ring_source or "auto",
                               passthrough_origin_index=False)
        view = augmentation.attach_sparsity(
            dataset, sparse_settings, seed=values["seed"],
            epoch_value=augmentation.FixedEpoch(augmentation.EVAL_PHASE))
    source = view if view is not None else dataset

    print(f"评测：frames={frames} test_aug_count={tta_info['test_aug_count']} "
          f"tta_spec_verified={tta_info['tta_spec_verified']} "
          f"scene_ids={'ok' if scenes is not None else 'missing'} "
          f"condition={condition_name(args.sparsity, args.sparsity_mode)}")

    model = build_model(cfg.model)
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    probe_fragments = source[0].get("fragment_list")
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
    sparsity_stats = augmentation.empty_epoch_stats()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(frames):
            frame_started = time.perf_counter()
            data_started = time.perf_counter()
            frame = source[index]
            data_seconds += time.perf_counter() - data_started
            if view is not None:
                meta = frame.get(augmentation.STATUS_KEY)
                if meta is None:
                    raise RuntimeError("稀疏帧缺少统计：插入点未生效，拒绝按未知条件评测")
                augmentation.accumulate_epoch_stats(
                    sparsity_stats, augmentation.merge_batch([meta]))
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
    condition = condition_name(args.sparsity, args.sparsity_mode)

    report = {
        "schema": "beam_sparsify_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": recorded,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "model_config": paths["ptv3_config"],
        "data_root": paths["data_root"],
        "frames": frames,
        "batch_size": 1,
        "subset": frames != values["validation_frames"],
        "condition": condition,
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
        "sparsity": {
            "applied": args.sparsity > 0,
            "condition": condition,
            "ratio": float(args.sparsity),
            "mode": args.sparsity_mode if args.sparsity > 0 else None,
            "prob": sparsity_prob if args.sparsity > 0 else 0.0,
            "insertion": "dataset.get_data(index) 返回处（体素化/分片/增强之前）",
            "rng": ("seed=%d + 评测伪阶段 %d + 帧号派生；numpy PCG64"
                    % (values["seed"], augmentation.EVAL_PHASE)) if args.sparsity > 0 else None,
            "ring_source_setting": (sparse_settings or settings)["ring_source"],
            "metric_note": "只在保留点上算指标：逐类 support 会低于 clean 条件，不与 clean 直接横比绝对点数",
            "stats": augmentation.epoch_stats_row(0, sparsity_stats) if args.sparsity > 0 else None,
        },
        "comparison_note": ("clean 条件请用底座 evaluate.py 的同一权重结果对照；"
                            "跨条件比较只看同一权重、同一 test_aug_count 的差值"),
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
    record.write_json(output / "summary.json", report)
    print(f"[{condition}/tta{args.tta}] frames={frames} "
          f"mIoU={report['miou_pct']:.2f} mAcc={report['macc_pct']:.2f} "
          f"OA={report['oa_pct']:.2f} test_aug_count={report['test_aug_count']} "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    if report["sparsity"]["stats"]:
        stats = report["sparsity"]["stats"]
        print(f"  稀疏注入：frames={stats['frames']} sparse={stats['sparse_frames']} "
              f"removed={stats['removed_points']}/{stats['points']} "
              f"({stats['removed_fraction']:.4f}) "
              f"whole_beams={stats['whole_beams_removed']} "
              f"approx_ring={stats['approx_ring_frames']}")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
