"""PTv3 + EMA 0.999 —— 真实评测入口（6019 帧原始点，单次恒等 / 十组 TTA，主结果与对照各一份）。

与 `experiments/point/_ptv3_base/evaluate.py` 同一评测口径（逐片段前向 → 按 index 累加 softmax →
归一化 → 2.5 cm 预采样 `inverse` 回到原始点 → 16×16 混淆矩阵 → 分层/场景矩阵/耗时/峰值显存），
本入口只多做一件事：**按角色选择权重**
`--weight main` → `<run>/model/model_best.pth`（EMA 影子参数，预先指定的主结果）
`--weight raw`  → `<run>/model/model_best_raw.pth`（原参数，同一次训练的对照）

逐帧几何/概率/分层/场景矩阵等口径代码直接从底座 `evaluate.py` 按文件加载复用（不复制、不改写），
因此两套权重的终评完全同口径；`--tta 1` 与 `--tta 10`（五尺度 × 原向/翻转）都支持。

用法（服务器，仓库根目录）：

    # 主结果（EMA）单次恒等
    python experiments/point/ema_training/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/ema_training/configs/ema_50ep.json \\
        --run runs/ptv3_ema_999_r01 --weight main --tta 1 --gpu 0
    # 主结果十组 TTA：默认输出 runs/ptv3_ema_999_r01/eval_main_tta10
    python experiments/point/ema_training/evaluate.py ... --weight main --tta 10 --gpu 0
    # 对照（原参数）同样两条
    python experiments/point/ema_training/evaluate.py ... --weight raw --tta 1 --gpu 0

主结果 = EMA 参数（训练前预先指定，见 README）；raw 的分数只作对照，不用"取二者较高"进主表。
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))          # 底座模块（paths/setup/record/pipeline）
sys.path.insert(0, str(HERE))          # 本目录的 ema.py

import numpy as np
import torch

import ema as ema_module
import paths as pathmod
import record


def load_base_module(name, filename):
    """按文件加载底座模块（本目录也有 evaluate.py，显式按路径加载避免同名混淆）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")
CLASSES = record.CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True,
                        help="训练输出目录（含 model/model_best.pth 与 model/model_best_raw.pth）")
    parser.add_argument("--weight", required=True, choices=ema_module.ROLES,
                        help="main=EMA 影子参数（主结果）；raw=原参数（对照）")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", help="评测输出目录（默认 <run>/eval_<role>[_tta<n>]）")
    parser.add_argument("--compare-to", help="十组 TTA 时与同一角色的单次评测 summary.json 核对差异")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def weight_path(run, role):
    if role not in ema_module.WEIGHT_FILES:
        raise SystemExit(f"未知权重角色：{role}")
    return run / "model" / ema_module.WEIGHT_FILES[role]


def default_output(run_dir, role, tta):
    """默认输出目录：<run>/eval_<role>（十组 TTA 加 _tta10 后缀，避免覆盖单次结果）。"""
    suffix = "" if int(tta) == 1 else f"_tta{int(tta)}"
    return run_dir / f"eval_{role}{suffix}"


def main():
    args = parse_args()
    run_dir = pathmod.absolute_path(args.run)
    if not run_dir.is_dir():
        raise SystemExit(f"找不到训练输出目录：{run_dir}")
    output = (pathmod.absolute_path(args.out) if args.out
              else default_output(run_dir, args.weight, args.tta))
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu,
                                    "weight_role": args.weight})
    try:
        _main(args, run_dir, output)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed", "weight_role": args.weight})


def load_weight(path, role):
    """读取并核对权重：必须是本实验（treatment）训练出的、且角色与 --weight 一致。"""
    if not path.is_file():
        raise SystemExit(f"找不到权重：{path}（{ema_module.ROLE_DESCRIPTIONS[role]}）")
    state = torch.load(path, map_location="cpu", weights_only=False)
    treatment = (state.get("lab") or {}).get("treatment")
    if treatment != ema_module.TREATMENT:
        raise SystemExit(f"权重不是本实验的检查点（lab.treatment={treatment}，"
                         f"应为 {ema_module.TREATMENT}）；base 组（P0）请用底座 "
                         "experiments/point/_ptv3_base/evaluate.py 评测")
    recorded_role = state.get("role")
    if recorded_role != role:
        raise SystemExit(f"权重角色不一致：文件记 role={recorded_role}，--weight 要求 {role}"
                         f"（{path}）")
    return state


def _main(args, run_dir, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    paths = pathmod.load(args.paths)
    weight = weight_path(run_dir, args.weight)
    state = load_weight(weight, args.weight)
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None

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
    print(f"评测（{args.weight} / {ema_module.ROLE_DESCRIPTIONS[args.weight]}）：frames={frames} "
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

    report = {
        "schema": "ptv3_ema_training_eval_v1",
        "status": "completed",
        "treatment": ema_module.TREATMENT,
        "groups": protocol_json.get("groups"),
        "baseline": protocol_json.get("baseline"),
        "weight": str(weight),
        "weight_role": args.weight,
        "weight_role_description": ema_module.ROLE_DESCRIPTIONS[args.weight],
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "weight_ema": state.get("ema"),
        "protocol": protocol_json,
        "selection": {
            "primary_result": "ema",
            "secondary_result": "raw",
            "guard": "主结果预先指定为 EMA；不采用“作者报告与自身 EMA 版取较高”（选择性报告）",
            "note": "主结果与对照必须各自出全套数字；两者结论冲突时同时报告，不择优",
        },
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
        if baseline.get("weight_role") not in (None, args.weight):
            raise SystemExit(f"--compare-to 指向的 summary 是 {baseline.get('weight_role')} 角色的"
                             f"评测，与本次 --weight {args.weight} 不同；跨角色差值需单独说明")
        report["comparison"] = {
            "baseline_summary": str(compare_to),
            "baseline_test_aug_count": 1,
            "baseline_weight_role": baseline.get("weight_role"),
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
    print(f"[{ema_module.TREATMENT}/{args.weight}/tta{args.tta}] frames={frames} "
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
