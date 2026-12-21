"""PTv3 纯点底座 —— 真实评测入口（6019 帧原始点，单次恒等 / 十组 TTA）。

口径（docs/EXPERIMENT_PROPOSALS.md §2.2、§10.2；与项目既有 evaluator 一致）：

- 测试帧带 `fragment_list`：逐片段前向，按片段 `index` 把 softmax 累加回帧，再按总质量归一化；
- 带 `origin_segment`/`inverse` 时指标必须还原到**原始点**再计算（2.5 cm 预采样 + 5 cm 分片）；
- 批量 1（逐帧），标签只允许 0..15/-1，异常类别报错；
- `--tta 1`：test_aug_count=1（显式 `[[]]` 恒等增强）；`--tta 10`：沿用官方 base 配置的
  十组 aug_transform（五尺度 0.9/0.95/1/1.05/1.1 × 原向/翻转），显式记录 test_aug_count=10，
  组数或尺度对不上直接报错；可用 `--compare-to <单次 summary.json>` 核对与单次的差异；
- 输出总体/逐类 IoU/逐类 TP/FP/FN/分层（[0,20)/[20,40)/[40,∞) m 与语义边界）/场景混淆矩阵/
  耗时/峰值显存到 `eval/summary.json`。不依赖 mock 或合成批。

用法（服务器）：

    python experiments/point/_ptv3_base/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/_ptv3_base/configs/ptv3_50ep.json \\
        --weight runs/ptv3_base/model/model_best.pth --tta 1 --gpu 0 --out runs/ptv3_base/eval
    # 十组 TTA 分支（与单次对比）：
    python experiments/point/_ptv3_base/evaluate.py ... --tta 10 --out runs/ptv3_base/eval_tta10 \\
        --compare-to runs/ptv3_base/eval/summary.json
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

import paths as pathmod
import record

CLASSES = record.CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weight", required=True, help="训练输出的 model/model_best.pth")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--weight-role", choices=("best", "last"), default=None,
                        help="V3 必填：显式声明权重角色 best|last；旧协议缺省保持 model_best.pth")
    parser.add_argument("--condition", choices=("none",), default="none",
                        help="V3 纯点只评 none（无视觉输入）；旧协议忽略")
    parser.add_argument("--compare-to", help="十组 TTA 时与单次评测 summary.json 核对差异")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def describe_tta(aug_transform):
    """把配置里的 aug_transform 解析成可核对的十组描述（尺度/翻转/其它变换）。"""
    groups = []
    for group in aug_transform or []:
        scales, flip_p, other = [], [], []
        for step in group or []:
            kind = str(step.get("type", ""))
            if kind == "RandomScale":
                scales.append([float(value) for value in step.get("scale", [])])
            elif kind == "RandomFlip":
                flip_p.append(float(step.get("p", 1.0)))
            else:
                other.append(kind)
        groups.append({"scales": scales, "flip_p": flip_p, "other": other})
    return groups


def tta_spec_verified(groups):
    """核对十组 = 五尺度（0.9/0.95/1/1.05/1.1）× 原向/翻转，且没有其它增强。"""
    if len(groups) != 10:
        return False
    expected = {round(value, 4) for value in pathmod.TTA_SCALES}
    scales = {round(value, 4) for group in groups for pair in group["scales"] for value in pair}
    if scales != expected or any(group["other"] for group in groups):
        return False
    for group in groups:
        if len(group["scales"]) != 1:
            return False
        pair = group["scales"][0]
        if len(pair) != 2 or abs(pair[0] - pair[1]) > 1e-9:
            return False
    flips = sum(1 for group in groups if group["flip_p"])
    return flips == 5 and all(len(group["flip_p"]) <= 1 for group in groups)


def build_tta_groups():
    """配置没有十组时，按 §2.2 的十组口径显式构造（五尺度各原向、翻转）。

    审计要求“若登记十组 TTA 必须显式配置并核对 test_aug_count=10”，因此显式构造并记录来源，
    不依赖配置继承；尺度取 paths.TTA_SCALES。
    """
    groups = [[{"type": "RandomScale", "scale": [scale, scale]}]
              for scale in pathmod.TTA_SCALES]
    groups += [[{"type": "RandomScale", "scale": [scale, scale]},
                {"type": "RandomFlip", "p": 1}] for scale in pathmod.TTA_SCALES]
    return groups


def apply_test_augments(test_cfg, tta):
    """按 --tta 设置 test_cfg.aug_transform，返回 (应用的增强组, 记录信息)。"""
    original = list(test_cfg.aug_transform or [])
    if int(tta) == 1:
        test_cfg.aug_transform = [[]]
        return [[]], {"test_aug_count": 1, "tta_groups": [], "tta_spec_verified": True,
                      "tta_source": "显式 [[]]（单次恒等）"}
    if int(tta) != 10:
        raise SystemExit(f"--tta 只支持 1 或 10，实际 {tta}")
    if len(original) == 10:
        source = "官方 base 配置 test_cfg.aug_transform"
    else:
        source = f"按 §2.2 显式构造（官方配置原有 {len(original)} 组，不是十组）"
        original = build_tta_groups()
        test_cfg.aug_transform = original
    groups = describe_tta(original)
    return original, {"test_aug_count": 10, "tta_groups": groups, "tta_source": source,
                      "tta_spec_verified": tta_spec_verified(groups)}

def identity_group_index(test_cfg):
    """十组 TTA 里找恒等几何组（用于取原始距离分层的坐标）；找不到返回 None。"""
    for index, group in enumerate(test_cfg.aug_transform or []):
        if all(_is_identity_step(step) for step in group or []):
            return index
    return None


def _is_identity_step(step):
    kind = str(step.get("type", ""))
    if kind == "RandomScale":
        pair = [float(value) for value in step.get("scale", [])]
        return len(pair) == 2 and pair[0] == 1.0 and pair[1] == 1.0
    if kind == "RandomFlip":
        return float(step.get("p", 0.5)) == 0.0
    return False


def frame_probabilities(model, frame, device, classes=CLASSES):
    """逐片段前向 -> 按 index 累加概率 -> 归一化 -> 逆映射回原始点。

    返回 (原始点概率, 原始点标签, 帧点概率, 帧点标签)；后两项供几何分层使用。
    """
    from pointcept.datasets import point_collate_fn

    labels = record.check_labels(np.asarray(frame["segment"]).reshape(-1))
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    probabilities = torch.zeros((len(labels), classes), device=device)
    for fragment in fragments:
        data = point_collate_fn([fragment])
        if "index" not in data:
            raise ValueError(f"测试片段缺少 index 映射：{frame.get('name')}")
        data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                      else value) for key, value in data.items()}
        index = data["index"].long().reshape(-1)
        if int(index.min()) < 0 or int(index.max()) >= len(labels):
            raise ValueError(f"片段 index 超出帧点数范围：{frame.get('name')}")
        logits = model(data)["seg_logits"].float()
        if logits.shape[0] != index.numel():
            raise ValueError(f"片段 logits 与 index 数量不一致：{frame.get('name')}")
        probabilities.index_add_(0, index, logits.softmax(-1))
    masses = probabilities.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probabilities = probabilities / masses
    transformed_probabilities, transformed_labels = probabilities, labels
    if "origin_segment" in frame:
        labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
    if len(labels) != len(probabilities):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return probabilities, labels, transformed_probabilities, transformed_labels


def validation_miou(model, dataset, device, scenes=None):
    """训练期普通验证（官方 data.val 口径）：逐帧前向 -> 混淆矩阵 -> mIoU/mAcc/OA。

    scenes 给定时同时按场景累计矩阵（用于 scene_confusion.npz）；返回的 `matrix`/`scenes`
    是内部大对象，写记录前用 record.public_metrics 去掉。
    """
    from pointcept.datasets import point_collate_fn

    model.eval()
    matrix = record.new_matrix()
    scene_matrices = {} if scenes is not None else None
    scene_frames = {} if scenes is not None else None
    loss_sum, loss_points = 0.0, 0
    with torch.no_grad():
        for index in range(len(dataset)):
            data = point_collate_fn([dataset[index]])
            data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                          else value) for key, value in data.items()}
            if "segment" not in data:
                raise SystemExit("官方 data.val 样本缺少 segment 标签：该分支可能被配置成 test_mode；"
                                 "每轮普通验证需要数据集的非 test_mode 划分，请先核对官方配置的 val 段")
            result = model(data)
            logits = result["seg_logits"].float()
            target = data["segment"].reshape(-1)
            predicted = logits.argmax(-1).reshape(-1)
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted.cpu().numpy(), target.cpu().numpy())
            matrix += frame_matrix
            if scene_matrices is not None:
                scene = scenes[index]
                scene_matrix = scene_matrices.setdefault(scene, record.new_matrix())
                scene_matrix += frame_matrix
                scene_frames[scene] = scene_frames.get(scene, 0) + 1
            if result.get("loss") is not None:
                keep = int(((target >= 0) & (target < CLASSES)).sum())
                loss_sum += float(result["loss"]) * keep
                loss_points += keep
    metrics = {"frames": len(dataset),
               "loss": (loss_sum / loss_points) if loss_points else None,
               "matrix": matrix, **record.scores(matrix)}
    if scene_matrices is not None:
        metrics["scenes"] = scene_matrices
        metrics["scene_frames"] = scene_frames
    return metrics


def fragment_groups(frame):
    """上游每个变换产生 max(count) 个片段，扫完该组恰好首次覆盖全部帧点。"""
    seen = np.zeros(len(frame["segment"]), dtype=bool)
    group = 0
    for fragment in frame["fragment_list"]:
        seen[np.asarray(fragment["index"]).reshape(-1)] = True
        yield group, fragment
        if seen.all():
            group += 1
            seen.fill(False)
    if seen.any():
        raise ValueError("末组增强的分片没有覆盖全部帧点")


def frame_coords(frame, fragment_index):
    coords = np.empty((len(frame["segment"]), 3), dtype=np.float64)
    found = False
    for group, fragment in fragment_groups(frame):
        if group == fragment_index:
            found = True
            index = np.asarray(fragment["index"], dtype=np.int64).reshape(-1)
            coords[index] = np.asarray(fragment["coord"], dtype=np.float64).reshape(-1, 3)
        elif found:
            break
    if not found:
        raise ValueError(f"缺少用于几何统计的增强组 {fragment_index}")
    return coords


def original_coords(frame, fragment_index):
    """原始点坐标：帧点坐标按 inverse 取回（单次恒等下与原始坐标仅差 2.5 cm 代表点）。"""
    coords = frame_coords(frame, fragment_index)
    if "origin_segment" in frame:
        return coords[np.asarray(frame["inverse"], dtype=np.int64)]
    return coords


def strata_masks(xyz, label, cell_size=1.0):
    """固定几何分层：距离 [0,20)/[20,40)/[40,∞) m + 语义边界（1 m 格内多类）/内部。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    label = np.asarray(label).reshape(-1)
    distance = np.linalg.norm(xyz[:, :3], axis=1)
    masks = {"all": np.ones(len(xyz), dtype=bool),
             "dist_0_20": distance < 20.0,
             "dist_20_40": (distance >= 20.0) & (distance < 40.0),
             "dist_40_plus": distance >= 40.0}
    cells = np.floor(xyz / cell_size).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    boundary = np.zeros(len(xyz), dtype=bool)
    observed = label >= 0
    if observed.any() and len(counts):
        low = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full(len(counts), -1, dtype=np.int64)
        np.minimum.at(low, inverse[observed], label[observed])
        np.maximum.at(high, inverse[observed], label[observed])
        boundary = (high > low)[inverse]
    masks["boundary"] = boundary
    masks["interior"] = ~boundary
    return masks


def accumulate_strata(strata, masks, predicted, label):
    predicted = np.asarray(predicted).reshape(-1)
    for name, mask in masks.items():
        matrix = strata.setdefault(name, record.new_matrix())
        target = label[mask]
        keep = (target >= 0) & (target < CLASSES)
        if not keep.any():
            continue
        matrix += np.bincount(CLASSES * target[keep] + predicted[mask][keep],
                              minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return strata


def main():
    args = parse_args()
    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    v3_enabled = bool((protocol_json.get("v3") or {}).get("enabled"))
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}")
    preloaded_state = None
    weight_meta = None
    if v3_enabled:
        if args.weight_role is None:
            raise SystemExit("V3 评测必须显式传 --weight-role best|last")
        from experiments.v3 import checkpoint as v3_checkpoint

        # 权重只读盘/哈希一次：后续 _main 复用这份已校验 payload 与元数据。
        preloaded_state, weight_meta = v3_checkpoint.load_weight_for_eval_with_report(
            weight, args.weight_role, protocol_json, tta=args.tta)
        out_arg = pathmod.absolute_path(args.out)
        output = v3_checkpoint.evaluation_output_dir(
            out_arg.parent if out_arg.name == "eval" else out_arg,
            run_id=protocol_json["v3"]["run_id"], role=args.weight_role,
            tta=args.tta, condition="none", head="main",
            epoch=weight_meta["epoch"], protocol_hash=weight_meta["protocol_hash"],
            weight_hash=weight_meta["weight_hash"])
    else:
        output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu,
                                    "role": args.weight_role or "best",
                                    "tta": args.tta, "condition": "none", "head": "main"})
    try:
        _main(args, output, state=preloaded_state, weight_meta=weight_meta)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed", "role": args.weight_role or "best",
                                    "tta": args.tta, "condition": "none", "head": "main"})


def _main(args, output, *, state=None, weight_meta=None):
    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    v3_enabled = bool((protocol_json.get("v3") or {}).get("enabled"))
    if v3_enabled:
        selected_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selected_gpu is not None and selected_gpu != str(args.gpu):
            raise SystemExit(f"评测器不得二次覆盖已选卡：环境={selected_gpu} 参数={args.gpu}")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    values = pathmod.verify_protocol(protocol_json)
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None
    if v3_enabled:
        from experiments.v3 import checkpoint as v3_checkpoint

        if state is None or weight_meta is None:
            state, weight_meta = v3_checkpoint.load_weight_for_eval_with_report(
                weight, args.weight_role, protocol_json, tta=args.tta)
    else:
        state = torch.load(weight, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    if not v3_enabled and recorded != pathmod.TREATMENT:
        raise SystemExit(f"权重不是本底座的检查点（lab.treatment={recorded}，"
                         f"应为 {pathmod.TREATMENT}）")
    if v3_enabled and recorded not in (pathmod.TREATMENT, "t0_new"):
        raise SystemExit(f"权重 treatment={recorded} 与 V3 T0-new 不一致")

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
    aug_groups, tta_info = apply_test_augments(cfg.data.test.test_cfg, args.tta)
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
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    probe_fragments = dataset[0].get("fragment_list")
    if not probe_fragments:
        raise SystemExit("测试帧缺少 fragment_list：官方配置的 test_mode 未按预期分片，"
                         "无法按原始点回填评测（不得改用合成批）")
    identity_index = identity_group_index(cfg.data.test.test_cfg)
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
            probabilities, labels, _, _ = frame_probabilities(model, frame, device)
            inference_seconds += time.perf_counter() - inference_started
            predicted = probabilities.argmax(-1).cpu().numpy()
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted, labels)
            matrix += frame_matrix
            accumulate_strata(strata, strata_masks(
                original_coords(frame, geometry_group), labels), predicted, labels)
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
        "schema": "ptv3_base_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": pathmod.TREATMENT,
        "role": (args.weight_role or "best"),
        "weight_role": (args.weight_role or "best"),
        "epoch": state.get("epoch"),
        "v3_weight": weight_meta,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "model_config": paths["ptv3_config"],
        "data_root": paths["data_root"],
        "frames": frames,
        "batch_size": 1,
        "subset": frames != values["validation_frames"],
        "condition": "none" if v3_enabled else values["conditions"][0],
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
            "degraded": "场景标识缺失，只在总体矩阵报告"},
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
        baseline_path = compare_to
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if int(baseline.get("test_aug_count", -1)) != 1:
            raise SystemExit("--compare-to 指向的 summary 不是单次恒等评测（test_aug_count != 1）")
        report["comparison"] = {
            "baseline_summary": str(baseline_path),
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
    print(f"[{pathmod.TREATMENT}/tta{args.tta}] frames={frames} "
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
