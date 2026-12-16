"""扫描稀疏与三维近邻（`scan_neighborhood`）—— 真实评测入口 + 四格效应量。

口径与 `_ptv3_base/evaluate.py` 完全一致（`fragment_list` 逐片段前向 → 按 `index` 累加 softmax →
归一化 → `origin_segment`/`inverse` 还原到**原始点** → 16×16 混淆矩阵 → mIoU/mAcc/OA/逐类/分层/
场景矩阵/耗时/显存；`--tta 1` 单次恒等，`--tta 10` 五尺度 × 原向/翻转，`--compare-to` 与单次对比）。

与底座的三处差别：

1. **邻接**：评测片段自带 `scan_raw_xyz`（未做增强的传感器坐标，数据侧接线与训练同一套
   `register_scan_keys`）。**每帧先按 2.5 cm 代表点建一次邻接**，再按各片段 `index` 限制到片段内
   （一个片段就是一次独立前向，看不到其它片段/其它增强组的点，因此“限制到片段内”与训练时按帧建图
   语义一致）；同一帧的多个片段/十组 TTA 共用这一张图。
2. **邻接统计**（按帧从原始坐标与真值算）：孤点率、邻居数、跨真值类别边比例，另按距离带
   `[0,20)/[20,40)/[40,∞)` 单列。
3. **误报与效应量**：植被→摩托车、背景→小目标的误报（由混淆矩阵推出）；`--compare-runs` 读取
   e0/e1/s0/s1 四份 summary，算方案要求的三个效应量（主指标 mIoU 及各项次要指标）。

用法（服务器，仓库根目录）：

    python experiments/point/scan_neighborhood/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/scan_neighborhood/configs/scan_50ep.json --method e0 \\
        --weight runs/scan_neighborhood_e0_r01/model/model_best.pth --tta 1 --gpu 0 \\
        --out runs/scan_neighborhood_e0_r01/eval
    # 四格跑完后算效应量（不读数据、不训练）：
    python experiments/point/scan_neighborhood/evaluate.py --out runs/scan_neighborhood_effects \\
        --compare-runs e0=.../eval/summary.json,e1=...,s0=...,s1=...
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

import model as scan
import paths as pathmod
import record

CLASSES = record.CLASSES
DISTANCE_BANDS = (("dist_0_20", "0-20"), ("dist_20_40", "20-40"), ("dist_40_plus", "40+"))
SMALL_TARGET_NAMES = ("pedestrian", "bicycle", "traffic_cone")
METHOD_ORDER = ("e0", "e1", "s0", "s1")


def load_base_evaluate():
    """按文件加载底座评测模块（本目录也叫 evaluate.py，显式按路径加载避免同名混淆）。"""
    spec = importlib.util.spec_from_file_location("base_evaluate", BASE / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["base_evaluate"] = module
    spec.loader.exec_module(module)
    return module


base_evaluation = load_base_evaluate()


# ---------------------------------------------------------------- 参数
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.local.json")
    parser.add_argument("--config", help="本实验协议 JSON")
    parser.add_argument("--weight", help="训练输出的 model/model_best.pth")
    parser.add_argument("--method", choices=scan.METHODS, help="四格之一（评测必须给）")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--compare-to", help="十组 TTA 时与单次评测 summary.json 核对差异")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--compare-runs",
                        help="四格效应量模式：e0=..,e1=..,s0=..,s1=.. 四份 eval/summary.json")
    args = parser.parse_args(argv)
    if args.compare_runs:
        for name in ("method", "weight", "paths", "config"):
            if getattr(args, name):
                parser.error(f"--compare-runs 只算效应量，不接受 --{name}")
        return args
    for name in ("paths", "config", "weight", "method"):
        if not getattr(args, name):
            parser.error(f"--{name} 是真实评测的必填参数")
    return args


# ---------------------------------------------------------------- 帧内原始坐标与邻接
def take_raw_fields(fragment):
    """取出片段自带的未增强坐标/原始点号并从片段里删掉（上游 collate 不处理这两个键）。"""
    xyz = fragment.pop(scan.RAW_XYZ_KEY, None)
    point_id = fragment.pop(scan.RAW_INDEX_KEY, None)
    if xyz is None or point_id is None:
        raise ValueError(
            f"测试片段缺少 {scan.RAW_XYZ_KEY}/{scan.RAW_INDEX_KEY}：确认 test split 的 "
            "transform/test_cfg.voxelize/post_transform keys 已登记（register_scan_keys），"
            "且 RawScanFields 已装在测试数据集上")
    return _to_numpy(xyz), _to_numpy(point_id)


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def frame_representatives(fragments, point_count):
    """把各片段的原始坐标按 `index` 回填到帧级代表点（2.5 cm 预采样点）数组。

    返回 (rep_xyz, rep_id, covered)。每个代表点应至少被一个片段覆盖；缺一个就报错（不静默补零）。
    """
    rep_xyz = np.zeros((point_count, 3), dtype=np.float64)
    rep_id = np.full(point_count, -1, dtype=np.int64)
    covered = np.zeros(point_count, dtype=bool)
    for position, fragment in enumerate(fragments):
        xyz, point_id = take_raw_fields(fragment)
        index = np.asarray(fragment["index"]).reshape(-1).astype(np.int64)
        if len(index) != len(xyz):
            raise ValueError(f"片段 {position} 的 index {len(index)} 与原始坐标 {len(xyz)} 不一致")
        if len(index) == 0:
            continue
        if int(index.min()) < 0 or int(index.max()) >= point_count:
            raise ValueError(f"片段 {position} 的 index 超出帧点范围 [0,{point_count})")
        rep_xyz[index] = xyz
        rep_id[index] = point_id
        covered[index] = True
    missing = int((~covered).sum())
    if missing:
        raise ValueError(f"有 {missing}/{point_count} 个代表点没有被任何片段覆盖："
                         "无法按帧建邻接（不做静默补零）")
    return rep_xyz, rep_id, covered


def fragment_neighbors(frame_neighbor, index, point_count):
    """把帧级邻居表限制到片段内：返回片段局部邻居号（-1 = 邻居不在本片段）。"""
    index = np.asarray(index).reshape(-1).astype(np.int64)
    row_of = np.full(point_count, -1, dtype=np.int64)
    row_of[index] = np.arange(len(index), dtype=np.int64)
    neighbor = frame_neighbor[index]
    mapped = row_of[np.clip(neighbor, 0, point_count - 1)]
    mapped[neighbor < 0] = -1
    return mapped.astype(np.int32)


def frame_geometry(frame, rep_xyz):
    """原始点的坐标与标签：有 `inverse` 时把代表点坐标按逆映射回填到原始点。"""
    if "origin_segment" in frame:
        if "inverse" not in frame:
            raise ValueError("帧有 origin_segment 但没有 inverse，无法还原原始点")
        labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
        inverse = np.asarray(frame["inverse"]).reshape(-1)
        if (inverse.dtype.kind not in "iu" or len(inverse) != len(labels)
                or np.any(inverse < 0) or np.any(inverse >= len(rep_xyz))):
            raise ValueError("原始点 inverse 映射非法，无法按原始坐标分层")
        return rep_xyz[inverse], labels
    return rep_xyz, record.check_labels(np.asarray(frame["segment"]).reshape(-1))


# ---------------------------------------------------------------- 前向
def frame_probabilities(model, frame, device, neighbors, classes=CLASSES):
    """逐片段前向 -> 按 `index` 累加概率 -> 归一化 -> 逆映射回原始点。

    `neighbors[position]`：该片段的局部邻居表（int32/64，(n,K)，-1 = 无邻居）。
    """
    from pointcept.datasets import point_collate_fn

    labels = record.check_labels(np.asarray(frame["segment"]).reshape(-1))
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    if len(neighbors) != len(fragments):
        raise ValueError(f"邻接块数 {len(neighbors)} 与片段数 {len(fragments)} 不一致")
    probabilities = torch.zeros((len(labels), classes), device=device)
    for position, fragment in enumerate(fragments):
        data = point_collate_fn([fragment])
        if "index" not in data:
            raise ValueError(f"测试片段缺少 index 映射：{frame.get('name')}")
        data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                      else value) for key, value in data.items()}
        index = data["index"].long().reshape(-1)
        local = torch.as_tensor(neighbors[position]).long()
        if local.shape[0] != index.numel():
            raise ValueError(f"邻接行数 {local.shape[0]} 与片段点数 {index.numel()} 不一致")
        data[scan.NEIGHBOR_KEY] = local.to(device)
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

    `dataset` 是本组 `ScanDataset`（样本自带 `scan_neighbor`）：collate 之前取出邻居表，collate
    之后注入批（单帧批内全局号 = 帧内局部号）。
    """
    from pointcept.datasets import point_collate_fn

    model.eval()
    matrix = record.new_matrix()
    scene_matrices = {} if scenes is not None else None
    scene_frames = {} if scenes is not None else None
    loss_sum, loss_points = 0.0, 0
    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]
            neighbor = sample.pop(scan.NEIGHBOR_KEY)
            data = point_collate_fn([sample])
            data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                          else value) for key, value in data.items()}
            data[scan.NEIGHBOR_KEY] = torch.as_tensor(neighbor).long().to(device)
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


# ---------------------------------------------------------------- 邻接统计
def merge_neighbor_stats(stats_list):
    """把逐帧统计合并成可直接写 summary 的合计（比例按合计计数重算）。"""
    merged = {"points": 0, "points_with_neighbor": 0, "edges": 0, "labelled_edges": 0,
              "cross_class_edges": 0, "frames": 0, "max_neighbors": 0}
    for stats in stats_list:
        merged["frames"] += 1
        for key in ("points", "points_with_neighbor", "edges", "labelled_edges",
                    "cross_class_edges"):
            merged[key] += int(stats[key])
        merged["max_neighbors"] = max(merged["max_neighbors"], int(stats["max_neighbors"]))
    points = merged["points"]
    merged["points_with_neighbor_pct"] = (100.0 * merged["points_with_neighbor"] / points
                                          if points else None)
    merged["isolated_point_pct"] = (100.0 - merged["points_with_neighbor_pct"]
                                    if points else None)
    merged["mean_degree"] = float(merged["edges"]) / points if points else None
    merged["cross_class_edge_pct"] = (
        100.0 * merged["cross_class_edges"] / merged["labelled_edges"]
        if merged["labelled_edges"] else None)
    return merged


def frame_neighbor_stats(rep_xyz, rep_id, frame, mode, rules):
    """一帧的邻接统计：总表 + 距离带；返回 (neighbors, stats_by_name)。"""
    neighbor = scan.build_scan_neighbors(rep_xyz, rep_id, mode=mode, **rules)
    labels = np.asarray(frame["segment"]).reshape(-1)
    if len(labels) != len(rep_xyz):
        raise ValueError(f"帧标签数 {len(labels)} 与代表点数 {len(rep_xyz)} 不一致")
    stats = {"all": scan.neighbor_statistics(neighbor, labels)}
    distance = np.linalg.norm(rep_xyz, axis=1)
    masks = {"dist_0_20": distance < 20.0,
             "dist_20_40": (distance >= 20.0) & (distance < 40.0),
             "dist_40_plus": distance >= 40.0}
    for name, mask in masks.items():
        stats[name] = scan.neighbor_statistics(neighbor, labels, centers=mask)
    return neighbor, stats


# ---------------------------------------------------------------- 误报与次要指标
def false_positive_report(matrix, background_names, small_names):
    """混淆矩阵推出的误报：植被→摩托车、背景→小目标（方案 §3.4 判别证据）。"""
    names = record.CLASS_NAMES
    index = {name: position for position, name in enumerate(names)}
    for name in (*background_names, *small_names):
        if name not in index:
            raise ValueError(f"协议里登记的类别 {name} 不在 16 类名单中")
    background = [index[name] for name in background_names]
    small = [index[name] for name in small_names]
    matrix = np.asarray(matrix, dtype=np.int64)
    vegetation, motorcycle = index["vegetation"], index["motorcycle"]
    vegetation_support = int(matrix[vegetation].sum())
    vegetation_to_motorcycle = int(matrix[vegetation, motorcycle])
    background_support = int(matrix[background].sum())
    background_to_small = int(matrix[np.ix_(background, small)].sum())
    small_fp = int(sum(int(matrix[:, position].sum()) - int(matrix[position, position])
                       for position in small))
    per_pair = {}
    for source in background:
        for target in small:
            count = int(matrix[source, target])
            if count:
                per_pair[f"{names[source]}->{names[target]}"] = count
    return {
        "vegetation_to_motorcycle": {
            "count": vegetation_to_motorcycle,
            "vegetation_support": vegetation_support,
            "per_10k_vegetation_points": (1e4 * vegetation_to_motorcycle / vegetation_support
                                          if vegetation_support else None),
            "share_of_motorcycle_fp_pct": (
                100.0 * vegetation_to_motorcycle / small_fp if small_fp else None),
        },
        "background_to_small": {
            "count": background_to_small,
            "background_support": background_support,
            "per_10k_background_points": (1e4 * background_to_small / background_support
                                          if background_support else None),
            "share_of_small_fp_pct": (100.0 * background_to_small / small_fp
                                      if small_fp else None),
            "small_target_fp": small_fp,
            "per_class_pair_counts": per_pair,
        },
        "background_classes": list(background_names),
        "small_target_classes": list(small_names),
    }


def small_target_macro(per_class, names=SMALL_TARGET_NAMES):
    values = [per_class[name]["iou_pct"] for name in names]
    return {"classes": list(names), "miou_pct": float(np.mean(values)),
            "per_class_iou_pct": {name: float(per_class[name]["iou_pct"]) for name in names}}


# ---------------------------------------------------------------- 效应量
def analysis_metrics(summary):
    """从一份 eval summary 取效应量使用的标量（缺字段记 None，不猜）。"""
    strata = summary.get("strata") or {}
    neighborhood = summary.get("neighborhood") or {}
    false_positive = summary.get("false_positive") or {}
    per_class = summary.get("per_class") or {}
    macro = summary.get("small_target_macro") or {}

    def stratum(name):
        block = strata.get(name) or {}
        return block.get("miou_pct")

    def ratio(block, key):
        return (block or {}).get(key)

    return {
        "miou_pct": summary.get("miou_pct"),
        "small_target_macro_pct": macro.get("miou_pct"),
        "pedestrian_iou_pct": (per_class.get("pedestrian") or {}).get("iou_pct"),
        "bicycle_iou_pct": (per_class.get("bicycle") or {}).get("iou_pct"),
        "traffic_cone_iou_pct": (per_class.get("traffic_cone") or {}).get("iou_pct"),
        "dist_20_40_miou": stratum("dist_20_40"),
        "dist_40_plus_miou": stratum("dist_40_plus"),
        "boundary_miou": stratum("boundary"),
        "veg_to_motorcycle_per_10k": ratio(
            (false_positive.get("vegetation_to_motorcycle") or {}), "per_10k_vegetation_points"),
        "bg_to_small_per_10k": ratio(
            (false_positive.get("background_to_small") or {}), "per_10k_background_points"),
        "cross_class_edge_pct": ratio(neighborhood.get("all") or {}, "cross_class_edge_pct"),
        "isolated_point_pct": ratio(neighborhood.get("all") or {}, "isolated_point_pct"),
    }


def effect_sizes(summaries):
    """四格效应量：邻域方向偏好、分路调节、交互（单位与指标一致；主指标为 mIoU 百分点）。

    `summaries`：{"e0": summary, "e1": ..., "s0": ..., "s1": ...}。
    """
    values = {method: analysis_metrics(summaries[method]) for method in METHOD_ORDER}
    metrics = list(values["e0"])
    effects = {}
    for metric in metrics:
        e0, e1 = values["e0"][metric], values["e1"][metric]
        s0, s1 = values["s0"][metric], values["s1"][metric]
        if None in (e0, e1, s0, s1):
            effects[metric] = {"neighbor_direction_preference": None,
                               "split_adjustment": None, "interaction": None,
                               "reason": "四格中有缺失值"}
            continue
        effects[metric] = {
            "neighbor_direction_preference": ((s0 - e0) + (s1 - e1)) / 2.0,
            "split_adjustment": ((e1 - e0) + (s1 - s0)) / 2.0,
            "interaction": (s1 - s0) - (e1 - e0),
        }
    return {"values": values, "effects": effects}


def _check_effect_inputs(summaries):
    reference = summaries[METHOD_ORDER[0]]
    problems = []
    for method in METHOD_ORDER[1:]:
        current = summaries[method]
        for key in ("test_aug_count", "frames"):
            if current.get(key) != reference.get(key):
                problems.append(f"{method}:{key}={current.get(key)} 与 e0:{reference.get(key)} 不同")
    if problems:
        raise SystemExit("四份 summary 的评测口径不一致，不能算效应量：" + "；".join(problems))
    for method, summary in summaries.items():
        if summary.get("method") not in (None, method):
            raise SystemExit(f"summary 的 method={summary.get('method')} 与传入的 {method} 不一致")
        if summary.get("status") != "completed":
            raise SystemExit(f"{method} 的 summary 状态不是 completed：{summary.get('status')}")
    return reference


def compare_runs(specification, output):
    """`--compare-runs e0=..,e1=..,s0=..,s1=..`：算效应量并写 effect_sizes.json。"""
    entries = {}
    for item in specification.split(","):
        if "=" not in item:
            raise SystemExit(f"--compare-runs 每项写成 method=path，实际 {item}")
        method, _, path = item.partition("=")
        method, path = method.strip(), path.strip()
        if method not in METHOD_ORDER:
            raise SystemExit(f"--compare-runs 里的方法名 {method} 不在 {METHOD_ORDER}")
        if method in entries:
            raise SystemExit(f"--compare-runs 重复给了 {method}")
        entries[method] = pathmod.absolute_path(path)
    missing = [method for method in METHOD_ORDER if method not in entries]
    if missing:
        raise SystemExit(f"--compare-runs 缺少 {missing}（四格必须齐全才能算效应量）")
    summaries = {}
    for method, path in entries.items():
        if not path.is_file():
            raise SystemExit(f"找不到 {method} 的 summary：{path}")
        summaries[method] = json.loads(path.read_text(encoding="utf-8"))
    reference = _check_effect_inputs(summaries)
    result = effect_sizes(summaries)
    payload = {
        "schema": "scan_neighborhood_effect_sizes_v1",
        "status": "completed",
        "method_order": list(METHOD_ORDER),
        "sources": {method: str(entries[method]) for method in METHOD_ORDER},
        "test_aug_count": reference.get("test_aug_count"),
        "frames": reference.get("frames"),
        "definitions": {
            "neighbor_direction_preference": "[(S0−E0)+(S1−E1)]/2",
            "split_adjustment": "[(E1−E0)+(S1−S0)]/2",
            "interaction": "(S1−S0)−(E1−E0)",
        },
        **result,
    }
    output.mkdir(parents=True, exist_ok=True)
    record.write_json(output / "effect_sizes.json", payload)
    print("四格效应量（单位与各指标一致；miou 为百分点）")
    for metric, effect in result["effects"].items():
        if effect.get("neighbor_direction_preference") is None:
            print(f"  {metric:26s} 缺失值：{effect.get('reason')}")
            continue
        print(f"  {metric:26s} 方向偏好 {effect['neighbor_direction_preference']:+.3f} "
              f"分路调节 {effect['split_adjustment']:+.3f} 交互 {effect['interaction']:+.3f}")
    print(f"已写入 {output / 'effect_sizes.json'}")


# ---------------------------------------------------------------- 主流程
def main():
    args = parse_args()
    output = pathmod.absolute_path(args.out)
    if args.compare_runs:
        compare_runs(args.compare_runs, output)
        return
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    record.write_json(status_path, {"status": "running", "gpu": args.gpu,
                                    "treatment": scan.treatment_for(args.method)})
    try:
        _main(args, output)
    except BaseException as error:
        record.write_json(status_path,
                          {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record.write_json(status_path, {"status": "completed",
                                    "treatment": scan.treatment_for(args.method)})


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    spec = scan.method_spec(protocol_json, args.method)
    evaluation = protocol_json.get("evaluation") or {}
    background_names = tuple(evaluation.get("background_classes") or ())
    small_names = tuple(evaluation.get("small_target_classes") or ())
    if not background_names or not small_names:
        raise SystemExit("协议 evaluation.background_classes/small_target_classes 不能为空")
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None
    state = torch.load(weight, map_location="cpu", weights_only=False)
    treatment = scan.treatment_for(args.method)
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded != treatment:
        raise SystemExit(f"权重不是本组该方法（{treatment}）的检查点（lab.treatment={recorded}）")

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
    test_keys = scan.register_scan_keys(cfg.data.test)
    aug_groups, tta_info = base_evaluation.apply_test_augments(cfg.data.test.test_cfg, args.tta)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    cfg.dump(str(output / "eval_config.py"))

    dataset = build_dataset(cfg.data.test)
    scan.RawScanFields().install(dataset)
    frames = len(dataset)
    if frames != values["validation_frames"] and not args.allow_subset:
        raise SystemExit(f"测试集帧数 {frames} 与协议登记值 {values['validation_frames']} 不一致"
                         "（确需子集请加 --allow-subset，且不得当正式成绩）")
    scenes, scene_source = record.scene_ids(dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    print(f"评测：frames={frames} test_aug_count={tta_info['test_aug_count']} "
          f"aug_groups={len(aug_groups)} method={args.method} 邻接={spec['adjacency']} "
          f"scene_ids={'ok' if scenes is not None else 'missing'}")

    model = build_model(cfg.model)
    mechanism = scan.install_scan(model, api, protocol_json, args.method)
    print(f"邻域残差安装：{scan.describe(mechanism)}")
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    probe_fragments = dataset[0].get("fragment_list")
    if not probe_fragments:
        raise SystemExit("测试帧缺少 fragment_list：官方配置的 test_mode 未按预期分片，"
                         "无法按原始点回填评测（不得改用合成批）")
    if len(probe_fragments) != len(aug_groups):
        # 上游 test GridSample 在同一个 5 cm 体素内可能给出多个分片；按“一个片段一次前向”处理，
        # 只把件数写进 summary（不假设 1:1 对应，避免把片段错配到增强组）。
        print(f"[注意] 片段数 {len(probe_fragments)} 与增强组数 {len(aug_groups)} 不等："
              "按片段独立前向处理（见 README「未验证」第 6 条）")

    matrix = record.new_matrix()
    strata = {}
    neighbor_rows = {}
    scene_matrices, scene_frames = {}, {}
    frame_times, data_seconds, inference_seconds = [], 0.0, 0.0
    fragments_per_frame = None
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(frames):
            frame_started = time.perf_counter()
            data_started = time.perf_counter()
            frame = dataset[index]
            fragments = frame["fragment_list"]
            if fragments_per_frame is None:
                fragments_per_frame = len(fragments)
            point_count = len(np.asarray(frame["segment"]).reshape(-1))
            rep_xyz, rep_id, _ = frame_representatives(fragments, point_count)
            data_seconds += time.perf_counter() - data_started
            inference_started = time.perf_counter()
            frame_neighbor, stats = frame_neighbor_stats(rep_xyz, rep_id, frame,
                                                         spec["adjacency"], spec["rules"])
            for name, block in stats.items():
                neighbor_rows.setdefault(name, []).append(block)
            local_neighbors = [fragment_neighbors(frame_neighbor, fragment["index"], point_count)
                               for fragment in fragments]
            probabilities, labels, _, _ = frame_probabilities(model, frame, device, local_neighbors)
            inference_seconds += time.perf_counter() - inference_started
            predicted = probabilities.argmax(-1).cpu().numpy()
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted, labels)
            matrix += frame_matrix
            original_xyz, original_labels = frame_geometry(frame, rep_xyz)
            if len(original_labels) != len(labels):
                raise ValueError(f"帧原始点标签数 {len(original_labels)} 与评测点数 {len(labels)} "
                                 "不一致")
            base_evaluation.accumulate_strata(
                strata, base_evaluation.strata_masks(original_xyz, original_labels),
                predicted, original_labels)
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
    scores = record.scores(matrix)

    report = {
        "schema": "scan_neighborhood_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": treatment,
        "method": args.method,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "mechanism": mechanism,
        "neighbor_source": "未做增强的传感器坐标（片段自带 scan_raw_xyz）；每帧按帧级代表点"
                           "（测试变换后保留的点，官方配置为 2.5 cm 预采样点）建图，再按片段 index "
                           "限制到片段内（一个片段一次前向）",
        "neighbor_rules": {**spec["rules"], "adjacency": spec["adjacency"],
                           "direction": "coord/‖coord‖ 单位方向夹角（方向近似，非真实束序）"},
        "data_keys": {"test": test_keys},
        "model_config": paths["ptv3_config"],
        "data_root": paths["data_root"],
        "frames": frames,
        "batch_size": 1,
        "subset": frames != values["validation_frames"],
        "condition": values["conditions"][0],
        "point_level": "fragment index accumulation -> 2.5cm inverse -> original points",
        **scores,
        "small_target_macro": small_target_macro(scores["per_class"]),
        "strata": {name: record.scores(value) for name, value in sorted(strata.items())},
        "neighborhood": {name: merge_neighbor_stats(rows)
                         for name, rows in sorted(neighbor_rows.items())},
        "false_positive": false_positive_report(matrix, background_names, small_names),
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
        "fragments_per_frame": fragments_per_frame,
        "aug_groups": len(aug_groups),
        "fragment_group_ratio_verified": fragments_per_frame == len(aug_groups),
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
    macro = report["small_target_macro"]["miou_pct"]
    fp = report["false_positive"]
    print(f"[{treatment}/tta{args.tta}] frames={frames} "
          f"mIoU={report['miou_pct']:.2f} 小目标宏均值={macro:.2f} "
          f"植被→摩托车={fp['vegetation_to_motorcycle']['count']} "
          f"背景→小目标={fp['background_to_small']['count']} "
          f"孤点率={report['neighborhood']['all']['isolated_point_pct']:.1f}% "
          f"跨类边={report['neighborhood']['all']['cross_class_edge_pct']}% "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    if report["comparison"]:
        print(f"  与单次差异：mIoU {report['comparison']['delta_miou_pt']:+.2f} pt，"
              f"mAcc {report['comparison']['delta_macc_pt']:+.2f} pt，"
              f"OA {report['comparison']['delta_oa_pt']:+.2f} pt")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
