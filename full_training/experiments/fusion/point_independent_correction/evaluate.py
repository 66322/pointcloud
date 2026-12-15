"""F 组评测：同一权重、同一次点前向，分别输出「修正后 F」「点头 z」「关闭视觉 m=0」。

口径（与 ``_ditr_base/evaluate.py`` 一致，只增加 F/Z 双输出与硬校验）：

- 读 ``model/model_best.pth``；全 6,019 帧、批量 1、默认单次恒等（``--tta 1``），
  ``--tta 10`` 为五尺度 × 原/翻；
- 逐 ``fragment_list`` 前向 -> ``index`` 累加概率 -> 质量归一化 -> ``origin_segment``/``inverse``
  回填**原始点**；
- F 与 z 各自回填后，按**原点自身掩码**选择：``m=1`` 取修正后概率，``m=0`` 取点头概率
  （十组 TTA 每一组都做同样选择，原始锥外点永远取点头）；
- 「关闭视觉（m=0）」由构造严格等于 z：同一权重同一次前向的 ``point_logits``，不做第二次前向；
  评测会断言三条输出的混淆矩阵逐元素一致；
- 硬校验：锥外（本点无有效图像）的 F 与 z 预测改动数必须为 0，否则直接失败；
- 记录错转对 / 对转错 / 错转另一错、锥内外改动点数、每层有效行占比、门控分布直方图。

用法（服务器，工作目录为仓库根）：

    python experiments/fusion/point_independent_correction/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/point_independent_correction/configs/f_group_50ep.json \\
        --weight runs/ditr_f_point_independent_correction_r01/model/model_best.pth \\
        --condition clean --tta 10 --gpu 0 \\
        --out runs/ditr_f_point_independent_correction_r01/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _path in (str(BASE), str(HERE)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import numpy as np
import torch

import record

DEFAULT_CONFIG = HERE / "configs/f_group_50ep.json"
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
GATE_BINS = 10
OUTPUT_NAMES = ("fused", "point_head", "closed_vision")


# ---------------------------------------------------------------- 逐帧双输出
def frame_outputs(model, frame, device, *, with_loss=False, skip_vision=False,
                  collect_stats=False):
    """单帧：逐片段前向，同时得到 F（修正后）与 z（点头）的概率、掩码与原始点回填。

    返回 dict：

    - ``fused`` / ``point`` / ``closed``：**原始点**级概率（``closed`` 与 ``point`` 是同一张量）；
    - ``mask``：原始点级「本点自身有有效图像」掩码；
    - ``fused_transformed`` / ``point_transformed`` / ``mask_transformed``：变换点级；
    - ``labels``：原始点标签；``ce_fused_sum`` / ``ce_point_sum`` / ``ce_points``：验证 loss 用；
    - ``layer_rows`` / ``layer_valid`` / ``gate_hist`` / ``gate_count``：机制统计（可关）。
    """
    from pointcept.datasets.utils import collate_fn

    classes = record.CLASSES
    segment = record.check_labels(np.asarray(frame["segment"]).reshape(-1))
    prob_fused = torch.zeros((len(segment), classes), device=device)
    prob_point = torch.zeros_like(prob_fused)
    mask_count = torch.zeros(len(segment), dtype=torch.int32, device=device)
    covered = torch.zeros(len(segment), dtype=torch.int32, device=device)
    layer_rows = torch.zeros(len(LEVEL_NAMES), dtype=torch.float64)
    layer_valid = torch.zeros(len(LEVEL_NAMES), dtype=torch.float64)
    gate_hist = torch.zeros(GATE_BINS, dtype=torch.float64)
    gate_count = 0
    ce_fused_sum = ce_point_sum = 0.0
    ce_points = 0
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    for fragment in fragments:
        collated = collate_fn([fragment])
        data = {key: (value.to(device, non_blocking=True) if hasattr(value, "to") else value)
                for key, value in collated.items()}
        output = model.forward_point_only(data) if skip_vision else model(data)
        logits_fused = output["seg_logits"].float()
        logits_point = output["point_logits"].float()
        index = data["index"].long()
        prob_fused.index_add_(0, index, logits_fused.softmax(-1))
        prob_point.index_add_(0, index, logits_point.softmax(-1))
        mask_count.index_add_(0, index, output["correction_mask"].to(device).int())
        covered.index_add_(0, index, torch.ones_like(index, dtype=covered.dtype))
        if "correction_gate" in output and collect_stats:
            gate = output["correction_gate"].detach().float().reshape(-1).cpu()
            gate_hist += torch.histc(gate, bins=GATE_BINS, min=0.0, max=1.0).double()
            gate_count += int(gate.numel())
            for position, name in enumerate(LEVEL_NAMES):
                layer_rows[position] += float(output[f"lab_layer_rows_{name}"])
                layer_valid[position] += float(output[f"lab_layer_valid_{name}"])
        if with_loss:
            fragment_labels = torch.as_tensor(segment, device=device, dtype=torch.long)[index]
            keep = (fragment_labels >= 0) & (fragment_labels < classes)
            if bool(keep.any()):
                ce_fused_sum += float(torch.nn.functional.cross_entropy(
                    logits_fused[keep], fragment_labels[keep], reduction="sum"))
                ce_point_sum += float(torch.nn.functional.cross_entropy(
                    logits_point[keep], fragment_labels[keep], reduction="sum"))
                ce_points += int(keep.sum())
    masses = prob_fused.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    prob_fused = prob_fused / masses
    prob_point = prob_point / prob_point.sum(-1, keepdim=True)
    if not bool((covered > 0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    mask = mask_count > 0

    labels = segment
    if "origin_segment" in frame:
        labels = frame["origin_segment"]
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(prob_fused)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        index = torch.from_numpy(inverse.astype(np.int64)).to(device)
        fused_origin = prob_fused[index]
        point_origin = prob_point[index]
        mask_origin = mask[index]
    else:
        fused_origin, point_origin, mask_origin = prob_fused, prob_point, mask
    if "original_mask" in frame:
        mask_origin = mask_origin & torch.as_tensor(frame["original_mask"], device=device, dtype=torch.bool)
    labels = record.check_labels(np.asarray(labels).reshape(-1))
    if len(labels) != len(fused_origin):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return {
        "fused": select_by_mask(fused_origin, point_origin, mask_origin),
        "point": point_origin,
        "closed": point_origin,
        "mask": mask_origin,
        "fused_transformed": prob_fused,
        "point_transformed": prob_point,
        "mask_transformed": mask,
        "labels": labels,
        "ce_fused_sum": ce_fused_sum, "ce_point_sum": ce_point_sum, "ce_points": ce_points,
        "layer_rows": layer_rows, "layer_valid": layer_valid,
        "gate_hist": gate_hist, "gate_count": gate_count,
    }


# ---------------------------------------------------------------- 选择与纠错计数（纯函数，smoke 可测）
def select_by_mask(fused, point, mask):
    """原点级选择：``m=1`` 取修正后概率，``m=0`` 取点头概率（逐位）。"""
    if fused.shape != point.shape or fused.shape[0] != len(mask):
        raise ValueError("选择需要的 (F, z, m) 形状不一致")
    return torch.where(mask.to(fused.device).unsqueeze(-1), fused, point)


def transition_counts(predicted, labels, reference, classes=record.CLASSES):
    """同一批原始点上的纠错计数：错转对 / 对转错 / 错转另一错 / 改动点数。"""
    predicted = np.asarray(predicted).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if not (len(predicted) == len(reference) == len(labels)):
        raise ValueError("纠错计数的预测/参照/标签长度不一致")
    keep = (labels >= 0) & (labels < classes)
    point_ok = reference == labels
    fused_ok = predicted == labels
    changed = predicted != reference
    return {
        "labelled_points": int(keep.sum()),
        "changed_points": int((changed & keep).sum()),
        "wrong_to_right": int((keep & ~point_ok & fused_ok).sum()),
        "right_to_wrong": int((keep & point_ok & ~fused_ok).sum()),
        "wrong_to_other_wrong": int((keep & ~point_ok & ~fused_ok & changed).sum()),
        "wrong_stays_wrong": int((keep & ~point_ok & ~fused_ok & ~changed).sum()),
        "net_correction": int((keep & ~point_ok & fused_ok).sum())
                          - int((keep & point_ok & ~fused_ok).sum()),
    }


def change_counts(predicted, reference, mask):
    """F 相对 z 的改动点数：锥内 / 锥外（锥外必须为 0 的硬校验）。"""
    predicted = np.asarray(predicted).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not (len(predicted) == len(reference) == len(mask)):
        raise ValueError("改动计数长度不一致")
    changed = predicted != reference
    return {"changed_inside": int((changed & mask).sum()),
            "changed_outside": int((changed & ~mask).sum()),
            "inside_points": int(mask.sum()), "outside_points": int((~mask).sum())}


# ---------------------------------------------------------------- 评测工具（与 D0 同口径）
def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


tta_pipelines = record.tta_pipelines


def strata_masks(coords, frustum, labels, *, cell_size=1.0):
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


def stratum_miou_diff(fused, point):
    out = {}
    for name in sorted(set(fused) & set(point)):
        out[name] = fused[name]["miou_pct"] - point[name]["miou_pct"]
    return out


# ---------------------------------------------------------------- 入口
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json（与 D0 同一份）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="F 组协议 JSON")
    parser.add_argument("--condition", choices=("clean", "only_front", "none"), help="输入条件")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="测试增强组数：1=单次恒等；10=五尺度×原/翻")
    parser.add_argument("--weight", help="待评权重，默认 <train-out>/model/model_best.pth")
    parser.add_argument("--train-out", help="训练输出目录；与 --weight 二选一")
    parser.add_argument("--out", help="评测根目录；结果写 <out>/<condition>/summary.json")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--skip-vision", action="store_true",
                        help="仅 none：直接跑纯点路径输出 z（跳过视觉编码），数值应与全前向的 z 一致")
    parser.add_argument("--allow-subset", action="store_true", help="允许少于 6019 帧（调试用）")
    parser.add_argument("--self-check", action="store_true",
                        help="无数据/GPU：import、纯函数与合成层级 Point 自检（调用 smoke.py）")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.self_check:
        import smoke

        passed = smoke.run()
        print("自检通过：")
        for name in passed:
            print(f"  - {name}")
        return
    for name in ("paths", "out", "condition"):
        if getattr(args, name) is None:
            raise SystemExit(f"评测需要 --{name}（--self-check 除外）")
    if args.skip_vision and args.condition != "none":
        raise SystemExit("--skip-vision 只对 none 条件有意义（有图时必须跑视觉分支）")
    if not args.weight and not args.train_out:
        raise SystemExit("评测需要 --weight（model_best.pth）或 --train-out（训练输出目录）")
    output_root = absolute(args.out)
    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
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
                                       "condition": args.condition,
                                       "skip_vision": bool(args.skip_vision)},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        summary = _main(args, protocol, paths, weight, condition_out, paths_module)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "condition": args.condition,
                                       "test_aug_count": summary["test_aug_count"],
                                       "outside_changes_zero": summary["comparison"]
                                       ["hard_checks"]["outside_changes_zero"]},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, protocol, paths, weight, output, paths_module):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import checkpoint
    import pipeline
    import setup

    from model import freeze_vision, install

    state = checkpoint.load_best_state(weight)
    saved_run = (state.get("lab") or {}).get("run_id")
    if saved_run != protocol["id"]:
        raise SystemExit(f"权重记录的 run_id={saved_run} 与协议 {protocol['id']} 不一致")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    provenance = paths_module.enter_upstream(paths)

    import importlib

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")

    cfg, audit = setup.build_config(paths, protocol, output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    cfg.dump(str(output / "eval_config.py"))

    model = build_model(cfg.model)
    frozen = freeze_vision(model)
    correction = install(model, image_api,
                         loss_weight=protocol["fusion"]["point_loss_weight"])
    correction_parameters = sum(parameter.numel() for parameter in correction.parameters())
    non_correction_parameters = sum(parameter.numel() for parameter in model.parameters()
                                    if parameter.requires_grad)
    stripped = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    model.load_state_dict(stripped, strict=True)
    model.to(device).eval()
    model = model.module if hasattr(model, "module") else model
    print(f"[F] 修正头可训练参数={correction_parameters:,} "
          f"整网可训练参数={non_correction_parameters:,}")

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

    matrix_fused = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    matrix_point = np.zeros_like(matrix_fused)
    strata_fused, strata_point = {}, {}
    fused_seconds = []
    changes = {"changed_inside": 0, "changed_outside": 0,
               "inside_points": 0, "outside_points": 0}
    outside_changes_all_tta = 0
    transitions = None
    closed_equals_point = True
    layer_rows = np.zeros(len(LEVEL_NAMES), dtype=np.int64)
    layer_valid = np.zeros(len(LEVEL_NAMES), dtype=np.int64)
    gate_hist = np.zeros(GATE_BINS, dtype=np.float64)
    gate_count = 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(frames):
            started = time.perf_counter()
            frame = dataset[index]
            coords, frustum, labels = dataset.get_data.original
            frame["original_mask"] = frustum
            outputs = frame_outputs(model, frame, device, skip_vision=args.skip_vision,
                                    collect_stats=not args.skip_vision)
            closed_equals_point &= bool(torch.equal(outputs["closed"], outputs["point"]))
            predicted_fused = outputs["fused"].argmax(-1).cpu().numpy()
            predicted_point = outputs["point"].argmax(-1).cpu().numpy()
            local = change_counts(predicted_fused, predicted_point, outputs["mask"].cpu().numpy())
            outside_changes_all_tta += local["changed_outside"]
            for key in changes:
                changes[key] += local[key]
            if not args.skip_vision:
                layer_rows += outputs["layer_rows"].astype(np.int64)
                layer_valid += outputs["layer_valid"].astype(np.int64)
                gate_hist += outputs["gate_hist"]
                gate_count += outputs["gate_count"]
            masks = strata_masks(coords, frustum, labels)
            matrix_fused += record.matrix_from(predicted_fused, labels)
            matrix_point += record.matrix_from(predicted_point, labels)
            scene_matrix[scene_rows[index]] += record.matrix_from(predicted_fused, labels).reshape(-1)
            accumulate_strata(strata_fused, masks, predicted_fused, labels)
            accumulate_strata(strata_point, masks, predicted_point, labels)
            transitions = transitions or {"labelled_points": 0}
            local = transition_counts(predicted_fused, labels, predicted_point)
            for key, value in local.items():
                transitions[key] = transitions.get(key, 0) + value
            fused_seconds.append(time.perf_counter() - started)

    if outside_changes_all_tta != 0 or changes["changed_outside"] != 0:
        raise RuntimeError(f"锥外改动点数 = {outside_changes_all_tta}"
                           f"（恒等组 {changes['changed_outside']}），违反 m=0 硬约束（{output}）")
    if not closed_equals_point:
        raise RuntimeError("「关闭视觉 m=0」与点头 z 不是同一输出（同一次前向假设被破坏）")

    seconds = np.asarray(fused_seconds, dtype=np.float64)
    metrics_fused = record.scores(matrix_fused)
    metrics_point = record.scores(matrix_point)
    strata_fused_scores = {name: record.scores(value) for name, value in sorted(strata_fused.items())}
    strata_point_scores = {name: record.scores(value) for name, value in sorted(strata_point.items())}
    layers = {}
    for position, name in enumerate(LEVEL_NAMES):
        rows = int(layer_rows[position])
        layers[name] = {
            "rows": rows, "valid_rows": int(layer_valid[position]),
            "valid_row_ratio": (float(layer_valid[position]) / rows) if rows else None,
        }
    gate = {
        "bins": GATE_BINS, "range": [0.0, 1.0], "count": int(gate_count),
        "histogram": [float(value) for value in gate_hist],
        "histogram_normalized": ([float(value) / gate_count for value in gate_hist]
                                 if gate_count else None),
        "mean": (float((gate_hist * ((np.arange(GATE_BINS) + 0.5) / GATE_BINS)).sum()) / gate_count
                 if gate_count else None),
        "note": "统计对象为本点有图（m=1）的点；各层有效行占比见 layers",
    }
    summary = {
        "condition": args.condition, "weight": str(weight), "frames": frames,
        "test_aug_count": len(pipelines), "tta": args.tta, "tta_pipelines": pipelines,
        "skipped_vision": bool(args.skip_vision),
        "best_epoch": state.get("epoch"),
        "best_validation_miou": (state.get("validation") or {}).get("miou_pct"),
        "run_id": saved_run, "protocol_id": protocol["id"],
        "point_level": protocol["fusion"]["eval"]["point_level"],
        "condition_semantics": {
            "clean": "六路相机原始掩码",
            "only_front": "只保留 CAM_FRONT，其余相机 image_mask 关闭；模型结构与图像前向不变",
            "none": "六路 image_mask 全关；F 的修正掩码 m 全为 0，三条输出同为点头 z",
        }[args.condition],
        "outputs": {
            "fused": {"overall": metrics_fused, "per_class": metrics_fused["per_class"],
                      "strata": strata_fused_scores},
            "point_head": {"overall": metrics_point, "per_class": metrics_point["per_class"],
                           "strata": strata_point_scores},
            "closed_vision": {
                "overall": metrics_point, "per_class": metrics_point["per_class"],
                "strata": strata_point_scores,
                "note": "m=0 输出与 point_head 由构造严格同值（同一张量）；不另做第二次前向",
            },
        },
        "comparison": {
            "fused_minus_point_miou_pct": metrics_fused["miou_pct"] - metrics_point["miou_pct"],
            "fused_minus_point_strata_miou_pct": stratum_miou_diff(strata_fused_scores,
                                                                   strata_point_scores),
            "transitions": transitions,
            "changes": {**changes, "changed_outside_all_tta": int(outside_changes_all_tta)},
            "hard_checks": {
                "outside_changes_zero": (outside_changes_all_tta == 0
                                         and changes["changed_outside"] == 0),
                "outside_changes_all_tta": int(outside_changes_all_tta),
                "closed_equals_point": bool(closed_equals_point),
                "note": "锥外 = 本点自身无有效图像（m=0）；该处 F 与 z 逐位相同，改动必为 0。"
                        "changes 里的改动数按恒等组统计；all_tta 是十组各自独立统计的合计",
            },
            "table_map": {
                "F_minus_D0": "本文件 outputs.fused 与 D0 同条件评测（_ditr_base）相减；两组各自完整训练",
                "fused_vs_point_head": "本文件 outputs.fused 与 outputs.point_head（同权重同一次前向）",
                "point_vs_independent_point_reference": "本文件 outputs.point_head；严格归因需另训同种子同协议的纯点模型，本文件只能作系统参考",
            },
        },
        "layers": layers,
        "gate": gate,
        "frustum": {
            "definition": "m = 本点自身有效掩码（image_mask & 坐标有限 & 落在特征图内）",
            "inside_points": changes["inside_points"], "outside_points": changes["outside_points"],
            "note": "与 D0 分层的 frustum_in/out 口径不同：D0 用 image_mask.any(-1)，F 用更严格的 m",
        },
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
        "initialization": {
            "initial_weight": "empty（训练时）；本次评测加载 model_best.pth",
            "dino": protocol["protocol"]["dino"],
            "dino_config_switch": audit["dinov2_frozen_config"],
            "frozen": frozen,
        },
        "fusion": protocol["fusion"],
        "parameters": {"correction_head": int(correction_parameters),
                       "trainable_total": int(non_correction_parameters)},
        "protocol": protocol, "config_audit": audit, "provenance": provenance,
        "unimplemented": {
            "skip_vision_full_forward_equivalence": "none 下 --skip-vision 与不跳过的 z 是否逐位一致"
                                                   "只在 smoke 的合成数据上验证；服务器需实测",
            "transitions_tta_sum": "transitions 与输出指标都基于十组 TTA 的概率和；"
                                   "--tta 1 时是单次恒等前向",
        },
    }
    record.write_json(output / "summary.json", summary)
    print(f"[{args.condition}/tta{len(pipelines)}] frames={frames} "
          f"F mIoU={metrics_fused['miou_pct']:.2f} z mIoU={metrics_point['miou_pct']:.2f} "
          f"改动内/外={changes['changed_inside']}/{changes['changed_outside']} "
          f"净改对/错转对/对转错={transitions['net_correction']}/"
          f"{transitions['wrong_to_right']}/{transitions['right_to_wrong']} "
          f"中位耗时={summary['timing']['median_ms']:.1f} ms/帧")
    return summary


if __name__ == "__main__":
    main()
