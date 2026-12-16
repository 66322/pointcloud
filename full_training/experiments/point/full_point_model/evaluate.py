"""§3.6 完整纯点整网 —— 真实评测入口（6019 帧原始点：单次 / 十组 TTA / 稀疏扰动 / 净纠错）。

口径沿用 `experiments/point/_ptv3_base/evaluate.py`（作者规则）：测试帧带 `fragment_list`，
逐片段前向 → 按片段 `index` 把 softmax 累加回帧点 → 总质量归一化 → 用 `origin_segment`/`inverse`
还原到**原始点**再计分；批量 1；标签只允许 0..15/-1/255。

本组的额外口径（§3.6 第 3/5 条）：

1. **两级逆映射都保留**：片段 `index`（代表点 → 帧点）累加 → 帧 `inverse`（原点 → 帧点）回到原点。
   回填头的格内偏移在**每个测试变换自身坐标系**里算（该组帧点坐标按 `index` 回填后按 `inverse` 取回），
   不对变换做近似；每组的原点→代表点索引由 `model.origin_fields_from_frame` 复合两层映射得到。
2. **回填头启用/关闭两套原始点结果**：同一次骨干前向同时返回代表点分数（关闭）与回填分数（启用），
   两套都在十组 TTA 下按同一作者规则累加概率，因此可以逐点对照。
3. **净纠错**：启用 vs 关闭的错转对/对转错（总数、逐真类），外加同 5 cm 格多类冲突点准确率。
4. **分层与逐类**：距离 [0,20)/[20,40)/[40,∞) m、1 m 语义边界/内部；逐类 IoU/TP/FP/FN 两套都给。
5. **稀疏扰动**：`--sparsity 0.2/0.5/0.7 --sparsity-mode beam|uniform` 在 `dataset.get_data` 处
   （任何增强/分片之前）稀疏，与原 `_ptv3_base` clean 条件分开读数。
6. **速度与内存**：总耗时、数据/推理耗时、帧时延均值/P95、帧/秒、峰值显存。
7. **每轮选模口径**（`validation_metrics`，训练入口调用）：代表点全场 mIoU 选模；同一次前向
   附带回填头启用/关闭两套原点结果，只记录不参与选模。

用法（服务器，仓库根目录）：

    python experiments/point/full_point_model/evaluate.py --paths configs/paths.local.json \\
        --config experiments/point/full_point_model/configs/full_point_50ep.json \\
        --weight runs/full_point_model_full_r01/model/model_best.pth --tta 1 --gpu 0 \\
        --out runs/full_point_model_full_r01/eval
    # 十组 TTA（与单次比较）：--tta 10 --compare-to <上面的 summary.json>
    # 稀疏扰动：--sparsity 0.5 --sparsity-mode beam --out .../eval_beam_0.5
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

import model as full
import paths as pathmod
import record

TREATMENT = full.TREATMENT
CLASSES = record.CLASSES
CONFLICT_GRID = 0.05
AUGMENTATION = full.augmentation


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录同名文件（如 evaluate.py）混淆。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")
sys.path.insert(0, str(HERE))       # 底座 evaluate 会把自己的目录插到最前，这里恢复本目录优先


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
    parser.add_argument("--config", default=str(HERE / "configs" / "full_point_50ep.json"),
                        help="本实验协议 JSON")
    parser.add_argument("--weight", required=True, help="训练输出的 model/model_best.pth")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="1=单次恒等；10=五尺度×原向/翻转")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--compare-to", help="十组 TTA 时与单次评测 summary.json 核对差异")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--sparsity", type=float, default=0.0,
                        help="评测回波稀疏比例（0=clean；协议登记 0.2/0.5/0.7）")
    parser.add_argument("--sparsity-mode", choices=AUGMENTATION.METHODS + ("none",),
                        default="none", help="beam=整束；uniform=同帧等点数随机")
    parser.add_argument("--ring-source", choices=("auto", "raw", "approx"),
                        help="线号来源（默认取协议 sparsity.ring_source）")
    return parser.parse_args()


# ------------------------------------------------------------------ 真值分层与净纠错
def cell_conflict_masks(xyz, label, grid=CONFLICT_GRID):
    """按原始点坐标取 5 cm 格，用**真值**把点分为单类格/多类格（不用预测）。"""
    coord = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    label = np.asarray(label).reshape(-1)
    if len(coord) == 0:
        return {}, {}
    cells = np.floor(coord / float(grid)).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    total = len(counts)
    low = np.full(total, np.iinfo(np.int64).max, dtype=np.int64)
    high = np.full(total, -1, dtype=np.int64)
    observed = (label >= 0) & (label < CLASSES)
    if observed.any():
        np.minimum.at(low, inverse[observed], label[observed])
        np.maximum.at(high, inverse[observed], label[observed])
    labelled = high >= 0
    single = labelled & (low == high)
    multi = high > low
    masks = {"all": np.ones(len(coord), dtype=bool),
             "single_class_cell": single[inverse],
             "multi_class_cell": multi[inverse]}
    counts = {
        "cells": int(total),
        "labelled_cells": int(labelled.sum()),
        "single_class_cells": int(single.sum()),
        "multi_class_cells": int(multi.sum()),
        "points_single_class_cell": int(single[inverse].sum()),
        "points_multi_class_cell": int(multi[inverse].sum()),
    }
    return masks, counts


def new_head_cell():
    return {"matrix": record.new_matrix(), "fixed": 0, "worsened": 0,
            "both_right": 0, "both_wrong": 0,
            "fixed_by_true": np.zeros(CLASSES, dtype=np.int64),
            "worsened_by_true": np.zeros(CLASSES, dtype=np.int64),
            "labelled_points": 0}


def accumulate_head(cell, predicted, label, reference=None):
    """累计一套原始点预测；给了 reference（回填头关闭）时统计错转对/对转错。"""
    label = np.asarray(label).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    valid = (label >= 0) & (label < CLASSES)
    cell["matrix"] += np.bincount(CLASSES * label[valid] + predicted[valid],
                                  minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    cell["labelled_points"] += int(valid.sum())
    if reference is None:
        return cell
    reference = np.asarray(reference).reshape(-1)
    right = (predicted == label) & valid
    ref_right = (reference == label) & valid
    fixed = right & ~ref_right
    worsened = ref_right & ~right
    cell["fixed"] += int(fixed.sum())
    cell["worsened"] += int(worsened.sum())
    cell["both_right"] += int((right & ref_right).sum())
    cell["both_wrong"] += int((~right & ~ref_right & valid).sum())
    if fixed.any():
        cell["fixed_by_true"] += np.bincount(label[fixed], minlength=CLASSES)
    if worsened.any():
        cell["worsened_by_true"] += np.bincount(label[worsened], minlength=CLASSES)
    return cell


def head_report(cell, with_reference=False):
    scores = record.scores(cell["matrix"])
    report = {"miou_pct": scores["miou_pct"], "macc_pct": scores["macc_pct"],
              "oa_pct": scores["oa_pct"], "labelled_points": scores["labelled_points"],
              "per_class": scores["per_class"]}
    if with_reference:
        report["correction"] = {
            "fixed": int(cell["fixed"]), "worsened": int(cell["worsened"]),
            "net_fixed": int(cell["fixed"] - cell["worsened"]),
            "both_right": int(cell["both_right"]), "both_wrong": int(cell["both_wrong"]),
            "fixed_by_true": {name: int(cell["fixed_by_true"][index])
                              for index, name in enumerate(record.CLASS_NAMES)},
            "worsened_by_true": {name: int(cell["worsened_by_true"][index])
                                 for index, name in enumerate(record.CLASS_NAMES)},
        }
    return report


# ------------------------------------------------------------------ 两级逆映射与回填字段
def frame_origin(frame, require_strength=False):
    """取测试帧的两级映射与原始点标签/强度；缺字段点名报错（不猜、不用代表点冒充原点）。"""
    where = f"评测帧 {frame.get('name')}"
    if "segment" not in frame:
        raise SystemExit(f"{where}：缺少 segment（帧点标签），无法确定帧点数")
    n_frame = len(np.asarray(frame["segment"]).reshape(-1))
    if "origin_segment" not in frame:
        raise SystemExit(f"{where}：缺少 origin_segment（原始点标签），无法按原始点评测")
    labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
    n_origin = len(labels)
    if "inverse" not in frame:
        raise SystemExit(f"{where}：缺少 inverse（原始点 → 帧点索引），无法回填到原始点")
    inverse = np.asarray(frame["inverse"])
    if (inverse.shape != (n_origin,) or not np.issubdtype(inverse.dtype, np.integer)
            or (inverse < 0).any() or (inverse >= n_frame).any()):
        raise SystemExit(f"{where}：inverse 映射非法（形状 {inverse.shape}，帧点 {n_frame}）")
    inverse = inverse.astype(np.int64)
    if "strength" in frame:
        strength = np.asarray(frame["strength"], dtype=np.float32).reshape(-1)
        if strength.size == n_frame:
            strength = strength[inverse]
            strength_source = "frame['strength'][inverse]（帧点强度按 inverse 取回）"
        elif strength.size == n_origin:
            strength_source = "frame['strength']（已是原点级强度）"
        else:
            raise SystemExit(f"{where}：strength 长度 {strength.size} 既不是帧点数 {n_frame} "
                             f"也不是原始点数 {n_origin}")
    elif "origin_strength" in frame:
        strength = np.asarray(frame["origin_strength"], dtype=np.float32).reshape(-1)
        if strength.size != n_origin:
            raise SystemExit(f"{where}：origin_strength 长度 {strength.size} 与原始点数 {n_origin} 不符")
        strength_source = "frame['origin_strength']（真实原始点强度）"
    else:
        if require_strength:
            raise SystemExit(f"{where}：geom 组需要处理后的原始点强度（frame['strength'] 按 "
                             "inverse 取回，或 frame['origin_strength']），缺失时本实现不静默"
                             "塞 0（否则强度差通道会变成 -代表点强度，属于编造输入）")
        strength = np.zeros(n_origin, dtype=np.float32)
        strength_source = "缺失（强度差通道恒 0；不冒充真实强度）"
    # 帧点级强度（回填头的 4 维字段在“该组坐标系”里按 inverse 取回，需要帧点级输入）
    frame_strength = np.zeros(n_frame, dtype=np.float32)
    frame_strength[inverse] = strength
    return {"where": where, "labels": labels, "inverse": inverse, "n_frame": n_frame,
            "n_origin": n_origin, "strength": strength,
            "strength_frame": frame_strength, "strength_source": strength_source}


def group_frame_coords(fragment, n_frame):
    """某测试变换组的帧点坐标（按片段 index 回填到整帧；这是该组自己的坐标系）。"""
    coords = np.zeros((n_frame, 3), dtype=np.float64)
    index = np.asarray(fragment["index"], dtype=np.int64).reshape(-1)
    if index.size == 0 or int(index.max()) >= n_frame:
        raise SystemExit("片段 index 与帧点数不一致，无法回填该组坐标")
    coords[index] = np.asarray(fragment["coord"], dtype=np.float64).reshape(-1, 3)
    return coords


def injected_fields(origin, fragment, collated_index, group, identity_index, frame):
    """为某一测试变换组构造回填头的 4 个字段（两组逆映射在同一坐标系内复合）。

    返回 `(fields, covered, source)`：一个测试变换组只覆盖部分帧点（5 cm 分片），未被覆盖的
    原始点在该组没有代表点特征，因此只累计覆盖到的点（按覆盖组数归一化 = 作者规则）。
    """
    coords = group_frame_coords(fragment, origin["n_frame"])
    fields, covered = full.origin_fields_from_frame(
        origin["where"], collated_index, origin["inverse"], origin["labels"], coords,
        origin["strength_frame"], allow_partial=True)
    source = "组坐标[inverse]（2.5 cm 帧点近似，同一变换坐标系）"
    if group == identity_index and "origin_coord" in frame:
        upstream = np.asarray(frame["origin_coord"], dtype=np.float32).reshape(-1, 3)
        if upstream.shape[0] == origin["n_origin"]:
            fields["origin_coord"] = np.where(covered[:, None], upstream,
                                              fields["origin_coord"])
            source = "frame['origin_coord']（真实原始点坐标，恒等组）"
        else:
            source = (f"frame['origin_coord'] 行数 {upstream.shape[0]} ≠ 原始点数 "
                      f"{origin['n_origin']}，退回组坐标[inverse]")
    return fields, covered, source


# ------------------------------------------------------------------ 训练期每轮验证
def validation_metrics(model, dataset, device, scenes=None):
    """每轮普通验证：代表点全场 mIoU 选模 + 回填头启用/关闭两套原点结果（同一次骨干前向）。"""
    from pointcept.datasets import point_collate_fn

    model.eval()
    matrix_rep = record.new_matrix()
    matrix_off = record.new_matrix()
    matrix_on = record.new_matrix()
    correction = new_head_cell()
    scene_matrices = {} if scenes is not None else None
    scene_frames = {} if scenes is not None else None
    origin_frames = origin_points = rep_points = 0
    loss_sum = valid_count = 0
    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]
            origin_meta = sample.pop(full.ORIGIN_STATUS_KEY, None)
            data = point_collate_fn([sample])
            data = {key: (value.to(device, non_blocking=True)
                          if isinstance(value, torch.Tensor) else value)
                    for key, value in data.items()}
            if "segment" not in data:
                raise SystemExit("官方 data.val 样本缺少 segment 标签：每轮普通验证需要非 test_mode "
                                 "划分，请先核对官方配置的 val 段")
            result = model(data)
            rep = result["seg_logits"].float().reshape(-1, CLASSES)
            target = data["segment"].reshape(-1).cpu().numpy()
            n_valid = int((target >= 0).sum())
            loss_sum += n_valid * float(result["loss"])
            valid_count += n_valid
            predicted = rep.argmax(-1).reshape(-1).cpu().numpy()
            frame_matrix = record.new_matrix()
            record.accumulate(frame_matrix, predicted, target)
            matrix_rep += frame_matrix
            if scene_matrices is not None:
                scene = scenes[index]
                scene_matrix = scene_matrices.setdefault(scene, record.new_matrix())
                scene_matrix += frame_matrix
                scene_frames[scene] = scene_frames.get(scene, 0) + 1
            has_origin = (isinstance(data.get("origin_segment"), torch.Tensor)
                          and "origin_logits" in result and "origin_base_logits" in result)
            if has_origin:
                labels = record.check_labels(
                    data["origin_segment"].reshape(-1).cpu().numpy())
                off = result["origin_base_logits"].float().argmax(-1).cpu().numpy()
                on = result["origin_logits"].float().argmax(-1).cpu().numpy()
                record.accumulate(matrix_off, off, labels)
                record.accumulate(matrix_on, on, labels)
                accumulate_head(correction, on, labels, off)
                origin_frames += 1
                origin_points += int(len(labels))
                rep_points += int(len(data["coord"]))
            elif origin_meta is not None:
                origin_points += int(origin_meta.get("origin_points") or 0)
                rep_points += int(origin_meta.get("rep_points") or 0)
    metrics = {"frames": len(dataset), "loss": loss_sum / max(valid_count, 1), "matrix": matrix_rep,
               **record.scores(matrix_rep)}
    if origin_frames:
        metrics["origin"] = {
            "frames": origin_frames,
            "origin_points": origin_points,
            "rep_points": rep_points,
            "origin_rep_ratio": origin_points / max(rep_points, 1),
            "head_off": head_report({"matrix": matrix_off, "labelled_points": 0}),
            "head_on": head_report({"matrix": matrix_on, "labelled_points": 0}),
            "correction": head_report(correction, with_reference=True)["correction"],
        }
    else:
        metrics["origin"] = {"frames": 0, "available": False,
                             "reason": "验证帧未带 origin_segment/origin_index/origin_coord/"
                                       "origin_strength（回填头未启用）"}
    if scene_matrices is not None:
        metrics["scenes"] = scene_matrices
        metrics["scene_frames"] = scene_frames
    return metrics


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


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    if protocol_json.get("treatment") != TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')}")
    paths = pathmod.load(args.paths)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读训练输出的 model_best.pth）")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None

    state = torch.load(weight, map_location="cpu", weights_only=False)
    ablation = full.checkpoint_ablation(state)
    plan = full.ablation_plan(ablation, protocol_json)
    head_settings = full.head_settings(protocol_json)

    sparse_settings = None
    if args.sparsity < 0 or args.sparsity > 1:
        raise SystemExit(f"--sparsity 必须在 [0, 1]，实际 {args.sparsity}")
    if args.sparsity > 0:
        if args.sparsity_mode not in AUGMENTATION.METHODS:
            raise SystemExit("--sparsity>0 时必须给 --sparsity-mode beam|uniform")
        registered = full.sparsity_settings(protocol_json)["eval_sparsities"]
        if args.sparsity not in registered:
            raise SystemExit(f"--sparsity {args.sparsity} 不在协议登记集合 {registered} 内"
                             "（新增条件请先写进协议 JSON）")
        sparse_settings = dict(full.sparsity_data_settings(protocol_json, args.sparsity_mode),
                               ratio=float(args.sparsity),
                               prob=full.sparsity_settings(protocol_json)["eval_prob"],
                               ring_source=args.ring_source or "auto",
                               passthrough_origin_index=False)
    elif args.sparsity_mode != "none":
        raise SystemExit("--sparsity 0 是 clean 条件，不能同时指定 --sparsity-mode")

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed

    import setup

    cfg = setup.build_eval_config(paths, values, output)
    aug_groups, tta_info = base_eval.apply_test_augments(cfg.data.test.test_cfg, args.tta)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    cfg.dump(str(output / "eval_config.py"))

    import pipeline
    dataset = build_dataset(cfg.data.test)
    original = pipeline.TestOrigin(dataset.transform)
    dataset.transform = original
    frames = len(dataset)
    if frames != values["validation_frames"] and not args.allow_subset:
        raise SystemExit(f"测试集帧数 {frames} 与协议登记值 {values['validation_frames']} 不一致"
                         "（确需子集请加 --allow-subset，且不得当正式成绩）")
    scenes, scene_source = record.scene_ids(dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))

    view = None
    if sparse_settings is not None:
        view = AUGMENTATION.attach_sparsity(
            dataset, sparse_settings, seed=values["seed"],
            epoch_value=AUGMENTATION.FixedEpoch(AUGMENTATION.EVAL_PHASE))
    source = view if view is not None else dataset
    condition = "clean" if args.sparsity <= 0 else f"{args.sparsity_mode}_{args.sparsity:g}"

    api, api_source = full.upstream_api()
    model = build_model(cfg.model)
    if plan["use_encoder"]:
        full.require_spconv()
    install_report = full.build_for_ablation(model, api, protocol_json, ablation)
    full.verify_installed(install_report, protocol_json)
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()
    print(f"评测：treatment={TREATMENT} ablation={ablation} condition={condition} "
          f"frames={frames} test_aug_count={tta_info['test_aug_count']} "
          f"tta_spec_verified={tta_info['tta_spec_verified']} "
          f"scene_ids={'ok' if scenes is not None else 'missing'}")

    probe = source[0]
    if not probe.get("fragment_list"):
        raise SystemExit("测试帧缺少 fragment_list：官方配置的 test_mode 未按预期分片，"
                         "无法按原始点回填评测（不得改用合成批）")
    identity_index = base_eval.identity_group_index(cfg.data.test.test_cfg)
    if identity_index is None:
        geometry_group = 0 if args.tta == 10 else None
        geometry_source = "未在 aug_transform 中识别出恒等几何组，退回第 0 组坐标做分层"
    else:
        geometry_group = identity_index
        geometry_source = f"aug_transform[{identity_index}]（恒等几何组）"

    matrix_off = record.new_matrix()
    matrix_on = record.new_matrix()
    strata_off, strata_on = {}, {}
    correction = new_head_cell()
    conflict = {"head_off": {name: new_head_cell()
                            for name in ("all", "single_class_cell", "multi_class_cell")},
                "head_on": {name: new_head_cell()
                            for name in ("all", "single_class_cell", "multi_class_cell")},
                "counts": {}}
    scene_matrices, scene_frames = {}, {}
    frame_times, data_seconds, inference_seconds = [], 0.0, 0.0
    sparsity_stats = AUGMENTATION.empty_epoch_stats()
    coord_sources, strength_sources = set(), set()
    origin_pairs = {"frames": 0, "origin_points": 0, "rep_points": 0,
                    "mass_min": None, "mass_sum": 0.0}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(frames):
            frame_started = time.perf_counter()
            data_started = time.perf_counter()
            frame = source[index]
            data_seconds += time.perf_counter() - data_started
            if view is not None:
                meta = frame.get(AUGMENTATION.STATUS_KEY)
                if meta is None:
                    raise RuntimeError("稀疏帧缺少统计：插入点未生效，拒绝按未知条件评测")
                AUGMENTATION.accumulate_epoch_stats(
                    sparsity_stats, AUGMENTATION.merge_batch([meta]))
            inference_started = time.perf_counter()
            labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
            inverse = np.asarray(frame["inverse"]).reshape(-1)
            n_frame, n_origin = len(frame["segment"]), len(labels)
            coord_sources.add("pre_grid_original_xyz_per_transform")
            strength_sources.add("pre_grid_original_strength")
            probabilities_frame = torch.zeros((n_frame, CLASSES), device=device)
            probabilities_on = torch.zeros((n_origin, CLASSES), device=device)
            mass_on = torch.zeros(n_origin, device=device)
            for group, fragment in base_eval.fragment_groups(frame):
                collated = point_collate_fn([fragment])
                if "index" not in collated:
                    raise SystemExit(f"测试片段缺少 index 映射：{frame.get('name')}")
                collated = {key: (value.to(device, non_blocking=True)
                                  if isinstance(value, torch.Tensor) else value)
                            for key, value in collated.items()}
                fragment_index = collated["index"].long().reshape(-1)
                n_rep = int(len(collated["coord"]))
                covered_rows, fields = original.inputs(frame, fragment, aug_groups[group], device)
                covered_count = len(covered_rows)
                collated.update(fields)
                result = model(collated)
                rep_probability = result["seg_logits"].float().softmax(-1)
                if rep_probability.shape[0] != n_rep:
                    raise SystemExit(f"片段 logits 与代表点数不一致：{frame.get('name')}")
                probabilities_frame.index_add_(0, fragment_index, rep_probability)
                if "origin_logits" not in result:
                    raise SystemExit(
                        f"回填头没有生效：模型未返回 origin_logits（帧 {frame.get('name')} 组 "
                        f"{group}）。回填头需要 origin_segment/origin_index/origin_coord/"
                        "origin_strength 四个字段，缺字段本实现直接报错")
                on_probability = result["origin_logits"].float().softmax(-1)
                if on_probability.shape[0] != covered_count:
                    raise SystemExit(f"回填头原点 logits 行数 {on_probability.shape[0]} 与该组覆盖的"
                                     f"原始点数 {covered_count} 不一致：{frame.get('name')}")
                probabilities_on.index_add_(0, covered_rows, on_probability)
                mass_on.index_add_(0, covered_rows,
                                   torch.ones(covered_count, device=device))
                if group == 0:
                    origin_pairs["rep_points"] += n_rep
            masses = probabilities_frame.sum(-1, keepdim=True)
            if not bool(masses.gt(0).all()):
                raise SystemExit(f"存在未被片段覆盖的帧点：{frame.get('name')}"
                                 "（每帧必须被十组增强完整覆盖，与底座口径一致）")
            if not bool(mass_on.gt(0).all()):
                missing = int((mass_on <= 0).sum())
                raise SystemExit(f"有 {missing} 个原始点没有被任何测试变换组覆盖（帧 "
                                 f"{frame.get('name')}）：无法给出回填头原始点分数，"
                                 "拒绝把缺失点当作零概率")
            off_origin = (probabilities_frame / masses)[inverse]
            on_origin = probabilities_on / mass_on.clamp_min(1.0)[:, None]
            predicted_off = off_origin.argmax(-1).cpu().numpy()
            predicted_on = on_origin.argmax(-1).cpu().numpy()
            frame_matrix = record.new_matrix()
            record.accumulate(matrix_off, predicted_off, labels)
            record.accumulate(matrix_on, predicted_on, labels)
            record.accumulate(frame_matrix, predicted_on, labels)
            accumulate_head(correction, predicted_on, labels, predicted_off)
            origin_pairs["frames"] += 1
            origin_pairs["origin_points"] += n_origin
            frame_mass_min = int(mass_on.min())
            origin_pairs["mass_min"] = (frame_mass_min if origin_pairs["mass_min"] is None
                                        else min(origin_pairs["mass_min"], frame_mass_min))
            origin_pairs["mass_sum"] += float(mass_on.sum())
            masks, cell_counts = cell_conflict_masks(
                original.coord, labels)
            for key, value in cell_counts.items():
                conflict["counts"][key] = int(conflict["counts"].get(key, 0) + value)
            strata_masks = base_eval.strata_masks(
                original.coord, labels)
            base_eval.accumulate_strata(strata_off, strata_masks, predicted_off, labels)
            base_eval.accumulate_strata(strata_on, strata_masks, predicted_on, labels)
            for name, mask in masks.items():
                accumulate_head(conflict["head_off"][name], predicted_off[mask], labels[mask])
                accumulate_head(conflict["head_on"][name], predicted_on[mask], labels[mask])
            if scenes is not None:
                scene = scenes[index]
                scene_matrix = scene_matrices.setdefault(scene, record.new_matrix())
                scene_matrix += frame_matrix
                scene_frames[scene] = scene_frames.get(scene, 0) + 1
            inference_seconds += time.perf_counter() - inference_started
            frame_times.append(time.perf_counter() - frame_started)
            if (index + 1) % 500 == 0:
                print(f"  {index + 1}/{frames} frames  "
                      f"关闭 mIoU={record.scores(matrix_off)['miou_pct']:.2f}  "
                      f"启用 mIoU={record.scores(matrix_on)['miou_pct']:.2f}  "
                      f"{time.perf_counter() - started:.0f}s")
    total_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    frame_times = np.asarray(frame_times, dtype=np.float64)

    head_off = head_report({"matrix": matrix_off, "labelled_points": 0})
    head_on = head_report({"matrix": matrix_on, "labelled_points": 0})
    correction_report = head_report(correction, with_reference=True)["correction"]
    conflict_report = {
        name: {"head_off": head_report(conflict["head_off"][name]),
               "head_on": head_report(conflict["head_on"][name])}
        for name in ("all", "single_class_cell", "multi_class_cell")}
    counts = conflict["counts"]
    if counts.get("labelled_cells"):
        counts["single_class_cell_ratio"] = counts["single_class_cells"] / counts["labelled_cells"]
        counts["multi_class_cell_ratio"] = counts["multi_class_cells"] / counts["labelled_cells"]
    ratio = origin_pairs["origin_points"] / max(origin_pairs["rep_points"], 1)
    report = {
        "schema": "full_point_model_eval_v1",
        "status": "completed",
        "baseline": protocol_json.get("baseline"),
        "treatment": TREATMENT,
        "ablation": ablation,
        "ablation_plan": plan,
        "condition": condition,
        "weight": str(weight),
        "weight_epoch": state.get("epoch"),
        "weight_validation": record.public_metrics(state.get("validation") or {}),
        "protocol": protocol_json,
        "model_config": paths["ptv3_config"],
        "data_root": paths["data_root"],
        "frames": frames,
        "batch_size": 1,
        "subset": frames != values["validation_frames"],
        "point_level": ("片段 index 累加（代表点）→ 2.5 cm 帧点 inverse → 原始点；"
                        "回填头的格内偏移按每个测试变换自身的坐标系计算，两级逆映射都保留"),
        "two_stage_inverse_mapping": {
            "stage1": "fragment index（代表点 → 帧点）+ 作者规则 softmax 累加/归一化",
            "stage2": "frame inverse（原始点 → 帧点）取回分数与格内偏移",
            "backfill_head": "每个测试变换组都注入该组的 origin_index/origin_coord，"
                             "不把其它组的坐标系混用",
        },
        "origin_head_off": head_off,
        "origin_head_on": head_on,
        "origin_head_off_note": "关闭回填头 = 代表点分数回填原始点；与 _ptv3_base/P0 同累加口径",
        "delta_head_on_vs_off": {
            "miou_pt": head_on["miou_pct"] - head_off["miou_pct"],
            "macc_pt": head_on["macc_pct"] - head_off["macc_pct"],
            "oa_pt": head_on["oa_pct"] - head_off["oa_pct"],
            "per_class_iou_pt": {name: head_on["per_class"][name]["iou_pct"]
                                 - head_off["per_class"][name]["iou_pct"]
                                 for name in record.CLASS_NAMES},
        },
        "net_correction": correction_report,
        "conflict": {"cells": counts, "grid": CONFLICT_GRID, "heads": conflict_report},
        "strata": {"head_off": {name: record.scores(value)
                                for name, value in sorted(strata_off.items())},
                   "head_on": {name: record.scores(value)
                               for name, value in sorted(strata_on.items())}},
        "support": {"frames": origin_pairs["frames"],
                    "origin_points": origin_pairs["origin_points"],
                    "rep_points": origin_pairs["rep_points"],
                    "origin_rep_ratio_mean": ratio if origin_pairs["frames"] else None,
                    "head_on_groups_per_origin_mean": (
                        origin_pairs["mass_sum"] / origin_pairs["origin_points"]
                        if origin_pairs["origin_points"] else None),
                    "head_on_groups_per_origin_min": origin_pairs["mass_min"],
                    "head_on_note": "回填头的原始点分数按“覆盖到该点的变换组数”归一化（作者规则）；"
                                    "每个变换组只覆盖其 5 cm 分片包含的帧点"},
        "origin_fields": {"coord_sources": sorted(coord_sources),
                          "strength_sources": sorted(strength_sources)},
        "model_api_source": api_source,
        "install_report": install_report,
        "head_settings": head_settings,
        "sparsity": {
            "condition": condition,
            "ratio": float(args.sparsity),
            "mode": args.sparsity_mode,
            "stats": AUGMENTATION.epoch_stats_row(0, sparsity_stats) if view is not None else None,
        },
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
        if (baseline.get("treatment") != TREATMENT
                or baseline.get("ablation") != ablation
                or baseline.get("condition") != condition):
            raise SystemExit("--compare-to 指向的 summary 不是同一组/同一条件"
                             f"（treatment/ablation/condition = {baseline.get('treatment')}/"
                             f"{baseline.get('ablation')}/{baseline.get('condition')}）")
        off = baseline["origin_head_off"]
        report["comparison"] = {
            "baseline_summary": str(compare_to),
            "baseline_test_aug_count": 1,
            "delta_miou_pt": head_off["miou_pct"] - off["miou_pct"],
            "delta_macc_pt": head_off["macc_pct"] - off["macc_pct"],
            "delta_oa_pt": head_off["oa_pct"] - off["oa_pct"],
            "delta_per_class_iou_pt": {
                name: head_off["per_class"][name]["iou_pct"] - off["per_class"][name]["iou_pct"]
                for name in record.CLASS_NAMES},
            "note": "对比的是关闭回填头（代表点分数回填）的累计口径；启用回填头的差异另见 "
                    "delta_head_on_vs_off",
        }
    else:
        report["comparison"] = None
        if args.tta == 10:
            report["comparison_note"] = "未提供 --compare-to；十组 TTA 与单次的差异未核对"

    record.write_json(output / "summary.json", report)
    print(f"[{TREATMENT}/{ablation}/{condition}/tta{args.tta}] frames={frames} "
          f"关闭回填头 mIoU={head_off['miou_pct']:.2f} "
          f"启用回填头 mIoU={head_on['miou_pct']:.2f} "
          f"净纠错={correction_report['net_fixed']} "
          f"peak={report['peak_gpu_mb']}MB total={total_seconds:.0f}s")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
