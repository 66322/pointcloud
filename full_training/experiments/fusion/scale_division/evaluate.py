"""逐尺度分工（scale_division）—— 评测入口：三条件 + 单次原始点 + 逐尺度统计 + 薄结构/远距/锥内外。

口径（与 ``experiments/fusion/_ditr_base`` 一致，不改写）
------------------------------------------------------
- 读 ``model/model_best.pth``（验证最佳权重），并按权重里记录的组别装配同一个组别
  （组别不同则拒绝：同一份权重不能跨组解释）；
- 全 6,019 帧、批量 1、默认单次恒等变换（``--tta 1``），逐 ``fragment_list`` 前向 ->
  ``index`` 累加概率 -> 质量归一化 -> ``origin_segment``/``inverse`` 回填**原始点**再计分；
- 相机条件只改 ``image_mask``：``only_front`` 只留 CAM_FRONT，``none`` 全关（点上无投影即走
  上游 missing 向量）；模型结构与图像前向不跳过（与 D0 一致，``--skip-vision`` 未实现）；
- 分层：全点、0–20/20–40/≥40 m、语义边界/内部、薄结构类/其余、视锥内/外；视锥按**当前条件**的
  投影掩码定义；
- 逐尺度统计：每帧取一次快照（每层点数、有效行数/占比、投影行数、注入残差与输入范数、跨块
  门控通过率、差异项范数、池化侧污染簇/空洞簇比例），汇总写入 ``summary.json`` 的 ``level_stats``；
- 吞吐与显存：逐帧墙钟（均值/中位/P95、帧/秒）与 ``peak_gpu_bytes``。

同协议对比表（``--compare``）
----------------------------
读 ``<out>/<treatment>/<condition>/summary.json``，四组 × 三条件 + 逐层投影行数与薄结构/远距/锥外
写一张表（``comparison.json``），四组同一协议、同一评测代码直接可比。

用法（服务器，工作目录为仓库根）：

    python experiments/fusion/scale_division/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/scale_division/configs/scale_division_50ep.json \\
        --treatment coarse_semantic_fine_detail --condition clean --tta 1 --gpu 0 \\
        --weight runs/scale_division_50ep/coarse_semantic_fine_detail/model/model_best.pth \\
        --out runs/scale_division_50ep/eval
    # 同协议对比表：
    #   ... --compare --out runs/scale_division_50ep/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _entry in (str(BASE), str(HERE)):
    if _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)      # 本目录必须在最前：_ditr_base 也有 evaluate.py 等同名模块
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch

import model as experiment_model
import record

DEFAULT_CONFIG = HERE / "configs/scale_division_50ep.json"
UNIMPLEMENTED = {
    "skip_vision": "未实现：none 条件仍走上游 get_image_feat（不跳视觉编码），与 D0 一致",
}
CONDITIONS = ("clean", "only_front", "none")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="协议 JSON")
    parser.add_argument("--treatment", choices=experiment_model.TREATMENTS,
                        help="权重所属组别（必须与权重记录一致）")
    parser.add_argument("--condition", choices=CONDITIONS, help="单条件评测")
    parser.add_argument("--compare", action="store_true", help="由已有 summary.json 拼同协议对比表")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="测试增强组数：1=单次恒等；10=五尺度×原/翻（仅单条件模式）")
    parser.add_argument("--weight", help="待评权重，默认 <train-out>/model/model_best.pth")
    parser.add_argument("--train-out", help="训练输出目录；与 --weight 二选一")
    parser.add_argument("--out", help="评测根目录；单条件写 <out>/<treatment>/<condition>/summary.json")
    parser.add_argument("--weight-role", choices=("best", "last"), default=None,
                        help="V3 必填：显式声明权重角色 best|last；旧协议缺省保持 model_best.pth")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--allow-subset", action="store_true", help="允许少于 6019 帧（调试用）")
    parser.add_argument("--self-check", action="store_true",
                        help="无数据/GPU：协议常量、四组语义、统计、分层、指标折算自检")
    return parser.parse_args()


def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


tta_pipelines = record.tta_pipelines


def strata_masks(coords, frustum, labels, *, thin_indices=(), cell_size=1.0):
    """原始点上的分层掩码：全点、距离三段、语义边界/内部、薄结构类/其余、视锥内/外。

    ``thin_indices`` 是薄结构类的类别下标（协议 JSON 的 ``eval.thin_classes``）。口径由本项目
    定义（nuScenes 里细长或小尺寸目标的类），不是作者口径；另保留 1 m 体素语义边界作补充。
    """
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
    thin = np.zeros(len(labels), dtype=bool)
    for index in thin_indices:
        thin |= labels == int(index)
    return {
        "all": np.ones(len(coords), dtype=bool),
        "dist_0_20": distance < 20.0,
        "dist_20_40": (distance >= 20.0) & (distance < 40.0),
        "dist_40_plus": distance >= 40.0,
        "boundary": boundary,
        "interior": ~boundary,
        "thin_object": thin,
        "non_thin": ~thin,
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


def thin_indices(protocol):
    """协议里的薄结构类名 -> 类别下标（名字对不上直接报错，不静默空集）。"""
    names = protocol["eval"].get("thin_classes") or ()
    unknown = [name for name in names if name not in record.CLASS_NAMES]
    if unknown:
        raise SystemExit(f"薄结构类名不在 nuScenes 16 类里：{unknown}")
    return tuple(record.CLASS_NAMES.index(name) for name in names)


# ---------------------------------------------------------------- 同协议对比表
def build_comparison(output_root, treatments, conditions, protocol):
    """由已有 summary.json 拼四组 × 三条件 + 逐层投影行数与专项分层表。"""
    table = {"protocol_id": protocol["id"], "conditions": list(conditions),
             "treatments": {}, "missing": []}
    for treatment in treatments:
        entry = {"conditions": {}, "missing": []}
        for condition in conditions:
            path = output_root / treatment / condition / "summary.json"
            if not path.is_file():
                table["missing"].append(str(path))
                entry["missing"].append(condition)
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            strata = summary["strata"]
            entry["conditions"][condition] = {
                "miou_pct": summary["overall"]["miou_pct"],
                "macc_pct": summary["overall"]["macc_pct"],
                "oa_pct": summary["overall"]["oa_pct"],
                "thin_object_miou_pct": strata["thin_object"]["miou_pct"],
                "dist_40_plus_miou_pct": strata["dist_40_plus"]["miou_pct"],
                "frustum_in_miou_pct": strata["frustum_in"]["miou_pct"],
                "frustum_out_miou_pct": strata["frustum_out"]["miou_pct"],
                "median_ms": summary["timing"]["median_ms"],
                "peak_gpu_bytes": summary["peak_gpu_bytes"],
                "test_aug_count": summary["test_aug_count"],
                "best_epoch": summary["best_epoch"],
                "projection_rows": {level: summary["level_stats"].get(f"dec{index}_proj_rows")
                                    for index, level in enumerate(experiment_model.LEVEL_NAMES)},
            }
        table["treatments"][treatment] = entry
    return table


def write_comparison(table, path):
    header = ["treatment"] + [f"{condition}" for condition in table["conditions"]]
    lines = [" | ".join(header), " | ".join("---" for _ in header)]

    def cell(entry, condition, field, digits=3):
        value = entry["conditions"].get(condition)
        return "—" if value is None else f"{value[field]:.{digits}f}"

    for treatment, entry in table["treatments"].items():
        lines.append(" | ".join([treatment] + [cell(entry, condition, "miou_pct")
                                               for condition in table["conditions"]]))
    rows = []
    for treatment, entry in table["treatments"].items():
        for condition, value in entry["conditions"].items():
            rows.append(f"{treatment} {condition}: 薄结构 {value['thin_object_miou_pct']:.3f} "
                        f"≥40m {value['dist_40_plus_miou_pct']:.3f} "
                        f"锥内 {value['frustum_in_miou_pct']:.3f} "
                        f"锥外 {value['frustum_out_miou_pct']:.3f} "
                        f"中位 {value['median_ms']:.1f} ms "
                        f"投影行 40/20/10/5={list(value['projection_rows'].values())}")
    path.parent.mkdir(parents=True, exist_ok=True)
    record.write_json(path, table)
    text = "\n".join(lines + [""] + rows) + "\n"
    path.with_suffix(".md").write_text(text, encoding="utf-8")
    return "\n".join(lines + [""] + rows)


# ---------------------------------------------------------------- 入口
def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    if args.self_check:
        import smoke

        passed = smoke.run_checks(config_path)
        print("自检通过：")
        for name in passed:
            print(f"  - {name}")
        return
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    if v3_enabled:
        if args.compare:
            raise SystemExit("V3 评测不走旧 --compare；同点配对由 experiments.v3 报告统一完成")
        if args.weight_role is None:
            raise SystemExit("V3 评测必须显式传 --weight-role best|last")
        if not args.weight or args.train_out:
            raise SystemExit("V3 评测必须显式传 --weight 真实路径，不用 --train-out 隐式选权重")
        if not args.condition:
            raise SystemExit("V3 评测必须显式传 --condition clean|only_front|none")
    if args.compare:
        if not args.out:
            raise SystemExit("--compare 需要 --out（评测根目录）")
        output_root = absolute(args.out)
        table = build_comparison(output_root, experiment_model.TREATMENTS,
                                 protocol["eval"]["conditions"], protocol)
        print(write_comparison(table, output_root / "comparison.json"))
        if table["missing"]:
            print(f"缺少 {len(table['missing'])} 份 summary.json（见 comparison.json 的 missing）")
        return
    for name in ("paths", "out", "treatment"):
        if getattr(args, name) is None:
            raise SystemExit(f"评测需要 --{name}（--self-check/--compare 除外）")
    if not args.condition:
        raise SystemExit("评测需要 --condition（三条件主表各跑一次）")
    if not args.weight and not args.train_out:
        raise SystemExit("评测需要 --weight（model_best.pth）或 --train-out（训练输出目录）")
    import paths as paths_module

    paths = paths_module.load(args.paths)
    weight = (absolute(args.weight) if args.weight
              else absolute(Path(args.train_out) / "model/model_best.pth"))
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读 model_best.pth）")
    output_root = absolute(args.out)
    preloaded_state = None
    weight_meta = None
    if v3_enabled:
        if args.treatment != protocol["v3"]["treatment"]:
            raise SystemExit(f"--treatment={args.treatment} 与 V3 配置组别 "
                             f"{protocol['v3']['treatment']} 不一致")
        if output_root.name != "eval":
            raise SystemExit("V3 评测 --out 必须是 <run_dir>/eval")
        from experiments.v3 import checkpoint as v3_checkpoint

        # 权重只读盘/哈希一次：后续 _main/_prepare 复用这份已校验 payload 与元数据。
        preloaded_state, weight_meta = v3_checkpoint.load_weight_for_eval_with_report(
            weight, args.weight_role, protocol, tta=args.tta)
        condition_out = v3_checkpoint.evaluation_output_dir(
            output_root.parent, run_id=protocol["v3"]["run_id"], role=args.weight_role,
            tta=args.tta, condition=args.condition, head="main",
            epoch=weight_meta["epoch"], protocol_hash=weight_meta["protocol_hash"],
            weight_hash=weight_meta["weight_hash"])
    else:
        condition_out = output_root / args.treatment / args.condition
        condition_out.mkdir(parents=True, exist_ok=True)
    status_path = condition_out / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu,
                                       "condition": args.condition,
                                       "role": args.weight_role or "best", "tta": args.tta,
                                       "head": "main"},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        summary = _main(args, protocol, paths, weight, condition_out, paths_module,
                        state=preloaded_state, weight_meta=weight_meta)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "condition": args.condition,
                                       "role": args.weight_role or "best", "tta": args.tta,
                                       "head": "main",
                                       "test_aug_count": summary["test_aug_count"]},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _prepare(args, protocol, paths, weight, output, paths_module, *,
             state=None, weight_meta=None):
    """建模型 + 装组别 + 校验权重组别。返回 (model, state, 数据集构造器, 冻结/装配审计, ...)。"""
    import checkpoint
    import pipeline
    import setup

    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    if v3_enabled:
        from experiments.v3 import checkpoint as v3_checkpoint

        if state is None:
            state, weight_meta = v3_checkpoint.load_weight_for_eval_with_report(
                weight, args.weight_role, protocol, tta=args.tta)
    else:
        state = checkpoint.load_best_state(weight)
        expected = f"{protocol['id']}__{args.treatment}"
        saved_run = (state.get("lab") or {}).get("run_id")
        if saved_run != expected:
            raise SystemExit(f"权重记录的 run_id={saved_run} 与本组 {expected} 不一致；"
                             "四组各自独立训练，不混用权重")
        saved_treatment = (state.get("init") or {}).get("treatment")
        if saved_treatment != args.treatment:
            raise SystemExit(f"权重记录的训练组别={saved_treatment} 与 --treatment={args.treatment} 不一致")

    if v3_enabled:
        # 与 D0/F05a/P 同一约定：外层已选物理卡时不得用 --gpu 二次改写或错记。
        selected_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selected_gpu is not None and selected_gpu != str(args.gpu):
            raise SystemExit(f"评测器不得二次覆盖已选卡：环境={selected_gpu} 参数={args.gpu}")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    provenance = paths_module.enter_upstream(paths)
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_image as image_module

    # base 的 setup.build_config 读协议体顶层键（seed/epochs/max_lr/...），传 body 不传整份 JSON
    cfg, config_audit = setup.build_config(paths, protocol["protocol"], output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    cfg.dump(str(output / "eval_config.py"))

    stats = experiment_model.LevelStats(enabled=True)
    model = build_model(cfg.model)
    stripped = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    install_audit = experiment_model.install(
        model, image_module, args.treatment, stats,
        patch_size=protocol["image"]["patch_size"])
    install_audit["label"] = protocol["treatments"][args.treatment]["label"]
    from experiments.v3.host_conditions import install_host_conditions
    install_host_conditions(model, image_module, protocol)
    model.load_state_dict(stripped, strict=True)
    frozen = pipeline.freeze_vision(model)
    model.to(device).eval()

    def build(condition, pipeline_specs):
        cfg.data.test.test_cfg.aug_transform = pipeline_specs
        from experiments.v3.data_wiring import configure_evaluation_dataset
        return configure_evaluation_dataset(build_dataset(cfg.data.test), protocol, condition,
                                            pipeline=pipeline, tta=args.tta)

    return model, state, build, frozen, install_audit, stats, config_audit, provenance


def _main(args, protocol, paths, weight, output, paths_module, *, state=None, weight_meta=None):
    model, state, build, frozen, install_audit, stats, config_audit, provenance = _prepare(
        args, protocol, paths, weight, output, paths_module,
        state=state, weight_meta=weight_meta)
    device = torch.device("cuda")

    pipelines = tta_pipelines(protocol, args.tta)
    dataset = build(args.condition, pipelines)
    frames = len(dataset)
    if frames != record.VALIDATION_FRAMES and not args.allow_subset:
        raise SystemExit(f"评测帧数 {frames} 与协议登记值 {record.VALIDATION_FRAMES} 不一致"
                         "（确需子集请加 --allow-subset）")
    scene_mapping = record.frame_scene_map(paths, [dataset.get_data_name(i) for i in range(frames)])
    scene_tokens, scene_rows = record.scene_layout(
        scene_mapping, [dataset.get_data_name(i) for i in range(frames)])
    scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
    thin = thin_indices(protocol)

    matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    strata_matrices = {}
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    v3_regions = ({name: np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
                   for name in ("front", "other", "outside")} if v3_enabled else None)
    level_accumulator = {}
    frame_seconds = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(frames):
            started = time.perf_counter()
            frame = dataset[index]
            probabilities, labels, _, _, _, _ = record.frame_probabilities(
                model, frame, device, with_loss=False)
            coords, frustum, _ = dataset.get_data.original
            masks = strata_masks(coords, frustum, labels, thin_indices=thin)
            predicted_original = probabilities.argmax(-1).cpu().numpy()
            confusion = record.matrix_from(predicted_original, labels)
            matrix += confusion
            if v3_regions is not None:
                raw6 = np.asarray(dataset.get_data.raw6, dtype=bool)
                observed = (labels >= 0) & (labels < record.CLASSES)
                any_view = raw6.any(-1)
                for name, keep in (("front", raw6[:, 0] & observed),
                                   ("other", any_view & ~raw6[:, 0] & observed),
                                   ("outside", ~any_view & observed)):
                    if keep.any():
                        v3_regions[name] += record.matrix_from(predicted_original[keep], labels[keep])
            scene_matrix[scene_rows[index]] += confusion.reshape(-1)
            accumulate_strata(strata_matrices, masks, predicted_original, labels)
            frame_seconds.append(time.perf_counter() - started)
            experiment_model.merge_snapshot(level_accumulator, stats.snapshot())

    seconds = np.asarray(frame_seconds, dtype=np.float64)
    metrics = record.scores(matrix)
    level_stats = experiment_model.merged_mean(level_accumulator)
    strata = {name: record.scores(value) for name, value in sorted(strata_matrices.items())}
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    if v3_enabled and weight_meta is None:
        from experiments.v3 import checkpoint as v3_checkpoint

        weight_meta = v3_checkpoint.validate_weight_for_eval(
            state, args.weight_role, protocol, tta=args.tta)
    summary = {
        "treatment": args.treatment, "treatment_definition": protocol["treatments"][args.treatment],
        "install": install_audit, "accounting": protocol["accounting"],
        "condition": args.condition, "weight": str(weight), "frames": frames,
        "test_aug_count": len(pipelines), "tta": args.tta,
        "tta_pipelines": pipelines,
        "best_epoch": state.get("epoch"),
        "epoch": state.get("epoch"),
        "role": (args.weight_role or "best"),
        "weight_role": (args.weight_role or "best"),
        "v3_weight": weight_meta,
        "head": "main",
        "best_validation_miou": (state.get("validation") or {}).get("miou_pct"),
        "run_id": (state.get("lab") or {}).get("run_id"),
        "protocol_id": protocol["id"],
        "point_level": "fragment_list 前向 -> index 累加概率 -> 质量归一化 -> "
                       "origin_segment/inverse 回填原始点",
        "condition_semantics": {
            "clean": "六路相机原始掩码",
            "only_front": "只保留 CAM_FRONT，其余相机 image_mask 关闭；模型结构与图像前向不变",
            "none": "六路 image_mask 全关；点上无投影走上游缺失向量；不跳过视觉编码前向",
        }[args.condition],
        "skipped_vision": False, "unimplemented": UNIMPLEMENTED,
        "initialization": {
            "initial_weight": "empty（训练时）；本次评测加载 model_best.pth",
            "dino": protocol["protocol"]["dino"],
            "dino_config_switch": config_audit["dinov2_frozen_config"],
            "frozen": frozen,
        },
        "overall": metrics, "per_class": metrics["per_class"], "strata": strata,
        "strata_definition": {
            "dist": "原始点传感器坐标欧氏距离 [0,20) / [20,40) / [40,∞) m",
            "boundary": "1 m 体素内标签极差 > 0（同格异类）",
            "thin_object": f"真值类属于 {list(protocol['eval']['thin_classes'])}（本项目定义，非作者口径）",
            "frustum": "按当前条件的逐点投影掩码（clean=六路原始视锥；none 全在视锥外）",
        },
        "level_stats": level_stats,
        "level_stats_note": "逐帧快照等权平均；enc=池化侧，dec=注入投影侧；"
                            "dec*_proj_rows 是每层真正进入 proj_image_feat 的行数",
        "level_stats_semantics": protocol["level_stats"]["semantics"],
        "scenes": len(scene_tokens),
        "scene_confusion": {token: scene_matrix[row].tolist()
                            for row, token in enumerate(scene_tokens)},
        "timing": {"frames": frames, "total_seconds": float(seconds.sum()),
                   "mean_ms": float(1000 * seconds.mean()),
                   "median_ms": float(1000 * np.median(seconds)),
                   "p95_ms": float(1000 * np.percentile(seconds, 95)),
                   "frames_per_second": float(frames / max(seconds.sum(), 1e-9))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "protocol": protocol, "config_audit": config_audit, "provenance": provenance,
    }
    if v3_regions is not None:
        summary["regions"] = {name: value.tolist() for name, value in v3_regions.items()}
    record.write_json(output / "summary.json", summary)
    print(f"[{args.treatment}/{args.condition}/tta{len(pipelines)}] frames={frames} "
          f"mIoU={metrics['miou_pct']:.2f} mAcc={metrics['macc_pct']:.2f} "
          f"OA={metrics['oa_pct']:.2f} 中位耗时={summary['timing']['median_ms']:.1f} ms/帧 "
          f"薄结构={strata['thin_object']['miou_pct']:.2f} "
          f"≥40m={strata['dist_40_plus']['miou_pct']:.2f} "
          f"视锥内={strata['frustum_in']['miou_pct']:.2f} "
          f"视锥外={strata['frustum_out']['miou_pct']:.2f} "
          f"投影行={[round(level_stats.get(f'dec{index}_proj_rows', -1), 1) for index in range(4)]}")
    return summary


if __name__ == "__main__":
    main()
