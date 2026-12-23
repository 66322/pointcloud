"""F0′（无效视觉特征隔离）—— 评测入口：三条件 + 单次原始点 + 逐层有效行 + 净改对。

口径（与 ``experiments/fusion/_ditr_base`` 一致，不改写）
------------------------------------------------------
- 读 ``model/model_best.pth``（验证最佳权重），并按权重里记录的组别装配同一个组别
  （组别不同则拒绝：同一份权重不能跨组解释）；
- 全 6,019 帧、批量 1、默认单次恒等变换（``--tta 1``），逐 ``fragment_list`` 前向 ->
  ``index`` 累加概率 -> 质量归一化 -> ``origin_segment``/``inverse`` 回填**原始点**再计分；
- 相机条件只改 ``image_mask``：``only_front`` 只留 CAM_FRONT，``none`` 全关（点上无投影即走
  上游 missing 向量）；模型结构与图像前向不跳过（与 D0 一致，``--skip-vision`` 未实现）；
- 分层：全点、0–20/20–40/≥40 m、语义边界/内部、视锥内/外；视锥按**当前条件**的投影掩码定义；
- 逐层视觉统计：每帧取一次快照（进入投影的行数、有效行占比、无效残差范数、投影输入均值/方差、
  池化污染簇/空洞簇比例），汇总写入 ``summary.json`` 的 ``level_stats``。

净改对（``--pairs``）
--------------------
pair 写作 ``A:B``（A 为图像条件，B 为参照，``none``=无图）。同一权重、同一原始点、同一次前向：
错转对 = B 判错且 A 判对；对转错 = B 判对且 A 判错；净改对 = 错转对 − 对转错。按 A 的逐点
投影掩码分视锥内/外，并按真值类分列。该口径只回答"同一权重下图像这一路注入的净纠错量"，
不是同协议无图训练对照。

同协议对比表（``--compare``）
----------------------------
读 ``<out>/<treatment>/<condition>/summary.json`` 与 ``<out>/<treatment>/pairs/summary.json``，
四组 × 三条件 + 净改对写一张表（``comparison.json``），四组同一协议、同一评测代码直接可比。

用法（服务器，工作目录为仓库根）：

    python experiments/fusion/invalid_visual_isolation/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json \\
        --treatment valid_rows --condition clean --tta 1 --gpu 0 \\
        --weight runs/f0_isolated_50ep/valid_rows/model/model_best.pth \\
        --out runs/f0_isolated_50ep/eval
    # 净改对（一次前向同时算 clean/none，结果写 <out>/<treatment>/pairs/summary.json）：
    #   ... --treatment valid_rows --pairs clean:none,only_front:none --gpu 0 --out .../eval
    # 同协议对比表：
    #   ... --compare --out runs/f0_isolated_50ep/eval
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

DEFAULT_CONFIG = HERE / "configs/f0_50ep.json"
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
    parser.add_argument("--pairs", help="净改对：A:B 逗号分隔，如 'clean:none,only_front:none'")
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
                        help="无数据/GPU：协议常量、四组语义、统计、净改对、指标折算自检")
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


def parse_pairs(text):
    """'clean:none,only_front:none' -> [('clean','none'), ('only_front','none')]。"""
    if not text:
        return []
    pairs = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if item.count(":") != 1:
            raise SystemExit(f"pair 必须写成 A:B：{item!r}")
        fused, reference = (part.strip() for part in item.split(":"))
        for name in (fused, reference):
            if name not in CONDITIONS:
                raise SystemExit(f"未知相机条件：{name}（可选 {CONDITIONS}）")
        if fused == reference:
            raise SystemExit(f"pair 两侧不能相同：{item!r}")
        pairs.append((fused, reference))
    if not pairs:
        raise SystemExit("--pairs 没有解析出任何 pair")
    return pairs


def correction_counts(fused, reference, labels, frustum, class_names=record.CLASS_NAMES):
    """错转对 / 对转错 / 净改对，按视锥内/外与真值类分列（同权重、同原始点）。"""
    labels = record.check_labels(np.asarray(labels).reshape(-1))
    keep = (labels >= 0) & (labels < record.CLASSES)
    fused = np.asarray(fused).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    frustum = np.asarray(frustum, dtype=bool).reshape(-1)

    def counts(mask):
        mask = mask & keep
        wrong_to_right = mask & (reference != labels) & (fused == labels)
        right_to_wrong = mask & (reference == labels) & (fused != labels)
        return {"points": int(mask.sum()),
                "wrong_to_right": int(wrong_to_right.sum()),
                "right_to_wrong": int(right_to_wrong.sum()),
                "net": int(wrong_to_right.sum()) - int(right_to_wrong.sum())}

    result = counts(np.ones(len(labels), dtype=bool))
    result["frustum_in"] = counts(frustum)
    result["frustum_out"] = counts(~frustum)
    result["per_class"] = {}
    for index, name in enumerate(class_names):
        entry = counts(labels == index)
        result["per_class"][name] = {"wrong_to_right": entry["wrong_to_right"],
                                     "right_to_wrong": entry["right_to_wrong"],
                                     "net": entry["net"]}
    return result


def _merge_plain(total, extra, keys=("points", "wrong_to_right", "right_to_wrong")):
    """合并一层计数；net 由 wrong_to_right − right_to_wrong 重算。"""
    for key in keys:
        total[key] = total.get(key, 0) + int(extra[key])
    total["net"] = total["wrong_to_right"] - total["right_to_wrong"]
    return total


def merge_counts(total, extra):
    _merge_plain(total, extra)
    for key in ("frustum_in", "frustum_out"):
        _merge_plain(total.setdefault(key, {"points": 0, "wrong_to_right": 0,
                                            "right_to_wrong": 0, "net": 0}), extra[key])
    for name, entry in extra["per_class"].items():
        _merge_plain(total["per_class"].setdefault(
            name, {"wrong_to_right": 0, "right_to_wrong": 0, "net": 0}), entry,
            keys=("wrong_to_right", "right_to_wrong"))
    return total


def empty_counts(class_names=record.CLASS_NAMES):
    total = {"points": 0, "wrong_to_right": 0, "right_to_wrong": 0, "net": 0,
             "frustum_in": {"points": 0, "wrong_to_right": 0, "right_to_wrong": 0, "net": 0},
             "frustum_out": {"points": 0, "wrong_to_right": 0, "right_to_wrong": 0, "net": 0},
             "per_class": {name: {"wrong_to_right": 0, "right_to_wrong": 0, "net": 0}
                           for name in class_names}}
    return total


# ---------------------------------------------------------------- 同协议对比表
def build_comparison(output_root, treatments, conditions, protocol):
    """由已有 summary.json 拼四组 × 三条件 + 净改对表（同协议、同评测代码，直接可比）。"""
    table = {"protocol_id": protocol["id"], "treatments": {}, "missing": []}
    for treatment in treatments:
        entry = {"conditions": {}, "pairs": {}}
        for condition in conditions:
            path = output_root / treatment / condition / "summary.json"
            if not path.is_file():
                table["missing"].append(str(path))
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            entry["conditions"][condition] = {
                "miou_pct": summary["overall"]["miou_pct"],
                "macc_pct": summary["overall"]["macc_pct"],
                "oa_pct": summary["overall"]["oa_pct"],
                "frustum_in_miou_pct": summary["strata"]["frustum_in"]["miou_pct"],
                "frustum_out_miou_pct": summary["strata"]["frustum_out"]["miou_pct"],
                "test_aug_count": summary["test_aug_count"],
                "best_epoch": summary["best_epoch"],
                "level_stats": summary.get("level_stats"),
            }
        pairs_path = output_root / treatment / "pairs" / "summary.json"
        if pairs_path.is_file():
            pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
            entry["pairs"] = {name: value for name, value in pairs["pairs"].items()}
        table["treatments"][treatment] = entry
    return table


def write_comparison(table, path):
    lines = []
    header = ["treatment"] + [f"{condition}" for condition in table["conditions"]]
    lines.append(" | ".join(header))
    lines.append(" | ".join("---" for _ in header))
    for treatment, entry in table["treatments"].items():
        row = [treatment]
        for condition in table["conditions"]:
            value = entry["conditions"].get(condition)
            row.append("—" if value is None else f"{value['miou_pct']:.3f}")
        lines.append(" | ".join(row))
    pair_lines = []
    for treatment, entry in table["treatments"].items():
        for name, value in entry["pairs"].items():
            pair_lines.append(f"{treatment} {name}: 错转对 {value['wrong_to_right']} "
                              f"对转错 {value['right_to_wrong']} 净 {value['net']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    record.write_json(path, table)
    text_path = path.with_suffix(".md")
    text_path.write_text("\n".join(lines + [""] + pair_lines) + "\n", encoding="utf-8")
    return "\n".join(lines + [""] + pair_lines)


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
        if args.compare or args.pairs:
            raise SystemExit("V3 评测不走旧 --compare/--pairs；同点配对由 experiments.v3 报告统一完成")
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
        table["conditions"] = protocol["eval"]["conditions"]
        print(write_comparison(table, output_root / "comparison.json"))
        if table["missing"]:
            print(f"缺少 {len(table['missing'])} 份 summary.json（见 comparison.json 的 missing）")
        return
    for name in ("paths", "out", "treatment"):
        if getattr(args, name) is None:
            raise SystemExit(f"评测需要 --{name}（--self-check/--compare 除外）")
    if bool(args.condition) == bool(args.pairs):
        raise SystemExit("--condition 与 --pairs 必须二选一（三条件主表用 --condition 各跑一次）")
    if args.pairs and args.tta != 1:
        raise SystemExit("--pairs 只支持 --tta 1（净改对必须在同一单次变换下比较）")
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
        condition_out = (output_root / args.treatment / (args.condition or "pairs"))
        condition_out.mkdir(parents=True, exist_ok=True)
    status_path = condition_out / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu,
                                       "condition": args.condition, "pairs": args.pairs,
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
                                       "pairs": args.pairs,
                                       "role": args.weight_role or "best", "tta": args.tta,
                                       "head": "main",
                                       "test_aug_count": summary["test_aug_count"]},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _prepare(args, protocol, paths, weight, output, paths_module, *,
             state=None, weight_meta=None):
    """建模型 + 装组别 + 校验权重组别。返回 (model, state, datasets 构造器, provenance)。"""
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
    install_audit = experiment_model.install(model, image_module, args.treatment, stats)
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

    return model, state, build, frozen, install_audit, stats, cfg, config_audit, provenance


def _main(args, protocol, paths, weight, output, paths_module, *, state=None, weight_meta=None):
    import model as experiment_model  # noqa: F401  （组别语义见该文件）

    model, state, build, frozen, install_audit, stats, cfg, config_audit, provenance = _prepare(
        args, protocol, paths, weight, output, paths_module,
        state=state, weight_meta=weight_meta)
    device = torch.device("cuda")

    if args.pairs:
        pairs = parse_pairs(args.pairs)
        needed = []
        for fused, reference in pairs:
            for name in (fused, reference):
                if name not in needed:
                    needed.append(name)
        datasets = {condition: build(condition, [[]]) for condition in needed}
        frames = len(next(iter(datasets.values())))
        for condition, dataset in datasets.items():
            if len(dataset) != frames:
                raise SystemExit(f"条件 {condition} 的帧数与其它条件不一致")
        if frames != record.VALIDATION_FRAMES and not args.allow_subset:
            raise SystemExit(f"评测帧数 {frames} 与协议登记值 {record.VALIDATION_FRAMES} 不一致"
                             "（确需子集请加 --allow-subset）")
        return _pairs(args, protocol, model, state, datasets, pairs, frames, output, frozen,
                      install_audit, stats, config_audit, provenance, weight)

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
            masks = strata_masks(coords, frustum, labels)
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
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    if v3_enabled and weight_meta is None:
        from experiments.v3 import checkpoint as v3_checkpoint

        weight_meta = v3_checkpoint.validate_weight_for_eval(
            state, args.weight_role, protocol, tta=args.tta)
    summary = {
        "treatment": args.treatment, "treatment_definition": protocol["treatments"][args.treatment],
        "install": install_audit,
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
        "overall": metrics, "per_class": metrics["per_class"],
        "strata": {name: record.scores(value) for name, value in sorted(strata_matrices.items())},
        "strata_definition": {
            "dist": "原始点传感器坐标欧氏距离 [0,20) / [20,40) / [40,∞) m",
            "boundary": "1 m 体素内标签极差 > 0（同格异类）",
            "frustum": "按当前条件的逐点投影掩码（clean=六路原始视锥；none 全在视锥外）",
        },
        "level_stats": level_stats,
        "level_stats_note": "逐帧快照等权平均；enc=池化侧，dec=注入投影侧；字段语义见协议 JSON",
        "scenes": len(scene_tokens),
        "scene_confusion": {token: scene_matrix[row].tolist()
                            for row, token in enumerate(scene_tokens)},
        "timing": {"frames": frames, "total_seconds": float(seconds.sum()),
                   "mean_ms": float(1000 * seconds.mean()),
                   "median_ms": float(1000 * np.median(seconds)),
                   "p95_ms": float(1000 * np.percentile(seconds, 95))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "protocol": protocol, "config_audit": config_audit, "provenance": provenance,
    }
    if v3_regions is not None:
        summary["regions"] = {name: value.tolist() for name, value in v3_regions.items()}
    record.write_json(output / "summary.json", summary)
    print(f"[{args.treatment}/{args.condition}/tta{len(pipelines)}] frames={frames} "
          f"mIoU={metrics['miou_pct']:.2f} mAcc={metrics['macc_pct']:.2f} "
          f"OA={metrics['oa_pct']:.2f} 中位耗时={summary['timing']['median_ms']:.1f} ms/帧 "
          f"视锥内={summary['strata']['frustum_in']['miou_pct']:.2f} "
          f"视锥外={summary['strata']['frustum_out']['miou_pct']:.2f}")
    return summary


def _pairs(args, protocol, model, state, datasets, pairs, frames, output, frozen, install_audit,
           stats, config_audit, provenance, weight):
    """同一权重、同一原始点、同一次前向：逐帧算所需条件，再累计净改对与各条件 mIoU。"""
    device = torch.device("cuda")
    conditions = list(datasets)
    matrices = {name: np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
                for name in conditions}
    level_accumulator = {}
    counts = {f"{fused}:{reference}": empty_counts() for fused, reference in pairs}
    frame_seconds = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(frames):
            started = time.perf_counter()
            predictions, frustums, labels = {}, {}, None
            for condition in conditions:
                frame = datasets[condition][index]
                probabilities, frame_labels, _, _, _, _ = record.frame_probabilities(
                    model, frame, device, with_loss=False)
                predictions[condition] = probabilities.argmax(-1).cpu().numpy()
                _, frustum, original_labels = datasets[condition].get_data.original
                frustums[condition] = frustum
                if labels is None:
                    labels = original_labels
                elif not np.array_equal(labels, original_labels):
                    raise RuntimeError(f"不同相机条件下的原始点标签不一致：{frame.get('name')}")
                matrices[condition] += record.matrix_from(predictions[condition], labels)
            for fused, reference in pairs:
                merge_counts(counts[f"{fused}:{reference}"],
                             correction_counts(predictions[fused], predictions[reference],
                                               labels, frustums[fused]))
            frame_seconds.append(time.perf_counter() - started)
            experiment_model.merge_snapshot(level_accumulator, stats.snapshot())

    seconds = np.asarray(frame_seconds, dtype=np.float64)
    summary = {
        "mode": "net_correction",
        "treatment": args.treatment, "treatment_definition": protocol["treatments"][args.treatment],
        "install": install_audit, "weight": str(weight), "frames": frames,
        "test_aug_count": 1, "tta": 1,
        "conditions": conditions,
        "pair_definition": "pair=A:B，A 为图像条件、B 为参照。错转对=B 判错且 A 判对；"
                           "对转错=B 判对且 A 判错；净改对=错转对−对转错。"
                           "视锥内/外按 A 条件的逐点投影掩码；per_class 按真值类",
        "condition_scores": {name: record.scores(matrices[name]) for name in conditions},
        "pairs": counts,
        "level_stats": experiment_model.merged_mean(level_accumulator),
        "best_epoch": state.get("epoch"),
        "best_validation_miou": (state.get("validation") or {}).get("miou_pct"),
        "run_id": (state.get("lab") or {}).get("run_id"),
        "protocol_id": protocol["id"],
        "limitation": protocol["eval"]["net_correction"]["limitation"],
        "skipped_vision": False, "unimplemented": UNIMPLEMENTED,
        "timing": {"frames": frames, "total_seconds": float(seconds.sum()),
                   "mean_ms": float(1000 * seconds.mean())},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "initialization": {"loaded_weight": str(weight), "frozen": frozen,
                           "dino": protocol["protocol"]["dino"]},
        "protocol": protocol, "config_audit": config_audit, "provenance": provenance,
    }
    record.write_json(output / "summary.json", summary)
    for name, value in counts.items():
        print(f"[{args.treatment}/pairs {name}] 错转对={value['wrong_to_right']} "
              f"对转错={value['right_to_wrong']} 净改对={value['net']} "
              f"锥内净={value['frustum_in']['net']} 锥外净={value['frustum_out']['net']}")
    for name in conditions:
        score = summary["condition_scores"][name]
        print(f"[{args.treatment}/pairs {name}] mIoU={score['miou_pct']:.2f} "
              f"OA={score['oa_pct']:.2f}")
    return summary


if __name__ == "__main__":
    main()
