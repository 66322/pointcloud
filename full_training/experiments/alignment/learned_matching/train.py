"""§5.2 学习式局部匹配 —— 训练入口（方法 A 局部像素目标 / 方法 B 相机坐标目标）。

协议（``configs/matching_40ep.json``，``docs/EXPERIMENT_PROPOSALS.md`` §5.2）：

    数据      nuScenes 官方训练帧；每帧每轮均匀抽一台相机；20% 原标定，其余相机系 y 轴 ±4°、
              x 轴 ±0.30 m 连续采样；输入只有失准投影 + 点云 + RGB；名义投影只给目标与事后误差；
              仅颜色扰动，关闭几何增强；每帧至多 2,048 个按距离分层的点
    方法 A    3×7 候选（间隔 14 px）softmax 权重 + ±7 px 细偏移 + 图外拒绝头（0.1 倍 BCE）；
              像素 Smooth L1；预测像素 + 观测深度反投 → 同一 Kabsch 求解器
    方法 B    相机系三维坐标残差；米制 Smooth L1；同一 Kabsch 求解器
    训练      单卡 batch 4、40 轮、Adam、lr 2e-4、wd 1e-6、余弦到 2e-6、seed 20261101（候选种子）
    验证      固定验证帧（官方 val），每帧一台相机按帧号轮换六路、7 条件按帧号平衡分配；
              每轮全量验证；选模 = fitted 变体全点**截断平均可重投影误差**最小（上限 64 px，
              拒绝/无输出/图外记 64），同分保留较早轮；同时列正常条件误修率
    指标      原始参考点集合上的成功率、中位/P90、2/5/10 px 命中率、拒绝率、图外率、超窗口率、
              接受样本未截断统计、旋转/平移误差；不在「双方都接受的点」上宣称改进

用法（服务器，单卡）：

    python experiments/alignment/learned_matching/train.py --method local \\
        --paths configs/paths.local.json \\
        --config experiments/alignment/learned_matching/configs/matching_40ep.json \\
        --gpu 0 --out runs/matching_local_r01
    # 续训：同一 --out 加 --resume（协议 / 方法 / 子集必须一致）
    # 调试子集：--limit 50 --allow-subset（结果不得当协议成绩）

产物（``--out`` 下）：``model/model_best.pth``（只含可训练参数 + 验证信息，评测读它）、
``model/model_resume.pth``（覆盖式断点，正常结束后删除）、``epochs.csv``（每轮一行，含第一和
最后一轮）、``trajectory.jsonl``（每 20 步一行 + 每轮验证分表）、``summary.json``、
``status.json``、``config.py``、``first_step.json``、``train.log``。
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paths as pathmod                                      # noqa: E402
import data as datamod                                       # noqa: E402
import evaluate as evmod                                     # noqa: E402
import model_coords                                          # noqa: E402
import model_local                                           # noqa: E402
from pointcloud_lab.common import git_state, timestamp, write_json  # noqa: E402

METHOD_MODULES = {"local": model_local, "coords": model_coords}
TRAJECTORY_EVERY = 20
MAX_SKIPPED_PER_EPOCH = 20


# ---------------------------------------------------------------- 纯函数（smoke 直接核对）
def cosine_lr(index, epochs, max_lr, final_lr):
    """第 ``index`` 轮（0 基）的学习率：余弦从 max_lr 降到 final_lr（首轮 max、末轮 final）。"""
    epochs, index = int(epochs), int(index)
    if epochs <= 1:
        return float(max_lr if index <= 0 else final_lr)
    fraction = min(max(index, 0), epochs - 1) / (epochs - 1)
    return float(final_lr + 0.5 * (max_lr - final_lr) * (1.0 + math.cos(math.pi * fraction)))


def selection_value(payload):
    """选模指标：fitted 变体（共享求解器输出）的全点截断平均可重投影误差（px，越小越好）。"""
    return payload["overall"]["variants"]["fitted"]["truncated_error"]["mean"]


def is_better(value, best):
    """严格更小才算更好——同分保留较早轮（§10.2）。``best`` 为 None 表示还没有最佳。"""
    if value is None:
        return False
    return best is None or float(value) < float(best)


def clean_false_correction(payload):
    """正常（clean）条件误修率：拟合姿态偏离单位变换超过 0.5°/0.05 m 的帧占比（%）。"""
    block = payload["conditions"].get("clean")
    return None if block is None else block["pose"]["overcorrection_rate_pct"]


def flatten_metrics(summary):
    """一个 ``FrameScores.summary()`` → 可写 CSV / JSON 的扁平字段（保留分母与空值）。"""
    row = {}
    for variant in evmod.VARIANTS:
        block = summary["variants"][variant]
        prefix = f"{variant}_"
        row[prefix + "truncated_mean_px"] = block["truncated_error"]["mean"]
        row[prefix + "truncated_median_px"] = block["truncated_error"]["median"]
        row[prefix + "truncated_p90_px"] = block["truncated_error"]["p90"]
        row[prefix + "success_pct"] = block["projection_success_rate_pct"]
        row[prefix + "reject_pct"] = block["rejection_rate_pct"]
        row[prefix + "out_of_frame_pct"] = block["out_of_frame_rate_pct"]
        row[prefix + "beyond_window_pct"] = block["beyond_search_window_pct"]
        for threshold in pathmod.HIT_PIXELS:
            row[prefix + f"hit{int(threshold)}_pct"] = block["hit_rate_pct"][str(int(threshold))]
        row[prefix + "accepted_mean_px"] = block["accepted_error"]["mean"]
        row[prefix + "accepted_count"] = block["accepted_error"]["count"]
        row[prefix + "reference_points"] = block["reference_points"]
    pose = summary["pose"]
    row["pose_fit_ok_pct"] = pose["fit_ok_rate_pct"]
    row["pose_rotation_mean_deg"] = pose["rotation_error_deg"]["mean"]
    row["pose_rotation_median_deg"] = pose["rotation_error_deg"]["median"]
    row["pose_rotation_p90_deg"] = pose["rotation_error_deg"]["p90"]
    row["pose_translation_mean_m"] = pose["translation_error_m"]["mean"]
    row["pose_translation_median_m"] = pose["translation_error_m"]["median"]
    row["pose_translation_p90_m"] = pose["translation_error_m"]["p90"]
    row["pose_overcorrection_pct"] = pose["overcorrection_rate_pct"]
    return row


#: 每个变体在 epochs.csv 里的字段（固定顺序；与 :func:`flatten_metrics` 一一对应）
VARIANT_COLUMNS = ("truncated_mean_px", "truncated_median_px", "truncated_p90_px",
                   "success_pct", "reject_pct", "out_of_frame_pct", "beyond_window_pct",
                   "hit2_pct", "hit5_pct", "hit10_pct",
                   "accepted_mean_px", "accepted_count", "reference_points")
POSE_COLUMNS = ("fit_ok_pct", "rotation_mean_deg", "rotation_median_deg", "rotation_p90_deg",
                "translation_mean_m", "translation_median_m", "translation_p90_m",
                "overcorrection_pct")
TRAIN_COLUMNS = ("epoch", "train_frames", "steps", "updates", "amp_skipped",
                 "points", "supervised_points",
                 "train_loss", "train_pixel_loss", "train_pixel_weighted",
                 "train_reject_loss", "train_reject_weighted", "train_coord_loss",
                 "train_reject_positive_rate",
                 "lr_first", "lr_last", "lr_min", "lr_max",
                 "best_epoch", "best_selection_px", "val_frames", "val_reference_points")
CONDITION_COLUMNS = ("fitted_mean_px", "fitted_hit5_pct", "fitted_reject_pct",
                     "pointwise_mean_px", "input_mean_px", "overcorrection_pct")
TIMING_COLUMNS = ("train_seconds", "val_seconds", "seconds_per_step", "peak_gpu_mb")


def epoch_columns():
    """``epochs.csv`` 的固定列名（顺序固定、无重复；smoke 核对唯一性）。"""
    columns = list(TRAIN_COLUMNS)
    for variant in evmod.VARIANTS:
        columns += [f"val_{variant}_{name}" for name in VARIANT_COLUMNS]
    columns += [f"val_pose_{name}" for name in POSE_COLUMNS]
    for condition in pathmod.VALIDATION_CONDITIONS:
        columns += [f"cond_{condition}_{name}" for name in CONDITION_COLUMNS]
    columns += list(TIMING_COLUMNS)
    return columns


def epoch_row(*, epoch, training, validation, best, timings):
    """一行 ``epochs.csv``：训练汇总 + 验证 overall + 7 条件分表（缺失条件留空）。"""
    from_eval = flatten_metrics(validation["overall"])
    conditions = validation["conditions"]
    row = {
        "epoch": int(epoch),
        "train_frames": int(training["frames"]), "steps": int(training["steps"]),
        "updates": int(training["updates"]), "amp_skipped": int(training["amp_skipped"]),
        "points": int(training["points"]),
        "supervised_points": int(training["supervised_points"]),
        "train_loss": training["loss"],
        "train_pixel_loss": training["pixel_loss"],
        "train_pixel_weighted": training["pixel_weighted"],
        "train_reject_loss": training["reject_loss"],
        "train_reject_weighted": training["reject_weighted"],
        "train_coord_loss": training["coord_loss"],
        "train_reject_positive_rate": training["reject_positive_rate"],
        "lr_first": training["lr_first"], "lr_last": training["lr_last"],
        "lr_min": training["lr_min"], "lr_max": training["lr_max"],
        "best_epoch": best["epoch"], "best_selection_px": best["selection_px"],
        "val_frames": int(validation.get("frames") or 0),
        "val_reference_points": from_eval["fitted_reference_points"],
    }
    for name, value in from_eval.items():
        row[f"val_{name}"] = value
    for condition in pathmod.VALIDATION_CONDITIONS:      # 缺失条件留空（子集调试时会出现）
        for name in CONDITION_COLUMNS:
            row.setdefault(f"cond_{condition}_{name}", None)
    for condition in pathmod.VALIDATION_CONDITIONS:
        block = conditions.get(condition)
        if block is None:
            continue
        flat = flatten_metrics(block)
        row[f"cond_{condition}_fitted_mean_px"] = flat["fitted_truncated_mean_px"]
        row[f"cond_{condition}_fitted_hit5_pct"] = flat["fitted_hit5_pct"]
        row[f"cond_{condition}_fitted_reject_pct"] = flat["fitted_reject_pct"]
        row[f"cond_{condition}_pointwise_mean_px"] = flat["pointwise_truncated_mean_px"]
        row[f"cond_{condition}_input_mean_px"] = flat["input_truncated_mean_px"]
        row[f"cond_{condition}_overcorrection_pct"] = flat["pose_overcorrection_pct"]
    row.update(timings)
    return row


def compact_conditions(payload):
    """7 条件分表的紧凑版（写进 trajectory.jsonl 的每轮验证行与 summary.json）。"""
    keys = ("fitted_truncated_mean_px", "fitted_truncated_median_px", "fitted_truncated_p90_px",
            "fitted_success_pct", "fitted_hit5_pct", "fitted_reject_pct",
            "fitted_out_of_frame_pct", "fitted_beyond_window_pct",
            "fitted_accepted_mean_px", "fitted_accepted_count",
            "pointwise_truncated_mean_px", "pointwise_reject_pct", "input_truncated_mean_px",
            "pose_fit_ok_pct", "pose_rotation_mean_deg", "pose_rotation_median_deg",
            "pose_rotation_p90_deg", "pose_translation_mean_m",
            "pose_translation_median_m", "pose_translation_p90_m", "pose_overcorrection_pct")
    result = {}
    for name, block in payload["conditions"].items():
        flat = flatten_metrics(block)
        result[name] = {key: flat[key] for key in keys}
        result[name]["frames"] = block.get("frames")
    return result


def validation_record(payload):
    """验证结果的可保存形式：overall + 7 条件分表 + 选模指标 + 正常误修率 + 分母说明。"""
    return {
        "selection_metric_px": selection_value(payload),
        "selection_metric": "fitted 变体全点截断平均可重投影误差（上限 64 px，拒绝/无输出/图外记 64）",
        "clean_false_correction_pct": clean_false_correction(payload),
        "overall": flatten_metrics(payload["overall"]),
        "conditions": compact_conditions(payload),
        "frames": int(payload.get("frames") or 0),
        "condition_frames": payload.get("condition_frames"),
        "seconds": payload.get("seconds"),
        "notes": payload.get("method_notes"),
    }


def write_config_py(path, payload):
    """把本次实际生效的配置写成可 import 的 ``config.py``（只读留档，不做配置继承）。"""
    Path(path).write_text('"""本次运行实际生效的配置（由 train.py 落盘，只读留档）。"""\n\n'
                          f"CONFIG = {json.dumps(payload, ensure_ascii=False, indent=1)}\n",
                          encoding="utf-8")


def write_epoch_row(path, row, columns):
    """追加一行 ``epochs.csv``；文件不存在/为空时先写表头。字段缺失直接报错（不静默留白）。"""
    path = Path(path)
    fresh = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if fresh:
            writer.writerow(list(columns))
        writer.writerow([row[name] for name in columns])


def jsonable(value):
    """tuple / numpy 标量 → JSON 可写的纯 Python 值（allow_nan=False 会拒绝 NaN）。"""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def atomic_torch_save(payload, path):
    """``.tmp`` + ``os.replace`` 原子写入，避免中断破坏已有权重。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def initialize_worker(worker_id):
    """worker 内单线程，避免与 DataLoader 主进程抢核。"""
    torch.set_num_threads(1)


# ---------------------------------------------------------------- 训练链路
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=sorted(METHOD_MODULES),
                        help="local=方法 A（局部像素目标）；coords=方法 B（相机坐标目标）")
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（data_root/train_info/val_info/hf_cache）")
    parser.add_argument("--config", default=str(pathmod.PROTOCOL_CONFIG), help="协议 JSON")
    parser.add_argument("--gpu", default="0", help="物理 GPU（CUDA_VISIBLE_DEVICES；单卡一进程）")
    parser.add_argument("--out", required=True,
                        help="输出目录（新运行拒绝覆盖已有目录；续训用 --resume 复用）")
    parser.add_argument("--resume", action="store_true", help="从本 run 的 model/model_resume.pth 续训")
    parser.add_argument("--limit", type=int, help="只取 N 帧（调试子集，必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    return parser.parse_args(argv)


def make_logger(path, append):
    logger = logging.getLogger("learned_matching")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(path, mode="a" if append else "w", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def freeze_audit(model, optimizer):
    """冻结审计：编码器全部 ``requires_grad=False`` 且不在优化器里；优化器只含可训练参数。"""
    groups = optimizer.param_groups
    optimizer_ids = {id(parameter) for group in groups for parameter in group["params"]}
    trainable = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    frozen = [(name, parameter) for name, parameter in model.named_parameters()
              if not parameter.requires_grad]
    leaked = [name for name, parameter in frozen if id(parameter) in optimizer_ids]
    encoder_trainable = [name for name, parameter in trainable if name.startswith("extractor.encoder.")]
    if leaked or encoder_trainable:
        raise RuntimeError(f"冻结审计失败：优化器含冻结参数 {leaked[:3]}，编码器可训练 {encoder_trainable[:3]}")
    if not frozen:
        raise RuntimeError("冻结审计失败：编码器没有被冻结（没有任何 requires_grad=False 的参数）")
    return {"trainable_parameters": int(sum(p.numel() for _, p in trainable)),
            "frozen_parameters": int(sum(p.numel() for _, p in frozen)),
            "trainable_tensors": len(trainable), "frozen_tensors": len(frozen),
            "encoder_frozen": True, "optimizer_only_trainable": True}


def main(argv=None):
    args = parse_args(argv)
    values_limit = pathmod.check_subset(args.limit, args.allow_subset)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol)
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    # DINOv2 只从 hf_cache 离线读取；缺缓存直接报错，不联网
    os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    status_path = output / "status.json"

    def write_status(state, **extra):
        write_json(status_path, {"status": state, "method": args.method,
                                 "subset_debug": bool(values_limit),
                                 "gpu": str(args.gpu), "updated_at": timestamp(),
                                 "command": " ".join(sys.argv), **extra})

    write_status("running", epoch=0, epochs=values["epochs"], limit=values_limit)
    try:
        run(protocol, values, paths, output, args, values_limit, write_status)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     ended_at=timestamp())
        raise
    write_status("completed", ended_at=timestamp())


def run(protocol, values, paths, output, args, limit, write_status):
    method = args.method
    module = METHOD_MODULES[method]
    logger = make_logger(output / "train.log", append=args.resume)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：本入口不提供 CPU 训练（CPU 结构检查请跑 smoke.py）")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} 未生效："
                         f"可见 {torch.cuda.device_count()} 张卡，本入口一进程只用一个")
    device = torch.device("cuda")
    values_json = jsonable(values)
    write_config_py(output / "config.py", {
        "protocol_config": protocol, "values": values_json, "subset_limit": limit,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file")},
        "selection_metric": "fitted 变体全点截断平均可重投影误差最小（上限 64 px，拒绝/无输出/图外记 64）",
        "pixel_space": "全部像素指标与阈值属于 378×672 网络输入像素",
        "scoring": protocol.get("scoring"),
    })

    # ---- 数据索引（nuScenes 官方 train/val；不混 SemanticKITTI）
    train_infos = datamod.load_frame_infos(paths, "train", limit)
    val_infos = datamod.load_frame_infos(paths, "val", limit)
    if not train_infos or not val_infos:
        raise SystemExit("训练或验证集为空")
    if limit is None:
        if len(val_infos) != pathmod.VALIDATION_FRAMES:
            raise SystemExit(f"验证集帧数 {len(val_infos)} 与协议登记的 "
                             f"{pathmod.VALIDATION_FRAMES} 不一致，拒绝按错误数据训练")
        if len(train_infos) != pathmod.TRAIN_FRAMES:
            logger.warning("训练集帧数 %d 与协议登记的 %d 不同（继续训练，已写进 summary）",
                           len(train_infos), pathmod.TRAIN_FRAMES)
    train_set = datamod.PairDataset(train_infos, paths, training=True, seed=values["seed"],
                                    augment=True)
    sampler = datamod.EpochSampler(len(train_set), values["seed"], 0)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=values["batch_size"], sampler=sampler,
        num_workers=values["workers"], collate_fn=datamod.collate,
        worker_init_fn=initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], drop_last=False)
    val_set = datamod.PairDataset(val_infos, paths, training=False,
                                  conditions=tuple(values["validation_conditions"]))
    logger.info("数据：train=%d 帧（%d 步/轮，batch %d，%d workers），val=%d 帧（固定每帧一台相机、"
                "7 条件按帧号分配）；子集=%s", len(train_infos), len(train_loader),
                values["batch_size"], values["workers"], len(val_infos), limit)

    # ---- 模型（冻结 DINOv2-L/14 + 新层）与冻结审计
    seed_everything(values["seed"])
    model = module.build(hidden=values["hidden"]).to(device)
    model.extractor.amp = bool(values["amp"])
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=values["max_lr"],
                                 weight_decay=values["weight_decay"])
    audit = freeze_audit(model, optimizer)
    describe = module.describe(model)
    logger.info("模型：%s；可训练参数=%d；冻结参数=%d；AMP(encoder bf16)=%s；首步 LR=%g",
                describe["treatment"], audit["trainable_parameters"],
                audit["frozen_parameters"], bool(values["amp"]), values["max_lr"])

    best_path = output / "model" / "model_best.pth"
    resume_path = output / "model" / "model_resume.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    # 恢复/续训身份：方法 + 协议 JSON + 生效值 + 子集 + 帧数（协议变了不许续训）
    lab = {"method": method, "protocol": protocol, "values": values_json,
           "subset_limit": limit, "train_frames": len(train_infos), "val_frames": len(val_infos)}

    def save_best(epoch, metric, payload):
        record = validation_record(payload)
        atomic_torch_save({
            "state_dict": model.trainable_state_dict(), "epoch": int(epoch),
            "selection_metric_px": float(metric), "method": method,
            "protocol_id": protocol["id"], "lab": lab,
            "validation": {"overall": record["overall"],
                           "conditions": record["conditions"],
                           "clean_false_correction_pct": record["clean_false_correction_pct"],
                           "selection_metric_px": record["selection_metric_px"]},
        }, best_path)
        return record

    def save_resume(epoch, updates, attempts, best):
        atomic_torch_save({"epoch": int(epoch), "updates": int(updates),
                           "attempts": int(attempts), "best": best,
                           "trainable": model.trainable_state_dict(),
                           "optimizer": optimizer.state_dict(), "lab": lab}, resume_path)

    def load_best_epoch():
        if not best_path.is_file():
            return None
        state = torch.load(best_path, map_location="cpu", weights_only=False)
        return state.get("epoch")

    # ---- 续训
    start_epoch, updates, attempts = 0, 0, 0
    best = {"epoch": None, "selection_px": None, "clean_false_correction_pct": None}
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到恢复权重：{resume_path}")
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state.get("lab") != lab:
            raise SystemExit("恢复权重与当前方法/协议/子集/帧数不一致，拒绝续训")
        model.load_trainable_state(state["trainable"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        updates = int(state.get("updates", 0))
        attempts = int(state.get("attempts", updates))
        best.update(state.get("best") or {})
        if best.get("epoch") is not None and load_best_epoch() != best["epoch"]:
            raise SystemExit(f"model_best.pth 与恢复权重记录的最佳轮不一致（记录 {best['epoch']}，"
                             f"磁盘 {load_best_epoch()}）；保留恢复权重，不续训")
        logger.info("续训：从 epoch=%d 之后继续（已完成 %d 次更新）；最佳 epoch=%s（%s px）",
                    start_epoch, updates, best["epoch"], best["selection_px"])
    if start_epoch >= values["epochs"]:
        raise SystemExit(f"恢复权重已到末轮（epoch={start_epoch}），协议 {values['epochs']} 轮已结束")

    columns = epoch_columns()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    resumed_from = start_epoch if args.resume else None
    peak_seen = 0
    finished_epoch = start_epoch - 1
    started = time.perf_counter()

    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            lr = cosine_lr(epoch, values["epochs"], values["max_lr"], values["final_lr"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            sampler.set_epoch(epoch)
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            train = {"frames": 0, "steps": 0, "updates": 0, "amp_skipped": 0,
                     "points": 0, "supervised_points": 0,
                     "loss": 0.0, "pixel": 0.0, "pixel_weighted": 0.0,
                     "reject": 0.0, "reject_weighted": 0.0, "coord": 0.0,
                     "reject_positive": 0.0, "reject_positive_count": 0}
            for batch_index, batch in enumerate(train_loader):
                batch_started = time.perf_counter()
                inputs = {key: (value.to(device, non_blocking=True)
                                if isinstance(value, torch.Tensor) else value)
                          for key, value in batch["inputs"].items()}
                targets = {key: value.to(device, non_blocking=True)
                           for key, value in batch["targets"].items()}
                count = batch["count"]
                train["steps"] += 1
                train["frames"] += int(len(count))
                train["points"] += int(count.sum())
                optimizer.zero_grad(set_to_none=True)
                outputs = model(inputs)                 # 只传 inputs；targets 不进网络
                stats = module.loss(outputs, targets, count)
                loss = stats["total"]
                attempts += 1
                train["supervised_points"] += int(stats["supervised"])
                if not bool(torch.isfinite(loss.detach())):
                    train["amp_skipped"] += 1
                    logger.warning("epoch=%d batch=%d loss 非有限（%s），跳过该批",
                                   epoch + 1, batch_index + 1, float(loss.detach()))
                    if train["amp_skipped"] > MAX_SKIPPED_PER_EPOCH:
                        raise RuntimeError("单轮因 loss 非有限跳过的批次超过上限，停止训练")
                    continue
                loss.backward()
                grads = [parameter.grad for parameter in parameters
                         if parameter.grad is not None]
                if not grads or not all(bool(torch.isfinite(grad).all()) for grad in grads):
                    train["amp_skipped"] += 1
                    optimizer.zero_grad(set_to_none=True)
                    logger.warning("epoch=%d batch=%d 梯度缺失/非有限，跳过该批",
                                   epoch + 1, batch_index + 1)
                    if train["amp_skipped"] > MAX_SKIPPED_PER_EPOCH:
                        raise RuntimeError("单轮因梯度异常跳过的批次超过上限，停止训练")
                    continue
                grad_norm = float(torch.sqrt(sum(float(grad.detach().float().pow(2).sum())
                                                 for grad in grads)))
                snapshot = (None if verified else
                            {name: parameter.detach().clone()
                             for name, parameter in model.named_parameters()
                             if parameter.requires_grad})
                optimizer.step()
                updates += 1
                train["updates"] += 1
                value = float(loss.detach())
                train["loss"] += value
                if method == "local":
                    train["pixel"] += float(stats["pixel"])
                    train["pixel_weighted"] += float(stats["pixel"]) * 1.0
                    train["reject"] += float(stats["reject"])
                    train["reject_weighted"] += float(stats["reject"]) * pathmod.REJECT_BCE_WEIGHT
                    if stats["reject_positive_rate"] is not None:
                        train["reject_positive"] += float(stats["reject_positive_rate"])
                        train["reject_positive_count"] += 1
                else:
                    train["coord"] += float(stats["coord"])
                if not verified:                          # 首步：参数确实被更新
                    changed = [name for name, parameter in model.named_parameters()
                               if parameter.requires_grad
                               and not torch.equal(parameter.detach(), snapshot[name])]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有改变任何可训练参数")
                    write_json(output / "first_step.json", {
                        "status": "passed", "epoch": epoch + 1, "batch": batch_index + 1,
                        "loss": value, "lr": lr, "grad_norm": grad_norm,
                        "points": int(count.sum()), "supervised": int(stats["supervised"]),
                        "changed_parameters": changed[:8],
                        "changed_parameter_count": len(changed),
                        "trainable_parameter_count": len(parameters)})
                    verified = True
                    save_resume(epoch, updates, attempts, best)
                    logger.info("首步验证通过：loss=%g lr=%g grad_norm=%g 改变参数=%d/%d",
                                value, lr, grad_norm, len(changed), len(parameters))
                if train["steps"] % TRAJECTORY_EVERY == 0:
                    trajectory.write(json.dumps({
                        "type": "step", "epoch": epoch + 1,
                        "step": batch_index + 1, "steps": train["steps"],
                        "global_step": updates, "updates": updates, "lr": lr,
                        "loss": value, "pixel": stats["pixel"], "reject": stats["reject"],
                        "coord": stats["coord"],
                        "pixel_weighted": (None if stats["pixel"] is None
                                           else float(stats["pixel"]) * 1.0),
                        "reject_weighted": (None if stats["reject"] is None
                                            else float(stats["reject"]) * pathmod.REJECT_BCE_WEIGHT),
                        "grad_norm": grad_norm,
                        "points": int(count.sum()),
                        "supervised": int(stats["supervised"]),
                        "batch_seconds": time.perf_counter() - batch_started,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d step %d/%d updates=%d loss=%.6f lr=%.6g "
                                "grad_norm=%.3f", epoch + 1, values["epochs"],
                                batch_index + 1, len(train_loader), updates, value, lr,
                                grad_norm)
            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            if train["updates"] == 0:
                raise RuntimeError(f"epoch {epoch + 1} 没有任何有效更新，停止训练")

            # ---- 每轮 7 条件验证（固定验证帧；选模只看 fitted 全点截断均值）
            torch.cuda.reset_peak_memory_stats()
            validation = evmod.evaluate_by_condition(
                model, val_set, method, device, batch_size=values["batch_size"],
                workers=values["workers"], detail=False)
            val_seconds = float(validation["seconds"])
            val_peak = torch.cuda.max_memory_allocated()
            peak_seen = max(peak_seen, train_peak, val_peak)
            metric = selection_value(validation)
            if metric is None:
                raise RuntimeError("验证集没有任何可评测参考点，无法选模（检查数据与投影）")
            clean_rate = clean_false_correction(validation)
            previous = best["selection_px"]
            if is_better(metric, previous):
                best.update(epoch=epoch + 1, selection_px=float(metric),
                            clean_false_correction_pct=clean_rate)
                save_best(epoch + 1, metric, validation)
                logger.info("新最佳权重：epoch=%d 截断均值=%.4f px 正常误修率=%s -> %s",
                            epoch + 1, metric, clean_rate, best_path)
            record = validation_record(validation)
            trajectory.write(json.dumps({
                "type": "epoch", "epoch": epoch + 1,
                "selection_metric_px": metric,
                "best_epoch": best["epoch"], "best_selection_px": best["selection_px"],
                "clean_false_correction_pct": clean_rate,
                "val_seconds": val_seconds, "train_seconds": train_seconds,
                "validation": record}, ensure_ascii=False) + "\n")
            training_row = {
                "frames": train["frames"], "steps": train["steps"],
                "updates": train["updates"], "amp_skipped": train["amp_skipped"],
                "points": train["points"], "supervised_points": train["supervised_points"],
                "loss": train["loss"] / train["updates"],
                "pixel_loss": (train["pixel"] / train["updates"] if method == "local" else None),
                "pixel_weighted": (train["pixel_weighted"] / train["updates"]
                                   if method == "local" else None),
                "reject_loss": (train["reject"] / train["updates"] if method == "local" else None),
                "reject_weighted": (train["reject_weighted"] / train["updates"]
                                    if method == "local" else None),
                "coord_loss": (train["coord"] / train["updates"] if method == "coords" else None),
                "reject_positive_rate": (train["reject_positive"]
                                         / train["reject_positive_count"]
                                         if train["reject_positive_count"] else None),
                "lr_first": lr, "lr_last": lr, "lr_min": lr, "lr_max": lr,
            }
            timings = {"train_seconds": train_seconds, "val_seconds": val_seconds,
                       "seconds_per_step": train_seconds / max(train["steps"], 1),
                       "peak_gpu_mb": peak_seen / (1024.0 * 1024.0)}
            row = epoch_row(epoch=epoch + 1, training=training_row, validation=validation,
                            best=best, timings=timings)
            write_epoch_row(epochs_csv, row, columns)
            save_resume(epoch + 1, updates, attempts, best)
            finished_epoch = epoch + 1
            write_status("running", epoch=epoch + 1, epochs=values["epochs"],
                         best_epoch=best["epoch"], best_selection_px=best["selection_px"])
            logger.info("epoch %d/%d 完成：lr=%.6g loss=%.6f train=%.1fs val=%.1fs "
                        "fitted 截断均值=%.4f px 正常误修率=%s best_epoch=%s (%.4f px)",
                        epoch + 1, values["epochs"], lr, training_row["loss"],
                        train_seconds, val_seconds, metric, clean_rate, best["epoch"],
                        best["selection_px"])

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新，不能标记完成")
    if best["epoch"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也不删除恢复权重）")
    on_disk_epoch = load_best_epoch()
    if on_disk_epoch != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk_epoch}；"
                           "保留恢复权重，不标记完成")
    # 末轮验证结果（用最后一轮保存过的最佳/末轮分表；这里直接取末轮 trajectory 记录太重，
    # 因此从最后一轮已写入的验证结果重建）
    last_validation = validation_record(validation)
    best_state = torch.load(best_path, map_location="cpu", weights_only=False)
    summary = {
        "schema": "learned_matching_train_v1", "status": "completed",
        "run_id": protocol["id"], "method": method, "treatment": module.TREATMENT,
        "is_paper_reproduction": bool(protocol.get("scope", {}).get("is_paper_reproduction", False)),
        "research_question": "同一数据/特征/末端求解器下，局部像素目标（A）与相机坐标目标（B）"
                             "哪个给出更低的最终像素误差与姿态误差",
        "metric_scope": "全部像素指标与阈值属于 378×672 网络输入像素；分母是原始参考点集合"
                        "（名义标定下图内且正深度的抽样点）",
        "protocol": protocol, "values": values_json,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file",
                                                  "val_info_source")},
        "frames": {"train": len(train_infos), "val": len(val_infos)},
        "subset_debug": ({"limit": limit, "note": "子集只用于调试，不得当作协议成绩"}
                         if limit else None),
        "steps_per_epoch": len(train_loader), "total_steps": values["epochs"] * len(train_loader),
        "epochs": values["epochs"], "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
        "early_stop": "禁止（40 轮是完整周期；第 2/6/10/20/40 轮只是观察点）",
        "selection_rule": "fitted 变体全点截断平均可重投影误差最小（上限 64 px，拒绝/无输出/图外记 64）；"
                          "同分保留较早轮；同时列正常条件误修率",
        "model": describe, "freeze_audit": audit,
        "optimizer": {"name": values["optimizer"], "max_lr": values["max_lr"],
                      "weight_decay": values["weight_decay"],
                      "scheduler": values["scheduler"], "final_lr": values["final_lr"],
                      "lr_formula": "final + 0.5*(max-final)*(1+cos(pi*index/(epochs-1)))，index 0 基",
                      "grad_clip": protocol["protocol"].get("grad_clip")},
        "amp": {"enabled": bool(values["amp"]), "dtype": "bfloat16",
                "scope": "仅冻结编码器前向；像素/坐标回归头保持 fp32；无 GradScaler"},
        "seed": values["seed"],
        "seed_note": protocol["protocol"].get("seed_source"),
        "resume_from_epoch": resumed_from,
        "attempts": attempts, "updates": updates,
        "amp_skipped": attempts - updates,
        "best_epoch": best["epoch"], "best_selection_px": best["selection_px"],
        "best_clean_false_correction_pct": best["clean_false_correction_pct"],
        "best_validation": {"overall": best_state["validation"]["overall"],
                            "conditions": best_state["validation"]["conditions"]},
        "last_epoch": finished_epoch,
        "last_validation": {"overall": last_validation["overall"],
                            "conditions": last_validation["conditions"]},
        "best_checkpoint": str(best_path),
        "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
        "overcorrection_rule": {
            "rotation_deg_gt": pathmod.CLEAN_FALSE_CORRECTION_DEG,
            "translation_m_gt": pathmod.CLEAN_FALSE_CORRECTION_M,
            "note": "正常（clean）条件下称「误修率」；其它条件只是帧级偏差超过阈值的比例"},
        "scoring_notes": {
            "denominator": "原始参考点集合（名义标定下图内且正深度的抽样点），修正前后同一批点；"
                           "修正把点推出画面不从分母删除",
            "clip_px": pathmod.CLIP_PX,
            "rejected_or_out_of_frame": "记 64 px，命中记失败",
            "accepted_only": "另报接受样本未截断统计（accepted_mean_px），不替代全点计分",
            "no_paired_subset_claim": "不在两方法都接受的点上宣称总体改进",
            "rejection": "方法 B 无拒绝头 → 拒绝率 null（不是 0%）；input 变体不拒绝，0% 是定义",
            "variants": "input=失准投影不修正；pointwise=网络逐点输出；fitted=共享 Kabsch 求解器"
                        "拟合共同姿态后作用到全帧点再投影",
        },
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_mb": peak_seen / (1024.0 * 1024.0), "peak_gpu_bytes": int(peak_seen),
        "torch": torch.__version__, "gpu": str(args.gpu),
        "provenance": {"git": git_state(pathmod.REPO_ROOT), "timestamp": timestamp()},
        "command": " ".join(sys.argv),
        "unverified": [
            "真实 nuScenes 帧上的数值（本机只做纯 CPU smoke，未训练）",
            "DINOv2-L/14 特征与 HF 离线加载（本机没有 timm/HF 缓存）",
            "AMP(bf16 编码器) 在 H100 上的实际吞吐与数值",
            "info 索引的相机字段名（sensor2lidar_rotation/sensor2lidar_translation/"
            "camera_intrinsics/data_path/lidar_path）按仓库其它包与 README 口径编写，未在本包实测",
            "val_info 是否就是 6,019 帧官方 val 索引（运行时会按登记值核对）",
        ],
    }
    write_json(output / "summary.json", summary)
    if resume_path.is_file():          # 正常完成：最佳权重与记录已落盘，删恢复权重（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：updates=%d best_epoch=%s 截断均值=%.4f px 正常误修率=%s",
                updates, best["epoch"], best["selection_px"],
                best["clean_false_correction_pct"])


if __name__ == "__main__":
    main()
