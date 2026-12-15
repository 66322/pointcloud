"""§4.4「语义与深度几何」训练入口 —— ``aux_head`` / ``depth_head`` 两组的完整 50 轮训练。

**这条线训练和推理都只读单张 CAM_FRONT RGB**：点云只在两处出现——(1) 离线把本帧标注点投影成
稀疏语义目标（底座 ``labels.py``）与**稀疏深度目标**（本文件 :func:`depth_targets`）；(2) 在投影到的
标注像素上评测（稀疏 mIoU，不是密集图像 mIoU，也不是点云全场 mIoU）。真值深度**只进训练期损失**，
推理路径上不存在深度张量（见 ``model.py`` 的 ``drop_aux_branch`` / ``assert_no_depth_input``）。

三组（``main`` 复用 ``experiments/image/_rgb_base``，本入口只训练后两组）::

    main        冻结 DINOv2-L/14 → 1024→128 → GELU → 16 类（底座原样，不训练、不重评）
    aux_head    同一共享干 + 128→16 辅助分类分支，loss = 主 CE + 1.0 × 辅助 CE
    depth_head  同一共享干 + 128→16 分支，只监督第 0 通道，
                loss = 主 CE + 0.1 × Smooth L1(log 深度)，只在有效深度点

协议与底座完全相同（``docs/EXPERIMENT_PROPOSALS.md`` §4.1，由 ``paths.verify_protocol`` 逐项核对）：
50 轮全 train、每轮全 val、单卡全局 12、seed 24549500、AdamW 0.001/wd 0.01、前 5% 步线性预热再余弦
到 1e-5、AMP（冻结编码器 bf16，头 fp32）、亮度/对比度 0.4、饱和度 0.2、色调 0.1、水平翻转 0.5、
按验证集投影有效位置的稀疏 mIoU 选模。三组共用同一评测点、同一增强随机流、同一步数。

**深度目标口径。** 保留像素完全由底座 ``labels.frame_targets`` 决定（同像素最近正深度、深度并列且
类别冲突则忽略、无标签/越界忽略）；本文件在同一**候选集**（可见 + 有效 + 正深度 + 有标签）上逐像素
取最小光轴深度 z，命中的正是底座保留下来那个最近点的深度，再取 ``log(z)``。深度因此与语义标签
同点集、同增强（翻转只改横坐标、不改深度）、同分母；不存在 NaN/Inf 目标。

用法（服务器，单卡；一次只跑一组）::

    python experiments/image/rgb_depth_aux/train.py --paths configs/paths.local.json \\
        --config experiments/image/rgb_depth_aux/configs/rgb_depth_aux_50ep.json \\
        --variant depth_head --gpu 0 --out runs/image_rgb_depth_aux/depth_head
    # 续训：同一 --out 加 --resume（协议、变体与冻结编码器指纹必须一致）
    # 调试子集：--limit 200 --allow-subset（结果不得当协议成绩）

产物与底座同构：``epochs.csv``（每轮一行，另加本包辅助项列）、``trajectory.jsonl``（每 20 步）、
``scene_confusion.npz``、``summary.json``、``status.json``、``config.py``、``first_step.json``、
``train.log``、``model/model_best.pth``、``model/model_resume.pth``（训练期覆盖式，正常结束后删除）。
"""
import argparse
import importlib.util
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_rgb_base"
# 本包与底座同名（model/train/evaluate/smoke）：本包目录不进 sys.path，底座目录排在最前，
# 裸 ``import model`` 一定取到底座；本包 model.py 由 :func:`load_own` 按文件名加载。
for _entry in (str(HERE), str(HERE) + os.sep):
    while _entry in sys.path:
        sys.path.remove(_entry)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import checkpoint                                            # noqa: E402  底座：只存可训练头 + 身份核对
import labels as labmod                                      # noqa: E402  底座：稀疏标签规则
import paths as pathmod                                      # noqa: E402  底座：协议常量
import pipeline                                              # noqa: E402  底座：图像/增强/批处理/CE
import record                                                # noqa: E402  底座：混淆矩阵与每轮记录
import setup                                                 # noqa: E402  底座：优化器/调度/AMP/冻结审计
from pointcloud_lab.common import load_infos, select_infos    # noqa: E402
from pointcloud_lab.proposal_data import camera_geometry      # noqa: E402


def load_own(name):
    """按文件名加载本包自己的模块（本包目录不在 sys.path，避免与底座的同名文件冲突）。"""
    module_name = f"rgb_depth_aux_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


modelmod = load_own("model")
TRAJECTORY_EVERY = 20
EXTRA_COLUMNS = ["variant", "train_loss_ce", "aux_loss_raw", "aux_loss_weighted",
                 "depth_loss_raw", "depth_loss_weighted", "depth_valid_points",
                 "depth_coverage_pct", "depth_abs_log_err", "depth_rel_err_pct",
                 "aux_branch_parameters", "depth_head_parameters", "inference_depth_input"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（data_root/train_info/val_info/hf_cache）")
    parser.add_argument("--config", default=str(modelmod.CONFIG), help="本实验协议 JSON")
    parser.add_argument("--variant", required=True, choices=modelmod.VARIANTS + ("main",),
                        help="aux_head（等容量辅助分类头）/ depth_head（训练期稀疏深度头）；"
                             "main 复用底座结果，本入口不训练")
    parser.add_argument("--out", required=True, help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0", help="物理 GPU（单卡一进程）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    parser.add_argument("--limit", type=int, help="只取前 N 帧（调试子集，必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    return parser.parse_args()


# ---------------------------------------------------------------- 深度目标（训练期辅助，推理不生成）
def depth_targets(xyz, raw_labels, camera, native_hw, input_hw, *,
                  tie_tolerance_m=pathmod.DEPTH_TIE_TOLERANCE_M):
    """一帧的稀疏语义目标（底座规则）+ 每个保留像素上的光轴深度。

    保留像素集合、类别与坐标**完全**由 ``labels.frame_targets`` 决定（不重写冲突规则）。深度取同一
    候选集（可见、有限、z>0、有标签、落在输入栅格内）上逐像素最小的 z——按构造正是底座保留的那个
    最近正深度点。翻转只改横坐标，因此 ``depth`` 与 ``uv`` 行对齐、不需要重算。
    """
    target = labmod.frame_targets(xyz, raw_labels, camera, native_hw, input_hw,
                                 tie_tolerance_m=tie_tolerance_m)
    uv = target["uv"]
    if not len(uv):
        target["depth"] = np.empty(0, dtype=np.float32)
        return target
    xyz = np.asarray(xyz, dtype=np.float64)
    labels = labmod.learning_labels(raw_labels)
    geometry = camera_geometry(xyz, {pathmod.CAMERA: camera},
                               (int(native_hw[0]), int(native_hw[1])), "clean")
    native_uv = np.asarray(geometry["image_coord"][:, 0], dtype=np.float64)
    z_all = np.asarray(geometry["lab_depth"][:, 0], dtype=np.float64)
    visible = np.asarray(geometry["image_mask"][:, 0], dtype=bool)
    candidates = visible & np.isfinite(z_all) & (z_all > 0) & (labels >= 0)
    canonical = labmod.canonical_uv(native_uv[candidates], native_hw, input_hw)
    flat, _, _, inside = labmod.pixel_index(canonical, input_hw)
    flat, z = flat[inside], z_all[candidates][inside]
    if not len(flat):                       # 保留像素非空，候选集不可能为空；防御性报错
        raise ValueError("深度候选集为空，但语义目标非空（标签生成口径不一致）")
    order = np.lexsort((z, flat))                               # 同像素最近正深度优先
    flat, z = flat[order], z[order]
    starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
    lookup_flat, lookup_depth = flat[starts], z[starts]
    kept_flat, _, _, _ = labmod.pixel_index(uv, input_hw)
    position = np.searchsorted(lookup_flat, kept_flat)
    inside_lookup = position < len(lookup_flat)
    hit = inside_lookup & (lookup_flat[np.clip(position, 0, len(lookup_flat) - 1)] == kept_flat)
    if not hit.all():
        raise ValueError(f"{int((~hit).sum())} 个保留像素没有取到深度（与 frame_targets 口径不一致）")
    depth = lookup_depth[position].astype(np.float32)
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("深度目标出现非正/非有限值（应被候选集排除）")
    target["depth"] = depth
    return target


class DepthFrameDataset(pipeline.FrameDataset):
    """与底座同一份数据契约，多一个与 ``uv`` 行对齐的 ``depth``（只在训练期产生）。

    除了多算深度目标，读图/增强/翻转的顺序与 ``(seed, epoch, index)`` 随机流和底座逐句一致。
    本类定义在入口脚本里（``__main__``）：训练用 ``spawn`` 上下文，Python 会把主脚本按路径重新
    导入子进程，因此这类与 :func:`collate_depth` 能被 DataLoader worker 正确反序列化。
    """

    def __getitem__(self, index):
        info = self.infos[index]
        cameras = info.get("cams") or {}
        if pathmod.CAMERA not in cameras:
            raise ValueError(f"第 {index} 帧没有相机 {pathmod.CAMERA}（现有 {tuple(cameras)}）")
        camera = cameras[pathmod.CAMERA]
        image, native_hw = pipeline.read_front_image(self.paths["data_root"], camera,
                                                     self.input_hw)
        xyz, raw_labels = labmod.read_frame_points(self.paths, info)
        target = depth_targets(xyz, raw_labels, camera, native_hw, self.input_hw,
                              tie_tolerance_m=self.tie_tolerance_m)
        uv, cls, depth = target["uv"], target["cls"], target["depth"]
        if self.training:
            epoch = self.epoch_value.value if self.epoch_value is not None else 0
            rng = np.random.default_rng(pipeline.sample_seed(self.seed, epoch, index))
            image = pipeline.apply_jitter(image,
                                          pipeline.jitter_factors(self.augmentation, rng))
            uv = labmod.augment_uv(uv, bool(rng.random() < self.augmentation["flip"]),
                                   self.input_hw)
        return {"image": pipeline.normalize_image(image), "uv": torch.from_numpy(uv),
                "cls": torch.from_numpy(cls), "depth": torch.from_numpy(depth),
                "index": index, "name": str(info.get("lidar_token")),
                "native_hw": native_hw, "stats": target["stats"]}


def collate_depth(samples):
    """底座的变长补零成批 + 一个与 ``uv`` 同形状的 ``depth``；补零位写 0（0 米不是有效深度）。"""
    packed = pipeline.collate(samples)
    depth = torch.zeros(packed["cls"].shape, dtype=torch.float32)
    for row, sample in enumerate(samples):
        count = int(len(sample["depth"]))
        if count:
            depth[row, :count] = sample["depth"]
    packed["depth"] = depth
    return packed


# ---------------------------------------------------------------- 每轮记录（底座列 + 本包辅助列）
def columns():
    return record.epoch_columns() + EXTRA_COLUMNS


def epoch_row(*, variant, epoch, training, extras, lr, validation, best, timings):
    """底座行 + 辅助项列（CE 与辅助项的未加权/加权值、有效深度点、深度误差、分支参数量）。"""
    row = record.epoch_row(epoch=epoch, training=training, lr=lr, validation=validation,
                           best=best, timings=timings)
    row.update({**extras, "variant": variant})
    return row


def make_logger(path, append):
    logger = logging.getLogger("rgb_depth_aux")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(path, mode="a" if append else "w", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def choose(infos, limit):
    """整段训练/评测用原始顺序；调试子集用 ``select_infos`` 的确定性抽样。"""
    return select_infos(infos, limit=limit) if limit else infos


def main():
    args = parse_args()
    if args.variant not in modelmod.VARIANTS:                # main 是底座原样，复用其 50 轮结果
        raise SystemExit(f"--variant main 不训练：main 组复用 experiments/image/_rgb_base 的 "
                         "50 轮结果（runs/image_rgb_base），本入口只训练 "
                         f"{' / '.join(modelmod.VARIANTS)}")
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    config = modelmod.load_config(args.config)
    values = modelmod.verify_config(config)
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    status_path = output / "status.json"

    def write_status(state, **extra):
        record.write_json(status_path, {"status": state, "variant": args.variant,
                                        "treatment": modelmod.treatment(args.variant),
                                        "subset_debug": bool(limit), **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], limit=limit,
                 command=" ".join(sys.argv), started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        run(config, values, paths, output, args, limit)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        raise
    write_status("completed", ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def run(config, values, paths, output, args, limit):
    variant = args.variant
    logger = make_logger(output / "train.log", append=args.resume)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：本入口不提供 CPU 训练（CPU 结构检查请跑 smoke.py）")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} 未生效："
                         f"可见 {torch.cuda.device_count()} 张卡，本入口一进程只用一个")
    device = torch.device("cuda")
    record.write_config_py(output / "config.py", {
        "protocol_config": config, "values": values, "variant": variant,
        "subset_limit": limit,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file")},
        "metric_scope": pathmod.METRIC_SCOPE, "forbidden_controls": pathmod.FORBIDDEN_CONTROLS})

    # ---- 数据索引（官方 train/val 划分）
    train_infos = choose(load_infos(paths["train_info"]), limit)
    val_infos = choose(load_infos(paths["val_info"]), limit)
    if not train_infos or not val_infos:
        raise SystemExit("训练或验证集为空")
    if len(val_infos) != values["validation_frames"] and not limit:
        raise SystemExit(f"验证集帧数 {len(val_infos)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    if len(train_infos) != values["train_frames"] and not limit:
        logger.warning("训练集帧数 %d 与协议登记的 %d 不同（继续训练，已写进 summary）",
                       len(train_infos), values["train_frames"])
    scene_list, scene_source = record.scene_ids(val_infos, pathmod.scene_samples_path(paths))
    if scene_list is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("验证集场景：%d 帧 / %d 个场景（%s）", len(scene_list),
                    len(set(scene_list)), scene_source)

    # ---- 数据加载：训练集带深度目标（同一随机流），验证集不生成深度（推理路径无深度）
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    train_set = DepthFrameDataset(train_infos, paths, values, training=True,
                                  epoch_value=epoch_value)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=values["batch_size"],
        sampler=pipeline.EpochSampler(train_set, epoch_value, values["seed"]),
        num_workers=values["workers"], collate_fn=collate_depth,
        worker_init_fn=pipeline.initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], multiprocessing_context=context,
        drop_last=False)
    val_set = pipeline.FrameDataset(val_infos, paths, values, training=False)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=values["batch_size"], shuffle=False,
        num_workers=values["workers"], collate_fn=pipeline.collate,
        worker_init_fn=pipeline.initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], multiprocessing_context=context,
        drop_last=False)
    total_steps = values["epochs"] * len(train_loader)
    warmup_steps = max(1, int(round(total_steps * values["warmup_ratio"])))
    logger.info("数据：train=%d 帧（%d 步/轮，batch %d）val=%d 帧；50 轮总步数=%d 预热=%d",
                len(train_infos), len(train_loader), values["batch_size"], len(val_infos),
                total_steps, warmup_steps)

    # ---- 模型（底座主头 + 训练期辅助/深度分支）与冻结审计
    with pipeline.isolated_seed(values["seed"]):
        model = modelmod.build(variant, hidden=values["hidden"], classes=values["classes"])
    model.to(device)
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)
    logger.info("模型就绪：%s", json.dumps(audit, ensure_ascii=False))
    optimizer = setup.build_optimizer(model, values)
    scheduler = setup.build_scheduler(optimizer, total_steps, values)
    audit = setup.audit_frozen(model, optimizer, warmup_steps=warmup_steps)
    describe = model.describe()
    logger.info("训练期分支：%s；可训练参数=%d（辅助分支 %d）；冻结参数=%d；首步 LR=%g",
                describe["branch"], audit["trainable_parameters"],
                describe["branch_parameters"], describe["frozen_parameters"],
                optimizer.param_groups[0]["lr"])

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    # 恢复/评测的身份：协议本身 + 变体（三组权重不能互相串用；底座 checkpoint 只认这份字典）
    lab_protocol = {"config": config, "values": values, "subset_limit": limit,
                    "variant": variant}

    # ---- 验证（投影有效像素上的稀疏 mIoU；只有主 CE，深度项不进验证 loss）
    def validate():
        model.eval()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        matrix = record.new_matrix()
        scenes = {}
        stats = {"frames": 0, "images": 0, "valid_pixels": 0, "empty_images": 0}
        labels_stats = pipeline.merge_stats([])
        loss_sum, loss_images = 0.0, 0
        with torch.no_grad():
            for packed in val_loader:
                image = packed["image"].to(device, non_blocking=True)
                uv = packed["uv"].to(device, non_blocking=True)
                cls = packed["cls"].to(device, non_blocking=True)
                mask = packed["mask"].to(device, non_blocking=True)
                with setup.autocast(device="cuda"):
                    features = model.features(image)
                logits = model.logits_from_features(features, uv)
                per_pixel = pipeline.pixel_ce(logits, cls)
                per_image, has = pipeline.per_image_ce(per_pixel, mask)
                if bool(has.any()):
                    loss_sum += float(per_image[has].sum())
                    loss_images += int(has.sum())
                predicted = logits.argmax(-1).cpu().numpy()
                target = cls.cpu().numpy()
                keep = mask.cpu().numpy()
                indices = packed["index"].numpy()
                stats["frames"] += len(indices)
                stats["images"] += len(indices)
                stats["valid_pixels"] += int(keep.sum())
                stats["empty_images"] += int((~has.cpu().numpy()).sum())
                labmod.add_stats(labels_stats, pipeline.merge_stats(packed["stats"]))
                for row, index in enumerate(indices):
                    rows = keep[row]
                    if not rows.any():
                        continue
                    record.accumulate(matrix, predicted[row][rows], target[row][rows])
                    scene = scene_list[int(index)] if scene_list else "<scene-id-missing>"
                    entry = scenes.setdefault(scene, [record.new_matrix(), 0])
                    record.accumulate(entry[0], predicted[row][rows], target[row][rows])
                    entry[1] += 1
        peak = torch.cuda.max_memory_allocated()
        metrics = record.scores(matrix)
        metrics.update(
            images=stats["images"], frames=stats["frames"],
            valid_pixels=stats["valid_pixels"], empty_images=stats["empty_images"],
            loss=(loss_sum / loss_images) if loss_images else None,
            matrix=matrix, scenes={key: value[0] for key, value in scenes.items()},
            scene_frames={key: value[1] for key, value in scenes.items()},
            coverage=record.coverage(labels_stats, stats["frames"]))
        model.train()
        return metrics, time.perf_counter() - started, peak

    # ---- 续训
    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    best = {"epoch": None, "validation": None}
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored = (
            checkpoint.restore_training_checkpoint(resume_path, model, optimizer, scheduler,
                                                   protocol=lab_protocol))
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates, key=lambda item: (
                item["validation"]["sparse_miou_pct"], -item["epoch"])))
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d best=%s(%s)",
                    start_epoch, next_batch, attempts, updates, best["epoch"],
                    None if not best["validation"] else best["validation"]["sparse_miou_pct"])
    row_columns = columns()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    peak_seen = 0

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(resume_path, model, optimizer, scheduler,
                                            protocol=lab_protocol, epoch=epoch,
                                            next_batch=batch, attempts=attempts,
                                            updates=updates, best=best)

    started = time.perf_counter()
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_total, loss_count = 0.0, 0
            ce_sum, ce_count = 0.0, 0
            aux_raw_sum = aux_weighted_sum = 0.0
            depth_raw_sum = depth_weighted_sum = 0.0
            depth_points = depth_error_sum = depth_relative_sum = 0.0
            aux_batches = depth_batches = depth_images = depth_missing = 0
            batches = updates_epoch = skipped = empty_batches = 0
            images = valid_pixels = empty_images = 0
            statistics = pipeline.merge_stats([])
            lr_values = []
            model.train()
            for batch_index, packed in enumerate(train_loader):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                image = packed["image"].to(device, non_blocking=True)
                uv = packed["uv"].to(device, non_blocking=True)
                cls = packed["cls"].to(device, non_blocking=True)
                mask = packed["mask"].to(device, non_blocking=True)
                batches += 1
                images += len(packed["index"])
                valid_pixels += int(mask.sum())
                empty_images += int((~mask.any(1)).sum())
                labmod.add_stats(statistics, pipeline.merge_stats(packed["stats"]))
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    with setup.autocast(device="cuda"):
                        features = model.features(image)
                logits = model.logits_from_features(features, uv)
                loss, info = pipeline.image_mean_ce(pipeline.pixel_ce(logits, cls), mask)
                if loss is None:                 # 整批没有有效监督像素：不产生监督、不更新
                    empty_batches += 1
                    logger.warning("epoch=%d batch=%d 整批没有有效监督像素，跳过该批",
                                   epoch + 1, batch_index)
                    continue
                ce_value = float(loss.detach())
                ce_sum += ce_value
                ce_count += 1
                if variant == "aux_head":        # 容量对照：同一批标签上的辅助分类 CE
                    aux_raw, _ = pipeline.image_mean_ce(
                        pipeline.pixel_ce(model.branch_at(features, uv), cls), mask)
                    loss = loss + modelmod.AUX_WEIGHT * aux_raw
                    aux_raw_sum += float(aux_raw.detach())
                    aux_weighted_sum += float(aux_raw.detach()) * modelmod.AUX_WEIGHT
                    aux_batches += 1
                else:                            # 深度辅助：0.1 × 有效深度点上的对数深度 Smooth L1
                    depth_raw, depth_info = modelmod.depth_loss(
                        model.depth_at(features, uv), packed["depth"].to(device), mask)
                    if depth_raw is None:        # 构造上不会发生（保留像素都带正深度）
                        depth_missing += 1
                        logger.warning("epoch=%d batch=%d 没有有效深度点，只用主 CE",
                                       epoch + 1, batch_index)
                    else:
                        loss = loss + depth_raw
                        depth_raw_sum += depth_info["raw"]
                        depth_weighted_sum += depth_info["weighted"]
                        depth_batches += 1
                        depth_points += depth_info["valid_points"]
                        depth_images += depth_info["valid_images"]
                        depth_error_sum += depth_info["abs_log_err"] * depth_info["valid_images"]
                        depth_relative_sum += depth_info["rel_err_pct"] * depth_info["valid_images"]
                attempts += 1
                if not bool(torch.isfinite(loss.detach())):   # AMP 口径的"跳步"
                    skipped += 1
                    logger.warning("epoch=%d batch=%d loss 非有限（%s），跳过该批",
                                   epoch + 1, batch_index, float(loss.detach()))
                    if skipped > 20:
                        raise RuntimeError("单轮因 loss 非有限跳过的批次超过 20 个，停止训练")
                    continue
                loss.backward()
                current_lr = optimizer.param_groups[0]["lr"]
                before = (model.head.classify.weight.detach().clone()
                          if not verified else None)
                optimizer.step()
                scheduler.step()
                updates += 1
                updates_epoch += 1
                lr_values.append(current_lr)
                loss_total += float(loss.detach())
                loss_count += 1
                if not verified:
                    changed = not torch.equal(model.head.classify.weight.detach(), before)
                    if not changed:
                        raise RuntimeError("首次优化器更新没有改变分类头参数")
                    branch_changed = any(
                        not torch.equal(parameter.detach(),
                                        torch.zeros_like(parameter.detach()))
                        for parameter in model.branch.parameters())
                    if not branch_changed:
                        raise RuntimeError("首次优化器更新没有改变训练期辅助/深度分支参数")
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "variant": variant, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "ce": ce_value, "lr": current_lr,
                        "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "head_parameters_changed": True,
                        "branch_parameters_changed": True})
                    verified = True
                    logger.info("首步验证通过：loss=%g ce=%g lr=%g 有效像素=%d",
                                float(loss.detach()), ce_value, current_lr,
                                info["valid_pixels"])
                    save_checkpoint(epoch, batch_index + 1)
                if batches % TRAJECTORY_EVERY == 0:
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "batches": batches,
                        "updates": updates, "lr": current_lr, "loss": float(loss.detach()),
                        "loss_ce": ce_value,
                        "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "empty_images": int(info["empty_images"]),
                        "empty_batches": empty_batches,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d updates=%d loss=%.6f ce=%.6f lr=%.6g",
                                epoch + 1, values["epochs"], batch_index + 1, len(train_loader),
                                updates, float(loss.detach()), ce_value, current_lr)
            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            if validation["sparse_miou_pct"] is None:
                raise RuntimeError("验证集没有任何可评测的标注像素，无法选模（检查标签生成）")
            previous = best["validation"]["sparse_miou_pct"] if best["validation"] else None
            if previous is None or validation["sparse_miou_pct"] > previous:
                best.update(epoch=epoch + 1, validation=record.public_metrics(validation))
                checkpoint.save_best(best_path, model, protocol=lab_protocol,
                                     epoch=epoch + 1,
                                     validation=record.public_metrics(validation))
                logger.info("新最佳权重：epoch=%d 稀疏 mIoU=%.4f -> %s", epoch + 1,
                            validation["sparse_miou_pct"], best_path)
            order = sorted(validation["scenes"])
            record.write_scene_confusion(scene_path, order,
                                         [validation["scenes"][scene] for scene in order],
                                         [validation["scene_frames"][scene] for scene in order],
                                         epoch + 1, scene_source)
            labelled = int(statistics["points_labelled"])
            parts = model.parameters_by_part()
            extras = {
                "train_loss_ce": (ce_sum / max(ce_count, 1)),
                "aux_loss_raw": (aux_raw_sum / max(aux_batches, 1)) if variant == "aux_head" else None,
                "aux_loss_weighted": ((aux_weighted_sum / max(aux_batches, 1))
                                      if variant == "aux_head" else None),
                "depth_loss_raw": (depth_raw_sum / max(depth_batches, 1)
                                   ) if variant == "depth_head" else None,
                "depth_loss_weighted": (depth_weighted_sum / max(depth_batches, 1)
                                        ) if variant == "depth_head" else None,
                "depth_valid_points": int(depth_points),
                "depth_coverage_pct": (round(100.0 * depth_points / labelled, 4)
                                       if labelled and variant == "depth_head" else None),
                "depth_abs_log_err": ((depth_error_sum / depth_images)
                                      if depth_images else None),
                "depth_rel_err_pct": ((depth_relative_sum / depth_images)
                                      if depth_images else None),
                "aux_branch_parameters": parts["branch"],
                "depth_head_parameters": (parts["branch"] if variant == "depth_head" else None),
                "inference_depth_input": False,
            }
            row = epoch_row(
                variant=variant, epoch=epoch + 1,
                training={"images": images, "valid_pixels": valid_pixels,
                          "empty_images": empty_images, "batches": batches,
                          "updates": updates_epoch, "amp_skipped": skipped,
                          "loss": (loss_total / max(loss_count, 1)),
                          "class_support": statistics["class_support"]},
                extras=extras,
                lr={"first": (lr_values[0] if lr_values else optimizer.param_groups[0]["lr"]),
                    "last": (lr_values[-1] if lr_values else optimizer.param_groups[0]["lr"]),
                    "min": (min(lr_values) if lr_values else None),
                    "max": (max(lr_values) if lr_values else None)},
                validation=record.public_metrics(validation),
                best=best,
                timings={"train_seconds": train_seconds, "val_seconds": val_seconds,
                         "train_peak_bytes": train_peak, "val_peak_bytes": val_peak,
                         "scene_confusion": str(scene_path.relative_to(output)),
                         "scene_frames": int(validation["frames"]),
                         "scene_source": scene_source})
            record.write_epoch_row(epochs_csv, row, row_columns)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d/%d 完成：loss=%.6f ce=%.6f 辅助项=%s lr=%s "
                        "train=%.1fs val=%.1fs 稀疏 mIoU=%.4f 评测点=%d",
                        epoch + 1, values["epochs"], row["train_loss_total"],
                        row["train_loss_ce"],
                        (row["aux_loss_raw"] if variant == "aux_head"
                         else row["depth_loss_raw"]), row["lr_last"], train_seconds,
                        val_seconds, validation["sparse_miou_pct"],
                        validation["eval_points"])

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新，不能标记完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也不删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {
        "schema": "image_rgb_depth_aux_train_v1", "status": "completed",
        "treatment": modelmod.treatment(variant), "variant": variant,
        "group": modelmod.GROUPS[variant], "base_treatment": pathmod.TREATMENT,
        "research_question": config.get("research_question"),
        "metric_scope": pathmod.METRIC_SCOPE,
        "forbidden_controls": pathmod.FORBIDDEN_CONTROLS,
        "reads_point_cloud_at_inference": False,
        "inference_depth_input": False,
        "inference_aux_branch": False,
        "inference_path": "evaluate.py 先 drop_aux_branch() 再逐批 assert_no_depth_input；"
                          "只用主头 27×48×16 粗 logits 回采",
        "protocol": config, "values": values,
        "subset_debug": {"limit": limit, "note": "子集只用于调试，不得当作协议成绩"}
        if limit else None,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file",
                                                  "val_info_source")},
        "frames": {"train": len(train_infos), "val": len(val_infos)},
        "subset_frames": limit,
        "steps_per_epoch": len(train_loader), "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "attempts": attempts, "updates": updates, "amp_skipped": attempts - updates,
        "epochs": values["epochs"], "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
        "early_stop": "禁止（50 轮是完整周期；第 2/6/10/20/50 轮只是观察点）",
        "model": describe, "freeze_audit": audit,
        "supervision": {"aux_weight": modelmod.AUX_WEIGHT if variant == "aux_head" else None,
                        "depth_weight": modelmod.DEPTH_WEIGHT if variant == "depth_head" else None,
                        "depth_beta": modelmod.DEPTH_BETA if variant == "depth_head" else None,
                        "batches_without_depth": depth_missing,
                        "depth_target": "保留像素上最近正深度点的光轴深度 z（米）取 log；"
                                        "与语义标签同一候选集/同一冲突规则",
                        "reduction": "每图先在有效点上平均，再按有有效点的图平均"},
        "best_epoch": best["epoch"], "best_validation": best["validation"],
        "best_checkpoint": str(best_path),
        "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
        "scene_confusion": str(scene_path), "scene_source": scene_source,
        "scene_ids_resolved": scene_list is not None,
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_mb": record.peak_mb(peak_seen), "peak_gpu_bytes": peak_seen,
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
        "unverified": config.get("unverified"),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：最佳权重、记录已落盘（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：variant=%s updates=%d best_epoch=%s 稀疏 mIoU=%.4f", variant,
                updates, best["epoch"], best["validation"]["sparse_miou_pct"])


if __name__ == "__main__":
    main()
