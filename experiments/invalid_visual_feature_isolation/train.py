"""F0 无效视觉特征隔离 —— 真实训练入口（nuScenes + DITR + PTv3 骨干）。

协议（12 月 `REDESIGN-F0-ISOLATED`，逐项核对过真实配置）：

    config            configs/training/phase5_view_training.json（上游训练配置）
    epochs            6
    batch_size        6
    seed              20261101
    max_lr            0.0002      block_lr_ratio 0.1（img_enc|block 参数组 lr×0.1）
    workers/prefetch  16 / 2
    training_condition random_one（每帧随机一台相机可见）
    treatments        valid_both（对照） / valid_isolated（候选）
    evaluation        clean / only_front / none，完整验证集 6019 帧

用法（服务器；本机没有 nuScenes/H800，只能做静态与单元检查）：

    python experiments/invalid_visual_feature_isolation/train.py \\
        --paths configs/paths.local.json --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \\
        --treatment valid_isolated --gpu 0 --out runs/f0_valid_isolated
    # 续训：同一 --out 加 --resume

保存：`<out>/model/model_resume.pth`（模型+优化器+调度器+AMP+进度+RNG）、
`<out>/trajectory.jsonl`（逐段训练日志）、`<out>/train.log`、`<out>/config.py`、`<out>/status.json`。
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.json（config/weight/data_root）")
    parser.add_argument("--config", required=True, help="本实验协议 JSON")
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--treatment", choices=("valid_both", "valid_isolated"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import timm
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import real_model
    import setup

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    treatment = args.treatment or protocol["treatment"]
    if treatment not in real_model.TREATMENTS:
        raise SystemExit(f"未知治疗：{treatment}")
    if args.epochs:
        protocol = dict(protocol, epochs=args.epochs)

    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = setup.build_config(paths, protocol, output)
    cfg = default_setup(cfg)
    set_seed(protocol["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"), file_mode="a" if args.resume else "w")
    cfg.dump(str(output / "config.py"))
    resume_path = output / "model/model_resume.pth"

    # ---- 数据（真实 nuScenes，DITR 处理后的信息文件）
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    dataset.get_data = pipeline.NamedCameraReader(
        dataset, dataset.get_data, protocol["training_condition"], epoch_value)
    paired = pipeline.PairedDataset(dataset, epoch_value, protocol["seed"])
    loader = torch.utils.data.DataLoader(
        paired, batch_size=protocol["batch_size"], shuffle=False,
        sampler=pipeline.EpochSampler(paired, epoch_value, protocol["seed"]),
        num_workers=protocol["workers"], pin_memory=True,
        drop_last=True, persistent_workers=protocol["workers"] > 0,
        prefetch_factor=protocol["prefetch_factor"] if protocol["workers"] else None,
        collate_fn=pipeline.PairedCollator(point_collate_fn, cfg.mix_prob, protocol["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("数据就绪：frames=%d workers=%d batch=%d epochs=%d condition=%s",
                len(dataset), protocol["workers"], protocol["batch_size"],
                protocol["epochs"], protocol["training_condition"])

    # ---- 模型与权重（严格加载 DITR 检查点）
    with setup.checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    pipeline.load_full_state(model, paths["weight"])
    image_module = __import__("pointcept.models.point_transformer_v3.point_transformer_v3m1_image",
                             fromlist=["x"])
    real_model.install(model, image_module, treatment)
    image_module.assign_image_feat = pipeline.ValidityAssignment(model.backbone,
                                                                 image_module.assign_image_feat)
    pipeline.install_forward(model.backbone, image_module, treatment)
    pipeline.freeze_dino(model.backbone)
    model.cuda()

    # ---- 优化器 / 调度 / AMP（协议：OneCycleLR + img_enc|block lr×0.1）
    total_steps = protocol["epochs"] * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    logger.info("优化器就绪：steps=%d max_lr=%s block_lr_ratio=%s amp=%s",
                total_steps, protocol["max_lr"], protocol["block_lr_ratio"], cfg.enable_amp)

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates = checkpoint.restore_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler,
            treatment=treatment, protocol=protocol)
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d",
                    start_epoch, next_batch, attempts, updates)

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler, treatment=treatment,
            protocol=protocol, epoch=epoch, next_batch=batch, attempts=attempts, updates=updates)

    # ---- 训练
    started = time.perf_counter()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    torch.cuda.reset_peak_memory_stats()
    with (output / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, protocol["epochs"]):
            epoch_value.value = epoch
            model.train()
            iterator = iter(loader)
            for batch_index, packed in enumerate(iterator):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                batch = packed.tensors()
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=cfg.enable_amp):
                    result = model(batch)
                    loss = result["loss"]
                if not bool(torch.isfinite(loss.detach())):
                    raise RuntimeError(f"非有限 loss：epoch={epoch} batch={batch_index}")
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if cfg.clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                    raise RuntimeError("非有限梯度")
                encoder = model.backbone.img_enc
                if encoder.training or any(p.grad is not None for p in encoder.parameters()):
                    raise RuntimeError("冻结的视觉编码器被训练或产生了梯度")

                successful = True
                if scaler:
                    before_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    successful = before_scale <= scaler.get_scale()
                else:
                    optimizer.step()
                if successful:
                    scheduler.step()
                    updates += 1
                attempts += 1

                if not verified and successful:
                    # 必要数值检查：真实前向/反向连通、确实发生了参数更新
                    watched = [(n, p, p.detach().clone()) for n, p in model.named_parameters()
                               if p.requires_grad and p.grad is not None and bool(p.grad.detach().ne(0).any())][:4]
                    changed = [n for n, p, before in watched if not torch.equal(p.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    (output / "first_step.json").write_text(json.dumps({
                        "status": "passed", "treatment": treatment, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "optimizer_updates": updates, "amp": scaler is not None,
                        "updated_parameters": changed, "points": int(len(batch["coord"])),
                    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                    verified = True
                    logger.info("首步验证通过：loss=%g 更新参数=%s", float(loss.detach()), changed)
                    save_checkpoint(epoch, batch_index + 1)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    elapsed = time.perf_counter() - started
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "attempts": attempts,
                        "updates": updates, "loss": float(loss.detach()),
                        "points": int(len(batch["coord"])), "wall_seconds": elapsed,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f",
                                epoch + 1, protocol["epochs"], batch_index + 1, len(loader),
                                attempts, updates, float(loss.detach()))
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成，已保存 %s", epoch + 1, resume_path)

    summary = {"status": "completed", "treatment": treatment, "epochs": protocol["epochs"],
               "attempts": attempts, "updates": updates,
               "wall_seconds": time.perf_counter() - started,
               "checkpoint": str(resume_path), "protocol": protocol}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    (output / "status.json").write_text(json.dumps({"status": "completed"}, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    logger.info("训练完成：attempts=%d updates=%d", attempts, updates)


if __name__ == "__main__":
    main()
