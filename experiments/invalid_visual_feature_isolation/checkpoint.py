"""F0 训练检查点：模型 + 优化器 + 调度器 + AMP + 进度 + RNG，可正常续训。

迁移自 ``origin/codex/redesign-202612-implementation:pointcloud_lab/training_checkpoint.py``
（``save_training_checkpoint`` / ``restore_training_checkpoint``，去掉与 F0 无关的
adaptation milestone 部分）。保存用 ``.tmp`` + ``os.replace``，避免半写文件。
"""
import os
import random

import numpy as np
import torch


def save_training_checkpoint(path, model, optimizer, scheduler, scaler, *,
                             treatment, protocol, epoch, next_batch, attempts, updates):
    payload = {
        "epoch": epoch, "next_batch": next_batch, "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "attempts": attempts, "updates": updates,
        "lab": {"treatment": treatment, "protocol": protocol},
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_training_checkpoint(path, model, optimizer, scheduler, scaler, *,
                                treatment, protocol):
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    if state["lab"] != {"treatment": treatment, "protocol": protocol}:
        raise ValueError("检查点要求完全相同的实验组与训练协议")
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("检查点的 AMP 状态与当前协议不一致")
    model.load_state_dict(saved, strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler:
        scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"])
    return state["epoch"], state["next_batch"], state["attempts"], state["updates"]
