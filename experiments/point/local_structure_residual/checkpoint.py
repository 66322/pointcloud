"""训练检查点：模型 + 优化器 + 调度器 + AMP + 进度 + RNG + 最佳权重记录。

- `model_resume.pth`：覆盖式，仅用于意外中断恢复，正常完成后删除。
- `model_best.pth`：只含权重与验证信息，训练期按验证 mIoU 更新，评测读取它。
- 最佳权重用 `.tmp` + `os.replace` 原子写入，避免中断损坏已有最佳模型。

迁移自 ``origin/codex/redesign-202612-implementation:pointcloud_lab/training_checkpoint.py``
（去掉本实验用不到的 adaptation milestone），并补上最佳权重的保存/载入。
"""
import os
import random

import numpy as np
import torch


def _atomic_torch_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_training_checkpoint(path, model, optimizer, scheduler, scaler, *,
                             treatment, protocol, epoch, next_batch, attempts, updates,
                             best=None):
    payload = {
        "epoch": epoch, "next_batch": next_batch, "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "attempts": attempts, "updates": updates, "best": best,
        "lab": {"treatment": treatment, "protocol": protocol},
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None},
    }
    _atomic_torch_save(payload, path)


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
    return state["epoch"], state["next_batch"], state["attempts"], state["updates"], state.get("best")


def save_best(path, model, *, treatment, protocol, epoch, validation):
    """保存验证最佳权重（原子写入；只含权重与验证信息，不含优化器状态）。"""
    _atomic_torch_save({"state_dict": model.state_dict(), "epoch": epoch,
                        "validation": validation,
                        "lab": {"treatment": treatment, "protocol": protocol}}, path)


def load_best_metadata(path):
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": state.get("epoch"), "validation": state.get("validation")}
