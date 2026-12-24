"""修正头断点：只保存新增分类头，不含冻结学生。

- ``model_best.pth``：验证最佳头权重 + 验证信息，评测读取它。
- ``model_last.pth``：最后一轮头权重 + 该轮验证信息（每轮覆盖，正常完成后保留）。
- ``model_resume.pth``：覆盖式完整训练状态（优化器/调度/AMP/RNG/进度），正常完成后**保留**
  （六路包链要求每个 run 都留存 best / last / resume 三份）。
- 三份权重都用 ``.tmp`` + ``os.replace`` 原子写入。

写法沿用 ``experiments/point/local_structure_residual/checkpoint.py``（同一套历史实现），
只把 ``model`` 换成被训练的头。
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


def save_training_checkpoint(path, head, optimizer, scheduler, scaler, *,
                             treatment, protocol, epoch, next_batch, attempts, updates,
                             best=None):
    payload = {
        "epoch": epoch, "next_batch": next_batch, "state_dict": head.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "attempts": attempts, "updates": updates, "best": best,
        "lab": {"treatment": treatment, "protocol": protocol},
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if next(head.parameters()).is_cuda else None},
    }
    _atomic_torch_save(payload, path)


def restore_training_checkpoint(path, head, optimizer, scheduler, scaler, *,
                                treatment, protocol):
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    if state["lab"] != {"treatment": treatment, "protocol": protocol}:
        raise ValueError("检查点要求完全相同的实验组与训练协议")
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("检查点的 AMP 状态与当前协议不一致")
    head.load_state_dict(saved, strict=True)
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
    return (state["epoch"], state["next_batch"], state["attempts"], state["updates"],
            state.get("best"))


def save_best(path, head, *, treatment, protocol, epoch, validation):
    """保存验证最佳头权重（原子写入；只含权重与验证信息，不含优化器状态）。"""
    _atomic_torch_save({"state_dict": head.state_dict(), "epoch": epoch,
                        "validation": validation,
                        "lab": {"treatment": treatment, "protocol": protocol}}, path)


def save_last(path, head, *, treatment, protocol, epoch, validation):
    """保存最后一轮头权重（原子写入；与 best 分开，不覆盖最佳权重）。"""
    _atomic_torch_save({"state_dict": head.state_dict(), "epoch": epoch,
                        "validation": validation,
                        "lab": {"treatment": treatment, "protocol": protocol,
                                "role": "last"}}, path)


def load_best(path, *, expected_treatment=None):
    if not path.is_file():
        raise SystemExit(f"找不到最佳头权重：{path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    if expected_treatment and recorded != expected_treatment:
        raise SystemExit(f"最佳头权重记录的组别是 {recorded}，与请求的 {expected_treatment} 不一致")
    return state


def load_best_metadata(path):
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": state.get("epoch"), "validation": state.get("validation")}
