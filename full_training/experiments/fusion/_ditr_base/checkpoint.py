"""D0 检查点：最佳权重 ``model/model_best.pth`` 与覆盖式恢复 ``model/model_resume.pth``。

- ``model_resume.pth``：模型 + 优化器 + 调度器 + AMP + 进度（epoch/attempts/updates）
  + RNG。训练期每轮覆盖一次；正常结束、最佳权重与记录落盘后删除（AGENTS §4）。
- ``model_best.pth``：只含权重与验证信息，按六路正常输入的普通验证全场 mIoU 更新；评测只读它。
- 原子写入（``.tmp`` + ``os.replace``），避免中断损坏已有最佳权重。

恢复粒度为**轮**：中断最多丢失当前 epoch。续训后各 rank 的 RNG 不再逐位重放（数据顺序由
DistributedSampler 的 seed+epoch 决定，见 README「未验证」）。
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


def _base(model):
    return getattr(model, "module", model)


def _rng_state(model):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def save_resume(path, model, optimizer, scheduler, scaler, *, protocol, epoch,
                attempts, updates, best):
    payload = {
        "state_dict": _base(model).state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "epoch": epoch, "attempts": attempts, "updates": updates, "best": best,
        "lab": {"run_id": protocol["id"], "protocol": protocol},
        "rng": _rng_state(model),
    }
    _atomic_torch_save(payload, path)


def restore_resume(path, model, optimizer, scheduler, scaler, *, protocol):
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved_lab = state.get("lab") or {}
    if saved_lab.get("run_id") != protocol["id"] or saved_lab.get("protocol") != protocol:
        raise SystemExit("恢复检查点的 run_id/协议与当前不一致，拒绝续训（不静默改协议）")
    if (state["scaler"] is None) != (scaler is None):
        raise SystemExit("检查点的 AMP 状态与当前协议不一致（enable_amp 变了？）")
    # 兼容早期由 DDP 包装器保存的检查点。
    weights = {name.removeprefix("module."): tensor for name, tensor in state["state_dict"].items()}
    _base(model).load_state_dict(weights, strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler:
        scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"])
    return {"epoch": state["epoch"], "attempts": state["attempts"],
            "updates": state["updates"], "best": state.get("best")}


def save_best(path, model, *, protocol, epoch, validation, init):
    """保存验证最佳权重（原子写入；不含优化器状态，评测只读它）。"""
    _atomic_torch_save({"state_dict": model.state_dict(), "epoch": epoch,
                        "validation": validation, "init": init,
                        "lab": {"run_id": protocol["id"], "protocol": protocol}}, path)


def load_best_metadata(path):
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": state.get("epoch"), "validation": state.get("validation"),
            "run_id": (state.get("lab") or {}).get("run_id")}


def load_best_state(path):
    """评测入口用：返回完整最佳权重记录（权重 + 轮次 + 验证指标 + 协议）。"""
    if not path.is_file():
        raise SystemExit(f"找不到最佳权重：{path}")
    return torch.load(path, map_location="cpu", weights_only=False)
