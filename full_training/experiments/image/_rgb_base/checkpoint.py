"""检查点：只保存**可训练部分**（分类头；冻结 DINO 不重复存 1.2 GB）+ 进度/RNG/最佳元信息。

- ``model_resume.pth``：覆盖式，仅用于意外中断恢复，正常完成后删除（AGENTS §4）。
- ``model_best.pth``：只含可训练权重与验证信息，评测读取它，不读带优化器状态的恢复文件。
- 两者都 ``.tmp`` + ``os.replace`` 原子写入，避免中断破坏已有权重。
- 恢复/评测时核对 ``lab``（treatment + 协议 JSON + 冻结编码器指纹）：编码器换了就不许接着用。
"""
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import model as modelmod                                    # noqa: E402
import paths as pathmod                                     # noqa: E402


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def identity(model, protocol):
    """恢复/评测必须匹配的身份：组名 + 协议 + 冻结编码器指纹 + 分类头初值种子。"""
    return {"treatment": pathmod.TREATMENT, "protocol": protocol,
            "encoder": getattr(model.encoder, "name", None),
            "encoder_fingerprint": (model.encoder.fingerprint()
                                    if hasattr(model.encoder, "fingerprint") else None),
            "head_seed": modelmod.HEAD_SEED}


def save_training_checkpoint(path, model, optimizer, scheduler, *, protocol, epoch, next_batch,
                             attempts, updates, best=None):
    payload = {
        "epoch": epoch, "next_batch": next_batch,
        "trainable": model.trainable_state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "attempts": attempts, "updates": updates, "best": best,
        "lab": identity(model, protocol),
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": (torch.cuda.get_rng_state() if next(model.parameters()).is_cuda
                         else None)},
    }
    _atomic_torch_save(payload, path)


def restore_training_checkpoint(path, model, optimizer, scheduler, *, protocol):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["lab"] != identity(model, protocol):
        raise ValueError("检查点要求完全相同的组、协议与冻结编码器（编码器/协议改动不能续训）")
    model.load_trainable_state(state["trainable"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"])
    return (state["epoch"], state["next_batch"], state["attempts"], state["updates"],
            state.get("best"))


def save_best(path, model, *, protocol, epoch, validation):
    """验证最佳权重（原子写入；只含可训练权重与验证信息，不含优化器状态）。"""
    _atomic_torch_save({"trainable": model.trainable_state_dict(), "epoch": epoch,
                        "validation": validation, "lab": identity(model, protocol)}, path)


def load_best_metadata(path):
    path = Path(path)
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": state.get("epoch"), "validation": state.get("validation"),
            "lab": state.get("lab")}


def load_best(path, model, *, protocol):
    """评测入口：核对身份后把可训练权重装回模型；返回 (epoch, validation, lab)。"""
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = state.get("lab") or {}
    expected = identity(model, protocol)
    for key in ("treatment", "encoder", "head_seed", "encoder_fingerprint"):
        if saved.get(key) != expected[key]:
            raise ValueError(f"最佳权重与当前编码器/协议不一致：{key} "
                             f"权重={saved.get(key)} 当前={expected[key]}")
    if saved.get("protocol") != expected["protocol"]:
        raise ValueError("最佳权重是用别的协议训练的，拒绝评测")
    model.load_trainable_state(state["trainable"])
    return state.get("epoch"), state.get("validation"), saved
