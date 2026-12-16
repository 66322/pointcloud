"""优化器 / 预热+余弦 / AMP / DINO 冻结审计。

协议（§4.1）：新参数 AdamW，峰值 0.001，权重衰减 0.01，前 5% 步线性预热再余弦到 0.00001，AMP。

- **优化器**：只有可训练参数进 AdamW（冻结编码器的 3.0 亿级参数一律不给优化器），
  单参数组，``weight_decay`` 按协议 0.01。
- **调度**：总步数 = ``plan_epochs × steps_per_epoch``；前 ``round(5%)`` 步线性升到峰值，
  之后余弦降到 1e-5。成功更新才推进调度器（AMP 跳步/空批不推进），实际 LR 由 train.py 逐轮记录。
- **AMP**：冻结编码器前向 ``autocast(bfloat16)`` + ``no_grad``（不需要梯度缩放）；
  分类头在 fp32 计算，因此没有 GradScaler。
- **冻结审计**：构造后、建优化器后再各查一次，返回可写进 summary 的字典。
"""
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paths as pathmod                                     # noqa: E402


def learning_rate(step, total_steps, peak_lr=pathmod.LEARNING_RATE,
                  warmup_ratio=pathmod.WARMUP_RATIO, final_lr=pathmod.FINAL_LR):
    """第 ``step`` 次**已完成更新之后**的目标 LR：线性预热 5% 再余弦到 1e-5。"""
    total_steps = max(int(total_steps), 1)
    warmup = max(1, int(round(total_steps * float(warmup_ratio))))
    if step < warmup:
        return float(peak_lr) * (step + 1) / warmup
    progress = min((step - warmup) / max(1, total_steps - warmup), 1.0)
    return float(final_lr) + 0.5 * (float(peak_lr) - float(final_lr)) * (
        1.0 + math.cos(math.pi * progress))


def build_optimizer(model, values):
    """AdamW 只作用于可训练参数（峰值 0.001、wd 0.01）。"""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("没有可训练参数：编码器冻结后分类头必须可训练")
    return torch.optim.AdamW(parameters, lr=float(values["max_lr"]),
                             weight_decay=float(values["weight_decay"]))


def build_scheduler(optimizer, total_steps, values):
    """预热 + 余弦的 LambdaLR；``total_steps`` 由 plan_epochs × steps_per_epoch 决定。"""
    peak = float(values["max_lr"])
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: learning_rate(step, total_steps, peak,
                                             values["warmup_ratio"], values["final_lr"]) / peak)


@contextmanager
def autocast(enabled=pathmod.AMP, dtype="bfloat16", device="cuda"):
    """冻结编码器前向的 AMP 上下文（非 CUDA 或关闭时是空上下文）。"""
    if not enabled or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        yield
        return
    with torch.autocast(device_type="cuda", dtype=getattr(torch, dtype), enabled=True):
        yield


def freeze_encoder(encoder):
    """显式冻结：``requires_grad=False`` + eval（``FrozenDino.train`` 也固定返回 eval）。"""
    encoder.requires_grad_(False)
    encoder.eval()
    return encoder


def audit_frozen(model, optimizer=None, warmup_steps=None):
    """冻结审计：参数不可训练、不处于训练态、优化器里没有冻结参数、token 网格自洽。"""
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        raise ValueError("模型没有 encoder，无法做冻结审计")
    parameters = list(encoder.parameters())
    frozen = [name for name, value in encoder.named_parameters() if value.requires_grad]
    trainable_names = [name for name, value in model.named_parameters() if value.requires_grad]
    leaked = [name for name in trainable_names if name.startswith("encoder.")]
    trainable_ids = {id(value) for value in model.parameters() if value.requires_grad}
    optimizer_leaks = []
    if optimizer is not None:
        optimizer_leaks = [name for name, value in model.named_parameters()
                           if not value.requires_grad
                           and any(id(value) == id(group_value)
                                   for group in optimizer.param_groups
                                   for group_value in group["params"])]
    audit = {
        "encoder": getattr(encoder, "name", None),
        "encoder_parameters": int(sum(value.numel() for value in parameters)),
        "encoder_requires_grad": bool(frozen),
        "encoder_training_mode": bool(encoder.training),
        "trainable_parameters": int(sum(value.numel() for value in model.parameters()
                                        if id(value) in trainable_ids)),
        "trainable_names": trainable_names,
        "trainable_leaks_from_encoder": leaked,
        "optimizer_contains_frozen": optimizer_leaks,
        "grid": list(getattr(encoder, "grid", ())),
        "input_hw": list(getattr(encoder, "input_hw", ())),
        "patch": getattr(encoder, "patch", None),
        "autocast": {"enabled": bool(pathmod.AMP), "dtype": "bfloat16",
                     "scope": "冻结编码器前向（no_grad）；分类头 fp32；无 GradScaler"},
        "warmup_steps": warmup_steps,
        "fingerprint": encoder.fingerprint() if hasattr(encoder, "fingerprint") else None,
    }
    problems = []
    if frozen:
        problems.append(f"编码器仍有可训练参数 {frozen[:4]}")
    if encoder.training:
        problems.append("编码器处于训练态（应为 eval）")
    if leaked:
        problems.append(f"可训练参数包含编码器权重 {leaked[:4]}")
    if optimizer_leaks:
        problems.append(f"优化器包含冻结参数 {optimizer_leaks[:4]}")
    if problems:
        raise RuntimeError("冻结审计未通过：" + "；".join(problems))
    audit["passed"] = True
    return audit
