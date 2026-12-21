"""V3 深检诊断：隔离前向、F05a 双头梯度范数/点积/余弦采集。

只依赖 torch/numpy 与标准库，不依赖 pointcept；F05a-G 等条件模块由其他文件实现，
本模块只做通用采集，不解释或改写损失。

隔离前向 ``isolated_forward(model)``
-----------------------------------
诊断前向必须不改变正式训练状态。上下文管理器在进入时保存并在退出（含异常）时恢复：

- 每个子模块的 ``training`` 标志（直接恢复属性，不调用可能被冻结包装覆盖的 ``train()``）；
- 全部 buffer（BatchNorm ``running_mean/running_var/num_batches_tracked`` 等）的副本；
- RNG：``torch`` CPU、已初始化的 CUDA 设备、``numpy``、``random``；
- 全局 ``torch.is_grad_enabled()`` 与每个参数的 ``.grad`` 对象引用（任何被替换的引用在
  退出时还原；诊断本身用 ``torch.autograd.grad`` 计算，不写 ``.grad``、不建优化器）。

不触碰外部 DataLoader/Sampler/调度器；调用方须传入固定批，不得在 ``forward_fn`` 里
``backward()``/``optimizer.step()``。该观测是固定批只读诊断，不是正式训练步骤。

双头梯度 ``DualHeadGradientProbe``
---------------------------------
协议：同一训练批、相同前向，在共享参数 θ（由调用方指定，通常为最后两级共享点解码器，
也可含修正头 point_proj）上分别求 ``gF = ∂L_fused/∂θ`` 与
``gP = ∂(loss_weight·L_point)/∂θ``（F05a ``loss_weight=0.5``），记录两者的点积、范数、
余弦与范数比。**绝不对已 detach 的日志值（例如 ``lab_fused_loss``/``lab_point_loss``）
调用 backward**；只接受两种可求导来源：

1. **criteria 重算（默认，直接适配现有 A/model.py）**：``forward_fn()`` 返回普通
   ``model(batch)`` 结果（``seg_logits``/``point_logits`` 仍带计算图，``loss`` 带图；
   ``lab_*`` 已 detach 的日志值被完全忽略）。探针用**同一个** ``criteria``（即
   ``model.criteria``）和**同一 target** 重算 ``L_fused = criteria(seg_logits, target)``、
   ``L_point = criteria(point_logits, target)``。调用方必须传
   ``criteria=model.criteria, loss_weight=model.lab_point_loss_weight``（或等价真实值）。
2. **直接提供可求导分项**：``forward_fn()`` 返回含 ``fused_loss`` 与 ``point_loss``
   两个**带计算图**标量的映射（未来的隔离诊断前向）。若这两个键给的是 detach 日志值，
   探针会因 ``requires_grad=False`` 明确报错，不会伪造成梯度。

求梯度前先核对加权和：``L_fused + loss_weight·L_point ≈ result["loss"]``（``rtol``/
``atol`` 可配）；不一致或非有限直接 ``RuntimeError``，不记录、不产生梯度。随后用
``torch.autograd.grad`` 对共享参数分别求导（第一次 ``retain_graph=True``，第二次释放），
返回的梯度不写入 ``.grad``，主优化器已有梯度保持原对象与数值。诊断默认在
``isolated_forward`` 中执行：训练态前向照常（BN 用批统计、dropout 消耗 RNG），结束后
恢复 BN buffer、训练标志与全部 RNG 流，后续正式更新/采样与未做诊断时一致。

空梯度/零范数：某头对全部共享参数都没有梯度（``allow_unused`` 全 None）→该头范数为
``None``、点积 ``None``；梯度存在但范数为 0 →范数记 ``0.0``、点积可算（0），余弦与
范数比写 ``None``；两者都正才计算余弦与比值。单头模型（缺 point_logits/可求导
point 损失）直接报错，不填双头夹角。多卡训练时本探针只描述传入的这一份权重/这一批，
由调用方决定在 rank 0 只读副本或隔离前向运行；它不做跨卡通信也不要求各卡同步调用。

``DEEP_EPOCHS=(5, 15, 30, 50)``、``DEEP_TRAINING_BATCHES=2`` 来自 ``v3_protocol.json``；
``deep_check_due(epoch)`` 仅供调度判断。每轮应固定 1 个有支持训练批 + 1 个稀疏批。
"""
from __future__ import annotations

import random
from collections.abc import Mapping
from contextlib import contextmanager

import numpy as np
import torch

try:  # 包内导入（root 以 experiments.v3.diagnostics 使用）
    from .telemetry import TELEMETRY_VERSION, json_safe, write_jsonl
except ImportError:  # 直接把 experiments/v3 加入 sys.path 的独立调用/测试
    from telemetry import TELEMETRY_VERSION, json_safe, write_jsonl

DEEP_EPOCHS = (5, 15, 30, 50)
DEEP_TRAINING_BATCHES = 2


def deep_check_due(epoch):
    """协议深检轮次：第 5/15/30/50 轮（其它轮返回 False）。"""
    return int(epoch) in DEEP_EPOCHS


# ====================================================================== 隔离前向
def _capture_rng():
    state = {"torch": torch.get_rng_state().clone(),
             "random": random.getstate(),
             "numpy": np.random.get_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = [item.clone() for item in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def isolated_forward(model):
    """隔离诊断前向：保存/恢复 training 标志、全部 buffer、RNG、grad 模式与 ``.grad`` 引用。

    用法::

        with isolated_forward(model) as iso:
            result = forward_fn()
        # 退出后 model 的 BN 统计、RNG 流、training 标志、已有 .grad 与进入前一致；
        # iso["grad_refs_preserved"] 为 True 表示诊断未替换任何 .grad 对象。
    """
    saved_flags = [(module, bool(module.training)) for module in model.modules()]
    saved_buffers = [(name, buffer.detach().clone()) for name, buffer in model.named_buffers()]
    saved_grads = [(name, param, param.grad) for name, param in model.named_parameters()]
    saved_rng = _capture_rng()
    saved_grad_mode = torch.is_grad_enabled()
    info = {
        "training_flags_saved": len(saved_flags),
        "buffers_saved": len(saved_buffers),
        "grad_refs_saved": len(saved_grads),
        "rng_streams_saved": sorted(saved_rng),
    }
    try:
        torch.set_grad_enabled(True)
        yield info
    finally:
        torch.set_grad_enabled(saved_grad_mode)
        with torch.no_grad():
            current_buffers = dict(model.named_buffers())
            for name, saved in saved_buffers:
                buffer = current_buffers.get(name)
                if buffer is not None and buffer.shape == saved.shape:
                    buffer.copy_(saved.to(device=buffer.device, dtype=buffer.dtype))
        for module, flag in saved_flags:
            module.training = flag
        preserved = True
        for name, param, grad in saved_grads:
            if param.grad is not grad:
                preserved = False
                param.grad = grad
        info["grad_refs_preserved"] = preserved
        info["restored"] = True
        _restore_rng(saved_rng)


# ====================================================================== 双头梯度
def _unwrap_model(model):
    base = getattr(model, "module", None)
    if isinstance(base, torch.nn.Module) and isinstance(model, torch.nn.Module):
        return base
    return model


class DualHeadGradientProbe:
    """共享参数上的融合损失/加权点头损失梯度诊断。见模块说明。"""

    def __init__(self, model, *, shared_params, criteria=None, loss_weight=0.5,
                 fused_loss_key="fused_loss", point_loss_key="point_loss",
                 fused_logits_key="seg_logits", point_logits_key="point_logits",
                 reference_loss_key="loss", target_key="target",
                 require_reference=True, reference_atol=1e-5, reference_rtol=1e-4,
                 isolate=True):
        self.model = model
        self.criteria = criteria
        if criteria is not None and not callable(criteria):
            raise TypeError("criteria 必须可调用（如 model.criteria）")
        loss_weight = float(loss_weight)
        if not np.isfinite(loss_weight) or loss_weight < 0:
            raise ValueError(f"loss_weight 必须是非负有限数，实际 {loss_weight}")
        self.loss_weight = loss_weight
        self.fused_loss_key = str(fused_loss_key)
        self.point_loss_key = str(point_loss_key)
        self.fused_logits_key = str(fused_logits_key)
        self.point_logits_key = str(point_logits_key)
        self.reference_loss_key = str(reference_loss_key)
        self.target_key = str(target_key)
        self.require_reference = bool(require_reference)
        self.reference_atol = float(reference_atol)
        self.reference_rtol = float(reference_rtol)
        self.isolate = bool(isolate)
        self.shared_params = self._resolve_shared(shared_params)
        self.records: list[dict] = []

    # ------------------------------------------------------------ 共享参数解析
    def _resolve_shared(self, shared_params):
        base = _unwrap_model(self.model)
        named = dict(base.named_parameters())
        items: list[tuple[str, torch.Tensor]] = []
        if isinstance(shared_params, Mapping):
            items = [(str(name), tensor) for name, tensor in shared_params.items()]
        elif shared_params is None:
            raise ValueError("shared_params 必须显式指定共享参数（名字或 (名字, 参数)）")
        else:
            for item in shared_params:
                if isinstance(item, str):
                    if item not in named:
                        raise KeyError(f"shared_params 含模型里不存在的参数：{item}")
                    items.append((item, named[item]))
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    items.append((str(item[0]), item[1]))
                else:
                    raise TypeError(f"shared_params 元素必须是参数名或 (名字, 参数)，实际 {item!r}")
        if not items:
            raise ValueError("shared_params 不能为空（至少一个共享可训练参数）")
        result = []
        seen = set()
        for name, tensor in items:
            if not torch.is_tensor(tensor):
                raise TypeError(f"shared_params[{name!r}] 必须是张量")
            if not tensor.requires_grad:
                raise ValueError(f"shared_params[{name!r}] 必须 requires_grad=True（冻结参数无共享梯度）")
            if id(tensor) in seen:
                raise ValueError(f"shared_params 重复包含同一张量：{name!r}")
            seen.add(id(tensor))
            result.append((name, tensor))
        return result

    def _flatten(self, grads):
        """按共享参数顺序拼成 float64 一维向量；缺失梯度的参数补 0 以保持两向量对齐。"""
        present = any(grad is not None for grad in grads)
        chunks = []
        for grad, (_, param) in zip(grads, self.shared_params):
            if grad is None:
                chunks.append(torch.zeros(param.numel(), dtype=torch.float64, device=param.device))
            else:
                chunks.append(grad.detach().reshape(-1).to(dtype=torch.float64))
        flat = torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.float64)
        return present, flat

    # ------------------------------------------------------------ 运行
    def run(self, forward_fn, *, target=None, reference_loss=None, epoch=None, batch=None,
            update=None, kind="deep_check", extra=None):
        """执行一次隔离诊断前向并返回双头梯度记录；不更新任何优化器/调度器。"""
        if not callable(forward_fn):
            raise TypeError("forward_fn 必须可调用（无参，返回含 logits 或分项损失的映射）")
        if self.isolate:
            with isolated_forward(self.model) as info:
                result = forward_fn()
                record = self._compute(result, target=target, reference_loss=reference_loss)
            record["isolation"] = dict(info)
        else:
            result = forward_fn()
            record = self._compute(result, target=target, reference_loss=reference_loss)
            record["isolation"] = None
        record.update({
            "kind": str(kind), "epoch": None if epoch is None else int(epoch),
            "batch": None if batch is None else int(batch),
            "update": None if update is None else int(update),
            "extra": None if extra is None else json_safe(extra),
        })
        self.records.append(record)
        return record

    def _compute(self, result, *, target=None, reference_loss=None):
        if not isinstance(result, Mapping):
            raise TypeError(f"forward_fn 必须返回映射，实际 {type(result).__name__}")
        direct = self.fused_loss_key in result and self.point_loss_key in result
        if direct:
            fused_loss = result[self.fused_loss_key]
            point_loss = result[self.point_loss_key]
            mode = "direct_components"
            if fused_loss is None or point_loss is None:
                raise RuntimeError("直接分项模式需要 fused_loss 与 point_loss 两个非 None 可求导标量")
        else:
            if self.criteria is None:
                if self.fused_logits_key not in result or self.point_logits_key not in result:
                    raise ValueError(
                        "没有双头可求导来源（缺少 seg_logits/point_logits 或 fused_loss/point_loss）；"
                        "单损失模型不填双头夹角")
                raise ValueError("缺少 criteria：重算模式必须传 criteria=model.criteria（同一损失函数）")
            if self.fused_logits_key not in result or self.point_logits_key not in result:
                raise ValueError(
                    f"结果缺少 {self.fused_logits_key!r}/{self.point_logits_key!r}，"
                    "单损失模型不填双头夹角")
            target_tensor = target
            if target_tensor is None:
                target_tensor = result.get(self.target_key)
            if target_tensor is None:
                target_tensor = result.get("segment")
            if target_tensor is None:
                raise ValueError("criteria 重算需要同一 target（传 target=... 或在结果/参数中提供）")
            fused_loss = self.criteria(result[self.fused_logits_key], target_tensor)
            point_loss = self.criteria(result[self.point_logits_key], target_tensor)
            mode = "criteria_recompute"
        if not torch.is_tensor(fused_loss) or not torch.is_tensor(point_loss):
            raise TypeError("融合/点头损失都必须是 torch 标量张量")
        if fused_loss.numel() != 1 or point_loss.numel() != 1:
            raise ValueError("融合/点头损失必须是标量（numel==1）")
        if not fused_loss.requires_grad or not point_loss.requires_grad:
            raise RuntimeError(
                "融合或点头损失不含计算图（可能来自已 detach 的日志值 lab_fused_loss/lab_point_loss）；"
                "双头梯度必须来自可求导前向或对同一 logits 用同一 criteria 重算，禁止对日志值 backward")
        fused_value = float(fused_loss.detach().float().item())
        point_value = float(point_loss.detach().float().item())
        weighted_point = self.loss_weight * point_loss
        weighted_value = float(weighted_point.detach().float().item())
        total_value = float((fused_loss.detach().float() + weighted_point.detach().float()).item())
        if not (np.isfinite(fused_value) and np.isfinite(point_value) and np.isfinite(total_value)):
            raise RuntimeError(f"诊断损失非有限：fused={fused_value} point={point_value}")

        # 先核加权和等于原 loss（同一 criteria/同一 target 的口径自检）
        reference_tensor = reference_loss if reference_loss is not None else result.get(self.reference_loss_key)
        reference_value = None
        matches_reference = None
        if reference_tensor is not None:
            if not torch.is_tensor(reference_tensor) or reference_tensor.numel() != 1:
                raise ValueError("原 loss 参照必须是标量张量")
            reference_value = float(reference_tensor.detach().float().item())
            if not np.isfinite(reference_value):
                raise RuntimeError(f"原 loss 参照非有限：{reference_value}")
            matches_reference = bool(torch.allclose(
                torch.tensor(total_value, dtype=torch.float64),
                torch.tensor(reference_value, dtype=torch.float64),
                rtol=self.reference_rtol, atol=self.reference_atol))
            if not matches_reference:
                raise RuntimeError(
                    "双头加权和不等于原 loss："
                    f"fused({fused_value:.8g}) + weight({self.loss_weight:g})*point({point_value:.8g}) "
                    f"= {total_value:.8g}，原 loss={reference_value:.8g}；"
                    "请检查 criteria、loss_weight、target 与加权和是否同源")
        elif self.require_reference:
            raise RuntimeError(
                f"结果缺少原 loss 参照（键 {self.reference_loss_key!r}），"
                "无法核对加权和；如需跳过请显式 require_reference=False")

        params = [param for _, param in self.shared_params]
        try:
            grads_fused = torch.autograd.grad(fused_loss, params, retain_graph=True, allow_unused=True)
        except RuntimeError as error:
            raise RuntimeError(
                "无法对融合损失求共享参数梯度（必须来自可求导前向；不能对已 detach 日志值 backward）："
                f"{error}") from error
        try:
            grads_point = torch.autograd.grad(weighted_point, params, retain_graph=False, allow_unused=True)
        except RuntimeError as error:
            raise RuntimeError(
                "无法对加权点头损失求共享参数梯度（必须来自可求导前向；不能对已 detach 日志值 backward）："
                f"{error}") from error

        present_fused, flat_fused = self._flatten(grads_fused)
        present_point, flat_point = self._flatten(grads_point)
        fused_norm = float(flat_fused.norm().item()) if present_fused else None
        point_norm = float(flat_point.norm().item()) if present_point else None
        dot = float(torch.dot(flat_fused, flat_point).item()) if (present_fused and present_point) else None
        both_nonzero = (present_fused and present_point and fused_norm is not None
                        and point_norm is not None and fused_norm > 0.0 and point_norm > 0.0)
        if both_nonzero:
            cosine = dot / (fused_norm * point_norm)
            ratio_point_over_fused = point_norm / fused_norm
            ratio_fused_over_point = fused_norm / point_norm
        else:
            cosine = None
            ratio_point_over_fused = None
            ratio_fused_over_point = None
        zero_norm = bool((fused_norm == 0.0) or (point_norm == 0.0))

        per_parameter = []
        for (name, param), grad_f, grad_p in zip(self.shared_params, grads_fused, grads_point):
            fused_present = grad_f is not None
            point_present = grad_p is not None
            norm_f = float(grad_f.detach().double().norm().item()) if fused_present else None
            norm_p = float(grad_p.detach().double().norm().item()) if point_present else None
            if fused_present and point_present and norm_f > 0.0 and norm_p > 0.0:
                cos_p = float(torch.dot(grad_f.detach().double().reshape(-1),
                                        grad_p.detach().double().reshape(-1)).item()) / (norm_f * norm_p)
            else:
                cos_p = None
            per_parameter.append({
                "name": name, "numel": int(param.numel()),
                "fused_present": fused_present, "point_present": point_present,
                "fused_norm": norm_f, "point_norm": norm_p, "cosine": cos_p,
            })

        return {
            "table": "dual_head_gradient", "version": TELEMETRY_VERSION,
            "mode": mode, "observation": "fixed_batch_read_only_diagnostic",
            "optimizer_touched": False, "loss_weight": float(self.loss_weight),
            "shared_param_count": len(params),
            "shared_numel": int(sum(param.numel() for param in params)),
            "losses": {
                "fused": fused_value, "point": point_value, "point_weighted": weighted_value,
                "weighted_sum": total_value, "reference": reference_value,
                "reference_checked": reference_value is not None,
                "matches_reference": matches_reference,
            },
            "grad": {
                "fused_present": present_fused, "point_present": present_point,
                "fused_norm": fused_norm, "point_norm": point_norm,
                "dot": dot, "cosine": cosine,
                "norm_ratio_point_over_fused": ratio_point_over_fused,
                "norm_ratio_fused_over_point": ratio_fused_over_point,
                "zero_norm": zero_norm,
            },
            "per_parameter": per_parameter,
        }

    def dump_jsonl(self, path, *, mode="a"):
        """把已采诊断记录严格 JSONL 落盘（追加）；返回写入条数。"""
        return write_jsonl(path, self.records, mode=mode)
