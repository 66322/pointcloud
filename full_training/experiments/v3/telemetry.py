"""V3 训练遥测：设备端 detached 累积、首 5 次成功更新梯度探针、JSON 安全落盘。

只依赖 torch/numpy 与标准库，不依赖 pointcept、数据或 GPU；可直接在训练循环每批调用。

设备端累积 ``DeviceAccumulator``
--------------------------------
每个训练批调用一次 ``add(result, successful=..., ...)``：

- 所有数值在 ``self.device`` 上用 **已 detach 的 float64 标量 / int64 计数原位相加**，
  不保留计算图、不逐标量回传 CPU；只在 ``flush()``（每 100 次尝试自动或手动）与轮末
  ``epoch_merge()`` 时一次性取回。
- 损失字段默认只读真实存在的键，**绝不拼凑/反推 CE 与 Lovász**：

  ====================  ==========================================  ===========================
  输出字段              输入键（按顺序取第一个存在且非 None 的）    说明
  ====================  ==========================================  ===========================
  ``loss``              ``loss``                                    优化目标总损失
  ``fused_loss``        ``lab_fused_loss`` / ``fused_loss``         融合头原值（A/F05a）
  ``point_loss``        ``lab_point_loss`` / ``point_loss``         点头原值（F05a）
  ``point_loss_weighted`` ``lab_point_loss_weighted`` / ...         加权点头项
  ``ce``                ``lab_ce_loss``                             仅显式可拆时才有
  ``lovasz``            ``lab_lovasz_loss``                         仅显式可拆时才有
  ``point_ce``          ``lab_point_ce_loss``                       仅显式可拆时才有
  ``point_lovasz``      ``lab_point_lovasz_loss``                   仅显式可拆时才有
  ====================  ==========================================  ===========================

  D0 上游 ``forward`` 只回总损失→只有 ``loss``；F05a 的 ``lab_fused_loss`` 本身是
  CE+Lovász 合并值，没有真实分项键→``ce/lovasz/point_ce/point_lovasz`` 全是 ``None``
  （均值 null、``count`` 0、``sum`` null），不写 0 冒充。需要其他真实键时用
  ``loss_fields={name: (key, ...)}`` 覆盖。所有缺键批次不进入该字段分母；筛出
  ``nonfinite`` 计数，均值为有限值之和/有限值个数；无有限观测时 ``sum``/``mean`` 为 null。
- ``result`` 里未被损失字段消费、以 ``lab_`` 开头的标量（旧 A/F05a 的 11 个 LAB_SCALARS：
  逐层行/有效行、门均值、改判与锥外数）自动按批均值累计；也可用 ``scalars={...}``
  显式追加/覆盖。非标量值跳过，不猜 mean。
- ``counters={...}``：标量或向量 int64 计数（投影行/总行、空簇、跨块、每类计数等），
  设备端整数相加；拒绝浮点与 bool。``histograms={"gate": 值}` 或 ``gate_values``：
  ``[0,1]`` 等宽 ``gate_bins=100`` 桶（1.0 归最后一桶），有限越界与 NaN/Inf 另计。
- 计数严格分离：``attempts`` 每次 ``add`` 加 1；``successful`` 仅在
  ``successful=True`` 加 1；``skipped=attempts-successful``（AMP 跳步）；
  ``scheduler_steps`` 默认只在成功更新时加 1（可显式 ``scheduler_step=False`` 暂停；
  非成功却要求推进调度器直接报错）。``samples``、``data_wait_s`` 由调用方实测传入。
- 进度：全局第 100、200、… 次尝试（``initial_attempts`` 供断点续训对齐）自动
  ``flush()`` 并返回轻量进度字典（仅均值/计数，无直方图桶）；其余调用返回 ``None``。
  ``flush()`` 把设备窗口并入当前轮与全程累计并返回窗口摘要；``epoch_merge(reset=True)``
  先 flush 再返回本轮完整摘要并清空本轮累计（全程累计保留）；``total_summary()`` 返回
  全程摘要。摘要中的 ``losses``/``scalars`` 每项为
  ``{"sum","count","mean","missing","nonfinite","available"}``，``count`` 为有限观测数，
  ``missing`` 为本作用域内未观测的尝试数。``state_dict()/load_state_dict()`` 支持恢复。

首 5 次成功更新 ``GradientProbe``
---------------------------------
与旧 ``A/train.py`` 流程逐行对应，由训练器在真实反向/裁剪/更新位置调用::

    probe = GradientProbe(model, watched={...}, frozen_parameters={"img_enc": ...})
    ...
    loss.backward()                              # 或 scaler.scale(loss).backward()
    probe.capture_pre_unscale(scaler=scaler)     # 反缩放前（AMP 缩放后的 grad；无 AMP 也可采）
    scaler.unscale_(optimizer)                   # 无 AMP 时跳过这步
    probe.capture_unscaled(scaler=scaler)        # 反缩放后、裁剪前：逐模块统计 + 快照待观察参数
    total = torch.nn.utils.clip_grad_norm_(...)  # 无裁剪时跳过并传 None
    probe.capture_clipped(total, lr=learning_rates)  # 裁剪后：逐模块统计 + 总范数；lr 为 step 前实测
    successful, before_scale, after_scale = setup.apply_optimizer_step(scaler, optimizer, scheduler)
    record = probe.finish_attempt(attempt=attempts, update=updates, successful=successful,
                                  optimizer=optimizer, scaler=scaler, before_scale=before_scale,
                                  after_scale=after_scale, lr=learning_rates,
                                  valid_inputs={...}, has_image_support=...)
    if record is not None and rank == 0: record.write_jsonl(first_updates_path)

- 以 **成功 optimizer 更新** 编号：AMP 跳步（``successful=False``）不消耗 5 次名额，也不
  推进调度计数；被跳过的 attempt 丢弃已采集梯度，不写记录。
- 每条记录含 ``gradients.pre_unscale``（缩放后）、``gradients.post_unscale``（反缩放后、
  裁剪前；含 ``parameter_l2``）、``gradients.post_clip``（裁剪后总范数与统计）。每层
  逐模块：``grad_none_count``、``grad_zero_count``、``grad_present_count``、``grad_l2``、
  ``finite``、``parameter_l2``（post_unscale）；顶层同样字段。全部只读 ``.detach()``，
  不改变梯度、不反向。
- ``watched``：新增层与相邻共享层各固定张量（显式传 ``{名字: 参数}`` 或参数名）；缺省取
  训练器参数序首、尾两个可训练张量。Step 前后记 ``update_l2``、
  ``update_l2/(parameter_l2_before+1e-12)``、``parameter_l2_before/after``、``changed``。
- ``valid_inputs``：调用方传入的有效输入计数（如总点数、逐层有效行、有效视角等）；
  ``has_image_support`` 可由 ``valid_inputs["has_image_support"]`` 或
  ``valid_inputs["image_points"]>0`` 推断。显式为 ``False``（有图分支全无支持）时该条
  ``valid_inputs=None``、``image_branch=None``、``missing=["image_branch:no_support"]``；
  若第 5 条仍缺支持，探针保持活动，在之后**首个有支持的成功更新**返回一条
  ``kind="support_backfill"`` 的补采记录后结束。支持后中途恢复的，当条正常记录即补上。
- 冻结支路：自动收集模型内 ``requires_grad=False`` 参数，另可用
  ``frozen_parameters={"img_enc": vision_parameters(encoder)}`` 纳入未注册到 model 的
  冻结 ViT 参数。任何冻结参数出现 ``.grad`` 或 ``requires_grad=True`` → 默认
  ``strict_frozen=True`` 直接 ``RuntimeError``（与旧训练器一致），并在每条记录
  ``frozen`` 字段留审计；``strict_frozen=False`` 仅记录。
- 零更新报警：被观察张量在**连续有支持**的成功更新上 ``update_l2==0`` 达到
  ``zero_update_alarm_after=2`` 次即写入 ``alarms``（零末投影只允许首步零更新；
  ``has_image_support=False`` 的步不计入连零，也不清零连零）。只报警不中止。
- 非有限 loss / 非有限梯度由训练器原有 ``check_finite_loss``、AMP 与非法写入检查负责；
  本探针如实记录 ``finite=False``，JSON 落盘时非有限浮点统一转 ``null``，**绝不写 NaN**。
- ``initial_attempts/initial_updates/initial_scheduler_steps`` 供中途恢复后继续编号；
  每条记录带 ``attempts_observed/successful_observed/skipped_observed/
  scheduler_steps_observed`` 与本条 ``attempt/update/epoch/batch/loss/extra``。

JSON 安全
---------
``json_safe`` 把 torch/numpy 标量/数组转 Python，非有限浮点转 ``None``；
``dumps_json`` 固定 ``allow_nan=False``；``write_json`` 用临时文件原子替换；
``write_jsonl`` 逐行追加。没有 NaN/Infinity 能写出。
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

TELEMETRY_VERSION = "v3_telemetry_v1"

#: 损失字段 -> result 中可接受的键（按顺序取第一个存在且非 None）。只读真实值，不反推。
DEFAULT_LOSS_FIELDS = {
    "loss": ("loss",),
    "fused_loss": ("lab_fused_loss", "fused_loss"),
    "point_loss": ("lab_point_loss", "point_loss"),
    "point_loss_weighted": ("lab_point_loss_weighted", "point_loss_weighted"),
    "ce": ("lab_ce_loss",),
    "lovasz": ("lab_lovasz_loss",),
    "point_ce": ("lab_point_ce_loss",),
    "point_lovasz": ("lab_point_lovasz_loss",),
}


# ====================================================================== JSON 安全
def json_safe(value):
    """递归转为可严格 JSON 序列化的值；非有限浮点/NaN 一律转 ``None``。"""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if torch.is_tensor(value):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    raise TypeError(f"无法转为 JSON 安全值：{type(value).__name__}")


def dumps_json(payload, *, indent=None):
    """严格 JSON：``allow_nan=False``；NaNs 已由 ``json_safe`` 转 null。"""
    return json.dumps(json_safe(payload), ensure_ascii=False, allow_nan=False, indent=indent)


def write_json(path, payload):
    """原子写严格 JSON（临时文件 + ``os.replace``），返回写入路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps_json(payload, indent=1) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path


def write_jsonl(path, records, *, mode="a"):
    """逐行写严格 JSON（默认追加）；返回写入记录数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(dumps_json(record) + "\n")
            count += 1
    return count


def _as_python_scalar(value, name):
    """把 torch/numpy/Python 标量安全转成 Python 数；非标量报错。非有限保持原值。"""
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"{name} 必须是标量张量，实际 shape={tuple(value.shape)}")
        return value.detach().cpu().reshape(()).item()
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{name} 必须是标量数组，实际 shape={value.shape}")
        return value.reshape(-1)[0].item()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"{name} 必须是数值标量，实际 {type(value).__name__}")


def _finite_float_or_none(value, name="value"):
    if value is None:
        return None
    number = float(_as_python_scalar(value, name))
    return number if math.isfinite(number) else None


# ====================================================================== 设备端累积
class _HostAccumulator:
    """CPU 侧合并后的累计器（设备窗口 flush 后并入；kind='epoch' 或 'total'）。"""

    def __init__(self, loss_fields, gate_bins):
        self.loss_fields = tuple(loss_fields)
        self.gate_bins = int(gate_bins)
        self.attempts = 0
        self.successful = 0
        self.skipped = 0
        self.scheduler_steps = 0
        self.samples = 0
        self.data_wait_s = 0.0
        self.losses = {name: {"sum": 0.0, "count": 0, "nonfinite": 0} for name in self.loss_fields}
        self.scalars: dict[str, dict] = {}
        self.counters: dict[str, np.ndarray] = {}
        self.histograms: dict[str, dict] = {}

    def merge(self, raw):
        self.attempts += int(raw["attempts"])
        self.successful += int(raw["successful"])
        self.skipped += int(raw["skipped"])
        self.scheduler_steps += int(raw["scheduler_steps"])
        self.samples += int(raw["samples"])
        self.data_wait_s += float(raw["data_wait_s"])
        for name, value in raw["losses"].items():
            target = self.losses.setdefault(name, {"sum": 0.0, "count": 0, "nonfinite": 0})
            target["sum"] += float(value["sum"])
            target["count"] += int(value["count"])
            target["nonfinite"] += int(value["nonfinite"])
        for name, value in raw["scalars"].items():
            target = self.scalars.setdefault(name, {"sum": 0.0, "count": 0, "nonfinite": 0})
            target["sum"] += float(value["sum"])
            target["count"] += int(value["count"])
            target["nonfinite"] += int(value["nonfinite"])
        for name, value in raw["counters"].items():
            array = np.asarray(value, dtype=np.int64)
            if name in self.counters:
                if self.counters[name].shape != array.shape:
                    raise ValueError(f"counter[{name}] 形状不一致：{self.counters[name].shape} vs {array.shape}")
                self.counters[name] = self.counters[name] + array
            else:
                self.counters[name] = array.copy()
        for name, value in raw["histograms"].items():
            target = self.histograms.get(name)
            if target is None:
                target = {"bins": np.zeros(self.gate_bins, dtype=np.int64),
                          "in_range": 0, "out_of_range": 0, "nonfinite": 0}
                self.histograms[name] = target
            target["bins"] = target["bins"] + np.asarray(value["bins"], dtype=np.int64)
            target["in_range"] += int(value["in_range"])
            target["out_of_range"] += int(value["out_of_range"])
            target["nonfinite"] += int(value["nonfinite"])

    def summary(self, event):
        losses = {name: _series_entry(rec, self.attempts) for name, rec in self.losses.items()}
        scalars = {name: _series_entry(rec, self.attempts) for name, rec in self.scalars.items()}
        counters = {name: _counter_python(value) for name, value in self.counters.items()}
        histograms = {}
        for name, rec in self.histograms.items():
            histograms[name] = {
                "bins": [int(item) for item in rec["bins"].tolist()],
                "bin_count": int(self.gate_bins), "lower_edge": 0.0, "upper_edge": 1.0,
                "in_range": int(rec["in_range"]), "out_of_range": int(rec["out_of_range"]),
                "nonfinite": int(rec["nonfinite"]),
            }
        return {
            "table": "telemetry", "version": TELEMETRY_VERSION, "event": event,
            "attempts": int(self.attempts), "updates": int(self.successful),
            "successful": int(self.successful), "skipped": int(self.skipped),
            "scheduler_steps": int(self.scheduler_steps),
            "samples": int(self.samples), "data_wait_s": float(self.data_wait_s),
            "losses": losses, "scalars": scalars,
            "counters": counters, "histograms": histograms,
        }

    def to_state(self):
        return {
            "attempts": int(self.attempts), "successful": int(self.successful),
            "skipped": int(self.skipped), "scheduler_steps": int(self.scheduler_steps),
            "samples": int(self.samples), "data_wait_s": float(self.data_wait_s),
            "losses": {name: dict(rec) for name, rec in self.losses.items()},
            "scalars": {name: dict(rec) for name, rec in self.scalars.items()},
            "counters": {name: np.asarray(value).tolist() for name, value in self.counters.items()},
            "histograms": {name: {"bins": np.asarray(rec["bins"]).tolist(),
                                  "in_range": int(rec["in_range"]),
                                  "out_of_range": int(rec["out_of_range"]),
                                  "nonfinite": int(rec["nonfinite"])}
                           for name, rec in self.histograms.items()},
        }

    def load_state(self, state):
        self.attempts = int(state["attempts"])
        self.successful = int(state["successful"])
        self.skipped = int(state["skipped"])
        self.scheduler_steps = int(state["scheduler_steps"])
        self.samples = int(state["samples"])
        self.data_wait_s = float(state["data_wait_s"])
        self.losses = {name: {"sum": float(rec["sum"]), "count": int(rec["count"]),
                              "nonfinite": int(rec["nonfinite"])}
                       for name, rec in state.get("losses", {}).items()}
        for name in self.loss_fields:
            self.losses.setdefault(name, {"sum": 0.0, "count": 0, "nonfinite": 0})
        self.scalars = {name: {"sum": float(rec["sum"]), "count": int(rec["count"]),
                               "nonfinite": int(rec["nonfinite"])}
                        for name, rec in state.get("scalars", {}).items()}
        self.counters = {name: np.asarray(value, dtype=np.int64).copy()
                         for name, value in state.get("counters", {}).items()}
        self.histograms = {}
        for name, rec in state.get("histograms", {}).items():
            bins = np.asarray(rec["bins"], dtype=np.int64)
            if len(bins) != self.gate_bins:
                raise ValueError(f"histogram[{name}] 桶数 {len(bins)} != {self.gate_bins}")
            self.histograms[name] = {"bins": bins.copy(), "in_range": int(rec["in_range"]),
                                     "out_of_range": int(rec["out_of_range"]),
                                     "nonfinite": int(rec["nonfinite"])}


def _series_entry(record, scope_attempts):
    count = int(record["count"])
    nonfinite = int(record["nonfinite"])
    missing = max(int(scope_attempts) - count - nonfinite, 0)
    if count > 0:
        total = float(record["sum"])
        return {"sum": total, "count": count, "mean": total / count,
                "missing": missing, "nonfinite": nonfinite, "available": True}
    return {"sum": None, "count": 0, "mean": None,
            "missing": missing, "nonfinite": nonfinite, "available": False}


def _counter_python(value):
    array = np.asarray(value, dtype=np.int64)
    if array.ndim == 0:
        return int(array.item())
    return [int(item) for item in array.tolist()]


class DeviceAccumulator:
    """设备端 detached 训练累计器。见模块说明。"""

    def __init__(self, *, device="cpu", loss_fields=None, gate_bins=100, progress_every=100,
                 auto_scalar_prefix="lab_", include_result_scalars=True, initial_attempts=0):
        self.device = torch.device(device)
        if loss_fields is None:
            normalized = {name: tuple(keys) for name, keys in DEFAULT_LOSS_FIELDS.items()}
        else:
            if not isinstance(loss_fields, Mapping) or not loss_fields:
                raise TypeError("loss_fields 必须是非空 {输出名: 输入键或键序列} 映射")
            normalized = {}
            for name, keys in loss_fields.items():
                name = str(name)
                if not name:
                    raise ValueError("loss_fields 输出名不能为空")
                if isinstance(keys, str):
                    keys = (keys,)
                keys = tuple(str(key) for key in keys)
                if not keys:
                    raise ValueError(f"loss_fields[{name!r}] 至少要有一个输入键")
                normalized[name] = keys
        self.loss_fields = normalized
        self.gate_bins = int(gate_bins)
        if self.gate_bins <= 0:
            raise ValueError(f"gate_bins 必须为正，实际 {gate_bins}")
        if progress_every is not None:
            progress_every = int(progress_every)
            if progress_every <= 0:
                raise ValueError(f"progress_every 必须为正或 None，实际 {progress_every}")
        self.progress_every = progress_every
        self.auto_scalar_prefix = str(auto_scalar_prefix)
        self.include_result_scalars = bool(include_result_scalars)
        initial_attempts = int(initial_attempts)
        if initial_attempts < 0:
            raise ValueError("initial_attempts 不能为负")
        self._attempt_counter = initial_attempts
        self.last_epoch = None
        self._epoch = _HostAccumulator(self.loss_fields, self.gate_bins)
        self._total = _HostAccumulator(self.loss_fields, self.gate_bins)
        self._reset_window()

    # ------------------------------------------------------------ 设备缓冲
    def _zero(self, dtype):
        return torch.zeros((), dtype=dtype, device=self.device)

    def _reset_window(self):
        self._win_attempts = 0
        self._win_successful = 0
        self._win_skipped = 0
        self._win_scheduler = 0
        self._win_samples = 0
        self._win_data_wait = 0.0
        self._win_loss = {name: {"sum": self._zero(torch.float64),
                                 "finite": self._zero(torch.int64),
                                 "nonfinite": self._zero(torch.int64)}
                          for name in self.loss_fields}
        self._win_scalars: dict[str, dict] = {}
        self._win_counters: dict[str, torch.Tensor] = {}
        self._win_hist: dict[str, dict] = {}

    def _to_device_scalar(self, value, name):
        if torch.is_tensor(value):
            if value.numel() != 1:
                raise ValueError(f"{name} 必须是标量张量，实际 shape={tuple(value.shape)}")
            return value.detach().to(device=self.device, dtype=torch.float64).reshape(())
        if isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"{name} 必须是标量数组，实际 shape={value.shape}")
            return torch.as_tensor(value.reshape(1), dtype=torch.float64).to(self.device).reshape(())
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            return torch.tensor(float(value), dtype=torch.float64, device=self.device)
        raise TypeError(f"{name} 必须是数值标量，实际 {type(value).__name__}")

    def _accumulate_series(self, buffers, tensor):
        finite = torch.isfinite(tensor)
        zero = torch.zeros((), dtype=torch.float64, device=self.device)
        buffers["sum"].add_(torch.where(finite, tensor, zero))
        buffers["finite"].add_(finite.to(torch.int64))
        buffers["nonfinite"].add_((~finite).to(torch.int64))

    def _counter_tensor(self, value, name):
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"counters[{name}] 不接受 bool，必须是整数计数")
        if torch.is_tensor(value):
            if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
                raise TypeError(f"counters[{name}] 必须是整数张量，实际 dtype={value.dtype}")
            return value.detach().to(device=self.device, dtype=torch.int64)
        if isinstance(value, (int, np.integer)):
            return torch.tensor(int(value), dtype=torch.int64, device=self.device)
        array = np.asarray(value)
        if array.dtype == bool or array.dtype.kind not in "iu":
            raise TypeError(f"counters[{name}] 必须是整数标量/数组，实际 dtype={array.dtype}")
        return torch.as_tensor(array.astype(np.int64, copy=False)).to(self.device)

    def _accumulate_histogram(self, name, values):
        bins = self.gate_bins
        if torch.is_tensor(values):
            vals = values.detach().to(device=self.device, dtype=torch.float64).reshape(-1)
        else:
            array = np.asarray(values, dtype=np.float64).reshape(-1)
            vals = torch.as_tensor(array).to(self.device)
        finite = torch.isfinite(vals)
        out_of_range = finite & ((vals < 0.0) | (vals > 1.0))
        in_range = finite & ~out_of_range
        if bool(in_range.any()):
            index = torch.floor(vals[in_range] * bins).to(torch.int64).clamp_(0, bins - 1)
            bin_counts = torch.bincount(index, minlength=bins).to(torch.int64)
        else:
            bin_counts = torch.zeros(bins, dtype=torch.int64, device=self.device)
        buffer = self._win_hist.get(name)
        if buffer is None:
            buffer = {"bins": torch.zeros(bins, dtype=torch.int64, device=self.device),
                      "in_range": self._zero(torch.int64), "out_of_range": self._zero(torch.int64),
                      "nonfinite": self._zero(torch.int64)}
            self._win_hist[name] = buffer
        buffer["bins"].add_(bin_counts)
        buffer["in_range"].add_(in_range.sum().to(torch.int64))
        buffer["out_of_range"].add_(out_of_range.sum().to(torch.int64))
        buffer["nonfinite"].add_((~finite).sum().to(torch.int64))

    # ------------------------------------------------------------ 每批写入
    def add(self, result=None, *, successful, scheduler_step=None, samples=0, data_wait_s=0.0,
            epoch=None, counters=None, scalars=None, histograms=None, gate_values=None,
            include_result_scalars=None):
        """累计一次训练尝试（一次 forward/backward/optimizer 尝试）。

        ``result``：模型返回映射（可含带图张量，内部立即 detach）或 ``None``。
        ``successful``：本次 optimizer 是否真正更新（AMP 跳步为 ``False``）。
        返回：全局尝试计数命中 ``progress_every`` 时的轻量进度字典，否则 ``None``。
        """
        if not isinstance(successful, (bool, np.bool_)):
            raise TypeError(f"successful 必须是 bool，实际 {type(successful).__name__}")
        successful = bool(successful)
        if scheduler_step is None:
            scheduler_step = successful
        if not isinstance(scheduler_step, (bool, np.bool_)):
            raise TypeError(f"scheduler_step 必须是 bool 或 None，实际 {type(scheduler_step).__name__}")
        scheduler_step = bool(scheduler_step)
        if scheduler_step and not successful:
            raise ValueError("scheduler 只能在成功更新时推进（successful=False 时 scheduler_step 不能为 True）")
        if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)):
            raise TypeError(f"samples 必须是非负整数，实际 {samples!r}")
        samples = int(samples)
        if samples < 0:
            raise ValueError(f"samples 不能为负，实际 {samples}")
        data_wait_s = float(data_wait_s)
        if not math.isfinite(data_wait_s) or data_wait_s < 0:
            raise ValueError(f"data_wait_s 必须是非负有限数，实际 {data_wait_s}")
        if epoch is not None:
            self.last_epoch = int(epoch)
        if result is not None and not isinstance(result, Mapping):
            raise TypeError(f"result 必须是映射或 None，实际 {type(result).__name__}")
        if counters is not None and not isinstance(counters, Mapping):
            raise TypeError("counters 必须是 {名字: 整数标量/数组} 映射")
        if scalars is not None and not isinstance(scalars, Mapping):
            raise TypeError("scalars 必须是 {名字: 标量} 映射")
        if histograms is not None and not isinstance(histograms, Mapping):
            raise TypeError("histograms 必须是 {名字: 值} 映射")

        self._attempt_counter += 1
        self._win_attempts += 1
        if successful:
            self._win_successful += 1
        else:
            self._win_skipped += 1
        if scheduler_step:
            self._win_scheduler += 1
        self._win_samples += samples
        self._win_data_wait += data_wait_s

        consumed: set[str] = set()
        if result is not None:
            for name, keys in self.loss_fields.items():
                chosen = None
                for key in keys:
                    if key in result and result[key] is not None:
                        chosen = result[key]
                        consumed.add(key)
                        break
                if chosen is None:
                    continue
                tensor = self._to_device_scalar(chosen, f"loss[{name}]")
                self._accumulate_series(self._win_loss[name], tensor)

        pending_scalars: dict[str, object] = {}
        auto = self.include_result_scalars if include_result_scalars is None else bool(include_result_scalars)
        if result is not None and auto and self.auto_scalar_prefix:
            for key, value in result.items():
                if not isinstance(key, str) or key in consumed or value is None:
                    continue
                if not key.startswith(self.auto_scalar_prefix):
                    continue
                if torch.is_tensor(value):
                    if value.numel() != 1:
                        continue
                elif isinstance(value, np.ndarray):
                    if value.size != 1:
                        continue
                elif not isinstance(value, (bool, int, float, np.integer, np.floating)):
                    continue
                pending_scalars[key] = value
        if scalars is not None:
            pending_scalars.update(scalars)
        for name, value in pending_scalars.items():
            if value is None:
                continue
            name = str(name)
            if not name:
                raise ValueError("scalar 名字不能为空")
            tensor = self._to_device_scalar(value, f"scalars[{name}]")
            buffers = self._win_scalars.get(name)
            if buffers is None:
                buffers = {"sum": self._zero(torch.float64), "finite": self._zero(torch.int64),
                           "nonfinite": self._zero(torch.int64)}
                self._win_scalars[name] = buffers
            self._accumulate_series(buffers, tensor)

        if counters is not None:
            for raw_name, value in counters.items():
                name = str(raw_name)
                tensor = self._counter_tensor(value, name)
                existing = self._win_counters.get(name)
                if existing is None:
                    self._win_counters[name] = tensor.clone()
                else:
                    if existing.shape != tensor.shape:
                        raise ValueError(f"counters[{name}] 形状不一致：{tuple(existing.shape)} vs {tuple(tensor.shape)}")
                    existing.add_(tensor)

        pending_hist: dict[str, object] = {}
        if gate_values is not None:
            pending_hist["gate"] = gate_values
        if histograms is not None:
            for raw_name, value in histograms.items():
                name = str(raw_name)
                if not name:
                    raise ValueError("histogram 名字不能为空")
                pending_hist[name] = value
        for name, values in pending_hist.items():
            self._accumulate_histogram(name, values)

        if self.progress_every and self._attempt_counter % self.progress_every == 0:
            self.flush()
            progress = self._light_progress()
            progress["attempt"] = self._attempt_counter
            return progress
        return None

    # ------------------------------------------------------------ 取回 / 合并
    def _take_window(self):
        """把设备窗口转成 Python 原始计数并清零设备缓冲（供 flush 合并）。"""
        raw = {
            "attempts": self._win_attempts, "successful": self._win_successful,
            "skipped": self._win_skipped, "scheduler_steps": self._win_scheduler,
            "samples": self._win_samples, "data_wait_s": self._win_data_wait,
            "losses": {}, "scalars": {}, "counters": {}, "histograms": {},
        }
        for name, buffers in self._win_loss.items():
            raw["losses"][name] = {
                "sum": float(buffers["sum"].item()), "count": int(buffers["finite"].item()),
                "nonfinite": int(buffers["nonfinite"].item())}
        for name, buffers in self._win_scalars.items():
            raw["scalars"][name] = {
                "sum": float(buffers["sum"].item()), "count": int(buffers["finite"].item()),
                "nonfinite": int(buffers["nonfinite"].item())}
        for name, tensor in self._win_counters.items():
            raw["counters"][name] = np.asarray(tensor.detach().cpu().tolist(), dtype=np.int64)
        for name, buffer in self._win_hist.items():
            raw["histograms"][name] = {
                "bins": np.asarray(buffer["bins"].detach().cpu().tolist(), dtype=np.int64),
                "in_range": int(buffer["in_range"].item()),
                "out_of_range": int(buffer["out_of_range"].item()),
                "nonfinite": int(buffer["nonfinite"].item())}
        self._reset_window()
        return raw

    def flush(self):
        """把设备窗口取回并并入本轮/全程累计；返回窗口摘要（``event="flush"``）。"""
        raw = self._take_window()
        window_summary = _window_summary(raw, self.loss_fields, self.gate_bins)
        self._epoch.merge(raw)
        self._total.merge(raw)
        return window_summary

    def epoch_merge(self, *, reset=True):
        """轮末：先 flush，返回本轮摘要（``event="epoch"``）；``reset=True`` 清空本轮累计。"""
        self.flush()
        summary = self._epoch.summary("epoch")
        summary["attempt_counter"] = self._attempt_counter
        summary["epoch"] = self.last_epoch
        if reset:
            self._epoch = _HostAccumulator(self.loss_fields, self.gate_bins)
        return summary

    def total_summary(self):
        """全程累计摘要（``event="total"``）；先 flush，不清空任何累计。"""
        self.flush()
        summary = self._total.summary("total")
        summary["attempt_counter"] = self._attempt_counter
        summary["epoch"] = self.last_epoch
        return summary

    def epoch_reset(self):
        """丢弃本轮累计（先 flush 保证设备窗口不丢/不串轮）；全程累计保留。"""
        self.flush()
        self._epoch = _HostAccumulator(self.loss_fields, self.gate_bins)

    @property
    def pending_attempts(self):
        """尚未 flush 的设备窗口尝试数。"""
        return int(self._win_attempts)

    @property
    def attempt_counter(self):
        """全局尝试计数（含 initial_attempts 偏移；进度触发依据）。"""
        return int(self._attempt_counter)

    def _light_progress(self):
        summary = self._epoch.summary("progress")
        # 轻量进度：只带计数/均值，不带 100 桶直方图与完整模块明细。
        progress = {key: summary[key] for key in (
            "table", "version", "event", "attempts", "updates", "successful", "skipped",
            "scheduler_steps", "samples", "data_wait_s", "losses", "scalars", "counters")}
        progress["attempt"] = self._attempt_counter
        progress["epoch"] = self.last_epoch
        return progress

    # ------------------------------------------------------------ 断点状态
    def state_dict(self):
        """可 JSON/torch.save 的累计状态：先 flush 合并设备窗口，再把本轮/全程累计转纯 Python。"""
        self.flush()
        return {
            "schema": "v3_device_accumulator_state_1", "version": TELEMETRY_VERSION,
            "attempt_counter": int(self._attempt_counter), "last_epoch": self.last_epoch,
            "loss_fields": {name: list(keys) for name, keys in self.loss_fields.items()},
            "gate_bins": int(self.gate_bins), "epoch": self._epoch.to_state(),
            "total": self._total.to_state(),
        }

    def load_state_dict(self, state):
        """恢复 ``state_dict()``；须在空窗口时调用（构造后或刚 flush）。"""
        if not isinstance(state, Mapping) or state.get("schema") != "v3_device_accumulator_state_1":
            raise ValueError("不是 V3 DeviceAccumulator 状态")
        if self._win_attempts:
            raise RuntimeError("load_state_dict 需要在空设备窗口时调用（先 flush 或新建）")
        if int(state.get("gate_bins", -1)) != self.gate_bins:
            raise ValueError(f"gate_bins 不一致：状态 {state.get('gate_bins')} vs 当前 {self.gate_bins}")
        saved_fields = {name: tuple(keys) for name, keys in state.get("loss_fields", {}).items()}
        if saved_fields != self.loss_fields:
            raise ValueError("loss_fields 与保存状态不一致，不能混用累计口径")
        self._attempt_counter = int(state["attempt_counter"])
        self.last_epoch = state.get("last_epoch")
        self._epoch = _HostAccumulator(self.loss_fields, self.gate_bins)
        self._epoch.load_state(state["epoch"])
        self._total = _HostAccumulator(self.loss_fields, self.gate_bins)
        self._total.load_state(state["total"])
        return self


def _window_summary(raw, loss_fields, gate_bins):
    attempts = int(raw["attempts"])
    losses = {name: _series_entry(raw["losses"].get(name, {"sum": 0.0, "count": 0, "nonfinite": 0}), attempts)
              for name in loss_fields}
    scalars = {name: _series_entry(rec, attempts) for name, rec in raw["scalars"].items()}
    counters = {name: _counter_python(value) for name, value in raw["counters"].items()}
    histograms = {}
    for name, rec in raw["histograms"].items():
        counts = np.asarray(rec["bins"], dtype=np.int64)
        histograms[name] = {
            "bins": [int(item) for item in counts.tolist()], "bin_count": int(gate_bins),
            "lower_edge": 0.0, "upper_edge": 1.0, "in_range": int(rec["in_range"]),
            "out_of_range": int(rec["out_of_range"]), "nonfinite": int(rec["nonfinite"]),
        }
    return {
        "table": "telemetry", "version": TELEMETRY_VERSION, "event": "flush",
        "attempts": attempts, "updates": int(raw["successful"]), "successful": int(raw["successful"]),
        "skipped": int(raw["skipped"]), "scheduler_steps": int(raw["scheduler_steps"]),
        "samples": int(raw["samples"]), "data_wait_s": float(raw["data_wait_s"]),
        "losses": losses, "scalars": scalars, "counters": counters, "histograms": histograms,
    }


# ====================================================================== 首 5 成功更新梯度探针
def _unwrap_model(model):
    base = getattr(model, "module", None)
    if isinstance(base, torch.nn.Module) and isinstance(model, torch.nn.Module):
        return base
    return model


def _group_key(name, depth):
    parts = name.split(".")
    if depth <= 0:
        raise ValueError("module_depth 必须 >= 1")
    return ".".join(parts[:depth]) if len(parts) > depth else name


def _grad_summary(named_trainable, module_depth, *, include_param_norm=False):
    """逐模块梯度/参数统计（只读 detach；第一批 5 步专用，按模块同步一次）。"""
    modules: dict[str, dict] = {}
    total_sq = 0.0
    total_finite = True
    grad_present = grad_none = grad_zero = 0
    for name, param in named_trainable:
        key = _group_key(name, module_depth)
        bucket = modules.get(key)
        if bucket is None:
            bucket = {"param_count": 0, "grad_present_count": 0, "grad_none_count": 0,
                      "grad_zero_count": 0, "grad_l2_sq": 0.0, "finite": True,
                      "param_l2_sq": 0.0}
            modules[key] = bucket
        bucket["param_count"] += 1
        grad = param.grad
        if grad is None:
            grad_none += 1
            bucket["grad_none_count"] += 1
        else:
            detached = grad.detach()
            finite = bool(torch.isfinite(detached).all().item())
            if not finite:
                bucket["finite"] = False
                total_finite = False
            squared = float(detached.float().pow(2).sum().item())
            bucket["grad_l2_sq"] += squared
            total_sq += squared
            bucket["grad_present_count"] += 1
            grad_present += 1
            if squared == 0.0:
                grad_zero += 1
                bucket["grad_zero_count"] += 1
        if include_param_norm:
            bucket["param_l2_sq"] += float(param.detach().float().pow(2).sum().item())
    result_modules = {}
    for key, bucket in modules.items():
        entry = {"param_count": bucket["param_count"],
                 "grad_present_count": bucket["grad_present_count"],
                 "grad_none_count": bucket["grad_none_count"],
                 "grad_zero_count": bucket["grad_zero_count"],
                 "grad_l2": math.sqrt(bucket["grad_l2_sq"]), "finite": bucket["finite"]}
        if include_param_norm:
            entry["parameter_l2"] = math.sqrt(bucket["param_l2_sq"])
        result_modules[key] = entry
    return {"param_count": len(named_trainable), "grad_present_count": grad_present,
            "grad_none_count": grad_none, "grad_zero_count": grad_zero,
            "grad_l2": math.sqrt(total_sq), "finite": total_finite, "modules": result_modules}


class GradientProbe:
    """首个 5 次成功更新的梯度/参数更新/冻结支路探针。见模块说明。"""

    def __init__(self, model, *, max_updates=5, watched=None, frozen_parameters=None,
                 zero_update_alarm_after=2, strict_frozen=True, module_depth=1,
                 initial_attempts=0, initial_updates=0, initial_scheduler_steps=0):
        max_updates = int(max_updates)
        if max_updates <= 0:
            raise ValueError(f"max_updates 必须为正，实际 {max_updates}")
        self.max_updates = max_updates
        self.zero_update_alarm_after = int(zero_update_alarm_after)
        if self.zero_update_alarm_after <= 0:
            raise ValueError("zero_update_alarm_after 必须 >= 1")
        self.strict_frozen = bool(strict_frozen)
        self.module_depth = int(module_depth)
        self.model = model
        base = _unwrap_model(model)
        self._named = [(name, param) for name, param in base.named_parameters()]
        self._named_map = dict(self._named)
        self._named_trainable = [(name, param) for name, param in self._named if param.requires_grad]
        self.watched = self._resolve_watched(watched)
        self._frozen = self._resolve_frozen(frozen_parameters, base)
        self.attempts = int(initial_attempts)
        self.successful = int(initial_updates)
        self.skipped = 0
        self.scheduler_steps = int(initial_scheduler_steps)
        self.records: list[dict] = []
        self.alarms: list[dict] = []
        self._pending: dict | None = None
        self._recorded = 0
        self._needs_backfill = False
        self._zero_streak: dict[str, int] = {}
        self._zero_alarmed: set[str] = set()

    # ------------------------------------------------------------ 参数解析
    def _resolve_watched(self, watched):
        if watched is None:
            if not self._named_trainable:
                return {}
            chosen = [self._named_trainable[0]]
            if len(self._named_trainable) > 1:
                chosen.append(self._named_trainable[-1])
            return {name: param for name, param in chosen}
        items = []
        if isinstance(watched, Mapping):
            items = [(str(name), tensor) for name, tensor in watched.items()]
        else:
            for item in watched:
                if isinstance(item, str):
                    if item not in self._named_map:
                        raise KeyError(f"watched 参数不在模型里：{item}")
                    items.append((item, self._named_map[item]))
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    items.append((str(item[0]), item[1]))
                else:
                    raise TypeError(f"watched 元素必须是参数名或 (名字, 张量)，实际 {item!r}")
        result = {}
        for name, tensor in items:
            if not torch.is_tensor(tensor):
                raise TypeError(f"watched[{name!r}] 必须是张量")
            if not tensor.requires_grad:
                raise ValueError(f"watched[{name!r}] 必须是可训练参数（requires_grad=True）")
            result[name] = tensor
        return result

    def _resolve_frozen(self, frozen_parameters, base):
        frozen: list[tuple[str, torch.Tensor]] = [
            (name, param) for name, param in self._named if not param.requires_grad]
        if frozen_parameters is not None:
            if not isinstance(frozen_parameters, Mapping):
                raise TypeError("frozen_parameters 必须是 {分支名: 参数迭代器} 映射")
            for group, parameters in frozen_parameters.items():
                for index, tensor in enumerate(parameters):
                    if not torch.is_tensor(tensor):
                        raise TypeError(f"frozen_parameters[{group!r}] 第 {index} 项不是张量")
                    frozen.append((f"{group}[{index}]", tensor))
        return frozen

    # ------------------------------------------------------------ 状态
    @property
    def recorded_updates(self):
        """已记录的前 5 条正式更新数（不含 support_backfill 补采记录）。"""
        return int(self._recorded)

    @property
    def active(self):
        """仍在采集（前 5 条未满，或仍待有支持批补采）。"""
        return self._recorded < self.max_updates or self._needs_backfill

    @property
    def done(self):
        return not self.active

    def summary(self):
        return {
            "table": "gradient_probe", "version": TELEMETRY_VERSION,
            "attempts": int(self.attempts), "successful": int(self.successful),
            "updates": int(self.successful), "skipped": int(self.skipped),
            "scheduler_steps": int(self.scheduler_steps),
            "recorded_updates": int(self._recorded), "records_written": len(self.records),
            "backfill_records": len(self.records) - int(self._recorded),
            "max_updates": self.max_updates,
            "active": self.active, "pending_support_backfill": bool(self._needs_backfill),
            "alarms": list(self.alarms),
        }

    # ------------------------------------------------------------ 采集阶段
    def _ensure_pending(self):
        if self._pending is None:
            self._pending = {}
        return self._pending

    def capture_pre_unscale(self, model=None, scaler=None):
        """``backward`` 之后、``scaler.unscale_`` 之前调用（无 AMP 也应在同位置调用）。"""
        if not self.active:
            return
        pending = self._ensure_pending()
        if "pre_unscale" in pending:
            raise RuntimeError("本次 attempt 已采集 pre_unscale，检查是否漏掉 finish_attempt")
        scale = float(scaler.get_scale()) if scaler is not None else None
        pending["pre_unscale"] = {
            "summary": _grad_summary(self._named_trainable, self.module_depth),
            "amp_scale": scale,
        }

    def capture_unscaled(self, model=None, scaler=None):
        """``scaler.unscale_(optimizer)`` 之后、裁剪之前调用：逐模块统计 + 参数快照。"""
        if not self.active:
            return
        pending = self._ensure_pending()
        if "post_unscale" in pending:
            raise RuntimeError("本次 attempt 已采集 post_unscale，检查是否漏掉 finish_attempt")
        scale = float(scaler.get_scale()) if scaler is not None else None
        pending["post_unscale"] = {
            "summary": _grad_summary(self._named_trainable, self.module_depth, include_param_norm=True),
            "amp_scale": scale,
        }
        pending["watched_before"] = {
            name: {"tensor": tensor.detach().clone(),
                   "l2": float(tensor.detach().float().pow(2).sum().sqrt().item())}
            for name, tensor in self.watched.items()}

    def capture_clipped(self, total_norm=None, *, lr=None):
        """裁剪之后、``optimizer.step()`` 之前调用。

        ``total_norm`` 可传 ``clip_grad_norm_`` 的返回值（裁剪前总范数）；未裁剪传 None，
        此时记录为当前（后裁剪）梯度总范数。``lr`` 为 step 前实测各参数组学习率。
        """
        if not self.active:
            return
        pending = self._ensure_pending()
        if "post_clip" in pending:
            raise RuntimeError("本次 attempt 已采集 post_clip，检查是否漏掉 finish_attempt")
        summary = _grad_summary(self._named_trainable, self.module_depth)
        passed = None if total_norm is None else float(_as_python_scalar(total_norm, "total_norm"))
        pending["post_clip"] = {
            "summary": summary,
            "total_norm": passed,
            "post_clip_grad_l2": summary["grad_l2"],
        }
        if lr is not None:
            pending["lr"] = self._normalize_lr(lr)

    # ------------------------------------------------------------ 冻结 / LR
    def _frozen_audit(self):
        with_grad = [name for name, tensor in self._frozen if tensor.grad is not None]
        trainable = [name for name, tensor in self._frozen if tensor.requires_grad]
        return {
            "params": len(self._frozen),
            "with_grad": with_grad, "with_grad_count": len(with_grad),
            "trainable_in_frozen": trainable, "trainable_in_frozen_count": len(trainable),
            "model_trainable_parameters": len(self._named_trainable),
            "model_frozen_parameters": sum(1 for _, param in self._named if not param.requires_grad),
            "strict": self.strict_frozen, "passed": not with_grad and not trainable,
        }

    def _check_frozen(self):
        audit = self._frozen_audit()
        if self.strict_frozen and not audit["passed"]:
            raise RuntimeError(
                "冻结支路出现梯度或可训练参数："
                f"with_grad={audit['with_grad'][:8]} trainable_in_frozen={audit['trainable_in_frozen'][:8]}")
        return audit

    @staticmethod
    def _normalize_lr(lr):
        if isinstance(lr, (int, float, np.integer, np.floating)):
            values = [float(lr)]
        elif torch.is_tensor(lr):
            values = [float(item) for item in lr.detach().cpu().reshape(-1).tolist()]
        else:
            values = [float(_as_python_scalar(item, "lr")) for item in lr]
        return values

    # ------------------------------------------------------------ 完成一次 attempt
    def finish_attempt(self, *, successful, attempt=None, update=None, optimizer=None,
                       scaler=None, before_scale=None, after_scale=None, lr=None,
                       valid_inputs=None, has_image_support=None, epoch=None, batch=None,
                       loss=None, scheduler_step=None, extra=None):
        """在 optimizer/scheduler 更新后调用；返回记录（前 5 条或补采）或 ``None``。"""
        if not isinstance(successful, (bool, np.bool_)):
            raise TypeError(f"successful 必须是 bool，实际 {type(successful).__name__}")
        successful = bool(successful)
        if scheduler_step is None:
            scheduler_step = successful
        if not isinstance(scheduler_step, (bool, np.bool_)):
            raise TypeError("scheduler_step 必须是 bool 或 None")
        scheduler_step = bool(scheduler_step)
        if scheduler_step and not successful:
            raise ValueError("scheduler 只能在成功更新时推进")
        if valid_inputs is not None and not isinstance(valid_inputs, Mapping):
            raise TypeError("valid_inputs 必须是映射或 None")
        active = self.active
        pending = self._pending
        self._pending = None
        self.attempts += 1
        actual_attempt = self.attempts if attempt is None else int(attempt)
        audit = self._check_frozen() if active else None
        if not successful:
            self.skipped += 1
            return None
        self.successful += 1
        if scheduler_step:
            self.scheduler_steps += 1
        if not active:
            return None
        actual_update = self.successful if update is None else int(update)
        if pending is None:
            raise RuntimeError(
                "成功更新缺少梯度采集：请依次调用 capture_pre_unscale/capture_unscaled/capture_clipped")
        missing_captures = [name for name in ("pre_unscale", "post_unscale", "post_clip") if name not in pending]
        if missing_captures:
            raise RuntimeError(f"成功更新缺少梯度采集阶段：{missing_captures}")
        if "watched_before" not in pending:
            raise RuntimeError("成功更新缺少参数 step 前快照（capture_unscaled 未执行）")

        # 有效输入 / 有图分支支持
        if has_image_support is None and isinstance(valid_inputs, Mapping):
            if valid_inputs.get("has_image_support") is not None:
                has_image_support = bool(_as_python_scalar(valid_inputs["has_image_support"],
                                                           "valid_inputs.has_image_support"))
            elif valid_inputs.get("image_points") is not None:
                has_image_support = float(_as_python_scalar(valid_inputs["image_points"],
                                                             "valid_inputs.image_points")) > 0
        if has_image_support is not None:
            has_image_support = bool(has_image_support)

        slot_available = self._recorded < self.max_updates
        backfill = (not slot_available) and self._needs_backfill and has_image_support is True
        if not slot_available and not backfill:
            return None
        kind = "first_update" if slot_available else "support_backfill"

        # 参数变化
        watched_record = {}
        alarms = []
        supported_for_alarm = has_image_support is not False
        for name, before in pending["watched_before"].items():
            tensor = self.watched[name]
            after = tensor.detach()
            update_l2 = float((after - before["tensor"]).float().pow(2).sum().sqrt().item())
            after_l2 = float(after.float().pow(2).sum().sqrt().item())
            watched_record[name] = {
                "parameter_l2_before": before["l2"], "parameter_l2_after": after_l2,
                "update_l2": update_l2,
                "relative_update": update_l2 / (before["l2"] + 1e-12),
                "changed": bool(update_l2 > 0.0),
            }
            if supported_for_alarm:
                if update_l2 == 0.0:
                    self._zero_streak[name] = self._zero_streak.get(name, 0) + 1
                else:
                    self._zero_streak[name] = 0
                    self._zero_alarmed.discard(name)
                if (self._zero_streak.get(name, 0) >= self.zero_update_alarm_after
                        and name not in self._zero_alarmed):
                    self._zero_alarmed.add(name)
                    alarm = {"type": "zero_update_persists", "parameter": name,
                             "consecutive_supported_updates": self._zero_streak[name],
                             "update": actual_update}
                    alarms.append(alarm)
                    self.alarms.append(dict(alarm))

        # AMP 尺度
        pre_scale = pending["pre_unscale"].get("amp_scale")
        unscaled_scale = pending["post_unscale"].get("amp_scale")
        scale_before = before_scale if before_scale is not None else (
            unscaled_scale if unscaled_scale is not None else pre_scale)
        scale_after = after_scale if after_scale is not None else (
            float(scaler.get_scale()) if scaler is not None else None)
        amp_enabled = any(value is not None for value in (pre_scale, unscaled_scale, scale_before, scale_after))

        # 实际 LR（step 前）
        lr_values = lr if lr is not None else pending.get("lr")
        if lr_values is None and optimizer is not None:
            lr_values = [float(group.get("lr", 0.0)) for group in optimizer.param_groups]
        lr_list = None if lr_values is None else self._normalize_lr(lr_values)

        post_clip = pending["post_clip"]
        record = {
            "table": "first_updates", "version": TELEMETRY_VERSION, "kind": kind,
            "attempt": int(actual_attempt), "update": int(actual_update),
            "attempts_observed": int(self.attempts), "successful_observed": int(self.successful),
            "skipped_observed": int(self.skipped),
            "scheduler_steps_observed": int(self.scheduler_steps),
            "scheduler_step": bool(scheduler_step),
            "epoch": None if epoch is None else int(epoch),
            "batch": None if batch is None else int(batch),
            "loss": _finite_float_or_none(loss, "loss"),
            "lr": lr_list,
            "amp": {"enabled": bool(amp_enabled), "scale_before": None if scale_before is None else float(scale_before),
                    "scale_after": None if scale_after is None else float(scale_after),
                    "unscaled_scale": None if unscaled_scale is None else float(unscaled_scale),
                    "skipped": False},
            "optimizer_step": {"successful": True, "amp_skipped": False},
            "gradients": {
                "pre_unscale": {"amp_scale": pre_scale, **pending["pre_unscale"]["summary"]},
                "post_unscale": {"amp_scale": unscaled_scale, **pending["post_unscale"]["summary"]},
                "post_clip": {"total_norm": post_clip["total_norm"],
                              "post_clip_grad_l2": post_clip["post_clip_grad_l2"],
                              **post_clip["summary"]},
            },
            "watched": watched_record,
            "frozen": audit,
            "image_support": has_image_support,
            "alarms": alarms,
            "extra": None if extra is None else json_safe(extra),
        }
        if has_image_support is False:
            record["valid_inputs"] = None
            record["image_branch"] = None
            record["missing"] = ["image_branch:no_support"]
        else:
            record["valid_inputs"] = None if valid_inputs is None else json_safe(valid_inputs)
            record["image_branch"] = {"supported": has_image_support,
                                      "valid_inputs": record["valid_inputs"]}
            record["missing"] = []

        self.records.append(record)
        if kind == "first_update":
            self._recorded += 1
            if has_image_support is False:
                self._needs_backfill = True
            elif has_image_support is True:
                self._needs_backfill = False
        else:
            self._needs_backfill = False
        return record

    # ------------------------------------------------------------ 落盘
    def dump_jsonl(self, path, *, mode="a"):
        """把当前已采记录严格 JSONL 落盘（追加）；返回写入条数。"""
        return write_jsonl(path, self.records, mode=mode)
