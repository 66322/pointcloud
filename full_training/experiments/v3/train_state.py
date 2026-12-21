"""V3 双权重/恢复/幂等收尾生命周期（纯 torch/CPU 可测，不依赖 pointcept）。

三条权重文件（均在 ``<output>/model/``）::

    model_best.pth    普通验证主指标严格提高时写；同分保留较早轮；不含 optimizer。
    model_last.pth    仅正式完整训练真实末轮（V3 第 50 轮）写；不含 optimizer；绝不拷贝
                      其他轮 best 充数，短跑/probe/异常中断不产生正式 last。
    model_resume.pth  覆盖式恢复点：模型 + optimizer + scheduler + scaler + 各 rank RNG
                      + epoch/next_batch/attempts/updates/best/init/stats/records 进度。

每轮提交顺序（``commit_epoch``，仅 rank 0 做 I/O）::

    1. 幂等 upsert epochs.csv（按 epoch 唯一；重试替换同轮行，不重复追加）
    2. 可选 scene_writer(epoch) 回写场景矩阵（重试仅覆盖同轮）
    3. 原子写 model_resume.pth（提交点，包含本轮完整模型状态、best 决策、统计进度）
    4. 若本轮严格刷新 best：由同一真实 state_dict 原子写 model_best.pth
       若本轮为正式第 50 轮：由同一真实 state_dict 原子写 model_last.pth

因为 resume 先于派生权重提交，任意时点崩溃后：resume 已到 E 时缺失的
best（仅当 ``best.epoch == resume.epoch``）或 last（resume 在第 50 轮）可由 resume
里的真实第 E 轮 state_dict 重建；较早轮 best（如 17）丢失时绝不拿第 50 轮状态顶替，
而是保留 resume、把 ``completion.json`` 写成 ``repair_needed``。

收尾（``finalize``）先核验两角色权重可读、角色/身份/epoch/validation/weight_hash 一致、
单轮行与场景矩阵已提交，再写 ``completion.json``，最后才删除唯一 resume。短跑只核验
best、保留 resume、不写 last、状态 ``completed_short_run``。所有收尾均可重复调用。

训练器接入见文件末 ``__all__`` 与模块 docstring；推荐::

    from experiments.v3 import checkpoint as v3ck
    from experiments.v3 import train_state as v3ts

    lifecycle = v3ts.CheckpointLifecycle(output, protocol=protocol, rank=rank,
                                         world=world, total_epochs=total_epochs)
    outcome = lifecycle.resume_or_finalize(model=model, optimizer=optimizer,
                                           scheduler=scheduler, scaler=scaler)
    if outcome.action == "completed": ...
    if outcome.action == "repair_needed": raise SystemExit("; ".join(outcome.problems))
    # 每轮 validate 后：
    rng = v3ck.capture_rng_all(rank=rank, world=world)
    lifecycle.commit_epoch(epoch=epoch + 1, model=model, optimizer=optimizer,
                           scheduler=scheduler, scaler=scaler, validation=metrics,
                           init=init_info, attempts=attempts, updates=updates,
                           stats=stats_progress, rng=rng, row=row, columns=columns,
                           scene_writer=scene_writer_or_None)
    # 循环结束仅 rank 0：
    result = lifecycle.finalize()
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _load_sibling_checkpoint():
    """包导入用相对导入；直接以脚本目录导入时按文件路径加载同目录 checkpoint.py。"""
    if __package__:
        from . import checkpoint as module  # type: ignore
        return module
    import importlib.util

    name = "_v3_checkpoint_impl"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, str(Path(__file__).with_name("checkpoint.py")))
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 experiments/v3/checkpoint.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ck = _load_sibling_checkpoint()


def _reexport_checkpoint_api() -> None:
    global CheckpointError, ResumeMismatchError, EvalWeightError, EvalOutputConflictError
    CheckpointError = ck.CheckpointError
    ResumeMismatchError = ck.ResumeMismatchError
    EvalWeightError = ck.EvalWeightError
    EvalOutputConflictError = ck.EvalOutputConflictError


_reexport_checkpoint_api()


# --------------------------------------------------------------------------- 结果对象
@dataclass
class TrainState:
    """可序列化的训练进度（resume 的 ``epoch/next_batch/attempts/updates/best/...``）。"""

    epoch: int = 0
    next_batch: int = 0
    attempts: int = 0
    updates: int = 0
    best: dict[str, Any] = field(default_factory=lambda: {"epoch": None, "validation": None})
    stats: dict[str, Any] = field(default_factory=dict)
    init: Any = None
    last_validation: Any = None
    records: dict[str, Any] = field(default_factory=lambda: {"epochs": [], "scene_epochs": []})
    plan_epochs: int = ck.FORMAL_LAST_EPOCH
    formal_last_epoch: int = ck.FORMAL_LAST_EPOCH

    def copy(self) -> "TrainState":
        return copy.deepcopy(self)

    @property
    def best_epoch(self) -> int | None:
        return self.best.get("epoch") if isinstance(self.best, Mapping) else None

    @property
    def best_validation(self) -> Any:
        return self.best.get("validation") if isinstance(self.best, Mapping) else None


@dataclass
class ResumeOutcome:
    """``resume_or_finalize`` 的返回值。"""

    action: str  # fresh | resume | completed | repair_needed
    status: str  # fresh | resumed | completed | completed_short_run | repair_needed
    state: TrainState
    problems: list[str] = field(default_factory=list)
    manifest: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.action in ("fresh", "resume", "completed")


@dataclass
class FinalizeResult:
    """``finalize`` 的返回值。"""

    ok: bool
    status: str  # completed | completed_short_run | repair_needed | not_rank0
    problems: list[str] = field(default_factory=list)
    kept_resume: bool = False
    already_completed: bool = False
    manifest: dict[str, Any] | None = None
    state: TrainState | None = None
    resume_deleted: bool = False

    @property
    def message(self) -> str:
        return "；".join(self.problems) if self.problems else self.status


# --------------------------------------------------------------------------- CSV / npz 记录辅助
def _format_csv_value(value: Any) -> str:
    return "" if value is None else str(value)


def read_epochs_csv(path: str | os.PathLike[str]) -> tuple[list[str], list[dict[str, str]]]:
    """读取 epochs.csv，返回 ``(表头, 行字典列表)``；文件不存在返回 ``([], [])``。"""
    source = Path(path)
    if not source.is_file():
        return [], []
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            raw = list(csv.reader(handle))
    except Exception as error:  # noqa: BLE001
        raise CheckpointError(f"epochs.csv 不可读：{source}（{error}）") from error
    if not raw:
        raise CheckpointError(f"epochs.csv 为空文件：{source}")
    header = raw[0]
    if "epoch" not in header:
        raise CheckpointError(f"epochs.csv 缺少 epoch 列：{source}")
    rows: list[dict[str, str]] = []
    for line_number, values in enumerate(raw[1:], start=2):
        if not values or all(value == "" for value in values):
            continue
        if len(values) != len(header):
            raise CheckpointError(f"epochs.csv 第 {line_number} 行列数 {len(values)} != 表头 {len(header)}")
        rows.append(dict(zip(header, values)))
    return header, rows


def _upsert_epoch_csv(path: str | os.PathLike[str], epoch: int, row: Mapping[str, Any],
                      columns: Sequence[str] | None = None, *, best_epoch: Any = None,
                      best_metric: Any = None) -> bool:
    """按 ``epoch`` 幂等写入一行：同轮重试替换旧行，不追加重复行。返回是否实际改写文件。"""
    target = Path(path)
    if not isinstance(row, Mapping):
        raise CheckpointError("row 必须是列名到值的映射")
    row_epoch = row.get("epoch")
    if row_epoch is not None and int(row_epoch) != int(epoch):
        raise CheckpointError(f"row.epoch={row_epoch} 与提交轮次 epoch={epoch} 不一致")
    header, existing = read_epochs_csv(target) if target.is_file() else ([], [])
    if header:
        if columns is not None and list(columns) != header:
            raise CheckpointError("epochs.csv 表头与当前记录列不一致（续训不换列）")
    else:
        if not columns:
            raise CheckpointError("首次写 epochs.csv 必须提供 columns")
        header = list(columns)
        if "epoch" not in header:
            raise CheckpointError("epochs.csv 列必须包含 epoch")
    by_epoch: dict[int, dict[str, str]] = {}
    for existing_row in existing:
        try:
            existing_epoch = int(existing_row["epoch"])
        except (TypeError, ValueError) as error:
            raise CheckpointError(f"epochs.csv 存在非法 epoch 值：{existing_row.get('epoch')!r}") from error
        if existing_epoch in by_epoch:
            raise CheckpointError(f"epochs.csv 已存在重复轮记录 epoch={existing_epoch}，拒绝继续追加")
        by_epoch[existing_epoch] = existing_row
    if any(existing_epoch > int(epoch) for existing_epoch in by_epoch):
        raise CheckpointError(f"epochs.csv 含晚于当前轮 {epoch} 的记录，进度不一致")
    prepared: dict[str, str] = {}
    for column in header:
        value = row.get(column)
        if column == "epoch":
            value = int(epoch)
        elif column == "best_epoch" and best_epoch is not None:
            value = best_epoch
        elif column in ("best_miou", "best_val_miou") and best_metric is not None:
            value = best_metric
        prepared[column] = _format_csv_value(value)
    already_same = int(epoch) in by_epoch and by_epoch[int(epoch)] == prepared
    if already_same:
        return False
    by_epoch[int(epoch)] = prepared
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(header)
    for index in sorted(by_epoch):
        writer.writerow([by_epoch[index].get(column, "") for column in header])
    ck.atomic_write_text(target, buffer.getvalue())
    return True


_SCENE_EPOCH_KEY = re.compile(r"^epoch_(\d+)(?:_|$)")
_SCENE_ARCHIVE_NAME = re.compile(r"^epoch_(\d+)\.npz$")


def _scene_epochs_present(scene_path: Path) -> set[int]:
    """识别 DITR 系（npz ``epoch_XX_clean`` 键）与纯点 P（``scenes/epoch_EEE.npz`` 归档）的已提交轮次。"""
    present: set[int] = set()
    with np.load(scene_path, allow_pickle=False) as saved:
        files = list(saved.files)
        for key in files:
            match = _SCENE_EPOCH_KEY.match(key)
            if match:
                present.add(int(match.group(1)))
        if "epoch" in files:
            try:
                latest = int(np.asarray(saved["epoch"]).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                latest = None
            if latest is not None and latest > 0:
                present.add(latest)
    archive_dir = scene_path.parent / "scenes"
    if archive_dir.is_dir():
        for archive in archive_dir.glob("epoch_*.npz"):
            match = _SCENE_ARCHIVE_NAME.match(archive.name)
            if match:
                present.add(int(match.group(1)))
    return present


def _dedup(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


# --------------------------------------------------------------------------- 生命周期
class CheckpointLifecycle:
    """单个 V3 训练 run 的权重/恢复/收尾状态机。

    参数
    ----
    output_dir : 该 run 的输出根目录（其下应有 ``model/``、``epochs.csv``、
                 ``scene_confusion.npz``、``completion.json``）。
    protocol   : V3 有效配置（顶层 ``v3.enabled=true``）；身份由
                 ``checkpoint.identity_from_protocol``（优先 task-1 ``protocol.effective_identity``）提取。
                 ``build_*`` 时把完整 protocol 存入 ``lab.protocol`` 供恢复严格比对。
    identity   : 可选显式身份；与 protocol 同时给出时核对不冲突。
    rank/world : 分布式秩；所有落盘只在 rank 0 发生。``resume_or_finalize`` 在 world>1 时是集合操作。
    total_epochs : 本次实际训练轮数（args.epochs 或协议轮数）。正式完整 run 必须等于
                 plan_epochs=formal_last_epoch=50；小于则为短跑/观察，不产生正式 last。
    plan_epochs/formal_last_epoch : 默认取 ``v3.plan_epochs`` / ``v3.last_epoch``（V3=50/50）。
    metric_key : 普通验证选模主指标字段，默认 ``miou_pct``（ordinary_sampled_val_miou）。
    """

    def __init__(self, output_dir: str | os.PathLike[str], *, protocol: Mapping[str, Any] | None = None,
                 identity: Mapping[str, Any] | None = None, rank: int = 0, world: int = 1,
                 total_epochs: int | None = None, plan_epochs: int | None = None,
                 formal_last_epoch: int | None = None, metric_key: str = ck.DEFAULT_METRIC_KEY):
        self.output_dir = Path(output_dir)
        self.rank = int(rank)
        self.world = int(world)
        if self.world < 1 or not 0 <= self.rank < self.world:
            raise CheckpointError(f"非法 rank/world：{rank}/{world}")
        self.protocol = copy.deepcopy(dict(protocol)) if protocol is not None else None
        if identity is None:
            if protocol is None:
                raise CheckpointError("CheckpointLifecycle 需要 protocol 或 identity")
            self.identity = ck.identity_from_protocol(protocol)
        else:
            self.identity = ck.normalize_identity(identity, protocol)
        self.metric_key = str(metric_key)
        self.plan_epochs, self.formal_last_epoch = ck._resolve_epoch_settings(
            self.identity, plan_epochs, formal_last_epoch)
        self.total_epochs = self.plan_epochs if total_epochs is None else int(total_epochs)
        if self.total_epochs < 1:
            raise CheckpointError(f"total_epochs 必须 >= 1：{self.total_epochs}")
        if self.total_epochs > self.plan_epochs:
            raise CheckpointError(
                f"total_epochs={self.total_epochs} 不能超过 plan_epochs={self.plan_epochs}（OneCycle 按计划轮数构建）")
        self.best_path = self.output_dir / "model" / ck.BEST_FILENAME
        self.last_path = self.output_dir / "model" / ck.LAST_FILENAME
        self.resume_path = self.output_dir / "model" / ck.RESUME_FILENAME
        self.epochs_csv = self.output_dir / "epochs.csv"
        self.scene_path = self.output_dir / "scene_confusion.npz"
        self.completion_path = self.output_dir / ck.COMPLETION_FILENAME
        self.state = self._fresh_state()

    # ------------------------------------------------------------------ 基础
    @property
    def is_rank0(self) -> bool:
        return self.rank == 0

    def _fresh_state(self) -> TrainState:
        return TrainState(plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch)

    def _is_full_run(self) -> bool:
        """正式完整训练：实际轮数=计划轮数=正式末轮（V3 为 50）。"""
        return self.total_epochs == self.plan_epochs == self.formal_last_epoch

    def _metric_of(self, validation: Any) -> float:
        if not isinstance(validation, Mapping):
            raise CheckpointError("validation 必须是字典")
        value = validation.get(self.metric_key)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise CheckpointError(f"validation.{self.metric_key} 缺失或非数值：{value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise CheckpointError(f"validation.{self.metric_key} 非有限：{value!r}")
        return number

    def _sanitize_validation(self, validation: Any) -> dict[str, Any]:
        if not isinstance(validation, Mapping):
            raise CheckpointError("validation 必须是字典")
        cleaned = ck.json_safe(validation)
        self._metric_of(cleaned)
        return cleaned

    def _resolve_init(self, init: Any) -> Any:
        if init is not None:
            cleaned = ck.json_safe(init)
            if self.state.init is not None and cleaned != self.state.init:
                raise CheckpointError("init 元数据与已提交记录不一致")
            return cleaned if self.state.init is None else self.state.init
        if self.state.init is None:
            raise CheckpointError("缺少初始化元数据 init（DITR 系传 init_info；纯点 P 传 \"random\" 或等价字典）")
        return self.state.init

    def _best_candidate(self, epoch: int, metrics: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        """严格提高才替换；同分保留较早轮（当前 best 不更新）。"""
        metric = float(metrics[self.metric_key])
        current = self.state.best if isinstance(self.state.best, Mapping) else {}
        current_epoch = current.get("epoch")
        current_validation = current.get("validation")
        current_metric: float | None = None
        if current_epoch is not None and isinstance(current_validation, Mapping):
            try:
                current_metric = self._metric_of(current_validation)
            except CheckpointError:
                current_metric = None
        if current_epoch is None or current_metric is None or metric > current_metric:
            return {"epoch": int(epoch), "validation": copy.deepcopy(dict(metrics))}, True
        return {"epoch": int(current_epoch), "validation": copy.deepcopy(dict(current_validation))}, False

    def preview_best(self, validation: Mapping[str, Any], *, epoch: int | None = None) -> dict[str, Any]:
        """不写盘地返回“若本轮提交后的 best”。供构造行记录 best_epoch/best_miou。"""
        metrics = self._sanitize_validation(validation)
        target = self.state.epoch + 1 if epoch is None else int(epoch)
        candidate, _ = self._best_candidate(target, metrics)
        return candidate

    def _validate_progress(self, attempts: Any, updates: Any) -> tuple[int, int]:
        new_attempts = self.state.attempts if attempts is None else int(attempts)
        new_updates = self.state.updates if updates is None else int(updates)
        if new_attempts < 0 or new_updates < 0 or new_updates > new_attempts:
            raise CheckpointError(f"非法 attempts/updates：{new_attempts}/{new_updates}")
        if new_attempts < self.state.attempts:
            raise CheckpointError(f"attempts 不能回退：{new_attempts} < {self.state.attempts}")
        if new_updates < self.state.updates:
            raise CheckpointError(f"updates 不能回退：{new_updates} < {self.state.updates}")
        return new_attempts, new_updates

    def _resolve_rng(self, rng: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        if rng is None:
            if self.world > 1:
                raise CheckpointError(
                    "world>1 时必须由所有 rank 调用 capture_rng_all 并传 rng=映射，避免只保存 rank0 随机状态")
            local = ck.capture_rng(rank=self.rank)
            return local, {str(self.rank): local}
        if ck._is_rng_state(rng):
            if self.world > 1:
                raise CheckpointError("world>1 时 rng 必须包含所有 rank 的状态映射")
            state = dict(rng)
            return state, {str(self.rank): state}
        if isinstance(rng, Mapping):
            by_rank = {str(int(key)): value for key, value in rng.items()}
            missing = [str(index) for index in range(self.world) if str(index) not in by_rank]
            if missing:
                raise CheckpointError("缺少以下 rank 的 RNG 状态：" + ", ".join(missing))
            for key, value in by_rank.items():
                if not ck._is_rng_state(value):
                    raise CheckpointError(f"rng[{key}] 不是完整 RNG 状态")
            top = by_rank.get("0") or by_rank[str(self.rank)]
            return top, by_rank
        raise CheckpointError("rng 必须是 RNG 状态字典或 {rank: RNG 状态} 映射")

    # ------------------------------------------------------------------ 细粒度写方法
    def save_best(self, *, epoch: int, validation: Mapping[str, Any], model: Any = None,
                  init: Any = None, state_dict: Mapping[str, Any] | None = None,
                  rank: int | None = None) -> bool:
        """严格提高时写 best 并更新内存 best；返回是否刷新。一般无需单独调用（用 commit_epoch）。"""
        effective_rank = self.rank if rank is None else int(rank)
        epoch = int(epoch)
        if not 1 <= epoch <= self.plan_epochs:
            raise CheckpointError(f"best epoch={epoch} 超出 1..{self.plan_epochs}")
        metrics = self._sanitize_validation(validation)
        init_clean = self._resolve_init(init)
        candidate, improved = self._best_candidate(epoch, metrics)
        if not improved:
            return False
        if effective_rank == 0:
            tensors = state_dict if state_dict is not None else ck.model_state_dict(model)
            payload = ck.build_weight_payload(
                ck.ROLE_BEST, state_dict=tensors, identity=self.identity, protocol=self.protocol,
                epoch=candidate["epoch"], validation=candidate["validation"], init=init_clean,
                plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch)
            ck.atomic_torch_save(payload, self.best_path)
        self.state.best = candidate
        self.state.init = init_clean
        return True

    def save_last(self, *, epoch: int, validation: Mapping[str, Any], model: Any = None,
                  init: Any = None, state_dict: Mapping[str, Any] | None = None,
                  rank: int | None = None) -> bool:
        """写正式 last；只允许 plan=total=formal_last=epoch=50，否则抛 CheckpointError。"""
        effective_rank = self.rank if rank is None else int(rank)
        epoch = int(epoch)
        if not self._is_full_run():
            raise CheckpointError(
                f"model_last.pth 只允许正式完整训练的第 {self.formal_last_epoch} 轮"
                f"（plan={self.plan_epochs} total={self.total_epochs}）；短跑/probe 不产生正式 last")
        if epoch != self.formal_last_epoch:
            raise CheckpointError(
                f"model_last.pth 只允许真实第 {self.formal_last_epoch} 轮，收到 epoch={epoch}（不得复制其他轮 best）")
        metrics = self._sanitize_validation(validation)
        init_clean = self._resolve_init(init)
        if effective_rank != 0:
            return False
        tensors = state_dict if state_dict is not None else ck.model_state_dict(model)
        ck.save_last(self.last_path, identity=self.identity, protocol=self.protocol, epoch=epoch,
                     validation=metrics, init=init_clean, state_dict=tensors, rank=0,
                     plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch,
                     total_epochs=self.total_epochs)
        return True

    def save_resume(self, *, model: Any = None, optimizer: Any = None, scheduler: Any = None,
                    scaler: Any = None, epoch: int | None = None, next_batch: int | None = None,
                    attempts: int | None = None, updates: int | None = None, stats: Any = None,
                    rng: Any = None, init: Any = None, state_dict: Mapping[str, Any] | None = None,
                    rank: int | None = None) -> TrainState:
        """覆盖式保存 resume（中段断点用：不推进已完成 epoch、不写轮记录/权重）。

        ``epoch`` 是已完成轮数（整数 0..total_epochs），必须等于当前 ``state.epoch``；
        ``next_batch`` 是当前（0 基）epoch 内已消费批数（下一批索引）。轮末请用
        ``commit_epoch`` 推进 epoch。仅 rank 0 落盘；非 rank 0 只同步内存 state。
        """
        effective_rank = self.rank if rank is None else int(rank)
        target_epoch = self.state.epoch if epoch is None else int(epoch)
        if target_epoch != self.state.epoch:
            raise CheckpointError(
                f"save_resume 不能推进/回退已完成轮次：当前 epoch={self.state.epoch}，收到 {target_epoch}；轮末请用 commit_epoch")
        target_batch = self.state.next_batch if next_batch is None else int(next_batch)
        if target_batch < self.state.next_batch:
            raise CheckpointError(f"next_batch 不能回退：{target_batch} < {self.state.next_batch}")
        if self.state.epoch >= self.total_epochs and self.state.next_batch == 0:
            raise CheckpointError("所有计划轮次已提交，save_resume 不再需要；请调用 finalize")
        new_attempts, new_updates = self._validate_progress(attempts, updates)
        init_clean = self._resolve_init(init)
        new_state = self.state.copy()
        new_state.next_batch = target_batch
        new_state.attempts = new_attempts
        new_state.updates = new_updates
        new_state.init = init_clean
        if stats is not None:
            new_state.stats = ck.json_safe(stats)
        if effective_rank != 0:
            self.state = new_state
            return self.state.copy()
        tensors = state_dict if state_dict is not None else ck.model_state_dict(model)
        if optimizer is None or scheduler is None:
            raise CheckpointError("save_resume 需要 optimizer 与 scheduler")
        optimizer_state = optimizer.state_dict()
        scheduler_state = scheduler.state_dict()
        scaler_state = scaler.state_dict() if scaler is not None else None
        top_rng, by_rank = self._resolve_rng(rng)
        digest = ck.state_dict_sha256(tensors)
        payload = ck.build_resume_payload(
            state_dict=tensors, optimizer=optimizer_state, scheduler=scheduler_state,
            scaler=scaler_state, identity=self.identity, protocol=self.protocol,
            epoch=new_state.epoch, next_batch=new_state.next_batch, attempts=new_state.attempts,
            updates=new_state.updates, best=new_state.best, stats=new_state.stats,
            records=new_state.records, init=new_state.init, validation=new_state.last_validation,
            rng=top_rng, rng_by_rank=by_rank, weight_hash=digest,
            plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch,
            total_epochs=self.total_epochs, rank=0, world=self.world)
        ck.atomic_torch_save(payload, self.resume_path)
        self.state = new_state
        return self.state.copy()

    # ------------------------------------------------------------------ 轮末提交
    def _ensure_epoch_weights(self, epoch: int, state: TrainState,
                              semaphores: Mapping[str, Any] | None = None) -> None:
        """重放已提交轮次时，确保该轮 best（若命中）/正式 last 权重存在且自洽。"""
        sd = semaphores.get("sd") if semaphores is not None else None
        sd_hash = ck.state_dict_sha256(sd) if sd is not None else None
        if state.best.get("epoch") == epoch and state.best.get("validation") is not None:
            problems = self._check_weight_file(
                self.best_path, ck.ROLE_BEST, epoch, state.best["validation"], resume_hash=sd_hash)
            if problems:
                if sd is None:
                    raise CheckpointError("重放提交需要 model 或 state_dict 以补写缺失的 model_best.pth")
                payload = ck.build_weight_payload(
                    ck.ROLE_BEST, state_dict=sd, identity=self.identity, protocol=self.protocol,
                    epoch=epoch, validation=state.best["validation"], init=state.init,
                    weight_hash=sd_hash, plan_epochs=self.plan_epochs,
                    formal_last_epoch=self.formal_last_epoch)
                ck.atomic_torch_save(payload, self.best_path)
        if self._is_full_run() and epoch == self.formal_last_epoch and state.last_validation is not None:
            problems = self._check_weight_file(
                self.last_path, ck.ROLE_LAST, self.formal_last_epoch, state.last_validation, resume_hash=sd_hash)
            if problems:
                if sd is None:
                    raise CheckpointError("重放提交需要 model 或 state_dict 以补写缺失的 model_last.pth")
                payload = ck.build_weight_payload(
                    ck.ROLE_LAST, state_dict=sd, identity=self.identity, protocol=self.protocol,
                    epoch=self.formal_last_epoch, validation=state.last_validation, init=state.init,
                    weight_hash=sd_hash, plan_epochs=self.plan_epochs,
                    formal_last_epoch=self.formal_last_epoch)
                ck.atomic_torch_save(payload, self.last_path)

    def commit_epoch(self, *, epoch: int, model: Any = None, optimizer: Any = None,
                     scheduler: Any = None, scaler: Any = None, validation: Mapping[str, Any],
                     init: Any = None, attempts: int | None = None, updates: int | None = None,
                     stats: Any = None, rng: Any = None, row: Mapping[str, Any] | None = None,
                     columns: Sequence[str] | None = None,
                     scene_writer: Callable[[int], Any] | None = None,
                     state_dict: Mapping[str, Any] | None = None,
                     rank: int | None = None) -> TrainState:
        """提交一个已完成 epoch（1 基）。推荐的每轮唯一收尾入口。

        - 严格按 ``state.epoch + 1`` 顺序提交；同一 epoch 重复提交且 validation 相同时为
          幂等重放（不重写 CSV/resume，只补缺失派生权重）。
        - rank0 顺序：CSV upsert → 可选 ``scene_writer(epoch)`` → 原子 resume → best/last。
        - 非 rank0：不落盘，仅按同样输入推进内存 ``state``；若只由 rank0 调用亦可。
        - ``row`` 给出时由本方法幂等 upsert ``epochs.csv``（并按新 best 自动填
          ``best_epoch``/``best_miou``/``best_val_miou`` 列）；``row=None`` 时假定训练器
          自行落盘轮记录，finalize 仍会核验文件。
        - ``scene_writer(epoch)`` 仅 rank0 且新提交时调用一次；若训练器保留原场景写盘，
          传 None 即可，finalize 会核验 DITR/P 两种场景文件格式。
        - ``init`` 首次提交必须非空；``stats`` 为任意 JSON 可序列化的训练统计进度。
        """
        effective_rank = self.rank if rank is None else int(rank)
        target = int(epoch)
        if not 1 <= target <= self.plan_epochs:
            raise CheckpointError(f"epoch={target} 超出 1..{self.plan_epochs}")
        metrics = self._sanitize_validation(validation)

        # ---- 幂等重放：resume 已提交该轮，禁止重复写行/resume。
        if target == self.state.epoch and self.state.next_batch == 0:
            previous = self.state.last_validation
            if previous is not None and self._sanitize_validation(previous) != metrics:
                raise CheckpointError(f"epoch={target} 已提交且验证结果不同，拒绝覆盖已提交记录")
            if attempts is not None and int(attempts) != self.state.attempts:
                raise CheckpointError(f"epoch={target} 已提交，attempts={attempts} 与记录 {self.state.attempts} 不一致")
            if updates is not None and int(updates) != self.state.updates:
                raise CheckpointError(f"epoch={target} 已提交，updates={updates} 与记录 {self.state.updates} 不一致")
            if effective_rank == 0:
                sd = state_dict
                if sd is None and model is not None:
                    sd = ck.model_state_dict(model)
                if row is not None and target not in self.state.records.get("epochs", []):
                    _upsert_epoch_csv(self.epochs_csv, target, row, columns,
                                      best_epoch=self.state.best.get("epoch"),
                                      best_metric=(self.state.best.get("validation") or {}).get(self.metric_key))
                    if target not in self.state.records.setdefault("epochs", []):
                        self.state.records["epochs"].append(target)
                self._ensure_epoch_weights(target, self.state, {"sd": sd})
            return self.state.copy()
        if target != self.state.epoch + 1:
            raise CheckpointError(
                f"commit_epoch 必须按顺序提交：当前已完成 {self.state.epoch} 轮，收到 epoch={target}")

        new_state = self.state.copy()
        new_attempts, new_updates = self._validate_progress(attempts, updates)
        init_clean = self._resolve_init(init)
        candidate, _ = self._best_candidate(target, metrics)
        new_state.epoch = target
        new_state.next_batch = 0
        new_state.attempts = new_attempts
        new_state.updates = new_updates
        new_state.init = init_clean
        new_state.best = candidate
        new_state.last_validation = metrics
        if stats is not None:
            new_state.stats = ck.json_safe(stats)
        new_state.records = copy.deepcopy(self.state.records)
        new_state.records.setdefault("epochs", [])
        new_state.records.setdefault("scene_epochs", [])
        if row is not None and target not in new_state.records["epochs"]:
            new_state.records["epochs"].append(target)
        if scene_writer is not None and target not in new_state.records["scene_epochs"]:
            new_state.records["scene_epochs"].append(target)

        if effective_rank != 0:
            self.state = new_state
            return self.state.copy()

        # ---- 先准备所有 payload 依赖（失败则尚未写任何轮记录）。
        tensors = state_dict if state_dict is not None else ck.model_state_dict(model)
        if optimizer is None or scheduler is None:
            raise CheckpointError("commit_epoch 需要 optimizer 与 scheduler 以保存恢复状态")
        optimizer_state = optimizer.state_dict()
        scheduler_state = scheduler.state_dict()
        scaler_state = scaler.state_dict() if scaler is not None else None
        top_rng, by_rank = self._resolve_rng(rng)
        digest = ck.state_dict_sha256(tensors)
        resume_payload = ck.build_resume_payload(
            state_dict=tensors, optimizer=optimizer_state, scheduler=scheduler_state,
            scaler=scaler_state, identity=self.identity, protocol=self.protocol,
            epoch=target, next_batch=0, attempts=new_attempts, updates=new_updates,
            best=candidate, stats=new_state.stats, records=new_state.records,
            init=init_clean, validation=metrics, rng=top_rng, rng_by_rank=by_rank,
            weight_hash=digest, plan_epochs=self.plan_epochs,
            formal_last_epoch=self.formal_last_epoch, total_epochs=self.total_epochs,
            rank=0, world=self.world)
        best_payload = None
        if candidate["epoch"] == target:
            best_payload = ck.build_weight_payload(
                ck.ROLE_BEST, state_dict=tensors, identity=self.identity, protocol=self.protocol,
                epoch=target, validation=candidate["validation"], init=init_clean,
                weight_hash=digest, plan_epochs=self.plan_epochs,
                formal_last_epoch=self.formal_last_epoch)
        last_payload = None
        if self._is_full_run() and target == self.formal_last_epoch:
            last_payload = ck.build_weight_payload(
                ck.ROLE_LAST, state_dict=tensors, identity=self.identity, protocol=self.protocol,
                epoch=target, validation=metrics, init=init_clean, weight_hash=digest,
                plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch)

        # ---- 1) CSV 轮记录（幂等 upsert）
        if row is not None:
            _upsert_epoch_csv(self.epochs_csv, target, row, columns,
                              best_epoch=candidate.get("epoch"),
                              best_metric=(candidate.get("validation") or {}).get(self.metric_key))
        # ---- 2) 场景矩阵（可选回调，仅新提交轮次）
        if scene_writer is not None:
            scene_writer(target)
        # ---- 3) resume 作为提交点
        ck.atomic_torch_save(resume_payload, self.resume_path)
        self.state = new_state
        # ---- 4) 由同一真实 state_dict 派生 best / last
        if best_payload is not None:
            ck.atomic_torch_save(best_payload, self.best_path)
        if last_payload is not None:
            ck.atomic_torch_save(last_payload, self.last_path)
        return self.state.copy()

    # ------------------------------------------------------------------ 权重文件核验
    def _check_weight_file(self, path: Path, role: str, expected_epoch: Any,
                           expected_validation: Any, *, expected_hash: str | None = None,
                           resume_hash: str | None = None) -> list[str]:
        name = path.name
        if not path.is_file():
            return [f"{name} 缺失"]
        try:
            payload = ck.read_checkpoint(path)
        except CheckpointError as error:
            return [f"{name} 不可读或损坏（{error}）"]
        problems: list[str] = []
        meta = ck.weight_metadata(payload)
        if payload.get("schema") != ck.SCHEMA_WEIGHT:
            problems.append(f"{name}: schema={payload.get('schema')!r} 不是 V3 权重")
        if payload.get("role") != role or meta.get("role") != role:
            problems.append(f"{name}: role={payload.get('role')!r} 与期望 {role!r} 不一致")
        identity_problems = ck.check_identity_matches(meta, self.identity)
        problems.extend(f"{name}: {item}" for item in identity_problems)
        actual_epoch = ck._int_or_none(meta.get("epoch"))
        expected_int = ck._int_or_none(expected_epoch)
        if actual_epoch is None or actual_epoch != expected_int:
            problems.append(f"{name}: epoch={meta.get('epoch')!r} 与期望 {expected_epoch!r} 不一致")
        validation = meta.get("validation")
        if not isinstance(validation, Mapping):
            problems.append(f"{name}: 缺少 validation")
        else:
            try:
                self._metric_of(validation)
            except CheckpointError as error:
                problems.append(f"{name}: {error}")
            if ck.json_safe(validation) != ck.json_safe(expected_validation):
                problems.append(f"{name}: validation 与提交记录不一致")
        if meta.get("init") is None:
            problems.append(f"{name}: 缺少初始化元数据 init")
        state_dict = payload.get("state_dict")
        recorded_hash = meta.get("weight_hash")
        if not isinstance(state_dict, Mapping) or not state_dict:
            problems.append(f"{name}: 缺少 state_dict")
        else:
            computed = ck.state_dict_sha256(state_dict)
            if not recorded_hash or recorded_hash != computed:
                problems.append(f"{name}: weight_hash 与 state_dict 内容不一致")
            if expected_hash is not None and computed != expected_hash:
                problems.append(f"{name}: state_dict 摘要与期望不一致")
            if resume_hash is not None and computed != resume_hash:
                problems.append(f"{name}: state_dict 与 resume 当前轮状态不一致")
        return problems

    def _repair_weights_from_resume(self, payload: Mapping[str, Any], state: TrainState,
                                    *, full: bool) -> list[str]:
        """仅当 resume 是某轮完整边界状态时，重建可合法还原的派生权重。"""
        problems: list[str] = []
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, Mapping) or not state_dict:
            return ["model_resume.pth 缺少 state_dict，无法核验/重建权重"]
        digest = ck.state_dict_sha256(state_dict)
        resume_meta = ck.weight_metadata(payload)
        if resume_meta.get("weight_hash") and resume_meta.get("weight_hash") != digest:
            problems.append("model_resume.pth: weight_hash 与 state_dict 内容不一致")
        boundary = state.next_batch == 0

        best_epoch = state.best.get("epoch") if isinstance(state.best, Mapping) else None
        best_validation = state.best.get("validation") if isinstance(state.best, Mapping) else None
        if best_epoch is None or not isinstance(best_validation, Mapping):
            problems.append("model_resume.pth: best 记录缺失，无法核验 model_best.pth")
        else:
            same_epoch = boundary and int(best_epoch) == int(state.epoch)
            resume_hash = digest if same_epoch else None
            best_problems = self._check_weight_file(
                self.best_path, ck.ROLE_BEST, best_epoch, best_validation, resume_hash=resume_hash)
            if best_problems and same_epoch:
                # resume 正是 best 轮（含第 50 轮 best==last）：用 resume 的真实状态重建。
                rebuilt = ck.build_weight_payload(
                    ck.ROLE_BEST, state_dict=state_dict, identity=self.identity, protocol=self.protocol,
                    epoch=int(best_epoch), validation=best_validation, init=state.init,
                    weight_hash=digest, plan_epochs=self.plan_epochs,
                    formal_last_epoch=self.formal_last_epoch)
                ck.atomic_torch_save(rebuilt, self.best_path)
                best_problems = self._check_weight_file(
                    self.best_path, ck.ROLE_BEST, best_epoch, best_validation, resume_hash=digest)
            elif best_problems and best_epoch is not None and int(best_epoch) < int(state.epoch):
                # 较早轮 best 丢失：绝不拿末轮状态顶替。
                best_problems = [
                    item + f"（best 在第 {best_epoch} 轮，resume 当前为第 {state.epoch} 轮，不能用末轮状态重建）"
                    for item in best_problems
                ]
            problems.extend(best_problems)

        if full:
            last_validation = state.last_validation
            if not isinstance(last_validation, Mapping):
                problems.append(f"model_resume.pth: 缺少第 {self.formal_last_epoch} 轮 validation，无法核验/重建 model_last.pth")
            else:
                same_epoch = boundary and int(state.epoch) == int(self.formal_last_epoch)
                resume_hash = digest if same_epoch else None
                last_problems = self._check_weight_file(
                    self.last_path, ck.ROLE_LAST, self.formal_last_epoch, last_validation,
                    resume_hash=resume_hash)
                if last_problems and same_epoch:
                    rebuilt = ck.build_weight_payload(
                        ck.ROLE_LAST, state_dict=state_dict, identity=self.identity,
                        protocol=self.protocol, epoch=self.formal_last_epoch,
                        validation=last_validation, init=state.init, weight_hash=digest,
                        plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch)
                    ck.atomic_torch_save(rebuilt, self.last_path)
                    last_problems = self._check_weight_file(
                        self.last_path, ck.ROLE_LAST, self.formal_last_epoch, last_validation,
                        resume_hash=digest)
                problems.extend(last_problems)
        return _dedup(problems)

    def _verify_records(self, completed_epochs: int) -> list[str]:
        """核验单轮行与场景矩阵：轮次 1..E 各恰一次；DITR/P 两种场景格式均识别。"""
        problems: list[str] = []
        expected = set(range(1, int(completed_epochs) + 1))
        if not self.epochs_csv.is_file():
            problems.append("epochs.csv 缺失")
        else:
            try:
                _, rows = read_epochs_csv(self.epochs_csv)
            except CheckpointError as error:
                problems.append(str(error))
            else:
                seen: list[int] = []
                for index, row in enumerate(rows, start=2):
                    try:
                        seen.append(int(row.get("epoch", "")))
                    except (TypeError, ValueError):
                        problems.append(f"epochs.csv 第 {index} 行 epoch 非法：{row.get('epoch')!r}")
                duplicates = sorted({value for value in seen if seen.count(value) > 1})
                if duplicates:
                    problems.append(f"epochs.csv 存在重复轮记录：{duplicates}")
                missing = sorted(expected - set(seen))
                if missing:
                    problems.append(f"epochs.csv 缺少轮记录：{missing}")
                extra = sorted(set(seen) - expected)
                if extra:
                    problems.append(f"epochs.csv 含超出已完成轮次的记录：{extra}")
        if not self.scene_path.is_file():
            problems.append("scene_confusion.npz 缺失")
        else:
            try:
                present = _scene_epochs_present(self.scene_path)
            except Exception as error:  # noqa: BLE001
                problems.append(f"scene_confusion.npz 不可读或损坏：{type(error).__name__}: {error}")
            else:
                missing_scene = sorted(expected - present)
                if missing_scene:
                    problems.append(f"scene_confusion.npz 缺少轮次场景矩阵：{missing_scene}")
        return problems

    # ------------------------------------------------------------------ 状态还原
    def _state_from_payload(self, payload: Mapping[str, Any]) -> TrainState:
        meta = ck.weight_metadata(payload)
        if meta.get("role") != ck.ROLE_RESUME:
            raise CheckpointError(f"resume role={meta.get('role')!r} 非法")
        try:
            epoch = int(payload["epoch"])
            next_batch = int(payload.get("next_batch", 0))
            attempts = int(payload.get("attempts", 0))
            updates = int(payload.get("updates", 0))
        except (KeyError, TypeError, ValueError) as error:
            raise CheckpointError(f"resume 进度字段缺失或非法：{error}") from error
        if not 0 <= epoch <= self.plan_epochs or next_batch < 0 or not 0 <= updates <= attempts:
            raise CheckpointError(f"resume 进度非法：epoch={epoch} next_batch={next_batch} attempts={attempts} updates={updates}")
        best_raw = payload.get("best")
        if not isinstance(best_raw, Mapping):
            best_raw = (payload.get("v3") or {}).get("best") if isinstance(payload.get("v3"), Mapping) else None
        if not isinstance(best_raw, Mapping):
            best_raw = {"epoch": None, "validation": None}
        best = {"epoch": ck._int_or_none(best_raw.get("epoch")),
                "validation": ck.json_safe(best_raw.get("validation")) if best_raw.get("validation") is not None else None}
        if best["epoch"] is not None and not isinstance(best["validation"], Mapping):
            raise CheckpointError("resume.best 记录损坏：缺少 validation")
        stats_raw = payload.get("stats")
        if stats_raw is None and isinstance(payload.get("v3"), Mapping):
            stats_raw = payload["v3"].get("stats")
        records_raw = payload.get("records")
        if records_raw is None and isinstance(payload.get("v3"), Mapping):
            records_raw = payload["v3"].get("records")
        records = ck.json_safe(records_raw) if isinstance(records_raw, Mapping) else {}
        records = {"epochs": [int(x) for x in records.get("epochs", [])],
                   "scene_epochs": [int(x) for x in records.get("scene_epochs", [])]}
        init = payload.get("init")
        if init is None and isinstance(payload.get("v3"), Mapping):
            init = payload["v3"].get("init")
        last_validation = payload.get("validation")
        if last_validation is None and isinstance(payload.get("v3"), Mapping):
            last_validation = payload["v3"].get("validation")
        return TrainState(
            epoch=epoch, next_batch=next_batch, attempts=attempts, updates=updates,
            best=best, stats=ck.json_safe(stats_raw) if isinstance(stats_raw, Mapping) else {},
            init=ck.json_safe(init) if init is not None else None,
            last_validation=ck.json_safe(last_validation) if last_validation is not None else None,
            records=records, plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch)

    def _state_from_manifest(self, manifest: Mapping[str, Any]) -> TrainState:
        completed = ck._int_or_none(manifest.get("completed_epochs")) or 0
        best_epoch = ck._int_or_none(manifest.get("best_epoch"))
        best_validation = ck.json_safe(manifest.get("best_validation")) if manifest.get("best_validation") is not None else None
        last_validation = ck.json_safe(manifest.get("last_validation")) if manifest.get("last_validation") is not None else None
        records_raw = manifest.get("records") if isinstance(manifest.get("records"), Mapping) else {}
        records = {"epochs": list(records_raw.get("epochs") or []),
                   "scene_epochs": list(records_raw.get("epochs") or [])}
        return TrainState(
            epoch=completed, next_batch=0,
            attempts=ck._int_or_none(manifest.get("attempts")) or 0,
            updates=ck._int_or_none(manifest.get("updates")) or 0,
            best={"epoch": best_epoch, "validation": best_validation},
            stats=ck.json_safe(manifest.get("stats")) if isinstance(manifest.get("stats"), Mapping) else {},
            init=ck.json_safe(manifest.get("init")) if manifest.get("init") is not None else None,
            last_validation=last_validation, records=records,
            plan_epochs=self.plan_epochs, formal_last_epoch=self.formal_last_epoch)

    def _restore_payload(self, payload: Mapping[str, Any], state: TrainState, *, model: Any,
                         optimizer: Any, scheduler: Any, scaler: Any) -> None:
        if model is None:
            raise CheckpointError("恢复训练需要传入 model")
        if optimizer is None or scheduler is None:
            raise CheckpointError("恢复训练需要传入 optimizer 与 scheduler")
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, Mapping) or not state_dict:
            raise CheckpointError("resume 缺少 state_dict")
        saved_scaler = payload.get("scaler")
        if (saved_scaler is None) != (scaler is None):
            raise ResumeMismatchError("检查点的 AMP/scaler 状态与当前协议不一致（enable_amp 变了？）")
        base = getattr(model, "module", model)
        try:
            base.load_state_dict(ck.strip_module_prefix(state_dict), strict=True)
        except Exception as error:  # noqa: BLE001
            raise CheckpointError(f"恢复模型权重失败：{type(error).__name__}: {error}") from error
        if not isinstance(payload.get("optimizer"), Mapping) or not isinstance(payload.get("scheduler"), Mapping):
            raise CheckpointError("resume 缺少 optimizer/scheduler 状态")
        try:
            optimizer.load_state_dict(payload["optimizer"])
            scheduler.load_state_dict(payload["scheduler"])
            if scaler is not None:
                scaler.load_state_dict(saved_scaler)
        except Exception as error:  # noqa: BLE001
            raise CheckpointError(f"恢复优化器/调度器/AMP 状态失败：{type(error).__name__}: {error}") from error
        rng_by_rank = payload.get("rng_by_rank")
        rng_state = None
        if isinstance(rng_by_rank, Mapping) and str(self.rank) in rng_by_rank:
            rng_state = rng_by_rank[str(self.rank)]
        elif self.rank == 0 and ck._is_rng_state(payload.get("rng")):
            rng_state = payload["rng"]
        elif self.world == 1 and ck._is_rng_state(payload.get("rng")):
            rng_state = payload["rng"]
        if rng_state is None:
            raise CheckpointError(f"resume 缺少 rank {self.rank} 的 RNG 状态，无法恢复随机流")
        try:
            ck.restore_rng(rng_state)
        except Exception as error:  # noqa: BLE001
            raise CheckpointError(f"恢复 RNG 状态失败：{type(error).__name__}: {error}") from error
        self.state = state.copy()

    def _load_resume_payload(self, *, model: Any = None, optimizer: Any = None,
                             scheduler: Any = None, scaler: Any = None,
                             restore: bool = True) -> tuple[dict[str, Any], TrainState]:
        payload = ck.read_checkpoint(self.resume_path)
        ck.verify_resume_identity(payload, self.identity, self.protocol,
                                  plan_epochs=self.plan_epochs,
                                  formal_last_epoch=self.formal_last_epoch,
                                  total_epochs=self.total_epochs)
        state = self._state_from_payload(payload)
        if restore:
            self._restore_payload(payload, state, model=model, optimizer=optimizer,
                                  scheduler=scheduler, scaler=scaler)
        return payload, state

    # ------------------------------------------------------------------ 完成清单
    def _identity_fields(self) -> dict[str, Any]:
        ident = ck.json_safe(dict(self.identity))
        flat = {key: ident.get(key) for key in ck.IDENTITY_MATCH_FIELDS}
        flat["seed_name"] = ident.get("seed_name")
        flat["static_id"] = ident.get("static_id")
        flat["stage_index"] = ident.get("stage_index")
        flat["identity"] = ident
        return flat

    def _completion_base(self, *, status: str, full: bool, state: TrainState | None) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "schema": ck.SCHEMA_COMPLETION,
            "status": status,
            **self._identity_fields(),
            "plan_epochs": self.plan_epochs,
            "formal_last_epoch": self.formal_last_epoch,
            "total_epochs": self.total_epochs,
            "full_protocol": bool(full),
            "completed_epochs": state.epoch if state is not None else None,
            "attempts": state.attempts if state is not None else None,
            "updates": state.updates if state is not None else None,
            "init": state.init if state is not None else None,
            "stats": state.stats if state is not None else None,
        }
        return manifest

    def _build_manifest(self, state: TrainState, *, full: bool) -> dict[str, Any]:
        status = "completed" if full else "completed_short_run"
        manifest = self._completion_base(status=status, full=full, state=state)
        best_payload = ck.read_checkpoint(self.best_path)
        best_meta = ck.weight_metadata(best_payload)
        best_hash = ck.state_dict_sha256(best_payload["state_dict"])
        roles: dict[str, Any] = {
            "best": {"file": f"model/{ck.BEST_FILENAME}", "role": ck.ROLE_BEST,
                     "epoch": best_meta.get("epoch"), "validation": ck.json_safe(best_meta.get("validation")),
                     "weight_hash": best_hash}
        }
        last_meta = None
        if full:
            last_payload = ck.read_checkpoint(self.last_path)
            last_meta = ck.weight_metadata(last_payload)
            last_hash = ck.state_dict_sha256(last_payload["state_dict"])
            roles["last"] = {"file": f"model/{ck.LAST_FILENAME}", "role": ck.ROLE_LAST,
                             "epoch": last_meta.get("epoch"),
                             "validation": ck.json_safe(last_meta.get("validation")),
                             "weight_hash": last_hash}
        manifest.update({
            "best_epoch": best_meta.get("epoch"),
            "best_validation": ck.json_safe(best_meta.get("validation")),
            "best_weight": f"model/{ck.BEST_FILENAME}",
            "best_weight_hash": best_hash,
            "last_epoch": last_meta.get("epoch") if last_meta is not None else None,
            "last_validation": ck.json_safe(last_meta.get("validation")) if last_meta is not None else None,
            "last_weight": f"model/{ck.LAST_FILENAME}" if full else None,
            "last_weight_hash": ck.state_dict_sha256(last_payload["state_dict"]) if full else None,
            "roles": roles,
            "required_roles": [ck.ROLE_BEST, ck.ROLE_LAST] if full else [ck.ROLE_BEST],
            "records": {"epochs_csv": "epochs.csv", "scene_confusion": "scene_confusion.npz",
                        "epochs": list(range(1, state.epoch + 1)), "verified": True},
            "resume_path": f"model/{ck.RESUME_FILENAME}",
            "resume_kept": not full,
            "resume_deleted": bool(full),
            "problems": [],
        })
        return manifest

    @staticmethod
    def _strip_time(payload: Mapping[str, Any] | None) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            return {}
        return {key: value for key, value in payload.items() if key != "completed_at"}

    def _block(self, problems: Sequence[str], state: TrainState | None) -> FinalizeResult:
        """标记待修复：写 ``completion.json: repair_needed``，保留唯一 resume 与其他文件。"""
        clean = _dedup([str(item) for item in problems if item])
        full = self._is_full_run()
        manifest = self._completion_base(status="repair_needed", full=full, state=state)
        manifest.update({
            "best_epoch": state.best.get("epoch") if state is not None and isinstance(state.best, Mapping) else None,
            "best_validation": ck.json_safe(state.best.get("validation")) if state is not None and isinstance(state.best, Mapping) else None,
            "last_epoch": self.formal_last_epoch if (full and state is not None and state.epoch == self.formal_last_epoch) else None,
            "roles": {},
            "resume_kept": self.resume_path.is_file(),
            "resume_deleted": False,
            "problems": clean,
        })
        existing = None
        try:
            existing = ck.read_completion(self.output_dir)
        except CheckpointError:
            existing = None
        if self._strip_time(existing) != manifest:
            ck.atomic_write_json(self.completion_path, manifest)
        return FinalizeResult(ok=False, status="repair_needed", problems=clean,
                              kept_resume=self.resume_path.is_file(), already_completed=False,
                              manifest=manifest, state=state.copy() if state is not None else None)

    def _finalize_from_completion(self, completion: Mapping[str, Any], *, full_requested: bool) -> FinalizeResult:
        """resume 已不在时，仅凭已写完成清单与落盘权重/记录做只读复核（并清理残留 resume）。"""
        status = completion.get("status")
        problems: list[str] = []
        identity_problems = ck.check_identity_matches(completion, self.identity)
        if identity_problems:
            raise ResumeMismatchError("completion.json 身份与当前协议不一致：" + "；".join(identity_problems))
        if status not in ("completed", "completed_short_run"):
            return self._block([f"completion.json status={status!r} 不是完成状态"], None)
        state = self._state_from_manifest(completion)
        completed = state.epoch
        if completion.get("schema") != ck.SCHEMA_COMPLETION:
            problems.append(f"completion.json schema={completion.get('schema')!r} 非法")
        roles_info = completion.get("roles") if isinstance(completion.get("roles"), Mapping) else {}
        required = [ck.ROLE_BEST, ck.ROLE_LAST] if status == "completed" else [ck.ROLE_BEST]
        if status == "completed" and completed != self.formal_last_epoch:
            problems.append(f"completion.json status=completed 但 completed_epochs={completed} != {self.formal_last_epoch}")
        if status == "completed" and completion.get("full_protocol") is not True:
            problems.append("completion.json status=completed 但 full_protocol 不为 true")
        for role in required:
            info = roles_info.get(role)
            if not isinstance(info, Mapping):
                problems.append(f"completion.json 缺少 role={role} 登记")
                continue
            path = self.best_path if role == ck.ROLE_BEST else self.last_path
            expected_epoch = info.get("epoch")
            if role == ck.ROLE_LAST and ck._int_or_none(expected_epoch) != self.formal_last_epoch:
                problems.append(f"model_last.pth 登记 epoch={expected_epoch!r} 不是正式第 {self.formal_last_epoch} 轮")
            expected_hash = info.get("weight_hash")
            if expected_hash != completion.get(f"{role}_weight_hash"):
                problems.append(f"completion.json role={role} 的 weight_hash 与顶层不一致")
            problems.extend(self._check_weight_file(
                path, role, expected_epoch, info.get("validation"), expected_hash=expected_hash))
        if status == "completed_short_run" and self.last_path.is_file():
            problems.append("短跑不应存在正式 model_last.pth")
        problems.extend(self._verify_records(completed))
        if problems:
            return self._block(_dedup(problems), state)
        kept = self.resume_path.is_file()
        deleted = False
        if status == "completed":
            if self.resume_path.is_file():
                try:
                    self.resume_path.unlink()
                    deleted = True
                    kept = False
                except OSError as error:
                    problems.append(f"删除已完成 run 的残留 resume 失败：{error}")
        self.state = state
        return FinalizeResult(ok=True, status=status, problems=problems, kept_resume=kept,
                              already_completed=True, manifest=dict(completion), state=state,
                              resume_deleted=deleted)

    # ------------------------------------------------------------------ finalize
    def finalize(self) -> FinalizeResult:
        """校验并收尾（仅 rank 0 落盘；非 rank 0 返回 ``status='not_rank0'``，不要据此判失败）。

        - 正式完整 run：best 与 last（真实第 50 轮）均可读且身份/epoch/validation/weight_hash
          一致、CSV 1..50 各一行、场景矩阵 1..50 齐 → 写 ``completion.json`` → 删除 resume。
        - 短跑（total < 50）：只验 best，不要求/不允许 last；status=completed_short_run，保留 resume。
        - 任何缺失/不一致：写 ``completion.json: repair_needed``，保留 resume 与所有既有产
          物，不做替代；可修复后重复调用。可幂等重复调用，不重复写 CSV。
        """
        if self.rank != 0:
            return FinalizeResult(ok=False, status="not_rank0", problems=["仅 rank 0 执行 finalize"],
                                  kept_resume=self.resume_path.is_file(), state=self.state.copy())
        return self._finalize_rank0()

    def _finalize_rank0(self) -> FinalizeResult:
        full = self._is_full_run()
        completion: dict[str, Any] | None = None
        completion_error: str | None = None
        try:
            completion = ck.read_completion(self.output_dir)
        except CheckpointError as error:
            completion_error = str(error)
        resume_exists = self.resume_path.is_file()
        payload: dict[str, Any] | None = None
        resume_error: str | None = None
        if resume_exists:
            try:
                payload = ck.read_checkpoint(self.resume_path)
                ck.verify_resume_identity(payload, self.identity, self.protocol,
                                          plan_epochs=self.plan_epochs,
                                          formal_last_epoch=self.formal_last_epoch,
                                          total_epochs=self.total_epochs)
            except ResumeMismatchError:
                raise
            except CheckpointError as error:
                payload = None
                resume_error = str(error)
        if payload is None:
            if completion is not None and completion.get("status") in ("completed", "completed_short_run"):
                return self._finalize_from_completion(completion, full_requested=full)
            problems: list[str] = []
            if resume_exists:
                problems.append(f"model_resume.pth 不可读、损坏或不是可核验的 V3 恢复点：{resume_error}")
            else:
                problems.append("model_resume.pth 缺失，无法核验或重建权重；保留现有文件待修复，不标记完成")
            if completion_error:
                problems.append(completion_error)
            if completion is not None and completion.get("problems"):
                problems.extend(str(item) for item in completion["problems"])
            return self._block(_dedup(problems), None)

        try:
            state = self._state_from_payload(payload)
        except CheckpointError as error:
            return self._block([f"model_resume.pth 进度字段损坏：{error}"], None)

        problems: list[str] = []
        if state.next_batch != 0:
            problems.append(f"model_resume.pth next_batch={state.next_batch} 非轮末边界，不能收尾")
        if state.epoch != self.total_epochs:
            problems.append(f"model_resume.pth 已完成 {state.epoch} 轮，未达到本次 total_epochs={self.total_epochs}")
        if state.updates <= 0:
            problems.append("updates=0：没有任何有效参数更新，不能标记完成")
        if state.init is None:
            problems.append("model_resume.pth 缺少初始化元数据 init")
        best_epoch = state.best.get("epoch") if isinstance(state.best, Mapping) else None
        best_validation = state.best.get("validation") if isinstance(state.best, Mapping) else None
        if best_epoch is None or not isinstance(best_validation, Mapping):
            problems.append("model_resume.pth 缺少最佳权重记录（不能标记完成）")
        else:
            try:
                self._metric_of(best_validation)
            except CheckpointError as error:
                problems.append(f"最佳验证记录非法：{error}")
            if not 1 <= int(best_epoch) <= state.epoch:
                problems.append(f"最佳轮次 best.epoch={best_epoch} 超出已完成轮次 1..{state.epoch}")
        if full and not isinstance(state.last_validation, Mapping):
            problems.append(f"model_resume.pth 缺少第 {self.formal_last_epoch} 轮验证记录")
        if not full and self.last_path.is_file():
            problems.append("短跑/未达正式末轮不应存在 model_last.pth（不得伪造正式 last）")
        if problems:
            return self._block(_dedup(problems), state)

        # 仅当 resume 是某轮完整边界时才重建缺失派生权重；较早轮 best 不替代。
        problems.extend(self._repair_weights_from_resume(payload, state, full=full))
        if not problems:
            digest = ck.state_dict_sha256(payload["state_dict"])
            resume_hash_for_best = digest if state.epoch == best_epoch else None
            problems.extend(self._check_weight_file(
                self.best_path, ck.ROLE_BEST, best_epoch, best_validation,
                resume_hash=resume_hash_for_best))
            if full:
                problems.extend(self._check_weight_file(
                    self.last_path, ck.ROLE_LAST, self.formal_last_epoch, state.last_validation,
                    resume_hash=digest))
            problems.extend(self._verify_records(state.epoch))
        if problems:
            return self._block(_dedup(problems), state)

        manifest = self._build_manifest(state, full=full)
        existing = completion if isinstance(completion, Mapping) else None
        already = bool(existing is not None and self._strip_time(existing) == manifest)
        if (existing is not None and existing.get("status") == manifest["status"]
                and existing.get("completed_at")):
            manifest["completed_at"] = existing["completed_at"]
        elif not already:
            manifest["completed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not already:
            ck.atomic_write_json(self.completion_path, manifest)
        kept_resume = self.resume_path.is_file()
        resume_deleted = False
        leftovers: list[str] = []
        if full and self.resume_path.is_file():
            # 两角色权重、身份、记录均已核验且完成清单已落盘，才删除唯一 resume。
            try:
                self.resume_path.unlink()
                resume_deleted = True
                kept_resume = False
            except OSError as error:
                leftovers.append(f"删除 resume 失败（完成清单已写，可重试收尾清理）：{error}")
        self.state = state
        return FinalizeResult(ok=True, status=manifest["status"], problems=leftovers,
                              kept_resume=kept_resume, already_completed=already,
                              manifest=manifest, state=state, resume_deleted=resume_deleted)

    # ------------------------------------------------------------------ 启动恢复/收尾
    def resume_or_finalize(self, *, model: Any = None, optimizer: Any = None,
                           scheduler: Any = None, scaler: Any = None) -> ResumeOutcome:
        """启动时调用：返回 fresh / resume / completed / repair_needed。

        - ``action="fresh"``：无任何检查点产物，使用 ``outcome.state``（全新）开始训练。
        - ``action="resume"``：已恢复 model/optimizer/scheduler/scaler/RNG，从
          ``outcome.state.epoch``（下一 0 基 epoch）与 ``next_batch`` 继续；不执行已完成轮。
        - ``action="completed"``：resume 已到末轮（或已有有效完成清单）并已/可收尾；
          不执行第 51 轮；rank0 可用 ``outcome.manifest`` 写 summary/status。
        - ``action="repair_needed"``：缺少唯一 resume/旧 best 等不可自动修复；已写
          ``completion.json: repair_needed``，保留断点，不要继续训练或删文件。

        ``world>1`` 时为集合操作（内部 broadcast rank0 的决定），必须所有 rank 共同调用；
        非 rank0 在 action=resume 时自行从 resume 恢复模型/优化器/RNG。``world==1`` 不触碰分布式。
        """
        if self.world > 1:
            if not ck.torch.distributed.is_available() or not ck.torch.distributed.is_initialized():
                raise CheckpointError("world>1 时 resume_or_finalize 需要已初始化的 torch.distributed")
            decision: dict[str, Any] | None = None
            outcome: ResumeOutcome | None = None
            if self.rank == 0:
                outcome = self._resume_or_finalize_rank0(model=model, optimizer=optimizer,
                                                        scheduler=scheduler, scaler=scaler)
                decision = {"action": outcome.action, "status": outcome.status,
                            "problems": list(outcome.problems), "manifest": outcome.manifest}
            box: list[Any] = [decision]
            ck.torch.distributed.broadcast_object_list(box, src=0)
            decision = box[0]
            if self.rank == 0:
                assert outcome is not None
                return outcome
            action = decision["action"]
            status = decision["status"]
            if action == "resume":
                self._load_resume_payload(model=model, optimizer=optimizer,
                                          scheduler=scheduler, scaler=scaler, restore=True)
                return ResumeOutcome("resume", "resumed", self.state.copy(), [], None)
            if action == "fresh":
                self.state = self._fresh_state()
                return ResumeOutcome("fresh", "fresh", self.state.copy(), [], None)
            manifest = decision.get("manifest")
            if isinstance(manifest, Mapping) and manifest.get("schema") == ck.SCHEMA_COMPLETION:
                # 完成/待修复清单广播到非 rank0，使 outcome.state 与 rank0 一致（只读，不落盘）。
                try:
                    self.state = self._state_from_manifest(manifest)
                except CheckpointError:
                    pass
            return ResumeOutcome(action, status, self.state.copy(),
                                 list(decision.get("problems") or []), manifest)
        return self._resume_or_finalize_rank0(model=model, optimizer=optimizer,
                                              scheduler=scheduler, scaler=scaler)

    def _resume_or_finalize_rank0(self, *, model: Any = None, optimizer: Any = None,
                                  scheduler: Any = None, scaler: Any = None) -> ResumeOutcome:
        completion: dict[str, Any] | None = None
        try:
            completion = ck.read_completion(self.output_dir)
        except CheckpointError as error:
            completion = {"status": "corrupt", "problems": [str(error)]}

        if self.resume_path.is_file():
            payload: dict[str, Any] | None = None
            resume_error: str | None = None
            try:
                payload = ck.read_checkpoint(self.resume_path)
                ck.verify_resume_identity(payload, self.identity, self.protocol,
                                          plan_epochs=self.plan_epochs,
                                          formal_last_epoch=self.formal_last_epoch,
                                          total_epochs=self.total_epochs)
                state = self._state_from_payload(payload)
            except ResumeMismatchError:
                raise
            except CheckpointError as error:
                payload = None
                resume_error = str(error)
            if payload is None:
                if completion is not None and completion.get("status") in ("completed", "completed_short_run"):
                    result = self._finalize_from_completion(completion, full_requested=self._is_full_run())
                    return self._outcome_from_finalize(result)
                result = self._block([f"model_resume.pth 不可读、损坏或不是可核验的 V3 恢复点：{resume_error}"], None)
                return ResumeOutcome("repair_needed", "repair_needed", self._fresh_state(),
                                     result.problems, result.manifest)
            if state.epoch > self.total_epochs:
                raise ResumeMismatchError(
                    f"resume 已完成 {state.epoch} 轮，超过本次 total_epochs={self.total_epochs}（不静默缩短/改协议）")
            if state.epoch == self.total_epochs and state.next_batch == 0:
                result = self._finalize_rank0()
                return self._outcome_from_finalize(result)
            # 需要继续训练：恢复全部状态与随机流。
            self._restore_payload(payload, state, model=model, optimizer=optimizer,
                                  scheduler=scheduler, scaler=scaler)
            # 若 resume 恰处于 best 轮边界而 best 文件缺失/损坏（崩溃在 resume 之后、best 之前），
            # 可由 resume 的真实该轮 state_dict 立即重建；仅此一种合法重建。
            best_epoch = state.best.get("epoch") if isinstance(state.best, Mapping) else None
            best_validation = state.best.get("validation") if isinstance(state.best, Mapping) else None
            if state.next_batch == 0 and best_epoch == state.epoch and isinstance(best_validation, Mapping):
                digest = ck.state_dict_sha256(payload["state_dict"])
                problems = self._check_weight_file(
                    self.best_path, ck.ROLE_BEST, best_epoch, best_validation, resume_hash=digest)
                if problems:
                    rebuilt = ck.build_weight_payload(
                        ck.ROLE_BEST, state_dict=payload["state_dict"], identity=self.identity,
                        protocol=self.protocol, epoch=int(best_epoch), validation=best_validation,
                        init=state.init, weight_hash=digest, plan_epochs=self.plan_epochs,
                        formal_last_epoch=self.formal_last_epoch)
                    ck.atomic_torch_save(rebuilt, self.best_path)
            return ResumeOutcome("resume", "resumed", self.state.copy(), [], None)

        # 没有 resume。
        if completion is not None and completion.get("status") in ("completed", "completed_short_run"):
            result = self._finalize_from_completion(completion, full_requested=self._is_full_run())
            return self._outcome_from_finalize(result)
        if completion is not None and completion.get("status") == "repair_needed":
            problems = [str(item) for item in completion.get("problems") or ["completion.json 标记 repair_needed"]]
            return ResumeOutcome("repair_needed", "repair_needed", self._fresh_state(), problems, completion)
        artifacts: list[str] = []
        for path in (self.best_path, self.last_path, self.epochs_csv, self.scene_path):
            if path.is_file():
                artifacts.append(path.relative_to(self.output_dir).as_posix())
        if (self.output_dir / "scenes").is_dir():
            artifacts.append("scenes/")
        if completion is not None:
            artifacts.append(ck.COMPLETION_FILENAME)
        if artifacts:
            result = self._block(
                ["model_resume.pth 缺失，但输出目录已有检查点产物：" + ", ".join(artifacts) + "；不当作全新训练，保留现场待修复"],
                None)
            return ResumeOutcome("repair_needed", "repair_needed", self._fresh_state(),
                                 result.problems, result.manifest)
        self.state = self._fresh_state()
        return ResumeOutcome("fresh", "fresh", self.state.copy(), [], None)

    def _outcome_from_finalize(self, result: FinalizeResult) -> ResumeOutcome:
        if result.ok:
            return ResumeOutcome("completed", result.status,
                                 result.state.copy() if result.state is not None else self.state.copy(),
                                 list(result.problems), result.manifest)
        return ResumeOutcome("repair_needed", "repair_needed",
                             result.state.copy() if result.state is not None else self._fresh_state(),
                             list(result.problems), result.manifest)

    # ------------------------------------------------------------------ 便捷只读
    def read_completion(self) -> dict[str, Any] | None:
        return ck.read_completion(self.output_dir)


# --------------------------------------------------------------------------- 评测 API 再导出
validate_weight_for_eval = ck.validate_weight_for_eval
load_weight_for_eval = ck.load_weight_for_eval
evaluation_output_dir = ck.evaluation_output_dir
capture_rng = ck.capture_rng
capture_rng_all = ck.capture_rng_all
state_dict_sha256 = ck.state_dict_sha256


__all__ = [
    "CheckpointLifecycle", "TrainState", "ResumeOutcome", "FinalizeResult",
    "CheckpointError", "ResumeMismatchError", "EvalWeightError", "EvalOutputConflictError",
    "validate_weight_for_eval", "load_weight_for_eval", "evaluation_output_dir",
    "capture_rng", "capture_rng_all", "state_dict_sha256",
    "read_epochs_csv",
]
