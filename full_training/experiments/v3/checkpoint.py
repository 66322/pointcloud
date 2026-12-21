"""V3 权重、恢复与评测身份校验的底层工具（纯 torch/CPU 可测，不依赖 pointcept）。

本模块只负责：

- V3 权重文件名约定 ``model_best.pth`` / ``model_last.pth`` / ``model_resume.pth``；
- 原子写（同目录唯一临时文件 + fsync + ``os.replace``）、payload 构造与读取；
- 身份/``protocol_hash``/权重摘要、RNG 捕获与恢复、DDP 模型 ``state_dict`` 提取；
- 评测侧权重校验 ``validate_weight_for_eval`` / ``load_weight_for_eval``；
- 评测输出目录隔离 ``evaluation_output_dir``（``root=run_dir`` 时
  ``<run_dir>/eval/<role>/tta<N>/<condition>/<head>/``，与 ``protocol.eval_output_dir`` 对齐；
  ``root`` 已是 ``.../eval`` 目录时不再重复拼 ``eval``）。

逐轮训练状态机（严格 best、末轮 last、幂等收尾、保留/删除 resume）在
``experiments.v3.train_state``。训练器请始终通过包路径导入，避免与各实验目录下旧
``checkpoint.py`` 同名冲突::

    from experiments.v3 import checkpoint as v3ck
    from experiments.v3 import train_state as v3ts
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import random
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import numpy as np
import torch


# --------------------------------------------------------------------------- 常量
SCHEMA_WEIGHT = "v3_weight_v1"
SCHEMA_RESUME = "v3_resume_v1"
SCHEMA_COMPLETION = "v3_completion_v1"
SCHEMA_EVAL_OUTPUT = "v3_eval_output_v1"

ROLE_BEST = "best"
ROLE_LAST = "last"
ROLE_RESUME = "resume"
FORMAL_ROLES = (ROLE_BEST, ROLE_LAST)

BEST_FILENAME = "model_best.pth"
LAST_FILENAME = "model_last.pth"
RESUME_FILENAME = "model_resume.pth"
COMPLETION_FILENAME = "completion.json"
EVAL_IDENTITY_FILENAME = ".v3_eval_identity.json"

FORMAL_LAST_EPOCH = 50
EXPLORATION_TTA = 1
FINAL_TTA = 10
DEFAULT_METRIC_KEY = "miou_pct"
# 原子写默认在 os.replace 前 fsync 文件与目录（断电持久性）；单元测试可临时关闭以提速，
# 关闭时仍保留“同目录唯一临时文件 + os.replace”的原子替换语义。
FSYNC = True

# 评测侧权重身份必须一致的字段（顺序也是错误信息的顺序）。
IDENTITY_MATCH_FIELDS = (
    "protocol_hash", "run_id", "seed", "model", "treatment", "train_view",
    "slot", "stage", "family", "input_strategy",
)
# 恢复时必须一致的身份字段（slot/stage/family/input_strategy 若任一侧非空也要求一致）。
REQUIRED_IDENTITY_FIELDS = (
    "protocol_hash", "run_id", "seed", "model", "treatment", "train_view",
)
OPTIONAL_IDENTITY_FIELDS = ("slot", "stage", "family", "input_strategy")

# 写进权重/resume 顶层与 v3 字典的元数据键。
META_KEYS = (
    "schema", "role", "epoch", "seed", "seed_name", "model", "family",
    "treatment", "train_view", "input_strategy", "run_id", "slot", "static_id",
    "stage", "stage_index", "protocol_hash", "plan_epochs", "last_epoch",
    "formal_last_epoch", "validation", "init", "weight_hash",
)


# --------------------------------------------------------------------------- 异常
class CheckpointError(RuntimeError):
    """V3 检查点/权重生命周期错误基类。"""


class ResumeMismatchError(CheckpointError):
    """恢复文件与当前协议/身份/进度不匹配（操作错误，不应当作可修复的缺失）。"""


class EvalWeightError(CheckpointError):
    """评测权重校验失败（角色、身份、epoch、TTA、元数据或摘要不一致）。"""


class EvalOutputConflictError(CheckpointError):
    """同名评测输出目录已属于不同身份，拒绝覆盖。"""


# --------------------------------------------------------------------------- 身份与协议哈希
def _protocol_module():
    """优先使用 task-1 的 ``experiments.v3.protocol``；未落盘时返回 None。"""
    for importer in (
        lambda: importlib.import_module(__package__ + ".protocol") if __package__ else None,
        lambda: importlib.import_module("experiments.v3.protocol"),
    ):
        try:
            module = importer()
        except Exception:
            module = None
        if module is not None and hasattr(module, "protocol_hash"):
            return module
    return None


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _fallback_protocol_hash(config: Mapping[str, Any]) -> str:
    """与 ``protocol.protocol_hash`` 相同的约定（task-1 未落盘时的等价兜底）：

    顶层 ``id`` 与整个 ``v3`` 不直接进入 config 部分；只取 v3 稳定科学身份键，
    对 ``{"config": payload, "v3": identity}`` 做 canonical JSON sha256。
    """
    if not isinstance(config, Mapping):
        raise CheckpointError("protocol 必须是字典")
    clone = copy.deepcopy(dict(config))
    clone.pop("id", None)
    v3 = clone.pop("v3", None) or {}
    if not isinstance(v3, Mapping):
        raise CheckpointError("config['v3'] 必须是字典")
    stable_v3_keys = (
        "enabled", "schema", "seed", "seed_name", "model", "group", "family",
        "treatment", "train_view", "input_strategy", "conditions", "plan_epochs",
        "last_epoch", "role_policy", "weights", "eval", "layout", "source_config",
        "source_schema", "protocol_json_sha256", "repository_commit",
    )
    identity = {key: copy.deepcopy(v3.get(key)) for key in stable_v3_keys}
    return hashlib.sha256(_canonical_bytes({"config": clone, "v3": identity})).hexdigest()


def compute_protocol_hash(protocol: Mapping[str, Any]) -> str:
    """计算 V3 有效配置的 ``protocol_hash``（存在 task-1 实现时直接调用其实现）。"""
    module = _protocol_module()
    if module is not None:
        return module.protocol_hash(dict(protocol))
    return _fallback_protocol_hash(protocol)


def is_v3_enabled(protocol: Any) -> bool:
    """V3 启用判定：``bool(protocol.get("v3", {}).get("enabled"))``。"""
    return isinstance(protocol, Mapping) and bool((protocol.get("v3") or {}).get("enabled"))


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def identity_from_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """从 V3 有效配置提取规范化身份（优先调用 ``protocol.effective_identity``）。

    返回的字典可直接作为 ``CheckpointLifecycle(identity=...)`` 或
    ``validate_weight_for_eval(identity=...)`` 的输入，并完整存入权重 ``v3.identity``。
    """
    if not isinstance(protocol, Mapping):
        raise CheckpointError("protocol 必须是字典")
    v3 = protocol.get("v3")
    if not isinstance(v3, Mapping) or not v3.get("enabled"):
        raise CheckpointError("不是启用的 V3 有效配置（缺少 v3.enabled=true）")
    inner = protocol.get("protocol") if isinstance(protocol.get("protocol"), Mapping) else {}
    values = protocol.get("values") if isinstance(protocol.get("values"), Mapping) else {}
    eval_section = protocol.get("eval") if isinstance(protocol.get("eval"), Mapping) else {}
    role_policy = v3.get("role_policy") if isinstance(v3.get("role_policy"), Mapping) else {}
    if not role_policy and eval_section:
        role_policy = eval_section

    seed = _int_or_none(_first_present(v3.get("seed"), protocol.get("seed"),
                                       inner.get("seed"), values.get("seed")))
    plan_epochs = _int_or_none(_first_present(v3.get("plan_epochs"), inner.get("epochs"),
                                              values.get("epochs"), protocol.get("epochs")))
    last_epoch = _int_or_none(_first_present(v3.get("last_epoch"), role_policy.get("last_epoch"),
                                             eval_section.get("last_epoch")))
    identity: dict[str, Any] = {
        "run_id": _first_present(v3.get("run_id"), protocol.get("run_id"), protocol.get("id")),
        "slot": v3.get("slot"),
        "static_id": v3.get("static_id"),
        "stage": v3.get("stage"),
        "stage_index": v3.get("stage_index"),
        "seed": seed,
        "seed_name": v3.get("seed_name"),
        "model": _first_present(v3.get("model"), protocol.get("model")),
        "family": v3.get("family"),
        "treatment": _first_present(v3.get("treatment"), protocol.get("treatment")),
        "train_view": _first_present(v3.get("train_view"), protocol.get("train_view")),
        "input_strategy": v3.get("input_strategy"),
        "conditions": copy.deepcopy(v3.get("conditions")),
        "plan_epochs": plan_epochs if plan_epochs is not None else FORMAL_LAST_EPOCH,
        "last_epoch": last_epoch if last_epoch is not None else FORMAL_LAST_EPOCH,
        "role_policy": json_safe(role_policy) if role_policy else {},
        "protocol_hash": _first_present(v3.get("protocol_hash"), protocol.get("protocol_hash")),
        "protocol_json_sha256": v3.get("protocol_json_sha256"),
        "source_config": v3.get("source_config"),
        "repository_commit": v3.get("repository_commit"),
        "code_commit": v3.get("code_commit"),
        "upstream_commit": v3.get("upstream_commit"),
        "data_manifest_hash": v3.get("data_manifest_hash"),
        "layout": copy.deepcopy(v3.get("layout")),
    }
    module = _protocol_module()
    if module is not None:
        extractor = getattr(module, "effective_identity", None) or getattr(module, "identity_from_protocol", None)
        if extractor is not None:
            extra = extractor(dict(protocol))
            if isinstance(extra, Mapping):
                for key, value in extra.items():
                    if value is not None:
                        identity[key] = copy.deepcopy(value)
    if not identity.get("protocol_hash"):
        identity["protocol_hash"] = compute_protocol_hash(protocol)
    missing = [key for key in REQUIRED_IDENTITY_FIELDS if identity.get(key) is None]
    if missing:
        raise CheckpointError("V3 协议身份字段缺失：" + ", ".join(missing))
    if isinstance(identity["seed"], bool) or not isinstance(identity["seed"], int):
        raise CheckpointError(f"V3 训练 seed 必须是整数：{identity['seed']!r}")
    return identity


# 与 task-1 的别名对齐。
effective_identity = identity_from_protocol


def normalize_identity(identity: Mapping[str, Any], protocol: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """补全调用方显式给出的身份字典；若同时给 protocol，则核对两者不冲突。"""
    if not isinstance(identity, Mapping):
        raise CheckpointError("identity 必须是字典")
    derived = identity_from_protocol(protocol) if protocol is not None else None
    merged: dict[str, Any] = {}
    if derived is not None:
        merged.update(copy.deepcopy(derived))
    for key, value in identity.items():
        if value is not None or key not in merged:
            merged[key] = copy.deepcopy(value)
    if derived is not None:
        for key in REQUIRED_IDENTITY_FIELDS:
            if identity.get(key) is not None and identity[key] != derived.get(key):
                raise CheckpointError(f"identity.{key}={identity[key]!r} 与协议身份 {derived.get(key)!r} 不一致")
    if not merged.get("protocol_hash"):
        if protocol is None:
            raise CheckpointError("identity 缺少 protocol_hash，且未提供 protocol")
        merged["protocol_hash"] = compute_protocol_hash(protocol)
    merged["seed"] = int(merged["seed"]) if merged.get("seed") is not None else None
    merged.setdefault("plan_epochs", FORMAL_LAST_EPOCH)
    merged.setdefault("last_epoch", FORMAL_LAST_EPOCH)
    if not merged.get("role_policy"):
        merged["role_policy"] = {}
    missing = [key for key in REQUIRED_IDENTITY_FIELDS if merged.get(key) is None]
    if missing:
        raise CheckpointError("身份字段缺失：" + ", ".join(missing))
    return merged


def _policy(protocol: Mapping[str, Any] | None, identity: Mapping[str, Any]) -> dict[str, Any]:
    policy: dict[str, Any] = {}
    if isinstance(protocol, Mapping):
        eval_section = protocol.get("eval")
        if isinstance(eval_section, Mapping):
            policy.update(copy.deepcopy(dict(eval_section)))
        v3 = protocol.get("v3")
        if isinstance(v3, Mapping) and isinstance(v3.get("role_policy"), Mapping):
            policy.update(copy.deepcopy(dict(v3["role_policy"])))
    if isinstance(identity.get("role_policy"), Mapping):
        for key, value in identity["role_policy"].items():
            policy.setdefault(key, copy.deepcopy(value))
    policy.setdefault("roles", [ROLE_LAST, ROLE_BEST])
    policy.setdefault("exploration_tta", EXPLORATION_TTA)
    policy.setdefault("final_tta", FINAL_TTA)
    policy.setdefault("tta10_roles", [ROLE_LAST])
    policy.setdefault("last_epoch", FORMAL_LAST_EPOCH)
    return policy


# --------------------------------------------------------------------------- JSON / 张量辅助
def json_safe(value: Any) -> Any:
    """把 numpy 标量/小数组/标量张量转换成可 JSON 序列化的纯 Python 值。"""
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def model_state_dict(model: Any) -> dict[str, torch.Tensor]:
    """取得裸模型 ``state_dict``：DDP/DataParallel 自动剥 ``.module``。"""
    if model is None:
        raise CheckpointError("缺少 model，无法提取 state_dict")
    base = getattr(model, "module", model)
    if not hasattr(base, "state_dict"):
        raise CheckpointError(f"对象没有 state_dict()：{type(model).__name__}")
    state = base.state_dict()
    if not isinstance(state, Mapping) or not state:
        raise CheckpointError("模型 state_dict 为空")
    return state


# 兼容旧调用名。
state_dict_of = model_state_dict


def strip_module_prefix(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """兼容早期由 DDP 包装器保存的带 ``module.`` 前缀权重。"""
    return {str(name).removeprefix("module."): value for name, value in state_dict.items()}


def state_dict_sha256(payload_or_state: Any) -> str:
    """对 ``state_dict`` 内容做确定性 sha256（键名、dtype、形状、原始字节；与 zip 时间戳无关）。"""
    if isinstance(payload_or_state, Mapping) and isinstance(payload_or_state.get("state_dict"), Mapping):
        state = payload_or_state["state_dict"]
    elif isinstance(payload_or_state, Mapping):
        state = payload_or_state
    else:
        raise CheckpointError("state_dict_sha256 需要 payload 或 state_dict 映射")
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\x00")
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(b"\x00")
            try:
                raw = tensor.numpy().tobytes()
            except (TypeError, RuntimeError):
                raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            digest.update(raw)
        else:
            digest.update(_canonical_bytes(json_safe(value)))
        digest.update(b"\x01")
    return digest.hexdigest()


# --------------------------------------------------------------------------- 原子写 / 读取
def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _temporary_sibling(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(descriptor)
    return Path(name)


def _replace_with_retry(source: Path, target: Path, *, attempts: int = 6) -> None:
    """``os.replace`` 原子替换；Windows 上被索引/杀毒短暂占用时做有限退避重试。"""
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except OSError as error:
            retryable = isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32)
            if not retryable or attempt == attempts - 1:
                raise
            last_error = error
            time.sleep(0.02 * (attempt + 1))
    if last_error is not None:  # pragma: no cover - 循环最后一次必然返回或抛出
        raise last_error


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    """同目录临时文件写入 + fsync + ``os.replace``；失败时清理临时文件，原文件保持不变。"""
    target = Path(path)
    temporary = _temporary_sibling(target)
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            if FSYNC:
                os.fsync(handle.fileno())
        _replace_with_retry(temporary, target)
        if FSYNC:
            _fsync_directory(target.parent)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return target


def atomic_write_text(path: str | os.PathLike[str], text: str) -> Path:
    """UTF-8、不做换行翻译的原子文本写。"""
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> Path:
    text = json.dumps(json_safe(payload), ensure_ascii=False, indent=1) + "\n"
    return atomic_write_text(path, text)


def atomic_torch_save(payload: Any, path: str | os.PathLike[str]) -> Path:
    """原子 ``torch.save``：写中断只会留下已清理的临时文件，不会破坏已有正式文件。"""
    target = Path(path)
    temporary = _temporary_sibling(target)
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            if FSYNC:
                os.fsync(handle.fileno())
        _replace_with_retry(temporary, target)
        if FSYNC:
            _fsync_directory(target.parent)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return target


def read_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
    """从 CPU 读取检查点（``weights_only=False``，兼容 numpy RNG 状态）。"""
    source = Path(path)
    if not source.is_file():
        raise CheckpointError(f"找不到检查点：{source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except Exception as error:  # noqa: BLE001 - 统一转换为 CheckpointError 便于收尾分类
        raise CheckpointError(f"检查点不可读：{source}（{type(error).__name__}: {error}）") from error
    if not isinstance(payload, dict):
        raise CheckpointError(f"检查点内容不是字典：{source}")
    return payload


def load_checkpoint_metadata(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """旧加载器兼容：文件不存在返回 None，否则返回统一元数据。"""
    source = Path(path)
    if not source.is_file():
        return None
    return weight_metadata(read_checkpoint(source))


# --------------------------------------------------------------------------- RNG
def _is_rng_state(value: Any) -> bool:
    return isinstance(value, Mapping) and "torch" in value and "python" in value and "numpy" in value


def capture_rng(rank: int = 0, device: Any = None) -> dict[str, Any]:
    """捕获本 rank 的 python / numpy / torch / (可用时) CUDA RNG 状态。"""
    cuda_state = None
    if torch.cuda.is_available():
        use_cuda = True
        if device is not None:
            try:
                use_cuda = torch.device(device).type == "cuda"
            except (RuntimeError, TypeError, ValueError):
                use_cuda = False
        if use_cuda:
            try:
                cuda_state = torch.cuda.get_rng_state() if device is None else torch.cuda.get_rng_state(device)
            except (RuntimeError, TypeError, ValueError):
                cuda_state = None
    return {
        "rank": int(rank),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
    }


def restore_rng(state: Mapping[str, Any]) -> None:
    """恢复 ``capture_rng`` 得到的状态。"""
    if not _is_rng_state(state):
        raise CheckpointError("RNG 状态格式不完整（需要 python/numpy/torch）")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if torch.is_tensor(torch_state):
        torch_state = torch_state.detach().to("cpu", dtype=torch.uint8)
    torch.set_rng_state(torch_state)
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        if torch.is_tensor(cuda_state):
            cuda_state = cuda_state.detach().to("cpu", dtype=torch.uint8)
        torch.cuda.set_rng_state(cuda_state)


def capture_rng_all(rank: int = 0, world: int = 1, device: Any = None) -> dict[str, dict[str, Any]]:
    """捕获各 rank 的 RNG，返回 ``{"0": state, ...}``。

    ``world > 1`` 时内部调用 ``torch.distributed.all_gather_object``，**必须由所有 rank
    共同调用**；``world == 1`` 不触碰分布式后端，纯 CPU 可直接调用。
    """
    rank = int(rank)
    world = int(world)
    if world < 1 or not 0 <= rank < world:
        raise CheckpointError(f"非法 rank/world：{rank}/{world}")
    local = capture_rng(rank=rank, device=device)
    if world == 1:
        return {str(rank): local}
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise CheckpointError("world>1 但 torch.distributed 尚未初始化，无法收集各 rank RNG")
    gathered: list[Any] = [None] * world
    torch.distributed.all_gather_object(gathered, local)
    return {str(index): item for index, item in enumerate(gathered)}


def _normalize_rng_input(rng: Any, *, rank: int, world: int, strict_world: bool) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """把单 rank 状态或 rank 映射规范化为 ``(top_level_rng, rng_by_rank)``。"""
    if rng is None:
        local = capture_rng(rank=rank)
        return local, {str(rank): local}
    if _is_rng_state(rng):
        return dict(rng), {str(rank): dict(rng)}
    if isinstance(rng, Mapping):
        by_rank = {str(int(key)): value for key, value in rng.items()}
        for key, value in by_rank.items():
            if not _is_rng_state(value):
                raise CheckpointError(f"rng[{key}] 不是完整 RNG 状态")
        if strict_world and world > 1:
            missing_ranks = [str(index) for index in range(world) if str(index) not in by_rank]
            if missing_ranks:
                raise CheckpointError("多卡恢复缺少以下 rank 的 RNG：" + ", ".join(missing_ranks))
        top = by_rank.get("0")
        if top is None:
            top = next(iter(by_rank.values()))
        return top, by_rank
    raise CheckpointError("rng 必须是 RNG 状态字典或 {rank: RNG 状态} 映射")


# --------------------------------------------------------------------------- 权重/resume payload
def _resolve_epoch_settings(identity: Mapping[str, Any], plan_epochs: int | None = None,
                            formal_last_epoch: int | None = None) -> tuple[int, int]:
    plan = _int_or_none(plan_epochs)
    if plan is None:
        plan = _int_or_none(identity.get("plan_epochs")) or FORMAL_LAST_EPOCH
    last = _int_or_none(formal_last_epoch)
    if last is None:
        last = _int_or_none(identity.get("last_epoch")) or FORMAL_LAST_EPOCH
    if plan <= 0 or last <= 0:
        raise CheckpointError(f"非法轮次设置 plan_epochs={plan} formal_last_epoch={last}")
    return plan, last


def _base_meta(identity: Mapping[str, Any], *, role: str, epoch: int, validation: Any,
               init: Any, weight_hash: str | None, plan_epochs: int, formal_last_epoch: int) -> dict[str, Any]:
    ident = json_safe(dict(identity))
    meta: dict[str, Any] = {
        "schema": None,  # 由调用方设置
        "role": role,
        "epoch": int(epoch),
        "seed": ident.get("seed"),
        "seed_name": ident.get("seed_name"),
        "model": ident.get("model"),
        "family": ident.get("family"),
        "treatment": ident.get("treatment"),
        "train_view": ident.get("train_view"),
        "input_strategy": ident.get("input_strategy"),
        "run_id": ident.get("run_id"),
        "slot": ident.get("slot"),
        "static_id": ident.get("static_id"),
        "stage": ident.get("stage"),
        "stage_index": ident.get("stage_index"),
        "protocol_hash": ident.get("protocol_hash"),
        "plan_epochs": int(plan_epochs),
        "last_epoch": int(formal_last_epoch),
        "formal_last_epoch": int(formal_last_epoch),
        "validation": json_safe(validation),
        "init": json_safe(init),
        "weight_hash": weight_hash,
    }
    return meta


def _lab_payload(identity: Mapping[str, Any], protocol: Any) -> dict[str, Any]:
    lab: dict[str, Any] = {
        "run_id": identity.get("run_id"),
        "treatment": identity.get("treatment"),
        "model": identity.get("model"),
        "seed": identity.get("seed"),
        "train_view": identity.get("train_view"),
        "protocol_hash": identity.get("protocol_hash"),
        "protocol": protocol,
    }
    if identity.get("slot") is not None:
        lab["slot"] = identity.get("slot")
    return json_safe(lab)


def build_weight_payload(role: str, *, state_dict: Mapping[str, Any], identity: Mapping[str, Any],
                         protocol: Any = None, epoch: int, validation: Any, init: Any,
                         weight_hash: str | None = None, plan_epochs: int | None = None,
                         formal_last_epoch: int | None = None) -> dict[str, Any]:
    """构造 ``model_best.pth`` / ``model_last.pth`` 的完整 payload。

    顶层保留旧加载器需要的 ``state_dict`` / ``lab`` / ``epoch`` / ``validation`` /
    ``init``，并平铺 V3 身份字段；``v3`` 子字典是同一份元数据 + 完整 identity。
    """
    if role not in FORMAL_ROLES:
        raise CheckpointError(f"权重 role 只能是 best/last：{role!r}")
    ident = normalize_identity(identity, protocol)
    plan, last = _resolve_epoch_settings(ident, plan_epochs, formal_last_epoch)
    epoch = int(epoch)
    if epoch < 1:
        raise CheckpointError(f"权重 epoch 必须 >= 1：{epoch}")
    if role == ROLE_LAST and epoch != last:
        raise CheckpointError(f"model_last.pth 只允许正式第 {last} 轮，收到 epoch={epoch}")
    if init is None:
        raise CheckpointError("权重元数据缺少初始化信息 init（DITR 传 init_info；纯点传 \"random\"）")
    if validation is None:
        raise CheckpointError("权重元数据缺少 validation")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise CheckpointError("state_dict 为空")
    digest = weight_hash or state_dict_sha256(state_dict)
    meta = _base_meta(ident, role=role, epoch=epoch, validation=validation, init=init,
                      weight_hash=digest, plan_epochs=plan, formal_last_epoch=last)
    meta["schema"] = SCHEMA_WEIGHT
    v3 = dict(meta)
    v3.update({"enabled": True, "kind": "weight", "identity": ident})
    payload: dict[str, Any] = {key: meta[key] for key in META_KEYS}
    payload.update({
        "state_dict": state_dict,
        "lab": _lab_payload(ident, protocol if protocol is not None else {}),
        "v3": v3,
    })
    return payload


def build_resume_payload(*, state_dict: Mapping[str, Any], optimizer: Mapping[str, Any] | None,
                         scheduler: Mapping[str, Any] | None, scaler: Mapping[str, Any] | None,
                         identity: Mapping[str, Any], protocol: Any = None, epoch: int,
                         next_batch: int = 0, attempts: int, updates: int, best: Mapping[str, Any],
                         stats: Any = None, records: Any = None, init: Any = None,
                         validation: Any = None, rng: Any = None, rng_by_rank: Any = None,
                         weight_hash: str | None = None, plan_epochs: int | None = None,
                         formal_last_epoch: int | None = None, total_epochs: int | None = None,
                         rank: int = 0, world: int = 1) -> dict[str, Any]:
    """构造 ``model_resume.pth``：旧兼容键 + 完整恢复状态 + V3 元数据/进度。"""
    ident = normalize_identity(identity, protocol)
    plan, last = _resolve_epoch_settings(ident, plan_epochs, formal_last_epoch)
    epoch = int(epoch)
    next_batch = int(next_batch)
    attempts = int(attempts)
    updates = int(updates)
    if not 0 <= epoch <= plan:
        raise CheckpointError(f"resume.epoch={epoch} 超出计划范围 0..{plan}")
    if next_batch < 0:
        raise CheckpointError(f"next_batch 不能为负：{next_batch}")
    if attempts < 0 or updates < 0 or updates > attempts:
        raise CheckpointError(f"非法 attempts/updates：{attempts}/{updates}")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise CheckpointError("resume 缺少模型 state_dict")
    if optimizer is None or scheduler is None:
        raise CheckpointError("resume 必须包含 optimizer 与 scheduler 状态")
    if init is None:
        raise CheckpointError("resume 元数据缺少初始化信息 init")
    if not isinstance(best, Mapping) or "epoch" not in best or "validation" not in best:
        raise CheckpointError("resume.best 必须是 {epoch, validation}")
    if total_epochs is None:
        total_epochs = plan
    total_epochs = int(total_epochs)
    if rng_by_rank is None:
        top_rng, by_rank = _normalize_rng_input(rng, rank=int(rank), world=int(world), strict_world=False)
    else:
        by_rank = {str(int(key)): value for key, value in dict(rng_by_rank).items()}
        for key, value in by_rank.items():
            if not _is_rng_state(value):
                raise CheckpointError(f"rng_by_rank[{key}] 不是完整 RNG 状态")
        top_rng = by_rank.get("0", next(iter(by_rank.values())) if by_rank else rng)
        if top_rng is None:
            top_rng, by_rank = _normalize_rng_input(rng, rank=int(rank), world=int(world), strict_world=False)
    digest = weight_hash or state_dict_sha256(state_dict)
    best_clean = {"epoch": _int_or_none(best.get("epoch")),
                  "validation": json_safe(best.get("validation"))}
    records_clean = json_safe(records) if records is not None else {"epochs": [], "scene_epochs": []}
    stats_clean = json_safe(stats) if stats is not None else {}
    validation_clean = json_safe(validation) if validation is not None else None
    init_clean = json_safe(init)
    meta = _base_meta(ident, role=ROLE_RESUME, epoch=epoch, validation=validation_clean,
                      init=init_clean, weight_hash=digest, plan_epochs=plan, formal_last_epoch=last)
    meta["schema"] = SCHEMA_RESUME
    progress = {
        "epoch": epoch, "next_batch": next_batch, "attempts": attempts, "updates": updates,
        "amp_skipped": attempts - updates, "records": records_clean,
        "best_epoch": best_clean.get("epoch"),
    }
    v3 = dict(meta)
    v3.update({
        "enabled": True, "kind": "resume", "identity": ident, "best": best_clean,
        "stats": stats_clean, "records": records_clean, "progress": progress,
        "next_batch": next_batch, "total_epochs": total_epochs,
        "rng_ranks": sorted(by_rank, key=lambda item: int(item)),
    })
    payload: dict[str, Any] = {key: meta[key] for key in META_KEYS}
    payload.update({
        "state_dict": state_dict,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "epoch": epoch,
        "next_batch": next_batch,
        "attempts": attempts,
        "updates": updates,
        "best": best_clean,
        "stats": stats_clean,
        "records": records_clean,
        "rng": top_rng,
        "rng_by_rank": by_rank,
        "lab": _lab_payload(ident, protocol if protocol is not None else {}),
        "v3": v3,
    })
    return payload


def weight_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    """从权重/resume payload 统一读取元数据（顶层优先，回退 ``v3``）。"""
    if not isinstance(payload, Mapping):
        raise CheckpointError("检查点 payload 必须是字典")
    v3 = payload.get("v3") if isinstance(payload.get("v3"), Mapping) else {}
    meta: dict[str, Any] = {}
    for key in META_KEYS + ("next_batch", "attempts", "updates", "best", "stats", "records", "total_epochs"):
        if key in payload and payload[key] is not None:
            meta[key] = payload[key]
        elif key in v3 and v3[key] is not None:
            meta[key] = v3[key]
    # lab 回退（兼容旧 best/resume payload 没有顶层 V3 字段的情况）。
    lab = payload.get("lab") if isinstance(payload.get("lab"), Mapping) else {}
    for key in ("run_id", "treatment", "protocol_hash", "seed", "model", "train_view", "slot"):
        if meta.get(key) is None and lab.get(key) is not None:
            meta[key] = lab[key]
    if meta.get("run_id") is None:
        meta["run_id"] = lab.get("run_id") or lab.get("id")
    if meta.get("protocol_hash") is None and isinstance(lab.get("protocol"), Mapping):
        meta["protocol_hash"] = lab["protocol"].get("v3", {}).get("protocol_hash") if isinstance(lab["protocol"].get("v3"), Mapping) else None
    meta["identity"] = copy.deepcopy(v3.get("identity")) if isinstance(v3.get("identity"), Mapping) else None
    meta["v3"] = v3
    return meta


def _meta_value(meta: Mapping[str, Any], key: str) -> Any:
    value = meta.get(key)
    if value is None:
        identity = meta.get("identity")
        if isinstance(identity, Mapping):
            value = identity.get(key)
    return value


def check_identity_matches(actual: Mapping[str, Any], expected: Mapping[str, Any], *,
                           fields: Sequence[str] = IDENTITY_MATCH_FIELDS) -> list[str]:
    """返回身份不一致的问题列表（空列表表示一致）。"""
    problems: list[str] = []
    for key in fields:
        want = _meta_value(expected, key) if key in ("slot", "stage", "family", "input_strategy") else expected.get(key)
        got = _meta_value(actual, key)
        if key in ("slot", "stage", "family", "input_strategy"):
            # 可选字段：期望侧非空时要求实际存在且一致；期望侧为空时只要求实际不出现冲突（忽略）。
            if want is None:
                continue
        else:
            if want is None:
                if key in REQUIRED_IDENTITY_FIELDS:
                    problems.append(f"期望身份缺少 {key}")
                continue
        if got is None:
            problems.append(f"权重缺少身份字段 {key}")
        else:
            mismatch = str(got) != str(want) if key in ("seed", "stage_index") else got != want
            if mismatch:
                problems.append(f"身份 {key} 不一致：权重={got!r}，期望={want!r}")
    return problems


def verify_resume_identity(payload: Mapping[str, Any], identity: Mapping[str, Any],
                           protocol: Mapping[str, Any] | None = None, *,
                           plan_epochs: int | None = None,
                           formal_last_epoch: int | None = None,
                           total_epochs: int | None = None) -> dict[str, Any]:
    """恢复前校验 resume 身份、完整训练协议与进度设置；不一致抛 ``ResumeMismatchError``。"""
    meta = weight_metadata(payload)
    if payload.get("schema") != SCHEMA_RESUME or meta.get("role") != ROLE_RESUME:
        raise ResumeMismatchError(
            f"不是 V3 resume 文件：schema={payload.get('schema')!r} role={meta.get('role')!r}")
    problems = check_identity_matches(meta, identity)
    if problems:
        raise ResumeMismatchError("恢复检查点与当前身份不一致：" + "；".join(problems))
    stored_plan = _int_or_none(meta.get("plan_epochs"))
    stored_last = _int_or_none(meta.get("formal_last_epoch") or meta.get("last_epoch"))
    if plan_epochs is not None and stored_plan is not None and stored_plan != int(plan_epochs):
        raise ResumeMismatchError(f"恢复检查点 plan_epochs={stored_plan} 与当前 {plan_epochs} 不一致")
    if formal_last_epoch is not None and stored_last is not None and stored_last != int(formal_last_epoch):
        raise ResumeMismatchError(f"恢复检查点 formal_last_epoch={stored_last} 与当前 {formal_last_epoch} 不一致")
    v3 = payload.get("v3") if isinstance(payload.get("v3"), Mapping) else {}
    stored_total = _int_or_none(v3.get("total_epochs"))
    if total_epochs is not None and stored_total is not None and int(total_epochs) < stored_total:
        # 不允许缩短已保存的训练长度（如完整 50 轮 run 被 --epochs 10 截断）；但从短跑观察
        # （total_epochs=10，无正式 last）延长到完整 50 轮继续训练是允许的。
        raise ResumeMismatchError(
            f"恢复检查点已保存 total_epochs={stored_total}，当前 total_epochs={total_epochs} 更短；不静默缩短训练长度")
    lab = payload.get("lab") if isinstance(payload.get("lab"), Mapping) else {}
    stored_protocol = lab.get("protocol")
    if protocol is not None and isinstance(stored_protocol, Mapping) and stored_protocol:
        if _canonical_bytes(json_safe(stored_protocol)) != _canonical_bytes(json_safe(protocol)):
            raise ResumeMismatchError("恢复检查点保存的完整训练协议与当前协议不一致（不静默改协议）")
    return meta


# --------------------------------------------------------------------------- 低层保存函数（旧风格调用）
def save_best(path: str | os.PathLike[str], model: Any = None, *, protocol: Mapping[str, Any] | None = None,
              identity: Mapping[str, Any] | None = None, epoch: int, validation: Any,
              init: Any = None, state_dict: Mapping[str, Any] | None = None, rank: int = 0,
              plan_epochs: int | None = None, formal_last_epoch: int | None = None) -> bool:
    """写 ``model_best.pth``（只含权重与元数据，不含 optimizer）。仅 rank 0 落盘。

    本函数不判定是否“严格提高”；训练器请用 ``CheckpointLifecycle.commit_epoch`` 或
    ``lifecycle.save_best``。
    """
    ident = normalize_identity(identity, protocol) if identity is not None else identity_from_protocol(protocol)
    plan, last = _resolve_epoch_settings(ident, plan_epochs, formal_last_epoch)
    if not 1 <= int(epoch) <= plan:
        raise CheckpointError(f"best epoch={epoch} 超出 1..{plan}")
    if init is None:
        raise CheckpointError("权重元数据缺少初始化信息 init")
    if int(rank) != 0:
        return False
    tensors = state_dict if state_dict is not None else model_state_dict(model)
    payload = build_weight_payload(ROLE_BEST, state_dict=tensors, identity=ident, protocol=protocol,
                                   epoch=epoch, validation=validation, init=init,
                                   plan_epochs=plan, formal_last_epoch=last)
    atomic_torch_save(payload, path)
    return True


def save_last(path: str | os.PathLike[str], model: Any = None, *, protocol: Mapping[str, Any] | None = None,
              identity: Mapping[str, Any] | None = None, epoch: int, validation: Any,
              init: Any = None, state_dict: Mapping[str, Any] | None = None, rank: int = 0,
              plan_epochs: int | None = None, formal_last_epoch: int | None = None,
              total_epochs: int | None = None) -> bool:
    """写 ``model_last.pth``。只允许正式完整训练的真实末轮（V3 为第 50 轮）落盘。

    短跑（total < formal_last）、probe 或非末轮调用一律抛 ``CheckpointError``，绝不复制
    其他轮 best 充当 last。仅 rank 0 落盘。
    """
    ident = normalize_identity(identity, protocol) if identity is not None else identity_from_protocol(protocol)
    plan, last = _resolve_epoch_settings(ident, plan_epochs, formal_last_epoch)
    total = plan if total_epochs is None else int(total_epochs)
    if not (int(epoch) == last == plan == total):
        raise CheckpointError(
            f"model_last.pth 只允许正式完整训练的第 {last} 轮（plan={plan} total={total}），收到 epoch={epoch}")
    if init is None:
        raise CheckpointError("权重元数据缺少初始化信息 init")
    if int(rank) != 0:
        return False
    tensors = state_dict if state_dict is not None else model_state_dict(model)
    payload = build_weight_payload(ROLE_LAST, state_dict=tensors, identity=ident, protocol=protocol,
                                   epoch=epoch, validation=validation, init=init,
                                   plan_epochs=plan, formal_last_epoch=last)
    atomic_torch_save(payload, path)
    return True


def save_resume(path: str | os.PathLike[str], model: Any = None, optimizer: Any = None,
                scheduler: Any = None, scaler: Any = None, *, protocol: Mapping[str, Any] | None = None,
                identity: Mapping[str, Any] | None = None, epoch: int, next_batch: int = 0,
                attempts: int, updates: int, best: Mapping[str, Any], rng: Any = None,
                rng_by_rank: Any = None, stats: Any = None, records: Any = None, init: Any = None,
                validation: Any = None, state_dict: Mapping[str, Any] | None = None, rank: int = 0,
                plan_epochs: int | None = None, formal_last_epoch: int | None = None,
                total_epochs: int | None = None) -> bool:
    """低层写 ``model_resume.pth``（含模型/优化器/调度器/AMP/进度/RNG/最佳/统计进度）。仅 rank 0 落盘。"""
    ident = normalize_identity(identity, protocol) if identity is not None else identity_from_protocol(protocol)
    plan, last = _resolve_epoch_settings(ident, plan_epochs, formal_last_epoch)
    if int(rank) != 0:
        return False
    if optimizer is None or scheduler is None:
        raise CheckpointError("resume 必须提供 optimizer 与 scheduler")
    tensors = state_dict if state_dict is not None else model_state_dict(model)
    payload = build_resume_payload(
        state_dict=tensors, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
        scaler=scaler.state_dict() if scaler is not None else None,
        identity=ident, protocol=protocol, epoch=epoch, next_batch=next_batch,
        attempts=attempts, updates=updates, best=best, stats=stats, records=records,
        init=init, validation=validation, rng=rng, rng_by_rank=rng_by_rank,
        plan_epochs=plan, formal_last_epoch=last, total_epochs=total_epochs, rank=rank,
    )
    atomic_torch_save(payload, path)
    return True


# --------------------------------------------------------------------------- 评测：权重校验
def _resolve_expected_identity(protocol: Mapping[str, Any] | None, identity: Mapping[str, Any] | None) -> dict[str, Any]:
    try:
        if identity is not None:
            expected = normalize_identity(identity, protocol)
            if protocol is not None:
                derived = identity_from_protocol(protocol)
                problems = check_identity_matches(expected, derived)
                if problems:
                    raise EvalWeightError("评测期望身份与协议不一致：" + "；".join(problems))
            return expected
        if protocol is None:
            raise EvalWeightError("validate_weight_for_eval 需要 V3 protocol 或 identity")
        return identity_from_protocol(protocol)
    except EvalWeightError:
        raise
    except CheckpointError as error:
        raise EvalWeightError(f"评测协议/期望身份非法：{error}") from error


def _completion_for_weight(weight_path: Path | None) -> tuple[dict[str, Any] | None, Path | None]:
    if weight_path is None:
        return None, None
    path = weight_path.resolve() if weight_path.exists() else weight_path
    if path.parent.name != "model":
        return None, None
    completion_path = path.parent.parent / COMPLETION_FILENAME
    if not completion_path.is_file():
        return None, completion_path
    try:
        payload = json.loads(completion_path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        raise EvalWeightError(f"completion.json 不可读：{completion_path}（{error}）") from error
    if not isinstance(payload, dict):
        raise EvalWeightError(f"completion.json 内容不是字典：{completion_path}")
    return payload, completion_path


def _validate_weight_internal(weight: Any, role: Any, protocol: Mapping[str, Any] | None,
                              identity: Mapping[str, Any] | None, *, expected_epoch: Any = None,
                              tta: Any = None, metric_key: str = DEFAULT_METRIC_KEY,
                              require_completion_ok: bool = True) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    if role not in FORMAL_ROLES:
        raise EvalWeightError(f"评测只允许 role=best|last，收到 {role!r}（resume 不得用于正式评测）")
    expected = _resolve_expected_identity(protocol, identity)
    policy = _policy(protocol, expected)
    allowed_roles = list(policy.get("roles") or [ROLE_LAST, ROLE_BEST])
    if role not in allowed_roles:
        raise EvalWeightError(f"role={role} 不在协议允许的评测角色 {allowed_roles} 中")

    # ---- TTA：必须显式给出实际增强次数，并按角色策略校验。
    if tta is None:
        raise EvalWeightError("必须显式给出实际评测 tta（探索=1，终评=10；禁止依赖旧默认值）")
    if isinstance(tta, bool) or not isinstance(tta, (int, np.integer)):
        raise EvalWeightError(f"tta 必须是整数：{tta!r}")
    tta = int(tta)
    exploration_tta = int(policy.get("exploration_tta", EXPLORATION_TTA))
    final_tta = int(policy.get("final_tta", FINAL_TTA))
    allowed_ttas = {exploration_tta, final_tta}
    if tta not in allowed_ttas:
        raise EvalWeightError(f"tta={tta} 不在协议允许值 {sorted(allowed_ttas)} 中")
    tta10_roles = list(policy.get("tta10_roles") or [ROLE_LAST])
    if final_tta != exploration_tta and tta == final_tta and role not in tta10_roles:
        raise EvalWeightError(f"role={role} 不允许 tta={tta}（协议只允许 {tta10_roles} 使用该 TTA）")

    # ---- 读取权重（路径或已加载 payload）。
    weight_path: Path | None = None
    if isinstance(weight, (str, os.PathLike)):
        weight_path = Path(weight)
        if not weight_path.is_file():
            raise EvalWeightError(f"找不到评测权重：{weight_path}")
        try:
            payload = read_checkpoint(weight_path)
        except CheckpointError as error:
            raise EvalWeightError(str(error)) from error
    elif isinstance(weight, Mapping):
        payload = dict(weight)
    else:
        raise EvalWeightError("weight 必须是权重路径或已加载 payload 字典")

    meta = weight_metadata(payload)
    # ---- 角色/类型：角色不匹配立即失败。
    schema = payload.get("schema", meta.get("schema"))
    actual_role = payload.get("role", meta.get("role"))
    if schema == SCHEMA_RESUME or actual_role == ROLE_RESUME:
        raise EvalWeightError("这是 resume 文件，不是可评测权重（role 不匹配）")
    if schema != SCHEMA_WEIGHT:
        raise EvalWeightError(f"不是 V3 权重文件（schema={schema!r}）")
    if actual_role != role:
        raise EvalWeightError(f"权重角色不匹配：文件 role={actual_role!r}，请求 role={role!r}")
    v3 = meta.get("v3") or {}
    if isinstance(v3, Mapping) and v3.get("role") not in (None, role):
        raise EvalWeightError(f"权重 v3.role={v3.get('role')!r} 与顶层 role={role!r} 不一致")
    if not isinstance(payload.get("state_dict"), Mapping) or not payload["state_dict"]:
        raise EvalWeightError("权重缺少 state_dict")

    # ---- 身份：role / seed / protocol_hash / treatment / train_view / run_id / slot 等。
    problems = check_identity_matches(meta, expected)
    if problems:
        raise EvalWeightError("权重身份与评测协议不一致：" + "；".join(problems))

    # ---- 元数据必填项与自洽性。
    validation = meta.get("validation")
    if not isinstance(validation, Mapping):
        raise EvalWeightError("权重缺少 validation 元数据")
    metric = validation.get(metric_key)
    if isinstance(metric, bool) or not isinstance(metric, (int, float, np.integer, np.floating)):
        raise EvalWeightError(f"权重 validation.{metric_key} 缺失或非数值：{metric!r}")
    if not np.isfinite(float(metric)):
        raise EvalWeightError(f"权重 validation.{metric_key} 非有限：{metric!r}")
    init = meta.get("init")
    if init is None:
        raise EvalWeightError("权重缺少初始化元数据 init")
    recorded_hash = meta.get("weight_hash")
    if not recorded_hash:
        raise EvalWeightError("权重缺少 weight_hash 元数据")
    computed_hash = state_dict_sha256(payload["state_dict"])
    if recorded_hash != computed_hash:
        raise EvalWeightError(f"权重内容与 weight_hash 不一致（文件可能损坏或被替换）：{weight_path}")
    last_epoch = int(policy.get("last_epoch") or _meta_value(expected, "last_epoch") or FORMAL_LAST_EPOCH)
    actual_epoch = _int_or_none(meta.get("epoch"))
    if actual_epoch is None or actual_epoch < 1:
        raise EvalWeightError(f"权重 epoch 非法：{meta.get('epoch')!r}")
    if actual_epoch > last_epoch:
        raise EvalWeightError(f"权重 epoch={actual_epoch} 超过正式末轮 {last_epoch}")
    if tta == final_tta and final_tta != exploration_tta and role not in tta10_roles:
        raise EvalWeightError(f"role={role} 不允许 tta={tta}")

    # ---- epoch 与 completion 状态：last 必须是真实第 50 轮；best 必须与记录一致。
    completion, completion_path = _completion_for_weight(weight_path)
    completion_status = completion.get("status") if isinstance(completion, Mapping) else None
    if completion is not None and require_completion_ok:
        if completion_status == "repair_needed":
            raise EvalWeightError(f"completion.json 标记 repair_needed，训练未完成收尾，权重不可用于评测：{completion_path}")
        if completion_status not in ("completed", "completed_short_run"):
            raise EvalWeightError(f"completion.json status={completion_status!r} 不是可评测的完成状态：{completion_path}")
        if completion_status == "completed_short_run" and role == ROLE_LAST:
            raise EvalWeightError("短跑/未完成正式第 50 轮，没有正式 last 权重可评")
        c_problems = check_identity_matches(completion, expected)
        if c_problems:
            raise EvalWeightError("completion.json 身份与评测协议不一致：" + "；".join(c_problems))
        roles_info = completion.get("roles") if isinstance(completion.get("roles"), Mapping) else {}
        if role not in roles_info:
            raise EvalWeightError(f"completion.json 未登记 role={role} 权重，不可评测")
        info = roles_info[role]
        if info.get("epoch") != actual_epoch:
            raise EvalWeightError(f"权重 epoch={actual_epoch} 与 completion 登记 epoch={info.get('epoch')} 不一致")
        if info.get("weight_hash") != computed_hash:
            raise EvalWeightError("权重 weight_hash 与 completion 登记不一致（权重被替换或收尾记录不一致）")
        c_validation = info.get("validation")
        if c_validation is not None and json_safe(c_validation) != json_safe(validation):
            raise EvalWeightError("权重 validation 与 completion 登记不一致")
        if role == ROLE_LAST and actual_epoch != last_epoch:
            raise EvalWeightError(f"last 权重 epoch={actual_epoch} 不是正式第 {last_epoch} 轮")
        if expected_epoch is None:
            expected_epoch = actual_epoch
    else:
        if role == ROLE_LAST and actual_epoch != last_epoch:
            raise EvalWeightError(f"last 权重 epoch={actual_epoch} 不是正式第 {last_epoch} 轮")

    if expected_epoch is not None:
        wanted = _int_or_none(expected_epoch)
        if wanted is None:
            raise EvalWeightError(f"expected_epoch 非法：{expected_epoch!r}")
        if actual_epoch != wanted:
            raise EvalWeightError(f"权重 epoch={actual_epoch} 与评测期望 epoch={wanted} 不一致")
        if role == ROLE_LAST and wanted != last_epoch:
            raise EvalWeightError(f"last 评测期望 epoch 必须为正式第 {last_epoch} 轮，收到 {wanted}")
    elif role == ROLE_LAST:
        expected_epoch = last_epoch

    report = {
        "schema": SCHEMA_WEIGHT,
        "role": role,
        "epoch": actual_epoch,
        "expected_epoch": _int_or_none(expected_epoch) if expected_epoch is not None else actual_epoch,
        "seed": _meta_value(meta, "seed"),
        "seed_name": _meta_value(meta, "seed_name"),
        "model": _meta_value(meta, "model"),
        "family": _meta_value(meta, "family"),
        "treatment": _meta_value(meta, "treatment"),
        "train_view": _meta_value(meta, "train_view"),
        "input_strategy": _meta_value(meta, "input_strategy"),
        "protocol_hash": _meta_value(meta, "protocol_hash"),
        "run_id": _meta_value(meta, "run_id"),
        "slot": _meta_value(meta, "slot"),
        "stage": _meta_value(meta, "stage"),
        "tta": tta,
        "validation": json_safe(validation),
        "init": json_safe(init),
        "weight_hash": computed_hash,
        "weight": str(weight_path) if weight_path is not None else None,
        "completion_status": completion_status,
        "completion_path": str(completion_path) if completion is not None and completion_path is not None else None,
    }
    return payload, report, weight_path


def validate_weight_for_eval(weight: Any, role: str, protocol: Mapping[str, Any] | None = None, *,
                             expected_epoch: Any = None, tta: Any = None,
                             identity: Mapping[str, Any] | None = None,
                             metric_key: str = DEFAULT_METRIC_KEY,
                             require_completion_ok: bool = True) -> dict[str, Any]:
    """评测前校验权重并返回可写入回执的 JSON 元数据。

    - ``weight``：``model_best.pth`` / ``model_last.pth`` 路径，或已加载的 payload；
    - ``role``：只允许 ``best`` / ``last``，角色不匹配即失败；resume 永远拒绝；
    - ``protocol``：V3 有效配置（用于提取身份与 TTA/角色策略），或显式 ``identity``；
    - ``expected_epoch``：期望轮次；best 不传时优先取同 run ``completion.json`` 的登记，
      没有 completion 时只要求 1..50 且 validation 有限；last 必须等于正式第 50 轮；
    - ``tta``：必须显式给出实际评测增强次数；只允许 1（探索）或 10（终评），且
      ``tta=10`` 只允许协议 ``tta10_roles`` 中的角色（V3 默认仅 last）。

    角色、seed、protocol_hash、treatment、train_view、run_id/slot、epoch、tta、
    validation/init/weight_hash 以及 completion 登记任一不符都会抛
    ``EvalWeightError``。返回字典不含张量，可直接用于回执。
    """
    _, report, _ = _validate_weight_internal(
        weight, role, protocol, identity, expected_epoch=expected_epoch, tta=tta,
        metric_key=metric_key, require_completion_ok=require_completion_ok)
    return report


def load_weight_for_eval(weight: Any, role: str, protocol: Mapping[str, Any] | None = None, *,
                         expected_epoch: Any = None, tta: Any = None,
                         identity: Mapping[str, Any] | None = None,
                         metric_key: str = DEFAULT_METRIC_KEY,
                         require_completion_ok: bool = True) -> dict[str, Any]:
    """同 ``validate_weight_for_eval`` 校验，但返回完整 payload（含 ``state_dict``）供加载模型。"""
    payload, _, _ = _validate_weight_internal(
        weight, role, protocol, identity, expected_epoch=expected_epoch, tta=tta,
        metric_key=metric_key, require_completion_ok=require_completion_ok)
    return payload


def load_weight_for_eval_with_report(weight: Any, role: str,
                                     protocol: Mapping[str, Any] | None = None, *,
                                     expected_epoch: Any = None, tta: Any = None,
                                     identity: Mapping[str, Any] | None = None,
                                     metric_key: str = DEFAULT_METRIC_KEY,
                                     require_completion_ok: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """校验一次并同时返回 ``(payload, report)``；评测入口用它避免对同一大权重反复读盘/哈希。"""
    payload, report, _ = _validate_weight_internal(
        weight, role, protocol, identity, expected_epoch=expected_epoch, tta=tta,
        metric_key=metric_key, require_completion_ok=require_completion_ok)
    return payload, report


# --------------------------------------------------------------------------- 评测：输出目录隔离
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _safe_segment(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or not _SAFE_SEGMENT.match(value):
        raise CheckpointError(f"评测路径段 {name}={value!r} 非法（只允许字母/数字/._-，且不得含路径分隔符或 ..）")
    if ".." in value:
        raise CheckpointError(f"评测路径段 {name}={value!r} 不得包含 ..")
    return value


def evaluation_output_dir(root: str | os.PathLike[str], *, run_id: str, role: str, tta: int,
                          condition: str, head: str, epoch: int | None = None,
                          protocol_hash: str | None = None, weight_hash: str | None = None,
                          create: bool = True) -> Path:
    """返回隔离评测目录 ``<run_dir>/eval/<role>/tta<1|10>/<condition>/<head>/``。

    - ``root`` 是 run 目录（如 ``runs/v3/<run_id>``），目录布局与 task-1
      ``protocol.eval_output_dir(run_dir, ...)`` 完全一致：在其下追加 ``eval/``。
      若传入的 ``root`` 本身已以 ``eval`` 结尾（如训练/评测 CLI 的
      ``--out runs/v3/<run_id>/eval``），则直接以它为评测根，不再重复拼 ``eval``。
      ``run_id`` 不拼进路径，只用于身份 marker、安全校验与可选冲突检查（不重复拼 run_id）。
    - role 只允许 ``best|last``（resume 拒绝）；tta 只允许 1 或 10；段名做路径穿越校验；
    - ``create=True`` 时创建目录并在其中写 ``.v3_eval_identity.json``；若目录已存在：
      同身份（路径字段 + 已提供的 epoch/protocol_hash/weight_hash）幂等复用；身份不同
      或目录非空但没有本模块身份标记时抛 ``EvalOutputConflictError``，不覆盖已有结果。
    - 可选冲突检查：``root`` 为 run 目录且其 ``completion.json`` 存在时，核对其
      ``run_id`` 与传入 ``run_id`` 一致；不一致抛 ``EvalOutputConflictError``。
    """
    run_id = _safe_segment("run_id", run_id)
    if role not in FORMAL_ROLES:
        raise CheckpointError(f"评测输出 role 只允许 best|last，收到 {role!r}")
    if isinstance(tta, bool) or not isinstance(tta, (int, np.integer)) or int(tta) not in (EXPLORATION_TTA, FINAL_TTA):
        raise CheckpointError(f"评测输出 tta 只允许 1 或 10，收到 {tta!r}")
    tta = int(tta)
    condition = _safe_segment("condition", condition)
    head = _safe_segment("head", head)
    if epoch is not None:
        epoch = int(epoch)
        if epoch < 1:
            raise CheckpointError(f"评测输出 epoch 非法：{epoch}")
    identity = {
        "schema": SCHEMA_EVAL_OUTPUT,
        "run_id": run_id,
        "role": role,
        "tta": tta,
        "condition": condition,
        "head": head,
        "epoch": epoch,
        "protocol_hash": protocol_hash,
        "weight_hash": weight_hash,
    }
    root_path = Path(root)
    eval_root = root_path if root_path.name == "eval" else root_path / "eval"
    if eval_root is not root_path:
        completion_file = root_path / COMPLETION_FILENAME
        if completion_file.is_file():
            try:
                completion = json.loads(completion_file.read_text(encoding="utf-8"))
            except Exception as error:  # noqa: BLE001
                raise EvalOutputConflictError(f"run 目录完成清单不可读，无法核对 run_id：{completion_file}（{error}）") from error
            if isinstance(completion, Mapping):
                recorded = completion.get("run_id")
                if recorded is None and isinstance(completion.get("identity"), Mapping):
                    recorded = completion["identity"].get("run_id")
                if recorded is not None and str(recorded) != run_id:
                    raise EvalOutputConflictError(
                        f"run 目录 {root_path} 属于 run_id={recorded!r}，与传入 run_id={run_id!r} 不一致")
    path = eval_root / role / f"tta{tta}" / condition / head
    if not create:
        return path
    marker = path / EVAL_IDENTITY_FILENAME
    if path.exists() and not path.is_dir():
        raise EvalOutputConflictError(f"评测输出路径已存在但不是目录：{path}")
    if path.is_dir():
        if marker.is_file():
            try:
                stored = json.loads(marker.read_text(encoding="utf-8"))
            except Exception as error:  # noqa: BLE001
                raise EvalOutputConflictError(f"评测目录身份标记不可读，拒绝覆盖：{marker}（{error}）") from error
            if not isinstance(stored, dict):
                raise EvalOutputConflictError(f"评测目录身份标记格式错误，拒绝覆盖：{marker}")
            nested = stored.get("identity") if isinstance(stored.get("identity"), Mapping) else stored
            for key in ("run_id", "role", "tta", "condition", "head"):
                if nested.get(key) != identity[key]:
                    raise EvalOutputConflictError(
                        f"评测目录身份冲突：{path} 已属于 {key}={nested.get(key)!r}，本次为 {identity[key]!r}")
            merged = dict(nested)
            conflict = False
            for key in ("epoch", "protocol_hash", "weight_hash"):
                old, new = nested.get(key), identity.get(key)
                if old is not None and new is not None and old != new:
                    raise EvalOutputConflictError(
                        f"评测目录身份冲突：{path} 已登记 {key}={old!r}，本次为 {new!r}（禁止覆盖已有权重轮次结果）")
                if old is None and new is not None:
                    merged[key] = new
            if merged != nested:
                atomic_write_json(marker, {"schema": SCHEMA_EVAL_OUTPUT, "identity": merged})
            return path
        existing = list(path.iterdir())
        if existing:
            raise EvalOutputConflictError(
                f"评测目录已存在且非空，但没有本模块身份标记，拒绝覆盖：{path}")
    path.mkdir(parents=True, exist_ok=True)
    atomic_write_json(marker, {"schema": SCHEMA_EVAL_OUTPUT, "identity": identity})
    return path


# --------------------------------------------------------------------------- 只读辅助
def completion_path_for(output_dir: str | os.PathLike[str]) -> Path:
    return Path(output_dir) / COMPLETION_FILENAME


def read_completion(output_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
    """读取 ``completion.json``；不存在返回 None，内容损坏抛 ``CheckpointError``。"""
    path = completion_path_for(output_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        raise CheckpointError(f"completion.json 不可读：{path}（{error}）") from error
    if not isinstance(payload, dict):
        raise CheckpointError(f"completion.json 内容不是字典：{path}")
    return payload
