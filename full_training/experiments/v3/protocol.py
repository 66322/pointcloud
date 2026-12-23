"""V3 身份、名额登记与协议契约（纯标准库，不依赖 torch / 上游 pointcept）。

职责（task-1）：

- ``load_protocol()`` 读取随附的 ``v3_protocol.json``（只读实验契约，不能直接当训练配置）；
- ``load_slots()`` 读取 ``slots.json``（13 个登记名额、模型/组别/treatment/train_view/
  输入策略/种子白名单/触发与锁定要求）；
- ``validate_slot(...)`` 按登记名额校验一次启动/续训请求：s1/s2 白名单、模型、treatment、
  train_view、input_strategy、触发证据、锁定候选、预算上限（第九次探索、未触发占位、
  超员复核/前视、从头重开另占位）；
- ``protocol_hash(config)`` / ``verify_config_protocol_hash(config)`` /
  ``effective_identity(config)`` 供 checkpoint、trainer、evaluator 共用同一身份与哈希；
- ``weight_path`` / ``eval_output_dir`` / ``validate_eval_request`` 给出 V3 双权重与
  ``eval/<role>/tta<1|10>/<condition>/<head>/`` 输出布局。

旧配置没有 ``v3`` 键，``is_v3_enabled(config)`` 为 False；旧入口默认行为不变。
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # full_training/
V3_DIR = Path(__file__).resolve().parent            # full_training/experiments/v3/
PROTOCOL_PATH = V3_DIR / "v3_protocol.json"
SLOTS_PATH = V3_DIR / "slots.json"

EFFECTIVE_SCHEMA = "three_branch_v3_effective_config_v1"
DEFAULT_RUN_ROOT = ROOT / "runs" / "v3"
DEFAULT_CONFIG_DIR = DEFAULT_RUN_ROOT / "configs"

EXPLORATION_SLOTS = tuple(f"E{index:02d}" for index in range(1, 9))
CONFIRMATION_SLOTS = ("C01", "C02", "C03")
PERMANENT_SLOTS = ("V01", "V02")
FORMAL_SLOTS = EXPLORATION_SLOTS + CONFIRMATION_SLOTS + PERMANENT_SLOTS

TRAIN_VIEWS = ("six", "only_front", "none")
INPUT_STRATEGIES = ("six_view", "only_front", "point_only", "camera_dropout")
ROLES = ("last", "best")
TTA_VALUES = (1, 10)

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ProtocolError(ValueError):
    """V3 协议/名额/身份校验失败。CLI 捕获后以非零退出码结束。"""


# ---------------------------------------------------------------- 读取与哈希
def load_protocol(path=None):
    """读取 ``v3_protocol.json``；schema 不匹配直接报错。"""
    source = Path(path) if path is not None else PROTOCOL_PATH
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProtocolError(f"找不到 V3 协议契约：{source}") from error
    except json.JSONDecodeError as error:
        raise ProtocolError(f"V3 协议契约不是合法 JSON：{source}：{error}") from error
    if not isinstance(payload, dict) or payload.get("schema") != "three_branch_plan_v3.0":
        raise ProtocolError(f"V3 协议契约 schema 不是 three_branch_plan_v3.0：{source}")
    return payload


def protocol_json_sha256(path=None):
    """随附 ``v3_protocol.json`` 原始字节的 sha256（hex）。"""
    source = Path(path) if path is not None else PROTOCOL_PATH
    return hashlib.sha256(source.read_bytes()).hexdigest()


def load_slots(path=None):
    """读取 ``slots.json`` 名额登记表。"""
    source = Path(path) if path is not None else SLOTS_PATH
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProtocolError(f"找不到 V3 名额登记表：{source}") from error
    except json.JSONDecodeError as error:
        raise ProtocolError(f"V3 名额登记表不是合法 JSON：{source}：{error}") from error
    if not isinstance(payload, dict) or payload.get("schema") != "three_branch_v3_slots_v1":
        raise ProtocolError(f"V3 名额登记表 schema 不是 three_branch_v3_slots_v1：{source}")
    return payload


def canonical_json_bytes(payload):
    """哈希用 canonical JSON：键排序、无多余空白、UTF-8、非 ASCII 保留。"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256_canonical(payload):
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# 被 protocol_hash 纳入的 v3 稳定身份键；run/环境相关键不参与哈希。
_HASH_STABLE_V3_KEYS = (
    "enabled", "schema", "seed", "seed_name", "model", "group", "family",
    "treatment", "train_view", "input_strategy", "conditions", "plan_epochs",
    "last_epoch", "role_policy", "weights", "eval", "layout", "source_config",
    "source_schema", "protocol_json_sha256", "repository_commit",
)
# 明确排除（run-scoped / 运行后可注入的来源信息）。
HASH_EXCLUDED_V3_KEYS = (
    "protocol_hash", "run_id", "slot", "static_id", "stage", "stage_index",
    "batch", "phase", "code_commit", "upstream_commit", "data_manifest_hash",
    "config_status", "notes",
)


def is_v3_enabled(config):
    """V3 启用判定：``config["v3"]["enabled"] is True``；旧配置无 v3 键为 False。"""
    return isinstance(config, dict) and (config.get("v3") or {}).get("enabled") is True


def protocol_hash(config):
    """有效配置的 V3 protocol_hash（canonical JSON sha256，64 位 hex）。

    覆盖完整有效配置（顶层 protocol/eval/fusion/treatments/image 等科学字段）以及
    v3 稳定身份（model/family/treatment/seed/train_view/input_strategy/conditions/
    role_policy/layout/source_config/protocol_json_sha256 等）；
    **排除** run-scoped 字段：顶层 ``id``（= run_id）、``v3.run_id``、``v3.slot``、
    ``v3.static_id``、``v3.stage``、``v3.stage_index``、``v3.protocol_hash``、
    以及运行期才注入的 ``code_commit/upstream_commit/data_manifest_hash``。
    同一协议换 run_id / 换输出目录 / 重生成配置，哈希不变；改 seed、视野、treatment、
    条件、布局或任一科学字段，哈希改变。
    """
    if not isinstance(config, dict):
        raise ProtocolError("protocol_hash 需要完整有效配置 dict")
    payload = copy.deepcopy(config)
    v3 = payload.pop("v3", None) or {}
    if not isinstance(v3, dict):
        raise ProtocolError("config['v3'] 必须是 dict")
    payload.pop("id", None)
    identity = {key: copy.deepcopy(v3.get(key)) for key in _HASH_STABLE_V3_KEYS}
    return sha256_canonical({"config": payload, "v3": identity})


def verify_config_protocol_hash(config):
    """核对 ``config["v3"]["protocol_hash"]`` 与重算值；返回 hash，不匹配抛 ProtocolError。"""
    if not is_v3_enabled(config):
        raise ProtocolError("不是启用的 V3 有效配置（v3.enabled 不为 true）")
    stored = config["v3"].get("protocol_hash")
    actual = protocol_hash(config)
    if not stored:
        raise ProtocolError("V3 配置缺少 v3.protocol_hash")
    if stored != actual:
        raise ProtocolError(
            f"V3 protocol_hash 不匹配：记录 {stored}，重算 {actual}（配置被改写或哈希规则不一致）")
    return actual


def effective_identity(config):
    """从有效配置提取 V3 身份字典（供 manifest / 权重元数据 / 评测核对共用）。

    别名 ``identity_from_protocol``。若配置启用了 V3 但 hash 不匹配则抛 ProtocolError。
    """
    if not is_v3_enabled(config):
        raise ProtocolError("配置未启用 V3（缺少 v3.enabled=true）")
    verify_config_protocol_hash(config)
    v3 = config["v3"]
    identity = {key: copy.deepcopy(v3.get(key)) for key in (
        "enabled", "schema", "slot", "static_id", "run_id", "stage", "stage_index",
        "batch", "phase", "seed", "seed_name", "model", "group", "family",
        "treatment", "train_view", "input_strategy", "conditions", "plan_epochs",
        "last_epoch", "role_policy", "weights", "eval", "layout", "protocol_hash",
        "protocol_json_sha256", "source_config", "source_schema",
        "repository_commit", "code_commit", "upstream_commit",
        "data_manifest_hash", "config_status",
    )}
    identity["run_id"] = identity.get("run_id") or config.get("id")
    identity["static_id"] = identity.get("static_id") or identity.get("slot")
    return identity


# 供其他模块按常见命名调用，避免两套哈希。
identity_from_protocol = effective_identity
compute_protocol_hash = protocol_hash


# ---------------------------------------------------------------- 角色/权重/评测布局
def role_policy(protocol=None):
    """V3 角色策略（由 v3_protocol.json 的 eval/budget 派生，写入有效配置 v3.role_policy）。"""
    protocol = protocol or load_protocol()
    evaluation = protocol["eval"]
    budget = protocol["budget"]
    return {
        "primary": evaluation["primary"],
        "secondary": evaluation["secondary"],
        "best_metric": evaluation["best_metric"],
        "tie": evaluation["tie"],
        "last_epoch": int(evaluation["last_epoch"]),
        "roles": list(evaluation["roles"]),
        "exploration_tta": int(evaluation["exploration_tta"]),
        "final_tta": int(evaluation["final_tta"]),
        "tta10_roles": list(evaluation["tta10_roles"]),
        "tta10_slots": list(evaluation["tta10_slots"]),
        "retain_last_for_role_comparison": True,
        "exact_resume_new_slot": bool(budget["exact_resume_new_slot"]),
        "rerun_from_scratch_new_slot": bool(budget["rerun_from_scratch_new_slot"]),
        "weights": {
            "last": "model/model_last.pth",
            "best": "model/model_best.pth",
            "resume": "model/model_resume.pth",
        },
        "eval_output_layout": "eval/<role>/tta<1或10>/<condition>/<head>/",
        "note": (
            "主指标固定第 50 轮 last 的单次原点评分；best 同角色同口径复评；严禁挑高。"
            "探索 TTA=1 显式恒等；TTA=10 只用于指定 last（tta10_slots）。"
            "实际 TTA 以 evaluate 显式 --tta 参数为准，V3 默认 1；旧 eval.tta=10 声明不再沿用。"
        ),
    }


def weight_path(run_dir, role):
    """V3 权重路径：<run_dir>/model/model_last.pth | model_best.pth。"""
    if role not in ROLES:
        raise ProtocolError(f"权重角色只允许 {ROLES}，收到 {role!r}")
    return Path(run_dir) / "model" / f"model_{role}.pth"


def eval_output_dir(run_dir, role, tta, condition, head="fused"):
    """V3 评测输出目录：<run_dir>/eval/<role>/tta<1|10>/<condition>/<head>/。"""
    if role not in ROLES:
        raise ProtocolError(f"评测角色只允许 {ROLES}，收到 {role!r}")
    if int(tta) not in TTA_VALUES:
        raise ProtocolError(f"V3 TTA 只允许 1 或 10，收到 {tta!r}")
    if not condition or "/" in str(condition) or "\\" in str(condition):
        raise ProtocolError(f"非法 condition：{condition!r}")
    if not head or "/" in str(head) or "\\" in str(head):
        raise ProtocolError(f"非法 output head：{head!r}")
    return Path(run_dir) / "eval" / role / f"tta{int(tta)}" / str(condition) / str(head)


def validate_eval_request(registration, *, role, tta, condition):
    """按登记身份校验 role/tta/condition；返回规范化 dict。

    - role ∈ last/best；
    - tta=1：两角色；tta=10：仅 role_policy.tta10_roles（last）；
    - condition 必须是该登记身份允许的评测条件（六路三工况；永久前视 only_front/none；
      纯点仅 none）。
    """
    if role not in ROLES:
        raise ProtocolError(f"评测角色只允许 {ROLES}，收到 {role!r}")
    try:
        tta_value = int(tta)
    except (TypeError, ValueError) as error:
        raise ProtocolError(f"TTA 必须是 1 或 10，收到 {tta!r}") from error
    if tta_value not in TTA_VALUES:
        raise ProtocolError(f"V3 TTA 只允许 1 或 10，收到 {tta!r}")
    policy = registration.get("role_policy") or role_policy()
    if role not in policy["roles"]:
        raise ProtocolError(f"角色 {role!r} 不在登记角色 {policy['roles']}")
    if tta_value == 10 and role not in policy["tta10_roles"]:
        raise ProtocolError(
            f"TTA=10 只允许角色 {policy['tta10_roles']}；拒绝 role={role!r}"
            "（探索/普通评测必须显式 --tta 1，不能误用旧 best 默认 10-TTA）")
    if tta_value == 10 and registration.get("train_view") == "only_front" and condition != "only_front":
        raise ProtocolError(
            "永久前视专训（V01/V02）的 TTA=10 只补实际前视 only_front；"
            f"拒绝 condition={condition!r}")
    allowed = list(registration.get("eval_conditions") or [])
    if condition not in allowed:
        raise ProtocolError(
            f"登记身份 {registration.get('slot')}/{registration.get('model')}"
            f"（train_view={registration.get('train_view')}）允许的评测条件为 {allowed}，"
            f"拒绝 condition={condition!r}")
    return {"role": role, "tta": tta_value, "condition": condition,
            "weight": f"model/model_{role}.pth"}


# ---------------------------------------------------------------- 登记表自检
def verify_registry(protocol=None, registry=None):
    """核对 slots.json 与 v3_protocol.json 一致、登记结构完整；返回摘要 dict。"""
    protocol = protocol or load_protocol()
    registry = registry or load_slots()
    errors = []
    seeds = {"s1": protocol["train"]["s1"], "s2": protocol["train"]["s2"]}
    if registry.get("seeds") != seeds:
        errors.append(f"slots.seeds={registry.get('seeds')} 与协议 train.s1/s2={seeds} 不一致")
    if registry.get("protocol_schema") != protocol["schema"]:
        errors.append("slots.protocol_schema 与协议 schema 不一致")
    families = registry.get("families") or {}
    models = registry.get("models") or {}
    slots = registry.get("slots") or {}
    if tuple(slots) != FORMAL_SLOTS:
        errors.append(f"登记名额必须恰为 {FORMAL_SLOTS}，实际 {tuple(slots)}")
    budget = protocol["budget"]
    counts = {phase: sum(1 for slot in slots.values() if slot.get("phase") == phase)
              for phase in ("exploration", "confirmation", "permanent_front")}
    expected_counts = {"exploration": budget["exploration_max"],
                       "confirmation": budget["confirmation_slots"],
                       "permanent_front": budget["permanent_front_slots"]}
    if counts != expected_counts:
        errors.append(f"名额计数 {counts} 与预算 {expected_counts} 不一致")
    if sum(counts.values()) != budget["max_full_starts"]:
        errors.append("名额总数与 budget.max_full_starts 不一致")
    if protocol["budget"]["allow_untriggered_fill"]:
        errors.append("协议 budget.allow_untriggered_fill=true 与 V3 未触发不补规则冲突")
    for family, spec in families.items():
        for key in ("trainer", "evaluator", "base_config"):
            if not (ROOT / spec[key]).is_file():
                errors.append(f"family {family} 的 {key} 不存在：{ROOT / spec[key]}")
        if spec.get("launcher") not in ("torchrun", "python"):
            errors.append(f"family {family} launcher 非法：{spec.get('launcher')}")
    for name, spec in models.items():
        if spec.get("family") not in families:
            errors.append(f"model {name} 引用了未知 family {spec.get('family')}")
        elif spec.get("group") != families[spec["family"]].get("group"):
            errors.append(
                f"model {name} group={spec.get('group')!r} 与入口 family "
                f"{spec['family']} 的 group={families[spec['family']].get('group')!r} 不一致"
                "（group 是入口组别，方法名放 model/treatment/conditions）")
        if spec.get("train_view") not in TRAIN_VIEWS:
            errors.append(f"model {name} train_view 非法：{spec.get('train_view')}")
        if spec.get("input_strategy") not in INPUT_STRATEGIES:
            errors.append(f"model {name} input_strategy 非法：{spec.get('input_strategy')}")
        if not isinstance(spec.get("conditions"), list):
            errors.append(f"model {name} conditions 必须是 list")
    for slot, spec in slots.items():
        phase = spec.get("phase")
        if phase not in ("exploration", "confirmation", "permanent_front"):
            errors.append(f"slot {slot} phase 非法：{phase}")
        names = [entry.get("model") for entry in spec.get("allowed") or []]
        if not names:
            errors.append(f"slot {slot} 没有登记 allowed 模型")
        for entry in spec.get("allowed") or []:
            name = entry.get("model")
            if name not in models:
                errors.append(f"slot {slot} 引用了未登记模型 {name}")
                continue
            base = models[name]
            train_view = entry.get("train_view", base["train_view"])
            input_strategy = entry.get("input_strategy", base["input_strategy"])
            if train_view not in TRAIN_VIEWS:
                errors.append(f"slot {slot}/{name} train_view 非法：{train_view}")
            if input_strategy not in INPUT_STRATEGIES:
                errors.append(f"slot {slot}/{name} input_strategy 非法：{input_strategy}")
            if train_view == "none" and base["family"] != "ptv3_base":
                errors.append(f"slot {slot}/{name} 仅纯点可 train_view=none")
            if base["family"] == "ptv3_base" and (train_view != "none" or input_strategy != "point_only"):
                errors.append(f"slot {slot}/{name} 纯点必须 train_view=none/input_strategy=point_only")
            if entry.get("treatment") is not None and entry["treatment"] != base["treatment"]:
                errors.append(f"slot {slot}/{name} treatment 覆盖与模型登记冲突")
        allowed_seeds = spec.get("seeds") or []
        if not allowed_seeds or any(name not in seeds for name in allowed_seeds):
            errors.append(f"slot {slot} seeds 非法：{allowed_seeds}")
        if spec.get("seed") not in allowed_seeds:
            errors.append(f"slot {slot} 默认 seed 不在 seeds 白名单")
        if phase == "exploration" and allowed_seeds != ["s1"]:
            errors.append(f"探索位 {slot} 只允许 s1")
        if slot in ("C01", "C02") and allowed_seeds != ["s2"]:
            errors.append(f"{slot} 只允许 s2")
        if slot in ("C03", "V01", "V02") and allowed_seeds != ["s1"]:
            errors.append(f"{slot} 只允许 s1")
        if spec.get("requires_trigger") and not spec.get("trigger_rule"):
            errors.append(f"slot {slot} requires_trigger 但缺 trigger_rule")
        if slot in ("C02", "V02") and not spec.get("requires_lock"):
            errors.append(f"{slot} 必须 requires_lock")
    if errors:
        raise ProtocolError("slots.json 登记自检失败：\n- " + "\n- ".join(errors))
    return {"slots": list(slots), "models": list(models), "families": list(families),
            "counts": counts, "protocol_json_sha256": protocol_json_sha256()}


# ---------------------------------------------------------------- 校验辅助
def validate_run_id(run_id):
    """run_id 用于配置文件名与运行目录；只允许字母数字开头 + [A-Za-z0-9._-]，<=128 字符。"""
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise ProtocolError(
            f"run_id 非法：{run_id!r}；必须以字母或数字开头，只含字母/数字/._-，长度 1..128，"
            "且不能包含路径分隔符或 '..'")
    if ".." in run_id:
        raise ProtocolError(f"run_id 非法：{run_id!r} 不能包含 '..'")
    return run_id


def _seed_value(protocol, seed):
    """把 int 或 's1'/'s2' 解析为 (seed_name, seed_value)；非法种子报错。"""
    seeds = {"s1": int(protocol["train"]["s1"]), "s2": int(protocol["train"]["s2"])}
    if isinstance(seed, str):
        if seed not in seeds:
            raise ProtocolError(f"非法种子名 {seed!r}；只允许 s1/s2")
        return seed, seeds[seed]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ProtocolError(f"非法种子 {seed!r}；必须是整数或 's1'/'s2'")
    matches = [name for name, value in seeds.items() if value == seed]
    if not matches:
        raise ProtocolError(
            f"非法种子 {seed}；V3 白名单仅 s1={seeds['s1']}（探索/独立纯点/前视）、"
            f"s2={seeds['s2']}（仅 C01/C02 复核）")
    return matches[0], seed


def _eval_conditions(family_spec, train_view):
    if train_view == "only_front":
        return ["only_front", "none"]
    if train_view == "none":
        return ["none"]
    return list(family_spec["eval_conditions"])


def _resolve_option(slot, spec, models, *, model, treatment, train_view, input_strategy):
    allowed = list(spec["allowed"])
    requested = {"treatment": treatment, "train_view": train_view,
                 "input_strategy": input_strategy}

    def resolved(entry):
        base = models[entry["model"]]
        return {
            "model": entry["model"],
            "family": entry.get("family", base["family"]),
            "treatment": entry.get("treatment", base["treatment"]),
            "train_view": entry.get("train_view", base["train_view"]),
            "input_strategy": entry.get("input_strategy", base["input_strategy"]),
            "conditions": list(entry.get("conditions", base["conditions"])),
        }

    if model is not None:
        candidates = [entry for entry in allowed if entry["model"] == model]
        if not candidates:
            names = [entry["model"] for entry in allowed]
            raise ProtocolError(f"名额 {slot} 不允许模型 {model!r}；登记可选模型：{names}")
        entry = candidates[0]
        values = resolved(entry)
    else:
        if len(allowed) == 1:
            entry, values = allowed[0], resolved(allowed[0])
        else:
            names = [item["model"] for item in allowed]
            if any(value is not None for value in requested.values()):
                filtered = [item for item in allowed
                            if all(value is None or resolved(item)[key] == value
                                   for key, value in requested.items())]
                if len(filtered) == 1:
                    entry, values = filtered[0], resolved(filtered[0])
                elif not filtered:
                    raise ProtocolError(
                        f"名额 {slot} 没有与请求匹配的登记选项；登记模型：{names}")
                else:
                    raise ProtocolError(
                        f"名额 {slot} 登记了多个模型，需显式指定 model；可选：{names}")
            else:
                raise ProtocolError(
                    f"名额 {slot} 登记了多个模型，需显式指定 model；可选：{names}")

    labels = {"model": "模型", "treatment": "treatment", "train_view": "train_view",
              "input_strategy": "input_strategy"}
    for key, wanted in requested.items():
        if wanted is not None and wanted != values[key]:
            raise ProtocolError(
                f"名额 {slot}/{values['model']} 的 {labels[key]} 必须为 {values[key]!r}，"
                f"收到 {wanted!r}（登记表 slots.json 为准）")
    values["entry"] = entry
    return values


def validate_slot(slot, *, model=None, treatment=None, train_view=None, input_strategy=None,
                  seed=None, run_id=None, evidence=None, resume=False, protocol=None,
                  registry=None, check_budget=True):
    """按登记名额校验一次启动/续训请求；通过返回规范化登记身份 dict，否则抛 ProtocolError。

    参数
    ----
    slot : 名额（E01..E08 / C01..C03 / V01..V02）。E09 等第九次探索直接拒绝。
    model / treatment / train_view / input_strategy : 可省略（单选项名额取登记值）；
        多选项名额必须给 model。任何与登记不符的值都拒绝。
    seed : s1=24549500 / s2=24549501（或 's1'/'s2'）；省略取该名额登记默认种子。
        探索 E*、T0-new(C03)、V01/V02 只允许 s1；仅 C01/C02 只允许 s2；其它整数拒绝。
    run_id : 可选；给出时校验格式。
    evidence : 可选 dict，登记证据：
        ``{"triggers": {"E04": {"triggered": true, "model": "F05a-Z", ...}, ...},
           "locks": {"candidate": "F05a-Z" | {"model": "F05a-Z", "confirmed": true}},
           "started_slots": ["E01", "E02"], "closed_slots": ["E03"]}``
        - 条件名额 E03–E08 必须有 ``triggers[slot]`` 且为真；多选一名额（E04/E08）
          必须注明 ``model`` 且与请求模型一致；
        - C02/V02 必须有 ``locks.candidate`` 锁定候选且与请求模型一致；
        - E01–E08 最多 8 个、C 最多 3 个、V 最多 2 个、总计最多 13 个正式启动；
          已启动名额只能 ``resume=True`` 续训，从头重开须另占新位；
        - ``closed_slots`` 中已跳过的名额永久关闭，任何情况下不得回填
          （budget.allow_untriggered_fill=false）。
    resume : True 表示同一 run 从真实断点续训（不占新位）；已启动名额必须 resume=True。
    check_budget : 默认 True（启动/续训必须核预算与占位）。评测 dry-run 等只想核身份的
        场景可传 False：跳过已启动占位与名额上限检查，但仍核种子/模型/treatment/视野/
        输入策略/触发/锁定与已关闭名额。
    protocol / registry : 可注入已加载对象（测试/批处理复用）。
    """
    protocol = protocol or load_protocol()
    registry = registry or load_slots()
    if not isinstance(slot, str) or not slot:
        raise ProtocolError("slot 必须是非空字符串")
    slots = registry["slots"]
    models = registry["models"]
    families = registry["families"]
    if slot not in slots:
        match = re.fullmatch(r"E(\d+)", slot)
        if match and int(match.group(1)) > len(EXPLORATION_SLOTS):
            raise ProtocolError(
                f"拒绝 {slot}：探索名额 E01–E08 已封顶（exploration_max="
                f"{protocol['budget']['exploration_max']}），禁止第九次探索；"
                "禁止用 E09 等追加探索或把空位挪作事后搜索")
        match = re.fullmatch(r"C(\d+)", slot)
        if match and int(match.group(1)) > len(CONFIRMATION_SLOTS):
            raise ProtocolError(
                f"拒绝 {slot}：复核名额仅 C01–C03（confirmation_slots="
                f"{protocol['budget']['confirmation_slots']}）")
        match = re.fullmatch(r"V(\d+)", slot)
        if match and int(match.group(1)) > len(PERMANENT_SLOTS):
            raise ProtocolError(
                f"拒绝 {slot}：永久前视名额仅 V01–V02（permanent_front_slots="
                f"{protocol['budget']['permanent_front_slots']}）")
        raise ProtocolError(f"未知名额 {slot!r}；登记名额为 {', '.join(slots)}")

    if run_id is not None:
        validate_run_id(run_id)
    spec = slots[slot]
    recipe = (evidence or {}).get("condition_recipe") if isinstance(evidence, dict) else None
    if recipe is not None and not isinstance(recipe, dict):
        raise ProtocolError("condition_recipe 必须为含 host/components 的对象")
    values = _resolve_option(slot, spec, models, model=model, treatment=None if recipe else treatment,
                             train_view=train_view, input_strategy=input_strategy)
    resolved_model = values["model"]
    family = values["family"]
    if recipe:
        host = recipe.get("host")
        components = recipe.get("components", [])
        if host not in ("D0-V3", "F05a-V3", "F05a-Z", "F05a-G", "F01a", "F04b"):
            raise ProtocolError(f"Unknown V3 condition host: {host!r}")
        if not values["conditions"]:
            raise ProtocolError("A base model cannot replace its host through a condition recipe")
        if not isinstance(components, list) or any(not isinstance(name, str) or name not in models or not models[name]["conditions"] for name in components):
            raise ProtocolError("Invalid inherited condition components")
        host_model = models[host]
        family = host_model["family"]
        if family != "point_independent_correction" and ({resolved_model, *components} & {"D2", "I+D2", "F05a-Z", "F05a-G"}):
            raise ProtocolError("Late-correction gate conditions require the F05a host")
        values["conditions"] = list(dict.fromkeys(host_model["conditions"] + values["conditions"] + components))
        names = set(values["conditions"])
        visual = names & {"I-continuous", "I08a", "I-layer"}
        point = names & {"P10c", "C0"}
        if len(visual) > 1 or len(point) > 1:
            raise ProtocolError("V3 条件配方最多选择一个图像模块和一个点模块")
        if (names & {"PI", "I+D2", "I-control"} and not visual) or (names & {"PI", "P-control"} and not point):
            raise ProtocolError("组合/首对照缺真实锁定的单项模块")
        values["treatment"] = host_model["treatment"] if family != "point_independent_correction" else values["treatment"]
        if treatment is not None and treatment != values["treatment"]:
            raise ProtocolError("Treatment does not match the selected host")
    if family not in families:
        raise ProtocolError(f"model {resolved_model} 引用了未知 family {family}")
    family_spec = families[family]

    # ---- 种子白名单
    seeds = {"s1": int(protocol["train"]["s1"]), "s2": int(protocol["train"]["s2"])}
    if registry.get("seeds") != seeds:
        raise ProtocolError(
            f"slots.json seeds={registry.get('seeds')} 与 v3_protocol.json train.s1/s2={seeds} 不一致")
    allowed_seeds = list(spec["seeds"])
    if seed is None:
        seed_name, seed_value = spec["seed"], seeds[spec["seed"]]
    else:
        seed_name, seed_value = _seed_value(protocol, seed)
        if seed_name not in allowed_seeds:
            allowed_detail = "、".join(f"{name}={seeds[name]}" for name in allowed_seeds)
            if allowed_seeds == ["s1"] and seed_name == "s2":
                raise ProtocolError(
                    f"名额 {slot} 只允许 s1（{allowed_seeds}：{allowed_detail}），"
                    f"拒绝 s2={seed_value}；s2 仅用于 C01/C02 复核")
            if allowed_seeds == ["s2"] and seed_name == "s1":
                raise ProtocolError(
                    f"名额 {slot} 只允许 s2（24549501），拒绝 s1={seed_value}；"
                    "s2 仅用于 C01/C02 复核，s1 仅用于探索/独立纯点/永久前视")
            raise ProtocolError(
                f"名额 {slot} 只允许 {allowed_seeds}（{allowed_detail}），"
                f"拒绝 seed={seed_value}（{seed_name}）")

    # ---- 证据
    if evidence is None:
        evidence = {}
    if not isinstance(evidence, dict):
        raise ProtocolError("evidence 必须是 dict")
    triggers = evidence.get("triggers") or {}
    if not isinstance(triggers, dict):
        raise ProtocolError("evidence.triggers 必须是 {slot: 证据} dict")
    closed = evidence.get("closed_slots") or []
    if isinstance(closed, str) or not isinstance(closed, (list, tuple, set)):
        raise ProtocolError("evidence.closed_slots 必须是名额列表")
    closed = {str(item) for item in closed}
    started_raw = evidence.get("started_slots") or []
    if isinstance(started_raw, str) or not isinstance(started_raw, (list, tuple, set)):
        raise ProtocolError("evidence.started_slots 必须是已正式启动名额列表（不能用字符串）")
    started = [str(item) for item in started_raw]
    unknown = [item for item in started if item not in slots]
    if unknown:
        raise ProtocolError(f"evidence.started_slots 含未登记名额：{unknown}")
    if len(set(started)) != len(started):
        raise ProtocolError("evidence.started_slots 有重复名额")
    # 同一 run 的真实续训：该名额已正式启动，且本次显式 resume=True。
    # 续训沿用启动时已核验的触发/锁定身份；若调用方仍提供证据，则照常核对一致性。
    resuming_active = bool(resume) and slot in started

    # 已关闭/跳过的名额不得回填（评测/身份核对同样拒绝已关闭名额）
    if slot in closed:
        raise ProtocolError(
            f"拒绝 {slot}：该名额已跳过/关闭，allow_untriggered_fill=false，"
            "未触发或已放弃的空位不得回填、不得挪作事后搜索")

    # ---- 触发（未触发禁止）
    trigger_record = None
    if spec.get("requires_trigger"):
        entry = triggers.get(slot)
        if entry is None:
            if not resuming_active:
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：该名额 requires_trigger=true，"
                    f"但 evidence.triggers 未提供 {slot} 的触发证据；未触发不占位、不补位"
                    "（budget.allow_untriggered_fill=false）")
        else:
            declared_model = None
            trigger_name = None
            if isinstance(entry, bool):
                triggered = entry
            elif isinstance(entry, dict):
                raw_triggered = entry.get("triggered", entry.get("passed", False))
                if not isinstance(raw_triggered, bool):
                    raise ProtocolError(
                        f"evidence.triggers[{slot!r}].triggered/passed 必须是 bool，"
                        f"收到 {raw_triggered!r}（字符串 'false'/'0' 不能当作已触发）")
                triggered = raw_triggered
                declared_model = entry.get("model")
                trigger_name = entry.get("trigger") or entry.get("rule")
            else:
                raise ProtocolError(
                    f"evidence.triggers[{slot!r}] 必须是 bool 或含 triggered/model 的 dict")
            if not triggered:
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：evidence.triggers[{slot!r}] 未通过/为 False；"
                    "未触发不占位、不补位")
            if declared_model is not None and declared_model != resolved_model:
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：触发证据声明的模型是 {declared_model!r}，"
                    "与本请求模型不一致（同一名额只做触发证据选定的那一项）")
            if spec.get("require_trigger_model") and declared_model is None:
                options = "、".join(item["model"] for item in spec["allowed"])
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：该名额为多选一（{options}），"
                    f"evidence.triggers[{slot!r}].model 必须注明触发证据选定的模型")
            trigger_record = {"slot": slot, "model": declared_model or resolved_model,
                              "trigger": trigger_name, "triggered": True}

    # ---- 锁定候选（C02/V02）
    lock_record = None
    if spec.get("requires_lock"):
        locks = evidence.get("locks") or {}
        if not isinstance(locks, dict):
            raise ProtocolError("evidence.locks 必须是 dict")
        lock = locks.get("candidate", locks.get(slot))
        if lock is None:
            if not resuming_active:
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：requires_lock=true，但 evidence.locks.candidate "
                    "未提供已冻结的锁定候选；不能以任意候选顶替锁定方案")
        else:
            if isinstance(lock, str):
                locked_model, confirmed = lock, True
            elif isinstance(lock, dict):
                locked_model = lock.get("model") or lock.get("locked_model")
                raw_confirmed = lock.get("confirmed", lock.get("locked", True))
                if not isinstance(raw_confirmed, bool):
                    raise ProtocolError(
                        f"evidence.locks.candidate.confirmed/locked 必须是 bool，"
                        f"收到 {raw_confirmed!r}（字符串 'false'/'0' 不能当作已确认）")
                confirmed = raw_confirmed
            else:
                raise ProtocolError(
                    "evidence.locks.candidate 必须是模型名或 {model, confirmed} dict")
            if not confirmed or not locked_model:
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：锁定证据未确认（confirmed={confirmed}, "
                    f"model={locked_model!r}）")
            if locked_model != resolved_model:
                raise ProtocolError(
                    f"拒绝 {slot}/{resolved_model}：锁定候选为 {locked_model!r}，"
                    "C02/V02 必须沿用锁定身份，不能换模型")
            lock_record = {"candidate": locked_model, "confirmed": True}

    # ---- 预算与占位
    budget = protocol["budget"]
    if budget.get("allow_untriggered_fill", False):
        raise ProtocolError("协议 budget.allow_untriggered_fill 必须为 false（未触发不补）")
    phase = spec["phase"]
    counts = {name: sum(1 for item in started if slots[item]["phase"] == name)
              for name in ("exploration", "confirmation", "permanent_front")}
    is_new_start = None
    if check_budget:
        if slot in started:
            if not resume:
                raise ProtocolError(
                    f"名额 {slot} 已正式启动（在 started_slots 中）：同一 run 只能 resume=True 从"
                    "真实断点续训；从头重开需另占新位（rerun_from_scratch_new_slot=true），"
                    "不能覆盖原 run 或重复计为原位")
            is_new_start = False
        else:
            if resume:
                raise ProtocolError(
                    f"resume=True 但 evidence.started_slots 未包含 {slot}；续训只能用于已正式启动"
                    "的同一 run（exact_resume_new_slot=false）")
            is_new_start = True
            cap = {"exploration": ("exploration_max", 8),
                   "confirmation": ("confirmation_slots", 3),
                   "permanent_front": ("permanent_front_slots", 2)}[phase]
            if counts[phase] >= int(budget[cap[0]]):
                raise ProtocolError(
                    f"拒绝 {slot}：{phase} 名额已满（已启动 {counts[phase]} / 上限 "
                    f"{budget[cap[0]]}）；禁止第九次探索或超员追加固定用途训练")
            if len(started) >= int(budget["max_full_starts"]):
                raise ProtocolError(
                    f"拒绝 {slot}：正式训练启动总数已达上限 max_full_starts="
                    f"{budget['max_full_starts']}（已启动 {len(started)}）")

    policy = role_policy(protocol)
    registration = {
        "slot": slot,
        "static_id": slot,
        "run_id": run_id,
        "phase": phase,
        "stage": int(spec["stage"]),
        "stage_index": int(spec["stage"]),
        "batch": spec.get("batch"),
        "planned_method": spec.get("planned_method"),
        "reference": values["entry"].get("reference", spec.get("reference")),
        "model": resolved_model,
        # group 是入口组别（D0/F05a/F01a/F04b/P），供 trainer/evaluator 核对入口；
        # 具体方法/条件写 model/treatment/conditions。
        "group": family_spec.get("group", models[resolved_model].get("group")),
        "family": family,
        "treatment": values["treatment"],
        "train_view": values["train_view"],
        "input_strategy": values["input_strategy"],
        "conditions": values["conditions"],
        "config_status": models[resolved_model].get("config_status"),
        "condition_recipe": copy.deepcopy(recipe) if recipe else None,
        "seed": seed_value,
        "seed_name": seed_name,
        "allowed_seeds": allowed_seeds,
        "trainer": family_spec["trainer"],
        "evaluator": family_spec["evaluator"],
        "base_config": family_spec["base_config"],
        "launcher": family_spec["launcher"],
        "train_requires_treatment": bool(family_spec["train_requires_treatment"]),
        "supports_two_card_fallback": bool(family_spec["supports_two_card_fallback"]),
        "eval_conditions": _eval_conditions(family_spec, values["train_view"]),
        "preferred_gpu": spec.get("preferred_gpu"),
        "is_new_start": is_new_start,
        "resume": bool(resume),
        "started_slots": started,
        "budget_counts_before": counts,
        "trigger": trigger_record,
        "lock": lock_record,
        "role_policy": policy,
        "weights": copy.deepcopy(policy["weights"]),
    }
    return registration


def slot_options(slot, registry=None):
    """列出某名额登记的 (model, treatment, train_view, input_strategy, conditions) 选项。"""
    registry = registry or load_slots()
    if slot not in registry["slots"]:
        raise ProtocolError(f"未知名额 {slot!r}")
    options = []
    for entry in registry["slots"][slot]["allowed"]:
        base = registry["models"][entry["model"]]
        options.append({
            "model": entry["model"],
            "group": base.get("group"),
            "family": entry.get("family", base["family"]),
            "treatment": entry.get("treatment", base["treatment"]),
            "train_view": entry.get("train_view", base["train_view"]),
            "input_strategy": entry.get("input_strategy", base["input_strategy"]),
            "conditions": list(entry.get("conditions", base["conditions"])),
            "config_status": base.get("config_status"),
            "trigger_rule": entry.get("trigger_rule"),
        })
    return options


__all__ = [
    "ROOT", "V3_DIR", "PROTOCOL_PATH", "SLOTS_PATH", "EFFECTIVE_SCHEMA",
    "DEFAULT_RUN_ROOT", "DEFAULT_CONFIG_DIR", "EXPLORATION_SLOTS",
    "CONFIRMATION_SLOTS", "PERMANENT_SLOTS", "FORMAL_SLOTS", "TRAIN_VIEWS",
    "INPUT_STRATEGIES", "ROLES", "TTA_VALUES", "ProtocolError",
    "load_protocol", "protocol_json_sha256", "load_slots", "canonical_json_bytes",
    "sha256_canonical", "is_v3_enabled", "protocol_hash", "verify_config_protocol_hash",
    "effective_identity", "identity_from_protocol", "compute_protocol_hash",
    "role_policy", "weight_path", "eval_output_dir", "validate_eval_request",
    "verify_registry", "validate_run_id", "validate_slot", "slot_options",
]
