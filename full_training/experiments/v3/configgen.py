"""V3 有效配置生成与 dry-run 启动计划（纯标准库；不训练、不连接服务器、不自动启动）。

用法（cwd = ``full_training``）::

    # 生成 V3 有效配置（写到 runs/v3/configs/<run_id>.json；绝不覆盖旧配置）
    python -m experiments.v3.configgen generate --slot E01 --run-id E01_s1_d0_v3_r01

    # 只打印真实命令 / 环境 / 物理卡 / 静态端口 / 输出目录；不执行训练
    python -m experiments.v3.configgen dry-run --slot E02 --run-id E02_s1_f05a_v3_r01
    python -m experiments.v3.configgen dry-run --slot E04 --run-id E04_s1_f05az_r01 \
        --model F05a-Z --trigger E04=F05a-Z
    python -m experiments.v3.configgen dry-run --slot C02 --run-id C02_s2_locked_r01 \
        --model F05a-Z --lock-model F05a-Z --trigger C02=...

    python -m experiments.v3.configgen list
    python -m experiments.v3.configgen show --slot E04
    python -m experiments.v3.configgen check

API（供 root 接线直接 import）::

    from experiments.v3 import protocol, configgen
    config = configgen.build_effective_config("E01", run_id)
    path = configgen.generate_config("E01", run_id, out_dir)         # -> Path
    plan = configgen.dry_run("E01", run_id)                           # -> dict，不启动
    configgen.validate_launch_set([plan_e01, plan_e02])               # 互斥检查

生成规则：读取随附 ``v3_protocol.json`` 与 ``slots.json``，以对应模型族的旧配置为底稿
（保留旧训练器所需顶层结构 id/schema/protocol/baseline/eval/fusion/treatments/image/
validation_frames 等），只覆盖 V3 有效字段，并新增顶层 ``v3`` 身份段。旧配置文件
（experiments/**/configs/*.json）只读，永不改写。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import sys
from pathlib import Path

from . import protocol as proto
from .protocol import (
    DEFAULT_CONFIG_DIR, DEFAULT_RUN_ROOT, EFFECTIVE_SCHEMA, EXPLORATION_SLOTS,
    INPUT_STRATEGIES, ROOT, ProtocolError, protocol_hash, protocol_json_sha256,
    role_policy, validate_run_id,
)

STATIC_MASTER_ADDR = "127.0.0.1"
RESERVED_CONFIG_DIRS = (ROOT / "experiments",)

# V3 评测头与 CLI 约定（root 统一接线：--weight-role {best,last}、显式 --tta 1|10、
# --out runs/v3/<run_id>/eval，评测器内部写 <out>/<role>/tta<tta>/<condition>/<head>/）。
FAMILY_EVAL = {
    "ditr_base": {
        "default_head": "main", "heads": ("main",), "auxiliary_heads": (),
        "condition_flag": "--condition", "head_flag": None,
    },
    "point_independent_correction": {
        "default_head": "fused", "heads": ("fused", "point_head", "closed_vision"),
        "auxiliary_heads": ("point_head", "closed_vision"),
        "condition_flag": "--condition", "head_flag": "--head",
    },
    "invalid_visual_isolation": {
        "default_head": "main", "heads": ("main",), "auxiliary_heads": (),
        "condition_flag": "--condition", "head_flag": None,
    },
    "scale_division": {
        "default_head": "main", "heads": ("main",), "auxiliary_heads": (),
        "condition_flag": "--condition", "head_flag": None,
    },
    "ptv3_base": {
        "default_head": "main", "heads": ("main",), "auxiliary_heads": (),
        "condition_flag": None, "head_flag": None,
    },
}
# protocol.eval.tta10_slots = [E01, locked_candidate_s1, C01, C02, C03, V01, V02]
# 其中 locked_candidate_s1 由 evidence.locks.candidate 判定（可带 s1_slot/s1_run_id）。
FIXED_TTA10_SLOTS = ("E01", "C01", "C02", "C03", "V01", "V02")


# ---------------------------------------------------------------- 布局
def resolve_layout(protocol, registration, nproc=1):
    """按实际卡数解析布局：融合单卡 1×12 优先；双卡回退 2×6；纯点仅单卡 12。"""
    if isinstance(nproc, bool) or not isinstance(nproc, int):
        raise ProtocolError(f"nproc 必须是整数，收到 {nproc!r}")
    if nproc not in (1, 2):
        raise ProtocolError(f"nproc 只支持 1 或 2（物理卡 0/1），收到 {nproc}")
    train = protocol["train"]
    global_batch = int(train["global_batch"])
    family = registration["family"]
    if nproc == 2 and not registration["supports_two_card_fallback"]:
        raise ProtocolError(
            f"{registration['slot']}/{registration['model']}（{family}）是单卡入口"
            f"（{'/'.join(str(item) for item in train['layout_preferred'])}），不支持双卡 2×6 回退")
    if nproc == 1:
        preferred = [int(item) for item in train["layout_preferred"]]
        if len(preferred) != 1 or sum(preferred) != global_batch:
            raise ProtocolError(
                f"protocol.train.layout_preferred={preferred} 与 global_batch={global_batch} 不一致")
        world, per_gpu = 1, preferred[0]
    else:
        fallback = [int(item) for item in train["layout_fusion_fallback"]]
        if len(fallback) != 2 or len(set(fallback)) != 1 or sum(fallback) != global_batch:
            raise ProtocolError(
                f"protocol.train.layout_fusion_fallback={fallback} 必须为两张等量卡且总和 "
                f"{global_batch}")
        world, per_gpu = 2, fallback[0]
    launcher = "python" if registration["launcher"] == "python" else "torchrun"
    return {
        "world_size": world,
        "per_gpu_batch": per_gpu,
        "global_batch": global_batch,
        "launcher": launcher,
        "distributed": launcher == "torchrun",
        "allocation": f"{world}x{per_gpu}={global_batch}",
    }


# ---------------------------------------------------------------- 有效配置
def _effective_eval(old_eval, protocol, registration, layout):
    evaluation = protocol["eval"]
    old = copy.deepcopy(old_eval) if isinstance(old_eval, dict) else {}
    policy = role_policy(protocol)
    old.update({
        "conditions": list(registration["eval_conditions"]),
        "batch": 1,
        "batch_size": 1,
        "tta_default": int(evaluation["exploration_tta"]),
        # V3 实际默认 TTA：探索/普通评测显式 --tta 1；旧 eval.tta=10 默认声明不再沿用。
        "tta": int(evaluation["exploration_tta"]),
        "tta_values": [int(evaluation["exploration_tta"]), int(evaluation["final_tta"])],
        "exploration_tta": int(evaluation["exploration_tta"]),
        "final_tta": int(evaluation["final_tta"]),
        "tta_scales": [float(value) for value in evaluation["tta10_scales"]],
        "tta_directions": ["original", "flip"],
        "roles": list(evaluation["roles"]),
        "primary": evaluation["primary"],
        "secondary": evaluation["secondary"],
        "best_metric": evaluation["best_metric"],
        "tie": evaluation["tie"],
        "last_epoch": int(evaluation["last_epoch"]),
        "tta10_roles": list(evaluation["tta10_roles"]),
        "tta10_slots": list(evaluation["tta10_slots"]),
        "tta10_scales": [float(value) for value in evaluation["tta10_scales"]],
        "tta10_flip": list(evaluation["tta10_flip"]),
        "metric": evaluation["metric"],
        "units": evaluation["units"],
        "store_per_point": bool(evaluation["store_per_point"]),
        "empty_union_mean_value": evaluation["empty_union_mean_value"],
        "empty_union_class_value": evaluation["empty_union_class_value"],
        "tta_policy": {
            "source": "explicit_evaluate_cli_tta",
            "default": int(evaluation["exploration_tta"]),
            "exploration": int(evaluation["exploration_tta"]),
            "final": int(evaluation["final_tta"]),
            "final_roles": list(evaluation["tta10_roles"]),
            "note": ("实际 TTA 以 evaluate 的 --tta 显式参数为准；V3 默认 1（探索 TTA=1 恒等）；"
                     "TTA=10 仅用于 role_policy.tta10_roles/tta10_slots 指定的 last；"
                     "旧配置的 eval.tta=10 只是旧声明，V3 不继承为默认。"),
        },
        "weight_roles": policy["weights"],
        "output_layout": policy["eval_output_layout"],
    })
    return old


def _fusion_protocol_body(old_body, protocol, registration, layout):
    train = protocol["train"]
    budget = protocol["budget"]
    evaluation = protocol["eval"]
    body = copy.deepcopy(old_body)
    scheduler = copy.deepcopy(body.get("scheduler") or {})
    scheduler.update({
        "type": train["scheduler"],
        "anneal_strategy": train["anneal"],
        "pct_start": float(train["pct_start"]),
        "div_factor": float(train["div_factor"]),
        "final_div_factor": float(train["final_div_factor"]),
    })
    body.update({
        "epochs": int(budget["epochs_per_full_run"]),
        "batch_size": int(layout["per_gpu_batch"]),
        "gpus": int(layout["world_size"]),
        "global_batch_size": int(layout["global_batch"]),
        "seed": int(registration["seed"]),
        "initial_weight": "empty",
        "optimizer": train["optimizer"],
        "weight_decay": float(train["weight_decay"]),
        "max_lr": float(train["max_lr"]),
        "block_lr": float(train["block_lr"]),
        "scheduler": scheduler,
        "mix_prob": float(train["mix3d"]),
        "sync_bn": bool(train["sync_bn"]),
    })
    # DINOv2 继续离线加载并冻结；保留旧配置中的 name/pretrained 等来源字段。
    dino = copy.deepcopy(body.get("dino") or {})
    if not dino.get("name"):
        dino["name"] = "vit_large_patch14_dinov2"
    dino["frozen"] = True
    body["dino"] = dino
    distributed = copy.deepcopy(body.get("distributed") or {})
    distributed.update({
        "launcher": (f"torchrun --nnodes=1 --node_rank=0 --nproc_per_node={layout['world_size']} "
                     f"--master_addr={STATIC_MASTER_ADDR}"),
        "master_addr": STATIC_MASTER_ADDR,
        "static_ports": [int(port) for port in train["ports_if_static"]],
        "endpoint_policy": ("单机静态端口：独立任务各占一张物理卡与各自静态端口；"
                            "两卡同任务（nproc=2，2×6）两个 rank 共用同一 master_addr:master_port；"
                            "不使用 --standalone"),
        "logical_gpu_after_remap": 0,
    })
    body["distributed"] = distributed
    validation = copy.deepcopy(body.get("validation") or {})
    validation.update({
        "every_epoch": True,
        "batch_per_gpu": 1,
        "augmentation": "identity（[[]]，非 TTA）",
        "selection": ("每轮普通验证用对应输入条件的采样点 mIoU；严格提高才更新 best，同分取早；"
                      "第 50 轮单独原子写 model_last.pth；best 与 last 均须可追溯；"
                      "不得复制不同轮的 best 充当 last"),
        "best_metric": evaluation["best_metric"],
        "tie": evaluation["tie"],
        "best_weight": "model/model_best.pth",
        "last_weight": "model/model_last.pth",
        "resume_weight": ("model/model_resume.pth（保存 optimizer/scheduler/scaler/模型/RNG/"
                          "进度；两角色校验成功前保留恢复能力，不自动删除唯一断点）"),
        "last_epoch": int(evaluation["last_epoch"]),
        "roles": list(evaluation["roles"]),
        "retain_last_for_role_comparison": True,
    })
    body["validation"] = validation
    return body


def _ptv3_protocol_body(old_body, protocol, registration, layout):
    """纯点 T0-new：沿用 ptv3_50ep.json 的独立字段，只覆盖 V3 有效值（seed=s1）。"""
    if layout["world_size"] != 1:
        raise ProtocolError("T0-new 纯点当前只支持单卡入口（12）")
    train = protocol["train"]
    budget = protocol["budget"]
    body = copy.deepcopy(old_body)
    scheduler = copy.deepcopy(body.get("scheduler") or {})
    scheduler.update({
        "type": train["scheduler"],
        "pct_start": float(train["pct_start"]),
        "anneal_strategy": train["anneal"],
        "div_factor": float(train["div_factor"]),
        "final_div_factor": float(train["final_div_factor"]),
    })
    body.update({
        "epochs": int(budget["epochs_per_full_run"]),
        "batch_size": int(layout["per_gpu_batch"]),
        "gpus": 1,
        "global_batch_size": int(layout["global_batch"]),
        "gpu": "single",
        "seed": int(registration["seed"]),
        "initial_weight": "empty",
        "optimizer": train["optimizer"],
        "max_lr": float(train["max_lr"]),
        "block_lr": float(train["block_lr"]),
        "weight_decay": float(train["weight_decay"]),
        "mix_prob": float(train["mix3d"]),
        "sync_bn": False,
        "scheduler": scheduler,
    })
    return body


# ---------------------------------------------------------------- 评测矩阵
def _v3_eval_info(protocol, registration):
    """写入有效配置 v3.eval 的评测输出/CLI 约定（root 的 evaluate 接线直接读取）。"""
    family = registration["family"]
    spec = FAMILY_EVAL[family]
    policy = role_policy(protocol)
    return {
        "output_root": "runs/v3/<run_id>/eval",
        "out_flag": "--out",
        "out_argument": "runs/v3/<run_id>/eval",
        "output_layout": "<out>/<role>/tta<tta>/<condition>/<head>/",
        "full_layout": "runs/v3/<run_id>/eval/<role>/tta<tta>/<condition>/<head>/",
        "weight_flag": "--weight",
        "weight_files": {"last": "model/model_last.pth", "best": "model/model_best.pth"},
        "weight_role_flag": "--weight-role",
        "tta_flag": "--tta",
        "tta_values": [1, 10],
        "tta_default": 1,
        "condition_flag": spec["condition_flag"],
        "head_flag": spec["head_flag"],
        "default_head": spec["default_head"],
        "heads": list(spec["heads"]),
        "auxiliary_heads": list(spec["auxiliary_heads"]),
        "conditions": list(registration["eval_conditions"]),
        "roles": list(policy["roles"]),
        "tta10_roles": list(policy["tta10_roles"]),
        "tta10_slots": list(policy["tta10_slots"]),
        "tta10_fixed_slots": list(FIXED_TTA10_SLOTS),
        "tta10_s1_rule": (
            "E02-E08 仅当该 run 是锁定候选 s1 时才列 last/tta10："
            "evidence.locks.candidate 含该模型且由唯一登记模型或 s1_slot/s1_run_id 确定。"),
        "tta10_condition_rule": (
            "六路: clean/only_front/none；T0-new: none；V01/V02: only_front"
            "（前视专训仅补实际前视 10-TTA）。"),
        "note": (
            "V3 评测统一显式 --weight-role {best,last} 与 --tta 1|10；--weight 传真实权重路径；"
            "--out runs/v3/<run_id>/eval，评测器内部写 <out>/<role>/tta<tta>/<condition>/<head>/；"
            "头：D0/F01a/F04b/T0-new=main，F05a 默认 fused（另有 point_head/closed_vision，"
            "经 --head 支持）；T0-new 不传 --condition（内部固定 none/main）。"),
    }


def _tta10_conditions(registration):
    conditions = list(registration["eval_conditions"])
    if registration["train_view"] == "only_front":
        wanted = ["only_front"]
    elif registration["train_view"] == "none":
        wanted = ["none"]
    else:
        wanted = ["clean", "only_front", "none"]
    return [name for name in wanted if name in conditions]


def is_tta10_run(registration, protocol=None, evidence=None, run_id=None):
    """该 run 是否登记附加 TTA=10（只对 last）。

    固定：E01、C01、C02、C03、V01、V02。探索 E02-E08 仅“锁定才做”：
    ``evidence.locks.candidate`` 指向该模型，且能唯一确定 s1 run（模型只在一个探索位
    登记，或显式给 ``s1_slot`` / ``s1_run_id``）时返回 True；未提供锁定证据返回 False。
    """
    slot = registration["slot"]
    if slot in FIXED_TTA10_SLOTS:
        return True
    if registration["phase"] != "exploration" or slot == "E01":
        return False
    locks = (evidence or {}).get("locks") if isinstance(evidence, dict) else None
    if not isinstance(locks, dict):
        return False
    lock = locks.get("candidate", locks.get("locked_candidate"))
    if lock is None:
        return False
    if isinstance(lock, str):
        locked_model, s1_slot, s1_run_id = lock, None, None
    elif isinstance(lock, dict):
        locked_model = lock.get("model") or lock.get("locked_model")
        s1_slot = lock.get("s1_slot") or lock.get("candidate_slot")
        s1_run_id = lock.get("s1_run_id") or lock.get("run_id")
    else:
        return False
    if not locked_model or locked_model != registration["model"]:
        return False
    if s1_run_id is not None:
        return run_id is not None and s1_run_id == run_id
    if s1_slot is not None:
        return s1_slot == slot
    registry = proto.load_slots()
    matches = [name for name in EXPLORATION_SLOTS if name != "E01"
               and any(option["model"] == locked_model
                       for option in proto.slot_options(name, registry))]
    return matches == [slot]


def eval_matrix(registration, protocol=None, evidence=None, run_id=None, roles=None,
                ttas=None):
    """按登记身份生成 V3 评测清单（只描述，不执行）。

    默认顺序：last/tta1 各登记条件 -> best/tta1 各登记条件 -> last/tta10（凡登记 tta10 的 run）。
    六路三条件 clean/only_front/none；T0-new 仅 none；V01/V02 为 only_front/none，其中 tta10
    只补实际前视 only_front。F05a 主命令默认头 fused（评测器一次前向同时写出 fused/
    point_head/closed_vision 三头，故每个 role/tta/condition 只列一次运行，不重复调度辅助头）；
    D0/F01a/F04b/T0-new 头为 main。角色/条件/TTA 组合逐个经
    ``protocol.validate_eval_request`` 校验。
    """
    protocol = protocol or proto.load_protocol()
    if not isinstance(registration, dict) or "eval_conditions" not in registration:
        raise ProtocolError("eval_matrix 需要 validate_slot 返回的登记身份 dict")
    family = registration["family"]
    if family not in FAMILY_EVAL:
        raise ProtocolError(f"未知 family：{family}")
    spec = FAMILY_EVAL[family]
    policy = registration.get("role_policy") or role_policy(protocol)
    registered_roles = list(policy["roles"])
    if roles is None:
        chosen_roles = registered_roles
    else:
        if isinstance(roles, str):
            roles = [item.strip() for item in roles.split(",") if item.strip()]
        chosen_roles = []
        for role in roles:
            if role not in registered_roles:
                raise ProtocolError(f"评测角色只允许 {registered_roles}，收到 {role!r}")
            if role not in chosen_roles:
                chosen_roles.append(role)
    if ttas is None:
        chosen_ttas = [1, 10]
    else:
        if isinstance(ttas, (int, str)):
            ttas = [ttas]
        chosen_ttas = []
        for value in ttas:
            try:
                number = int(value)
            except (TypeError, ValueError) as error:
                raise ProtocolError(f"评测 TTA 只允许 1 或 10，收到 {value!r}") from error
            if number not in (1, 10):
                raise ProtocolError(f"评测 TTA 只允许 1 或 10，收到 {value!r}")
            if number not in chosen_ttas:
                chosen_ttas.append(number)
    conditions = list(registration["eval_conditions"])
    items = []
    if 1 in chosen_ttas:
        # 一次评测前向产出全部头（F05a：fused/point_head/closed_vision）；主命令只用默认头，
        # 不按头重复调度同一 role/tta/condition。
        heads = [spec["default_head"]]
        for role in registered_roles:
            if role not in chosen_roles:
                continue
            for head in heads:
                for condition in conditions:
                    items.append({"role": role, "tta": 1, "condition": condition, "head": head})
    if 10 in chosen_ttas and is_tta10_run(registration, protocol, evidence, run_id):
        for role in policy["tta10_roles"]:
            if role not in chosen_roles:
                continue
            for condition in _tta10_conditions(registration):
                items.append({"role": role, "tta": 10, "condition": condition,
                              "head": spec["default_head"]})
    for item in items:
        proto.validate_eval_request(registration, role=item["role"], tta=item["tta"],
                                    condition=item["condition"])
    return items


def _prepare_effective(slot, run_id, *, model=None, treatment=None, train_view=None,
                       input_strategy=None, seed=None, nproc=1, evidence=None, resume=False,
                       protocol=None, registry=None, code_commit=None, upstream_commit=None,
                       data_manifest_hash=None, check_budget=True):
    protocol = protocol or proto.load_protocol()
    registry = registry or proto.load_slots()
    validate_run_id(run_id)
    registration = proto.validate_slot(
        slot, model=model, treatment=treatment, train_view=train_view,
        input_strategy=input_strategy, seed=seed, run_id=run_id, evidence=evidence,
        resume=resume, protocol=protocol, registry=registry, check_budget=check_budget)
    layout = resolve_layout(protocol, registration, nproc)
    base_rel = registration["base_config"]
    base_path = ROOT / base_rel
    try:
        base = json.loads(base_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProtocolError(f"源配置不存在：{base_path}") from error
    if not isinstance(base, dict) or not isinstance(base.get("protocol"), dict):
        raise ProtocolError(f"源配置缺少顶层 protocol：{base_path}")
    config = copy.deepcopy(base)
    source_schema = base.get("schema")
    config["schema"] = EFFECTIVE_SCHEMA
    config["id"] = run_id
    family = registration["family"]
    if family == "ptv3_base":
        new_body = _ptv3_protocol_body(base["protocol"], protocol, registration, layout)
    else:
        new_body = _fusion_protocol_body(base["protocol"], protocol, registration, layout)
    config["protocol"] = new_body
    expected_frames = int(protocol["data"]["development_frames"])
    old_frames = config.get("validation_frames")
    if old_frames is not None and int(old_frames) != expected_frames:
        raise ProtocolError(
            f"源配置 validation_frames={old_frames} 与 V3 开发验证帧数 {expected_frames} 不一致")
    config["validation_frames"] = expected_frames
    config["eval"] = _effective_eval(config.get("eval"), protocol, registration, layout)

    policy = role_policy(protocol)
    weights = copy.deepcopy(policy["weights"])
    budget = protocol["budget"]
    v3 = {
        "enabled": True,
        "schema": EFFECTIVE_SCHEMA,
        "slot": registration["slot"],
        "static_id": registration["static_id"],
        "run_id": run_id,
        "stage": registration["phase"],
        "stage_index": registration["stage_index"],
        "batch": registration["batch"],
        "phase": registration["phase"],
        "seed": int(registration["seed"]),
        "seed_name": registration["seed_name"],
        "model": registration["model"],
        "group": registration["group"],
        "family": registration["family"],
        "treatment": registration["treatment"],
        "train_view": registration["train_view"],
        "input_strategy": registration["input_strategy"],
        "conditions": list(registration["conditions"]),
        "config_status": registration["config_status"],
        "plan_epochs": int(budget["epochs_per_full_run"]),
        "last_epoch": int(protocol["eval"]["last_epoch"]),
        "role_policy": policy,
        "weights": weights,
        "eval": _v3_eval_info(protocol, registration),
        "layout": {
            "world_size": layout["world_size"],
            "per_gpu_batch": layout["per_gpu_batch"],
            "global_batch": layout["global_batch"],
            "launcher": layout["launcher"],
            "distributed": layout["distributed"],
            "allocation": layout["allocation"],
        },
        "source_config": base_rel,
        "source_schema": source_schema,
        "protocol_json_sha256": protocol_json_sha256(),
        "repository_commit": protocol.get("repository_commit"),
        "code_commit": code_commit,
        "upstream_commit": upstream_commit,
        "data_manifest_hash": data_manifest_hash,
        "protocol_hash": None,
        "notes": ("V3 有效配置（由 experiments.v3.configgen 生成）；旧配置未改写；"
                  "随附 v3_protocol.json 是计划契约，本文件才是训练/评测实际读取配置。"),
    }
    config["v3"] = v3
    v3["protocol_hash"] = protocol_hash(config)
    # 生成即自检：哈希可复算、身份可提取。
    proto.verify_config_protocol_hash(config)
    return protocol, registry, registration, layout, config


def build_effective_config(slot, run_id, *, model=None, treatment=None, train_view=None,
                           input_strategy=None, seed=None, nproc=1, evidence=None,
                           resume=False, protocol=None, registry=None, code_commit=None,
                           upstream_commit=None, data_manifest_hash=None,
                           check_budget=True):
    """校验名额并返回 V3 有效配置 dict（不写盘）。"""
    return _prepare_effective(
        slot, run_id, model=model, treatment=treatment, train_view=train_view,
        input_strategy=input_strategy, seed=seed, nproc=nproc, evidence=evidence,
        resume=resume, protocol=protocol, registry=registry, code_commit=code_commit,
        upstream_commit=upstream_commit, data_manifest_hash=data_manifest_hash,
        check_budget=check_budget)[4]


def _resolve_out_dir(out_dir, default):
    if out_dir is None:
        return default
    path = Path(out_dir).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def effective_config_path(run_id, out_dir=None):
    """生成配置的目标路径；拒绝落在 experiments/（旧配置只读），拒绝非安全 run_id。"""
    validate_run_id(run_id)
    directory = _resolve_out_dir(out_dir, DEFAULT_CONFIG_DIR)
    dest = (directory / f"{run_id}.json").resolve()
    for reserved in RESERVED_CONFIG_DIRS:
        try:
            dest.relative_to(reserved.resolve())
        except ValueError:
            continue
        raise ProtocolError(
            f"拒绝写入 {dest}：experiments/ 下是旧配置与代码，只读不覆盖；"
            "V3 有效配置只能生成到 runs/v3/configs 或独立输出目录")
    return dest


def render_config(config):
    return json.dumps(config, ensure_ascii=False, indent=2) + "\n"


def _write_config(config, run_id, out_dir=None):
    dest = effective_config_path(run_id, out_dir)
    text = render_config(config)
    if dest.exists():
        existing = dest.read_text(encoding="utf-8")
        if existing == text:
            return dest  # 幂等：相同内容不重写
        raise ProtocolError(
            f"目标配置已存在且内容不同，拒绝覆盖：{dest}（换 run_id 或另给 --out-dir；"
            "旧配置/已有运行身份不得覆盖）")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        temp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temp, dest)
    finally:
        if temp.exists():
            temp.unlink()
    return dest


def generate_config(slot, run_id, out_dir=None, *, model=None, treatment=None,
                    train_view=None, input_strategy=None, seed=None, nproc=1,
                    evidence=None, resume=False, protocol=None, registry=None,
                    code_commit=None, upstream_commit=None, data_manifest_hash=None,
                    check_budget=True):
    """校验并生成 V3 有效配置 JSON；返回写入路径 ``Path``。

    ``out_dir`` 为配置输出目录（默认 ``runs/v3/configs``）；目标 ``<out_dir>/<run_id>.json``
    已存在且内容相同则幂等返回，内容不同则拒绝覆盖。永不写旧配置目录。
    """
    _, _, _, _, config = _prepare_effective(
        slot, run_id, model=model, treatment=treatment, train_view=train_view,
        input_strategy=input_strategy, seed=seed, nproc=nproc, evidence=evidence,
        resume=resume, protocol=protocol, registry=registry, code_commit=code_commit,
        upstream_commit=upstream_commit, data_manifest_hash=data_manifest_hash,
        check_budget=check_budget)
    return _write_config(config, run_id, out_dir)


# ---------------------------------------------------------------- dry-run
def default_run_id(slot, model, seed_name):
    slug = re.sub(r"[^a-z0-9]+", "_", str(model).lower()).strip("_") or "model"
    return f"{slot}_{slug}_{seed_name}_r01"


def _display_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _normalize_gpu(gpu, nproc, ports):
    if nproc == 2:
        if gpu is not None and str(gpu) not in ("0,1", "both", "0-1"):
            raise ProtocolError(
                "双卡同任务固定占物理卡 0,1（nproc=2），不接受单卡 gpu 值；"
                "两卡 2×6 共用同一端点，CUDA_VISIBLE_DEVICES=0,1")
        return ["0", "1"]
    if gpu is None:
        return None
    value = str(gpu)
    allowed = [str(index) for index in range(len(ports))]
    if value not in allowed:
        raise ProtocolError(f"物理卡只允许 {allowed}（当前授权 0/1），收到 {gpu!r}")
    return [value]


def _normalize_port(port, nproc, gpu, ports):
    allowed = [int(item) for item in ports]
    if port is None:
        if nproc == 2:
            chosen = allowed[0]
        else:
            index = int(gpu)
            chosen = allowed[index] if index < len(allowed) else allowed[0]
    else:
        if isinstance(port, bool):
            raise ProtocolError(f"静态端口非法：{port!r}")
        try:
            chosen = int(port)
        except (TypeError, ValueError) as error:
            raise ProtocolError(f"静态端口非法：{port!r}") from error
        if chosen not in allowed:
            raise ProtocolError(
                f"静态端口只允许 {allowed}（protocol.train.ports_if_static）；收到 {port!r}；"
                "不混用 standalone/动态端口，不改用其它数字")
    return chosen


def dry_run(slot, run_id=None, run_root=None, *, config_out_dir=None, model=None,
            treatment=None, train_view=None, input_strategy=None, seed=None, nproc=1,
            gpu=None, port=None, paths="configs/paths.local.json", evidence=None,
            resume=False, protocol=None, registry=None, python_exe="python",
            torchrun_exe="torchrun", eval_roles=None, eval_ttas=None,
            eval_gpu=None, check_budget=True, code_commit=None):
    """生成（或幂等复用）有效配置并返回完整启动 + 评测计划；**不执行命令、不启动训练**。

    返回 dict 包含：训练真实命令 argv/command_line/shell、环境 env、物理卡 physical_gpus、
    逻辑卡 logical_gpus、静态端点 endpoint（两卡同任务两 rank 共用同一端口）、
    输出目录 output_dirs、protocol_hash、effective_config，以及 ``eval_plans``：
    默认列 last/tta1 全部登记条件、best/tta1 全部登记条件、last/tta10（凡登记 tta10 的 run）。
    每条 eval plan 含 role/tta/condition/head、真实权重路径、评测输出目录（
    ``<run_dir>/eval/<role>/tta<tta>/<condition>/<head>/``）与真实命令 argv/command_line。

    ``run_root`` 为运行输出根目录（默认 ``runs/v3``），训练输出目录为
    ``<run_root>/<run_id>``；配置写到 ``config_out_dir``（默认 ``runs/v3/configs``）。
    ``eval_roles`` 可传 ["last"]/["best"]/[] 过滤（[] 表示不列评测）；``eval_ttas`` 可传
    [1]/[10]；``eval_gpu`` 缺省沿用训练物理卡。评测命令统一显式 ``--weight-role`` 与
    ``--tta``。F05a 每个 role/tta/condition 只列一条主命令（--head fused），该次前向同时
    写出 point_head/closed_vision；不重复调度辅助头。
    """
    protocol = protocol or proto.load_protocol()
    registry = registry or proto.load_slots()
    if run_id is None:
        probe = proto.validate_slot(
            slot, model=model, treatment=treatment, train_view=train_view,
            input_strategy=input_strategy, seed=seed, evidence=evidence, resume=resume,
            protocol=protocol, registry=registry, check_budget=check_budget)
        run_id = default_run_id(slot, probe["model"], probe["seed_name"])
    validate_run_id(run_id)
    _, _, registration, layout, config = _prepare_effective(
        slot, run_id, model=model, treatment=treatment, train_view=train_view,
        input_strategy=input_strategy, seed=seed, nproc=nproc, evidence=evidence,
        resume=resume, protocol=protocol, registry=registry, check_budget=check_budget,
        code_commit=code_commit)
    # 先做完所有 dry-run 参数校验，再落配置；非法 gpu/port/评测过滤不会留下配置副作用。
    config_path = effective_config_path(run_id, config_out_dir)

    train = protocol["train"]
    ports = [int(item) for item in train["ports_if_static"]]
    requested_gpu = gpu if gpu is not None else registration.get("preferred_gpu")
    if nproc == 2:
        physical_gpus = _normalize_gpu(gpu, nproc, ports)
    else:
        if requested_gpu is None:
            requested_gpu = 0
        normalized = _normalize_gpu(requested_gpu, nproc, ports)
        physical_gpus = normalized
    gpu_index = physical_gpus[0]
    logical_gpus = list(range(int(nproc)))
    cuda_visible = ",".join(physical_gpus)
    family = registration["family"]
    launcher = layout["launcher"]
    endpoint = None
    if launcher == "torchrun":
        chosen_port = _normalize_port(port, nproc, gpu_index, ports)
        endpoint = {
            "mode": "static",
            "master_addr": STATIC_MASTER_ADDR,
            "master_port": chosen_port,
            "shared_by_ranks": int(nproc) == 2,
            "nnodes": 1,
            "node_rank": 0,
            "nproc_per_node": int(nproc),
            "standalone": False,
        }
    else:
        if port is not None:
            raise ProtocolError("纯点 T0-new 是单进程入口，不使用 torchrun 静态端口；不要传 --port")
        endpoint = {"mode": "single_process", "master_addr": None, "master_port": None,
                    "shared_by_ranks": False, "nproc_per_node": 1}

    env = {
        "CUDA_VISIBLE_DEVICES": cuda_visible,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "PYTHONUNBUFFERED": "1",
    }

    root = ROOT.resolve()
    run_root_path = _resolve_out_dir(run_root, DEFAULT_RUN_ROOT)
    run_dir = (run_root_path / run_id).resolve()
    paths_arg = str(paths)
    config_arg = _display_path(config_path)
    out_arg = _display_path(run_dir)
    if launcher == "torchrun":
        command = [
            torchrun_exe,
            "--nnodes=1",
            "--node_rank=0",
            f"--nproc_per_node={int(nproc)}",
            f"--master_addr={endpoint['master_addr']}",
            f"--master_port={endpoint['master_port']}",
            registration["trainer"],
            "--paths", paths_arg,
            "--config", config_arg,
            "--out", out_arg,
        ]
        if registration["train_requires_treatment"]:
            command += ["--treatment", registration["treatment"]]
        if resume:
            command += ["--resume"]
    else:
        command = [
            python_exe,
            registration["trainer"],
            "--paths", paths_arg,
            "--config", config_arg,
            "--gpu", physical_gpus[0],
            "--out", out_arg,
        ]
        if resume:
            command += ["--resume"]
    command_line = " ".join(shlex.quote(part) for part in command)
    env_line = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
    shell = f"cd {shlex.quote(str(root))} && {env_line} {command_line}"

    # ---- 评测计划：统一 --out <run_dir>/eval；评测器内部写 <out>/<role>/tta<tta>/<condition>/<head>/
    eval_card = str(eval_gpu if eval_gpu is not None else physical_gpus[0])
    allowed_cards = [str(index) for index in range(len(ports))]
    if eval_card not in allowed_cards:
        raise ProtocolError(f"评测物理卡只允许 {allowed_cards}，收到 {eval_gpu!r}")
    eval_env = {
        "CUDA_VISIBLE_DEVICES": eval_card,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    eval_env_line = " ".join(f"{key}={shlex.quote(value)}" for key, value in eval_env.items())
    eval_out_abs = (run_dir / "eval").resolve()
    eval_out_arg = _display_path(eval_out_abs)
    eval_plans = []
    eval_items = eval_matrix(
        registration, protocol=protocol, evidence=evidence, run_id=run_id,
        roles=eval_roles, ttas=eval_ttas)
    config_path = _write_config(config, run_id, config_out_dir)
    for item in eval_items:
        family = registration["family"]
        spec = FAMILY_EVAL[family]
        weight_abs = proto.weight_path(run_dir, item["role"])
        output_abs = proto.eval_output_dir(run_dir, item["role"], item["tta"],
                                           item["condition"], item["head"])
        args = [
            python_exe,
            registration["evaluator"],
            "--paths", paths_arg,
            "--config", config_arg,
            "--weight", _display_path(weight_abs),
            "--weight-role", item["role"],
            "--out", eval_out_arg,
        ]
        if registration["train_requires_treatment"]:
            args += ["--treatment", registration["treatment"]]
        if family != "ptv3_base":
            args += ["--condition", item["condition"]]
            if spec["head_flag"]:
                args += [spec["head_flag"], item["head"]]
        args += ["--tta", str(item["tta"]), "--gpu", eval_card]
        eval_command_line = " ".join(shlex.quote(part) for part in args)
        eval_shell = f"cd {shlex.quote(str(root))} && {eval_env_line} {eval_command_line}"
        eval_plans.append({
            "label": f"{item['role']}/tta{item['tta']}/{item['condition']}/{item['head']}",
            "role": item["role"],
            "tta": item["tta"],
            "condition": item["condition"],
            "head": item["head"],
            "weight": str(weight_abs.resolve()),
            "weight_arg": _display_path(weight_abs),
            "out_root": str(eval_out_abs),
            "output_dir": str(output_abs.resolve()),
            "gpu": eval_card,
            "env": eval_env,
            "command": args,
            "command_line": eval_command_line,
            "shell": eval_shell,
        })

    output_dirs = {
        "config_path": str(config_path),
        "run_dir": str(run_dir),
        "train_out": str(run_dir),
        "model_dir": str(run_dir / "model"),
        "eval_root": str(run_dir / "eval"),
        "eval_layout": "eval/<role>/tta<1或10>/<condition>/<head>/",
        "weights": {
            "last": str(proto.weight_path(run_dir, "last")),
            "best": str(proto.weight_path(run_dir, "best")),
            "resume": str(run_dir / "model" / "model_resume.pth"),
        },
    }
    notes = [
        "dry-run 只打印计划并生成/复用有效配置；不执行任何训练或评测命令、不启动或排队、不连接服务器、不创建运行目录、不占位。",
        "真实启动需另行获得用户授权；启动日志/意图应与本计划一致。",
        f"静态端口 {ports}；业务禁止 --standalone；单卡每卡一个任务，两卡同任务（nproc=2，2×6）两 rank 共用同一端点。",
        "物理卡写入 CUDA_VISIBLE_DEVICES；进程内部只用逻辑卡 LOCAL_RANK（单卡恒为 0）。",
        "评测命令统一显式 --weight-role {best,last} 与 --tta 1|10，--out 统一 runs/v3/<run_id>/eval；评测器内部写 <out>/<role>/tta<tta>/<condition>/<head>/。",
        "权重文件为 model/model_last.pth 或 model/model_best.pth；--weight 传真实路径；评测 TTA=10 只列 last（显式契约，不沿用旧 best/tta10 默认）。",
        ("默认列 last/tta1 与 best/tta1 各登记条件；tta10 固定用于 E01/C01/C02/C03/V01/V02，"
         "锁定候选 s1（E02-E08）须 evidence.locks.candidate 指向该 run；T0-new 仅 none，"
         "V01/V02 的 tta10 只补 only_front。F05a 主命令 --head fused；评测器一次前向同时写 "
         "fused/point_head/closed_vision 三头，本计划不按头重复调度。"),
    ]
    if registration["config_status"] == "condition_module":
        notes.append(
            f"模型 {registration['model']} 的条件模块（v3.conditions={registration['conditions']}）"
            "由后续条件实现/root 接线启用；当前配置已登记身份，未接线前不得据此启动。")
    if registration["train_view"] == "only_front":
        notes.append(
            "only_front 前视专训目前只有登记身份与评测条件；四个融合训练入口尚未接前视数据"
            "（仍会按六路 clean 构建），已加 fail-fast 守卫，本计划不能用于实际训练。")
    plan = {
        "mode": "dry_run",
        "launched": False,
        "auto_launch": False,
        "slot": registration["slot"],
        "static_id": registration["static_id"],
        "run_id": run_id,
        "stage": registration["phase"],
        "stage_index": registration["stage_index"],
        "seed": registration["seed"],
        "seed_name": registration["seed_name"],
        "model": registration["model"],
        "group": registration["group"],
        "family": registration["family"],
        "treatment": registration["treatment"],
        "train_view": registration["train_view"],
        "input_strategy": registration["input_strategy"],
        "conditions": list(registration["conditions"]),
        "config_status": registration["config_status"],
        "resume": bool(resume),
        "is_new_start": registration["is_new_start"],
        "protocol_hash": config["v3"]["protocol_hash"],
        "protocol_json_sha256": config["v3"]["protocol_json_sha256"],
        "layout": layout,
        "cwd": str(root),
        "paths": paths_arg,
        "env": env,
        "physical_gpus": physical_gpus,
        "logical_gpus": logical_gpus,
        "cuda_visible_devices": cuda_visible,
        "nproc_per_node": int(nproc),
        "endpoint": endpoint,
        "master_addr": endpoint["master_addr"],
        "master_port": endpoint["master_port"],
        "config_path": str(config_path),
        "run_root": str(run_root_path),
        "run_dir": str(run_dir),
        "train_out": str(run_dir),
        "output_dirs": output_dirs,
        "eval_output_root": str(eval_out_abs),
        "eval_layout": "eval/<role>/tta<tta>/<condition>/<head>/",
        "eval_plans": eval_plans,
        "eval_count": len(eval_plans),
        "command": command,
        "command_line": command_line,
        "shell": shell,
        "notes": notes,
        "effective_config": config,
    }
    return plan


def validate_launch_set(plans):
    """检查一组 dry-run 计划能否并发：物理卡、静态端点、配置/运行目录必须互斥。

    两卡同任务只产生一个 plan（nproc=2，physical_gpus=[0,1]，内部两 rank 共用端点）。
    冲突抛 ProtocolError；无冲突返回 True。
    """
    if not isinstance(plans, (list, tuple)):
        raise ProtocolError("plans 必须是 dry-run 计划列表")
    used_gpus = {}
    used_endpoints = {}
    used_paths = {}
    for plan in plans:
        if not isinstance(plan, dict) or plan.get("mode") != "dry_run":
            raise ProtocolError("validate_launch_set 只接受 dry_run() 返回的计划")
        label = f"{plan.get('slot')}/{plan.get('run_id')}"
        for gpu in plan.get("physical_gpus") or []:
            if gpu in used_gpus:
                raise ProtocolError(
                    f"物理卡 {gpu} 冲突：{used_gpus[gpu]} 与 {label} 不能同时占用同一张卡")
            used_gpus[gpu] = label
        endpoint = plan.get("endpoint") or {}
        if endpoint.get("mode") == "static":
            key = (endpoint.get("master_addr"), endpoint.get("master_port"))
            if key in used_endpoints:
                raise ProtocolError(
                    f"静态端点 {key[0]}:{key[1]} 冲突：{used_endpoints[key]} 与 {label} "
                    "不能共用端点（只有同一任务的两个 rank 可共享）")
            used_endpoints[key] = label
        for name in ("config_path", "run_dir", "train_out"):
            value = str(plan.get(name))
            if value in used_paths and used_paths[value] != label:
                raise ProtocolError(
                    f"输出/配置路径冲突（{name}={value}）：{used_paths[value]} 与 {label}")
            used_paths[value] = label
    return True


# ---------------------------------------------------------------- 展示与 CLI
def format_plan(plan):
    """把 dry-run 计划排成可读文本（真实命令/环境/物理卡/端口/输出目录）。"""
    endpoint = plan["endpoint"]
    if endpoint["mode"] == "static":
        endpoint_text = (f"{endpoint['master_addr']}:{endpoint['master_port']} "
                         f"(static, shared_by_ranks={endpoint['shared_by_ranks']})")
    else:
        endpoint_text = "single_process（纯点单进程入口，不使用 torchrun 端口）"
    lines = [
        "V3 dry-run（仅打印计划；不执行命令、不启动训练、不连接服务器、不占位）",
        f"slot/static_id : {plan['slot']} / {plan['static_id']}    run_id: {plan['run_id']}",
        (f"stage          : {plan['stage']}（阶段 {plan['stage_index']}）    "
         f"model: {plan['model']}    group: {plan['group']}"),
        (f"identity       : seed={plan['seed']}（{plan['seed_name']}）  treatment={plan['treatment']}  "
         f"train_view={plan['train_view']}  input_strategy={plan['input_strategy']}  "
         f"conditions={plan['conditions']}"),
        (f"layout         : {plan['layout']['allocation']}    launcher={plan['layout']['launcher']}    "
         f"resume={plan['resume']}"),
        (f"physical_gpus  : {plan['physical_gpus']}    logical_gpus: {plan['logical_gpus']}    "
         f"CUDA_VISIBLE_DEVICES={plan['cuda_visible_devices']}"),
        f"endpoint       : {endpoint_text}",
        f"cwd            : {plan['cwd']}",
        f"config         : {plan['config_path']}",
        "输出目录:",
        f"  run_dir/train_out : {plan['output_dirs']['train_out']}",
        f"  model_dir         : {plan['output_dirs']['model_dir']}",
        f"  eval_root         : {plan['output_dirs']['eval_root']}    ({plan['output_dirs']['eval_layout']})",
        f"  weights           : last={plan['output_dirs']['weights']['last']}",
        f"                      best={plan['output_dirs']['weights']['best']}",
        f"                      resume={plan['output_dirs']['weights']['resume']}",
        f"protocol_hash  : {plan['protocol_hash']}",
        f"protocol_json  : sha256={plan['protocol_json_sha256']}",
        "环境:",
    ]
    lines += [f"  {key}={value}" for key, value in plan["env"].items()]
    lines += [
        "命令（真实 argv；dry-run 不执行）:",
        "  " + plan["command_line"],
        "完整 shell（cwd=full_training；仅打印）:",
        "  " + plan["shell"],
    ]
    eval_plans = plan.get("eval_plans") or []
    lines.append(f"评测计划（共 {len(eval_plans)} 条；真实 argv；dry-run 仅本地打印、不执行）:")
    lines.append(f"  --out 统一: {plan.get('eval_output_root')}    布局: {plan.get('eval_layout')}")
    for item in eval_plans:
        lines.append(
            f"  [{item['label']}]  gpu={item['gpu']}  weight={item['weight']}")
        lines.append(f"    output_dir: {item['output_dir']}")
        lines.append(f"    command   : {item['command_line']}")
    lines.append("说明:")
    lines += [f"  - {note}" for note in plan["notes"]]
    return "\n".join(lines)


def _format_slots_table(registry):
    lines = ["V3 登记名额（13 个正式训练位；s1=24549500, s2=24549501）",
             "slot  phase            stage  默认seed  gpu  登记模型（模型= treatment / train_view / input_strategy）"]
    for slot, spec in registry["slots"].items():
        options = []
        for entry in spec["allowed"]:
            base = registry["models"][entry["model"]]
            treatment = entry.get("treatment", base["treatment"])
            view = entry.get("train_view", base["train_view"])
            strategy = entry.get("input_strategy", base["input_strategy"])
            options.append(f"{entry['model']}={treatment}/{view}/{strategy}")
        suffix = []
        if spec.get("requires_trigger"):
            suffix.append("需触发证据")
        if spec.get("requires_lock"):
            suffix.append("需锁定候选证据")
        lines.append(
            f"{slot:<5} {spec['phase']:<16} {spec['stage']:<7} {spec['seed']:<8} "
            f"{spec.get('preferred_gpu')!s:<4} {', '.join(options)}"
            + (f"  [{'；'.join(suffix)}]" if suffix else ""))
    return "\n".join(lines)


def _evidence_from_args(args):
    evidence = {}
    if getattr(args, "evidence", None):
        source = Path(args.evidence)
        try:
            evidence = json.loads(source.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ProtocolError(f"找不到证据文件：{source}") from error
        except json.JSONDecodeError as error:
            raise ProtocolError(f"证据文件不是合法 JSON：{source}：{error}") from error
        if not isinstance(evidence, dict):
            raise ProtocolError("证据文件顶层必须是 dict")
        evidence = copy.deepcopy(evidence)
    if getattr(args, "started_slots", None) is not None:
        items = [item.strip() for item in args.started_slots.split(",") if item.strip()]
        evidence["started_slots"] = items
    if getattr(args, "closed_slots", None) is not None:
        items = [item.strip() for item in args.closed_slots.split(",") if item.strip()]
        evidence["closed_slots"] = items
    if getattr(args, "trigger", None):
        triggers = evidence.setdefault("triggers", {})
        if not isinstance(triggers, dict):
            raise ProtocolError("evidence.triggers 必须是 dict")
        for item in args.trigger:
            if "=" in item:
                slot, model = item.split("=", 1)
                triggers[slot.strip()] = {"triggered": True, "model": model.strip()}
            else:
                triggers[item.strip()] = {"triggered": True}
    if getattr(args, "lock_model", None):
        locks = evidence.setdefault("locks", {})
        if not isinstance(locks, dict):
            raise ProtocolError("evidence.locks 必须是 dict")
        locks["candidate"] = {"model": args.lock_model, "confirmed": True}
    return evidence


def _int_or_seed(value):
    try:
        return int(value)
    except ValueError:
        return value  # 's1'/'s2' 交给 validate_slot 校验


def _ensure_utf8_stdio():
    """Windows 本地默认 GBK stdout 下输出含 U+2212 等字符的 JSON/说明时避免 UnicodeEncodeError。

    仅在流支持 reconfigure（TextIOWrapper）时改编码；不影响生成配置内容或文件写入编码。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):
            pass


def _add_common(parser, *, generate):
    parser.add_argument("--slot", required=True, help="登记名额：E01..E08 / C01..C03 / V01..V02")
    parser.add_argument("--run-id", default=None, help="实际唯一 run_id（默认按 slot_model_seed_r01 生成）")
    parser.add_argument("--model", default=None, help="登记模型（多选一名额必填）")
    parser.add_argument("--treatment", default=None, help="必须与登记 treatment 一致（缺省取登记值）")
    parser.add_argument("--train-view", default=None, help="six | only_front | none")
    parser.add_argument("--input-strategy", default=None,
                        help="six_view | only_front | point_only | camera_dropout")
    parser.add_argument("--seed", default=None, type=_int_or_seed,
                        help="24549500(s1) | 24549501(s2) | s1 | s2；缺省取登记默认种子")
    parser.add_argument("--evidence", default=None, help="证据 JSON 文件（triggers/locks/started_slots/closed_slots）")
    parser.add_argument("--started-slots", default=None, help="逗号分隔：已正式启动的名额")
    parser.add_argument("--closed-slots", default=None, help="逗号分隔：已跳过/关闭、禁止回填的名额")
    parser.add_argument("--trigger", action="append", default=[], metavar="SLOT[=MODEL]",
                        help="触发证据（可重复），如 --trigger E04=F05a-Z")
    parser.add_argument("--lock-model", default=None, help="C02/V02 的锁定候选模型")
    parser.add_argument("--resume", action="store_true", help="同一 run 从真实断点续训（不占新位）")
    parser.add_argument("--nproc", type=int, default=1, choices=(1, 2),
                        help="每个任务的进程/卡数：1=单卡×12；2=双卡 2×6 回退（仅融合，共用端点）")
    if generate:
        parser.add_argument("--out-dir", default=None,
                            help="有效配置输出目录（默认 runs/v3/configs；禁止写入 experiments/）")
    else:
        parser.add_argument("--config-out-dir", default=None,
                            help="有效配置输出目录（默认 runs/v3/configs）")
        parser.add_argument("--run-root", default=None, help="运行输出根目录（默认 runs/v3）")
        parser.add_argument("--gpu", default=None, help="物理卡 0|1；缺省用登记 preferred_gpu")
        parser.add_argument("--port", default=None, help="静态端口 29531|29532；缺省按卡/协议取")
        parser.add_argument("--paths", default="configs/paths.local.json", help="paths 文件参数（传给训练入口）")
        parser.add_argument("--python", dest="python_exe", default="python", help="纯点入口使用的 python 可执行名")
        parser.add_argument("--torchrun", dest="torchrun_exe", default="torchrun", help="torchrun 可执行名")
        parser.add_argument("--eval-role", default=None,
                            help="评测角色过滤：last | best | last,best（缺省全列）；none 表示不列评测")
        parser.add_argument("--eval-tta", default=None,
                            help="评测 TTA 过滤：1 | 10 | 1,10（缺省按登记全列）")
        parser.add_argument("--eval-gpu", default=None,
                            help="评测用物理卡 0|1（缺省沿用训练物理卡）")
        parser.add_argument("--json", action="store_true", help="输出完整计划 JSON（含 effective_config）")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m experiments.v3.configgen",
        description=("V3 配置生成与 dry-run（cwd=full_training）。只生成配置/打印计划，"
                     "不启动训练、不连接服务器、不占位。"),
        epilog="示例：python -m experiments.v3.configgen dry-run --slot E01 --run-id E01_s1_d0_v3_r01")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="生成不覆盖旧配置的 V3 有效配置 JSON")
    _add_common(generate, generate=True)
    dry = sub.add_parser("dry-run", help="打印真实命令/环境/物理卡/静态端口/输出目录（不启动）")
    _add_common(dry, generate=False)
    sub.add_parser("list", help="列出 13 个登记名额与可选模型")
    show = sub.add_parser("show", help="查看某名额的登记选项与规则")
    show.add_argument("--slot", required=True)
    sub.add_parser("check", help="核对 v3_protocol.json 与 slots.json 一致、登记文件存在")
    return parser


def main(argv=None):
    # 先统一 stdio 为 UTF-8，再解析/打印；Windows GBK 控制台下 --json/普通输出不再因
    # ensure_ascii=False 的 U+2212 等字符报 UnicodeEncodeError（exit 1）。
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print(_format_slots_table(proto.load_slots()))
            return 0
        if args.command == "check":
            summary = proto.verify_registry()
            print("V3 协议与名额登记自检通过：")
            print(f"  名额({len(summary['slots'])})：{', '.join(summary['slots'])}")
            print(f"  模型({len(summary['models'])})：{', '.join(summary['models'])}")
            print(f"  阶段计数：{summary['counts']}  上限合计={proto.load_protocol()['budget']['max_full_starts']}")
            print(f"  protocol_json_sha256={summary['protocol_json_sha256']}")
            return 0
        if args.command == "show":
            registry = proto.load_slots()
            if args.slot not in registry["slots"]:
                raise ProtocolError(f"未知名额 {args.slot!r}；登记名额为 {', '.join(registry['slots'])}")
            spec = registry["slots"][args.slot]
            payload = {
                "slot": args.slot,
                "phase": spec["phase"],
                "stage": spec["stage"],
                "planned_method": spec.get("planned_method"),
                "reference": spec.get("reference"),
                "seeds": spec["seeds"],
                "default_seed": spec["seed"],
                "requires_trigger": bool(spec.get("requires_trigger")),
                "trigger_rule": spec.get("trigger_rule"),
                "requires_lock": bool(spec.get("requires_lock")),
                "preferred_gpu": spec.get("preferred_gpu"),
                "note": spec.get("note"),
                "options": proto.slot_options(args.slot, registry),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        evidence = _evidence_from_args(args)
        if args.command == "generate":
            path = generate_config(
                args.slot, args.run_id, args.out_dir, model=args.model,
                treatment=args.treatment, train_view=args.train_view,
                input_strategy=args.input_strategy, seed=args.seed, nproc=args.nproc,
                evidence=evidence, resume=args.resume)
            config = json.loads(path.read_text(encoding="utf-8"))
            v3 = config["v3"]
            print(f"已生成 V3 有效配置：{path}")
            print(f"  slot={v3['slot']} run_id={v3['run_id']} model={v3['model']} "
                  f"treatment={v3['treatment']} seed={v3['seed']}({v3['seed_name']}) "
                  f"train_view={v3['train_view']} input_strategy={v3['input_strategy']}")
            print(f"  protocol_hash={v3['protocol_hash']}")
            print(f"  protocol_json_sha256={v3['protocol_json_sha256']}")
            return 0
        if args.command == "dry-run":
            if args.eval_role is None:
                eval_roles = None
            elif args.eval_role.strip().lower() == "none":
                eval_roles = []
            else:
                eval_roles = [item.strip() for item in args.eval_role.split(",") if item.strip()]
            eval_ttas = ([item.strip() for item in args.eval_tta.split(",") if item.strip()]
                         if args.eval_tta else None)
            plan = dry_run(
                args.slot, args.run_id, args.run_root, config_out_dir=args.config_out_dir,
                model=args.model, treatment=args.treatment, train_view=args.train_view,
                input_strategy=args.input_strategy, seed=args.seed, nproc=args.nproc,
                gpu=args.gpu, port=args.port, paths=args.paths, evidence=evidence,
                resume=args.resume, python_exe=args.python_exe,
                torchrun_exe=args.torchrun_exe, eval_roles=eval_roles,
                eval_ttas=eval_ttas, eval_gpu=args.eval_gpu)
            if args.json:
                print(json.dumps(plan, ensure_ascii=False, indent=2))
            else:
                print(format_plan(plan))
            return 0
        parser.error(f"未知子命令：{args.command}")
    except ProtocolError as error:
        print(f"V3 错误：{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ROOT", "ProtocolError", "resolve_layout", "build_effective_config",
    "generate_config", "effective_config_path", "render_config", "default_run_id",
    "dry_run", "validate_launch_set", "format_plan", "eval_matrix", "is_tta10_run",
    "FAMILY_EVAL", "FIXED_TTA10_SLOTS", "main",
]
