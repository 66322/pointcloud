"""V3 有效配置的 CPU 自检（不导入 pointcept、不读数据、不写训练产物）。

只校验 V3 生成配置的身份、名额、种子白名单、布局和 TTA 声明；旧配置仍走各自原有自检。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import protocol as protocol_mod


def check_training_config(config_path, *, expected_family=None, expected_group=None):
    """返回通过的检查名列表；任一项不成立抛 ValueError/SystemExit。"""
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    v3 = config.get("v3") or {}
    if not v3.get("enabled"):
        raise ValueError(f"不是 V3 有效配置：{path}")
    passed = []
    protocol_mod.verify_config_protocol_hash(config)
    passed.append("v3:protocol-hash")

    slot = v3["slot"]
    model = v3["model"]
    treatment = v3["treatment"]
    train_view = v3["train_view"]
    strategy = v3["input_strategy"]
    seed = int(config["protocol"]["seed"])
    evidence = {
        "triggers": {slot: {"triggered": True, "model": model, "reason": "self-check only"}},
        "locks": {"candidate": model},
    }
    if config.get("condition_recipe"):
        evidence["condition_recipe"] = config["condition_recipe"]
    identity = protocol_mod.validate_slot(
        slot, model=model, treatment=treatment, train_view=train_view,
        input_strategy=strategy, seed=seed, run_id=config["id"], evidence=evidence,
        protocol=protocol_mod.load_protocol(), registry=protocol_mod.load_slots(),
        check_budget=False)
    if identity["model"] != model or identity["treatment"] != treatment:
        raise AssertionError("validate_slot 返回的模型/组别与配置不一致")
    if any(identity[key] != v3[key] for key in ("family", "group", "conditions")):
        raise AssertionError("V3 条件配方与真实入口/组成模块不一致")
    names = set(v3["conditions"])
    if ((names & {"PI", "I+D2", "I-control"} and not names & {"I-continuous", "I08a", "I-layer"})
            or (names & {"PI", "P-control"} and not names & {"P10c", "C0"})):
        raise ValueError("组合/首对照的真实单项尚未指定，需提供 condition_recipe")
    if config["id"] != v3["run_id"]:
        raise AssertionError("顶层 id 与 v3.run_id 不一致")
    passed.append(f"v3:slot-identity:{slot}:{model}:seed={seed}:{train_view}/{strategy}")

    if expected_family is not None and v3["family"] != expected_family:
        raise AssertionError(f"配置 family={v3['family']} 与入口 {expected_family} 不一致")
    if expected_group is not None and v3["group"] != expected_group:
        raise AssertionError(f"配置 group={v3['group']} 与入口 {expected_group} 不一致")
    passed.append("v3:family-and-group")

    body = config["protocol"]
    if (int(body["epochs"]), int(config["validation_frames"])) != (50, 6019):
        raise AssertionError("V3 必须是 50 轮 / 6019 帧开发验证")
    world = int(v3["layout"]["world_size"])
    per_gpu = int(body["batch_size"])
    if int(body["gpus"]) != world or per_gpu * world != 12 or int(body["global_batch_size"]) != 12:
        raise AssertionError("V3 布局必须是全局 batch 12（1×12 或 2×6）")
    if v3["family"] == "ptv3_base" and world != 1:
        raise AssertionError("T0-new 当前只登记单卡 1×12")
    passed.append(f"v3:layout:{world}x{per_gpu}=12")

    ev = config["eval"]
    if int(ev.get("tta", 0)) != 1 or int(ev.get("exploration_tta", 0)) != 1:
        raise AssertionError("V3 探索默认 TTA=1 显式恒等")
    if list(ev.get("tta_values", [])) != [1, 10] or list(ev.get("tta10_roles", [])) != ["last"]:
        raise AssertionError("V3 TTA 声明必须是 [1,10] 且 tta10 仅 last")
    if ev.get("primary") != "last":
        raise AssertionError("V3 主角色必须是 last")
    passed.append("v3:eval-tta-policy")

    if v3["family"] == "ptv3_base":
        if (slot, model, treatment, train_view, strategy) != (
                "C03", "T0-new", "t0_new", "none", "point_only"):
            raise AssertionError("V3 纯点只能是 C03/T0-new/none/point_only")
        if list(ev.get("conditions", [])) != ["none"]:
            raise AssertionError("V3 T0-new 只评 none")
        passed.append("v3:t0-new-only-s1-none")
    else:
        expected_conditions = (["only_front", "none"] if train_view == "only_front"
                               else ["clean", "only_front", "none"])
        if list(ev.get("conditions", [])) != expected_conditions:
            raise AssertionError(f"V3 条件集合 {ev.get('conditions')} != {expected_conditions}")
        passed.append("v3:conditions-match-train-view")
    return passed
