"""R08 VINO 下游复现的离线预检与来源记录。

只读官方 VINO 检出、配置原文、权重文件与数据目录；不改官方仓库、不联网、不训练。
核对失败即报错（``--strict``）或登记为阻塞（默认）。

用法：
    python prepare.py --dry-run                       # 无路径也能跑：打印协议摘要与阻塞
    python prepare.py --dry-run --official-root /path/to/VINO
    python prepare.py --official-root ... --data-root /path/to/data/nuscenes \
        --weights-dir /path/to/weights/vino       # 真实预检，写 provenance.json
"""
from __future__ import annotations

import argparse
import ast
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from _shared import provenance  # noqa: E402


# ---------------------------------------------------------------- 配置解析
def _eval(node, names):
    """把 VINO 配置里的字面量 / dict(...) / 名称引用求值成 Python 对象。"""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise KeyError(f"配置里引用了未定义名字 {node.id}")
        return names[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(item, names) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {_eval(k, names): _eval(v, names) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {kw.arg: _eval(kw.value, names) for kw in node.keywords}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand, names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _eval(node.left, names) / _eval(node.right, names)
    if isinstance(node, ast.Subscript):
        return _eval(node.value, names)[_eval(node.slice, names)]
    raise TypeError(f"不支持的配置表达式：{ast.dump(node)[:80]}")


def load_config(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names, base = {}, None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "_base_":
            base = _eval(node.value, names)
            continue
        names[target.id] = _eval(node.value, names)
    return names, base


def _dig(cfg, dotted, default=None):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _transforms(stage_cfg):
    out = {}
    for item in stage_cfg.get("transform", []) or []:
        out.setdefault(item["type"], []).append(item)
    return out


def _one(transforms, name):
    items = transforms.get(name) or []
    return items[0] if items else {}


# ---------------------------------------------------------------- 逐项核对
def check_stage(proto_stage, cfg):
    checks, bad = [], []

    def add(label, expected, actual):
        ok = expected == actual
        checks.append({"item": label, "expected": expected, "actual": actual, "ok": ok})
        if not ok:
            bad.append(f"{label}: 期望 {expected!r} 实际 {actual!r}")

    simple = {
        "batch_size": "batch_size",
        "num_worker": "num_worker",
        "epoch": "epoch",
        "eval_epoch": "eval_epoch",
        "backbone_out_channels": "model.backbone_out_channels",
        "backbone_concat_last_n": "model.backbone.concat_last_n",
        "up_mlp_dim": "model.backbone.up_mlp_dim",
    }
    for key, dotted in simple.items():
        if key in proto_stage:
            add(key, proto_stage[key], _dig(cfg, dotted))
    for key in ("clip_grad", "mix_prob"):
        if key in proto_stage:
            add(key, proto_stage[key], cfg.get(key, 0 if key == "mix_prob" else None))
    if "optimizer" in proto_stage:
        for key in ("type", "lr", "weight_decay"):
            add(f"optimizer.{key}", proto_stage["optimizer"][key], _dig(cfg, f"optimizer.{key}"))
    if "scheduler" in proto_stage:
        for key in ("type", "max_lr", "pct_start", "anneal_strategy", "div_factor",
                    "final_div_factor"):
            add(f"scheduler.{key}", proto_stage["scheduler"][key], _dig(cfg, f"scheduler.{key}"))
    if "param_dicts" in proto_stage:
        expected = [(item["keyword"], item["lr"]) for item in proto_stage["param_dicts"]]
        actual = [(item.get("keyword"), item.get("lr")) for item in (cfg.get("param_dicts") or [])]
        add("param_dicts(keyword,lr)", expected, actual)
    elif "param_dicts" in proto_stage or proto_stage.get("param_dicts") is None:
        if "param_dicts" in proto_stage:
            add("param_dicts", None, cfg.get("param_dicts"))

    model, backbone = cfg.get("model", {}), _dig(cfg, "model.backbone", {})
    add("model.num_classes", 16, model.get("num_classes"))
    add("backbone.type", "Volt", backbone.get("type"))
    add("backbone.in_channels", 7, backbone.get("in_channels"))
    add("backbone.embed_dim", 768, backbone.get("embed_dim"))
    add("backbone.depth", 12, backbone.get("depth"))
    add("backbone.num_heads", 12, backbone.get("num_heads"))
    add("backbone.num_register_tokens", 16, backbone.get("num_register_tokens"))
    add("backbone.tokenizer_mean_pool", True, backbone.get("tokenizer_mean_pool"))
    add("freeze_backbone", proto_stage["freeze"].startswith("freeze_backbone=True"),
        model.get("freeze_backbone"))
    add("criteria", ["CrossEntropyLoss", "LovaszLoss"],
        [item["type"] for item in model.get("criteria", [])])
    if "criteria" in proto_stage:
        add("CE label_smoothing", 0.1, model["criteria"][0].get("label_smoothing"))
    else:
        add("CE label_smoothing(未启用)", None, model["criteria"][0].get("label_smoothing"))

    train = _dig(cfg, "data.train", {}) or {}
    add("data.train.type", "NuScenesDataset", train.get("type"))
    add("data.train.sweeps", 10, train.get("sweeps"))
    transforms = _transforms(train)
    add("train EstimateNormal.k", 30, _one(transforms, "EstimateNormal").get("k"))
    add("train CenterShift.apply_z", True, _one(transforms, "CenterShift").get("apply_z"))
    add("train GridSample.grid_size", [0.05],
        [item.get("grid_size") for item in transforms.get("GridSample", [])])
    add("train SphereCrop.sample_rate", 0.6, _one(transforms, "SphereCrop").get("sample_rate"))
    add("train feat_keys", ["strength", "proj"], _one(transforms, "Collect").get("feat_keys"))
    add("train NormalToProj", True, bool(transforms.get("NormalToProj")))
    add("train 无 color 特征", False,
        "color" in json.dumps(_one(transforms, "Collect").get("feat_keys") or []))

    hooks = {item["type"]: item for item in cfg.get("hooks", [])}
    add("CheckpointLoader.keywords", "module.", (hooks.get("CheckpointLoader") or {}).get("keywords"))
    add("CheckpointLoader.replacement", "module.backbone.",
        (hooks.get("CheckpointLoader") or {}).get("replacement"))
    add("PreciseEvaluator.test_last", False, (hooks.get("PreciseEvaluator") or {}).get("test_last"))
    add("CheckpointSaver.save_freq", None, (hooks.get("CheckpointSaver") or {}).get("save_freq"))
    add("test 预降采样 grid", 0.025,
        (_one(_transforms(_dig(cfg, "data.test", {}) or {}), "GridSample")).get("grid_size"))
    add("test voxelize grid", 0.05, _dig(cfg, "data.test.test_cfg.voxelize.grid_size"))
    add("test aug_transform 组数", 10, len(_dig(cfg, "data.test.test_cfg.aug_transform", []) or []))
    return checks, bad


def derive_budget(cfg, frames):
    batch = cfg["batch_size"]
    loop = cfg["epoch"] // cfg["eval_epoch"]
    dataset_len = frames * loop
    steps = dataset_len // batch  # drop_last=True
    accum = cfg.get("gradient_accumulation_steps", 1)
    return {"data_loop": loop, "dataset_len": dataset_len, "steps_per_outer_epoch": steps,
            "outer_epochs": cfg["eval_epoch"],
            "optimizer_updates_total": steps * cfg["eval_epoch"] // accum}


# ---------------------------------------------------------------- 资产核对
def check_official(root, proto):
    commit = proto["official"]["commit"]
    state = provenance.git_head(Path(root))
    ok = state["sha"] == commit and not state["dirty"]
    detail = {"path": str(Path(root)), **state, "expected_commit": commit, "ok": ok}
    if not ok:
        detail["reason"] = "commit 不匹配或有未提交改动"
    return detail


def check_configs(root, proto):
    out, bad = {}, []
    seen = {}
    for key, stage in proto["stages"].items():
        path = Path(root) / stage["config"]
        if not path.is_file():
            bad.append(f"[{key}] 缺少官方配置 {path}")
            continue
        if stage["config"] in seen:            # s1/s2 共用同一配置
            out[key] = seen[stage["config"]]
            continue
        cfg, base_files = load_config(path)
        checks, mismatches = check_stage(stage, cfg)
        budget = derive_budget(cfg, proto["budget"]["train_frames"])
        entry = {"path": stage["config"], "sha256": provenance.sha256_file(path),
                 "_base_": base_files, "checks": checks, "budget": budget}
        seen[stage["config"]] = entry
        out[key] = entry
        bad += [f"[{key}] {item}" for item in mismatches]
        expected = proto["budget"]["lin" if "lin" in key else "ft"]
        for field, proto_field in (("data_loop", "data_loop"), ("dataset_len", "dataset_len"),
                                   ("steps_per_outer_epoch", "steps"),
                                   ("outer_epochs", "outer_epochs"),
                                   ("optimizer_updates_total", "optimizer_updates_total")):
            if budget[field] != expected[proto_field]:
                bad.append(f"[{key}] {field}: 配置推出 {budget[field]} != 登记 {expected[proto_field]}")
    return out, bad


def check_weights(weights_dir, proto, do_hash, role=None):
    if not weights_dir:
        return {"status": "not_checked", "reason": "未提供 --weights-dir"}, []
    out, bad = {}, []
    for item in proto["weights"]:
        if role and item["role"] != role:
            continue
        path = Path(weights_dir) / item["file"]
        record = {"role": item["role"], "path": str(path),
                  "expected_bytes": item["bytes"], "expected_sha256": item["sha256"]}
        if not path.is_file():
            record["status"] = "missing"
            bad.append(f"缺少{('主' if item['role'] == 'stage2' else '')}权重 {path}")
        else:
            record["bytes"] = path.stat().st_size
            if item["bytes"] is None:
                record["status"] = "present_size_unverified"
            else:
                record["status"] = "ok" if record["bytes"] == item["bytes"] else "size_mismatch"
                if record["status"] != "ok":
                    bad.append(f"权重大小不符 {path}：{record['bytes']} != {item['bytes']}")
            if do_hash:
                record["sha256"] = provenance.sha256_file(path)
                if item["sha256"] is None:
                    record["sha256_ok"] = "unverified_expected"
                else:
                    record["sha256_ok"] = record["sha256"] == item["sha256"]
        out[item["file"]] = record
    return out, bad


def check_data(data_root, proto):
    if not data_root:
        return {"status": "not_checked", "reason": "未提供 --data-root"}, []
    root = Path(data_root)
    info = root / "info"
    expect = {"train": 28130, "val": 6019}
    out, bad = {"path": str(root), "info_dir": str(info)}, []
    for split, count in expect.items():
        pkl = info / f"nuscenes_infos_10sweeps_{split}.pkl"
        if not pkl.is_file():
            bad.append(f"缺少 {pkl}")
            continue
        with pkl.open("rb") as stream:
            entries = pickle.load(stream)
        first = entries[0] if entries else {}
        out[split] = {
            "count": len(entries),
            "count_ok": len(entries) == count,
            "has_gt_segment_path": "gt_segment_path" in first,
            "has_gt_panoptic_path": "gt_panoptic_path" in first,
            "sweeps_in_info": len(first.get("sweeps") or []),
        }
        if len(entries) != count:
            bad.append(f"{split} 帧数 {len(entries)} != {count}")
        if "gt_panoptic_path" not in first:
            bad.append(f"{split} 首条 info 缺 gt_panoptic_path（dataset 会直接报错）")
    raw = root / "raw"
    out["raw_ok"] = raw.exists() and (raw / "samples").is_dir() and (raw / "lidarseg").is_dir()
    if not out["raw_ok"]:
        bad.append(f"缺少 {raw}/samples 或 {raw}/lidarseg（软链未建？）")
    out["blockers_ok"] = not bad
    return out, bad


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    parser = argparse.ArgumentParser(description="R08 VINO 下游复现离线预检")
    parser.add_argument("--dry-run", action="store_true", help="只打印协议摘要，不写文件")
    parser.add_argument("--official-root", help="官方 VINO 检出目录")
    parser.add_argument("--data-root", help="data/nuscenes 目录（含 info/ 与 raw/）")
    parser.add_argument("--weights-dir", help="vino_outdoor_stage{1,2}.pth 所在目录")
    parser.add_argument("--weight-role", choices=("stage1", "stage2"), help="单个下游阶段使用的初始化权重")
    parser.add_argument("--hash-weights", action="store_true", help="额外计算权重 SHA-256")
    parser.add_argument("--out", help="provenance.json 输出路径")
    parser.add_argument("--strict", action="store_true", help="任一阻塞/不匹配即非零退出")
    args = parser.parse_args(argv)

    proto = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    sections, failures = {}, []

    print(f"== {proto['id']} {proto['title']}")
    print(f"官方仓库 {proto['official']['repo']} @ {proto['official']['commit']}")
    print(f"阶段 {list(proto['stages'])}；权重 stage1/stage2 各一套，不重做预训练")

    if args.official_root:
        sections["official"] = check_official(args.official_root, proto)
        if not sections["official"]["ok"]:
            failures.append(f"官方检出不符合登记 commit：{sections['official'].get('reason')}")
        configs, bad = check_configs(args.official_root, proto)
        sections["configs"] = configs
        failures += bad
    else:
        sections["official"] = {"status": "not_checked",
                                "expected_commit": proto["official"]["commit"]}
        failures.append("未提供 --official-root，官方 commit/配置未核对")

    sections["weights"], bad = check_weights(args.weights_dir, proto, args.hash_weights, args.weight_role)
    failures += bad
    sections["data"], bad = check_data(args.data_root, proto)
    failures += bad
    sections["protocol_blockers"] = proto["blockers"]
    sections["leakage"] = proto["leakage"]
    sections["adaptation"] = proto["adaptation"]
    sections["budget"] = proto["budget"]

    print(f"\n-- 阻塞/不匹配 {len(failures)} 项")
    for item in failures:
        print(f"   * {item}")
    print(f"-- 已登记阻塞 {len(proto['blockers'])} 项（见 protocol.json）")

    if args.dry_run:
        print("\n[dry-run] 未写 provenance.json。")
        if args.out:
            provenance.write_json(args.out, {**sections, "failures": failures, "dry_run": True})
            print(f"[dry-run] 报告写入 {args.out}")
        return 1 if (args.strict and failures) else 0

    written = Path(args.out) if args.out else HERE / "provenance.json"
    if written.name == "provenance.json":
        provenance.record(written.parent, **sections, failures=failures)
    else:
        provenance.write_json(written, {"environment": provenance.collect_environment(),
                                        **sections, "failures": failures})
    print(f"\nprovenance 写入 {written}")
    return 1 if (args.strict and failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
