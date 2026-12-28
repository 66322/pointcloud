"""R07 Utonia 下游复现的离线预检与来源记录。

只读官方 Pointcept 检出、配置原文、权重文件与数据目录；不改官方仓库、不联网、
不启动训练。核对失败即报错（``--strict``）或登记为阻塞（默认）。

用法：
    python prepare.py --dry-run                       # 无路径也能跑：打印协议摘要与阻塞
    python prepare.py --dry-run --official-root /path/to/Pointcept
    python prepare.py --official-root ... --data-root /path/to/data/nuscenes \
        --weights-dir /path/to/weights            # 真实预检，写 provenance.json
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
    """把 Pointcept 配置里的字面量 / dict(...) / 名称引用求值成 Python 对象。"""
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
        container = _eval(node.value, names)
        key = _eval(node.slice, names)
        return container[key]
    raise TypeError(f"不支持的配置表达式：{ast.dump(node)[:80]}")


def load_config(path):
    """按文件顺序求值顶层赋值；返回 dict（``_base_`` 单独返回）。"""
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
    """按出现顺序保存同类 transform 列表（同一 stage 里 RandomScale 出现两次）。"""
    out = {}
    for item in stage_cfg.get("transform", []) or []:
        out.setdefault(item["type"], []).append(item)
    return out


def _one(transforms, name):
    items = transforms.get(name) or []
    return items[0] if items else {}


# ---------------------------------------------------------------- 逐项核对
def check_stage(proto_stage, cfg):
    """返回 (checks, mismatches)。只核对 protocol 里登记了的字段。"""
    checks, bad = [], []

    def add(label, expected, actual):
        ok = expected == actual
        checks.append({"item": label, "expected": expected, "actual": actual, "ok": ok})
        if not ok:
            bad.append(f"{label}: 期望 {expected!r} 实际 {actual!r}")

    simple = {
        "batch_size": "batch_size",
        "num_worker": "num_worker",
        "mix_prob": "mix_prob",
        "epoch": "epoch",
        "eval_epoch": "eval_epoch",
        "optimizer.lr": "optimizer.lr",
        "optimizer.weight_decay": "optimizer.weight_decay",
        "scheduler.max_lr": "scheduler.max_lr",
        "scheduler.pct_start": "scheduler.pct_start",
        "scheduler.div_factor": "scheduler.div_factor",
        "scheduler.final_div_factor": "scheduler.final_div_factor",
        "backbone_out_channels": "model.backbone_out_channels",
        "enc_mode": "model.backbone.enc_mode",
        "freeze_encoder": "model.backbone.freeze_encoder",
        "dec_depths": "model.backbone.dec_depths",
        "dec_channels": "model.backbone.dec_channels",
        "dec_num_head": "model.backbone.dec_num_head",
    }
    for key, dotted in simple.items():
        if key in proto_stage:
            add(key, proto_stage[key], _dig(cfg, dotted))

    if "optimizer" in proto_stage:
        add("optimizer.type", proto_stage["optimizer"]["type"], _dig(cfg, "optimizer.type"))
    if "scheduler" in proto_stage:
        add("scheduler.type", proto_stage["scheduler"]["type"], _dig(cfg, "scheduler.type"))
        if "anneal_strategy" in proto_stage["scheduler"]:
            add("anneal_strategy", proto_stage["scheduler"]["anneal_strategy"],
                _dig(cfg, "scheduler.anneal_strategy"))
    if "param_dicts" in proto_stage:
        expected = [(item["keyword"], item.get("lr")) for item in proto_stage["param_dicts"]]
        actual = [(item.get("keyword"), item.get("lr")) for item in (cfg.get("param_dicts") or [])]
        add("param_dicts(keyword,lr)", expected, actual)

    model = cfg.get("model", {})
    backbone = model.get("backbone", {})
    add("model.num_classes", 16, model.get("num_classes"))
    add("backbone.type", "PT-v3m3", backbone.get("type"))
    add("backbone.in_channels", 9, backbone.get("in_channels"))
    add("backbone.enc_channels", [54, 108, 216, 432, 576], backbone.get("enc_channels"))
    add("criteria", ["CrossEntropyLoss", "LovaszLoss"],
        [item["type"] for item in model.get("criteria", [])])
    if proto_stage.get("freeze", "").startswith("无冻结"):
        add("freeze_backbone", False, model.get("freeze_backbone"))
    elif "freeze_backbone=True" in proto_stage.get("freeze", ""):
        add("freeze_backbone", True, model.get("freeze_backbone"))

    train = _dig(cfg, "data.train", {}) or {}
    add("data.train.type", "NuScenesImagePointDataset", train.get("type"))
    add("data.train.if_sweep", False, train.get("if_sweep"))
    add("data.train.if_img", False, train.get("if_img"))
    transforms = _transforms(train)
    add("train RandomScale 序列", [[0.2, 0.2], [0.9, 1.1]],
        [item.get("scale") for item in transforms.get("RandomScale", [])])
    add("train GridSample grid_size 序列", [0.01],
        [item.get("grid_size") for item in transforms.get("GridSample", [])])
    add("train feat_keys", ["coord", "color", "normal"], _one(transforms, "Collect").get("feat_keys"))
    add("train NormalizeColor", True, bool(transforms.get("NormalizeColor")))

    want_nocolor = "nocolor" in proto_stage["config"]
    want_nonormal = "nonormal" in proto_stage["config"]
    drop = [(item.get("drop_ratio"), item.get("drop_application_ratio"))
            for item in transforms.get("RandomDropColor", [])]
    add("train RandomDropColor(1.0,1.0) 次数", 1 if want_nocolor else 0, len(drop))
    if drop:
        add("train RandomDropColor 参数", (1.0, 1.0), drop[0])
    drop_n = [(item.get("drop_ratio"), item.get("drop_application_ratio"))
              for item in transforms.get("RandomDropNormal", [])]
    add("train RandomDropNormal(1.0,1.0) 次数", 1 if want_nonormal else 0, len(drop_n))
    if drop_n:
        add("train RandomDropNormal 参数", (1.0, 1.0), drop_n[0])

    hooks = {item["type"]: item for item in cfg.get("hooks", [])}
    add("CheckpointLoader.keywords", "module.student.backbone",
        (hooks.get("CheckpointLoader") or {}).get("keywords"))
    add("CheckpointLoader.replacement", "module.backbone",
        (hooks.get("CheckpointLoader") or {}).get("replacement"))
    add("PreciseEvaluator.test_last", False, (hooks.get("PreciseEvaluator") or {}).get("test_last"))
    add("CheckpointSaver.save_freq", None, (hooks.get("CheckpointSaver") or {}).get("save_freq"))
    add("test aug_transform 组数", 10,
        len(_dig(cfg, "data.test.test_cfg.aug_transform", []) or []))
    return checks, bad


def derive_budget(cfg, frames):
    """按引擎语义推出每外层轮步数与总更新数（gradient_accumulation_steps=1）。"""
    batch = cfg["batch_size"]
    loop = cfg["epoch"] // cfg["eval_epoch"]
    dataset_len = frames * loop
    steps = dataset_len // batch  # drop_last=True（len(train)>batch_size）
    accum = cfg.get("gradient_accumulation_steps", 1)
    total = steps * cfg["eval_epoch"] // accum
    return {"data_loop": loop, "dataset_len": dataset_len, "steps_per_outer_epoch": steps,
            "outer_epochs": cfg["eval_epoch"], "optimizer_updates_total": total}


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
    base = Path(root) / "configs" / "utonia"
    for key, stage in proto["stages"].items():
        path = Path(root) / stage["config"]
        if not path.is_file():
            bad.append(f"[{key}] 缺少官方配置 {path}")
            continue
        cfg, base_files = load_config(path)
        checks, mismatches = check_stage(stage, cfg)
        budget = derive_budget(cfg, proto["budget"]["train_frames"])
        out[key] = {"path": stage["config"], "sha256": provenance.sha256_file(path),
                    "_base_": base_files, "checks": checks, "budget": budget}
        bad += [f"[{key}] {item}" for item in mismatches]
        if key in ("lin", "dec", "ft"):
            proto_budget = proto["budget"]
            for field in ("optimizer_updates_total", "steps_per_outer_epoch", "data_loop"):
                if budget[field] != proto_budget[field]:
                    bad.append(f"[{key}] {field}: 配置推出 {budget[field]} != 登记 {proto_budget[field]}")
    return out, bad


def check_weights(weights_dir, proto, do_hash):
    out, bad = {}, []
    if not weights_dir:
        return {"status": "not_checked", "reason": "未提供 --weights-dir"}, []
    for item in proto["weights"]:
        path = Path(weights_dir) / item["file"]
        record = {"role": item["role"], "path": str(path), "expected_bytes": item["bytes"]}
        if not path.is_file():
            record["status"] = "missing"
            if item["role"] == "primary":
                bad.append(f"缺少主权重 {path}")
        else:
            record["bytes"] = path.stat().st_size
            record["status"] = "ok" if record["bytes"] == item["bytes"] else "size_mismatch"
            if do_hash:
                record["sha256"] = provenance.sha256_file(path)
                record["sha256_ok"] = record["sha256"] == item["sha256"]
            if record["status"] != "ok":
                bad.append(f"权重大小不符 {path}：{record['bytes']} != {item['bytes']}")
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
        cams = first.get("cams") or {}
        out[split] = {
            "count": len(entries),
            "count_ok": len(entries) == count,
            "has_gt_segment_path": "gt_segment_path" in first,
            "cams": sorted(cams)[:6],
            "cams_ok": len(cams) == 6,
        }
        if len(entries) != count:
            bad.append(f"{split} 帧数 {len(entries)} != {count}")
        if len(cams) != 6:
            bad.append(f"{split} 首条 info 缺 6 路相机（--with_camera 预处理未做？）")
    raw = root / "raw"
    out["raw_ok"] = raw.exists() and (raw / "samples").is_dir() and (raw / "lidarseg").is_dir()
    if not out["raw_ok"]:
        bad.append(f"缺少 {raw}/samples 或 {raw}/lidarseg（软链未建？）")
    out["blockers_ok"] = not bad
    return out, bad


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    parser = argparse.ArgumentParser(description="R07 Utonia 下游复现离线预检")
    parser.add_argument("--dry-run", action="store_true", help="只打印协议摘要，不写文件")
    parser.add_argument("--official-root", help="官方 Pointcept 检出目录")
    parser.add_argument("--data-root", help="data/nuscenes 目录（含 info/ 与 raw/）")
    parser.add_argument("--weights-dir", help="Utonia 权重所在目录")
    parser.add_argument("--hash-weights", action="store_true", help="额外计算权重 SHA-256（7 GB 较慢）")
    parser.add_argument("--out", help="provenance.json 输出路径（非 dry-run 默认本目录）")
    parser.add_argument("--strict", action="store_true", help="任一阻塞/不匹配即非零退出")
    args = parser.parse_args(argv)

    proto = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    sections, failures = {}, []

    print(f"== {proto['id']} {proto['title']}")
    print(f"官方仓库 {proto['official']['repo']} @ {proto['official']['commit']}")
    print(f"阶段 {list(proto['stages'])}；队列必做 {proto['queue']['required']}；"
          f"纯点对照 {proto['queue']['pure_point_comparison']}")

    if args.official_root:
        sections["official"] = check_official(args.official_root, proto)
        if not sections["official"]["ok"]:
            failures.append(f"官方检出不符合登记 commit：{sections['official'].get('reason')}")
        configs, bad = check_configs(args.official_root, proto)
        sections["configs"] = configs
        failures += bad
    else:
        sections["official"] = {"status": "not_checked", "expected_commit": proto["official"]["commit"]}
        failures.append("未提供 --official-root，官方 commit/配置未核对")

    sections["weights"], bad = check_weights(args.weights_dir, proto, args.hash_weights)
    failures += bad
    sections["data"], bad = check_data(args.data_root, proto)
    failures += bad
    sections["protocol_blockers"] = proto["blockers"]
    sections["leakage"] = proto["leakage"]
    sections["adaptation"] = proto["adaptation"]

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
