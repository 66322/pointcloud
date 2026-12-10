#!/usr/bin/env python3
"""实验清单自检：把「计划写了多少个」和 runs/ 里实际产出了多少个对成五个数。

用法:
  python scripts/check_manifest.py               # 完整自检
  python scripts/check_manifest.py --decl-only   # 只数计划，不查 runs/

退出码: 0 = 声明/实产/完成/命令核实全部对齐；1 = 有缺口。
这个退出码就是「没做完」的可执行定义。

口径（三种 plan schema 各自不同，脚本按 schema 判粒度）:
  phase4_suite_v1  单元 = stage（runs 目录名按 `<stage>__` 前缀聚合）
  proposal_v1      单元 = method（groups[*].methods 去重）
  screen_protocol / 平面协议  单元 = method
  suite 里 stage 之下的 job 数（如 33 stage 展开成 695 任务）不在本脚本核对范围。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "EXPERIMENTS.yaml"
RUNS = ROOT / "runs"

if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_manifest() -> list:
    if not MANIFEST.exists():
        sys.exit(f"找不到 {MANIFEST}")
    try:
        import yaml
    except ModuleNotFoundError:
        sys.exit("需要 PyYAML: pip install pyyaml")
    return (yaml.safe_load(MANIFEST.read_text(encoding="utf-8")) or {}).get("experiments") or []


def plan_units(protocol_rel: str):
    """返回 (单元列表, 单元粒度, 错误)。粒度: 'stage' | 'method'。"""
    path = ROOT / protocol_rel
    if not path.exists():
        return None, None, f"配置不存在: {protocol_rel}"
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, None, f"配置不是合法 JSON: {protocol_rel} ({exc})"

    schema = plan.get("schema")
    if schema == "phase4_suite_v1":
        stages = [s for s in plan.get("stages") or [] if isinstance(s, dict) and s.get("default", True)]
        ids = [str(s.get("id") or s.get("name") or "?") for s in stages]
        return (ids, "stage", None) if ids else (None, None, "phase4_suite_v1 没有启用的 stages")

    if schema == "proposal_v1":
        names: list[str] = []
        for group in (plan.get("groups") or {}).values():
            if isinstance(group, dict):
                names += [str(m) for m in group.get("methods") or []]
        names = sorted(set(names))
        return (names, "method", None) if names else (None, None, "proposal_v1 的 groups 里没有 methods")

    methods = plan.get("methods")
    if not isinstance(methods, list) and isinstance(plan.get("screen_protocol"), dict):
        methods = plan["screen_protocol"].get("methods")
    if isinstance(methods, list) and methods:
        return [str(m) for m in methods], "method", None
    return None, None, f"未知 plan schema（{schema or '无 schema'}）: 既没有 methods/stages/groups"


def status_of(path: Path) -> str:
    """只认 status.json 里的 status 字段；不做子串匹配。"""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("status", "unknown"))
    except (OSError, json.JSONDecodeError):
        return "unreadable"


def match_method(name: str, units: list) -> str | None:
    """目录名 → 方法名：取最长匹配（方法名含下划线，必须最长优先）。"""
    hits = [u for u in units
            if name == u or name.startswith(u + "_") or ("_" + u + "_") in name or name.endswith("_" + u)]
    return max(hits, key=len) if hits else None


def cmd_unverified(entry: dict) -> bool:
    cmd = (entry.get("cmd") or "").strip()
    return (not cmd) or ("TODO" in cmd.upper())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decl-only", action="store_true", help="只数计划，不查 runs/")
    args = ap.parse_args()

    items = load_manifest()
    if not items:
        print("EXPERIMENTS.yaml 没有任何条目")
        return 1

    declared = present = completed = 0
    missing: list[str] = []
    unverified: list[str] = []
    gaps: list[str] = []

    for entry in items:
        eid, rid, prot = entry.get("id", "?"), entry.get("run_id"), entry.get("protocol")
        if not rid or not prot:
            gaps.append(f"{eid}: 缺 run_id 或 protocol")
            continue

        units, kind, err = plan_units(prot)
        if err:
            gaps.append(f"{eid} ({rid}): {err}")
            continue
        declared += len(units)
        if cmd_unverified(entry):
            unverified.append(f"{eid} ({rid})")

        if args.decl_only:
            print(f"{eid:6s} {rid:32s} declared={len(units):4d} unit={kind}")
            continue

        base = RUNS / rid
        found: dict[str, list[str]] = {}
        if base.is_dir():
            for child in sorted(base.iterdir()):
                status_file = child / "status.json"
                if not child.is_dir() or not status_file.exists():
                    continue
                unit = child.name.split("__", 1)[0] if kind == "stage" else match_method(child.name, units)
                if unit is not None:
                    found.setdefault(unit, []).append(status_of(status_file))

        done = sum(1 for states in found.values() if all(s == "completed" for s in states))
        present += len(found)
        completed += done
        missing += [f"{rid}: {u}" for u in units if u not in found]
        batch = status_of(base / "status.json") if (base / "status.json").exists() else "missing"
        print(f"{eid:6s} {rid:32s} declared={len(units):4d} present={len(found):4d} "
              f"completed={done:4d} unit={kind} batch={batch}")

    if args.decl_only:
        print(f"\ndeclared={declared}  （--decl-only 不查 runs/，也不查 cmd）")
        return 0

    if not RUNS.is_dir():
        print("\n注意: 本机没有 runs/（产物可能在服务器），present/completed 必然为 0")

    print(f"\ndeclared={declared}  present={present}  completed={completed}  "
          f"missing={len(missing)}  unverified_cmd={len(unverified)}")

    if missing:
        print("\n[x] 计划里有、runs/ 里没有的单元:")
        for row in missing:
            print("   ", row)
    if unverified:
        print("\n[x] 入口命令未核实（run_all 会跳过）:")
        for row in unverified:
            print("   ", row)
    if gaps:
        print("\n[x] 清单或配置本身有问题:")
        for row in gaps:
            print("   ", row)

    ok = present == declared and completed == declared and not missing and not unverified and not gaps
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
