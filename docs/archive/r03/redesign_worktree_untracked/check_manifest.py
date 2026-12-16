#!/usr/bin/env python3
"""实验清单自检：把「计划写了多少个」和「runs/ 里实际产出了多少个」对成一组数。

用法:
  python scripts/check_manifest.py               # 完整自检
  python scripts/check_manifest.py --decl-only   # 只数计划，不查 runs/

退出码: 0 = 数量对齐且全部 completed 且没有未核实命令；1 = 有缺口。
这个退出码就是「没做完」的可执行定义。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "EXPERIMENTS.yaml"

# 管道/重定向时强制 UTF-8，避免 Windows 上中文变乱码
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


def declared_units(protocol_rel: str):
    """套件声明了多少个可执行单元，返回 (units, err)。

    兼容两代 schema:
      旧 {"methods": [...]}                     -> 每个 method 一个单元
      新 {"stages": [{"id":..,"tests":[..]}]}   -> 每个 stage 的每个 test 一个单元
    """
    p = ROOT / protocol_rel
    if not p.exists():
        return None, f"配置不存在: {protocol_rel}"
    d = json.loads(p.read_text(encoding="utf-8"))

    methods = d.get("methods")
    if isinstance(methods, list) and methods:
        return [str(m) for m in methods], None

    units: list = []
    for s in d.get("stages") or []:
        if isinstance(s, str):
            units.append(s)
            continue
        if not isinstance(s, dict):
            continue
        sid = s.get("id") or s.get("name") or "?"
        for t in (s.get("tests") or [None]):
            units.append(str(sid) if t is None else f"{sid}::{t}")

    if not units:
        return None, "既没有 methods 也没有 stages"
    return units, None


def subtask_dirs(run_id: str) -> list:
    """runs/<run_id>/ 下的子任务目录（有 status.json 的那些）。"""
    base = ROOT / "runs" / run_id
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and (p / "status.json").exists())


def run_status(run_id: str) -> str:
    st = ROOT / "runs" / run_id / "status.json"
    if not st.exists():
        return "missing"
    try:
        return json.loads(st.read_text(encoding="utf-8")).get("status", "unknown")
    except Exception:
        return "unreadable"


def cmd_unverified(entry: dict) -> bool:
    cmd = (entry.get("cmd") or "").strip()
    return (not cmd) or ("TODO" in cmd.upper())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decl-only", action="store_true", help="只数计划，不查 runs/")
    args = ap.parse_args()

    items = load_manifest()
    if not items:
        print("EXPERIMENTS.yaml 没有任何条目")
        return 1

    declared = actual = completed = 0
    gaps: list = []
    unverified: list = []
    mismatched: list = []

    for e in items:
        eid, rid, prot = e.get("id", "?"), e.get("run_id"), e.get("protocol")
        if not rid or not prot:
            gaps.append(f"{eid}: 缺 run_id 或 protocol")
            continue

        units, err = declared_units(prot)
        if err:
            gaps.append(f"{eid} ({rid}): {err}")
            continue

        n = len(units)
        declared += n

        if cmd_unverified(e):
            unverified.append(f"{eid} ({rid})")

        if args.decl_only:
            print(f"{eid:8s} {rid:36s} declared={n:3d}")
            continue

        dirs = subtask_dirs(rid)
        done = sum(1 for d in dirs
                   if (d / "status.json").read_text(encoding="utf-8").find('"completed"') >= 0)
        actual += len(dirs)
        completed += done
        flag = "" if len(dirs) == n else "  <== 数量不一致"
        print(f"{eid:8s} {rid:36s} declared={n:3d} subtask_dirs={len(dirs):3d} "
              f"completed={done:3d} batch={run_status(rid)}{flag}")
        if len(dirs) != n:
            mismatched.append(f"{rid}: 计划 {n} 个单元 vs 实际 {len(dirs)} 个子任务目录")

    print()
    if args.decl_only:
        print(f"declared={declared}")
        print("（--decl-only 不检查 runs/，也不检查 cmd 是否核实）")
        return 0

    if not (ROOT / "runs").is_dir():
        print("注意: 本机没有 runs/（产物可能在服务器），present/completed 必然为 0\n")

    print(f"declared={declared}  subtask_dirs={actual}  completed={completed}  "
          f"unverified_cmd={len(unverified)}")

    if mismatched:
        print("\n[x] 计划与产物数量不一致 —— 这两个数必须对上，否则就是漏做或命名漂移:")
        for m in mismatched:
            print("   ", m)
    if unverified:
        print("\n[x] 入口命令未核实（run_all 会跳过）:")
        for u in unverified:
            print("   ", u)
    if gaps:
        print("\n[x] 清单本身有问题:")
        for g in gaps:
            print("   ", g)

    ok = (completed == declared) and not unverified and not gaps and not mismatched
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
