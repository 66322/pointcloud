#!/usr/bin/env python3
"""批量跑 EXPERIMENTS.yaml 里的 run：逐项执行、失败隔离、继续下一个。

用法:
  python scripts/run_all.py                    # 跑全部未完成的
  python scripts/run_all.py X01 X02            # 只跑指定 id
  python scripts/run_all.py --shard 0/2        # 双卡时开两个进程，各跑一半
  python scripts/run_all.py --retry-failed     # failed 的也重跑

设计约束（刻意保持简单）:
  - 只执行清单里人写好的 cmd 原字符串，脚本不拼命令、不猜入口
  - 不建依赖图、不等待其它 run
  - 单项失败只记录到 runs/_status.jsonl，不影响后续项
  - 已 completed 的默认跳过，绝不覆盖已有输出目录
  - cmd 未核实的条目一律跳过并点名，不静默猜测
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_manifest import cmd_unverified, load_manifest, run_status  # noqa: E402

if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="只跑这些 id（留空=全部）")
    ap.add_argument("--shard", default="0/1", help="i/N：把清单切成 N 份取第 i 份，用于双卡")
    ap.add_argument("--retry-failed", action="store_true", help="failed 的也重跑")
    args = ap.parse_args()

    try:
        i, n = (int(x) for x in args.shard.split("/"))
        assert 0 <= i < n
    except Exception:
        sys.exit("--shard 格式应为 i/N，例如 0/2")

    items = load_manifest()
    if args.ids:
        want = set(args.ids)
        items = [e for e in items if e.get("id") in want]
    if n > 1:
        items = [e for k, e in enumerate(items) if k % n == i]
    if not items:
        print("没有要跑的条目")
        return 0

    log = ROOT / "runs" / "_status.jsonl"
    ran = fails = skipped = 0

    for e in items:
        eid, rid = e.get("id", "?"), e.get("run_id")
        if not rid:
            print(f"SKIP  {eid}: 缺 run_id")
            skipped += 1
            continue
        if cmd_unverified(e):
            print(f"SKIP  {rid}: cmd 未核实（清单里填好核实过的原命令）")
            skipped += 1
            continue

        state = run_status(rid)
        if state == "completed":
            print(f"SKIP  {rid}: 已完成")
            skipped += 1
            continue
        if state == "failed" and not args.retry_failed:
            print(f"SKIP  {rid}: 上次 failed（--retry-failed 可重跑）")
            skipped += 1
            continue

        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (e.get("env") or {}).items()})

        t0 = time.time()
        try:
            proc = subprocess.run(e["cmd"], shell=True, cwd=ROOT, env=env,
                                  timeout=48 * 3600)
            rc, err = proc.returncode, ""
        except Exception as exc:  # 单项异常不得中断整体
            rc, err = -1, repr(exc)[:2000]

        rec = {"id": eid, "run_id": rid, "rc": rc,
               "sec": round(time.time() - t0), "err": err}
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"{'OK  ' if rc == 0 else 'FAIL'}  {rid}  {rec['sec']}s", flush=True)
        ran += 1
        fails += rc != 0

    print(f"\nran={ran} failed={fails} skipped={skipped}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
