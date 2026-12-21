#!/usr/bin/env python3
"""Archive the core batch and RGB retry receipts in a separate Git checkout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

BASE = Path("/home/jovyan/zzx/pointcloud")
REPO = "https://github.com/66322/pointcloud.git"
BRANCH = "exp-december-full-observation-20261218"
LIMIT = 90_000_000
EXCLUDE = {".git", "model", "__pycache__"}
SUFFIXES = {".json", ".jsonl", ".csv", ".log", ".txt", ".py", ".yaml", ".yml", ".npz", ".md", ".tsv"}


def run(*args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def main():
    base = Path(os.environ.get("CORE_PROJECT", BASE))
    repo = os.environ.get("CORE_EXPORT_REPO", REPO)
    branch = os.environ.get("CORE_EXPORT_BRANCH", BRANCH)
    batches = [base / "runs/full_training/20261218_core",
               base / "runs/full_training/20261218_core_rgb_retry"]
    present = [p for p in batches if p.is_dir()]
    if not present:
        raise SystemExit("未找到核心批次，检查服务器路径后重试")
    sync = base / "runs/sync"
    sync.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="core_export_", dir=sync))
    checkout = work / "repo"
    run("git", "clone", "--single-branch", "--branch", branch, repo, str(checkout))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    relative = Path("records/server_uploads/20261218_core") / stamp
    dest = checkout / relative
    dest.mkdir(parents=True)
    files, oversized, excluded = [], [], []
    for batch in present:
        for root, dirs, names in os.walk(batch, followlinks=False):
            source_dir = Path(root)
            for d in dirs:
                if d in EXCLUDE:
                    excluded.append(str((source_dir / d).relative_to(batch.parent)))
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE and not (source_dir / d).is_symlink())
            for name in sorted(names):
                source = source_dir / name
                if source.is_symlink() or not source.is_file() or source.suffix.lower() not in SUFFIXES:
                    continue
                rel = Path(batch.name) / source.relative_to(batch)
                size = source.stat().st_size
                if size >= LIMIT:
                    oversized.append({"path": rel.as_posix(), "bytes": size})
                    continue
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                digest = hashlib.sha256()
                with target.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                files.append({"path": rel.as_posix(), "bytes": size, "sha256": digest.hexdigest()})
    if not files:
        raise SystemExit("没有找到可上传的记录")
    (dest / ".gitattributes").write_text("* -text\n", encoding="utf-8")
    checkout_src = base / "runs/checkouts/core-20261218"
    head = subprocess.run(["git", "-C", str(checkout_src), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    manifest = {"observed_utc": datetime.now(timezone.utc).isoformat(),
                "source_batches": [str(p) for p in present],
                "absent_batches": [str(p) for p in batches if p not in present],
                "checkout_head_at_export": head.stdout.strip() if head.returncode == 0 else None,
                "note": "Export checkout HEAD is not proof of the running process version.",
                "files": files, "excluded_directories": excluded, "oversized_files": oversized,
                "included_suffixes": sorted(SUFFIXES)}
    (dest / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已复制 {len(files)} 份文件，合计 {sum(f['bytes'] for f in files)} 字节", flush=True)
    print("缺少的批次：", manifest["absent_batches"], flush=True)
    print("跳过的大文件：", oversized, flush=True)
    run("git", "add", "-f", "--", relative.as_posix(), cwd=checkout)
    run("git", "diff", "--cached", "--stat", cwd=checkout)
    run("git", "commit", "-m", "Archive core experiment receipts", cwd=checkout)
    run("git", "push", "origin", f"HEAD:refs/heads/{branch}", cwd=checkout)
    run("git", "rev-parse", "HEAD", cwd=checkout)
    print("UPLOAD COMPLETE:", relative.as_posix(), flush=True)
    print("同步目录:", work, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        print("导出失败，已复制的数据保留在同步目录:", exc, file=sys.stderr)
        sys.exit(1)

