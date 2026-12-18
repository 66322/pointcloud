#!/usr/bin/env python3
"""Copy detailed full-training receipts into an isolated checkout and push them."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

REPO = "https://github.com/66322/pointcloud.git"
BRANCH = "exp-december-full-observation-20261218"
NAMES = {
    "summary.json", "status.json", "config_used.json", "config.py",
    "eval_config.py", "first_step.json", "epochs.csv", "trajectory.jsonl",
    "scene_confusion.npz", "train.log", "batch.log", "batch_status.json",
}
JOB_NAMES = {"batch.log", "batch_status.json"}


def run(*args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def copy_evidence(batch, dest):
    if not (batch / "job_records").is_dir():
        raise ValueError("Missing job_records; check --batch")
    files = []
    for root, dirs, names in os.walk(batch, followlinks=False):
        base = Path(root)
        dirs[:] = sorted(d for d in dirs if d != "model" and not (base / d).is_symlink())
        for name in sorted(names):
            source = base / name
            rel = source.relative_to(batch)
            allowed = JOB_NAMES if rel.parts[0] == "job_records" else NAMES
            if name not in allowed or source.is_symlink() or not source.is_file():
                continue
            if source.stat().st_size >= 90_000_000:
                raise ValueError(f"File too large for GitHub: {rel}")
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            digest = hashlib.sha256()
            with target.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            files.append({"path": rel.as_posix(), "bytes": target.stat().st_size,
                          "sha256": digest.hexdigest()})
    if not files:
        raise ValueError("No matching experiment evidence found")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=Path("/home/jovyan/zzx/pointcloud/runs/full_training/december_full_01"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--branch", default=BRANCH)
    parser.add_argument("--sync-root", type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve(strict=True)
    sync_root = args.sync_root or batch.parent.parent / "sync"
    sync_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="december_full_01_export_", dir=sync_root))
    checkout = work / "repo"
    print("Synchronization directory:", work, flush=True)
    try:
        run("git", "clone", "--single-branch", "--branch", args.branch, args.repo, str(checkout))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
        relative = Path("records/server_uploads/december_full_01") / stamp
        dest = checkout / relative
        files = copy_evidence(batch, dest)
        # Preserve the exact bytes hashed in the manifest, even with core.autocrlf enabled.
        (dest / ".gitattributes").write_text("* -text\n", encoding="utf-8", newline="\n")
        execution_checkout = batch.parent.parent / "checkouts/full-training"
        launcher = execution_checkout / "full_training/scripts/launch_batch.py"
        paths = batch.parent / "server_paths.json"
        status = None
        if launcher.is_file() and paths.is_file():
            observed = subprocess.run([sys.executable, str(launcher), "status", "--batch", str(batch),
                                       "--paths", str(paths), "--gpus", "0", "1"],
                                      capture_output=True, text=True)
            (dest / "batch_status_observation.txt").write_text(
                observed.stdout + ("\nSTDERR:\n" + observed.stderr if observed.stderr else ""), encoding="utf-8")
            status = observed.returncode
        sha = subprocess.run(["git", "-C", str(execution_checkout), "rev-parse", "HEAD"],
                             text=True, capture_output=True)
        manifest = {"source": str(batch), "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "server_checkout_head_at_export": sha.stdout.strip() if sha.returncode == 0 else None,
                    "status_command_returncode": status,
                    "note": "Observed checkout HEAD is not proof of the executed version. "
                            "Saved running states do not prove a process is alive.",
                    "files": files}
        (dest / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Copied {len(files)} files, {sum(f['bytes'] for f in files)} bytes", flush=True)
        run("git", "add", "-f", "--", relative.as_posix(), cwd=checkout)
        run("git", "diff", "--cached", "--stat", cwd=checkout)
        run("git", "commit", "-m", "Upload detailed december_full_01 experiment evidence", cwd=checkout)
        run("git", "push", "origin", f"HEAD:refs/heads/{args.branch}", cwd=checkout)
        run("git", "rev-parse", "HEAD", cwd=checkout)
        print("UPLOAD COMPLETE:", relative.as_posix(), flush=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Export stopped: {exc}\nFiles and any local commit remain at {work}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

