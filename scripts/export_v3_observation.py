"""Snapshot V3 stage 1 in a dedicated checkout. Never run training or open weights."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import subprocess

BRANCH = "codex-v3-observation-20261223"
REPO = "https://github.com/66322/pointcloud.git"
ROOT = Path(__file__).resolve().parents[1]
TARGET = Path("records/server_uploads/v3_stage1_20261221")
RUNS = ["E01_s1_d0_v3_r01", "E02_s1_f05a_v3_r01"]
NAMES = ("status.json", "summary.json", "completion.json", "first_step.json",
         "epochs.csv", "trajectory.jsonl", "first_updates.jsonl", "events.jsonl",
         "telemetry_epochs.jsonl", "diagnostics.jsonl")
SECRET = re.compile(
    rb"(?i)(?:https?://[^/\s]+@|gh[pousr]_[a-z0-9]{15,}|github_pat_|hf_[a-z0-9]{20,}|"
    rb"-----BEGIN [^\n]*PRIVATE KEY|bearer\s+[a-z0-9._-]{10,}|"
    rb"\b(?:password|passwd|api[_-]?key|access[_-]?token|authorization|secret|token)[\x22']?\s*[:=]\s*[\x22']?[^\s,\x22'}]{5,})")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def read_receipt(path):
    if path.stat().st_size > 16_000_000:
        raise ValueError("size limit")
    data = path.read_bytes()
    if SECRET.search(data):
        raise ValueError("sensitive field")
    if path.suffix in (".jsonl", ".csv") and not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
    if not data:
        raise ValueError("no complete record")
    if path.suffix == ".json":
        parsed = json.loads(data)
        if not isinstance(parsed, dict):
            raise ValueError("unexpected schema")
    elif path.suffix == ".csv":
        parsed = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    else:
        parsed = [json.loads(row) for row in data.splitlines() if row.strip()]
    return data, parsed


def collect(runs, dest):
    files, skipped, rows, evals, log_markers = [], [], [], [], []
    for batch in sorted(runs.glob("v3_stage1_20261221*")):
        if not re.fullmatch(r"v3_stage1_20261221(?:_r\d+)?", batch.name):
            continue
        if batch.is_symlink() or not batch.is_dir():
            continue
        log = batch / "queue.log"
        if log.is_file() and not log.is_symlink():
            with log.open("rb") as src:
                src.seek(max(0, log.stat().st_size - 131072))
                tail = src.read().decode("utf-8", "replace")
            # Keep only event types and error names, never arbitrary log strings.
            log_markers.append(dict(batch=batch.name, mtime_utc=utc(log),
                markers=re.findall(r"\[queue stopped\]|\[done\]|\b\w{1,45}(?:Error|Exception)\b", tail)[-12:]))
        for rid in RUNS:
            run = batch / rid
            if not run.is_dir() or run.is_symlink():
                continue

            def take(path):
                if not path.is_file() or path.resolve() != path.absolute():
                    return None
                rel = path.relative_to(runs)
                try:
                    data, obj = read_receipt(path)
                except (ValueError, OSError, csv.Error) as exc:
                    skipped.append([rel.as_posix(), type(exc).__name__])
                    return None
                if sum(f["bytes"] for f in files) + len(data) > 80_000_000:
                    raise SystemExit("Snapshot exceeds 80 MB. Inspect locally before upload.")
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
                files.append(dict(path=rel.as_posix(), bytes=len(data),
                                  sha256=sha256(data).hexdigest(), mtime_utc=utc(path)))
                return obj

            cfg = (take(batch / "configs" / (rid + ".json")) or {}).get("v3", {})
            items = {key: take(run / key) for key in NAMES}
            status = items["status.json"] or {}
            epochs = items["epochs.csv"] or []
            last = epochs[-1] if epochs else {}
            trajectory = items["trajectory.jsonl"] or []
            step = trajectory[-1] if trajectory else {}
            done = items["completion.json"] or {}
            roles = done.get("roles") or {}
            ph = cfg.get("protocol_hash")
            verified = bool(ph and done.get("protocol_hash") == ph and done.get("run_id") == rid
                            and done.get("status") == "completed" and done.get("full_protocol") is True
                            and done.get("completed_epochs") == cfg.get("plan_epochs") == 50
                            and [str(r.get("epoch")) for r in epochs] == list(map(str, range(1, 51)))
                            and all((roles.get(k) or {}).get("weight_hash")
                                    and (run / "model" / ("model_" + k + ".pth")).is_file()
                                    for k in ("best", "last")))
            count = 0
            for path in sorted(run.glob("eval/*/*/*/*/status.json")):
                role, aug, condition, head = path.parts[-5:-1]
                heads = ("main",) if rid == RUNS[0] else ("fused", "point_head", "closed_vision")
                if (role not in ("best", "last") or aug not in ("tta1", "tta10")
                        or condition not in ("clean", "only_front", "none") or head not in heads):
                    continue
                state = take(path) or {}
                summary = take(path.with_name("summary.json")) or {}
                ident = summary.get("v3_weight") or {}
                metric = (summary.get("overall") or {}).get("miou_pct")
                valid = (verified and state.get("status") == "completed"
                         and state.get("head") == head and state.get("condition") == condition
                         and ident.get("protocol_hash") == ph and ident.get("run_id") == rid
                         and state.get("role") == ident.get("role") == role
                         and state.get("tta") == ident.get("tta") == int(aug[3:])
                         and ident.get("weight_hash") == roles[role]["weight_hash"]
                         and isinstance(metric, (int, float)) and math.isfinite(metric))
                if valid and (aug == "tta1" or (rid == RUNS[0] and role == "last")):
                    count += 1
                evals.append(dict(batch=batch.name, run=rid, role=role, tta=aug[3:],
                                  condition=condition, head=head, status=state.get("status"),
                                  checked=valid, miou_pct=metric if valid else None,
                                  frames=summary.get("frames")))
            rows.append(dict(batch=batch.name, run=rid, status_record=status.get("status"),
                             epoch=last.get("epoch"), val_miou=last.get("val_miou"),
                             best_epoch=last.get("best_epoch"), best_miou=last.get("best_miou"),
                             step_epoch=step.get("epoch"), batch_in_epoch=step.get("batch"),
                             updates=last.get("global_updates"), amp_skipped=last.get("amp_skipped"),
                             training_checked=verified, checked_heads=count,
                             planned_heads=9 if rid == RUNS[0] else 18, code=cfg.get("code_commit")))
    if not files:
        raise SystemExit("No V3 receipts found under " + str(runs))
    for name, table in (("progress", rows), ("evaluations", evals)):
        if table:
            with (dest / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
            print((dest / (name + ".csv")).read_text(encoding="utf-8"), flush=True)
    manifest = dict(observed_utc=datetime.now(timezone.utc).isoformat(), files=files,
                    skipped=skipped, queue_tail_markers=log_markers)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (dest / ".gitattributes").write_text("* -text\n", encoding="ascii")
    print("Files:", len(files), "Skipped:", skipped, "Queue markers:", log_markers, flush=True)
    return files


def utc(path):
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("/home/jovyan/zzx/pointcloud/runs"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    if args.push and (git("remote", "get-url", "--push", "origin") != REPO
                      or git("branch", "--show-current") != BRANCH or git("status", "--porcelain")):
        raise SystemExit("Use a clean, separate checkout of " + BRANCH)
    rel = TARGET / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    dest = ROOT / rel
    print("Snapshot:", dest, flush=True)
    files = collect(args.runs.resolve(), dest)
    if not args.push:
        return
    git("add", "-f", "--", rel.as_posix())
    for item in files:
        blob = subprocess.check_output(["git", "show", ":" + rel.as_posix() + "/" + item["path"]], cwd=ROOT)
        if sha256(blob).hexdigest() != item["sha256"]:
            raise SystemExit("Staged bytes differ: " + item["path"])
    git("commit", "-m", "Archive V3 stage 1 training and evaluation receipts " + rel.name, "--", rel.as_posix())
    head = git("rev-parse", "HEAD")
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    if git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] != head:
        raise SystemExit("Remote HEAD changed, verify " + head)
    print("UPLOAD VERIFIED", head, "https://github.com/66322/pointcloud/tree/" + head + "/" + rel.as_posix())


if __name__ == "__main__":
    main()
