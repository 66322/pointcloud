"""Run an approved real first update in the device slot of its training job."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .campaign import atomic_json
from .common import read_json, sha256, timestamp


def run(run_dir, identifier, frame, source, paths_digest, command):
    from .review_handoff import qualified
    from .unified_runner import run_real_ditr_smoke

    method, gpu, paths, protocol = (command[command.index(flag) + 1]
                                    for flag in ("--method", "--gpu", "--paths", "--protocol"))
    if read_json(run_dir / "code/snapshot.json")["source_git"] != {"sha": source, "dirty": ""}:
        raise ValueError("Inline first update does not match the admitted code snapshot")
    key = {"paths_sha256": paths_digest, "runtime_paths_sha256": sha256(Path(paths)),
           "protocol_sha256": sha256(Path(protocol)), "frame": frame, "source": source}
    directory = run_dir / "qualification" / identifier
    directory.mkdir(parents=True, exist_ok=True)
    summary = directory / "summary.json"
    status = directory / "status.json"

    def accepted():
        if not (status.is_file() and summary.is_file()):
            return False
        receipt = read_json(status)
        if any(receipt.get(field) != value for field, value in key.items()):
            return False
        if receipt.get("summary_sha256") != sha256(summary):
            return False
        manifest = {method: dict(key, summary=str(summary), summary_sha256=sha256(summary))}
        return qualified(manifest, method, key, key["protocol_sha256"])

    if not accepted():
        if "--resume" in command:
            raise ValueError("Training resume requires its original qualified first update")
        if status.is_file() and read_json(status).get("status") in {"completed", "failed"}:
            raise ValueError("Recorded first update is terminal; use a separately approved run to retry")
        atomic_json(status, dict(key, status="running", gpu=gpu, started_at=timestamp()))
        try:
            with TemporaryDirectory(dir=directory) as work:
                row = run_real_ditr_smoke(paths, protocol, method, gpu, frame_index=frame, work_dir=Path(work),
                                          verify_resume=True)
                if "H800" not in row.get("cuda_device", "") or not row.get("resumed_optimizer_update"):
                    raise RuntimeError("Expected an H800 first update and a resumed update")
            atomic_json(summary, dict(row, lab_git={"sha": source, "dirty": ""}))
            atomic_json(status, dict(key, status="completed", summary_sha256=sha256(summary),
                                     gpu=gpu, ended_at=timestamp()))
            if not accepted():
                raise RuntimeError("First update did not meet the admitted evidence checks")
        except Exception as error:
            atomic_json(status, dict(key, status="failed", gpu=gpu, error=str(error), ended_at=timestamp()))
            raise
    print(f"QUALIFIED {identifier}: {summary}", flush=True)
    os.execv(command[0], command)


if __name__ == "__main__":
    run_dir, identifier, frame, source, paths_digest, *command = sys.argv[1:]
    run(Path(run_dir), identifier, int(frame), source, paths_digest, command)
