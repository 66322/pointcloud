"""Run an approved real first update in the device slot of its training job."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .campaign import atomic_json
from .common import read_json, sha256, timestamp


def production_probe(command, frame, directory):
    """Use the complete admitted training argv in a disposable checkpoint directory."""
    with TemporaryDirectory(dir=directory) as work:
        out = Path(work) / "training"
        argv = list(command)
        argv[argv.index("--out") + 1] = str(out)
        argv.extend(("--qualification-frame", str(frame)))
        rows = []
        for name, extra in (("initial", []), ("resumed", ["--resume"])):
            finished = subprocess.run([*argv, *extra])
            report = out / f"qualification-{name}.json"
            if report.is_file():
                rows.append(read_json(report))
                atomic_json(directory / f"{name}.json", rows[-1])
            if finished.returncode or not report.is_file() or rows[-1]["status"] != "passed":
                status = out / "status.json"
                detail = read_json(status).get("error") if status.is_file() else None
                raise RuntimeError(f"Production qualification {name} failed (exit {finished.returncode}): {detail}")
        initial, resumed = rows
        if (resumed["resume_cursor"] != initial["checkpoint_cursor"]
                or resumed["cuda_amp_state"] != initial["checkpoint_scaler"]
                or resumed["scheduler_lr"] != initial["checkpoint_lr"]):
            raise RuntimeError("Production checkpoint did not restore its cursor, AMP state and scheduler LR")
        provenance = read_json(out / "provenance.json")
        atomic_json(directory / "provenance.json", provenance)
    return {"status": "production_qualification_ok", "method": initial["method"],
            "initial": initial, "resumed": resumed, "strict_reload": True}


def run(run_dir, identifier, frame, source, paths_digest, command):
    from .review_handoff import qualified
    from .diagnostic_upstream import configure_hf_cache

    method, gpu, paths, protocol = (command[command.index(flag) + 1]
                                    for flag in ("--method", "--gpu", "--paths", "--protocol"))
    if read_json(run_dir / "code/snapshot.json")["source_git"] != {"sha": source, "dirty": ""}:
        raise ValueError("Inline first update does not match the admitted code snapshot")
    key = {"paths_sha256": paths_digest, "runtime_paths_sha256": sha256(Path(paths)),
           "protocol_sha256": sha256(Path(protocol)), "frame": frame, "source": source,
           "qualification": "production_v1"}
    configure_hf_cache(read_json(paths))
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
            row = production_probe(command, frame, directory)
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
