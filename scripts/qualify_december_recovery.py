"""Test a registered December training job and its resume on one idle H800."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys

from pointcloud_lab import campaign
from pointcloud_lab.common import git_state, read_json, sha256
from pointcloud_lab.core_pool import build
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.review_first_update import production_probe
from pointcloud_lab.review_handoff import PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--id", action="append", required=True)
    parser.add_argument("--wave", choices=("december", "p1-slots", "i1-subpatch"), default="december")
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    output = args.out.resolve()
    source = git_state(campaign.ROOT)
    if (sys.platform != "linux" or not source.get("sha") or source["dirty"]
            or not campaign.ROOT.resolve().is_relative_to(PROJECT.parent) or args.frame < 0):
        parser.error("Use a clean fixed Linux checkout under /home/jovyan/zzx and a nonnegative frame")
    campaign.validate_server_output(output)
    plan, selection, selected = build(args.wave, output)
    protocols, _, _ = expand(plan, campaign.ROOT, output, selection["groups"], allow_blocked=True)
    jobs = {job["id"]: job for job in selected if job["kind"] == "train"}
    if set(args.id) - jobs.keys() or len(set(args.id)) != len(args.id):
        parser.error("Select distinct registered training IDs from the chosen wave")
    registry = args.paths.resolve(strict=True)
    paths = read_json(registry)
    with ExitStack() as stack:
        stack.enter_context(campaign.project_gpu_lock(output))
        stack.enter_context(campaign.project_gpu_lock(output, diagnostic_gpu=args.gpu))
        if not campaign.gpu_idle(args.gpu):
            parser.error(f"GPU {args.gpu} is occupied")
        output.mkdir(parents=True, exist_ok=False)
        os.environ["TMPDIR"] = str(output)
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        campaign.atomic_json(output / "paths.json", paths)
        failures = []
        for identifier in args.id:
            row = dict(jobs[identifier], gpu=args.gpu)
            target = output / identifier
            target.mkdir()
            campaign.atomic_json(output / f"{row['phase']}_protocol.json", protocols[row["phase"]])
            try:
                report = production_probe(command(row, output, jobs, 6019), args.frame, target)
                report.update(lab_git=source, paths_sha256=sha256(registry))
                campaign.atomic_json(target / "summary.json", report)
                print(f"PASS {identifier}: {target / 'summary.json'}", flush=True)
            except RuntimeError as error:
                failures.append(identifier)
                campaign.atomic_json(target / "status.json", {"status": "failed", "error": str(error)})
                print(f"FAIL {identifier}: {error}", flush=True)
                if campaign.shared_runtime_failure(str(error)) or (
                        len(failures) == 2 and campaign.sparse_tuner_failure(str(error))):
                    break
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
