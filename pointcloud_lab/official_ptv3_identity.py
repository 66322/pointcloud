"""Re-evaluate the retained official PTv3 self-trained checkpoint with one identity augmentation."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

from . import campaign, official_ptv3
from .common import read_json, timestamp


PROJECT = Path("/home/jovyan/zzx/pointcloud")
WINDOW = PROJECT / "runs/continuous_r01/continuous_r01_window"


def sources(window):
    inputs = read_json(window / "official_ptv3.json")
    jobs = read_json(window / "queue.json")["jobs"]
    by_id = {job.get("official_ptv3"): job for job in jobs if job.get("official_ptv3")}
    for key in ("train", "scratch"):
        if by_id[key]["status"] != "completed":
            raise ValueError("The original official train and ten-TTA evaluation must be completed")
    train, scratch = (Path(by_id[key]["output"]).resolve() for key in ("train", "scratch"))
    if not (train.is_relative_to(window.resolve()) and scratch.is_relative_to(window.resolve())):
        raise ValueError("Original PTv3 job paths are outside the registered window")
    report = read_json(scratch / "evaluation.json")
    if (report["weight_sha256"], report["config_sha256"], report["frames"], report["tta"],
            report["commit"], report["data"]) != (
            official_ptv3.SCRATCH_WEIGHT, official_ptv3.CONFIG, 6019, 10, inputs["commit"], inputs["data"]):
        raise ValueError("The archived ten-TTA input identity differs from the recorded baseline")
    return inputs, train / "model/model_best.pth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=Path, default=WINDOW)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--after", type=Path, help="Actual completed previous GPU batch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.run and (not args.after or args.after.resolve() == args.window.resolve() or sys.platform != "linux"):
        parser.error("Running requires Linux and the actual completed predecessor after the original window")
    if args.resume and not args.run:
        parser.error("Resume requires explicit --run")
    out, window = args.out.resolve(), args.window.resolve()
    campaign.validate_server_output(out)
    if out.parent != (PROJECT / "runs").resolve() or out.is_relative_to(window) or out == window.parent:
        parser.error("Use an independent output directly under project runs")
    inputs, weight = sources(window)
    if not args.run:
        print(json.dumps({"checkpoint": str(weight), "weight_present": weight.is_file(), "already_initialized": out.exists(),
                          "expected_weight_sha256": official_ptv3.SCRATCH_WEIGHT, "frames": 6019,
                          "augmentation": "identity", "full_fragments": True, "preview": True}, indent=2))
        return
    prior = args.after.resolve(strict=True)
    campaign.validate_server_output(prior)
    if prior == out or prior.parent != out.parent:
        parser.error("The predecessor must be a separate registered project run")
    if not args.resume:
        out.mkdir()
    elif not (out / "evaluation.json").is_file():
        parser.error("Resume needs matching independent identity-evaluation metadata")
    with ExitStack() as locks:
        streams = [locks.enter_context(campaign.controller_lock(out))]
        state = campaign.optional_json(out / "status.json") or {}
        if state.get("status") == "completed":
            raise ValueError("This identity evaluation is already completed")
        campaign.wait_for_prior(prior, out)
        streams.append(locks.enter_context(campaign.project_gpu_lock(out)))
        streams.append(locks.enter_context(campaign.project_gpu_lock(out, diagnostic_gpu=args.gpu)))
        if not campaign.gpu_idle(args.gpu):
            raise RuntimeError("Selected physical GPU is busy")
        official_ptv3.verify_inputs(inputs)
        uuid = subprocess.check_output(["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        if not uuid.startswith("GPU-") or "\n" in uuid:
            raise RuntimeError("Cannot map the selected physical GPU to one CUDA device")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        sys.path.insert(0, inputs["root"])
        kwargs = {**os.environ, "PYTHONPATH": inputs["root"], "PYTHONDONTWRITEBYTECODE": "1"}
        args.arm, args.weight = "scratch_identity", str(weight)
        campaign.atomic_json(out / "controller.json", {"pid": os.getpid(), "started_at": timestamp()})
        campaign.atomic_json(out / "status.json", {"status": "running", "started_at": timestamp()})
        try:
            result = official_ptv3.run(args, inputs, out, kwargs, lock_fds=tuple(f.fileno() for f in streams))
            campaign.atomic_json(out / "summary.json", result)
            campaign.atomic_json(out / "status.json", {"status": "completed", "ended_at": timestamp()})
        except BaseException as error:
            campaign.atomic_json(out / "status.json", {"status": "failed", "error": str(error), "ended_at": timestamp()})
            raise


if __name__ == "__main__":
    main()
