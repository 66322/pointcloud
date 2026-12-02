"""Prepare DITR Batch Size study commands and paired accuracy queue configurations."""
import argparse
import json
import math
from pathlib import Path
import sys

from . import campaign
from .common import fresh_dir, read_json, write_json
from .performance import validate_window

DEFAULT = campaign.ROOT / "configs/training/batch_study.json"


def read_study(path):
    study = read_json(path)
    batches = study["batches"]
    if not batches or any(type(batch) is not int for batch in batches) or (
            batches[0] != 6 or batches != sorted(set(batches))):
        raise ValueError("Register unique ascending batch sizes starting with the batch-6 anchor")
    if (type(study["workers"]) is not int or study["workers"] < 0
            or type(study["prefetch_factor"]) is not int or study["prefetch_factor"] < 1):
        raise ValueError("Register nonnegative workers and positive prefetch")
    validate_window("throughput", study["warmup_steps"], study["measured_steps"])
    return study


def screening_command(study, batch, gpu, prior, output, *, paired=False):
    if batch not in study["batches"] or gpu not in {"0", "1"}:
        raise ValueError("Select a registered batch and GPU 0 or 1")
    command = [sys.executable, "-m", "pointcloud_lab.throughput", "--mode", "throughput",
               "--job", study["reference_job"], "--run", str(prior), "--out", str(output),
               "--gpu", gpu, "--batch-size", str(batch), "--batch-capacity", str(max(study["batches"])),
               "--workers", str(study["workers"]), "--prefetch-factor", str(study["prefetch_factor"]),
               "--warmup-steps", str(study["warmup_steps"]), "--steps", str(study["measured_steps"])]
    if paired:
        command.append("--paired-batch-trial")
    return command


def accuracy_plans(study, candidates, lr_factor=1.):
    if (len(candidates) not in (2, 3) or len(set(candidates)) != len(candidates)
            or not set(candidates) <= set(study["batches"][1:])):
        raise ValueError("Choose two or three distinct screened candidates in addition to batch 6")
    if not math.isfinite(lr_factor) or lr_factor <= 0:
        raise ValueError("LR factor must be positive and finite")
    base = campaign.validate_plan(read_json(campaign.ROOT / study["reference_config"]))
    anchor = base["screen_protocol"]
    if anchor["seed"] != 20261101 or anchor["batch_size"] != 6 or anchor["methods"][0] != "control":
        raise ValueError("Use the registered native DITR seed and batch-6 Control")
    epochs = study["accuracy_epochs"]
    result = {}
    for batch in (6, *sorted(candidates)):
        factors = (1., lr_factor) if batch != 6 and lr_factor != 1. else (1.,)
        for factor in factors:
            suffix = "" if factor == 1 else "_adjusted_lr"
            name = f"batch_{batch}{suffix}"
            protocol = dict(anchor, id=name, batch_size=batch, epochs=epochs, methods=["control"],
                            max_lr=anchor["max_lr"] * factor, workers=study["workers"],
                            prefetch_factor=study["prefetch_factor"], profile_steps=0)
            result[name] = campaign.validate_plan(dict(
                base, id=name, screen_protocol=protocol, medium_epochs=epochs + 1, medium_methods=[],
                projection_methods=[], robust_methods=["control"],
                robust_camera_counts=study["accuracy_cameras"]))
    return result


def prepare_accuracy(study, candidates, output, lr_factor):
    plans = accuracy_plans(study, candidates, lr_factor)
    output = fresh_dir(output)
    stages = []
    for name, plan in plans.items():
        config = output / f"{name}.json"
        write_json(config, plan)
        stages.append({"id": name, "tier": "full_retrain", "config": config.as_posix(),
                       "deps": [], "metrics_only": True})
    # Existing queue owns dispatch, checkpoints/resume and the exclusive project lock.
    suite = {"schema": "phase4_suite_v1", "id": study["id"], "seed": 20261101,
             "gpus": [0, 1], "max_jobs_per_gpu": 1, "stages": stages,
             "requires_prior_run": True, "reuse_prior_runs": False, "validation_frames": 6019}
    destination = output / "plan.json"
    write_json(destination, suite)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    commands = parser.add_subparsers(dest="action", required=True)
    screen = commands.add_parser("screen-command", help="Print argv only")
    screen.add_argument("--batch", type=int, required=True)
    screen.add_argument("--gpu", choices=("0", "1"), required=True)
    screen.add_argument("--after", type=Path, required=True)
    screen.add_argument("--out", type=Path, required=True)
    screen.add_argument("--paired", action="store_true")
    accuracy = commands.add_parser("prepare-accuracy", help="Write configs only")
    accuracy.add_argument("--candidates", type=int, nargs="+", required=True)
    accuracy.add_argument("--lr-factor", type=float, default=1.)
    accuracy.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study = read_study(args.study)
    if args.action == "screen-command":
        print(json.dumps(screening_command(study, args.batch, args.gpu, args.after, args.out,
                                           paired=args.paired)))
    else:
        print(prepare_accuracy(study, args.candidates, args.out, args.lr_factor))


if __name__ == "__main__":
    main()
