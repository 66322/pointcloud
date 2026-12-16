"""Run the registered, native Pointcept nuScenes reproduction."""
import argparse
from itertools import islice
import os
from pathlib import Path
import re
import subprocess
import sys

from .common import read_json, sha256, timestamp, write_json


BASE = "72a799353c568c29a3365c02a15129ebe7fe637a"
CONFIG = "e76714dbd93b7eed2e436df0cc2041072d17b1225ef0fd9897283d47edb68804"
WEIGHT = "e2774d2fa1dd33e640a514afe0bd1e5af94eb08be19d08d1f9402f20dfd6db94"
SCRATCH_WEIGHT = "48a47d123a78c488f9e3767113b078e3bd7b8845e2cd4d9d9d36f3a7254e7400"
NAMES = ("probe", "train", "author", "scratch")


class SharedEnvironmentError(RuntimeError):
    pass


def verify_inputs(inputs):
    root = Path(inputs["root"]).resolve(strict=True)
    git = ["git", "-C", str(root)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    tracked_changes = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True)
    extra_source = subprocess.check_output(
        [*git, "ls-files", "--others", "--exclude-standard", "--", "pointcept", "tools"], text=True)
    if (head != inputs["commit"] or tracked_changes or extra_source
            or not (head == BASE or head.startswith("f3dc35d"))):
        raise ValueError("Expected the pinned clean Pointcept checkout or its registered f3dc35d compatibility commit")
    subprocess.run([*git, "merge-base", "--is-ancestor", BASE, head], check=True)
    difference = subprocess.check_output(
        [*git, "diff", "--name-only", BASE, "HEAD"], text=True).splitlines()
    if set(difference) - {"pointcept/models/__init__.py"}:
        raise ValueError("The Pointcept compatibility commit must only affect model registrations")
    for name, expected in (("config", CONFIG), ("weight", WEIGHT)):
        if sha256(inputs[name]) != expected:
            raise ValueError(f"Unexpected official Pointcept {name} SHA-256")
    for key in ("root", "config", "weight", "data"):
        if not Path(inputs[key]).is_absolute():
            raise ValueError(f"Pointcept {key} must be an absolute path")
    return inputs


def jobs(output):
    result = []
    for arm, kind, gpu, dependencies in (
        ("probe", "gpu_diag", "0", []),
        ("train", "train", "0", ["probe"]),
        ("author", "eval", "1", []),
        ("scratch", "eval", None, ["train"]),
    ):
        identifier = f"PTV3-OFFICIAL-NUSCENES__{arm}"
        job = dict(id=identifier, official_ptv3=arm, kind=kind, phase="PTV3-OFFICIAL-NUSCENES",
                   method=f"native_ptv3_{arm}", condition="official_val_tta10", groups=[],
                   status="pending", output=str(output / "jobs" / identifier),
                   dependencies=[f"PTV3-OFFICIAL-NUSCENES__{dep}" for dep in dependencies])
        if gpu is not None:
            job["gpu_affinity"] = gpu
        job["resources"] = {"settings": {}, "official_num_workers": 16 if arm in {"probe", "train"} else 1}
        if kind == "train":
            job["protected_weight"] = True
        result.append(job)
    return result


def command(job, run, by_id):
    arm = job["official_ptv3"]
    cmd = [sys.executable, "-u", "-m", "pointcloud_lab.official_ptv3",
           "--inputs", str(run / "official_ptv3.json"), "--arm", arm, "--gpu", job["gpu"],
           "--out", job["output"]]
    if arm == "scratch":
        cmd.extend(("--weight", str(Path(by_id[job["dependencies"][0]]["output"]) / "model/model_best.pth")))
    if job.get("resume_checkpoint") or job.get("resume_native_eval"):
        cmd.append("--resume")
    return cmd


def evaluation_summary(log, names, *, tta=10):
    content = log.read_text(encoding="utf-8", errors="replace")
    overall = re.findall(r"Val result: mIoU/mAcc/allAcc ([\d.]+)/([\d.]+)/([\d.]+)", content)
    rows = re.findall(r"Class_(\d+) - (\S+) Result: iou/accuracy ([\d.]+)/([\d.]+)", content)
    if len(overall) != 1 or [(int(i), name) for i, name, *_ in rows] != list(enumerate(names)):
        raise ValueError("Official full-validation metrics are incomplete or ambiguous")
    scores = dict(zip(("miou_pct", "macc_pct", "oa_pct"), (100 * float(value) for value in overall[0])))
    scores["per_class"] = {name: {"iou_pct": 100 * float(iou), "accuracy_pct": 100 * float(acc)}
                           for _, name, iou, acc in rows}
    scores.update(frames=6019, tta=tta, author_reported_miou_pct=80.3)
    return scores


def run(args, inputs, out, view, *, lock_fds=()):
    import torch
    from pointcept.engines.defaults import default_config_parser, default_setup
    from pointcept.utils.config import Config

    config = Config.fromfile(inputs["config"])
    if (config.batch_size, config.epoch, config.seed, config.weight) != (12, 50, 28024989, None):
        raise ValueError("Official PTv3 training configuration has changed")
    if not torch.cuda.is_available():
        raise SharedEnvironmentError("The official PyTorch environment does not expose the assigned GPU")
    if config.data.test.split != "val" or len(config.data.test.test_cfg.aug_transform) != 10:
        raise ValueError("Native PTv3 requires the official val split and all ten TTA transforms")
    options = {f"data.{split}.data_root": inputs["data"] for split in ("train", "val", "test")}
    options.update(save_path=str(out))
    if args.arm in {"probe", "train"} and not args.resume:
        config.hooks = [hook for hook in config.hooks if hook["type"] != "PreciseEvaluator"]
        config.dump(str(out / "train_config.py"))
    if args.arm == "probe":
        from pointcept.engines.train import TRAINERS

        cfg = default_setup(default_config_parser(str(out / "train_config.py"), options))
        trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
        trainer.model.train()
        if trainer.train_loader.batch_size != 12:
            raise ValueError("Native probe must use true Batch 12")
        parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
        if parameters != 46_159_312 or len(trainer.train_loader.dataset) != 28_130:
            raise ValueError("Native model or training inputs differ from the qualified CPU configuration")
        torch.cuda.reset_peak_memory_stats()
        initial = trainer.scheduler.last_epoch
        losses, points = [], []
        for batch in islice(trainer.train_loader, 8):
            trainer.comm_info["input_dict"] = batch
            trainer.run_step()
            losses.append(float(trainer.comm_info["model_output_dict"]["loss"].detach()))
            points.append(len(batch["coord"]))
            if not torch.isfinite(torch.tensor(losses[-1])):
                raise RuntimeError("Non-finite loss in native Batch 12 probe")
        updates = trainer.scheduler.last_epoch - initial
        if len(losses) != 8 or updates <= 0 or not trainer.optimizer.state:
            raise RuntimeError("Native probe must see eight attempted batches and an effective update")
        return {"counts": {"attempts": 8, "optimizer_updates": updates}, "losses": losses, "points": points,
                "parameters": parameters,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}

    train = args.arm == "train"
    if train:
        path = out / ("config.py" if args.resume else "train_config.py")
        if args.resume:
            checkpoint = out / "model/model_last.pth"
            if not checkpoint.is_file():
                raise ValueError("Native resume requires its original rolling checkpoint")
            options.update(resume="True", weight=str(checkpoint))
    else:
        identity_only = args.arm == "scratch_identity"
        path = inputs["config"]
        if identity_only:
            config.data.test.test_cfg.aug_transform = [[]]
            path = out / "identity_config.py"
            config.dump(str(path))
        options["weight"] = inputs["weight"] if args.arm == "author" else args.weight
        if not Path(options["weight"]).is_file():
            raise ValueError("Official evaluation checkpoint is missing")
        from pointcept.datasets.nuscenes import NuScenesDataset

        if len(NuScenesDataset(split="val", data_root=inputs["data"])) != 6019:
            raise ValueError("Official testing requires all 6019 nuScenes val frames")
        identity_path = out / "evaluation.json"
        digest = sha256(options["weight"])
        if identity_only and digest != SCRATCH_WEIGHT:
            raise ValueError("Identity evaluation requires the recorded 80.62% checkpoint")
        identity = {"config_sha256": CONFIG, "data": inputs["data"], "weight_sha256": digest,
                    "commit": inputs["commit"], "frames": 6019, "tta": 1 if identity_only else 10}
        if identity_only:
            identity.update(protocol="official_full_fragments_identity", effective_config_sha256=sha256(path))
        if args.resume and identity_path.is_file() and read_json(identity_path) != identity:
            raise ValueError("Cannot reuse native predictions with changed evaluation inputs")
        write_json(identity_path, identity)
        if args.resume and (out / "test.log").is_file():
            (out / "test.log").rename(out / f"test_interrupted_{timestamp().replace(':', '-')}.log")

    cli = Path(inputs["root"]) / ("tools/train.py" if train else "tools/test.py")
    command = [sys.executable, "-u", str(cli), "--num-gpus", "1", "--config-file", str(path),
               "--options", *(f"{key}={value}" for key, value in options.items())]
    if lock_fds:
        from .research_window import supervised_command

        command, view = supervised_command(command, lock_fds, view)
    subprocess.run(command, cwd=inputs["root"], env=view, check=True,
                   **({"pass_fds": lock_fds} if lock_fds else {}))
    if not train:
        result = evaluation_summary(out / "test.log", config.data.names, tta=identity["tta"])
        result["weight_sha256"] = identity["weight_sha256"]
        return result
    # These checkpoints were produced by the launched, pinned trainer.
    last = torch.load(out / "model/model_last.pth", map_location="meta", weights_only=False)
    best_path = out / "model/model_best.pth"
    if last["epoch"] != 50 or not best_path.is_file():
        raise ValueError("Native 50-epoch training lacks its final or best checkpoint")
    return {"epochs": last["epoch"], "optimizer_updates": last["scheduler"]["last_epoch"],
            "best_weight": str(best_path), "best_weight_sha256": sha256(best_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", required=True, choices=("0", "1"))
    parser.add_argument("--arm", required=True, choices=NAMES)
    parser.add_argument("--weight")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    inputs = read_json(args.inputs)
    out = args.out.resolve()
    if not args.resume:
        out.mkdir()
    started = timestamp()
    write_json(out / "status.json", {"status": "running", "started_at": started})
    sys.path.insert(0, inputs["root"])
    try:
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid", "--format=csv,noheader,nounits"], text=True).strip()
        if not uuid.startswith("GPU-") or "\n" in uuid:
            raise SharedEnvironmentError("Cannot map native PTv3 to the assigned physical GPU")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        view = dict(os.environ, PYTHONPATH=inputs["root"], PYTHONDONTWRITEBYTECODE="1")
        write_json(out / "provenance.json", {**inputs, "arm": args.arm, "physical_gpu": args.gpu})
        result = run(args, inputs, out, view)
        write_json(out / "summary.json", result)
        write_json(out / "status.json", {"status": "completed", "started_at": started, "ended_at": timestamp()})
    except BaseException as error:
        missing = (getattr(error, "name", None) or "").split(".")[0]
        shared = isinstance(error, SharedEnvironmentError) or (
            isinstance(error, ImportError) and missing in {"torch", "torch_scatter", "spconv", "flash_attn"}
        )
        write_json(out / "status.json", {"status": "failed", "started_at": started, "ended_at": timestamp(),
                                         "shared_error": shared, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
