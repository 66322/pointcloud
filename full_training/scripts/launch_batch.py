#!/usr/bin/env python3
"""Run the existing full-cycle experiments on the selected physical GPUs."""

import argparse
from dataclasses import dataclass
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
GPU = "{gpu}"
PYTHON = sys.executable
HEARTBEAT_SECONDS = 30.0

# The December export has 50 completed epochs for both fusion arms.
PREVIOUS_BATCH = Path("/home/jovyan/zzx/pointcloud/runs/full_training/december_full_01")
FUSION_PAIR = ("D0", "F0-masked_max_valid_rows")
CORE_TRAIN = ("point-_ptv3_base", "rgb-_rgb_base", "point-full_point_model-full",
              "rgb-rgb_feature_variants-semantic_detail", "matching-local")
CORE_JOBS = (*CORE_TRAIN, *(name + "-eval" for name in CORE_TRAIN),
             "D0-eval-single", "F0-masked_max_valid_rows-eval")


@dataclass(frozen=True)
class Job:
    name: str
    commands: tuple
    output: Path
    cards: int = 1
    after: tuple = ()
    requires: tuple = ()
    env: tuple = ()


def make_jobs(batch, paths, fusion_from=None):
    jobs = []
    point_files = ("ditr_root", "data_root")
    ditr_files = point_files + ("config", "hf_cache", "info")
    rgb_files = ("data_root", "train_info", "val_info", "hf_cache")

    def add(name, *commands, cards=1, after=(), requires=(), env=None):
        jobs.append(Job(name, tuple(commands), batch / "job_records" / name, cards, tuple(after),
                        tuple(requires), tuple((env or {}).items())))

    def experiment(package, entry, *args):
        return (PYTHON, f"experiments/{package}/{entry}.py", "--paths", "{paths}", *args)

    def wrapper(package, *args):
        return ("bash", f"experiments/{package}/run.sh", *args)

    def point(package, method=None, argument="--method"):
        name = f"point-{package}" + (f"-{method}" if method else "")
        out = str(batch / name)
        extra = (argument, method) if method else ()
        add(name, experiment(f"point/{package}", "train", "--out", out, "--gpu", GPU, *extra),
            requires=point_files + ("ptv3_config",) + (("raw_root",) if package == "occupancy_aux" and method == "history" else ()))
        if package == "_ptv3_base":
            evaluate = ("bash", "scripts/run_ptv3_base.sh", "eval", out, GPU, "10")
        else:
            argv = {
                "full_point_model": ("eval", out, GPU, "10"),
                "parent_child_decoder": ("eval", out, GPU, "10"),
                "raw_point_head": ("eval", out, GPU, "10"),
                "scan_neighborhood": ("eval", out, method, GPU, "10"),
                "beam_sparsify": ("eval-grid", out, GPU),
                "class_balance": ("eval", method, out, GPU),
                "occupancy_aux": ("eval", method, out + "/model/model_best.pth", out + "/eval", GPU),
                "ema_training": ("eval", out, "both", GPU, "10"),
                "local_global_encoder": ("eval", out, GPU, "10"),
            }[package]
            evaluate = wrapper(f"point/{package}", *argv)
        if package in {"_ptv3_base", "full_point_model", "raw_point_head", "scan_neighborhood", "local_global_encoder", "parent_child_decoder", "ema_training"}:
            both = (evaluate[:-1] + ("1",), evaluate)
            add(name + "-eval", *both, after=(name,))
        else:
            add(name + "-eval", evaluate, after=(name,))

    # D0 and F0 each reserve one physical card. The torchrun worker sees one GPU.
    for package, method, name in [("_ditr_base", None, "D0"),
                                  ("invalid_visual_isolation", "masked_max_valid_rows", "F0-masked_max_valid_rows"),
                                  ("invalid_visual_isolation", "masked_max_all_rows", "F0-masked_max_all_rows"),
                                  ("invalid_visual_isolation", "original", "F0-original"),
                                  ("invalid_visual_isolation", "masked_max", "F0-masked_max"),
                                  ("invalid_visual_isolation", "valid_rows", "F0-valid_rows"),
                                  ("point_independent_correction", None, "F"),
                                  *(("scale_division", m, f"scale-{m}") for m in
                                    ("four_layer", "coarsest_only", "coarse_semantic_fine_detail", "same_capacity_point"))]:
        options = ("--treatment", method) if method else ()
        package = f"fusion/{package}"
        out = str(batch / name)
        train = experiment(package, "train", "--out", out, *options)
        add(name, (PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", *train[1:]),
            requires=ditr_files)
        reuse = fusion_from is not None and name in FUSION_PAIR
        weight = (fusion_from if reuse else batch) / name / "model/model_best.pth"
        eval_args = ("--weight", str(weight), "--gpu", GPU)
        dependencies = ({"after": (), "requires": (*ditr_files, weight)} if reuse
                        else {"after": (name,)})
        if name == "D0":
            add("D0-eval", experiment(package, "evaluate", "--out", out + "/eval",
                                      *eval_args, "--condition", "clean", "--tta", "10"), **dependencies)
            add("D0-eval-single", *(experiment(package, "evaluate", "--out", out + "/eval_single",
                                               *eval_args, "--condition", condition, "--tta", "1")
                                   for condition in ("clean", "only_front", "none")), **dependencies)
        else:
            add(name + "-eval", *(experiment(package, "evaluate", "--out", out + "/eval",
                                             *eval_args, "--condition", condition, "--tta", "1", *options)
                                 for condition in ("clean", "only_front", "none")), **dependencies)

    for package in ("_ptv3_base", "local_global_encoder", "parent_child_decoder", "ema_training"):
        point(package)
    for package, methods in {
        "raw_point_head": ("zero", "geom"), "scan_neighborhood": ("e0", "e1", "s0", "s1"),
        "beam_sparsify": ("beam", "uniform"), "class_balance": ("freq", "bgfp"),
        "occupancy_aux": ("self", "history"), "full_point_model":
        ("full", "minus_beam", "minus_encoder", "minus_decoder", "zero_geom"),
    }.items():
        for method in methods:
            point(package, method, "--ablation" if package == "full_point_model" else "--method")

    for package, methods, selector in (
        ("_rgb_base", (None,), "--variant"),
        ("rgb_feature_variants", ("multilayer_equal_capacity", "semantic_detail", "intra_patch_rgb", "intra_patch_shuffled"), "--variant"),
        ("rgb_depth_aux", ("aux_head", "depth_head"), "--variant"),
        ("rgb_quality_consistency", ("blur", "blur_consistency"), "--variant"),
        ("teacher_relation", ("t1", "t2", "t3"), "--method"),
    ):
        for method in methods:
            name = f"rgb-{package}" + (f"-{method}" if method else "")
            out = str(batch / name)
            config = ("--config", "experiments/image/teacher_relation/configs/teacher_50ep.json") if package == "teacher_relation" else ()
            options = (selector, method) if method else ()
            add(name, experiment(f"image/{package}", "train", "--out", out, "--gpu", GPU, *config, *options),
                requires=point_files + ("config", "ptv3_config", "hf_cache") if package == "teacher_relation" else rgb_files)
            if package in ("_rgb_base", "rgb_depth_aux", "rgb_feature_variants", "teacher_relation"):
                weight_arg = "--checkpoint" if package == "teacher_relation" else "--weight"
                add(name + "-eval", experiment(f"image/{package}", "evaluate", "--out", out + "/eval",
                                               "--gpu", GPU, weight_arg, out + "/model/model_best.pth",
                                               *config, *options), after=(name,))

    rgb_weights = [("clean", "rgb-_rgb_base"), ("blur", "rgb-rgb_quality_consistency-blur"),
                   ("blur_consistency", "rgb-rgb_quality_consistency-blur_consistency")]
    rgb_args = [arg for label, name in rgb_weights
                for arg in ("--weight", f"{label}={batch / name / 'model/model_best.pth'}")]
    add("rgb-quality-eval", experiment("image/rgb_quality_consistency", "evaluate", "--gpu", GPU,
                                       "--out", str(batch / "rgb-quality-eval"), "--control", "blur",
                                       "--new", "blur_consistency", *rgb_args),
        after=[name for _, name in rgb_weights])

    for method in ("local", "coords"):
        name = f"matching-{method}"
        out = str(batch / name)
        add(name, wrapper("alignment/learned_matching", "train", method, GPU, out), requires=rgb_files)
        # Only one physical card is visible to the process, at logical index 0.
        add(name + "-eval", wrapper("alignment/learned_matching", "eval", method, GPU, out),
            after=(name,), env={"DEVICE": "cuda:0"})

    correction = "fusion/frozen_student_correction"
    config = ("--config", f"experiments/{correction}/configs/correction_50ep.json")
    pca = batch / "frozen-pca"
    pca_path = str(pca / "dino_pca_1024_64.npz")
    frozen_files = (*point_files, "config", "hf_cache", "t0_weight")
    add("frozen-pca", experiment(correction, "train", "--fit-pca", "--gpu", GPU, "--out", str(pca), *config),
        requires=frozen_files)
    for student in ("t0", "t3"):
        source = () if student == "t0" else ("rgb-teacher_relation-t3",)
        arms = tuple(f"frozen-{student}/{head}" for head in ("p", "v"))
        for head, name in zip(("p", "v"), arms):
            add(name, experiment(correction, "train", "--student", student, "--head", head,
                                 "--gpu", GPU, "--pca", pca_path, "--out", str(batch / name), *config),
                after=(*source, "frozen-pca"), requires=frozen_files)
        add(f"frozen-{student}-eval", experiment(correction, "evaluate", "--student", student,
                                                 "--student-out", str(batch / f"frozen-{student}"),
                                                 "--pca", pca_path, "--gpu", GPU, "--out",
                                                 str(batch / f"frozen-{student}-eval"), *config), after=arms)

    for method in ("yaw", "translation", "visibility", "timesync", "multicam"):
        name = f"geometry-{method}"
        add(name, experiment("alignment/geometry_calibration", "evaluate", "--study", method,
                             "--out", str(batch / name)), cards=0)
    for target, key in (("semantickitti", "semantickitti_root"), ("semanticstf", "semanticstf_root")):
        name = f"transfer-{target}"
        add(name, experiment("datasets/cross_dataset_transfer", "evaluate", "--target", target,
                             "--gpu", GPU, "--out", str(batch / name)), requires=("t0_weight", key))
    for variant in ("b_upsampled", "c_direct"):
        for condition in ("clean", "yaw_m3", "yaw_p3"):
            name = f"large-{variant}-{condition}"
            package = "image/large_image_inference"
            add(name, experiment(package, "evaluate", "--config", f"experiments/{package}/configs/large_image_inference.json",
                                 "--variant", variant, "--condition", condition, "--gpu", GPU,
                                 "--out", str(batch / name)), requires=("l2_control_weight",))

    def author(package, name, command, *, cards=1, after=(), env=None, options=(), needs=()):
        path = str(batch / name)
        variables = {"WORK": path, "OUT": path, "LOG_DIR": path + "/logs", "GPUS": str(cards),
                     "R03_RUNS_DIR": str(batch / "R03"), "R04_RUNS_DIR": str(batch / "R04"),
                     "NAME": batch.name, **(env or {})}
        add(name, ("bash", f"reproduction/{package}/run.sh", command, *options), cards=cards,
            after=after, requires=needs, env=variables)

    r01 = "R01_litept"
    author(r01, "R01-train", "train", cards=2, needs=("LITEPT_REPO", "LITEPT_DATA"))
    author(r01, "R01-author-eval", "eval-author", needs=("LITEPT_REPO", "LITEPT_DATA", "LITEPT_AUTHOR_WEIGHT"))
    r02 = "R02_volt"
    author(r02, "R02-train", "train", cards=2, needs=("VOLT_REPO", "VOLT_DATA", "VOLT_TEACHER_WEIGHT"))
    author(r02, "R02-author-eval", "eval-author", needs=("VOLT_REPO", "VOLT_DATA", "VOLT_AUTHOR_WEIGHT", "VOLT_TEACHER_WEIGHT"))
    r03 = "R03_pointcnnpp"
    for stage in ("pretrain", "ft-self", "ft-author", "eval-author", "eval-selftrain"):
        after = {"ft-self": ("R03-pretrain",), "eval-selftrain": ("R03-ft-self",)}.get(stage, ())
        weights = ("R03_WEIGHTS_DIR",) if stage in ("ft-author", "eval-author") else ()
        author(r03, "R03-" + stage, stage, cards=2, after=after,
               needs=("R03_POINTELLIGENCE_DIR", "R03_NUSCENES_PROCESSED", "R03_PYTHON") + weights)
    r04 = "R04_vavit"
    author(r04, "R04-train", "train", cards=2, env={"R04_LAUNCH_FLAG": "--multiprocessing-distributed"}, needs=("R04_VAVIT_DIR", "NUSCENES_RAW"))
    author(r04, "R04-eval-author", "eval-author", needs=("R04_VAVIT_DIR", "NUSCENES_RAW", "R04_AUTHOR_RUN_DIR"))
    author(r04, "R04-eval-selftrain", "eval-selftrain", after=("R04-train",), needs=("R04_VAVIT_DIR", "NUSCENES_RAW"))
    author("R05_rangevim", "R05-train", "train", cards=2, env={"NPROC": "2", "GPU_LIST": "{devices}"}, needs=("RANGEVIM_REPO", "NUSCENES_RAW", "TINYVIM_WEIGHT", "R05_PYTHON"))
    author("R05_rangevim", "R05-author-eval", "eval", env={"EVAL_GPU": GPU}, needs=("RANGEVIM_REPO", "NUSCENES_RAW", "RANGEVIM_AUTHOR_WEIGHT", "R05_PYTHON"))
    author("R05_rangevim", "R05-selftrain-eval", "eval-selftrain", after=("R05-train",),
           env={"OUT": str(batch / "R05-train"), "EVAL_GPU": GPU}, needs=("RANGEVIM_REPO", "NUSCENES_RAW", "R05_PYTHON"))
    author("R06_geoid", "R06-source", "train-source", needs=("GEOID_REPO", "NUSCENES_RAW", "GEOID_SOURCE_CONFIG", "R06_PYTHON"))
    author("R06_geoid", "R06-adapt", "train-adapt", after=("R06-source",), needs=("GEOID_REPO", "NUSCENES_C", "GEOID_ADAPT_CONFIG", "R06_PYTHON"))
    for inputs in ("", "_nocolor", "_nonormal"):
        for mode in ("lin", "dec", "ft"):
            stage = mode + inputs
            author("R07_utonia", "R07-" + stage, stage, cards=2, env={"EXP_NAME": batch.name + "-" + stage},
                   needs=("POINTCEPT_ROOT", "UTONIA_WEIGHT"))
    for stage in ("s1_lin", "s2_lin", "s1_ft", "s2_ft"):
        author("R08_vino", "R08-" + stage, "train", cards=2, options=(stage,),
               needs=("VINO_REPO", "VINO_DATA", "VINO_WEIGHTS_DIR"))
    for condition in ("clean", "yaw_m3", "yaw_p3", "blur", "only_front"):
        name = f"A01-{condition}"
        author("A01_anyup", name, "eval", options=(condition, GPU), env={"OUT_ROOT": str(batch / name)},
               needs=("l2_control_weight", "anyup_repo", "anyup_commit", "anyup_paper_weight"))
    # Let the two proven DITR entry points start first. Queue the remaining work together.
    front = {"D0": 0, "F0-masked_max_valid_rows": 1, "F0-masked_max_all_rows": 1,
             "F0-valid_rows": 1, "F0-original": 1, "R01-author-eval": 2,
             "rgb-_rgb_base": 3, "large-c_direct-clean": 4, "geometry-yaw": 4}
    return sorted(jobs, key=lambda job: front.get(job.name, 5))


def read_status(job):
    path = job.output / "batch_status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_status(job, status, **fields):
    job.output.mkdir(parents=True, exist_ok=True)
    target = job.output / "batch_status.json"
    working = target.with_suffix(".tmp")
    payload = {"job": job.name, "status": status, "updated_at": time.time(), **fields}
    working.write_text(json.dumps(payload,
                                  ensure_ascii=False, indent=2), encoding="utf-8")
    working.replace(target)


def process_alive(pid):
    """Return whether a local process id is still alive without requiring psutil."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def recover_stale_running(job, *, stale_after_seconds=3600.0):
    """Mark a dead/stale ``running`` marker as ``interrupted``.

    A reboot can leave the JSON marker behind after the child process disappears.
    A live PID wins over the age check; old markers without a PID use file mtime.
    """
    state = read_status(job)
    if state.get("status") != "running":
        return state.get("status")
    now = time.time()
    marker = job.output / "batch_status.json"
    try:
        mtime = marker.stat().st_mtime
    except OSError:
        mtime = 0.0
    # Once a heartbeat exists it is the liveness signal.  ``updated_at`` may be
    # refreshed by a later status write without a child process heartbeat (for
    # example while recovering a marker), so taking ``max`` can keep a dead job
    # looking alive forever.  Old markers without a heartbeat fall back to the
    # status timestamp and finally the file mtime.
    raw_last = state.get("heartbeat_at") or state.get("updated_at") or mtime
    try:
        last = float(raw_last)
    except (TypeError, ValueError):
        last = float(mtime)
    if process_alive(state.get("pid")):
        return "running"
    if last and now - last <= float(stale_after_seconds):
        return "running"
    write_status(job, "interrupted", previous_status=state,
                 interrupted_at=now,
                 reason="stale running marker: process is not alive")
    return "interrupted"


DIRECTORIES = {
    "ditr_root", "data_root", "hf_cache", "raw_root", "anyup_repo",
    "semantickitti_root", "semanticstf_root", "LITEPT_REPO", "LITEPT_DATA",
    "VOLT_REPO", "VOLT_DATA", "R03_POINTELLIGENCE_DIR", "R03_NUSCENES_PROCESSED",
    "R03_WEIGHTS_DIR", "R04_VAVIT_DIR", "R04_AUTHOR_RUN_DIR", "NUSCENES_RAW",
    "RANGEVIM_REPO", "GEOID_REPO", "NUSCENES_C", "POINTCEPT_ROOT", "VINO_REPO",
    "VINO_DATA", "VINO_WEIGHTS_DIR",
}


def configured_value(resources, key):
    return resources.get(key) or os.environ.get(key)


def resource_issue(resources, key):
    if isinstance(key, Path):
        return None if key.is_file() else f"missing checkpoint ({key})"
    value = configured_value(resources, key)
    if not value:
        return f"{key}: missing setting"
    if key == "anyup_commit":
        return None
    if key.endswith("_PYTHON"):
        return None if shutil.which(value) else f"{key}: interpreter unavailable ({value})"
    path = ROOT / Path(value).expanduser()
    available = path.is_dir() if key in DIRECTORIES else path.is_file()
    return None if available else f"{key}: missing {'directory' if key in DIRECTORIES else 'file'} ({path})"


def missing_resources(job, resources):
    missing = [issue for key in job.requires if (issue := resource_issue(resources, key))]
    if missing:
        return missing

    requirements = []
    if job.name == "R03-ft-author":
        requirements.append(("R03_WEIGHTS_DIR", "msc_model_last.pth"))
    if job.name == "R03-eval-author":
        requirements.append(("R03_WEIGHTS_DIR", "finetune_model_best.pth"))
    if job.name == "R04-eval-author":
        requirements += [("R04_AUTHOR_RUN_DIR", f"ckpt_{kind}.pth") for kind in ("last", "best")]
    if job.name.startswith("R08-"):
        stage = "stage1" if job.name.startswith("R08-s1_") else "stage2"
        requirements.append(("VINO_WEIGHTS_DIR", f"vino_outdoor_{stage}.pth"))
    for prefix, data_key in (("R01-", "LITEPT_DATA"), ("R02-", "VOLT_DATA"), ("R08-", "VINO_DATA")):
        if job.name.startswith(prefix):
            splits = ("val",) if job.name.endswith("-eval") else ("train", "val")
            requirements += [(data_key, f"info/nuscenes_infos_10sweeps_{split}.pkl") for split in splits]
    if job.name.startswith("R07-"):
        root = configured_value(resources, "UTONIA_DATA")
        if root:
            requirements += [("UTONIA_DATA", f"info/nuscenes_infos_10sweeps_{split}.pkl") for split in ("train", "val")]
        else:
            requirements += [("POINTCEPT_ROOT", f"data/nuscenes/info/nuscenes_infos_10sweeps_{split}.pkl")
                             for split in ("train", "val")]
    for key, file in requirements:
        path = ROOT / Path(configured_value(resources, key)).expanduser() / file
        if not path.is_file():
            missing.append(f"{key}: missing file ({path})")
    return missing


def resume_command(job, command):
    """Resume only an interrupted training run with its own saved checkpoint."""
    if job.name not in (*CORE_TRAIN, *FUSION_PAIR):
        return command
    checkpoint = job.output.parents[1] / job.name / "model/model_resume.pth"
    if not checkpoint.is_file():
        # A trainer refuses to overwrite an existing interrupted output.
        # Keep that evidence intact and let dispatch mark the job blocked so
        # the operator can choose a new batch explicitly.
        return None
    if job.name == "matching-local":
        return (*command[:2], "resume", *command[3:])
    return (*command, "--resume")


def dispatch(jobs, paths, gpus, resources, history):
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

    def execute(job, devices):
        selected = ",".join(devices)
        effective_paths = paths
        if job.name.startswith("frozen-") and configured_value(resources, "t3_weight") and resource_issue(resources, "t3_weight"):
            job.output.mkdir(parents=True, exist_ok=True)
            keys = json.loads(paths.read_text(encoding="utf-8"))
            keys.pop("t3_weight", None)
            effective_paths = job.output / "paths.effective.json"
            effective_paths.write_text(json.dumps(keys, indent=2), encoding="utf-8")
        if job.name.startswith("frozen-t3"):
            keys = json.loads(effective_paths.read_text(encoding="utf-8"))
            if resource_issue(resources, "t3_weight"):
                trained = job.output.parents[2] if "/" in job.name else job.output.parents[1]
                keys["t3_weight"] = str(trained / "rgb-teacher_relation-t3/model/model_best.pth")
            job.output.mkdir(parents=True, exist_ok=True)
            effective_paths = job.output / "paths.effective.json"
            effective_paths.write_text(json.dumps(keys, indent=2), encoding="utf-8")
        replace = {"{gpu}": devices[0] if devices else "", "{devices}": selected, "{paths}": str(effective_paths)}
        commands = [tuple(replace.get(arg, arg) for arg in command) for command in job.commands]
        # A temporarily missing resource may have changed interrupted to blocked.
        # Keep using the run's checkpoint once that resource is restored.
        retry_output = job.output.parents[1] / job.name
        if history.get(job.name) in {"interrupted", "blocked"} and retry_output.is_dir():
            resumed = [resume_command(job, command) for command in commands]
            if any(command is None for command in resumed):
                write_status(job, "blocked", error="Existing run has no model_resume.pth. "
                             "Use a new batch directory.")
                print(f"[blocked] {job.name}: no model_resume.pth; use a new batch", flush=True)
                return "blocked"
            commands = resumed
        effective = os.environ | resources | {key: replace.get(value, value) for key, value in job.env}
        effective |= {"CUDA_VISIBLE_DEVICES": selected, "PATHS": str(effective_paths)}
        prefixes = {
            "R01": {"NUSCENES_DATA": "LITEPT_DATA", "AUTHOR_WEIGHT": "LITEPT_AUTHOR_WEIGHT"},
            "R02": {"NUSCENES_DATA": "VOLT_DATA", "TEACHER_WEIGHT": "VOLT_TEACHER_WEIGHT", "AUTHOR_WEIGHT": "VOLT_AUTHOR_WEIGHT"},
            "R03": {"PYTHON": "R03_PYTHON"},
            "R05": {"REPO": "RANGEVIM_REPO", "DATA_ROOT": "NUSCENES_RAW", "PRETRAINED": "TINYVIM_WEIGHT",
                    "PYTHON": "R05_PYTHON"},
            "R06": {"PYTHON": "R06_PYTHON", "NUSCENES_DATA": "NUSCENES_RAW"},
            "R08": {"NUSCENES_DATA": "VINO_DATA", "WEIGHTS_DIR": "VINO_WEIGHTS_DIR"},
        }
        for target, source in prefixes.get(job.name.split("-", 1)[0], {}).items():
            if effective.get(source):
                effective[target] = effective[source]
        if job.name == "R05-author-eval":
            effective["CKPT"] = effective["RANGEVIM_AUTHOR_WEIGHT"]
        write_status(job, "running", gpus=devices, commands=commands,
                     launcher_pid=os.getpid(), started_at=time.time())
        print(f"[start] {job.name} GPU={selected or 'CPU'}", flush=True)
        with (job.output / "batch.log").open("a", encoding="utf-8") as log:
            try:
                for command in commands:
                    log.write(f"\n$ {shlex.join(command)}\n")
                    log.flush()
                    process = subprocess.Popen(command, cwd=ROOT, env=effective,
                                               stdout=log, stderr=subprocess.STDOUT)
                    write_status(job, "running", gpus=devices, commands=commands,
                                 launcher_pid=os.getpid(), pid=process.pid,
                                 heartbeat_at=time.time(), started_at=time.time())
                    while True:
                        try:
                            return_code = process.wait(timeout=HEARTBEAT_SECONDS)
                            break
                        except subprocess.TimeoutExpired:
                            write_status(job, "running", gpus=devices, commands=commands,
                                         launcher_pid=os.getpid(), pid=process.pid,
                                         heartbeat_at=time.time(), started_at=time.time())
                    if return_code:
                        raise subprocess.CalledProcessError(return_code, command)
            except (subprocess.CalledProcessError, OSError) as error:
                write_status(job, "failed", error=str(error), commands=commands, gpus=devices)
                print(f"[failed] {job.name}: {error}; {log.name}", flush=True)
                return "failed"
        write_status(job, "completed", gpus=devices, commands=commands)
        print(f"[done] {job.name}", flush=True)
        return "completed"

    remaining = {job.name: job for job in jobs}
    finished = history.copy()
    for name in remaining:
        if finished.get(name) == "blocked":
            finished[name] = "pending"
    free = list(gpus)
    running = {}
    with ThreadPoolExecutor(max_workers=len(gpus) + 1) as pool:
        while remaining or running:
            for name, job in list(remaining.items()):
                if finished.get(name) in {"completed", "failed", "running"}:
                    remaining.pop(name)
                    continue
                missing = missing_resources(job, resources)
                after = tuple(key for key in job.after
                              if key != "rgb-teacher_relation-t3" or resource_issue(resources, "t3_weight"))
                blockers = [key for key in after if finished.get(key) in {"failed", "blocked"}]
                if missing or blockers or job.cards > len(gpus):
                    write_status(job, "blocked", missing=missing, dependencies=blockers, cards=job.cards)
                    print(f"[blocked] {name}: {missing + blockers or ['insufficient GPUs']}", flush=True)
                    remaining.pop(name)
                    finished[name] = "blocked"
                    continue
                if any(finished.get(key) != "completed" for key in after) or len(free) < job.cards:
                    continue
                if not job.cards and any(other.cards == 0 for other, _ in running.values()):
                    continue
                devices = free[:job.cards]
                del free[:job.cards]
                finished[name] = "running"
                running[pool.submit(execute, job, devices)] = (job, devices)
                remaining.pop(name)
            if not running:
                for job in remaining.values():
                    write_status(job, "blocked", dependencies=[key for key in job.after if finished.get(key) != "completed"])
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                job, devices = running.pop(future)
                finished[job.name] = future.result()
                free.extend(devices)
                free.sort(key=gpus.index)

    return int(any(read_status(job).get("status") in {"failed", "blocked", "interrupted"}
                   for job in jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "status", "run"))
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", choices=("0", "1"), default=("0", "1"))
    parser.add_argument("--include", nargs="+", default=("*",))
    parser.add_argument("--skip", nargs="*", default=())
    parser.add_argument("--profile", choices=("all", "core"), default="all",
                        help="core 仅五次训练并补评历史 D0/F0。默认 all 保留完整队列")
    parser.add_argument("--fusion-from", type=Path, default=PREVIOUS_BATCH,
                        help="core 只读取此批次的 D0/F0 最佳权重，结果写到新批次")
    parser.add_argument("--stale-after-minutes", type=float, default=60.0,
                        help="running 标记超过该时长且 PID 已退出时标记 interrupted（默认 60）")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus 不能重复")
    paths = args.paths.resolve()
    batch = args.batch.resolve()
    settings = json.loads(paths.read_text(encoding="utf-8"))
    if not settings.get("val_info") and settings.get("info"):
        settings["val_info"] = settings["info"]
    if not settings.get("info") and settings.get("val_info"):
        settings["info"] = settings["val_info"]
    if settings.get("data_root") and not settings.get("train_info"):
        info = Path(settings["data_root"]) / "info/nuscenes_infos_10sweeps_train.pkl"
        if info.is_file():
            settings["train_info"] = str(info)
    if settings.get("ditr_root") and not settings.get("ptv3_config"):
        config = Path(settings["ditr_root"]) / "configs/nuscenes/semseg-pt-v3m1-0-base.py"
        if config.is_file():
            settings["ptv3_config"] = str(config)
    resources = {key: value for key, value in settings.items() if isinstance(value, str) and value}
    fusion_from = args.fusion_from.expanduser().resolve() if args.profile == "core" else None
    if fusion_from == batch and args.mode == "run":
        parser.error("请把 --batch 指向新批次，避免覆盖历史 D0/F0 评测")
    jobs = make_jobs(batch, paths, fusion_from)
    selected = [job for job in jobs
                if (args.profile != "core" or job.name in CORE_JOBS)
                and any(fnmatch(job.name, pattern) for pattern in args.include)
                and not any(fnmatch(job.name, pattern) for pattern in args.skip)]
    if args.profile == "core":
        selected.sort(key=lambda job: 0 if job.name in CORE_TRAIN[:2] else 1)
        print(f"core: batch={batch} fusion_from={fusion_from} jobs={len(selected)}")
    if not selected:
        parser.error("未选中任务，请核对 --profile / --include / --skip")
    if args.mode in ("plan", "status"):
        for job in selected:
            state = read_status(job)
            missing = missing_resources(job, resources)
            print(job.name, f"cards={job.cards}", state.get("status", "pending"),
                  "GPU=" + ",".join(map(str, state["gpus"])) if state.get("gpus") else "",
                  "missing=" + ",".join(missing) if missing else "",
                  "after=" + ",".join(job.after) if job.after else "", state.get("error", ""))
        return 0
    batch.mkdir(parents=True, exist_ok=True)
    # A server session owns a batch directory while it is assigning GPUs and recording runs.
    import fcntl
    with (batch / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"已有批次进程在使用 {batch}")
        # Keep the paths that actually reach trainers with the batch metadata.
        paths = batch / "paths.effective.json"
        paths.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stale_after = max(1.0, float(args.stale_after_minutes) * 60.0)
        history = {}
        selected_names = {job.name for job in selected}
        for job in jobs:
            state = read_status(job)
            status = state.get("status")
            if status == "running" and job.name in selected_names:
                status = recover_stale_running(job, stale_after_seconds=stale_after)
            history[job.name] = status
        return dispatch(selected, paths, args.gpus, resources, history)


if __name__ == "__main__":
    sys.exit(main())
