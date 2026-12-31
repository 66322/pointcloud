"""Read-only checks for the GPU-0 continuation. No queue or training state writes.

The E02+ jobs deliberately retain Gemini's default random initialization. This
module checks their code contracts and data assets, but does not add a LitePT
checkpoint as an implicit warm start.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def inspect_resume(folder, cfg):
    """Only read atomically published checkpoints. The live epoch is intentionally ignored."""
    import numpy as np
    import torch

    def load(name):
        return torch.load(folder / "model" / name, map_location="cpu", weights_only=False, mmap=True)

    saved = load("model_resume.pth")
    best = load("model_best.pth")
    previous = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    epoch = int(saved["epoch"])
    protocol = cfg["protocol"]
    expected = (previous["train_frames"] // protocol["batch_size"]) * protocol["epochs"]
    if (saved["experiment_id"] != cfg["id"] or saved["config"] != cfg or previous["config"] != cfg
            or previous.get("warmstart") or saved["train_scenes"] != previous["scenes"]
            or not 1 <= saved["best_epoch"] <= epoch <= protocol["epochs"]
            or best["experiment_id"] != cfg["id"] or best["epoch"] != saved["best_epoch"] or not best["state_dict"]
            or saved["total_steps"] != expected or saved["updates"] < 1 or not saved["ema"].get("teacher")
            or not all(saved.get(key) for key in ("state_dict", "optimizer", "scheduler", "epoch_row", "slice_row"))
            or not all(key in saved for key in ("rng", "cuda_rng", "python_rng", "numpy_rng"))):
        raise ValueError("S6_01 配置、场景、最佳权重或恢复状态不匹配，请复查断点")
    with np.load(folder / "scene_confusion.npz", allow_pickle=False) as history:
        if any(f"epoch_{i:03d}" not in history.files for i in range(1, epoch + 1)):
            raise ValueError("缺少断点对应的逐轮场景记录")
    for path in (folder / "epochs.csv", folder / "telemetry/val_slices_epochs.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            epochs = [int(r["epoch"]) for r in csv.DictReader(stream)]
        if epochs not in (list(range(1, epoch)), list(range(1, epoch + 1))):
            raise ValueError(f"逐轮记录和第 {epoch} 轮断点不符：{path}")
    print(f"S6_01 第 {epoch}/{protocol['epochs']} 轮断点可读，最佳第 {best['epoch']} 轮，含优化器及 EMA 教师。")


def check_sam(paths, needs_prep):
    import torch
    from experiments.next_stage.runtime.gpu_env import verify_sam2_assets
    from experiments.next_stage.sam2_contours.extract_sam2_cache import build_sam2_predictor

    cache = Path(paths["sam2_mask_cache"])
    if not needs_prep:
        verify_sam2_assets(paths, require_ready_cache=True)
        print(f"SAM2 已有完整训练缓存，复用 {cache}")
        return
    count = sum(1 for _ in (cache / "train").glob("*.npz"))
    print(f"SAM2 缓存 {count}/28130 帧，PREP_08 将补齐并生成清单。目录 {cache}")
    parent = next(p for p in (cache, *cache.parents) if p.exists())
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        raise ValueError(f"缓存目录不可写：{parent}")
    print(f"SAM2 所在磁盘可用 {shutil.disk_usage(parent).free / 2**30:.1f} GiB")
    info = verify_sam2_assets(paths, require_ready_cache=False)
    try:
        predictor = build_sam2_predictor(info, torch.device("cpu"))
    except Exception:
        package = Path(info.get("sam2_repo", "")) / "sam2"
        if package.is_dir():
            print("SAM2 仓库中的同名配置", [str(p.relative_to(package)) for p in package.rglob(Path(info["sam2_config"]).name)])
        raise
    print(f"SAM2 权重及配置在 CPU 加载成功 {type(predictor).__name__}，{info['sam2_config']}")


def check_sample(paths, split, *, cached, sweeps, vino, report):
    from experiments.next_stage.runtime.fast_data import FastNuScenesDataset

    ds = FastNuScenesDataset(paths["data_root"], split=split,
                             samples_json_path=paths.get("nuscenes_samples"),
                             sam2_cache_dir=paths["sam2_mask_cache"] if cached else None,
                             require_sam2=cached)
    if len(ds) != {"train": 28130, "val": 6019}[split]:
        raise ValueError(f"索引帧数异常 {split}={len(ds)}")
    ds[0]  # Decode a real LiDAR frame, labels, and images without spawning any loader workers.
    print(f"nuScenes {split} {len(ds)} 帧，首帧点云、标签和图像读取成功")
    if vino:
        def check_panoptic():
            rel = ds.data_list[0].get("gt_panoptic_path")
            if not rel or not (ds.data_root / "raw" / rel).is_file():
                raise ValueError(f"{split} 首帧缺少 gt_panoptic_path 或标注文件 {rel}")
        report(f"VINO {split}", check_panoptic)
    if sweeps:
        def check_history():
            entry = next((row for row in ds.data_list if len(row.get("sweeps") or []) >= 9), None)
            if entry is None:
                raise ValueError(f"{split} 无包含 9 帧历史的样本")
            ds.num_sweeps = 10
            *_, keyframes = ds._load_lidar_and_sweeps(entry)
            if keyframes.all():
                raise ValueError(f"{split} 样本未读到真实历史点云")
            print(f"10-sweep {split} 样本读取成功")
        report(f"10-sweep {split}", check_history)


def child(queue, args, cwd):
    result = subprocess.run([str(queue.python_bin), "-B", *args], cwd=cwd, text=True, errors="replace",
                            env=dict(queue.base_env, CUDA_VISIBLE_DEVICES=""),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        lines = result.stdout.splitlines()
        errors = [s for s in lines if "[ERROR]" in s or s.lstrip().startswith("* ")]
        raise RuntimeError("\n".join((errors or lines)[-12:]) or f"退出码 {result.returncode}")


def official_check(queue, task):
    from reproduction._shared.stage_result import next_action

    p = queue.paths
    full = Path(queue.placeholders["FULL_TRAINING"])
    tid = task["id"]
    for out in task["expected_outputs"]:
        if out.endswith("metrics.csv"):
            next_action(Path(out.replace("{RUN_ROOT}", str(queue.run_root))).parent)
    # prepare.py in R01 always writes provenance.json. Redirect only this scratch report.
    with tempfile.TemporaryDirectory(prefix="pc_prepare_") as scratch:
        if tid.startswith("S2_03_"):
            name, repo = "R01_litept", p["litept_repo"]
            args = ["--repo", repo, "--paths", str(queue.paths_file),
                    "--author-weight", p["litept_author_weight"], "--out", scratch]
        elif tid.startswith("S2_04_"):
            name, repo = "R08_vino", p["vino_repo"]
            args = ["--official-root", repo, "--weights-dir", p["vino_weights"], "--dry-run", "--strict"]
        else:
            name, repo = "R07_utonia", p["utonia_repo"]
            args = ["--official-root", repo, "--weights-dir", str(Path(p["utonia_weight"]).parent),
                    "--dry-run", "--strict"]
        pkg = full / "reproduction" / name
        if not (pkg / "run.sh").is_file() or not (Path(repo) / "tools/train.py").is_file():
            raise FileNotFoundError(f"缺少 {name} 启动入口或 {repo}/tools/train.py")
        child(queue, [str(pkg / "prepare.py"), *args, "--data-root", p["data_root"]], full)
        # Match the official checkout's Python import context, without invoking its CLI.
        module = "engines.train" if name == "R01_litept" else "pointcept.engines.train"
        child(queue, ["-c", f"import {module}"], repo)


def prior_errors(queue, task):
    tid = task["id"]
    row = queue.state["tasks"].get(tid, {})
    if not row.get("status", "").startswith("skipped_"):
        return
    suffix = "preflight" if row["status"] == "skipped_preflight" else "run"
    log = queue.log_dir / f"{tid}.{suffix}.log"
    if not log.is_file():
        print(f"{tid} 原因 {row.get('reason', '未知')}，未找到 {log}")
        return
    with log.open("rb") as stream:
        stream.seek(max(log.stat().st_size - 65536, 0))
        lines = stream.read().decode(errors="replace").splitlines()
    details = [s for s in lines if re.search(r"Error:|Exception:|\[ERROR\]|^\s+\* |缺少|失败", s)]
    print(f"{tid} 上次日志 {log.name}")
    for line in (details or lines[-4:])[:6]:
        print(" ", line[:350])


def cpu_checks(queue, plan, *, live_s6=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or queue.base_env["CUDA_VISIBLE_DEVICES"] != "":
        raise RuntimeError("CPU 预检要求隐藏 GPU")
    failures = list(plan["issues"])

    def report(label, fn):
        try:
            fn()
            return True
        except Exception as exc:
            print(f"[待处理] {label}  {type(exc).__name__} {exc}", flush=True)
            failures.append(label)
            return False

    print(f"训练盘可用 {shutil.disk_usage(queue.run_root).free / 2**30:.1f} GiB")
    if Path("/dev/shm").is_dir():
        print(f"/dev/shm 可用 {shutil.disk_usage('/dev/shm').free / 2**30:.1f} GiB")
    ids = {t["id"] for t in plan["tasks"]}
    prep = any(i.startswith("PREP_08_") for i in ids)
    need_sam = prep or any("sam2_cache" in t["preflight_checks"] for t in plan["tasks"])
    if need_sam:
        report("SAM2", lambda: check_sam(queue.paths, prep))
    if ids and queue.paths.get("data_root"):
        for split in ("train", "val"):
            report(f"nuScenes {split}", lambda: check_sample(
                queue.paths, split, cached=need_sam and not prep and split == "train",
                sweeps=any(i.startswith("S6_02_") for i in ids),
                vino=any(i.startswith("S2_04_") for i in ids), report=report))

    for task in plan["tasks"]:
        tid = task["id"]
        if tid.startswith("S6_01_") and "--resume" in task["command"]:
            folder, cfg = next(iter(queue._training_configs(task).items()))
            if live_s6:
                print("[延后] S6_01 仍有旧进程匹配运行目录，断点检查留到切换前；不读取活动训练目录")
            else:
                report("S6_01 断点", lambda: inspect_resume(folder, cfg))
        official = tid.startswith(("S2_03_", "S2_04_", "S2_05_"))
        if official:
            prior_errors(queue, task)
        # A missing derived cache is expected only if its producer is in this plan.
        checks = [c for c in task["preflight_checks"] if not (prep and c == "sam2_cache")]
        errors = []
        for check in checks:
            ok, reason = queue.check_task_preflight(dict(task, preflight_checks=[check]))
            if not ok:
                errors.append(reason)
        if errors:
            print(f"[待处理] {tid}  {'，'.join(errors)}")
            failures.append(tid)
        elif official and not report(tid, lambda: official_check(queue, task)):
            continue
        if tid.startswith("E02P_"):
            entry = Path(task["config"]).parents[1] / "train.py"
            if not report(tid, lambda: child(queue, [str(entry), "--config", task["config"], "--self-check"], task["cwd"])):
                continue
        if not errors:
            wait = "，缓存由 PREP_08 生成" if prep and "sam2_cache" in task["preflight_checks"] else ""
            print(f"[通过] {tid}{wait}", flush=True)
    if failures:
        print("待处理项", "、".join(dict.fromkeys(failures)))
        return 1
    print("CPU 与文件预检通过。没有启动训练、改写原队列或使用 GPU，真实 GPU 实测仍待切换。")
    return 0
