"""Prepare and run the post-LitePT GPU-0 continuation queue.

The active 46c1370 queue is left untouched while this command is used in
``plan``, ``check`` or ``status`` mode. The queue is only written and started
by the explicit ``run`` mode, after the user has stopped the old controller.

Two checkouts are intentional. The old 46c1370 checkout owns the interrupted
S6_01 checkpoint and all previously registered SAM2 jobs. E02+ runs from the
latest Gemini E02+ commit, with the completed LitePT-S* checkpoint passed as a
warm start. Both paths are recorded in the generated queue JSON.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple


OLD_SHA = "46c137077579e324c65b1db9ac1c21b4c6fab30a"
NEW_BASE_SHA = "0849dce9cf2cb8d8b7275ffd439fd059c5f1242b"
QUEUE_ID = "gemini_gpu0_next_stage_20261228_r02"
S2_IDS = {"S2_01_NATIVE_LITEPT_S_PURE_50EP", "S2_02_NATIVE_LITEPT_STAR_PURE_50EP"}
S6 = "S6_01_CAMERA_FAILURE_ASYMGATE_EMA_50EP"
S6_DIR = "E6_1_camera_failure_50ep"
SAM_IDS = {
    "PREP_08_SAM2_OFFLINE_CONTOUR_CACHE",
    "S3_02_LITEPT_REGION_SAM2_FULL_50EP",
    "S3_03_MULTI_SCALE_PROPAGATION_AUDIT",
    "S4_01_LITEPT_SAM2_VINO_POINT_TEACHER_50EP",
    "S4_02_WARMSTART_S3_FROM_S4_BACKBONE_50EP",
    "S5_01_RAW_DETAIL_COMP_BLIND_PROP_50EP",
    "S5_02_HIRES_504_SPARSE_UP_IPFP_50EP",
}
VARIANTS = (
    "ab1_grad_isolation",
    "ab2_multiview_boundary",
    "ab3_blind_diffusion",
    "full_multiview",
)


def read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def git_sha(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def git_has_commit(root: Path, commit: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", commit, "HEAD"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def shell_quote(path: Path | str) -> str:
    return shlex.quote(str(path))


def checkpoint_experiment_id(path: Path) -> Optional[str]:
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"无法读取热启动权重 {path}: {type(exc).__name__}: {exc}")
        return None
    return str(payload.get("experiment_id")) if isinstance(payload, dict) else None


def verify_warmstart(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, f"缺少 LitePT-S* 热启动权重：{path}"
    if not path.stat().st_size:
        return False, f"LitePT-S* 热启动权重为空：{path}"
    exp_id = checkpoint_experiment_id(path)
    if exp_id not in {"S2_litept_star_pure_50ep", "S2_litept_s_pure_50ep"}:
        return False, f"热启动权重 experiment_id={exp_id!r}，不是已登记的 S2 LitePT 权重"
    return True, f"热启动权重通过：{exp_id} ({path.stat().st_size / 1024**2:.1f} MiB)"


def plus_tasks(new_root: Path, new_commit: str, warmstart: Path) -> List[Dict[str, Any]]:
    new_full = new_root / "full_training"
    plus = new_full / "experiments/next_stage/e02_plus_opt"
    jobs: List[Dict[str, Any]] = []
    for index, name in enumerate(VARIANTS, start=1):
        config = plus / "configs" / f"e02p_{name}_50ep.json"
        cfg = read(config)
        dest = "{RUN_ROOT}/" + cfg["id"]
        train = (
            '"{PYTHON}" -u -B '
            f"{shell_quote(plus / 'train.py')} --config {shell_quote(config)}"
        )
        jobs.append(
            {
                "id": cfg["id"],
                "stage": cfg["stage"],
                "order": index + 1,
                "source_commit": new_commit,
                "cwd": str(new_full),
                "config": str(config),
                "depends_on": [],
                "preflight_checks": ["paths_file", "dino_cache", "e02p_warmstart"],
                "warmstart": str(warmstart),
                "self_check_command": train + " --self-check",
                "command": (
                    train
                    + ' --paths "{PATHS}"'
                    + f" --out {shell_quote(dest)}"
                    + f" --weight {shell_quote(warmstart)} --gpu 0"
                ),
                "expected_outputs": [dest + "/completion.json"],
            }
        )
    return jobs


def supplement(
    original: Dict[str, Any], *, new_root: Path, new_commit: str, warmstart: Path
) -> Dict[str, Any]:
    if original.get("queue_id") != QUEUE_ID:
        raise ValueError("不是 2026-12-28 Gemini GPU-0 队列")

    old_tasks = [
        copy.deepcopy(t)
        for t in original["tasks"]
        if t["id"] not in S2_IDS and not t.get("conditional")
    ]
    s6 = next((t for t in old_tasks if t["id"] == S6), None)
    if s6 is None:
        raise ValueError("原队列缺少 S6_01，无法保证断点续训")
    old_tail = [t for t in old_tasks if t["id"] != S6]

    # Resume the active experiment first, then run the four E02+ controls in
    # incremental order, then continue every other non-conditional old task.
    tasks = [copy.deepcopy(s6), *plus_tasks(new_root, new_commit, warmstart), *old_tail]
    for order, task in enumerate(tasks, start=1):
        task["order"] = order

    return {
        **original,
        "purpose": (
            "跳过已完成的 S2_01/S2_02；先恢复 S6_01，再运行 E02+ 四组，"
            "随后补跑旧队列中未完成的任务与 SAM2 依赖任务"
        ),
        "source_old_commit": OLD_SHA,
        "source_e02_commit": new_commit,
        "old_checkout": str(original.get("old_checkout", "")),
        "new_checkout": str(new_root),
        "warmstart": str(warmstart),
        "tasks": tasks,
    }


def reopen_sam(state: Dict[str, Any]) -> None:
    for task_id, row in state.get("tasks", {}).items():
        if task_id in SAM_IDS and row.get("status") in (
            "skipped_preflight",
            "skipped_dependency",
        ):
            row["previous_skip"] = {
                "status": row["status"],
                "reason": row.pop("reason", ""),
            }
            row["status"] = "pending"


def inspect_resume(run: Path, old_root: Path) -> None:
    import torch

    folder = run / S6_DIR
    completion = folder / "completion.json"
    if completion.is_file():
        print("S6_01 已有完成回执，正式队列将复用它，不会重复训练。")
        return
    resume = folder / "model/model_resume.pth"
    best = folder / "model/model_best.pth"
    cfg_path = (
        old_root
        / "full_training/experiments/next_stage/stage5_6_expansions/configs"
        / "e6_1_camera_failure_selfdistill_50ep.json"
    )
    if not resume.is_file():
        raise FileNotFoundError(f"S6_01 缺少断点：{resume}")
    if not best.is_file() or not best.stat().st_size:
        raise FileNotFoundError(f"S6_01 缺少有效最佳权重：{best}")
    saved = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
    previous = read(folder / "run_config.json")
    cfg = read(cfg_path)
    if (
        saved.get("experiment_id") != cfg["id"]
        or saved.get("config") != cfg
        or previous.get("config") != cfg
        or saved.get("train_scenes") != previous.get("scenes")
        or not saved.get("state_dict")
        or not saved.get("optimizer")
        or not saved.get("scheduler")
        or not saved.get("ema", {}).get("teacher")
        or int(saved.get("epoch", 0)) < 1
    ):
        raise ValueError("S6_01 的配置、场景或训练状态与断点不匹配")
    print(
        f"S6_01 断点可读：已保存第 {saved['epoch']} 轮，"
        f"最佳第 {saved.get('best_epoch', '?')} 轮。"
    )


def check_sam(paths: Dict[str, Any]) -> None:
    import torch

    from experiments.next_stage.runtime.gpu_env import verify_sam2_assets
    from experiments.next_stage.sam2_contours.extract_sam2_cache import build_sam2_predictor

    cache = Path(paths["sam2_mask_cache"])
    try:
        verify_sam2_assets(paths, require_ready_cache=True)
    except (RuntimeError, OSError, ValueError) as exc:
        total = sum(1 for _ in (cache / "train").glob("*.npz"))
        print(f"SAM2 缓存尚未完整：已有 {total}/28130 个训练帧；{exc}")
    else:
        print(f"SAM2 缓存已就绪：{cache}（28130 帧）")
        return

    info = verify_sam2_assets(paths, require_ready_cache=False)
    predictor = build_sam2_predictor(info, torch.device("cpu"))
    print(f"SAM2 权重和配置可在 CPU 加载：{type(predictor).__name__}")


def _task_has_complete_output(queue: Any, task: Dict[str, Any]) -> bool:
    try:
        return bool(queue.outputs_ready(task))
    except Exception:
        return False


def _check_e02_preflight(queue: Any, task: Dict[str, Any], warmstart: Path) -> Tuple[bool, str]:
    checks = [x for x in task.get("preflight_checks", []) if x != "e02p_warmstart"]
    base = copy.deepcopy(task)
    base["preflight_checks"] = checks
    ok, reason = queue.check_task_preflight(base)
    if not ok:
        return False, reason
    return verify_warmstart(warmstart)


def report_existing(run: Path, state: Dict[str, Any]) -> None:
    print("原队列状态摘要：")
    for task_id in sorted(state.get("tasks", {})):
        if task_id in S2_IDS or task_id == S6:
            row = state["tasks"][task_id]
            print(f"  {task_id}: {row.get('status', 'unknown')}")
    for name in ("S2_litept_s_pure_50ep", "S2_litept_star_pure_50ep"):
        completion = run / name / "completion.json"
        print(f"  {name}/completion.json: {'存在' if completion.is_file() else '缺失'}")


def cpu_checks(
    queue: Any,
    plan: Dict[str, Any],
    run: Path,
    old_root: Path,
    new_root: Path,
    warmstart: Path,
) -> int:
    state = queue.state
    report_existing(run, state)
    active = [k for k, v in state.get("tasks", {}).items() if v.get("status") == "running"]
    print("当前记录中的运行任务：", active or "无")

    failures: List[str] = []
    # Do not race an active S6 checkpoint. It will be checked again at the
    # handoff immediately before the explicit run mode.
    if state.get("tasks", {}).get(S6, {}).get("status") == "running":
        print("S6_01 当前仍标记为 running，暂不读取其断点；停止旧控制器后再检查。")
    else:
        try:
            inspect_resume(run, old_root)
        except Exception as exc:
            print(f"S6_01 断点检查未通过：{type(exc).__name__}: {exc}")
            failures.append(S6)

    plus = [t for t in plan["tasks"] if t["id"].startswith("E02P_")]
    for task in plus:
        ok, reason = _check_e02_preflight(queue, task, warmstart)
        print(f"{task['id']}: {reason}")
        if not ok:
            failures.append(task["id"])
        if ok:
            config = task["config"]
            result = subprocess.run(
                [
                    str(queue.python_bin),
                    "-B",
                    str(new_root / "full_training/experiments/next_stage/e02_plus_opt/train.py"),
                    "--config",
                    config,
                    "--self-check",
                ],
                cwd=new_root / "full_training",
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            print(result.stdout.rstrip())
            if result.returncode:
                failures.append(task["id"])

    print("旧队列任务的资源预检：")
    for task in plan["tasks"]:
        task_id = task["id"]
        if task_id.startswith("E02P_") or task_id == S6:
            continue
        if _task_has_complete_output(queue, task):
            print(f"{task_id}: 已有完整产物，正式队列会复用")
            continue
        # SAM2 dependents intentionally wait for PREP_08 to create the cache.
        if task_id in SAM_IDS and task_id != "PREP_08_SAM2_OFFLINE_CONTOUR_CACHE":
            print(f"{task_id}: 等待 PREP_08 生成 SAM2 缓存")
            continue
        ok, reason = queue.check_task_preflight(task)
        print(f"{task_id}: {reason}")
        if not ok and task_id != "PREP_08_SAM2_OFFLINE_CONTOUR_CACHE":
            failures.append(task_id)

    try:
        check_sam(queue.paths)
    except Exception as exc:
        print(f"SAM2 权重/配置检查未通过：{type(exc).__name__}: {exc}")
        failures.append("SAM2_ASSETS")

    if Path("/dev/shm").is_dir():
        print(f"/dev/shm 可用 {shutil.disk_usage('/dev/shm').free / 1024**3:.1f} GiB")
    if failures:
        print("检查发现待处理项：", ", ".join(dict.fromkeys(failures)))
        return 1
    print("CPU/文件资源检查通过。未停止旧控制器，未启动新训练，未占用 GPU。")
    return 0


def gpu_probes(queue: Any, new_root: Path, warmstart: Path) -> int:
    from experiments.next_stage.runtime.gpu_env import verify_sam2_assets

    with queue.gpu_guard():
        root = Path(tempfile.mkdtemp(prefix="probe_e02p_sam2_", dir=queue.run_root))
        print("独立探针目录", root)
        py = [str(queue.python_bin), "-u", "-B"]
        cfg = new_root / "full_training/experiments/next_stage/e02_plus_opt/configs/e02p_full_multiview_50ep.json"
        out = root / "full"
        subprocess.run(
            py
            + [
                str(new_root / "full_training/experiments/next_stage/e02_plus_opt/train.py"),
                "--config",
                str(cfg),
                "--paths",
                str(queue.paths_file),
                "--out",
                str(out),
                "--weight",
                str(warmstart),
                "--probe-batch",
                "12",
                "--gpu",
                "0",
            ],
            cwd=new_root / "full_training",
            env=queue.base_env,
            check=True,
        )
        print(read(out / "status.json"))
        try:
            verify_sam2_assets(queue.paths, require_ready_cache=True)
        except (RuntimeError, OSError, ValueError):
            queue._require_idle_gpu()
            old_full = Path(queue.placeholders["FULL_TRAINING"])
            subprocess.run(
                py
                + [
                    "experiments/next_stage/sam2_contours/extract_sam2_cache.py",
                    "--paths",
                    str(queue.paths_file),
                    "--out",
                    str(root / "sam2"),
                    "--max-frames",
                    "1",
                    "--gpu",
                    "0",
                ],
                cwd=old_full,
                env=queue.base_env,
                check=True,
            )
            manifest = read(root / "sam2/probe/manifest.json")
            print("SAM2 单帧提取完成，区域数", manifest["total_extracted_regions"])
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check", choices=("plan", "check", "status", "probe", "run"))
    parser.add_argument("--project", type=Path, default=Path("/home/jovyan/zzx/pointcloud"))
    parser.add_argument("--old", type=Path, help="原 46c1370 GPU-0 工作树")
    parser.add_argument("--new", type=Path, help="Gemini E02+ 工作树（0849dce）")
    parser.add_argument("--run-root", type=Path, help="原 GPU-0 队列运行目录")
    parser.add_argument("--warmstart", type=Path, help="LitePT-S* model_best.pth")
    args = parser.parse_args(argv)

    project = args.project.expanduser().resolve()
    old = (args.old or project / "runs/checkouts/gemini_gpu0_46c1370").expanduser().resolve()
    new = (args.new or Path(__file__).resolve().parents[1]).expanduser().resolve()
    run = (args.run_root or project / "runs" / QUEUE_ID).expanduser().resolve()
    paths = project / "configs/paths.local.json"
    warmstart = (
        args.warmstart
        or project / "runs/gemini_gpu0_next_stage_20261228_r02/S2_litept_star_pure_50ep/model/model_best.pth"
    ).expanduser().resolve()

    old_actual = git_sha(old)
    new_actual = git_sha(new)
    if old_actual != OLD_SHA:
        raise SystemExit(f"旧工作树必须固定在 {OLD_SHA}，实际为 {old_actual}")
    if not git_has_commit(new, NEW_BASE_SHA):
        raise SystemExit(f"E02+ 工作树必须包含 Gemini 基线 {NEW_BASE_SHA}，实际为 {new_actual}")
    ab1_cfg = new / "full_training/experiments/next_stage/e02_plus_opt/configs/e02p_ab1_grad_isolation_50ep.json"
    try:
        if read(ab1_cfg)["model"].get("use_pure_2d_reliability", True):
            raise SystemExit("E02+ 工作树仍会使用 AB1 的随机纯图像可靠性评分，请先应用 AB1 修正")
    except FileNotFoundError:
        raise SystemExit(f"E02+ 工作树缺少 AB1 配置：{ab1_cfg}")

    master = old / "configs/training/gemini_gpu0_master_queue_20261227.json"
    if not master.is_file():
        raise SystemExit(f"找不到原始队列：{master}")
    original = read(master)
    original["old_checkout"] = str(old)
    plan = supplement(original, new_root=new, new_commit=new_actual, warmstart=warmstart)

    if args.mode == "plan":
        for task in plan["tasks"]:
            print(f"[{task['order']:02d}] {task['id']}")
        print(f"跳过已完成的 S2：{', '.join(sorted(S2_IDS))}")
        print(f"E02+ 源码：{new} @ {new_actual}（包含 {NEW_BASE_SHA}）")
        print(f"旧队列源码：{old} @ {OLD_SHA}")
        return 0

    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    if args.mode in ("check", "status"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    sys.path.insert(0, str(old / "full_training"))
    from experiments.next_stage.gpu0_queue import GPU0SequentialQueue, atomic_write_json

    queue = GPU0SequentialQueue(master, run_root=run, paths_file=paths)
    if args.mode == "status":
        queue.queue = plan
        queue.print_summary()
        return 0
    if args.mode == "check":
        return cpu_checks(queue, plan, run, old, new, warmstart)
    if args.mode == "probe":
        return gpu_probes(queue, new, warmstart)

    if not (run / "queue_state.json").is_file():
        raise SystemExit(f"未找到原队列状态：{run / 'queue_state.json'}")
    # Only explicit run mode writes a queue file or changes the old state.
    with queue.gpu_guard():
        inspect_resume(run, old)
        plan_file = run / "queue_e02p_sam2_resume.json"
        atomic_write_json(plan_file, plan)

    class SupplementQueue(GPU0SequentialQueue):
        def check_task_preflight(self, task: Dict[str, Any]):
            checks = [x for x in task.get("preflight_checks", []) if x != "e02p_warmstart"]
            base = dict(task, preflight_checks=checks)
            ok, reason = super().check_task_preflight(base)
            if not ok:
                return ok, reason
            if "e02p_warmstart" in task.get("preflight_checks", []):
                return verify_warmstart(warmstart)
            return True, "passed"

        def _load_or_init_state(self):
            state = super()._load_or_init_state()
            reopen_sam(state)
            state["queue_file"] = str(self.queue_file)
            return state

    controller = SupplementQueue(plan_file, run_root=run, paths_file=paths)
    rc = controller.run_all()
    # Historical skipped records in the original state do not invalidate the
    # new plan. Only statuses of tasks in the generated plan matter here.
    if rc and all(
        controller.state["tasks"][task["id"]]["status"] in ("completed", "skipped_conditional")
        for task in plan["tasks"]
    ):
        return 0
    return rc


if __name__ == "__main__":
    sys.exit(main())
