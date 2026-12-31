"""Continue the 46c1370 GPU-0 queue with four Codex-hosted Gemini E02+ jobs.

plan/status/check never dispatch work. Only probe/run require the idle GPU lock.
The old checkout owns all existing jobs, checkpoints and output validation.

E02+ keeps Gemini's original ``WARMSTART=none`` default. The four jobs start
from their configured random initialization. Skipping the completed S2 jobs
does not silently change this training protocol into a warm-start experiment.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

OLD_SHA = "46c137077579e324c65b1db9ac1c21b4c6fab30a"
GEMINI_SOURCE = "0849dce9cf2cb8d8b7275ffd439fd059c5f1242b"
QUEUE_ID = "gemini_gpu0_next_stage_20261228_r02"
S6 = "S6_01_CAMERA_FAILURE_ASYMGATE_EMA_50EP"
PREP = "PREP_08_SAM2_OFFLINE_CONTOUR_CACHE"
FINISHED = {
    "S2_01_NATIVE_LITEPT_S_PURE_50EP",
    "S2_02_NATIVE_LITEPT_STAR_PURE_50EP",
    "S3_01_LITEPT_DITR_BASE_ADAPTER_50EP",
}
VARIANTS = ("ab1_grad_isolation", "ab2_multiview_boundary", "ab3_blind_diffusion", "full_multiview")
PLUS_DIR = Path("full_training/experiments/next_stage/e02_plus_opt")
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git_sha(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def plus_tasks(root, commit):
    folder = root / PLUS_DIR
    jobs = []
    for name in VARIANTS:
        config = folder / "configs" / f"e02p_{name}_50ep.json"
        cfg = read(config)
        if name == VARIANTS[0] and cfg["model"].get("use_pure_2d_reliability") is not False:
            raise ValueError("AB1 未关闭未训练的图像头评分，请核对 codex 版本")
        dest = "{RUN_ROOT}/" + cfg["id"]
        train = '"{PYTHON}" -u -B ' + shlex.join([str(folder / "train.py"), "--config", str(config)])
        jobs.append({
            "id": cfg["id"], "stage": cfg["stage"], "source_commit": commit,
            "cwd": str(root / "full_training"), "config": str(config), "depends_on": [],
            "preflight_checks": ["paths_file", "dino_cache"],
            "self_check_command": train + " --self-check",
            "command": train + ' --paths "{PATHS}" --out "' + dest + '" --gpu 0',
            "expected_outputs": [dest + "/completion.json"],
        })
    return jobs


def require_state(run, original):
    path = run / "queue_state.json"
    if not path.is_file():
        raise ValueError(f"缺少原队列状态，不能判断进度：{path}")
    state = read(path)
    if state.get("queue_id") != QUEUE_ID or state.get("gpu_id") != 0:
        raise ValueError(f"原队列或 GPU 不匹配：{path}")
    missing = [t["id"] for t in original["tasks"] if not state.get("tasks", {}).get(t["id"], {}).get("status")]
    if missing:
        raise ValueError(f"原队列状态不完整，缺少 {missing}")
    return state


def select_steps(task, ready):
    """Drop verified substeps; retain the original train config for the old validator."""
    commands = task["command"].split(" && ")
    outputs = task["expected_outputs"]
    if task["id"] == S6:
        task["validation_command"] = task["command"]
        by_name = {Path(p).parent.name: p for p in outputs[1:]}
        steps = [] if outputs[0] in ready else [commands[0] + " --resume"]
        for cmd in commands[1:]:
            args = shlex.split(cmd)
            if by_name[args[args.index("--condition") + 1]] not in ready:
                steps.append(cmd)
        task["command"] = " && ".join(steps)
        task["action"] = "仅补评测" if outputs[0] in ready else "续跑断点并补评测"
    elif task["id"].startswith("S6_04_"):
        task["validation_command"] = task["command"]
        task["command"] = " && ".join(cmd for cmd, out in zip(commands, outputs, strict=True) if out not in ready)
    elif task["id"].startswith("S2_05_"):
        stages = [Path(out).parent.name for out in outputs if out not in ready]
        task["command"] = "for st in " + " ".join(stages) + "; do " + task["command"].split("; do ", 1)[1]
    elif task["id"].startswith(("S2_03_", "S2_04_")):
        # VINO executes all train stages before eval, but lists outputs in pairs.
        if task["id"].startswith("S2_04_"):
            outputs = outputs[1::2] + outputs[2::2] + outputs[:1]
        task["command"] = " && ".join(cmd for cmd, out in zip(commands, outputs, strict=True) if out not in ready)
    if ready:
        task["reused_outputs"] = sorted(ready)
    if not task["command"]:
        raise ValueError(f"未找到待执行步骤：{task['id']}")


def make_plan(original, new, commit, queue=None):
    if original.get("queue_id") != QUEUE_ID:
        raise ValueError("原队列 ID 不符")
    old = {t["id"]: copy.deepcopy(t) for t in original["tasks"] if not t.get("conditional")}
    candidates = [old.pop(S6), *plus_tasks(new, commit), *old.values()]
    plan = dict(original, branch="codex", source_old_commit=OLD_SHA, gemini_source=GEMINI_SOURCE,
                source_e02_commit=commit, new_checkout=str(new), tasks=[], reused=[], issues=[],
                purpose="GPU 0 断点续跑、E02+（保持 Gemini 默认无热启动）、官方复现、SAM2 及旧队列剩余任务")
    for task in candidates:
        tid = task["id"]
        row = queue.state["tasks"].get(tid, {}) if queue else {}
        if queue and queue.outputs_ready(task):
            plan["reused"].append(tid)
            continue
        if tid in FINISHED or (row.get("status") == "completed" and tid != S6):
            if queue:
                plan["issues"].append(f"{tid} 已登记完成，产物未通过核对，禁止自动重训")
            else:
                plan["reused"].append(tid)
            continue
        if queue:
            ready = {p for p in task["expected_outputs"]
                     if queue.outputs_ready(dict(task, expected_outputs=[p]))}
            if tid == S6 and row.get("status") == "completed" and task["expected_outputs"][0] not in ready:
                plan["issues"].append("S6_01 已登记完成，训练产物未通过核对，禁止自动重训")
                continue
            for p in task["expected_outputs"]:
                out = Path(p.replace("{RUN_ROOT}", str(queue.run_root)))
                if p not in ready and out.name == "completion.json" and out.exists():
                    plan["issues"].append(f"{tid} 完成记录不完整或与配置不符：{out}")
            select_steps(task, ready)
        elif tid == S6:
            task["action"] = "按切换时的断点或评测进度决定"
        if row.get("status", "").startswith("skipped_"):
            task["action"] = "重新检查并补跑"
        task["order"] = len(plan["tasks"]) + 1
        plan["tasks"].append(task)
    return plan


def show_plan(plan, queue=None):
    print(f"旧代码 {OLD_SHA[:12]}，Gemini 来源 {GEMINI_SOURCE[:12]}，执行 E02+ 的 codex {plan['source_e02_commit']}")
    if not queue:
        print("离线预览，按 2026-12-31 已收到的记录估算，切换时重新读取服务器。")
    print("复用", "、".join(plan["reused"]) or "无")
    for task in plan["tasks"]:
        state = queue.state["tasks"].get(task["id"], {}).get("status", "新增") if queue else ""
        extra = f" 已复用 {len(task['reused_outputs'])} 个步骤" if task.get("reused_outputs") else ""
        print(f"[{task['order']:02d}] {task['id']}  {state} {task.get('action', '')}{extra}")
    for issue in plan["issues"]:
        print("待核对", issue)
    print(f"共 {len(plan['tasks'])} 个待处理队列项（含准备和评测），S7 条件消融暂缓。")


def transition(state, plan, plan_file):
    """Called only under both old dispatcher locks, after successful probes."""
    rows = state["tasks"]
    for tid in plan["reused"]:
        rows.setdefault(tid, {"attempts": 0}).update(status="completed", note="复用已核验的产物")
        rows[tid].pop("reason", None)
    for task in plan["tasks"]:
        row = rows.setdefault(task["id"], {"attempts": 0})
        if row.get("status") == "completed" and task.get("action") != "仅补评测":
            raise RuntimeError(f"状态已变化，请重新检查 {task['id']}")
        if row.get("status", "").startswith("skipped_"):
            row["previous_skip"] = {"status": row["status"], "reason": row.pop("reason", "")}
        row["status"] = "pending"
    state["queue_file"] = str(plan_file)
    return state


def active_processes(run, state):
    """Check actual Linux command lines, including orphan workers after a controller exit."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    found = []
    for entry in proc.glob("[0-9]*"):
        if entry.name == str(os.getpid()):
            continue
        try:
            args = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if not args or not Path(args[0]).name.startswith(("python", "bash")):
            continue
        if not (str(run) in " ".join(args) or entry.name == str(state.get("controller_pid"))):
            continue
        if any(Path(a).name in ("gpu0_queue.py", "gpu0_supplement.py") for a in args) and "run" in args:
            found.append(entry.name)
        elif any(Path(a).name in ("train.py", "train_litept_variants.py", "extract_sam2_cache.py",
                                   "evaluate_propagation.py", "test.py") for a in args):
            found.append(entry.name)
    return found


def gpu_probes(queue, plan, folder):
    """Use fresh directories even when testing the exact same configuration again."""
    ids = {t["id"] for t in plan["tasks"]}
    plus = [t for t in plan["tasks"] if t["id"].startswith("E02P_")]
    py = [str(queue.python_bin), "-u", "-B"]
    if plus:
        task = plus[-1]  # Full unless already completed.
        queue._require_idle_gpu()
        out = folder / task["id"]
        subprocess.run(py + [str(Path(task["config"]).parents[1] / "train.py"), "--config", task["config"],
                             "--paths", str(queue.paths_file), "--out", str(out), "--probe-batch", "12", "--gpu", "0"],
                       cwd=task["cwd"], env=queue.base_env, check=True)
        status = read(out / "status.json")
        if (status.get("status") != "probe_passed" or status.get("experiment_id") != task["id"]
                or status.get("updates", 0) < 3):
            raise RuntimeError(f"E02+ 实测未通过：{status}")
        print("E02+ 小批实测通过", status)
    if PREP in ids:
        queue._require_idle_gpu()
        out = folder / "sam2"
        subprocess.run(py + ["experiments/next_stage/sam2_contours/extract_sam2_cache.py",
                             "--paths", str(queue.paths_file), "--out", str(out), "--max-frames", "1", "--gpu", "0"],
                       cwd=queue.placeholders["FULL_TRAINING"], env=queue.base_env, check=True)
        manifest = read(out / "probe/manifest.json")
        if (manifest.get("num_frames") != 1 or manifest.get("full_split") is not False
                or manifest.get("total_extracted_regions", 0) <= 0):
            raise RuntimeError(f"SAM2 单帧实测未通过：{manifest}")
        print("SAM2 单帧实测通过，区域数", manifest["total_extracted_regions"])


def controller_class(dispatch):
    class SupplementQueue(dispatch.GPU0SequentialQueue):
        handoff = None

        def _training_configs(self, task):
            # S6 eval-only or a single remaining low-label run still needs all validation configs.
            return super()._training_configs(dict(task, command=task.get("validation_command", task["command"])))

        def _load_or_init_state(self):
            if self.handoff is None:
                return super()._load_or_init_state()
            state = require_state(self.run_root, self.original)
            dispatch.atomic_write_json(self.handoff / "previous_state.json", state)
            dispatch.atomic_write_json(self.queue_file, self.queue)
            return transition(state, self.queue, self.queue_file)

        @contextlib.contextmanager
        def gpu_guard(self):
            # run_all takes this project lock first and the old run's file lock before writing.
            with super().gpu_guard():
                self.state = require_state(self.run_root, self.original)
                active = active_processes(self.run_root, self.state)
                if active:
                    raise RuntimeError(f"原任务仍在运行，保持原状，PID {active[:4]}")
                subprocess.run([str(self.python_bin), "-u", "-B", str(Path(__file__).resolve()), "check",
                                "--project", str(self.paths_file.parents[1]), "--old", self.original["old_checkout"],
                                "--run-root", str(self.run_root)],
                               env=dict(self.base_env, CUDA_VISIBLE_DEVICES=""), check=True)
                self.queue = make_plan(self.original, ROOT, git_sha(ROOT), self)
                if self.queue["issues"]:
                    raise RuntimeError(self.queue["issues"])
                if self.queue["tasks"]:
                    folder = Path(tempfile.mkdtemp(dir=self.run_root, prefix="supplement_check_"))
                    print("本次实测目录", folder)
                    gpu_probes(self, self.queue, folder)
                    self._require_idle_gpu()
                    self.handoff = folder
                    self.queue_file = folder / "queue.json"
                yield

    return SupplementQueue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check", choices=("plan", "check", "status", "probe", "run"))
    parser.add_argument("--project", type=Path, default=Path("/home/jovyan/zzx/pointcloud"))
    parser.add_argument("--old", type=Path)
    parser.add_argument("--run-root", type=Path)
    args = parser.parse_args(argv)
    project = args.project.expanduser().resolve()
    old = (args.old or project / "runs/checkouts/gemini_gpu0_46c1370").expanduser().resolve()
    run = (args.run_root or project / "runs" / QUEUE_ID).expanduser().resolve()
    paths = project / "configs/paths.local.json"
    if git_sha(old) != OLD_SHA:
        raise ValueError(f"原工作树必须固定在 {OLD_SHA}：{old}")
    master = old / "configs/training/gemini_gpu0_master_queue_20261227.json"
    original = dict(read(master), old_checkout=str(old))
    commit = git_sha(ROOT)
    if args.mode == "plan" and not (run / "queue_state.json").is_file():
        show_plan(make_plan(original, ROOT, commit))
        return 0
    require_state(run, original)
    if not paths.is_file():
        raise ValueError(f"缺少资源配置：{paths}")

    gpu = args.mode in ("probe", "run")
    if gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] != "0":
        raise ValueError("GPU 0 当前不可见")
    os.environ.update(CUDA_VISIBLE_DEVICES="0" if gpu else "", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
                      PYTHONDONTWRITEBYTECODE="1")
    sys.path.insert(0, str(old / "full_training"))
    from experiments.next_stage import gpu0_queue as dispatch

    if dispatch.REPO_ROOT != old:
        raise ValueError("调度器未从指定的原工作树加载")
    queue = controller_class(dispatch)(master, run_root=run, paths_file=paths, python_bin=Path(sys.executable))
    queue.original = original
    plan = make_plan(original, ROOT, commit, queue)
    show_plan(plan, queue)
    if args.mode in ("plan", "status"):
        return int(bool(plan["issues"]))
    if args.mode == "check":
        from gpu0_preflight import cpu_checks

        queue.base_env["CUDA_VISIBLE_DEVICES"] = ""
        print("与原目录匹配的进程 PID（最多列 4 个）", active_processes(run, queue.state)[:4] or "未检测到")
        matched = active_processes(run, queue.state)
        return cpu_checks(queue, plan, live_s6=bool(matched))
    if plan["issues"] or not plan["tasks"]:
        return int(bool(plan["issues"]))
    if args.mode == "probe":
        with queue.gpu_guard():
            print("实测结束，尚未启动正式队列。")
        return 0
    return queue.run_all()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"未通过：{exc}")
