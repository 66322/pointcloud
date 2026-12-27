"""GPU-0 Sequential Fault-Tolerant Master Experiment Queue Dispatcher.

Designed specifically for the user's execution requirements:
1. **Strict Single-GPU (`GPU 0`) Resource Isolation**:
   - Enforces `CUDA_VISIBLE_DEVICES=0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `GPUS=1`,
     `HF_HUB_OFFLINE=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Prepends the active Python environment's `bin/` directory to `PATH` and launches every task
     with `bash --noprofile --norc -c` (on Linux) so `.bashrc` never reverts to base Python 3.7.
   - Propagates `paths.local.json` entries (`hf_cache`, `data_root`, `litept_repo`, `vino_repo`,
     `utonia_repo`, `sam2_checkpoint`, `sam2_mask_cache`, etc.) into child environment variables.
2. **Sequential Skip-on-Failure Dispatch**:
   - Runs tasks strictly one after another on GPU 0.
   - Before each task, runs fast CPU/filesystem preflight checks (`paths_file`, `dino_cache`,
     `sam2_checkpoint`, `sam2_cache`, `sweeps_dir`, `external_repo`, `e02_resume`).
   - If preflight fails OR the training/evaluation command exits non-zero (or misses expected
     outputs), records the exact reason & log path (`skipped_preflight` or `skipped_failed`),
     skips ONLY tasks that explicitly depend on that task's output file (`skipped_dependency`),
     and **immediately launches the next runnable experiment**!
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve()
NEXT_STAGE_DIR = HERE.parent
FULL_TRAINING_DIR = HERE.parents[2]
REPO_ROOT = FULL_TRAINING_DIR.parent
DEFAULT_QUEUE_FILE = REPO_ROOT / "configs" / "training" / "gemini_gpu0_master_queue_20261227.json"

if str(FULL_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(FULL_TRAINING_DIR))

from experiments.next_stage.runtime.gpu_env import (  # noqa: E402
    load_local_paths,
    verify_dino_offline_cache,
    verify_sam2_assets,
)

TERMINAL_STATES = {
    "completed",
    "skipped_preflight",
    "skipped_failed",
    "skipped_dependency",
    "skipped_conditional",
}
FAILURE_STATES = {"skipped_preflight", "skipped_failed", "skipped_dependency"}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def expand_placeholders(template: str, mapping: Dict[str, Any]) -> str:
    out = str(template)
    for k, v in mapping.items():
        out = out.replace("{" + k + "}", str(v))
    return out


@contextlib.contextmanager
def file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stream = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass
        except BlockingIOError as err:
            raise RuntimeError(f"已有另一个 GPU-0 队列实例正在运行：{lock_path}") from err
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_UN)
        except Exception:
            pass
        stream.close()


class GPU0SequentialQueue:
    """Sequential fault-tolerant experiment dispatcher pinned to physical GPU 0."""

    def __init__(
        self,
        queue_file: Path,
        *,
        run_root: Optional[Path] = None,
        paths_file: Optional[Path] = None,
        gpu_id: int = 0,
        python_bin: Optional[Path] = None,
        enable_conditional: bool = False,
        retry_skipped: bool = False,
    ):
        self.queue_file = Path(queue_file).expanduser().resolve()
        if not self.queue_file.is_file():
            raise FileNotFoundError(f"找不到队列文件：{self.queue_file}")
        self.queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
        if not isinstance(self.queue, dict) or not isinstance(self.queue.get("tasks"), list):
            raise ValueError(f"队列 JSON 格式非法：{self.queue_file}")

        default_root = self.queue.get("server_run_root", "runs/gemini_gpu0_next_stage_20261227")
        raw_root = Path(run_root) if run_root else Path(default_root)
        self.run_root = raw_root.expanduser().resolve() if raw_root.is_absolute() else (REPO_ROOT / raw_root).resolve()

        self.paths_file = Path(paths_file).expanduser().resolve() if paths_file else None
        self.paths: Dict[str, Any] = load_local_paths(self.paths_file) if (self.paths_file and self.paths_file.is_file()) else {}
        self.gpu_id = int(gpu_id)
        self.python_bin = Path(python_bin or os.environ.get("QUEUE_PYTHON") or sys.executable).expanduser().resolve()
        self.enable_conditional = bool(enable_conditional)
        self.retry_skipped = bool(retry_skipped)

        self.log_dir = self.run_root / "queue_logs"
        self.state_file = self.run_root / "queue_state.json"

        sam2_cache = self.paths.get("sam2_mask_cache") or str(self.run_root / "sam2_offline_cache")
        if self.paths_file and self.paths_file.is_file() and "sam2_mask_cache" not in self.paths:
            self.paths["sam2_mask_cache"] = sam2_cache

        self.placeholders: Dict[str, Any] = {
            "PYTHON": str(self.python_bin),
            "PATHS": str(self.paths_file or ""),
            "GPU": str(self.gpu_id),
            "RUN_ROOT": str(self.run_root),
            "REPO_ROOT": str(REPO_ROOT),
            "FULL_TRAINING": str(FULL_TRAINING_DIR),
            "SAM2_CACHE": str(sam2_cache),
            "E02_RUN_DIR": str(self.paths.get("e02_run_dir", "")),
        }

        self.base_env = self._build_child_env()
        self.state = self._load_or_init_state()

    def _build_child_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self.gpu_id),
            "GPUS": "1",
            "QUEUE_GPU": str(self.gpu_id),
            "QUEUE_ROOT": str(self.run_root),
            "PYTHON": str(self.python_bin),
            "QUEUE_PYTHON": str(self.python_bin),
            "HF_HUB_OFFLINE": "1",
            "NO_ALBUMENTATIONS_UPDATE": "1",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        })
        env["PATH"] = os.pathsep.join([str(self.python_bin.parent), env.get("PATH", "")])
        if self.paths_file:
            env["PATHS"] = str(self.paths_file)

        key_to_env = {
            "data_root": "NUSCENES_DATA",
            "litept_repo": "LITEPT_REPO",
            "author_weight": "AUTHOR_WEIGHT",
            "litept_author_weight": "AUTHOR_WEIGHT",
            "vino_repo": "VINO_REPO",
            "vino_weights": "WEIGHTS_DIR",
            "utonia_repo": "POINTCEPT_ROOT",
            "utonia_weight": "UTONIA_WEIGHT",
            "sam2_mask_cache": "SAM2_MASK_CACHE",
        }
        for pkey, evar in key_to_env.items():
            val = self.paths.get(pkey)
            if val and not env.get(evar):
                env[evar] = str(val)

        if self.paths.get("hf_cache"):
            hf = Path(str(self.paths["hf_cache"])).expanduser()
            env["HF_HOME"] = str(hf)
            env["HF_HUB_CACHE"] = str(hf / "hub" if (hf / "hub").is_dir() else hf)
        return env

    def _load_or_init_state(self) -> Dict[str, Any]:
        if self.state_file.is_file():
            existing = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("queue_id") == self.queue.get("queue_id"):
                existing.setdefault("tasks", {})
                for t in self.queue["tasks"]:
                    tid = t["id"]
                    existing["tasks"].setdefault(tid, {"status": "pending", "attempts": 0})
                    if self.retry_skipped and existing["tasks"][tid]["status"] in FAILURE_STATES:
                        existing["tasks"][tid]["status"] = "pending"
                        existing["tasks"][tid].pop("reason", None)
                return existing

        return {
            "schema": "gemini_gpu0_queue_state_v1",
            "queue_id": self.queue.get("queue_id"),
            "queue_file": str(self.queue_file),
            "gpu_id": self.gpu_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "tasks": {
                t["id"]: {"status": "pending", "attempts": 0}
                for t in self.queue["tasks"]
            },
        }

    def save_state(self) -> None:
        self.state["updated_at"] = utc_now()
        self.state["controller_pid"] = os.getpid()
        atomic_write_json(self.state_file, self.state)

    def set_task_status(self, task_id: str, status: str, **extra: Any) -> None:
        rec = self.state["tasks"][task_id]
        rec["status"] = status
        rec.update(extra)
        self.save_state()
        msg_reason = f" ({extra['reason']})" if extra.get("reason") else ""
        print(f"[GPU0-Queue] {task_id} -> {status}{msg_reason}", flush=True)

    def check_task_preflight(self, task: Dict[str, Any]) -> Tuple[bool, str]:
        """Run fast CPU/filesystem preflight checks before allocating GPU 0."""
        checks = [str(c) for c in task.get("preflight_checks", [])]
        for chk in checks:
            if chk == "paths_file":
                if not self.paths_file or not self.paths_file.is_file():
                    return False, f"缺少 paths.local.json：{self.paths_file}"
                if not self.paths.get("data_root") or not Path(self.paths["data_root"]).is_dir():
                    return False, f"data_root 不存在：{self.paths.get('data_root')}"
            elif chk == "dino_cache":
                hf = self.paths.get("hf_cache")
                wt = self.paths.get("weight")
                if hf:
                    try:
                        verify_dino_offline_cache(hf)
                    except Exception as err:
                        return False, str(err)
                elif not (wt and Path(wt).is_file()):
                    return False, "缺少离线 DINOv2 缓存 (hf_cache) 与兼容权重 (weight)"
            elif chk == "sam2_checkpoint":
                # If SAM2 cache is already extracted and valid, no need to re-extract!
                try:
                    verify_sam2_assets(self.paths, require_ready_cache=True)
                    return True, "SAM2 离线缓存已就绪"
                except Exception:
                    pass
                try:
                    verify_sam2_assets(self.paths, require_ready_cache=False)
                except Exception as err:
                    return False, str(err)
            elif chk == "sam2_cache":
                try:
                    verify_sam2_assets(self.paths, require_ready_cache=True)
                except Exception as err:
                    return False, str(err)
            elif chk == "sweeps_dir":
                dr = Path(self.paths.get("data_root", ""))
                sw = dr / "raw" / "sweeps" / "LIDAR_TOP"
                if not sw.is_dir():
                    return False, f"缺少 10-Sweep 历史点云目录：{sw}"
            elif chk == "e02_resume":
                e02 = self.paths.get("e02_run_dir")
                if not e02 or not Path(e02).is_dir():
                    return False, "paths.local.json 未配置 e02_run_dir 或目录不存在（自动跳过 E02 续训）"
                if (Path(e02) / "completion.json").is_file():
                    return True, "E02 已存在 completion.json"
                if not (Path(e02) / "model" / "model_resume.pth").is_file():
                    return False, f"E02 缺少断点文件 model_resume.pth：{e02}"
            elif chk.startswith("path_key:"):
                pkey = chk.split(":", 1)[1]
                val = self.paths.get(pkey)
                if not val or not Path(val).exists():
                    return False, f"paths.local.json 缺少或路径不存在：{pkey}={val}"
        return True, "passed"

    def _execute_shell(self, task: Dict[str, Any], cmd: str, log_suffix: str) -> int:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{task['id']}.{log_suffix}.log"
        cwd_raw = task.get("cwd", "{FULL_TRAINING}")
        cwd = Path(expand_placeholders(cwd_raw, self.placeholders)).resolve()

        task_env = dict(self.base_env)
        for ek, ev in (task.get("env") or {}).items():
            task_env[str(ek)] = expand_placeholders(str(ev), self.placeholders)

        rec = self.state["tasks"][task["id"]]
        rec[f"{log_suffix}_log"] = str(log_path)
        rec[f"{log_suffix}_started_at"] = utc_now()
        self.save_state()

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n[{utc_now()}] CWD={cwd}\n$ {cmd}\n")
            lf.flush()
            if os.name == "nt":
                proc = subprocess.run(cmd, shell=True, cwd=cwd, env=task_env, stdout=lf, stderr=subprocess.STDOUT)
            else:
                proc = subprocess.run(
                    ["bash", "--noprofile", "--norc", "-c", cmd],
                    cwd=cwd,
                    env=task_env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )

        rec[f"{log_suffix}_exit_code"] = int(proc.returncode)
        rec[f"{log_suffix}_ended_at"] = utc_now()
        self.save_state()
        return int(proc.returncode)

    def run_all(self, *, self_check_only: bool = False) -> int:
        self.run_root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.run_root / "gpu0_queue.lock"):
            self.save_state()
            for task in self.queue["tasks"]:
                tid = task["id"]
                rec = self.state["tasks"][tid]

                if not self_check_only and rec.get("status") == "completed":
                    print(f"[GPU0-Queue] {tid}: 已完成，跳过", flush=True)
                    continue

                if task.get("conditional") and not self.enable_conditional and not self_check_only:
                    self.set_task_status(tid, "skipped_conditional", reason="条件消融阶段默认暂缓（加 --enable-conditional 启用）")
                    continue

                # Check strict artifact dependencies ONLY
                deps = [str(d) for d in task.get("depends_on", [])]
                failed_deps = [
                    d for d in deps
                    if self.state["tasks"].get(d, {}).get("status") in FAILURE_STATES
                ]
                if failed_deps and not self_check_only:
                    self.set_task_status(
                        tid,
                        "skipped_dependency",
                        reason=f"前置产物任务未完成被跳过：{failed_deps}，继续下一独立任务",
                    )
                    continue

                if self_check_only:
                    sc_cmd = task.get("self_check_command")
                    if not sc_cmd:
                        print(f"[GPU0-Queue][self-check] {tid}: 无 Python self-check（外部官方脚本入口）", flush=True)
                        continue
                    expanded_sc = expand_placeholders(sc_cmd, self.placeholders)
                    code = self._execute_shell(task, expanded_sc, "selfcheck")
                    if code != 0:
                        raise RuntimeError(f"任务 {tid} --self-check 失败（退出码 {code}），详见 {self.log_dir / (tid + '.selfcheck.log')}")
                    print(f"[GPU0-Queue][self-check] {tid}: PASSED", flush=True)
                    continue

                # 1. Fast CPU/Asset Preflight
                ok, reason = self.check_task_preflight(task)
                if not ok:
                    self.set_task_status(tid, "skipped_preflight", reason=reason)
                    continue

                # Optional script-level preflight command
                if task.get("preflight_command"):
                    pf_cmd = expand_placeholders(task["preflight_command"], self.placeholders)
                    pf_code = self._execute_shell(task, pf_cmd, "preflight")
                    if pf_code != 0:
                        self.set_task_status(tid, "skipped_preflight", reason=f"preflight_command 退出码 {pf_code}")
                        continue

                # Check if expected outputs ALREADY exist on disk (idempotent resume!)
                exp_files = [
                    Path(expand_placeholders(p, self.placeholders))
                    for p in task.get("expected_outputs", [])
                ]
                if exp_files and all(p.is_file() for p in exp_files):
                    self.set_task_status(tid, "completed", note="expected_outputs 已存在，直接复用")
                    continue

                # 2. Launch Sequential GPU 0 Execution
                cmd_tpl = task.get("command")
                if not cmd_tpl:
                    self.set_task_status(tid, "skipped_preflight", reason="未配置可执行命令")
                    continue
                cmd = expand_placeholders(cmd_tpl, self.placeholders)
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                self.set_task_status(tid, "running", command=cmd, started_at=utc_now())

                exit_code = self._execute_shell(task, cmd, "run")
                missing = [str(p) for p in exp_files if not p.is_file()]
                if exit_code == 0 and not missing:
                    self.set_task_status(tid, "completed", ended_at=utc_now())
                else:
                    fail_msg = f"退出码 {exit_code}"
                    if missing:
                        fail_msg += f"；缺少产物 {missing}"
                    # Fault-tolerant rule: record failure & immediately move to the next experiment!
                    self.set_task_status(tid, "skipped_failed", ended_at=utc_now(), reason=fail_msg)

        self.print_summary()
        return 0

    def print_summary(self) -> None:
        print(f"\n=== GPU-0 队列状态汇总 ({self.queue.get('queue_id')}) ===", flush=True)
        print(f"状态文件: {self.state_file}", flush=True)
        for t in self.queue["tasks"]:
            tid = t["id"]
            rec = self.state["tasks"].get(tid, {})
            st = rec.get("status", "pending")
            rs = rec.get("reason", "")
            print(f"  [{t.get('order', 0):02d}] {tid:<44} {st:<20} {rs}", flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "status", "plan", "self-check"))
    parser.add_argument("--queue-file", type=Path, default=DEFAULT_QUEUE_FILE)
    parser.add_argument("--run-root", type=Path, help="队列运行与日志根目录")
    parser.add_argument("--paths", type=Path, help="服务器 configs/paths.local.json 路径")
    parser.add_argument("--gpu", type=int, default=0, help="固定使用物理 GPU 0")
    parser.add_argument("--python", type=Path, help="指定项目 Conda 环境 Python 绝对路径")
    parser.add_argument("--enable-conditional", action="store_true", help="启用第七阶段条件消融与第二种子任务")
    parser.add_argument("--retry-skipped", action="store_true", help="重新尝试此前被跳过的失败/预检任务")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    dispatcher = GPU0SequentialQueue(
        args.queue_file,
        run_root=args.run_root,
        paths_file=args.paths,
        gpu_id=args.gpu,
        python_bin=args.python,
        enable_conditional=args.enable_conditional,
        retry_skipped=args.retry_skipped,
    )
    if args.mode == "status":
        dispatcher.print_summary()
        return 0
    if args.mode == "plan":
        for t in dispatcher.queue["tasks"]:
            print(f"[{t['order']:02d}] {t['id']} ({t.get('stage', '')}):\n     {t.get('command', '<conditional>')}")
        return 0
    if args.mode == "self-check":
        return dispatcher.run_all(self_check_only=True)
    return dispatcher.run_all(self_check_only=False)


if __name__ == "__main__":
    sys.exit(main())
