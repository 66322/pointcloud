"""Single-GPU serial dispatcher for the Gemini experiments, separate from the V3 queue."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from zipfile import BadZipFile
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve()
NEXT_STAGE_DIR = HERE.parent
FULL_TRAINING_DIR = HERE.parents[2]
REPO_ROOT = FULL_TRAINING_DIR.parent
DEFAULT_QUEUE_FILE = REPO_ROOT / "configs" / "training" / "gemini_gpu0_master_queue_20261227.json"

if str(FULL_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(FULL_TRAINING_DIR))

sys.path.insert(0, str(REPO_ROOT))

from reproduction._shared.stage_result import ready as official_stage_ready  # noqa: E402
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
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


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
        if self.gpu_id != 0 or self.queue.get("gpu_policy", {}).get("physical_gpu", 0) != 0:
            raise ValueError("本队列只允许物理 GPU 0")
        if any(t["id"].startswith("S1_") for t in self.queue["tasks"]):
            raise ValueError("旧队列包含 E02，请使用新版配置。")
        project = Path("/home/jovyan/zzx/pointcloud")
        defaults = {
            "litept_repo": "external/LitePT",
            "litept_author_weight": "workspace/resources/litept/reference/nuscenes_litept_s_best.pth",
            "vino_repo": "external/VINO", "vino_weights": "external/weights/VINO",
            "utonia_repo": "external/Pointcept-77f87ab",
            "utonia_weight": "external/weights/Utonia/pretrain-utonia-v1m1-0-base_stagev2.pth",
            "sam2_checkpoint": "external/weights/SAM2/sam2_hiera_large.pt",
        }
        if self.paths.get("author_weight"):
            self.paths.setdefault("litept_author_weight", self.paths["author_weight"])
        for key, rel in defaults.items():
            if (project / rel).exists():
                self.paths.setdefault(key, str(project / rel))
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
        }

        self.base_env = self._build_child_env()
        self.state = self._load_or_init_state()

    def _build_child_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self.gpu_id),
            "GPUS": "1",
            "QUEUE_GPU": "0",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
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
            "sam2_checkpoint": "SAM2_CHECKPOINT",
        }
        for pkey, evar in key_to_env.items():
            val = self.paths.get(pkey)
            if val:
                env[evar] = str(val)

        if self.paths.get("data_root"):
            env["UTONIA_DATA"] = str(self.paths["data_root"])
        if self.paths.get("hf_cache"):
            hf = Path(str(self.paths["hf_cache"])).expanduser()
            env["HF_HOME"] = str(hf)
            env["HF_HUB_CACHE"] = str(hf / "hub" if (hf / "hub").is_dir() else hf)
        return env

    def _load_or_init_state(self) -> Dict[str, Any]:
        if self.state_file.is_file():
            existing = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(existing, dict) or existing.get("queue_id") != self.queue.get("queue_id"):
                raise ValueError(f"已有其他队列状态，请使用独立目录：{self.run_root}")
            if existing.get("gpu_id") == self.gpu_id:
                existing.setdefault("tasks", {})
                for t in self.queue["tasks"]:
                    tid = t["id"]
                    existing["tasks"].setdefault(tid, {"status": "pending", "attempts": 0})
                    if self.retry_skipped and existing["tasks"][tid]["status"] in FAILURE_STATES:
                        existing["tasks"][tid]["status"] = "pending"
                        existing["tasks"][tid].pop("reason", None)
                return existing
            raise ValueError("原队列 GPU 与本次不符")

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
        rec.pop("reason", None)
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
                root = Path(self.paths["data_root"])
                for split in ("train", "val"):
                    info = root / "info" / f"nuscenes_infos_10sweeps_{split}.pkl"
                    if not info.is_file():
                        return False, f"缺少索引：{info}"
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
            elif chk.startswith("path_key:"):
                pkey = chk.split(":", 1)[1]
                val = self.paths.get(pkey)
                if not val or not Path(val).exists():
                    return False, f"paths.local.json 缺少或路径不存在：{pkey}={val}"
        return True, "passed"

    def _require_idle_gpu(self) -> None:
        from pointcloud_lab.campaign import gpu_idle

        if not gpu_idle("0"):
            raise RuntimeError("GPU 0 已被占用，队列停止。不会切换到其他卡。")

    @contextlib.contextmanager
    def gpu_guard(self):
        if sys.platform != "linux":
            raise RuntimeError("正式队列仅在 Linux GPU 服务器上运行")
        if os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] != "0":
            raise RuntimeError("CUDA_VISIBLE_DEVICES 与物理 GPU 0 冲突")
        from pointcloud_lab.campaign import project_gpu_lock

        with project_gpu_lock(self.run_root, diagnostic_gpu="0"):
            self._require_idle_gpu()
            # Probe in a child so the controller itself never owns a CUDA context.
            probe = """
import subprocess, sys, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    sys.exit("CUDA GPU 0 不可用或可见设备数不为 1")
gpu = torch.cuda.get_device_properties(0)
uid = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid",
                               "--format=csv,noheader"], text=True, timeout=10).strip()
def normalize(value):
    return str(value).lower().removeprefix("gpu-").replace("-", "")
if getattr(gpu, "uuid", None) and normalize(gpu.uuid) != normalize(uid):
    sys.exit(f"CUDA 映射与 nvidia-smi GPU 0 不符: {gpu.uuid} != {uid}")
print("GPU 0:", gpu.name, uid, "CUDA_VISIBLE_DEVICES=0")
"""
            subprocess.run([str(self.python_bin), "-c", probe], env=self.base_env, check=True)
            yield

    def check(self) -> int:
        with self.gpu_guard():
            ready = 0
            for task in self.queue["tasks"]:
                if task.get("conditional") and not self.enable_conditional:
                    continue
                ok, reason = self.check_task_preflight(task)
                print(f"{task['id']}: {reason}")
                ready += int(ok)
            if not ready:
                raise RuntimeError("没有通过资源检查的实验")
        return 0

    @staticmethod
    def _eval_ready(folder, experiment_id):
        import numpy as np

        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        metrics = report["metrics"]
        if (status.get("status") != "completed" or report["experiment_id"] != experiment_id
                or report["condition"] != folder.name or report["tta"] != 1
                or metrics["frames"] != 6019 or metrics["labelled_points"] != 150248550
                or not 0 <= metrics["origin_miou"] <= 100
                or status["origin_miou"] != metrics["origin_miou"]):
            return False
        with np.load(folder / "confusion_matrices.npz", allow_pickle=False) as arrays:
            counts = arrays["scene_confusion"]
            return (counts.shape == (150, 16, 16) and len(set(arrays["scenes"].tolist())) == 150
                    and counts.sum() == metrics["labelled_points"]
                    and np.array_equal(counts.sum(axis=0), arrays["overall_confusion"]))

    def _training_configs(self, task):
        configs = {}
        for command in task.get("command", "").split(" && "):
            if "--config " not in command or "--eval-only" in command:
                continue
            args = shlex.split(command)
            if not any(Path(arg).name in {"train.py", "train_litept_variants.py"} for arg in args):
                continue
            cfg = FULL_TRAINING_DIR / args[args.index("--config") + 1]
            out = Path(expand_placeholders(args[args.index("--out") + 1], self.placeholders))
            configs[out] = json.loads(cfg.read_text(encoding="utf-8"))
        return configs

    def outputs_ready(self, task):
        configs = self._training_configs(task)
        outputs = [Path(expand_placeholders(p, self.placeholders))
                   for p in task.get("expected_outputs", [])]
        if not outputs:
            return False
        for path in outputs:
            if not path.is_file() or not path.stat().st_size:
                return False
            try:
                if path.name == "manifest.json":
                    verify_sam2_assets(self.paths, require_ready_cache=True)
                elif path.suffix == ".json":
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if data.get("status") != "completed":
                        return False
                    if path.parent in configs:
                        cfg = configs[path.parent]
                        protocol = cfg["protocol"]
                        target = protocol.get("target_updates")
                        if (data["experiment_id"] != cfg["id"] or data["config"] != cfg
                                or not 1 <= data["best_epoch"] <= data["epochs_completed"]
                                or not data["total_updates"] > 0
                                or (target and data["total_updates"] != target)
                                or (not target and data["epochs_completed"] != protocol["epochs"])
                                or not (path.parent / "model/model_best.pth").stat().st_size
                                or not self._eval_ready(path.parent / "eval/clean", cfg["id"])):
                            return False
                    elif path.name == "status.json":
                        cfg = configs[path.parents[2]]
                        if not self._eval_ready(path.parent, cfg["id"]):
                            return False
                    elif "summary" in data and not Path(data["summary"]).is_file():
                        return False
                elif path.suffix == ".csv" and not official_stage_ready(path.parent):
                    return False
            except (OSError, ValueError, RuntimeError, AttributeError, TypeError, KeyError, BadZipFile):
                return False
        return True

    def _execute_shell(self, task: Dict[str, Any], cmd: str, log_suffix: str) -> int:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{task['id']}.{log_suffix}.log"
        cwd_raw = task.get("cwd", "{FULL_TRAINING}")
        cwd = Path(expand_placeholders(cwd_raw, self.placeholders)).resolve()

        task_env = dict(self.base_env)
        for ek, ev in (task.get("env") or {}).items():
            task_env[str(ek)] = expand_placeholders(str(ev), self.placeholders)

        task_env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
                        QUEUE_GPU="0", GPUS="1")
        if log_suffix == "selfcheck":
            task_env["CUDA_VISIBLE_DEVICES"] = ""
        rec = self.state["tasks"][task["id"]]
        rec[f"{log_suffix}_log"] = str(log_path)
        rec[f"{log_suffix}_started_at"] = utc_now()
        if log_suffix != "selfcheck":
            self.save_state()

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n[{utc_now()}] CWD={cwd}\n$ {cmd}\n")
            lf.flush()
            if os.name == "nt":
                proc = subprocess.run(cmd, shell=True, cwd=cwd, env=task_env, stdout=lf, stderr=subprocess.STDOUT)
            else:
                proc = subprocess.run(
                    ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", cmd],
                    cwd=cwd,
                    env=task_env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )

        rec[f"{log_suffix}_exit_code"] = int(proc.returncode)
        rec[f"{log_suffix}_ended_at"] = utc_now()
        if log_suffix != "selfcheck":
            self.save_state()
        return int(proc.returncode)

    def run_all(self, *, self_check_only: bool = False) -> int:
        self.run_root.mkdir(parents=True, exist_ok=True)
        guard = contextlib.nullcontext() if self_check_only else self.gpu_guard()
        with guard, file_lock(self.run_root / "gpu0_queue.lock"):
            self.state = self._load_or_init_state()
            if not self_check_only:
                self.save_state()
                (self.run_root / "queue.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")
            for task in self.queue["tasks"]:
                tid = task["id"]
                rec = self.state["tasks"][tid]

                if not self_check_only and self.outputs_ready(task):
                    self.set_task_status(tid, "completed", note="复用已有完整产物")
                    continue
                if not self_check_only and rec.get("status") == "completed":
                    self.set_task_status(tid, "skipped_failed", reason="已完成任务的产物缺失或损坏，请检查原目录")
                    continue
                if not self_check_only and rec.get("status") in FAILURE_STATES:
                    continue
                if task.get("conditional") and not self.enable_conditional and not self_check_only:
                    self.set_task_status(tid, "skipped_conditional", reason="条件消融阶段默认暂缓（加 --enable-conditional 启用）")
                    continue

                # Check strict artifact dependencies ONLY
                deps = [str(d) for d in task.get("depends_on", [])]
                failed_deps = [
                    d for d in deps
                    if self.state["tasks"].get(d, {}).get("status") != "completed"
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

                # Include missing file names in the failure report.
                exp_files = [
                    Path(expand_placeholders(p, self.placeholders))
                    for p in task.get("expected_outputs", [])
                ]
                # 2. Launch Sequential GPU 0 Execution
                cmd_tpl = task.get("command")
                if not cmd_tpl:
                    self.set_task_status(tid, "skipped_preflight", reason="未配置可执行命令")
                    continue
                cmd = expand_placeholders(cmd_tpl, self.placeholders)
                self._require_idle_gpu()
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                self.set_task_status(tid, "running", command=cmd, started_at=utc_now())

                try:
                    exit_code = self._execute_shell(task, cmd, "run")
                except OSError as exc:
                    self.set_task_status(tid, "skipped_failed", reason=str(exc))
                    continue
                missing = [str(p) for p in exp_files if not p.is_file()]
                if exit_code == 0 and self.outputs_ready(task):
                    self.set_task_status(tid, "completed", ended_at=utc_now())
                else:
                    fail_msg = f"退出码 {exit_code}" if exit_code else "产物未通过完整性检查"
                    if missing:
                        fail_msg += f"；缺少产物 {missing}"
                    # Fault-tolerant rule: record failure & immediately move to the next experiment!
                    self.set_task_status(tid, "skipped_failed", ended_at=utc_now(), reason=fail_msg)

        self.print_summary()
        if not self_check_only and any(rec.get("status") in FAILURE_STATES for rec in self.state["tasks"].values()):
            return 1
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
    parser.add_argument("mode", choices=("run", "status", "plan", "self-check", "check"))
    parser.add_argument("--queue-file", type=Path, default=DEFAULT_QUEUE_FILE)
    parser.add_argument("--run-root", type=Path, help="队列运行与日志根目录")
    parser.add_argument("--paths", type=Path, help="服务器 configs/paths.local.json 路径")
    parser.add_argument("--gpu", type=int, choices=(0,), default=0, help="固定使用物理 GPU 0")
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
    if args.mode == "check":
        return dispatcher.check()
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
