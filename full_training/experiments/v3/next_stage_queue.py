"""连续执行下一阶段实验，并把失败任务记录后转到下一个可运行任务。

这个入口和 ``stage1_queue`` 的区别是，它读取
``configs/training/next_stage_queue_20261226.json`` 的登记表，并把状态写到
``runs/next_stage_20261226_r01/queue_state.json``。训练、评测和预检都留有日志。

运行规则：

* 前置检查在 CPU 上先做，几秒内发现缺路径、缺权重或代码未接通时不会占 GPU。
* 正式任务按登记顺序执行。一个任务退出码非零时记为 ``failed``，队列继续寻找
  没有依赖这个失败输出的任务。
* 依赖失败的任务记为 ``blocked_dependency``，不会伪造结果继续训练。
* N1/N2/N3 只有在实现文件出现且 ``--self-check`` 通过后才会自动进入正式训练。
* ``--watch`` 会在没有可运行任务时等待并重新检查，适合用户退出终端后让队列继续。

该程序不提交 GitHub，也不替用户修改服务器代码。它只负责连续调度和保存回执。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tarfile
import time


HERE = Path(__file__).resolve()
FULL_TRAINING = HERE.parents[2]
REPO_ROOT = FULL_TRAINING.parent
DEFAULT_QUEUE = REPO_ROOT / "configs" / "training" / "next_stage_queue_20261226.json"
TERMINAL = {"completed", "failed", "blocked_dependency", "blocked_preflight", "waiting_condition"}
DINO_REPO = "timm/vit_large_patch14_reg4_dinov2.lvd142m"
DINO_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def shell_expand(command, values):
    command = str(command)
    for key, value in values.items():
        command = command.replace("{" + key + "}", str(value))
    return command


def prepare_dino_cache(hf_cache):
    """Check the offline DINOv2 cache before a subprocess or GPU is started."""
    home = Path(hf_cache).expanduser().resolve()
    cache = home / "hub"
    os.environ.update(HF_HOME=str(home), HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1")
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception as error:
        raise RuntimeError(f"无法检查 DINOv2 缓存，huggingface_hub 不可用：{error}") from error

    for filename in DINO_WEIGHT_FILES:
        weight = try_to_load_from_cache(DINO_REPO, filename, cache_dir=str(cache))
        if isinstance(weight, str) and Path(weight).is_file():
            return Path(weight)

    # The project cache was created by Hugging Face's snapshot layout.  The
    # visible file under snapshots/ is commonly a symlink to a hash-named file
    # under blobs/.  A plain ``find -type f`` can therefore miss a valid model,
    # and older huggingface_hub versions can fail to resolve the ref even when
    # the snapshot is intact.  Follow the snapshot entry explicitly before
    # declaring the cache missing.
    model_dir = cache / ("models--" + DINO_REPO.replace("/", "--"))
    snapshots = model_dir / "snapshots"
    if snapshots.is_dir():
        for snapshot in sorted(snapshots.iterdir()):
            if not snapshot.is_dir():
                continue
            for filename in DINO_WEIGHT_FILES:
                candidate = snapshot / filename
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate.resolve()
    raise RuntimeError(
        f"缺少 DINOv2 离线权重：{cache}。需要 {DINO_REPO} 的 "
        "model.safetensors 或 pytorch_model.bin。只有 refs/locks 也算未完成，"
        "请先用正确环境填充缓存。"
    )


@contextlib.contextmanager
def queue_lock(path):
    """Prevent two queue controllers from assigning the same GPU."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            # The real queue runs on Linux. Keeping the fallback makes ``status`` and
            # local unit tests usable on Windows as well.
            pass
        except BlockingIOError as error:
            raise RuntimeError(f"已有连续队列正在运行：{path}") from error
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        stream.close()


class NextStageQueue:
    def __init__(self, queue_file, run_root=None, paths=None, gpu="0", poll_seconds=60,
                 retry_blocked=False, watch=False, python=None):
        self.queue_file = Path(queue_file).resolve()
        self.queue = read_json(self.queue_file)
        if not isinstance(self.queue, dict) or not isinstance(self.queue.get("tasks"), list):
            raise ValueError(f"队列登记文件无效：{self.queue_file}")
        configured_root = self.queue.get("server_run_root")
        self.run_root = Path(run_root or configured_root or "runs/next_stage_20261226_r02")
        if not self.run_root.is_absolute():
            self.run_root = (FULL_TRAINING / self.run_root).resolve()
        self.paths = Path(paths).resolve() if paths else None
        self.gpu = str(gpu)
        self.poll_seconds = max(5, int(poll_seconds))
        self.retry_blocked = retry_blocked
        self.watch = watch
        self.python = Path(python or os.environ.get("QUEUE_PYTHON") or sys.executable).resolve()
        if not self.python.is_file():
            raise FileNotFoundError(f"队列 Python 不存在：{self.python}")
        self.log_dir = self.run_root / "queue_logs"
        self.state_path = self.run_root / "queue_state.json"
        self.values = {
            "PATHS": self.paths or "",
            "GPU": self.gpu,
            "RUN_ROOT": self.run_root,
            "QUEUE_ROOT": self.run_root,
            "FULL_TRAINING": FULL_TRAINING,
            "REPO_ROOT": REPO_ROOT,
        }
        self.env = os.environ.copy()
        self.env.update({
            "CUDA_VISIBLE_DEVICES": self.gpu,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "QUEUE_GPU": self.gpu,
            "QUEUE_ROOT": str(self.run_root),
            "QUEUE_PYTHON": str(self.python),
            "PYTHON": str(self.python),
            # No queue task is allowed to turn a local cache miss into a
            # network download.  The DITR paths loader also sets this, but the
            # controller propagates it explicitly to every child command.
            "HF_HUB_OFFLINE": "1",
        })
        # 子任务不能重新落回 base conda。把启动队列所用解释器放到 PATH 最前面，
        # 同时用 --noprofile/--norc 执行，避免服务器 .bashrc 改写 PATH 或报错。
        self.env["PATH"] = os.pathsep.join(
            [str(self.python.parent), self.env.get("PATH", "")]
        )
        if self.paths:
            self.env["PATHS"] = str(self.paths)
        self._load_paths_env()
        self.state = self._load_state()

    def _load_paths_env(self):
        """Map common paths.local.json entries to the reproduction scripts."""
        if not self.paths or not self.paths.is_file():
            return
        payload = read_json(self.paths, {})
        if not isinstance(payload, dict):
            return
        mapping = {
            "litept_repo": "LITEPT_REPO",
            "author_weight": "AUTHOR_WEIGHT",
            "vino_repo": "VINO_REPO",
            "vino_weights": "WEIGHTS_DIR",
            "utonia_repo": "POINTCEPT_ROOT",
            "utonia_weight": "UTONIA_WEIGHT",
        }
        for key, variable in mapping.items():
            value = payload.get(key)
            if value and not self.env.get(variable):
                self.env[variable] = str(value)
        if payload.get("data_root") and not self.env.get("NUSCENES_DATA"):
            self.env["NUSCENES_DATA"] = str(payload["data_root"])
        # DITR 代码会从 HF_HOME 离线读取 DINOv2。路径文件是实验协议的权威来源，
        # 队列必须把它传给每个子任务，否则子任务会在错误的默认缓存中找权重。
        if payload.get("hf_cache"):
            hf_cache = Path(str(payload["hf_cache"])).expanduser()
            self.env["HF_HOME"] = str(hf_cache)
            self.env["HF_HUB_CACHE"] = str(hf_cache / "hub")

    def _initial_status(self, task):
        registered = task.get("status", "waiting")
        if task.get("preflight_can_run_early") and task.get("preflight_checks"):
            return "preflight_pending"
        if registered == "ready":
            return "pending"
        if registered == "blocked_preflight":
            return "preflight_pending"
        if registered == "pending_implementation":
            return "pending_implementation"
        if registered == "conditional":
            return "waiting_condition"
        # ``waiting`` in the JSON means queued behind dependencies. It must
        # remain runnable after those dependencies complete.
        return "pending"

    def _load_state(self):
        existing = read_json(self.state_path)
        task_ids = [task["id"] for task in self.queue["tasks"]]
        if isinstance(existing, dict) and existing.get("queue_id") == self.queue.get("queue_id"):
            state = existing
            state.setdefault("tasks", {})
            for task in self.queue["tasks"]:
                state["tasks"].setdefault(task["id"], {
                    "status": self._initial_status(task), "attempts": 0,
                })
                record = state["tasks"][task["id"]]
                # Older versions permanently stranded dependency-waiting tasks
                # by converting their state to ``waiting``. Normalize that state.
                if record.get("status") == "waiting" and task.get("status") != "conditional":
                    record["status"] = "pending"
                    record.pop("waiting_on", None)
            for task_id in list(state["tasks"]):
                if task_id not in task_ids:
                    del state["tasks"][task_id]
            if self.retry_blocked:
                for record in state["tasks"].values():
                    if record.get("status") == "blocked_preflight":
                        record["status"] = "preflight_pending"
            return state
        state = {
            "schema": "next_stage_queue_state_v1",
            "queue_id": self.queue.get("queue_id"),
            "queue_file": str(self.queue_file),
            "created_at": now(),
            "updated_at": now(),
            "controller": {"pid": os.getpid(), "gpu": self.gpu},
            "tasks": {
                task["id"]: {"status": self._initial_status(task), "attempts": 0}
                for task in self.queue["tasks"]
            },
        }
        atomic_json(self.state_path, state)
        return state

    def save(self):
        self.state["updated_at"] = now()
        self.state["controller"] = {"pid": os.getpid(), "gpu": self.gpu}
        atomic_json(self.state_path, self.state)

    def task_record(self, task):
        return self.state["tasks"][task["id"]]

    def status(self, task):
        return self.task_record(task).get("status", "waiting")

    def set_status(self, task, status, **extra):
        record = self.task_record(task)
        record["status"] = status
        record.update(extra)
        self.save()
        print(f"[queue] {task['id']}: {status}", flush=True)

    def dependencies(self, task):
        return [str(item) for item in task.get("depends_on", [])]

    def dependency_state(self, task):
        dependencies = self.dependencies(task)
        statuses = {item: self.state["tasks"].get(item, {}).get("status", "missing")
                    for item in dependencies}
        failed = [item for item, status in statuses.items()
                  if status in {"failed", "blocked_dependency", "blocked_preflight"}]
        waiting = [item for item, status in statuses.items() if status != "completed"]
        return failed, waiting, statuses

    def expected_outputs(self, task):
        outputs = task.get("expected_outputs", [])
        return [self.resolve_path(shell_expand(item, self.values)) for item in outputs]

    @staticmethod
    def _task_slug(value):
        return "".join(char if char.isalnum() or char in "._-" else "_" for char in str(value))

    def task_source_root(self, task):
        """Return the source tree used by a task.

        E02 has a registered frozen commit, while this queue branch contains later
        development changes.  A task-level ``code_commit`` therefore runs from a
        read-only Git archive under the queue run directory.  The repository work
        tree itself is never checked out or changed on the server.
        """
        commit = task.get("code_commit")
        if not commit:
            return FULL_TRAINING
        commit = str(commit)
        check = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{commit}^{{commit}}"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        if check.returncode != 0:
            raise RuntimeError(f"代码提交不存在：{commit}（{check.stderr.strip()}）")
        resolved = check.stdout.strip()
        archive_root = self.run_root / "_code" / f"{self._task_slug(commit)}"
        marker = archive_root / ".commit"
        source_root = archive_root / "full_training"
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == resolved \
                and source_root.is_dir():
            return source_root

        if archive_root.exists():
            # This directory is owned by this queue's run root and has no user
            # outputs.  Remove only an incomplete archive before rebuilding it.
            shutil.rmtree(archive_root)
        staging = archive_root.with_name(archive_root.name + f".tmp-{os.getpid()}")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", resolved,
             "full_training"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            # Git archive is generated from the trusted local repository.  Reject
            # unexpected absolute or parent paths before extracting it.
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                for member in archive:
                    member_path = Path(member.name)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise RuntimeError(f"代码归档含非法路径：{member.name}")
                    (staging / member_path).parent.mkdir(parents=True, exist_ok=True)
                    archive.extract(member, path=staging)
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            return_code = process.wait()
        except BaseException:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait()
            shutil.rmtree(staging, ignore_errors=True)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
        if return_code != 0:
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(f"无法生成代码归档 {resolved}：{stderr.strip()}")
        if not (staging / "full_training").is_dir():
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(f"代码归档 {resolved} 缺少 full_training 目录")
        (staging / ".commit").write_text(resolved + "\n", encoding="utf-8")
        staging.replace(archive_root)
        return source_root

    @staticmethod
    def resolve_path(value):
        path = Path(value)
        return path if path.is_absolute() else (FULL_TRAINING / path)

    def implementation_ready(self, task):
        files = task.get("implementation_files", [])
        if not files:
            return True
        return all(self.resolve_path(shell_expand(item, self.values)).is_file() for item in files)

    def run_builtin_preflight(self, task):
        """Run checks that must happen before any subprocess or GPU allocation."""
        checks = [str(item) for item in task.get("preflight_checks", [])]
        if not checks:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{task['id']}.preflight.log"
        record = self.task_record(task)
        record["preflight_started_at"] = now()
        record["preflight_log"] = str(log_path)
        details = {}
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"checks={checks}\n")
            try:
                for check in checks:
                    if check == "paths_file":
                        if not self.paths or not self.paths.is_file():
                            raise RuntimeError(f"paths.local.json 不存在：{self.paths}")
                        details[check] = str(self.paths)
                    elif check == "resume_checkpoint":
                        checkpoint = task.get("resume_checkpoint")
                        if not checkpoint:
                            raise RuntimeError("任务没有登记 resume_checkpoint")
                        path = self.resolve_path(shell_expand(checkpoint, self.values))
                        if not path.is_file():
                            raise RuntimeError(f"断点文件不存在：{path}")
                        details[check] = str(path)
                    elif check == "dino_cache":
                        payload = read_json(self.paths, {}) if self.paths else {}
                        hf_cache = payload.get("hf_cache") if isinstance(payload, dict) else None
                        if not hf_cache:
                            raise RuntimeError("paths.local.json 没有 hf_cache")
                        details[check] = str(prepare_dino_cache(hf_cache))
                    elif check == "code_commit":
                        if not task.get("code_commit"):
                            raise RuntimeError("任务没有登记 code_commit")
                        details[check] = {
                            "requested": str(task["code_commit"]),
                            "source_root": str(self.task_source_root(task)),
                        }
                    else:
                        raise RuntimeError(f"未支持的内置预检：{check}")
                log.write(json.dumps(details, ensure_ascii=False) + "\n")
            except Exception as error:
                log.write(f"ERROR: {error}\n")
                record["preflight_exit_code"] = 1
                record["preflight_ended_at"] = now()
                record["preflight_details"] = details
                self.save()
                raise RuntimeError(str(error)) from error
        record["preflight_exit_code"] = 0
        record["preflight_ended_at"] = now()
        record["preflight_details"] = details
        self.save()

    def command(self, task, key="command_template"):
        value = task.get(key)
        if not value:
            return None
        return shell_expand(value, self.values)

    def run_command(self, task, command, kind):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{task['id']}.{kind}.log"
        print(f"[queue] start {task['id']} ({kind}) GPU={self.gpu}", flush=True)
        print(f"[queue] command: {command}", flush=True)
        record = self.task_record(task)
        record["attempts"] = int(record.get("attempts", 0)) + 1
        record[f"{kind}_started_at"] = now()
        record[f"{kind}_log"] = str(log_path)
        self.save()
        devices = task.get("gpu_devices") or [self.gpu]
        task_env = dict(self.env)
        task_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in devices)
        task_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        task_env["QUEUE_GPU"] = task_env["CUDA_VISIBLE_DEVICES"]
        for key, value in (task.get("env") or {}).items():
            task_env[str(key)] = shell_expand(value, self.values)
        try:
            command_cwd = self.task_source_root(task)
        except Exception as error:
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n[code source error] {error}\n")
            record[f"{kind}_exit_code"] = 1
            record[f"{kind}_ended_at"] = now()
            self.save()
            print(f"[queue] end {task['id']} ({kind}) exit=1 log={log_path}", flush=True)
            return 1
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {command}\n")
            log.flush()
            process = subprocess.run(
                ["bash", "--noprofile", "--norc", "-c", command],
                cwd=command_cwd, env=task_env,
                stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        record[f"{kind}_exit_code"] = process.returncode
        record[f"{kind}_ended_at"] = now()
        self.save()
        print(f"[queue] end {task['id']} ({kind}) exit={process.returncode} log={log_path}", flush=True)
        return process.returncode

    def run_preflight(self, task):
        try:
            self.run_builtin_preflight(task)
        except RuntimeError as error:
            self.set_status(task, "blocked_preflight", reason=str(error))
            return False
        command = self.command(task, "preflight_command")
        if not command:
            if task.get("preflight_checks"):
                self.set_status(task, "pending", preflight="passed")
                return True
            self.set_status(task, "blocked_preflight", reason="未登记 preflight_command")
            return False
        code = self.run_command(task, command, "preflight")
        if code == 0:
            self.set_status(task, "pending", preflight="passed")
            return True
        self.set_status(task, "blocked_preflight", reason=f"preflight 退出码 {code}")
        return False

    def run_task(self, task):
        command = self.command(task)
        if not command:
            self.set_status(task, "blocked_preflight", reason="未登记正式 command_template")
            return False
        self.set_status(task, "running", started_at=now(), command=command)
        code = self.run_command(task, command, "run")
        missing = [str(path) for path in self.expected_outputs(task) if not path.is_file()]
        if code == 0 and not missing:
            self.set_status(task, "completed", ended_at=now())
            return True
        reason = f"退出码 {code}" if code else "退出码 0 但缺少回执"
        if missing:
            reason += "; 缺少 " + ", ".join(missing)
        self.set_status(task, "failed", ended_at=now(), reason=reason)
        return False

    def run_early_preflights(self):
        progress = False
        for task in self.queue["tasks"]:
            if not task.get("preflight_can_run_early"):
                continue
            if self.status(task) != "preflight_pending":
                continue
            self.run_preflight(task)
            progress = True
        return progress

    def step(self):
        progress = self.run_early_preflights()
        for task in self.queue["tasks"]:
            current = self.status(task)
            if current in TERMINAL or current == "running":
                continue
            failed, waiting, statuses = self.dependency_state(task)
            if failed:
                self.set_status(task, "blocked_dependency",
                                reason=f"依赖失败：{failed}", dependency_status=statuses)
                progress = True
                continue
            if waiting:
                # Keep queued work runnable. Older code changed this to
                # ``waiting`` and had no transition back to pending, which could
                # strand E02 evaluation and all dependent tasks forever.
                record = self.task_record(task)
                record["waiting_on"] = waiting
                self.save()
                continue
            if current == "pending_implementation":
                if not self.implementation_ready(task):
                    continue
                smoke = self.command(task, "smoke_command")
                if not smoke:
                    self.set_status(task, "blocked_preflight", reason="实现文件已出现但未登记 smoke_command")
                    progress = True
                    continue
                if self.run_command(task, smoke, "smoke") != 0:
                    self.set_status(task, "blocked_preflight", reason="smoke 失败，正式训练未启动")
                    progress = True
                    continue
                self.set_status(task, "pending", smoke="passed")
                current = "pending"
                progress = True
                if task.get("preflight_checks"):
                    self.set_status(task, "preflight_pending", smoke="passed")
                    current = "preflight_pending"
            if current == "preflight_pending":
                if not self.run_preflight(task):
                    progress = True
                    continue
                current = self.status(task)
                progress = True
            if current in {"pending", "ready"}:
                self.run_task(task)
                progress = True
        return progress

    def all_terminal(self):
        return all(self.status(task) in TERMINAL for task in self.queue["tasks"])

    def run(self):
        self.run_root.mkdir(parents=True, exist_ok=True)
        with queue_lock(self.run_root / "queue.lock"):
            self.save()
            while True:
                progress = self.step()
                if self.all_terminal():
                    break
                if progress:
                    continue
                if not self.watch:
                    break
                print(f"[queue] 没有可运行任务，{self.poll_seconds} 秒后重查", flush=True)
                time.sleep(self.poll_seconds)
        failed = [task["id"] for task in self.queue["tasks"]
                  if self.status(task) in {"failed", "blocked_dependency", "blocked_preflight"}]
        unfinished = [task["id"] for task in self.queue["tasks"]
                      if self.status(task) not in TERMINAL]
        print(f"[queue] state={self.state_path}", flush=True)
        if failed:
            print(f"[queue] failed_or_blocked={failed}", flush=True)
        if unfinished:
            print(f"[queue] waiting_for_future_work={unfinished}", flush=True)
        return 1 if failed else (2 if unfinished else 0)

    def print_status(self):
        print(f"queue={self.queue.get('queue_id')} state={self.state_path}")
        for task in self.queue["tasks"]:
            record = self.task_record(task)
            print(f"{task['order']:>2} {task['id']:<36} {record.get('status')} "
                  f"attempts={record.get('attempts', 0)} "
                  f"reason={record.get('reason', '')}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "status", "plan"))
    parser.add_argument("--queue-file", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--gpu", default="0", choices=("0", "1"))
    parser.add_argument("--watch", action="store_true", help="没有可运行任务时持续等待并重查")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--python", type=Path,
                        help="子任务使用的 Python。省略时沿用启动队列的解释器")
    parser.add_argument("--retry-blocked", action="store_true",
                        help="保留参数以兼容后续重试策略，默认不强行重跑已失败预检")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runner = NextStageQueue(args.queue_file, run_root=args.run_root, paths=args.paths,
                            gpu=args.gpu, poll_seconds=args.poll_seconds,
                            retry_blocked=args.retry_blocked, watch=args.watch,
                            python=args.python)
    if args.mode == "status":
        runner.print_status()
        return 0
    if args.mode == "plan":
        for task in runner.queue["tasks"]:
            print(f"{task['order']:>2} {task['id']}: {task.get('command_template', '<无正式命令>')}")
        return 0
    return runner.run()


if __name__ == "__main__":
    sys.exit(main())
