"""在官方仓库目录里启动官方训练/评测命令，日志同时落到实验目录。

不做协议改写：命令原文由各论文的 protocol.json 给出，这里只负责
工作目录、环境变量、stdout/stderr 落地和退出码。
"""
from pathlib import Path
import os
import shlex
import subprocess
import time


def launch(command, cwd, log_path, env=None, dry_run=False, check=True):
    """``command`` 可以是字符串（shlex 拆分）或列表；返回 ``{"returncode","seconds","log"}``。"""
    arguments = shlex.split(command) if isinstance(command, str) else list(command)
    cwd = Path(cwd)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    merged = dict(os.environ)
    merged.update({key: str(value) for key, value in (env or {}).items()})
    started = time.time()
    if dry_run:
        log_path.write_text("DRY RUN\n" + " ".join(arguments) + f"\n(cwd={cwd})\n", encoding="utf-8")
        return {"returncode": 0, "seconds": 0.0, "log": str(log_path), "dry_run": True}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(arguments)}\n(cwd={cwd})\n")
        log.flush()
        process = subprocess.run(arguments, cwd=str(cwd), env=merged,
                                 stdout=log, stderr=subprocess.STDOUT, text=True)
    seconds = time.time() - started
    if check and process.returncode != 0:
        raise SystemExit(f"官方命令失败（exit={process.returncode}）：{' '.join(arguments)}；日志 {log_path}")
    return {"returncode": process.returncode, "seconds": seconds, "log": str(log_path)}
