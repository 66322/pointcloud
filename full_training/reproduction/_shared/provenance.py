"""官方仓库与产物的来源记录。

不修改官方仓库内容；只读取并核对。核对失败直接报错，不静默继续。
"""
from hashlib import sha256 as _hash_bytes
import json
import os
from pathlib import Path
import platform
import subprocess

CHUNK = 8 * 1024 * 1024


def sha256_file(path):
    path = Path(path)
    digest = _hash_bytes()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(repo):
    """返回 ``{"sha","dirty","branch"}``；非 git 目录或命令失败抛 ValueError。"""
    repo = Path(repo)
    if not (repo / ".git").exists() and not (repo / ".git").is_file():
        raise ValueError(f"不是 git 检出：{repo}")
    def run(*args):
        result = subprocess.run(["git", "-C", str(repo), *args],
                                capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise ValueError(f"git {' '.join(args)} 失败：{result.stderr.strip()[:300]}")
        return result.stdout.strip()
    status = run("status", "--porcelain")
    return {"sha": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status)}


def require_pinned(repo, commit, *, allow_dirty=False, submodules=()):
    """官方检出必须等于登记的 commit（且默认必须是干净工作区）。

    ``submodules`` 里列出的子模块会逐个核对 HEAD 是否非空；缺子模块直接报错。
    """
    state = git_head(repo)
    if state["sha"] != commit:
        raise ValueError(f"官方仓库 commit 不匹配：{state['sha']} != 登记 {commit}")
    if state["dirty"] and not allow_dirty:
        raise ValueError(f"官方仓库工作区有未提交改动：{repo}")
    if submodules:
        repo = Path(repo)
        for name in submodules:
            path = repo / name
            if not path.exists():
                raise ValueError(f"缺少子模块目录：{path}（先 git submodule update --init）")
            head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=False)
            if head.returncode != 0 or not head.stdout.strip():
                raise ValueError(f"子模块没有有效 HEAD：{path}")
    return state


def collect_environment():
    """只记录能真实取得的值；取不到就写 None，不猜。"""
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.version.cuda,
                   cudnn=getattr(torch.backends.cudnn, "version", lambda: None)())
        if torch.cuda.is_available():
            env["devices"] = [torch.cuda.get_device_name(index)
                              for index in range(torch.cuda.device_count())]
    except Exception as error:  # torch 可能没装：记录原因而不是失败
        env["torch_error"] = type(error).__name__
    env["cwd"] = os.getcwd()
    return env


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def record(experiment_dir, **sections):
    """把若干段合并进 ``<experiment_dir>/provenance.json``（同名段覆盖，其余保留）。"""
    path = Path(experiment_dir) / "provenance.json"
    payload = {}
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    payload.setdefault("environment", collect_environment())
    for name, value in sections.items():
        payload[name] = value
    return write_json(path, payload)
