#!/usr/bin/env python
"""R03 PointCNN++：只读核对官方检出、overlay 构建树、配置超参、数据与权重。

设计约束（与计划 §2 R03 / §7 一致）：
- 只读官方仓库、子模块与 build/Pointcept 构建树；不写、不改、不下载、不训练；
- 离线可跑（`--dry-run` 在缺仓库/缺数据时也打印完整清单并以 0 退出）；
- 核对失败直接给出 missing/mismatch/blocked，不猜、不填默认值；
- 结果写 `<包>/provenance.json`（复用 `_shared.provenance`）。

用法：
    python prepare.py --dry-run
    python prepare.py --repo /path/pointelligence --data-root /data/nuscenes_processed
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# 复用 reproduction/_shared（不另起管理框架）
sys.path.insert(0, str(PACKAGE_DIR.parent))
from _shared import (  # noqa: E402
    collect_environment,
    git_head,
    sha256_file,
    write_json,
)

# ---------------------------------------------------------------------------
# 官方事实（pinned，来源见 protocol.json -> official.sources）
# ---------------------------------------------------------------------------
OFFICIAL_REPO = "https://github.com/robbyant-research/pointelligence"
OFFICIAL_COMMIT = "e8a078e73cb38a1995bd8389f8729caa27d9eee4"
POINTCEPT_REPO = "https://github.com/Pointcept/Pointcept.git"
POINTCEPT_COMMIT = "81ab8f5c4781bf63ed76d6e97e2d7241e4ceffc8"
POINTCEPT_TAG = "v1.7.0"
PINNED_FILE = "overlays/Pointcept/PINNED_COMMIT.txt"
BUILD_SCRIPT = "overlays/Pointcept/build.sh"

MSC_CONFIG = "configs/nuscenes/msc-pointcnnpp-base.py"
SEMSEG_CONFIG = "configs/nuscenes/semseg-pointcnnpp-base.py"

WEIGHTS = (
    {
        "name": "msc_model_last.pth",
        "remote": "https://drive.google.com/file/d/1x8cyOZAKerBR0aNbUtHufwlVDDFBp8zM",
        "role": "作者 MSC 预训练权重（R03-FT-AUTHOR 初始化）",
        "sha256": None,
    },
    {
        "name": "finetune_model_best.pth",
        "remote": "https://drive.google.com/file/d/1lwENP_nWhP8YaK7I6UzTYa_3QQDiPYJo",
        "role": "作者 nuScenes 语义分割权重（普通/TTA 复评基准）",
        "sha256": None,
    },
)

DATA_INFO_FILES = (
    "nuscenes_infos_10sweeps_train.pkl",
    "nuscenes_infos_10sweeps_val.pkl",
    "nuscenes_infos_10sweeps_test.pkl",
)

# 配置期望值：每项 (字段, 期望, 说明)。数值来自 pinned overlay add/ 配置文件。
MSC_EXPECT = {
    "epoch": 5,
    "eval_epoch": 5,
    "batch_size": 24,
    "enable_amp": False,
    "evaluate": False,
    "data_root_is_placeholder": True,
}
SEMSEG_EXPECT = {
    "epoch": 50,
    "eval_epoch": 50,
    "batch_size": 48,
    "enable_amp": True,
    "ignore_index": -1,
    "grid_counts": {(0.05, 3), (0.025, 1)},
    "aug_transform_count": 10,
    "criteria_loss_weights": [0.35, 0.25, 0.4],
    "optimizer": {"type": "AdamW", "lr": 0.0018, "weight_decay": 0.005},
    "scheduler": {"type": "OneCycleLR", "pct_start": 0.05, "div_factor": 10.0, "final_div_factor": 100.0},
}

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_MISMATCH = "mismatch"
STATUS_BLOCKED = "blocked"
STATUS_WARN = "warn"
STATUS_PENDING = "pending"

ICON = {
    STATUS_OK: "OK   ",
    STATUS_MISSING: "MISS ",
    STATUS_MISMATCH: "MISMT",
    STATUS_BLOCKED: "BLOCK",
    STATUS_WARN: "WARN ",
    STATUS_PENDING: "PEND ",
}


class Checklist:
    """收集检查项；required 项失败时非 dry-run 才返回非 0。"""

    def __init__(self):
        self.items = []

    def add(self, group, key, status, detail, required=True):
        self.items.append(
            dict(group=group, key=key, status=status, detail=str(detail), required=required)
        )

    def ok(self, group, key, detail="", required=True):
        self.add(group, key, STATUS_OK, detail, required)

    def fail(self, group, key, status, detail, required=True):
        self.add(group, key, status, detail, required)

    def flat(self):
        return self.items

    def render(self):
        lines = []
        group = None
        for item in self.items:
            if item["group"] != group:
                group = item["group"]
                lines.append(f"\n[{group}]")
            mark = ICON.get(item["status"], item["status"])
            lines.append(f"  {mark} {item['key']}: {item['detail']}")
        return lines

    def failures(self):
        return [i for i in self.items if i["required"] and i["status"] != STATUS_OK]

    def counts(self):
        out = {}
        for item in self.items:
            out[item["status"]] = out.get(item["status"], 0) + 1
        return out


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def run(*args, cwd=None):
    result = subprocess.run(
        [str(a) for a in args], cwd=None if cwd is None else str(cwd),
        capture_output=True, text=True, check=False,
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def literal(node, default=None):
    try:
        return ast.literal_eval(node)
    except Exception:
        return default


def call_kwargs(node):
    """ast.Call(dict(...)) -> {kwarg: literal}（取不到的字面量记为 None）。"""
    out = {}
    if isinstance(node, ast.Call):
        for kw in node.keywords:
            out[kw.arg] = literal(kw.value)
    return out


def parse_pointcept_config(path):
    """解析 Pointcept 配置：顶层字面量赋值 + 特定 AST 结构（grid/aug/optimizer/criteria）。"""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    flat, calls = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value = literal(node.value)
            if value is not None:
                flat[name] = value
            elif isinstance(node.value, ast.Call):
                calls[name] = call_kwargs(node.value)
    grid_sizes, aug_count, criteria, model_kwargs, data_kwargs = [], None, [], {}, {}
    for node in ast.walk(tree):
        # Pointcept 配置里 transform 写成 dict(type="GridSample", grid_size=0.1, ...)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            kw = call_kwargs(node)
            if kw.get("type") == "GridSample" and kw.get("grid_size") is not None:
                grid_sizes.append(float(kw["grid_size"]))
        if isinstance(node, ast.keyword):
            if node.arg == "aug_transform" and isinstance(node.value, ast.List):
                aug_count = len(node.value.elts)
            if node.arg == "criteria" and isinstance(node.value, ast.List):
                for element in node.value.elts:
                    if isinstance(element, ast.Call):
                        criteria.append(call_kwargs(element))
    model_kwargs = calls.get("model", {})
    data_kwargs = calls.get("data", {})
    return {
        "text": text,
        "flat": flat,
        "calls": calls,
        "grid_sizes": grid_sizes,
        "aug_transform_count": aug_count,
        "criteria": criteria,
        "model": model_kwargs,
        "data": data_kwargs,
        "names": [n for n in re.findall(r'^\s*"([a-z_]+)",', text, re.M)],
    }


def sha256_or_none(path):
    try:
        return sha256_file(path)
    except OSError as error:
        return f"sha256_error:{error}"


# ---------------------------------------------------------------------------
# 检查：官方检出
# ---------------------------------------------------------------------------
def check_official(repo, check):
    if repo is None:
        check.fail("official", "R03_POINTELLIGENCE_DIR", STATUS_MISSING,
                   "未设置（git clone --recursive <repo> 后导出该变量）")
        return
    repo = Path(repo)
    if not repo.is_dir():
        check.fail("official", "repo_dir", STATUS_MISSING, repo)
        return
    try:
        state = git_head(repo)
    except ValueError as error:
        check.fail("official", "repo_git", STATUS_MISMATCH, error)
        return
    if state["sha"] == OFFICIAL_COMMIT:
        check.ok("official", "repo_commit", f"{state['sha']}（分支 {state['branch']}）")
    else:
        check.fail("official", "repo_commit", STATUS_MISMATCH,
                   f"{state['sha']} != 登记 {OFFICIAL_COMMIT}")
    if state["dirty"]:
        check.fail("official", "repo_clean", STATUS_WARN,
                   "工作区有未提交改动（官方源码应保持 pristine；仅 build/ 允许生成）", required=False)
    else:
        check.ok("official", "repo_clean", "工作区干净")

    pinned_path = repo / PINNED_FILE
    if not pinned_path.is_file():
        check.fail("official", "pinned_file", STATUS_MISSING, pinned_path)
    else:
        tokens = re.findall(r"[0-9a-f]{40}", pinned_path.read_text(encoding="utf-8"))
        pinned = tokens[0] if tokens else ""
        if pinned == POINTCEPT_COMMIT:
            check.ok("official", "pinned_commit_file", f"{PINNED_FILE} -> {pinned}")
        else:
            check.fail("official", "pinned_commit_file", STATUS_MISMATCH,
                       f"{pinned} != 登记 {POINTCEPT_COMMIT}")

    build_script = repo / BUILD_SCRIPT
    check.ok("official", "build_script", BUILD_SCRIPT) if build_script.is_file() else check.fail(
        "official", "build_script", STATUS_MISSING, build_script)

    submodule = repo / "examples" / "Pointcept"
    if not submodule.is_dir():
        check.fail("official", "submodule_examples_pointcept", STATUS_MISSING,
                   f"{submodule}（先 git submodule update --init --recursive）")
        return
    try:
        state = git_head(submodule)
    except ValueError as error:
        check.fail("official", "submodule_git", STATUS_MISMATCH, error)
        return
    if state["sha"] == POINTCEPT_COMMIT:
        check.ok("official", "submodule_commit", f"examples/Pointcept @ {state['sha']}（{POINTCEPT_TAG}）")
    else:
        check.fail("official", "submodule_commit", STATUS_MISMATCH,
                   f"{state['sha']} != PINNED_COMMIT.txt {POINTCEPT_COMMIT}")

    gitmodules = repo / ".gitmodules"
    if gitmodules.is_file() and "examples/Pointcept" in gitmodules.read_text(encoding="utf-8"):
        check.ok("official", "gitmodules", "examples/Pointcept 已登记")
    else:
        check.fail("official", "gitmodules", STATUS_MISMATCH, ".gitmodules 缺 examples/Pointcept")


# ---------------------------------------------------------------------------
# 检查：overlay 构建树
# ---------------------------------------------------------------------------
def check_build(repo, build_dir, check):
    if build_dir is None:
        check.fail("build", "R03_BUILD_DIR", STATUS_MISSING, "未设置（默认 <repo>/build/Pointcept）")
        return
    build_dir = Path(build_dir)
    if not build_dir.is_dir():
        check.fail("build", "build_tree", STATUS_MISSING,
                   f"{build_dir} 不存在：先 bash {BUILD_SCRIPT}（构建失败/未构建都算未就绪）")
        return
    check.ok("build", "build_tree", str(build_dir))
    for rel in (MSC_CONFIG, SEMSEG_CONFIG, "scripts/train.sh", "scripts/test.sh", "tools/train.py", "tools/test.py"):
        target = build_dir / rel
        if target.exists():
            check.ok("build", f"build:{rel}", "存在")
        else:
            check.fail("build", f"build:{rel}", STATUS_MISSING, target)
    # add/ 文件在构建树里是实体拷贝而不是 symlink；examples/Pointcept 里不应出现 overlay 配置
    if (build_dir / SEMSEG_CONFIG).is_file() and not (build_dir / SEMSEG_CONFIG).is_symlink():
        check.ok("build", "overlay_config_materialized", "semseg 配置在构建树中是实体文件（overlay add/ 生效）")
    else:
        check.fail("build", "overlay_config_materialized", STATUS_MISMATCH,
                   "构建树里的 semseg 配置缺失或仍是 symlink")
    if repo is not None:
        pristine = Path(repo) / "examples" / "Pointcept" / SEMSEG_CONFIG
        if pristine.exists():
            check.fail("build", "examples_pristine", STATUS_WARN,
                       "examples/Pointcept 里出现 overlay 配置（sibling-build 模型下应保持 pristine）", required=False)
        else:
            check.ok("build", "examples_pristine", "examples/Pointcept 无 overlay 配置", required=False)


# ---------------------------------------------------------------------------
# 检查：配置超参
# ---------------------------------------------------------------------------
def check_config(build_dir, check):
    if build_dir is None or not Path(build_dir).is_dir():
        check.fail("config", "parse", STATUS_MISSING, "构建树缺失，无法解析配置")
        return {}
    parsed = {}
    for name, rel, expect, sample in (
        ("msc", MSC_CONFIG, MSC_EXPECT, None),
        ("semseg", SEMSEG_CONFIG, SEMSEG_EXPECT, None),
    ):
        path = Path(build_dir) / rel
        if not path.is_file():
            check.fail("config", f"{name}_config", STATUS_MISSING, path)
            continue
        try:
            data = parse_pointcept_config(path)
        except SyntaxError as error:
            check.fail("config", f"{name}_config", STATUS_MISMATCH, f"AST 解析失败：{error}")
            continue
        parsed[name] = data
        check.ok("config", f"{name}_config_sha256", f"{sha256_or_none(path)}")
        for field, want in expect.items():
            if field in ("data_root_is_placeholder", "grid_counts", "aug_transform_count",
                         "criteria_loss_weights", "optimizer", "scheduler"):
                continue
            got = data["flat"].get(field)
            if got == want:
                check.ok("config", f"{name}.{field}", got)
            else:
                check.fail("config", f"{name}.{field}", STATUS_MISMATCH, f"{got!r} != 期望 {want!r}")

    msc = parsed.get("msc")
    if msc:
        opt = msc["calls"].get("optimizer", {})
        if opt.get("type") == "SGD" and abs(float(opt.get("lr", -1)) - 0.08) < 1e-9 \
                and abs(float(opt.get("momentum", -1)) - 0.8) < 1e-9 \
                and abs(float(opt.get("weight_decay", -1)) - 1e-4) < 1e-12 and opt.get("nesterov") is True:
            check.ok("config", "msc.optimizer", "SGD lr=.08 momentum=.8 nesterov WD=1e-4")
        else:
            check.fail("config", "msc.optimizer", STATUS_MISMATCH, opt)
        sch = msc["calls"].get("scheduler", {})
        if sch.get("type") == "OneCycleLR" and abs(float(sch.get("pct_start", -1)) - 0.01) < 1e-9:
            check.ok("config", "msc.scheduler", "OneCycleLR pct_start=.01")
        else:
            check.fail("config", "msc.scheduler", STATUS_MISMATCH, sch)
        if msc["grid_sizes"] == [0.1]:
            check.ok("config", "msc.grid_size", "GridSample 全为 0.1 m（计划/指南写 5 cm，属不一致，见 discrepancies）")
        else:
            check.fail("config", "msc.grid_size", STATUS_MISMATCH, msc["grid_sizes"])
        if "voxel_size=0.1" in msc["text"]:
            check.ok("config", "msc.backbone_voxel", "backbone voxel_size=0.1 m")
        else:
            check.fail("config", "msc.backbone_voxel", STATUS_MISMATCH, "配置文本缺 voxel_size=0.1")
        if "sweeps=10" in msc["text"]:
            check.ok("config", "msc.sweeps", "train.sweeps=10（多帧输入）")
        else:
            check.fail("config", "msc.sweeps", STATUS_MISMATCH, "配置文本缺 sweeps=10")
        model = msc["model"]
        if model.get("type") == "MSC-v1m2-pointcnnpp" and model.get("contrast_weight") == 1 \
                and abs(float(model.get("nce_t", -1)) - 0.4) < 1e-9:
            check.ok("config", "msc.model", "MSC-v1m2-pointcnnpp, nce_t=.4, contrast_weight=1")
        else:
            check.fail("config", "msc.model", STATUS_MISMATCH, model)
        data_root = msc["flat"].get("data_root")
        if isinstance(data_root, str) and data_root.startswith("/path/to/"):
            check.ok("config", "msc.data_root_placeholder", f"{data_root}（需 --options 覆盖）")
        else:
            check.fail("config", "msc.data_root_placeholder", STATUS_WARN, data_root, required=False)

    semseg = parsed.get("semseg")
    if semseg:
        opt = semseg["calls"].get("optimizer", {})
        mismatched = []
        for key, want in SEMSEG_EXPECT["optimizer"].items():
            got = opt.get(key)
            if isinstance(want, float):
                if got is None or abs(float(got) - want) > 1e-12:
                    mismatched.append((key, got, want))
            elif got != want:
                mismatched.append((key, got, want))
        if mismatched:
            check.fail("config", "semseg.optimizer", STATUS_MISMATCH, mismatched)
        else:
            check.ok("config", "semseg.optimizer", "AdamW lr=.0018 WD=.005")
        sch = semseg["calls"].get("scheduler", {})
        mismatched = []
        for key, want in SEMSEG_EXPECT["scheduler"].items():
            got = sch.get(key)
            if isinstance(want, float):
                if got is None or abs(float(got) - want) > 1e-12:
                    mismatched.append((key, got, want))
            elif got != want:
                mismatched.append((key, got, want))
        if mismatched:
            check.fail("config", "semseg.scheduler", STATUS_MISMATCH, mismatched)
        else:
            check.ok("config", "semseg.scheduler", "OneCycleLR pct_start=.05 div10 final100")
        criteria = semseg["criteria"]
        weights = [c.get("loss_weight") for c in criteria]
        types = [c.get("type") for c in criteria]
        if weights == SEMSEG_EXPECT["criteria_loss_weights"] and types == [
                "CrossEntropyLoss", "FocalLoss", "LovaszLoss"]:
            check.ok("config", "semseg.criteria", "CE .35 + Focal .25 + Lovasz .4")
        else:
            check.fail("config", "semseg.criteria", STATUS_MISMATCH, list(zip(types, weights)))
        if semseg["aug_transform_count"] == SEMSEG_EXPECT["aug_transform_count"]:
            check.ok("config", "semseg.aug_transform_count",
                     f"{semseg['aug_transform_count']} 项（5 scale + 5 scale×RandomFlip(p=1)）"
                     "；docs/05 写 15，按配置实际为 10，见 discrepancies")
        else:
            check.fail("config", "semseg.aug_transform_count", STATUS_MISMATCH,
                       f"{semseg['aug_transform_count']} != {SEMSEG_EXPECT['aug_transform_count']}")
        grid_counts = {}
        for value in semseg["grid_sizes"]:
            grid_counts[value] = grid_counts.get(value, 0) + 1
        if {(k, v) for k, v in grid_counts.items()} == SEMSEG_EXPECT["grid_counts"]:
            check.ok("config", "semseg.grid_sizes", f"{grid_counts}（train/val 0.05、inverse 0.025、test voxelize 0.05）")
        else:
            check.fail("config", "semseg.grid_sizes", STATUS_MISMATCH, grid_counts)
        for needle, label in (
            ("use_class_balanced_sampler=True", "class-balanced sampler"),
            ("cache/class_indices_nuscenes", "sampler cache_dir"),
        ):
            if needle in semseg["text"]:
                check.ok("config", f"semseg.{label}", needle)
            else:
                check.fail("config", f"semseg.{label}", STATUS_MISMATCH, f"配置文本缺 {needle!r}")
        # semseg 配置未显式写 sweeps → 依赖 NuScenesDataset 默认 sweeps=10（pinned nuscenes.py）
        if "sweeps" not in semseg["text"]:
            check.ok("config", "semseg.sweeps", "未覆盖 sweeps → NuScenesDataset 默认 10（读 10sweeps info PKL）")
        else:
            check.fail("config", "semseg.sweeps", STATUS_WARN,
                       "配置出现 sweeps 字样，需确认实际 sweeps 数", required=False)
        if "bf16" in semseg["text"].lower():
            check.fail("config", "semseg.amp", STATUS_WARN,
                       "配置出现 bf16 字样（实际 enable_amp=True + 默认 amp_dtype=float16 → FP16）", required=False)
        else:
            check.ok("config", "semseg.amp", "enable_amp=True，默认 amp_dtype=float16（FP16 + GradScaler）")
    return parsed


# ---------------------------------------------------------------------------
# 检查：数据
# ---------------------------------------------------------------------------
def check_data(data_root, check, deep=False):
    if data_root is None:
        check.fail("data", "R03_NUSCENES_PROCESSED", STATUS_MISSING,
                   "未设置（需含 raw/ 与 info/nuscenes_infos_10sweeps_*.pkl）")
        return
    data_root = Path(data_root)
    if not data_root.is_dir():
        check.fail("data", "data_root", STATUS_MISSING, data_root)
        return
    check.ok("data", "data_root", str(data_root))
    raw = data_root / "raw"
    if raw.exists():
        check.ok("data", "raw", f"{raw}（symlink={raw.is_symlink()}）")
    else:
        check.fail("data", "raw", STATUS_MISSING, raw)
    info = data_root / "info"
    if not info.is_dir():
        check.fail("data", "info_dir", STATUS_MISSING, info)
        return
    for name in DATA_INFO_FILES:
        path = info / name
        if path.is_file():
            size = path.stat().st_size
            check.ok("data", f"info:{name}", f"{size / 2**30:.1f} GiB")
        else:
            check.fail("data", f"info:{name}", STATUS_MISSING,
                       f"{path}（preprocess_nuscenes_info.py --max_sweeps 10 未跑或缺失）")
    if deep:
        import pickle

        for name in DATA_INFO_FILES[:2]:
            path = info / name
            if not path.is_file():
                continue
            try:
                with path.open("rb") as stream:
                    entries = pickle.load(stream)
                check.ok("data", f"info_count:{name}", f"{len(entries)} 帧")
            except Exception as error:  # 大文件读取失败只记录，不阻塞
                check.fail("data", f"info_count:{name}", STATUS_WARN, type(error).__name__, required=False)


# ---------------------------------------------------------------------------
# 检查：权重、环境、GPU
# ---------------------------------------------------------------------------
def check_weights(weights_dir, check, hash_weights=False):
    weights_dir = Path(weights_dir)
    if not weights_dir.is_dir():
        check.fail("weights", "weights_dir", STATUS_PENDING,
                   f"{weights_dir} 不存在：按 protocol.json 的 gdown 命令手工下载后放入", required=False)
    for item in WEIGHTS:
        path = weights_dir / item["name"]
        if path.is_file():
            size = path.stat().st_size
            detail = f"{size / 2**20:.1f} MiB"
            if hash_weights:
                digest = sha256_or_none(path)
                detail += f" sha256={digest}"
                if item["sha256"] and digest != item["sha256"]:
                    check.fail("weights", item["name"], STATUS_MISMATCH, f"sha256 不符：{digest}")
                    continue
            else:
                detail += "（--hash-weights 可计算 SHA256 后回填 protocol.json）"
            check.ok("weights", item["name"], detail, required=False)
        else:
            check.fail("weights", item["name"], STATUS_PENDING,
                       f"未下载：{item['remote']}（{item['role']}）", required=False)


def check_environment(args, check):
    env = collect_environment()
    check.ok("env", "python", env.get("python"))
    check.ok("env", "platform", env.get("platform"))
    version = env.get("python", "")
    if version.startswith("3.10"):
        check.ok("env", "python_3.10", version)
    else:
        check.fail("env", "python_3.10", STATUS_WARN,
                   f"{version}（官方指南为 3.10；不在 3.10 时自定义 CUDA 扩展/依赖版本需重核）", required=False)
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    check.ok("env", "conda_env", conda_env or "未在 conda 环境（CONDA_DEFAULT_ENV 未设置）")
    if args.conda_env and conda_env != args.conda_env:
        check.fail("env", "independent_env", STATUS_MISMATCH,
                   f"当前 {conda_env!r} != 期望独立环境 {args.conda_env!r}；不得在现有 DITR 环境中安装")
    elif args.conda_env:
        check.ok("env", "independent_env", f"独立环境 {conda_env}")
    if conda_env and "ditr" in conda_env.lower():
        check.fail("env", "not_ditr_env", STATUS_BLOCKED,
                   f"当前环境 {conda_env!r} 疑似 DITR 环境：计划 §2 R03 要求独立环境，禁止改动现有 DITR 环境")

    if env.get("torch"):
        check.ok("env", "torch", env.get("torch"))
        check.ok("env", "torch_cuda", env.get("cuda"))
        if env.get("devices"):
            check.ok("env", "devices", env["devices"])
        else:
            check.fail("env", "devices", STATUS_WARN, "torch.cuda 不可用（需在 GPU 机器上准备）", required=False)
    else:
        check.fail("env", "torch", STATUS_PENDING,
                   f"未安装/不可导入（{env.get('torch_error')}）：按 01_environment.md 建独立环境", required=False)

    for module, label in (
        ("internals", "pointelligence internals.*"),
        ("extensions.sparse_engines_cuda", "sparse_engines_cuda"),
    ):
        try:
            __import__(module)
            check.ok("env", f"import:{label}", "可导入")
        except Exception as error:
            check.fail("env", f"import:{label}", STATUS_PENDING,
                       f"{type(error).__name__}: 需在官方仓库 pip install -e .（TORCH_CUDA_ARCH_LIST=9.0+PTX）", required=False)

    code, out, err = run("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                         "--format=csv,noheader")
    if code == 0 and out:
        check.ok("gpu", "nvidia-smi", "; ".join(out.splitlines()))
    else:
        check.fail("gpu", "nvidia-smi", STATUS_WARN, (err or "nvidia-smi 不可用")[:200], required=False)
    if args.gpus:
        check.ok("gpu", "expected_gpus", str(args.gpus))


def check_h800_risk(check):
    """H800 自定义算子兼容性：官方未在 H800 验证（计划 §2 R03 要求先验证）。"""
    check.fail(
        "blockers", "h800_custom_ops", STATUS_BLOCKED,
        "自定义 CUDA 算子（internals.*/sparse_engines_cuda）与 Triton 内核未在 H800 实测；"
        "官方仅在 H100 SXM/A100/RTX5880 Ada 验证。准备阶段必须先在独立环境跑官方 unittest + 一次真实前反向 smoke，失败即阻塞。",
        required=False,
    )
    check.fail(
        "blockers", "reference_weights_sha256", STATUS_BLOCKED,
        "作者 Google Drive 权重无公布 SHA256：下载后必须计算并回填 protocol.json / provenance.json（见 blockers B2）。",
        required=False,
    )
    check.fail(
        "blockers", "tta_aug_count", STATUS_BLOCKED,
        "TTA 增强数：pinned 配置为 10 项，docs/05 与计划写 15；首次 test 需从日志确认实际 fragment 数后更新（B3）。",
        required=False,
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="R03 PointCNN++ 准备核对（只读、离线可跑）")
    parser.add_argument("--dry-run", action="store_true", help="缺仓库/数据也打印清单并以 0 退出")
    parser.add_argument("--repo", default=os.environ.get("R03_POINTELLIGENCE_DIR"))
    parser.add_argument("--build-dir", default=os.environ.get("R03_BUILD_DIR"))
    parser.add_argument("--data-root", default=os.environ.get("R03_NUSCENES_PROCESSED"))
    parser.add_argument("--weights-dir", default=os.environ.get("R03_WEIGHTS_DIR",
                                                               str(PACKAGE_DIR / "weights")))
    parser.add_argument("--conda-env", default=os.environ.get("R03_CONDA_ENV", "pcnnpp"))
    parser.add_argument("--gpus", default=os.environ.get("R03_NPROC", "2"))
    parser.add_argument("--hash-weights", action="store_true", help="对在场权重大文件计算 SHA256（慢）")
    parser.add_argument("--deep-data", action="store_true", help="读取 info pkl 统计帧数（慢、占内存）")
    parser.add_argument("--json-out", default=str(PACKAGE_DIR / "provenance.json"))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    repo = Path(args.repo).expanduser() if args.repo else None
    build_dir = Path(args.build_dir).expanduser() if args.build_dir else (
        (repo / "build" / "Pointcept") if repo else None)
    check = Checklist()

    check_official(repo, check)
    check_build(repo, build_dir, check)
    configs = check_config(build_dir, check)
    check_data(args.data_root, check, deep=args.deep_data)
    check_weights(args.weights_dir, check, hash_weights=args.hash_weights)
    check_environment(args, check)
    check_h800_risk(check)

    print("R03 PointCNN++ 复现准备检查清单")
    print(f"官方仓库：{OFFICIAL_REPO} @ {OFFICIAL_COMMIT}")
    print(f"Pointcept 子模块 pin：{POINTCEPT_COMMIT}（{POINTCEPT_TAG}）")
    print(f"overlay 构建：{BUILD_SCRIPT} -> {build_dir if build_dir else '<未解析>'}")
    print(f"数据目录：{args.data_root or '<未设置 R03_NUSCENES_PROCESSED>'}")
    print(f"权重目录：{args.weights_dir}")
    for line in check.render():
        print(line)

    counts = check.counts()
    failures = check.failures()
    print("\n[summary] " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    if failures:
        print(f"[summary] required 失败 {len(failures)} 项：")
        for item in failures:
            print(f"  - [{item['group']}] {item['key']}: {item['detail']}")
    else:
        print("[summary] 全部 required 检查通过")

    payload = {
        "stage": "prepare",
        "dry_run": bool(args.dry_run),
        "official": {
            "repo": OFFICIAL_REPO,
            "commit": OFFICIAL_COMMIT,
            "pointcept_commit": POINTCEPT_COMMIT,
            "pointcept_tag": POINTCEPT_TAG,
        },
        "paths": {
            "repo": str(repo) if repo else None,
            "build_dir": str(build_dir) if build_dir else None,
            "data_root": args.data_root,
            "weights_dir": args.weights_dir,
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "expected_conda_env": args.conda_env,
            "gpus": args.gpus,
        },
        "configs": {
            "msc": {
                "epoch": configs.get("msc", {}).get("flat", {}).get("epoch"),
                "batch_size": configs.get("msc", {}).get("flat", {}).get("batch_size"),
                "grid_sizes": configs.get("msc", {}).get("grid_sizes"),
                "optimizer": configs.get("msc", {}).get("calls", {}).get("optimizer"),
            },
            "semseg": {
                "epoch": configs.get("semseg", {}).get("flat", {}).get("epoch"),
                "batch_size": configs.get("semseg", {}).get("flat", {}).get("batch_size"),
                "grid_sizes": configs.get("semseg", {}).get("grid_sizes"),
                "aug_transform_count": configs.get("semseg", {}).get("aug_transform_count"),
                "optimizer": configs.get("semseg", {}).get("calls", {}).get("optimizer"),
            },
        },
        "data": {
            "info_files_present": {
                name: (Path(args.data_root) / "info" / name).is_file()
                for name in DATA_INFO_FILES
            } if args.data_root and Path(args.data_root).is_dir() else {},
        },
        "weights": [
            {
                "name": item["name"],
                "remote": item["remote"],
                "sha256": item["sha256"],
                "local": str(Path(args.weights_dir) / item["name"]),
                "present": (Path(args.weights_dir) / item["name"]).is_file(),
            }
            for item in WEIGHTS
        ],
        "checklist": check.flat(),
        "blockers": [
            item for item in check.flat()
            if item["status"] in (STATUS_BLOCKED, STATUS_PENDING, STATUS_WARN)
        ],
        "counts": counts,
    }
    out = Path(args.json_out)
    write_json(out, payload)
    print(f"\n[write] {out}")

    if args.dry_run:
        print("[dry-run] 已打印清单并写出 provenance.json；不下载、不训练、不修改官方仓库。")
        return 0
    if failures:
        print("[error] required 检查失败，未就绪（见上）。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
