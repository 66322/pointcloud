#!/usr/bin/env python
"""R04 VaViT：只读核对官方检出、配置超参、数据/信息文件、权重与环境。

约束（计划 §2 R04 / §7）：
- 只读官方仓库；不写、不改、不下载权重、不训练；
- 离线可跑（`--dry-run` 在缺仓库/缺数据时也打印完整清单并以 0 退出）；
- 数值全部来自 pinned commit 的真实代码/配置，不猜；
- 结果写 `<包>/provenance.json`（复用 `_shared.provenance`）。

用法：
    python prepare.py --dry-run
    python prepare.py --repo /path/VaViT --data-root /datasets/nuscenes
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR.parent))
from _shared import collect_environment, git_head, sha256_file, write_json  # noqa: E402

OFFICIAL_REPO = "https://github.com/valeoai/VaViT"
OFFICIAL_COMMIT = "8eddcd054954ff3b88d48acb572b651bfd876686"
CONFIG_REL = "configs/nuscenes/VaViT_B-drop_0.3.yaml"
WEIGHT_URL = "https://github.com/valeoai/VaViT/releases/download/v0.1.0/nuscenes.tgz"
WEIGHT_SIZE = 637386490
INFO_TAR_URL = "https://github.com/valeoai/WaffleIron/files/10294733/info_datasets.tar.gz"
INFO_TAR_SIZE = 1665024

# configs/nuscenes/VaViT_B-drop_0.3.yaml 的期望值（pinned commit）
CONFIG_EXPECT = {
    "embedding": {
        "input_feat": ["intensity", "xyz", "radius"],
        "voxel_size": 0.1,
        "neighbors": 16,
        "cin": 5,
        "chidden": 128,
        "num_layers": 4,
    },
    "vit": {"dim": 768, "depth": 12, "num_heads": 12, "expansion": 4.0, "drop_prob": 0.3, "bev_size": 0.5},
    "merge_head": {"chidden": 128, "cout": 128},
    "classif": {"nb_class": 16},
    "dataloader": {"batch_size": 8, "num_workers": 16},
    "loss": {"lovasz": 1.0},
    "optim": {"lr": 0.001, "weight_decay": 0.003},
    "scheduler": {"min_lr": 0.0, "max_epoch": 45, "epoch_warmup": 4},
}

TRAIN_PY_MARKERS = (
    ("--multiprocessing-distributed", "多卡入口"),
    ("--restart", "评测加载权重"),
    ("--eval", "评测 last/best"),
    ("--fp16", "FP16 可选"),
    ("--seed", "seed 参数（默认 None）"),
    ('args.batch_size = int(config["dataloader"]["batch_size"] / ngpus_per_node)', "DDP 每卡 batch = int(全局/ngpus)"),
    ("SyncBatchNorm.convert_sync_batchnorm", "DDP SyncBN"),
    ("find_unused_parameters=True", "DDP find_unused_parameters"),
    ("one_epoch(training=False)", "评测单次 val pass"),
)

TRAINER_PY_MARKERS = (
    ("ckpt_last.pth", "保存末轮权重"),
    ("ckpt_best.pth", "保存最佳权重"),
    ("upsample", "预测恢复到原始点数"),
    ("best_miou", "按 val mIoU 选模"),
    ("dtype = torch.float16 if fp16 else torch.bfloat16", "默认 BF16（fp16=False→bf16）"),
)

DATASET_PY_MARKERS = (
    ("assert len(self) == 28130", "训练帧数断言 28130"),
    ("assert len(self) == 6019", "验证帧数断言 6019"),
    ("list_files_nuscenes.npz", "info：帧清单"),
    ("mapping_class_index_nuscenes.npy", "info：类别映射"),
    ("labels = labels - 1", "标签 -1（类别 0 置 255 忽略）"),
    ("driveable_surface", "16 类名"),
)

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
    def __init__(self):
        self.items = []

    def add(self, group, key, status, detail, required=True):
        self.items.append(dict(group=group, key=key, status=status, detail=str(detail), required=required))

    def ok(self, group, key, detail="", required=True):
        self.add(group, key, STATUS_OK, detail, required)

    def fail(self, group, key, status, detail, required=True):
        self.add(group, key, status, detail, required)

    def render(self):
        lines, group = [], None
        for item in self.items:
            if item["group"] != group:
                group = item["group"]
                lines.append(f"\n[{group}]")
            lines.append(f"  {ICON.get(item['status'], item['status'])} {item['key']}: {item['detail']}")
        return lines

    def failures(self):
        return [i for i in self.items if i["required"] and i["status"] != STATUS_OK]

    def counts(self):
        out = {}
        for item in self.items:
            out[item["status"]] = out.get(item["status"], 0) + 1
        return out


def run(*args):
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True, check=False)
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def sha256_or_none(path):
    try:
        return sha256_file(path)
    except OSError as error:
        return f"sha256_error:{error}"


def read_text(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def check_markers(text, markers, group, prefix, check):
    for needle, label in markers:
        if needle in text:
            check.ok(group, f"{prefix}{label}", needle)
        else:
            check.fail(group, f"{prefix}{label}", STATUS_MISMATCH, f"源码中未找到 {needle!r}（版本/入口可能变了）")


# ---------------------------------------------------------------------------
def check_repo(repo, check):
    if repo is None:
        check.fail("official", "R04_VAVIT_DIR", STATUS_MISSING,
                   "未设置（git clone https://github.com/valeoai/VaViT 后导出该变量）")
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
        check.fail("official", "repo_commit", STATUS_MISMATCH, f"{state['sha']} != 登记 {OFFICIAL_COMMIT}")
    if state["dirty"]:
        check.fail("official", "repo_clean", STATUS_WARN,
                   "工作区有未提交改动（应在 pristine 检出上复现；info 文件由官方 tar 解压属预期改动，需登记）", required=False)
    else:
        check.ok("official", "repo_clean", "工作区干净")
    for rel in ("train.py", CONFIG_REL, "utils/trainer.py", "datasets/nuscenes.py", "vavit/segmenter.py"):
        path = repo / rel
        if path.is_file():
            check.ok("official", f"file:{rel}", f"{path.stat().st_size} B")
        else:
            check.fail("official", f"file:{rel}", STATUS_MISSING, path)


def check_config(repo, check):
    """解析官方 YAML，逐项比对（PyYAML 必需；官方环境用 pyaml 提供 yaml）。"""
    if repo is None or not (Path(repo) / CONFIG_REL).is_file():
        check.fail("config", "parse", STATUS_MISSING, "仓库/配置缺失，无法解析")
        return {}
    path = Path(repo) / CONFIG_REL
    try:
        import yaml  # pyaml 提供同名模块
    except Exception as error:
        check.fail("config", "yaml", STATUS_PENDING, f"{type(error).__name__}: 需在目标环境 pip install pyaml", required=False)
        return {}
    try:
        config = yaml.safe_load(read_text(path))
    except Exception as error:
        check.fail("config", "parse", STATUS_MISMATCH, f"YAML 解析失败：{error}")
        return {}
    check.ok("config", "sha256", sha256_or_none(path))
    check.ok("config", "file", f"{CONFIG_REL}")
    for section, expected in CONFIG_EXPECT.items():
        actual = config.get(section)
        if not isinstance(actual, dict):
            check.fail("config", f"{section}", STATUS_MISMATCH, f"缺 section 或类型不符：{actual!r}")
            continue
        for key, want in expected.items():
            got = actual.get(key)
            same = got == want
            if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
                same = abs(float(got) - want) < 1e-12
            if same:
                check.ok("config", f"{section}.{key}", got)
            else:
                check.fail("config", f"{section}.{key}", STATUS_MISMATCH, f"{got!r} != 期望 {want!r}")
    # 增强配置（列表结构单独比对）
    aug = config.get("augmentations") or {}
    expected_aug = {
        "rotation": [[2, 6]],
        "flip": [[0, 1], [4, 5]],
        "scale": [[0, 1, 2], [4, 5, 6, 7], 0.1],
        "pillarmix": [7.5, 3, 8],
    }
    for key, want in expected_aug.items():
        got = aug.get(key)
        if got == want:
            check.ok("config", f"augmentations.{key}", got)
        else:
            check.fail("config", f"augmentations.{key}", STATUS_MISMATCH, f"{got!r} != 期望 {want!r}")
    if "instance_cutmix" in aug:
        check.fail("config", "augmentations.instance_cutmix", STATUS_WARN,
                   "配置出现 instance_cutmix（nuScenes 代码断言不支持）", required=False)
    else:
        check.ok("config", "augmentations.instance_cutmix", "未启用（nuScenes 不支持）")
    return config


def check_sources(repo, check):
    if repo is None:
        return
    repo = Path(repo)
    for rel, markers in (
        ("train.py", TRAIN_PY_MARKERS),
        ("utils/trainer.py", TRAINER_PY_MARKERS),
        ("datasets/nuscenes.py", DATASET_PY_MARKERS),
    ):
        path = repo / rel
        if not path.is_file():
            continue
        check_markers(read_text(path), markers, "source", f"{rel}::", check)
    # 明确核对：训练/eval 无 TTA 路径（避免擅自加 TTA）
    for rel in ("train.py", "utils/trainer.py"):
        text = read_text(repo / rel).lower()
        if "tta" in text or "test-time augmentation" in text:
            check.fail("source", f"{rel}::no_tta", STATUS_WARN,
                       "源码出现 tta 字样，需人工确认是否官方 TTA（README 未提供）", required=False)
        else:
            check.ok("source", f"{rel}::no_tta", "无 TTA 代码路径", required=False)


def check_info_files(repo, check, deep=False):
    if repo is None:
        return {}
    repo = Path(repo)
    files = {
        "list_files_nuscenes.npz": repo / "datasets" / "list_files_nuscenes.npz",
        "mapping_class_index_nuscenes.npy": repo / "datasets" / "mapping_class_index_nuscenes.npy",
    }
    present = {}
    for name, path in files.items():
        present[name] = path.is_file()
        if path.is_file():
            check.ok("info", name, f"{path}（{path.stat().st_size} B）")
        else:
            check.fail("info", name, STATUS_MISSING,
                       f"{path}；先 wget {INFO_TAR_URL}（{INFO_TAR_SIZE} B）并解压，确认落在 VaViT/datasets/")
    if deep and present.get("list_files_nuscenes.npz"):
        try:
            import numpy as np

            data = np.load(files["list_files_nuscenes.npz"])
            counts = {key: int(len(data[key])) for key in data.files}
            check.ok("info", "list_files_nuscenes::counts", counts)
            if counts.get("train") != 28130 or counts.get("val") != 6019:
                check.fail("info", "list_files_nuscenes::counts", STATUS_MISMATCH,
                           f"期望 train=28130 val=6019，实际 {counts}")
        except Exception as error:
            check.fail("info", "list_files_nuscenes::counts", STATUS_WARN, type(error).__name__, required=False)
    return present


def check_data(data_root, check, deep=False):
    if data_root is None:
        check.fail("data", "NUSCENES_RAW", STATUS_MISSING,
                   "未设置（--path_dataset 指向含 v1.0-trainval/ 与 lidarseg/ 的 nuScenes 根）")
        return
    data_root = Path(data_root)
    if not data_root.is_dir():
        check.fail("data", "data_root", STATUS_MISSING, data_root)
        return
    check.ok("data", "data_root", str(data_root))
    meta = data_root / "v1.0-trainval"
    if meta.is_dir():
        for name in ("sample.json", "scene.json", "sample_data.json"):
            path = meta / name
            if path.is_file():
                check.ok("data", f"v1.0-trainval/{name}", f"{path.stat().st_size} B")
            else:
                check.fail("data", f"v1.0-trainval/{name}", STATUS_MISSING, path)
    else:
        check.fail("data", "v1.0-trainval", STATUS_MISSING, meta)
    lidarseg = data_root / "lidarseg"
    if lidarseg.is_dir():
        check.ok("data", "lidarseg", str(lidarseg))
        if deep:
            count = 0
            for _ in os.scandir(lidarseg):
                count += 1
            check.ok("data", "lidarseg::entries", count)
    else:
        check.fail("data", "lidarseg", STATUS_MISSING, f"{lidarseg}（nuScenes-lidarseg-all-v1.0 解压后应为顶层 lidarseg/ 目录）")
    for optional in ("samples/LIDAR_TOP", "sweeps"):
        path = data_root / optional
        if path.exists():
            check.ok("data", optional, "存在", required=False)
        else:
            check.fail("data", optional, STATUS_WARN, f"{path} 缺失（若信息 npz 指向该路径则会读取失败）", required=False)


def check_weights(author_run_dir, check, hash_weights=False):
    author_run_dir = Path(author_run_dir)
    check.ok("weights", "expected_source", f"{WEIGHT_URL}（{WEIGHT_SIZE / 2**20:.1f} MiB，HEAD 已核对大小）", required=False)
    check.ok("weights", "sha256_published", "作者未公布 SHA256 → 首次下载后计算回填 protocol.json（blocker B1）", required=False)
    if not author_run_dir.is_dir():
        check.fail("weights", "author_run_dir", STATUS_PENDING,
                   f"{author_run_dir} 不存在：解压 nuscenes.tgz 后把 checkpoints/<dataset>/<config>/*.pth 复制进来", required=False)
        return
    for name in ("ckpt_last.pth", "ckpt_best.pth"):
        path = author_run_dir / name
        if path.is_file():
            detail = f"{path.stat().st_size / 2**20:.1f} MiB"
            if hash_weights:
                detail += f" sha256={sha256_or_none(path)}"
            check.ok("weights", name, detail, required=False)
        else:
            check.fail("weights", name, STATUS_PENDING,
                       f"{path} 缺失（作者权重 last/best 复评需要）", required=False)


def check_environment(args, check):
    env = collect_environment()
    check.ok("env", "python", env.get("python"))
    check.ok("env", "platform", env.get("platform"))
    check.ok("env", "torch", env.get("torch") or f"未安装（{env.get('torch_error')}）", required=bool(env.get("torch")))
    if env.get("torch"):
        version = str(env.get("torch"))
        if version.startswith("2.5.1"):
            check.ok("env", "torch_2.5.1", version)
        else:
            check.fail("env", "torch_2.5.1", STATUS_WARN,
                       f"{version} != README 的 2.5.1（torch.amp.autocast/GradScaler API 兼容性需重核）", required=False)
        cuda = str(env.get("cuda"))
        check.ok("env", "torch_cuda", cuda)
        if not cuda.startswith("12.4"):
            check.fail("env", "torch_cuda_12.4", STATUS_WARN, f"{cuda} != README 的 12.4（wheel 版本差异，记录即可）", required=False)
        if env.get("devices"):
            check.ok("env", "devices", env["devices"])
            try:
                import torch

                if torch.cuda.is_available():
                    support = torch.cuda.is_bf16_supported()
                    if support:
                        check.ok("env", "bf16_support", "torch.cuda.is_bf16_supported() = True")
                    else:
                        check.fail("env", "bf16_support", STATUS_BLOCKED,
                                   "设备不支持 BF16，而官方默认 BF16 训练（不改协议前提下需换卡或确认 --fp16）")
            except Exception as error:
                check.fail("env", "bf16_support", STATUS_WARN, type(error).__name__, required=False)
        else:
            check.fail("env", "devices", STATUS_WARN, "torch.cuda 不可用（需在 GPU 机器上准备）", required=False)

    for module in ("yaml", "tqdm", "scipy", "tensorboard"):
        try:
            __import__(module)
            check.ok("env", f"import:{module}", "可导入", required=False)
        except Exception as error:
            check.fail("env", f"import:{module}", STATUS_PENDING,
                       f"{type(error).__name__}: 按 README pip install pyaml tqdm scipy tensorboard", required=False)

    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    check.ok("env", "conda_env", conda_env or "未在 conda 环境（CONDA_DEFAULT_ENV 未设置）")
    if args.conda_env and conda_env != args.conda_env:
        check.fail("env", "independent_env", STATUS_MISMATCH,
                   f"当前 {conda_env!r} != 期望独立环境 {args.conda_env!r}；不得复用/改动现有 DITR 环境")
    elif args.conda_env:
        check.ok("env", "independent_env", f"独立环境 {conda_env}")
    if conda_env and "ditr" in conda_env.lower():
        check.fail("env", "not_ditr_env", STATUS_BLOCKED,
                   f"当前环境 {conda_env!r} 疑似 DITR 环境：本论文需独立环境，禁止改动现有 DITR 环境")

    code, out, err = run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    if code == 0 and out:
        check.ok("gpu", "nvidia-smi", "; ".join(out.splitlines()))
    else:
        check.fail("gpu", "nvidia-smi", STATUS_WARN, (err or "nvidia-smi 不可用")[:200], required=False)
    return env


def check_launch_semantics(args, check):
    """DDP 每卡 batch = int(8/ngpus)；2 卡→4；单卡 --gpu 0→8。"""
    try:
        nproc = int(args.nproc)
    except ValueError:
        check.fail("launch", "R04_NPROC", STATUS_MISMATCH, args.nproc)
        return {}
    flag = args.launch_flag or "--gpu 0"
    ddp = "multiprocessing-distributed" in flag
    per_gpu = int(8 / nproc) if ddp else 8
    global_batch = per_gpu * (nproc if ddp else 1)
    detail = (f"flag={flag!r} nproc={nproc} → 每卡 {per_gpu}、全局 {global_batch}")
    if global_batch == 8 and per_gpu >= 1:
        check.ok("launch", "batch_semantics", detail)
    else:
        check.fail("launch", "batch_semantics", STATUS_MISMATCH,
                   f"{detail}（全局 batch 应保持 8；nproc>8 时 int(8/nproc)=0 不可用）")
    if "--gpu" in flag and ddp:
        check.fail("launch", "launch_flag", STATUS_MISMATCH, "--gpu 与 --multiprocessing-distributed 不能同用")
    if nproc > 1 and not ddp:
        check.fail("launch", "launch_flag", STATUS_WARN,
                   f"R04_NPROC={nproc} 但 flag 未启用 DDP；单卡入口下只会用 1 卡", required=False)
    steps = 28130 // 8
    check.ok("launch", "steps", f"每 epoch {steps} 次更新，总计 {steps * 45}；warmup {4 * steps} 步")
    return {"nproc": nproc, "ddp": ddp, "per_gpu_batch": per_gpu, "global_batch": global_batch,
            "updates_per_epoch": steps, "total_updates": steps * 45}


def check_risks(check):
    check.fail("blockers", "weight_sha256", STATUS_BLOCKED,
               "作者 nuscenes.tgz 无公布 SHA256（大小 %d B 已核对）；解压后目录层级/文件名需确认（B1）" % WEIGHT_SIZE,
               required=False)
    check.fail("blockers", "h800_bf16", STATUS_BLOCKED,
               "H800 上 torch 2.5.1+cu124 BF16 训练与 2 卡 DDP 显存/耗时未实测；45 轮完整训练时长未知（B2）",
               required=False)
    check.fail("blockers", "seed", STATUS_BLOCKED,
               "作者未公布全局 seed（train.py 默认 None）；是否显式传 --seed 需用户决策（B3）",
               required=False)
    check.fail("blockers", "info_layout", STATUS_BLOCKED,
               "info_datasets.tar.gz 解压后文件是否落在 datasets/（代码读取路径）需实测确认（B4）", required=False)


# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="R04 VaViT 准备核对（只读、离线可跑）")
    parser.add_argument("--dry-run", action="store_true", help="缺仓库/数据也打印清单并以 0 退出")
    parser.add_argument("--repo", default=os.environ.get("R04_VAVIT_DIR"))
    parser.add_argument("--data-root", default=os.environ.get("NUSCENES_RAW"))
    parser.add_argument("--author-run-dir", default=os.environ.get(
        "R04_AUTHOR_RUN_DIR", str(PACKAGE_DIR / "runs" / "author_release")))
    parser.add_argument("--nproc", default=os.environ.get("R04_NPROC"))
    parser.add_argument("--launch-flag", default=os.environ.get("R04_LAUNCH_FLAG", "--gpu 0"))
    parser.add_argument("--conda-env", default=os.environ.get("R04_CONDA_ENV", "vavit"))
    parser.add_argument("--hash-weights", action="store_true", help="对在场权重计算 SHA256（慢）")
    parser.add_argument("--deep-data", action="store_true", help="读取 info npz / 统计 lidarseg 文件数（慢）")
    parser.add_argument("--json-out", default=str(PACKAGE_DIR / "provenance.json"))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.nproc is None:
        # 未显式指定时按启动参数推断：单卡入口 → 1；DDP → 2（本机卡数）
        args.nproc = "1" if "--gpu" in args.launch_flag else "2"
    repo = Path(args.repo).expanduser() if args.repo else None
    check = Checklist()

    check_repo(repo, check)
    config = check_config(repo, check)
    check_sources(repo, check)
    info_present = check_info_files(repo, check, deep=args.deep_data)
    check_data(args.data_root, check, deep=args.deep_data)
    check_weights(args.author_run_dir, check, hash_weights=args.hash_weights)
    env = check_environment(args, check)
    launch = check_launch_semantics(args, check)
    check_risks(check)

    print("R04 VaViT 复现准备检查清单")
    print(f"官方仓库：{OFFICIAL_REPO} @ {OFFICIAL_COMMIT}")
    print(f"配置文件：{CONFIG_REL}")
    print(f"数据根（--path_dataset）：{args.data_root or '<未设置 NUSCENES_RAW>'}")
    print(f"作者权重目录：{args.author_run_dir}")
    print(f"启动参数：{args.launch_flag!r}（R04_NPROC={args.nproc}）")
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
        "official": {"repo": OFFICIAL_REPO, "commit": OFFICIAL_COMMIT, "config": CONFIG_REL},
        "paths": {
            "repo": str(repo) if repo else None,
            "data_root": args.data_root,
            "author_run_dir": args.author_run_dir,
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "expected_conda_env": args.conda_env,
            "launch_flag": args.launch_flag,
        },
        "config": config,
        "config_sha256": sha256_or_none(Path(repo) / CONFIG_REL) if repo and (Path(repo) / CONFIG_REL).is_file() else None,
        "info_files": info_present,
        "launch_semantics": launch,
        "weights": {
            "remote": WEIGHT_URL,
            "size_bytes": WEIGHT_SIZE,
            "sha256": None,
            "expected_local": [str(Path(args.author_run_dir) / "ckpt_last.pth"),
                               str(Path(args.author_run_dir) / "ckpt_best.pth")],
        },
        "environment": env,
        "checklist": check.items,
        "blockers": [i for i in check.items if i["status"] in (STATUS_BLOCKED, STATUS_PENDING, STATUS_WARN)],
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
