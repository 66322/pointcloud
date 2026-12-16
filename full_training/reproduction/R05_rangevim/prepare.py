#!/usr/bin/env python3
"""R05 RangeViM：复现前检查（离线，不下载权重、不训练、不改官方仓库）。

两个用法：

1) 核对（服务器上入队前跑，本机离线也能跑，只是把缺失项登记为 blocker）::

       python prepare.py --dry-run --strict --out runs/prepare --json

   核对固定 commit、作者配置关键值、作者代码关键实现（确认 ``--pretrained_model`` 真加载、
   AdamW/WD/FP16/warmup 语义、KNN 后处理入口）、nuScenes 关键帧清单、ImageNet 预训练权重、
   独立环境的 mamba-ssm / selective_scan_cuda。全部只读，唯一写入是 ``--out`` 下的
   ``provenance.json``。

2) 生成项目侧配置覆盖（只改协议表里登记过的键，并打印差异）::

       python prepare.py --emit-config --out runs/configs --batch-size 12

离线依赖：标准库 + 可选 PyYAML（读配置）/ torch（读权重头、报 GPU 能力）。没有就降级为
warn，不猜值、不填 0。

退出码：0 正常（非 strict 时长 blocker 也算正常）；2 有 blocker 且给了 ``--strict``；
1 用法/内部错误。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


PKG_DIR = Path(__file__).resolve().parent
REPRO_ROOT = PKG_DIR.parent
sys.path.insert(0, str(REPRO_ROOT))

from _shared import (  # noqa: E402  （延迟到路径注入之后）
    collect_environment,
    git_head,
    record,
    require_pinned,
    sha256_file,
)

ID = "R05"
PAPER = "RangeViM, KES 2026"
REPO_URL = "https://github.com/winprn/rangevim"
# git ls-remote https://github.com/winprn/rangevim HEAD（2026-12-15）
PINNED_COMMIT = "3c6deb7f12c7e8787793c5a87f0c9299f5ba876e"

CONFIG_REL = "config/nusc/config_nusc_tinyvim_full.yaml"
INFO_JSON_REL = "dataset/nuScenes/nuscenes_lidar_n_label_data_info.json"
TRAIN_PY_REL = "train.py"
MAIN_PY_REL = "main.py"

DEFAULT_REPO = "/home/jovyan/zzx/pointcloud_repro/RangeViM"
DEFAULT_DATA = "/home/jovyan/zzx/pointcloud_data/nuScenes"
DEFAULT_OUT = str(PKG_DIR / "runs")
# configs/paths.local.json（本项目既有约定，见仓库根 configs/paths.server.example.json）
PATHS_KEYS = {
    "repo": ("rangevim_root", "repo_root"),
    "data": ("nuScenes_root", "nuscenes_root", "data_root"),
    "pretrained": ("tinyvim_weight", "tinyvim_imagenet_weight"),
}

EXPECTED_FRAMES = {"train": 28130, "val": 6019}  # 计划 §0 的 nuScenes v1.0-trainval 关键帧

# 作者 YAML 中与协议有关的键（点分路径 -> 期望值）。来源：
# https://github.com/winprn/rangevim/blob/<commit>/config/nusc/config_nusc_tinyvim_full.yaml
EXPECTED_CONFIG = {
    "data.dataset": "nuScenes",
    "data.n_classes": 17,               # 16 类 + 1 ignore
    "data.has_label": True,
    "training.val_frequency": 1,
    "training.n_epochs": 120,
    "training.warmup_epochs": 10,
    "training.batch_size": 6,           # 每卡；作者 4 卡 => 全局 24
    "training.batch_size_val": 1,
    "training.lr": 0.0003,
    "training.min_lr": 0.00004,
    "training.loss.focal_loss.weight": 1.0,
    "training.loss.lovasz_loss.weight": 1.0,
    "training.loss.boundary_loss.weight": 0.0,
    "training.loss.aux_loss.weight": 0.0,
    "training.save_epochs_at": [],
    "model.vit_backbone": "tinyvim_base",
    "model.in_channels": 5,
    "model.image_size": [32, 2048],
    "model.window_size": [32, 2048],
    "model.train_full_image": True,
    "model.use_sliding_window": False,
    "decoder": "fpn",
    "point_postproc": "knn",
    "knn_search": 7,
    "knn_k": 5,
    "knn_sigma": 1.0,
    "knn_cutoff": 1.0,
    "range_aug": True,
    "use_fp16": True,
}

# 作者代码里与协议有关的实现断言（固定 commit 上应存在的片段）。
CODE_CHECKS = [
    (TRAIN_PY_REL, [
        ("weight_decay=0.01", "AdamW weight_decay=0.01"),
        ("torch.cuda.amp.GradScaler", "FP16 GradScaler"),
        ("warmup_steps=self.settings.warmup_epochs * len(self.train_loader)",
         "warmup 以 epoch 计（warmup_epochs * len(train_loader) 步）"),
        ("max_steps=len(self.train_loader) * (self.settings.n_epochs - self.settings.warmup_epochs)",
         "cosine 以 (n_epochs - warmup_epochs) 计"),
        ("self.fp16_scaler.scale(total_loss).backward()", "AMP 反传路径"),
        ("nn.parallel.DistributedDataParallel", "DDP 包装"),
        ("torch.nn.SyncBatchNorm.convert_sync_batchnorm", "DDP 下 SyncBN"),
        ("unproj_argmax = self.knn_post(", "KNN 后处理还原到点"),
        ("self.metrics_3d.addBatch(unproj_argmax, sem_label)", "点级 mIoU 用 KNN 结果"),
        ("self.metrics.addBatch(argmax, input_label)", "像素级 mIoU 未过 KNN"),
    ]),
    (MAIN_PY_REL, [
        ("pretrained_path=pretrained_path", "build_rangevit_model 接收预训练路径"),
        ("pretrained_path=self.settings.pretrained_model", "--pretrained_model 进入建模"),
        ("'--pretrained_model'", "CLI 暴露 --pretrained_model"),
    ]),
    ("models/rangevit.py", [
        ("Loading pretrained parameters from", "加载预训练权重时有日志"),
        ("strict=False", "预训练权重 strict=False（必须靠日志核对实际加载）"),
        ("'encoder.model.' + key", "TinyViM 权重加 encoder.model. 前缀"),
        ("encoder.model.patch_embed.0.c.weight", "TinyViM 首层卷积键名"),
        ("Adapting TinyViM first conv", "3->5 通道适配日志"),
    ]),
    ("dataset/preprocess/projection.py", [
        ("order = np.argsort(depth)[::-1]", "按深度降序写入 => 同像素保留最近点"),
        ("proj_idx[proj_y, proj_x] = indices", "proj_idx 存最近点索引（其余点被覆盖）"),
    ]),
    ("utils/metrics/iou_eval.py", [
        ("conf[self.ignore] = 0", "mIoU 忽略类 0"),
        ("iou_mean = (intersection[self.include] / union[self.include]).mean()",
         "mIoU = 16 个 include 类的均值"),
    ]),
    ("utils/optim/warmup_lr.py", [
        ("toptim.CyclicLR", "线性 warmup"),
        ("toptim.CosineAnnealingLR", "warmup 后 cosine 到 min_lr"),
    ]),
]

SMOKE = [
    "python -c \"import torch, selective_scan_cuda; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(0))\"",
    "python -c \"import mamba_ssm, timm; print('mamba_ssm', mamba_ssm.__version__, 'timm', timm.__version__)\"",
    "# 官方自带的单帧前向/显存探针（合成张量，不需要权重，不训练）",
    "python tools/profile_metrics.py config/nusc/config_nusc_tinyvim_full.yaml "
    "--device cuda --amp --validation_style --batch_size 1 --warmup 5 --iters 5 --json",
    "# 有作者权重后：1 帧验证（只验证真实前向 + KNN 后处理链路）",
    "python main.py config/nusc/config_nusc_tinyvim_full.yaml --data_root <NUSC> "
    "--save_path <smoke_dir> --checkpoint <best_miou_model.pth> --val_only",
]


# ---------------------------------------------------------------- 报告 ----------
class Report:
    def __init__(self):
        self.rows = []

    def add(self, cid, ok, detail, severity="blocker", cmd=None):
        self.rows.append({
            "id": cid,
            "ok": bool(ok),
            "severity": "info" if ok else severity,
            "detail": detail,
            "cmd": cmd,
        })
        return ok

    def info(self, cid, detail, cmd=None):
        return self.add(cid, True, detail, cmd=cmd)

    def warn(self, cid, detail, cmd=None):
        return self.add(cid, False, detail, severity="warn", cmd=cmd)

    def blocker(self, cid, detail, cmd=None):
        return self.add(cid, False, detail, severity="blocker", cmd=cmd)

    @property
    def blockers(self):
        return [r for r in self.rows if not r["ok"] and r["severity"] == "blocker"]

    @property
    def warnings(self):
        return [r for r in self.rows if not r["ok"] and r["severity"] == "warn"]

    def print(self):
        mark = {"blocker": "[BLOCK]", "warn": "[ WARN]", "info": "[ INFO]"}
        for r in self.rows:
            head = "[  OK ]" if r["ok"] else mark[r["severity"]]
            print("{} {}".format(head, r["detail"]))
            if r["cmd"] and not r["ok"]:
                print("         -> {}".format(r["cmd"]))


# ------------------------------------------------------------ 路径解析 ----------
def load_paths_config(path):
    """读 ``configs/paths.local.json``（可选）；解析失败只警告，不中断。"""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def resolve(kind, cli_value, env_name, paths_cfg):
    if cli_value:
        return cli_value, "--" + kind
    if os.environ.get(env_name):
        return os.environ[env_name], "env:" + env_name
    for key in PATHS_KEYS.get(kind, ()):
        if paths_cfg.get(key):
            return str(paths_cfg[key]), "paths.json:" + key
    return "", "unset"


# -------------------------------------------------------------- 各项检查 ----------
def read_text(path):
    """读文本：容忍 BOM（Windows 侧编辑/生成的 JSON、YAML 常见），不静默改内容。"""
    return Path(path).read_text(encoding="utf-8-sig", errors="replace")


def yaml_load(path):
    try:
        import yaml  # noqa: WPS433
    except ModuleNotFoundError:
        return None, "未安装 PyYAML，无法解析 YAML"
    try:
        return yaml.safe_load(read_text(path)), None
    except Exception as error:  # 语法错误等
        return None, "YAML 解析失败：{}".format(error)


def yaml_dump(obj, path):
    import yaml  # 调用方保证可用

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def flatten(node, prefix=""):
    out = {}
    if isinstance(node, dict):
        for key, value in node.items():
            out.update(flatten(value, "{}.{}".format(prefix, key) if prefix else str(key)))
    else:
        out[prefix] = node
    return out


def diff_keys(left, right):
    a, b = flatten(left), flatten(right)
    keys = set(a) | set(b)
    return sorted(k for k in keys if a.get(k, "<absent>") != b.get(k, "<absent>"))


def check_repository(repo, report):
    if not repo:
        report.blocker("repo.path", "未提供官方仓库路径（--repo / RANGEVIM_ROOT / paths.json）",
                       "git clone {} {}".format(REPO_URL, DEFAULT_REPO))
        return None
    repo = Path(repo)
    if not repo.is_dir():
        report.blocker("repo.path", "官方仓库目录不存在：{}".format(repo),
                       "git clone {} {}".format(REPO_URL, repo))
        return None
    report.info("repo.path", "官方仓库：{}".format(repo))
    try:
        state = require_pinned(repo, PINNED_COMMIT, allow_dirty=False)
        report.info("repo.commit", "commit = {}（{}，工作区干净）".format(state["sha"], state["branch"]))
    except Exception as error:
        report.blocker("repo.commit", "官方仓库 commit/工作区核对失败：{}".format(error),
                       "git -C {0} fetch --all && git -C {0} checkout {1}".format(repo, PINNED_COMMIT))
    return repo


def check_config(repo, report):
    if repo is None:
        report.blocker("config.file", "无仓库，无法核对作者配置", "先 clone 官方仓库")
        return None, None
    cfg_path = Path(repo) / CONFIG_REL
    if not cfg_path.is_file():
        report.blocker("config.file", "作者配置缺失：{}".format(cfg_path))
        return None, None
    digest = sha256_file(cfg_path)
    report.info("config.file", "作者配置存在：{}（sha256 {}）".format(CONFIG_REL, digest[:16]))
    cfg, error = yaml_load(cfg_path)
    if cfg is None:
        report.warn("config.parse", error)
        return None, digest
    flat = flatten(cfg)
    bad = []
    for key, expect in EXPECTED_CONFIG.items():
        actual = flat.get(key, "<absent>")
        if actual != expect:
            bad.append("{}={!r}（期望 {!r}）".format(key, actual, expect))
    if bad:
        report.blocker("config.values", "作者配置与计划/README 不一致：" + "；".join(bad))
    else:
        report.info("config.values", "作者配置 {} 个协议键与登记值一致".format(len(EXPECTED_CONFIG)))
    mlflow = (cfg.get("mlflow") or {}).get("enable")
    if mlflow:
        report.warn(
            "config.mlflow",
            "作者配置启用 MLflow 且 tracking_uri 指向远程 {}；离线服务器会尝试联网/超时，"
            "run.sh 用 --emit-config 生成只关掉 mlflow.enable 的本地副本".format(
                (cfg.get("mlflow") or {}).get("tracking_uri")))
    data_root = (cfg.get("data") or {}).get("data_root")
    report.info("config.data_root",
                "作者配置 data_root={!r}（仓库内相对路径，运行时必须用 --data_root 覆盖）".format(data_root))
    return cfg, digest


def check_code(repo, report):
    if repo is None:
        report.blocker("code.check", "无仓库，无法核对作者实现", "先 clone 官方仓库")
        return
    total = 0
    missing = []
    for rel, items in CODE_CHECKS:
        path = Path(repo) / rel
        if not path.is_file():
            missing.append("{}（文件缺失）".format(rel))
            continue
        text = read_text(path)
        for needle, label in items:
            total += 1
            if needle not in text:
                missing.append("{} :: {}".format(rel, label))
    if missing:
        report.blocker("code.check", "以下协议实现断言未命中（可能 commit 不符）：" + "；".join(missing))
    else:
        report.info("code.check", "{} 条协议实现断言全部命中（入口/DDP/AdamW+WD0.01/FP16/warmup/KNN/指标）".format(total))


def check_pretrained(path, report, torch_module=None):
    """ImageNet TinyViM 权重：存在性 + SHA + 键名（证明 --pretrained_model 真能匹配）。"""
    if not path:
        report.blocker(
            "weights.tinyvim",
            "未提供 TinyViM ImageNet 权重（--pretrained / TINYVIM_WEIGHT）。"
            "注：作者 README 指向的 https://github.com/Zhangour24/TinyViM 2026-12-15 访问 404，"
            "权重来源/SHA 未取得",
            "向作者索取权重后：python prepare.py --dry-run --pretrained <path>")
        return {}
    weights = Path(path)
    if not weights.is_file():
        report.blocker("weights.tinyvim", "预训练权重不存在：{}".format(weights))
        return {}
    digest = sha256_file(weights)
    report.info("weights.tinyvim", "预训练权重 {}（{} 字节，sha256 {}）".format(
        weights.name, weights.stat().st_size, digest))
    if torch_module is None:
        report.warn("weights.keys", "未安装 torch，跳过权重键名核对（只登记了 SHA）")
        return {"path": str(weights), "sha256": digest, "keys_checked": False}
    try:
        payload = torch_module.load(str(weights), map_location="cpu", weights_only=False)
    except Exception as error:
        report.warn("weights.keys", "torch.load 失败：{}".format(error))
        return {"path": str(weights), "sha256": digest, "keys_checked": False}
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    elif isinstance(payload, dict) and "model" in payload:
        payload = payload["model"]
    if not isinstance(payload, dict):
        report.warn("weights.keys", "权重不是 state_dict 形式的 dict，无法核对键名")
        return {"path": str(weights), "sha256": digest, "keys_checked": False}
    keys = list(payload.keys())
    first_conv = [k for k in keys if k.endswith("patch_embed.0.c.weight")]
    branches = []
    if "model" in keys:
        branches.append("含 'model' 分支键")
    if any(k.startswith("encoder.model.") for k in keys):
        branches.append("已是 encoder.model.* 前缀")
    if any(k.startswith("backbone.") for k in keys):
        branches.append("含 backbone.* 前缀")
    detail = "键数 {}".format(len(keys))
    if first_conv:
        shape = getattr(payload[first_conv[0]], "shape", None)
        channels = shape[1] if shape and len(shape) > 1 else None
        detail += "；{} 输入通道 {}".format(first_conv[0], channels)
        if channels not in (3, 5):
            report.warn("weights.keys", "首层卷积输入通道异常：{}".format(channels))
        else:
            report.info("weights.keys", detail + "（TinyViM 键名匹配，load 时 3->5 适配）")
    else:
        report.warn("weights.keys",
                    detail + "；未找到 patch_embed.0.c.weight，需人工确认是否为 TinyViM ImageNet 权重")
    matched = bool(first_conv)
    report.warn(
        "weights.load_strictfalse",
        "models/rangevit.py 用 load_state_dict(strict=False)，缺键会静默跳过："
        "训练/评测日志必须出现 'Loading pretrained parameters from' + "
        "'Adapting TinyViM first conv: 3 → 5 channels'，并记录 _IncompatibleKeys 的 "
        "missing/unexpected 数量",
        "grep -nE 'Loading pretrained|Adapting TinyViM|_IncompatibleKeys|missing_keys' <run>/log/console.log")
    return {"path": str(weights), "sha256": digest, "keys_checked": matched,
            "n_keys": len(keys), "branches": branches}


def check_data(repo, data_root, report):
    if not data_root:
        report.blocker("data.root", "未提供 nuScenes 根目录（--data-root / NUSC_ROOT / paths.json）")
        return
    root = Path(data_root)
    if not root.is_dir():
        report.blocker("data.root", "nuScenes 根目录不存在：{}".format(root))
        return
    report.info("data.root", "nuScenes 根目录：{}".format(root))
    if repo is None:
        report.blocker("data.list", "无仓库，无法读取自带的帧清单 JSON")
        return
    info_path = Path(repo) / INFO_JSON_REL
    if not info_path.is_file():
        report.blocker("data.list", "作者自带帧清单缺失：{}".format(info_path))
        return
    try:
        payload = json.loads(read_text(info_path))
    except ValueError as error:
        report.blocker("data.list", "帧清单 JSON 解析失败：{}".format(error))
        return
    version = "v1.0-trainval"
    if version not in payload:
        report.blocker("data.list", "帧清单没有 {} 版本（只有 {}）".format(version, sorted(payload)))
        return
    for split, expected in EXPECTED_FRAMES.items():
        lidar, labels = payload[version][split]
        if len(lidar) != expected or len(labels) != expected:
            report.warn("data.count.{}".format(split),
                        "{} 帧数 lidar={} labels={}（计划预期 {}）".format(
                            split, len(lidar), len(labels), expected))
        else:
            report.info("data.count.{}".format(split), "{} 帧数 {}（与计划一致）".format(split, len(lidar)))
        for label, rel in (("lidar", lidar[0]), ("lidar_last", lidar[-1]), ("label", labels[0])):
            target = root / rel
            if not target.is_file():
                report.blocker("data.file.{}.{}".format(split, label),
                               "缺文件：{}".format(target))
                break
        else:
            report.info("data.file.{}".format(split),
                        "首/尾帧点云与首帧 lidarseg 存在（例：{}）".format(lidar[0]))
    mapping = payload.get("general_to_segmentation_index") or {}
    try:
        mapping = {int(k): v for k, v in mapping.items()}
    except (TypeError, ValueError):
        mapping = {}
    if mapping:
        values = sorted(mapping.values())
        if sorted(mapping) == list(range(17)) and values == list(range(17)) and mapping[0] == 0:
            report.info("data.label_map", "内置标签映射是 0..16 上的置换且 0->0（16 类 + ignore）")
        else:
            report.warn("data.label_map",
                        "内置标签映射不是 0..16 的置换：keys={} values={}".format(
                            sorted(mapping)[:5], values[:5]))
    else:
        report.warn("data.label_map", "帧清单里没有 general_to_segmentation_index，需人工核对标签映射")


def check_environment(report):
    env = collect_environment()
    report.info("env.python", "python {} / {}".format(env.get("python"), env.get("platform")))
    torch_module = None
    try:
        import torch  # noqa: WPS433
        torch_module = torch
    except ModuleNotFoundError:
        report.blocker("env.torch", "未安装 torch（作者要求 torch 2.5.0+cu121 / CUDA 12.1）",
                       "python -m pip install torch==2.5.0+cu121 torchvision==0.20.0+cu121 "
                       "--index-url https://download.pytorch.org/whl/cu121")
    if torch_module is not None:
        report.info("env.torch", "torch {} / cuda {} / cudnn {}".format(
            torch_module.__version__, torch_module.version.cuda, env.get("cudnn")))
        if not torch_module.cuda.is_available():
            report.blocker("env.cuda", "torch.cuda 不可用（无法入队训练）")
        else:
            caps = [torch_module.cuda.get_device_capability(i)
                    for i in range(torch_module.cuda.device_count())]
            names = env.get("devices") or []
            report.info("env.gpu", "GPU {} 能力 {}".format(names, caps))
            if any(cap[0] >= 9 for cap in caps):
                report.warn(
                    "env.hopper",
                    "检测到 Hopper（H800, sm_90）而作者只在 CUDA 12.1/WSL/A100 上验证过："
                    "mamba-ssm==2.3.0 与 selective_scan_cuda 必须按 sm_90 重新编译，"
                    "本轮未在 H800 实测",
                    "按 protocol.json smoke 命令先做单帧前向，再入队")
    for module, label, severity in (
        ("mamba_ssm", "mamba-ssm（TinyViM 状态空间算子）", "blocker"),
        ("selective_scan_cuda", "selective_scan_cuda（CUDA 扩展）", "blocker"),
        ("timm", "timm", "warn"),
        ("nuscenes", "nuscenes-devkit", "warn"),
    ):
        try:
            mod = __import__(module)
        except Exception as error:  # ImportError 及扩展加载失败
            detail = "缺少/无法导入 {}：{}".format(label, type(error).__name__)
            if severity == "blocker":
                report.blocker("env.{}".format(module), detail,
                               "python -m pip install mamba-ssm==2.3.0 --no-build-isolation"
                               if module == "mamba_ssm" else
                               "python -c \"import selective_scan_cuda\"  # 失败则按作者 README 重装 mamba-ssm")
            else:
                report.warn("env.{}".format(module), detail)
            continue
        version = getattr(mod, "__version__", None)
        report.info("env.{}".format(module), "{} 可用{}".format(
            label, "（version {}）".format(version) if version else ""))
    return torch_module


def derived_numbers(nproc, batch, frames=EXPECTED_FRAMES["train"], epochs=120, warmup=10):
    """按作者 train.py 的 DDP + drop_last 语义推算更新数（DistributedSampler 会补到可整除）。"""
    per_rank = int(math.ceil(frames / float(nproc)))
    steps = per_rank // batch
    return {
        "nproc": nproc,
        "batch_per_gpu": batch,
        "global_batch": nproc * batch,
        "frames_per_rank": per_rank,
        "steps_per_epoch": steps,
        "updates_total": steps * epochs,
        "samples_per_epoch": steps * nproc * batch,
        "warmup_steps": warmup * steps,
        "cosine_t_max": steps * (epochs - warmup),
        "author_reference": {"nproc": 4, "batch_per_gpu": 6, "global_batch": 24,
                             "steps_per_epoch": (int(math.ceil(28130 / 4.0)) // 6),
                             "updates_total": (int(math.ceil(28130 / 4.0)) // 6) * 120},
    }


def report_protocol(report, nproc, batch, seed):
    for label, np_, bs in (("项目默认", nproc, batch), ("作者协议", 4, 6)):
        d = derived_numbers(np_, bs)
        report.info(
            "protocol.{}_{}".format(np_, bs),
            "{}：{} 卡 × 每卡 {}（全局 {}），每 epoch {} 次更新，120 轮共 {} 次更新，"
            "warmup {} 步，cosine T_max {}，每 epoch 见到 {} 帧".format(
                label, d["nproc"], d["batch_per_gpu"], d["global_batch"], d["steps_per_epoch"],
                d["updates_total"], d["warmup_steps"], d["cosine_t_max"], d["samples_per_epoch"]))
    report.info("protocol.seed", "seed={}（作者配置无 seed；main.py argparse 默认 1，项目中作为登记值）".format(seed))
    report.info("protocol.lr_schedule",
                "LR 0.0003、min_lr 0.00004、warmup 10 epoch 线性升到峰值后 cosine 衰减；"
                "AdamW + weight_decay 0.01（train.py 硬编码）")


# ------------------------------------------------------------ emit-config ------
def emit_config(repo, out_dir, batch_size, keep_mlflow):
    """从作者配置派生项目侧副本：只改登记过的键，并返回 diff 与路径。"""
    cfg_path = Path(repo) / CONFIG_REL
    cfg, error = yaml_load(cfg_path)
    if cfg is None:
        raise SystemExit("无法读取作者配置：{}".format(error))
    overlay = {}
    if not keep_mlflow:
        overlay["mlflow.enable"] = False
    if batch_size != EXPECTED_CONFIG["training.batch_size"]:
        overlay["training.batch_size"] = batch_size
    derived = json.loads(json.dumps(cfg))
    for dotted, value in overlay.items():
        node = derived
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    actual_diff = diff_keys(cfg, derived)
    if actual_diff != sorted(overlay):
        raise SystemExit("派生配置的差异集合 {} 与登记的覆盖键 {} 不一致".format(
            actual_diff, sorted(overlay)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (Path(CONFIG_REL).stem + ".local.yaml")
    yaml_dump(derived, out_path)
    print("已生成项目侧配置：{}".format(out_path))
    print("相对作者配置的差异（仅这些键）：{}".format(", ".join(
        "{}: {!r} -> {!r}".format(k, flatten(cfg).get(k), flatten(derived).get(k))
        for k in actual_diff)))
    return out_path, actual_diff


# ---------------------------------------------------------------- main ---------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="R05 RangeViM 复现前检查 / 生成项目侧配置（离线）")
    parser.add_argument("--dry-run", action="store_true", help="只核对，不下载、不训练")
    parser.add_argument("--strict", action="store_true", help="有 blocker 时退出码 2")
    parser.add_argument("--json", action="store_true", help="把报告以 JSON 打到 stdout")
    parser.add_argument("--repo", default=None, help="官方仓库路径")
    parser.add_argument("--data-root", default=None, help="nuScenes v1.0-trainval 根目录")
    parser.add_argument("--pretrained", default=None, help="TinyViM ImageNet 权重文件")
    parser.add_argument("--paths", default=None, help="可选 paths.local.json（取 rangevim_root 等）")
    parser.add_argument("--out", default=None,
                        help="写入 provenance.json / 生成配置的目录（默认 {}）".format(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=1, help="登记的随机种子（作者未公布，默认 main.py 的 1）")
    parser.add_argument("--nproc", type=int, default=2, help="项目侧 GPU 数（默认 2×H800）")
    parser.add_argument("--batch-size", type=int, default=12,
                        help="项目侧每卡 batch（默认 12 => 全局 24，与作者一致）")
    parser.add_argument("--emit-config", action="store_true",
                        help="生成只改登记键的作者配置副本（需要 PyYAML + 官方仓库）")
    parser.add_argument("--keep-mlflow", action="store_true", help="emit-config 时保留作者 MLflow 开关")
    args = parser.parse_args(argv)

    if not args.dry_run and not args.emit_config:
        parser.error("需要 --dry-run 或 --emit-config 之一")

    paths_cfg = load_paths_config(args.paths)
    repo, repo_src = resolve("repo", args.repo, "RANGEVIM_ROOT", paths_cfg)
    data_root, data_src = resolve("data", args.data_root, "NUSC_ROOT", paths_cfg)
    pretrained, pretrained_src = resolve("pretrained", args.pretrained, "TINYVIM_WEIGHT", paths_cfg)
    out_dir = Path(args.out or DEFAULT_OUT)

    if args.emit_config:
        if not repo:
            raise SystemExit("--emit-config 需要官方仓库：--repo / RANGEVIM_ROOT / paths.json")
        out_path, diff = emit_config(repo, out_dir, args.batch_size, args.keep_mlflow)
        return 0

    report = Report()
    report.info("paths.repo", "repo={}（来源 {}）".format(repo or "<未设置>", repo_src))
    report.info("paths.data", "data_root={}（来源 {}）".format(data_root or "<未设置>", data_src))
    report.info("paths.pretrained", "pretrained={}（来源 {}）".format(pretrained or "<未设置>", pretrained_src))

    repo_path = check_repository(repo, report)
    author_cfg, cfg_sha = check_config(repo_path, report)
    check_code(repo_path, report)
    check_data(repo_path, data_root, report)
    torch_module = check_environment(report)
    weights_info = check_pretrained(pretrained, report, torch_module)
    report_protocol(report, args.nproc, args.batch_size, args.seed)
    report.info("smoke", "入队前先在授权 GPU 上跑单帧前向/算子导入（见 protocol.json smoke）")

    ok = not report.blockers
    if args.json:
        print(json.dumps({
            "id": ID,
            "ok": ok,
            "n_blockers": len(report.blockers),
            "n_warnings": len(report.warnings),
            "checks": report.rows,
            "protocol": derived_numbers(args.nproc, args.batch_size),
            "smoke": SMOKE,
        }, ensure_ascii=False, indent=1))
    else:
        print("=" * 78)
        print("{} {} — 复现前检查（离线）".format(ID, PAPER))
        print("=" * 78)
        report.print()
        print("-" * 78)
        print("结论：{} 个 blocker，{} 个 warn{}".format(
            len(report.blockers), len(report.warnings),
            "" if ok else "（见上；服务器上按 -> 命令补齐）"))

    if args.out:
        try:
            head = git_head(repo_path) if repo_path else None
        except Exception:  # 目录存在但不是 git 检出
            head = None
        record(
            out_dir,
            package={
                "id": ID,
                "paper": PAPER,
                "prepare": "R05_rangevim/prepare.py --dry-run",
                "protocol_json": str(PKG_DIR / "protocol.json"),
            },
            repository={
                "url": REPO_URL,
                "pinned_commit": PINNED_COMMIT,
                "path": str(repo_path) if repo_path else None,
                "head": head,
            },
            config={
                "author": CONFIG_REL,
                "author_sha256": cfg_sha,
                "author_values": {k: flatten(author_cfg).get(k) for k in EXPECTED_CONFIG}
                if author_cfg else None,
            },
            weights={"pretrained_tinyvim": weights_info},
            protocol=derived_numbers(args.nproc, args.batch_size),
            checks={
                "ok": ok,
                "n_blockers": len(report.blockers),
                "blockers": [r["detail"] for r in report.blockers],
                "warnings": [r["detail"] for r in report.warnings],
            },
            paths={"repo_source": repo_src, "data_source": data_src,
                   "pretrained_source": pretrained_src},
        )
        print("provenance 已写入：{}".format(out_dir / "provenance.json"))

    if args.strict and not ok:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
