#!/usr/bin/env python3
"""R06 GeoID：复现前检查（离线，不下载、不训练、不改官方仓库）。

两个用法：

1) 核对（入队前；本机离线也能跑，只是把缺失项登记为 blocker）::

       python prepare.py --dry-run --strict --stage source --out runs/prepare --json
       python prepare.py --dry-run --strict --stage adapt  --out runs/prepare_adapt --json

   核对固定 commit、作者源训练/适应配置关键值、作者代码关键实现（400k 步不被改写成轮、
   从零训练、Adam+CE、TTA 不读验证真值、每组合重置权重、BN 冻结）、nuScenes infos/lidarseg、
   nuScenes-C 目录、`nusc_index.pkl`、以及**作者旧环境（Py3.8/CUDA11.1/MinkowskiEngine 0.5.4）
   在 H800(sm_90) 上的兼容性**。

2) 生成项目侧配置副本（只改登记过的键，并打印差异）::

       python prepare.py --emit-config eval  --ckpt <nusc_source.ckpt> --out runs/configs
       python prepare.py --emit-config adapt --ckpt <nusc_source.ckpt> --out runs/configs \
              --corr-type fog --corr-level light

离线依赖：标准库 + 可选 PyYAML（读配置）/ torch（报 GPU 能力）。没有就降级为 warn，不猜值。

退出码：0 正常（非 strict 时 blocker 也正常）；2 有 blocker 且 `--strict`；1 用法/内部错误。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPRO_ROOT = PKG_DIR.parent
sys.path.insert(0, str(REPRO_ROOT))

from _shared import (  # noqa: E402
    collect_environment,
    git_head,
    record,
    require_pinned,
    sha256_file,
)

ID = "R06"
PAPER = "GeoID, CVPR 2026"
REPO_URL = "https://github.com/hskim617/GeoID"
# git ls-remote https://github.com/hskim617/GeoID HEAD（2026-12-15）
PINNED_COMMIT = "55b117f8788efe435d1236b9684d1bec9317b05d"

CONFIG_REL = "configs/geoid/config_train_nusc_source.yaml"
ADAPT_CONFIG_REL = "configs/geoid/config_adapt_n2c.yaml"
ENTRY_REL = "main_geoid.py"
ENTRY_ADAPT_REL = "main_geoid_corr.py"
RUN_REL = "run_train_nusc.sh"
RUN_ADAPT_REL = "run_adapt_nusc.sh"
LABEL_REL = "configs/label_mapping/nuscenes.yaml"
LABEL_C_REL = "configs/label_mapping/nuscenes-c.yaml"

DEFAULT_REPO = "/home/jovyan/zzx/pointcloud_repro/GeoID"
DEFAULT_DATA = "/home/jovyan/zzx/pointcloud_data/nuScenes"
DEFAULT_DATA_C = "/home/jovyan/zzx/pointcloud_data/nuScenes-C"
DEFAULT_OUT = str(PKG_DIR / "runs")
PATHS_KEYS = {
    "repo": ("geoid_root", "repo_root"),
    "data": ("nuScenes_root", "nuscenes_root", "data_root"),
    "data_c": ("nuScenes_C_root", "nuscenes_c_root"),
}

EXPECTED_FRAMES = {"train": 28130, "val": 6019}
CORR_TYPES = ["crosstalk", "beam_missing", "cross_sensor", "fog",
              "incomplete_echo", "motion_blur", "snow", "wet_ground"]
CORR_LEVELS = ["light", "moderate", "heavy"]

# 作者源训练配置的关键值（点分路径 -> 期望值）
EXPECTED_SOURCE = {
    "model.name": "MinkUNet34_geoid",
    "model.in_feat_size": 1,
    "model.out_classes": 16,
    "dataset_nuScenes.data_path": "./data/nuScenes",
    "dataset_nuScenes.ignore_label": 0,
    "dataset_nuScenes.label_mapping": "./configs/label_mapping/nuscenes.yaml",
    "dataset_nuScenes.voxel_size": 0.2,
    "dataset_nuScenes.beam": 32,
    "dataset_nuScenes.fov": [-30.67, 10.67],
    "dataset_nuScenes.max_volume_space": [50.0, 50.0, 3],
    "dataset_nuScenes.min_volume_space": [-50.0, -50.0, -5],
    "train_dataloader.batch_size": 4,
    "train_dataloader.shuffle": True,
    "train_dataloader.num_workers": 8,
    "train_dataloader.drop_last": True,
    "val_dataloader.batch_size": 1,
    "geoid_params.use_geoid": True,
    "geoid_params.geoid_type": "frame",
    "geoid_params.geoid_configure_type": "axis",
    "geoid_params.geoid_p": 0.0,
    "geoid_params.min_dist": 1,
    "geoid_params.max_dist": 3,
    "train_params.max_steps": 400000,
    "train_params.learning_rate": 0.01,
    "train_params.criterion": "cross_entropy",
    "train_params.use_pretrained": False,
    "train_params.pretrained_ckpt_path": None,
    "generalization_params.source": "nuscenes",
    "generalization_params.target": ["nuscenes"],
    "generalization_params.use_ref": True,
    "generalization_params.use_instance": False,
    "exp_params.exp_name": "ExpGeoID",
    "exp_params.log_freq": 500,
}

# nuScenes-C 适应配置的关键值（TTA 子集；源训练不读这些）
EXPECTED_ADAPT = {
    "model.name": "MinkUNet34_geoid",
    "model.in_feat_size": 1,
    "model.out_classes": 16,
    "dataset_nuScenes_C.data_path": "./data/nuScenes-C/nuScenes-C",
    "dataset_nuScenes_C.data_path_orig": "./data/nuScenes",
    "dataset_nuScenes_C.voxel_size": 0.2,
    "tta_geoid_params.geoid_type": "point",
    "tta_geoid_params.geoid_configure_type": "axis",
    "tta_geoid_params.geoid_p": 0.0,
    "tta_geoid_params.min_dist": 1,
    "tta_geoid_params.max_dist": 3,
    "test_time_adaptation_params.target": "nuscenes_c",
    "test_time_adaptation_params.test_only": False,
    "test_time_adaptation_params.test_time_adaptation": True,
    "test_time_adaptation_params.online": True,
    "test_time_adaptation_params.disable_bn_adaptation": True,
    "test_time_adaptation_params.batch_size_tta": 1,
    "test_time_adaptation_params.inner_batch_size_tta": 2,
    "test_time_adaptation_params.learning_rate_tta": 0.001,
    "test_time_adaptation_params.weight_decay_tta": 0.0,
    "test_time_adaptation_params.grad_steps": 1,
    "test_time_adaptation_params.apply_noise_mask": True,
    "test_time_adaptation_params.noise_threshold": 0.5,
    "test_time_adaptation_params.threshold_margin_orig": 0.3,
    "test_time_adaptation_params.threshold_margin_noise": 0.3,
    "test_time_adaptation_params.bidirection_mask": True,
    "test_time_adaptation_params.corr_type_list": CORR_TYPES,
    "test_time_adaptation_params.corr_level_list": CORR_LEVELS,
}

# 只在真正读过文件的条目上做子串断言（没读过的文件只查存在性，避免假 blocker）
CODE_CHECKS = [
    (RUN_REL, [
        ("python main_geoid.py", "官方源训练入口"),
        ("--config " + CONFIG_REL, "源训练配置"),
        ("--savedir logs", "日志目录"),
    ]),
    (RUN_ADAPT_REL, [
        ("python main_geoid_corr.py", "官方适应入口"),
        ("--config " + ADAPT_CONFIG_REL, "适应配置"),
        ("--tta", "适应模式开关"),
    ]),
    (ENTRY_REL, [
        ("max_steps=cfg.train_params.max_steps", "400k 步由配置驱动（不是轮数）"),
        ("gpus=1", "单卡训练（非 DDP）"),
        ("check_val_every_n_epoch=1", "每 epoch 验证"),
        ("num_sanity_val_steps=0", "不做 sanity 验证"),
        ("monitor=f'valid/mIoU/{source_name}'", "按源域验证 mIoU 选模"),
        ("save_top_k=3", "保存 top-3"),
        ("save_last=True", "保存 last"),
    ]),
    ("pipeline/exp.py", [
        ("optim.Adam(list(self.model.parameters())", "优化器是 Adam（不是 AdamW/SGD）"),
        ("lr=self.train_params.learning_rate", "LR 直接取自配置，无 scheduler"),
        ("nn.CrossEntropyLoss(ignore_index=-1)", "CE + ignore -1"),
        ("self.criterion(preds, labels-1)", "标签 0=ignore 用 -1 语义"),
    ]),
    ("pipeline/exp_geoid.py", [
        ("self.criterion_cls = nn.BCEWithLogitsLoss()", "GeoID 判别头 BCE"),
        ("labels = labels.repeat(2)", "原始/加噪两份视图"),
        ("ME.MinkowskiPruning", "只保留原始+原始点"),
        ("noise_generator_random_configure", "合成离群点"),
        ("geoid_configure_type == 'axis'", "6 个轴向位移"),
    ]),
    ("pipeline/exp_geoid_corr.py", [
        ("def tta_setup", "适应初始化（每组合重置）"),
        ("self.load_pretrained(self.model, self.tta_params.model_ckpt_path, 'model')",
         "每个组合开头重新载入源权重"),
        ("self.tta_optimizer = optim.Adam(", "适应用 Adam"),
        ("weight_decay=self.tta_params.weight_decay_tta", "适应 WD 来自配置"),
        ("ME.MinkowskiBatchNorm", "BN 统计冻结对象"),
        ("self.tta_optimizer.step()", "逐帧一次更新"),
        ("cls_loss = self.criterion_cls(preds_cls.squeeze(1)[loss_mask], labels_cls[loss_mask])",
         "适应损失只用合成 inlier/outlier 标签"),
        ("labels = batch['labels_orig']", "真值只用于评测"),
        ("self.add_prediction(self.target_mapping[0], self.evaluators[0], pt_predictions, pt_labels)",
         "真值进入指标而非梯度"),
    ]),
    ("datasets/nuScenes.py", [
        ("nuscenes_infos_{self.imageset}.pkl", "需要 nuScenes infos pkl（仓库未提供生成脚本）"),
        ("lidar_path'][16:]", "infos 的 lidar_path 前 16 个字符被截掉（约定前缀 ./data/nuScenes/）"),
        ("pickle.dump(self.nusc, f)", "nuScenes-C 的 devkit 缓存写法（nusc_index.pkl 由此约定）"),
        ("nusc_index.pkl", "适应前需要 nusc_index.pkl"),
    ]),
    ("datasets/custom.py", [
        ("self.imageset = 'train' if training else 'val'", "infos pkl 按 imageset 选 train/val"),
        ("ME.utils.sparse_quantize", "体素化入口"),
    ]),
    ("utils/eval.py", [
        ("conf[:, self.ignore] = 0", "mIoU 忽略类 0（只清列）"),
        ("iou_mean = (intersection[self.include].astype(np.double) / union[self.include].astype(np.double)).mean()",
         "mIoU = include(1..16) 均值"),
    ]),
]

FILES_PRESENT = [
    "models/minkunet_geoid.py", "models/minkunet.py", "models/resnet.py",
    "datasets/__init__.py", "datasets/kitti.py", "datasets/custom.py",
    "datasets/initialization.py", "utils/losses.py", "utils/utils.py",
    "configs/label_mapping/nuscenes.yaml", "configs/label_mapping/nuscenes-c.yaml",
    "configs/label_mapping/common_map_merged.yaml", LABEL_REL, LABEL_C_REL,
]

SMOKE = [
    "python -c \"import torch, MinkowskiEngine as ME; print('torch', torch.__version__, torch.version.cuda, 'gpu', torch.cuda.get_device_capability(0), 'ME', ME.__version__)\"",
    "python -c \"import torch, MinkowskiEngine as ME; c=torch.randint(0,400,(20000,3),dtype=torch.int32); x=ME.SparseTensor(features=torch.ones((20000,1)), coordinates=c); import models; m=models.MinkUNet34_geoid(1,16).cuda(); o=m(x); print('forward ok', [t.F.shape for t in o])\"",
    "python -c \"import torch, MinkowskiEngine as ME; c=torch.randint(0,400,(2000,3),dtype=torch.int32); x=ME.SparseTensor(features=torch.ones((2000,1)), coordinates=c); import models; m=models.MinkUNet34_geoid(1,16).cuda(); o=m(x); (o[0].F.sum()+o[1].F.sum()).backward(); print('backward ok')\"",
]


class Report:
    def __init__(self):
        self.rows = []

    def add(self, cid, ok, detail, severity="blocker", cmd=None):
        self.rows.append({"id": cid, "ok": bool(ok),
                          "severity": "info" if ok else severity,
                          "detail": detail, "cmd": cmd})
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
        for row in self.rows:
            print("{} {}".format("[  OK ]" if row["ok"] else mark[row["severity"]], row["detail"]))
            if row["cmd"] and not row["ok"]:
                print("         -> {}".format(row["cmd"]))


def read_text(path):
    return Path(path).read_text(encoding="utf-8-sig", errors="replace")


def load_paths_config(path):
    if not path or not Path(path).is_file():
        return {}
    try:
        payload = json.loads(read_text(path))
    except ValueError:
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


def yaml_load(path):
    try:
        import yaml
    except ModuleNotFoundError:
        return None, "未安装 PyYAML，无法解析 YAML"
    try:
        return yaml.safe_load(read_text(path)), None
    except Exception as error:
        return None, "YAML 解析失败：{}".format(error)


def yaml_dump(obj, path):
    import yaml
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")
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


# ------------------------------------------------------------------ 检查 ------
def check_repository(repo, report):
    if not repo:
        report.blocker("repo.path", "未提供官方仓库路径（--repo / GEOID_ROOT / paths.json）",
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
        report.blocker("repo.commit", "commit/工作区核对失败：{}".format(error),
                       "git -C {0} fetch --all && git -C {0} checkout {1}".format(repo, PINNED_COMMIT))
    return repo


def check_entry_scripts(repo, report):
    if repo is None:
        report.blocker("entry.scripts", "无仓库，无法核对官方入口脚本")
        return
    for rel, expected in ((RUN_REL, "main_geoid.py"), (RUN_ADAPT_REL, "main_geoid_corr.py"),
                          (ENTRY_REL, None), (ENTRY_ADAPT_REL, None)):
        path = Path(repo) / rel
        if not path.is_file():
            report.blocker("entry.file", "缺少官方入口文件：{}".format(rel))
        else:
            report.info("entry.file", "官方入口存在：{}".format(rel))
    texts = read_text(Path(repo) / RUN_REL), read_text(Path(repo) / RUN_ADAPT_REL)
    if "GPU_ID=0" in texts[0] and "GPU_ID=0" in texts[1]:
        report.info("entry.single_gpu", "两个官方脚本都只用单卡（CUDA_VISIBLE_DEVICES=GPU_ID），训练无 DDP")


def check_configs(repo, report):
    if repo is None:
        report.blocker("config.file", "无仓库，无法核对作者配置")
        return None, None, None, None
    result = {}
    for key, rel, expected in (("source", CONFIG_REL, EXPECTED_SOURCE),
                               ("adapt", ADAPT_CONFIG_REL, EXPECTED_ADAPT)):
        path = Path(repo) / rel
        if not path.is_file():
            report.blocker("config.{}".format(key), "作者配置缺失：{}".format(rel))
            result[key] = (None, None)
            continue
        digest = sha256_file(path)
        report.info("config.{}".format(key), "作者配置 {}（sha256 {}）".format(rel, digest[:16]))
        cfg, error = yaml_load(path)
        if cfg is None:
            report.warn("config.parse.{}".format(key), error)
            result[key] = (None, digest)
            continue
        flat = flatten(cfg)
        bad = ["{}={!r}（期望 {!r}）".format(k, flat.get(k, "<absent>"), v)
               for k, v in expected.items() if flat.get(k, "<absent>") != v]
        if bad:
            report.blocker("config.values.{}".format(key),
                           "{} 与登记值不一致：{}".format(rel, "；".join(bad)))
        else:
            report.info("config.values.{}".format(key),
                        "{} 的 {} 个协议键与登记值一致".format(rel, len(expected)))
        result[key] = (cfg, digest)
    adapt_cfg = result.get("adapt", (None, None))[0]
    if adapt_cfg:
        max_steps = flatten(adapt_cfg).get("train_params.max_steps")
        report.info("config.adapt_max_steps",
                    "适应配置里的 train_params.max_steps={}（TTA 走 max_epochs=1 + grad_steps=1，"
                    "该值不参与适应；源训练的 400,000 步来自源训练配置）".format(max_steps))
    return result.get("source", (None, None))[0], result.get("source", (None, None))[1], \
        result.get("adapt", (None, None))[0], result.get("adapt", (None, None))[1]


def check_code(repo, report):
    if repo is None:
        report.blocker("code.check", "无仓库，无法核对作者实现")
        return
    missing = [rel for rel in FILES_PRESENT if not (Path(repo) / rel).is_file()]
    if missing:
        report.blocker("code.files", "缺少文件：{}".format("、".join(missing)))
    total = 0
    failed = []
    for rel, items in CODE_CHECKS:
        path = Path(repo) / rel
        if not path.is_file():
            failed.append("{}（文件缺失）".format(rel))
            continue
        text = read_text(path)
        for needle, label in items:
            total += 1
            if needle not in text:
                failed.append("{} :: {}".format(rel, label))
    if failed:
        report.blocker("code.check", "协议实现断言未命中（commit 或代码版本不符）：" + "；".join(failed))
    else:
        report.info("code.check",
                    "{} 条协议实现断言全部命中（400k 步、单卡、Adam+CE、从零训练、"
                    "TTA 不读真值且每组合重置权重、BN 冻结）".format(total))


def check_data(repo, data_root, data_c, stage, report):
    if repo is None:
        report.blocker("data.link", "无仓库，无法确认 './data/nuScenes' 约定路径")
        return
    link = Path(repo) / "data" / "nuScenes"
    if link.is_dir():
        report.info("data.link", "仓库内数据入口 ./data/nuScenes 存在（配置里的相对路径）")
        data_path = link
    elif data_root and Path(data_root).is_dir():
        data_path = Path(data_root)
        report.blocker("data.link",
                       "配置用相对路径 './data/nuScenes'，但 {} 不存在；训练必须从仓库根目录跑".format(link),
                       "ln -s {} {}".format(data_root, link))
    else:
        report.blocker("data.link", "未提供 nuScenes 根目录（--data-root / NUSC_ROOT），且 {} 不存在".format(link))
        return

    infos_ok = True
    for split, expected in EXPECTED_FRAMES.items():
        infos = data_path / "nuscenes_infos_{}.pkl".format(split)
        if not infos.is_file():
            report.blocker("data.infos.{}".format(split),
                           "缺少 {}（仓库未提供生成脚本；datasets/nuScenes.py 直接读它）".format(infos),
                           "需按 datasets/nuScenes.py 的字段约定生成：{'infos':[{'token','lidar_path'}]}，"
                           "lidar_path 前 16 字符为数据前缀")
            infos_ok = False
            continue
        try:
            with infos.open("rb") as stream:
                payload = pickle.load(stream)
            items = payload["infos"]
        except Exception as error:
            report.blocker("data.infos.{}".format(split), "读取 {} 失败：{}".format(infos.name, error))
            infos_ok = False
            continue
        if len(items) != expected:
            report.warn("data.count.{}".format(split),
                        "{} 有 {} 条（计划预期 {}）".format(infos.name, len(items), expected))
        else:
            report.info("data.count.{}".format(split), "{} 条数与计划一致（{}）".format(infos.name, expected))
        first = items[0]
        lidar_path = str(first.get("lidar_path", ""))
        if "token" not in first or not lidar_path:
            report.blocker("data.fields.{}".format(split),
                           "{} 首条缺少 'token'/'lidar_path' 字段".format(infos.name))
            continue
        if len(lidar_path) <= 16:
            report.warn("data.prefix.{}".format(split),
                        "lidar_path 不足 16 字符，代码 lidar_path[16:] 会截错：{}".format(lidar_path))
            continue
        target = data_path / lidar_path[16:]
        if not target.is_file():
            report.blocker("data.file.{}".format(split), "缺点云文件：{}".format(target))
        else:
            report.info("data.file.{}".format(split),
                        "首帧点云存在（{} 去掉 16 字符前缀后）。注意：lidar_path 前缀必须与实际一致".format(split))
    for candidate, label in ((data_path / "v1.0-trainval", "nuScenes devkit 元数据目录"),
                             (data_path / "lidarseg", "lidarseg 标注目录"),
                             (data_path / "samples" / "LIDAR_TOP", "点云目录")):
        if candidate.is_dir():
            report.info("data.dir", "{} 存在：{}".format(label, candidate.name))
        else:
            report.warn("data.dir", "{} 不存在：{}".format(label, candidate))

    labels = Path(repo) / LABEL_REL
    if labels.is_file():
        cfg, error = yaml_load(labels)
        if cfg is None:
            report.warn("data.label", error)
        else:
            labels16 = cfg.get("labels_16") or {}
            mapping = cfg.get("learning_map") or {}
            if len(labels16) == 17 and 0 in labels16:
                report.info("data.label", "nuscenes.yaml labels_16 为 17 项（0=noise + 16 类）")
            else:
                report.warn("data.label", "nuscenes.yaml labels_16 不是预期的 17 项：{}".format(len(labels16)))
            values = sorted(set(mapping.values())) if mapping else []
            if values == list(range(17)):
                report.info("data.label", "learning_map 覆盖训练标签并映射到 0..16（0=ignore）")
            else:
                report.warn("data.label", "learning_map 的值域不是 0..16：{}".format(values[:5]))

    # 适应侧资产
    adapt_severity = "blocker" if stage == "adapt" else "warn"
    index_pkl = Path(repo) / "nusc_index.pkl"
    if index_pkl.is_file():
        report.info("adapt.index", "nusc_index.pkl 存在（{} 字节）".format(index_pkl.stat().st_size))
    else:
        report.add("adapt.index",
                   False,
                   "缺少 nusc_index.pkl：main_geoid_corr.py → datasets/initialization.py 直接 "
                   "open('nusc_index.pkl','rb')（据代码推断，非作者文档）",
                   severity=adapt_severity,
                   cmd="cd {0} && python -c \"import pickle; from nuscenes import NuScenes; "
                       "pickle.dump(NuScenes(version='v1.0-trainval', dataroot='./data/nuScenes', "
                       "verbose=True), open('nusc_index.pkl','wb'))\"  # devkit 版本须与训练环境一致".format(repo))
    c_root = Path(data_c) if data_c else None
    if c_root is None and (Path(repo) / "data" / "nuScenes-C" / "nuScenes-C").is_dir():
        c_root = Path(repo) / "data" / "nuScenes-C" / "nuScenes-C"
    if c_root is None or not c_root.is_dir():
        report.add("adapt.nusc_c", False,
                   "未提供 nuScenes-C（--data-c / NUSC_C_ROOT）：本轮只做 clean 源训练，"
                   "不得用自制退化代替官方 nuScenes-C benchmark",
                   severity=adapt_severity,
                   cmd="按 worldbench/Robo3D 官方说明准备 nuScenes-C 后放 ./data/nuScenes-C/nuScenes-C")
        return
    missing = []
    for corr in CORR_TYPES:
        for level in CORR_LEVELS:
            if not (c_root / corr / level).is_dir():
                missing.append("{}/{}".format(corr, level))
    if missing:
        report.add("adapt.nusc_c", False,
                   "nuScenes-C 目录不完整（缺 {} 个组合，例：{}）".format(len(missing), missing[0]),
                   severity=adapt_severity)
    else:
        report.info("adapt.nusc_c",
                    "nuScenes-C 8 类退化 × 3 强度目录齐全：{}/{{corr}}/{{level}}".format(c_root))


def check_environment(repo, report, stage):
    env = collect_environment()
    report.info("env.python", "python {} / {}".format(env.get("python"), env.get("platform")))
    version = tuple(int(x) for x in env.get("python", "0").split(".")[:2] if x.isdigit())
    if version != (3, 8):
        report.warn("env.python38",
                    "作者声明 Tested with Python 3.8（PL 1.6.5 + MinkowskiEngine 0.5.4 旧栈）；"
                    "当前 python {}".format(env.get("python")))
    torch_module = None
    try:
        import torch
        torch_module = torch
    except ModuleNotFoundError:
        report.blocker("env.torch", "未安装 torch（作者要求 Py3.8 + CUDA 11.1 环境，torch 版本需自行固定）")
    if torch_module is not None:
        report.info("env.torch", "torch {} / cuda {}".format(
            torch_module.__version__, torch_module.version.cuda))
        major = int(str(torch_module.__version__).split(".")[0]) if str(torch_module.__version__)[0].isdigit() else 0
        if major >= 2:
            report.warn("env.torch_version",
                        "torch {} ≥ 2.0：MinkowskiEngine 0.5.4 早于 torch 2，需确认已按 Hopper/torch2 打过补丁"
                        .format(torch_module.__version__))
        if not torch_module.cuda.is_available():
            report.blocker("env.cuda", "torch.cuda 不可用（无法入队）")
        else:
            caps = [torch_module.cuda.get_device_capability(i)
                    for i in range(torch_module.cuda.device_count())]
            report.info("env.gpu", "GPU {} 能力 {}".format(env.get("devices"), caps))
            if any(cap[0] >= 9 for cap in caps):
                report.add("env.hopper", False,
                           "Hopper（H800, sm_90）与作者环境冲突：CUDA 11.1 不支持 sm_90，"
                           "MinkowskiEngine 0.5.4 + PyTorch Lightning 1.6.5 需在 CUDA≥11.8 下重新构建 MinkowskiEngine"
                           "（并打 torch2 补丁）。**不降级现有环境**，先在独立环境跑 smoke",
                           severity="blocker",
                           cmd="按 protocol.json smoke：import MinkowskiEngine → 小样本前向 → 反向，三步都过后再入队")
    for module, label, severity in (
        ("MinkowskiEngine", "MinkowskiEngine（作者 0.5.4）", "blocker"),
        ("torch_cluster", "torch-cluster（TTA 的 knn）", "blocker"),
        ("pytorch_lightning", "pytorch-lightning（作者 1.6.5）", "blocker"),
        ("nuscenes", "nuscenes-devkit", "blocker"),
        ("numba", "numba", "warn"),
    ):
        try:
            mod = __import__(module)
        except Exception as error:
            report.add("env.{}".format(module), False,
                       "缺少/无法导入 {}：{}".format(label, type(error).__name__),
                       severity=severity)
            continue
        found = getattr(mod, "__version__", None)
        detail = "{} 可用{}".format(label, "（version {}）".format(found) if found else "")
        expected = {"MinkowskiEngine": "0.5.4", "pytorch_lightning": "1.6.5"}.get(module)
        if expected and found and str(found) != expected:
            report.warn("env.{}".format(module), detail + "；作者版本 {}，行为可能不同".format(expected))
        else:
            report.info("env.{}".format(module), detail)
    report.info("env.isolation", "前置依赖：Py3.8 + CUDA11.1/CUDA≥11.8(Hopper) + MinkowskiEngine 0.5.4 + "
                                "PL 1.6.5 + torch-cluster + nuscenes-devkit；与现有环境隔离，不降级现有栈")
    return torch_module


def derived_numbers(steps=400000, batch=4, frames=EXPECTED_FRAMES["train"], levels=3, types=8):
    steps_per_epoch = frames // batch  # drop_last=True
    return {
        "max_steps": steps,
        "batch_size": batch,
        "frames": frames,
        "steps_per_epoch": steps_per_epoch,
        "epochs_equivalent": round(steps / float(steps_per_epoch), 3),
        "frame_visits": steps * batch,
        "validations_approx": int(math.ceil(steps / float(steps_per_epoch))),
        "tta_combinations": types * levels,
        "tta_updates_per_combination": EXPECTED_FRAMES["val"],
        "tta_updates_total": types * levels * EXPECTED_FRAMES["val"],
        "note": "400,000 是优化步数，不是轮数；按 batch 4 / 28,130 帧约等于 56.9 个 epoch，"
                "不得改写成 50 轮",
    }


# ------------------------------------------------------------- emit-config ----
def emit_config(repo, kind, out_dir, ckpt, corr_type=None, corr_level=None, test_only=False):
    if kind == "eval":
        rel = CONFIG_REL
        overlay = {"test_params.ckpt_path": str(Path(ckpt).resolve())}
        stem = "config_eval_nusc_source"
    elif kind == "adapt":
        rel = ADAPT_CONFIG_REL
        overlay = {"test_time_adaptation_params.model_ckpt_path": str(Path(ckpt).resolve())}
        if test_only:
            # 作者支持 test_only（tta_step 里 grad_steps 必须为 0），但没有给示例配置；
            # main_geoid_corr.py 在 online=True 时会把 grad_steps 强制改成 1，所以必须同时关掉 online。
            overlay.update({
                "test_time_adaptation_params.test_only": True,
                "test_time_adaptation_params.online": False,
                "test_time_adaptation_params.grad_steps": 0,
            })
            stem = "config_adapt_n2c_testonly"
        if corr_type:
            overlay["test_time_adaptation_params.corr_type_list"] = [corr_type]
        if corr_level:
            overlay["test_time_adaptation_params.corr_level_list"] = [corr_level]
    else:
        raise SystemExit("--emit-config 只支持 eval / adapt")
    cfg, error = yaml_load(Path(repo) / rel)
    if cfg is None:
        raise SystemExit("无法读取作者配置 {}：{}".format(rel, error))
    derived = json.loads(json.dumps(cfg))
    for dotted, value in overlay.items():
        node = derived
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    actual = diff_keys(cfg, derived)
    if actual != sorted(overlay):
        raise SystemExit("派生配置差异 {} 与登记覆盖键 {} 不一致".format(actual, sorted(overlay)))
    out_path = Path(out_dir) / (stem + ".local.yaml")
    yaml_dump(derived, out_path)
    print("已生成项目侧配置：{}".format(out_path))
    print("相对作者配置的差异（仅这些键）：{}".format(
        ", ".join("{}: {!r} -> {!r}".format(k, flatten(cfg).get(k), flatten(derived).get(k))
                  for k in actual)))
    return out_path, actual


# ------------------------------------------------------------------ main ------
def main(argv=None):
    parser = argparse.ArgumentParser(description="R06 GeoID 复现前检查 / 生成项目侧配置（离线）")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--strict", action="store_true", help="有 blocker 时退出码 2")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--repo", default=None)
    parser.add_argument("--data-root", default=None, help="nuScenes v1.0-trainval 根目录")
    parser.add_argument("--data-c", default=None, help="nuScenes-C 根目录（含 8×3 子目录）")
    parser.add_argument("--paths", default=None, help="可选 paths.local.json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--stage", choices=["source", "adapt", "all"], default="source",
                        help="source=只做 clean 源训练（缺 nuScenes-C 只 warn）；adapt=适应（缺则 blocker）")
    parser.add_argument("--emit-config", choices=["eval", "adapt"], default=None)
    parser.add_argument("--ckpt", default=None, help="emit-config 用的 PL checkpoint（需含 hyper_parameters.cfg）")
    parser.add_argument("--corr-type", default=None, choices=CORR_TYPES,
                        help="adapt 模式下只跑单一退化类型（便于逐组合计时与隔离）")
    parser.add_argument("--corr-level", default=None, choices=CORR_LEVELS)
    parser.add_argument("--test-only", action="store_true",
                        help="adapt 配置改成 test_only 基线（test_only=true/online=false/grad_steps=0）")
    args = parser.parse_args(argv)

    if not args.dry_run and not args.emit_config:
        parser.error("需要 --dry-run 或 --emit-config 之一")

    paths_cfg = load_paths_config(args.paths)
    repo, repo_src = resolve("repo", args.repo, "GEOID_ROOT", paths_cfg)
    data_root, data_src = resolve("data", args.data_root, "NUSC_ROOT", paths_cfg)
    data_c, data_c_src = resolve("data_c", args.data_c, "NUSC_C_ROOT", paths_cfg)
    out_dir = Path(args.out or DEFAULT_OUT)
    stage = "adapt" if args.stage == "adapt" else "source"

    if args.emit_config:
        if not repo:
            raise SystemExit("--emit-config 需要官方仓库：--repo / GEOID_ROOT / paths.json")
        if not args.ckpt:
            raise SystemExit("--emit-config 需要 --ckpt（PL checkpoint）")
        emit_config(repo, args.emit_config, out_dir, args.ckpt, args.corr_type, args.corr_level,
                    test_only=args.test_only)
        return 0

    report = Report()
    report.info("paths.repo", "repo={}（来源 {}）".format(repo or "<未设置>", repo_src))
    report.info("paths.data", "data_root={}（来源 {}）".format(data_root or "<未设置>", data_src))
    report.info("paths.data_c", "data_c={}（来源 {}）".format(data_c or "<未设置>", data_c_src))
    report.info("stage", "stage={}（source=只做 clean 源训练；adapt=含 nuScenes-C 适应）".format(args.stage))

    repo_path = check_repository(repo, report)
    check_entry_scripts(repo_path, report)
    source_cfg, source_sha, adapt_cfg, adapt_sha = check_configs(repo_path, report)
    check_code(repo_path, report)
    check_data(repo_path, data_root, data_c, stage, report)
    check_environment(repo_path, report, stage)
    numbers = derived_numbers()
    report.info("protocol.steps",
                "max_steps={}，batch={} → {} 步/epoch，≈{} epoch，{} 次 frame-visit，"
                "验证≈{} 次（每 epoch 末）；TTA {} 个组合 × {} 帧 ≈ {} 次更新".format(
                    numbers["max_steps"], numbers["batch_size"], numbers["steps_per_epoch"],
                    numbers["epochs_equivalent"], numbers["frame_visits"],
                    numbers["validations_approx"], numbers["tta_combinations"],
                    numbers["tta_updates_per_combination"], numbers["tta_updates_total"]))
    report.info("protocol.tta_no_gt",
                "适应损失只用合成 inlier/outlier 标签（labels_cls）与教师 inlier 分数；"
                "验证真值 labels_orig 仅进入 add_prediction 计算指标；"
                "每个 (corr_type, corr_level) 组合开头 load_pretrained 重置权重，组合内逐帧累积、BN 统计冻结")
    report.info("protocol.no_pretrain", "源训练 use_pretrained=False / pretrained_ckpt_path=null，从零训练")
    report.info("smoke", "H800 未验证：先按 smoke 三步（import ME → 小样本前向 → 反向）通过再入队")

    ok = not report.blockers
    if args.json:
        print(json.dumps({
            "id": ID, "ok": ok,
            "n_blockers": len(report.blockers), "n_warnings": len(report.warnings),
            "checks": report.rows, "protocol": numbers, "smoke": SMOKE,
        }, ensure_ascii=False, indent=1))
    else:
        print("=" * 78)
        print("{} {} — 复现前检查（离线，stage={}）".format(ID, PAPER, args.stage))
        print("=" * 78)
        report.print()
        print("-" * 78)
        print("结论：{} 个 blocker，{} 个 warn{}".format(
            len(report.blockers), len(report.warnings), "" if ok else "（按上面的 -> 命令补齐）"))

    if args.out:
        try:
            head = git_head(repo_path) if repo_path else None
        except Exception:
            head = None
        record(
            out_dir,
            package={"id": ID, "paper": PAPER,
                     "prepare": "R06_geoid/prepare.py --dry-run --stage {}".format(args.stage),
                     "protocol_json": str(PKG_DIR / "protocol.json")},
            repository={"url": REPO_URL, "pinned_commit": PINNED_COMMIT,
                        "path": str(repo_path) if repo_path else None, "head": head},
            config={"source": {"file": CONFIG_REL, "sha256": source_sha,
                               "values": {k: flatten(source_cfg).get(k) for k in EXPECTED_SOURCE}
                               if source_cfg else None},
                    "adapt": {"file": ADAPT_CONFIG_REL, "sha256": adapt_sha,
                              "values": {k: flatten(adapt_cfg).get(k) for k in EXPECTED_ADAPT}
                              if adapt_cfg else None}},
            protocol=numbers,
            checks={"ok": ok, "stage": args.stage,
                    "n_blockers": len(report.blockers),
                    "blockers": [r["detail"] for r in report.blockers],
                    "warnings": [r["detail"] for r in report.warnings]},
            paths={"repo_source": repo_src, "data_source": data_src, "data_c_source": data_c_src},
        )
        print("provenance 已写入：{}".format(out_dir / "provenance.json"))

    if args.strict and not ok:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
