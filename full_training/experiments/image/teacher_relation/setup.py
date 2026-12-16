"""双配置装配与数据侧口径：学生模型来自 PTv3 base 配置，数据来自 DITR 图像配置（刻意分工）。

为什么分开 parse（README「代码分工」）
    §7 的学生是**完整 PTv3 原生点学生**，所以模型必须用官方 `semseg-pt-v3m1-0-base.py`
    的真值（纯点、无图像编码器）；而教师要从 `image` 拿前视图，所以训练数据必须用
    DITR 图像配置的真实变换链。两者用两份配置分别 parse，不继承、不拼接。

本文件做：配置解析、数据侧图像口径（§7「辅助侧不使用图像增强」「按预训练归一化」）、
模型构建、criteria 注入、优化器/OneCycleLR、AMP 开关、增强登记。

数据侧三条口径（`configure_data`）
    * 验证/终评：`configure_point_only(test, test_mode=True)`——关掉图像读取（不再解码图像）、
      剔除全部 `Image*` 变换与 `image*` 键，模型只吃点；
    * T1：训练集同样纯点（§7「T1 不读图像像素」）；
    * T2/T3：`configure_auxiliary_image`——**剔除全部图像随机增强**（DITR 的
      `ImageColorJitter`、`ImageRandomHorizontalFlip` 等），只留 `ImageResize` +
      `ImageNormalize`，并把归一化固定为教师预训练口径（DINOv2 = ImageNet 均值方差）。
    点侧增强（旋转/缩放/翻转/抖动/GridSample/Mix3D）原样保留，三组共用。
"""
from copy import deepcopy

IMAGE_PREFIX = "image"
# 辅助侧唯一保留的图像变换：重采样到 378×672 + 按预训练归一化（都不消耗随机流）
IMAGE_KEEP_STEPS = ("ImageResize", "ImageNormalize")


def train_overrides(protocol):
    return {"wandb_project": None, "evaluate": False, "resume": False,
            "seed": protocol["seed"], "epoch": protocol["epochs"],
            "eval_epoch": protocol["epochs"], "batch_size": protocol["batch_size"],
            "num_worker": protocol["workers"], "save_path": None}


def load_configs(paths, protocol):
    """分别 parse 数据配置与点学生配置；返回 `(data_cfg, point_cfg)`。"""
    from pointcept.engines.defaults import default_config_parser

    data_cfg = default_config_parser(paths["config"], train_overrides(protocol))
    for split in ("train", "val", "test"):
        data_cfg.data[split].data_root = paths["data_root"]
    data_cfg.mix_prob = float(protocol["mix_prob"])
    data_cfg.hooks = []
    point_cfg = default_config_parser(paths["ptv3_config"],
                                      {"wandb_project": None, "resume": False,
                                       "seed": protocol["seed"]})
    point_cfg.hooks = []
    return data_cfg, point_cfg


# --- 数据侧图像口径（§7） -----------------------------------------------------
def configure_point_only(split, *, test_mode=False):
    """纯点 split：不读图像、剔除全部 `Image*` 变换与 `image*` 键。

    `test_mode=True` 时同时清理 `test_cfg` 的 `post_transform`（验证/终评的分片链路）。
    """
    split["with_images"] = False
    split["transform"] = [step for step in split["transform"]
                          if not step["type"].startswith("Image")]
    steps = list(split["transform"])
    if test_mode and "test_cfg" in split:
        test = split["test_cfg"]
        if "voxelize" not in test or "post_transform" not in test:
            raise SystemExit("验证/终评的 test_cfg 缺少 voxelize/post_transform："
                             "无法核对分片链路是否还读图像（README 待核对项 C）")
        test["post_transform"] = [step for step in test["post_transform"]
                                  if not step["type"].startswith("Image")]
        steps += [test["voxelize"], *test["post_transform"]]
    for step in steps:
        if step["type"] in {"GridSample", "Collect", "Voxelize"}:
            step["keys"] = tuple(key for key in step["keys"]
                                 if not str(key).startswith(IMAGE_PREFIX))
    return split


def configure_auxiliary_image(split, protocol):
    """T2/T3 的辅助侧图像：只留 ImageResize + ImageNormalize，关掉全部图像增强。"""
    split["with_images"] = True
    removed, kept, steps = [], [], []
    for step in split["transform"]:
        name = step["type"]
        if name.startswith("Image") and name not in IMAGE_KEEP_STEPS:
            removed.append(name)
            continue
        steps.append(step)
        if name.startswith("Image"):
            kept.append(name)
    split["transform"] = steps
    if "ImageResize" not in kept:
        raise SystemExit(f"辅助侧图像缺少上游 ImageResize（现有 {kept}）：教师拿不到 378×672")
    if "ImageNormalize" not in kept:
        raise SystemExit(f"辅助侧图像缺少上游 ImageNormalize（现有 {kept}）："
                         "无法保证教师输入按预训练归一化")
    if kept.index("ImageNormalize") < kept.index("ImageResize"):
        raise SystemExit("ImageNormalize 出现在 ImageResize 之前：插值必须先于归一化")
    normalization = set_pretraining_normalization(steps, protocol)
    return {"augmentation_applied": False, "removed": removed, "kept": kept,
            "note": "§7 辅助侧不使用图像增强：DITR 的 ImageColorJitter/水平翻转已在数据侧关闭",
            "normalization": normalization}


def set_pretraining_normalization(steps, protocol):
    """把 ImageNormalize 的 mean/std 固定成教师预训练口径，并记录改前/改后实际值。"""
    expected = protocol["teacher"]["normalization"]
    if not expected.get("mean") or not expected.get("std"):
        raise SystemExit("协议缺少 teacher.normalization.mean/std：需要预训练归一化口径")
    target_mean = [float(value) for value in expected["mean"]]
    target_std = [float(value) for value in expected["std"]]
    for step in steps:
        if step["type"] != "ImageNormalize":
            continue
        original_mean = [float(value) for value in step.get("mean") or ()]
        original_std = [float(value) for value in step.get("std") or ()]
        scale = 1 if original_mean and max(abs(value) for value in original_mean) <= 1.5 else 255
        if scale != int(expected.get("scale", 255)):
            target_mean = [value / 255.0 for value in target_mean]
            target_std = [value / 255.0 for value in target_std]
        step["mean"], step["std"] = target_mean, target_std
        matches = (original_mean == target_mean) and (original_std == target_std)
        return {"source": "上游 ImageNormalize（§7：按预训练配置）",
                "original": {"mean": original_mean, "std": original_std, "scale": scale},
                "effective": {"mean": target_mean, "std": target_std, "scale": scale},
                "changed": not matches}
    raise SystemExit("训练变换链里找不到 ImageNormalize：无法保证教师输入按预训练归一化")


def configure_data(data_cfg, protocol, *, method):
    """按组别配置数据侧口径；返回写进回执的图像审计（验证/终评一律纯点）。"""
    configure_point_only(data_cfg.data.test, test_mode=True)
    if "test_cfg" in data_cfg.data.test:
        data_cfg.data.test.test_cfg.aug_transform = [[]]          # 单次恒等变换
    if method in ("p0", "t1"):          # p0 只评测、T1 只用标签：训练期都不读图像
        configure_point_only(data_cfg.data.train)
        image = {"augmentation_applied": False, "removed": ["全部 Image* 变换"],
                 "kept": [], "with_images": False,
                 "note": "§7：T1 只用标签，训练期不读图像像素（p0 只评测，同样不读）"}
    else:
        image = configure_auxiliary_image(data_cfg.data.train, protocol)
    image["validation"] = "纯点（with_images=False，剔除 Image* 与 image* 键；单次恒等变换）"
    return image


# --- 模型 / 损失 / 优化 --------------------------------------------------------
def build_point_model(point_cfg, protocol):
    """官方 PTv3 base 模型（随机初始化），FlashAttention 按协议开关。"""
    from pointcept.models import build_model

    point_cfg.model.enable_flash = bool(protocol["flash_attention"])
    return build_model(point_cfg.model)


def build_criteria(model, point_cfg, data_cfg):
    """CE + Lovász：优先用上游模型自带的 `criteria`，否则从配置字段构建。"""
    import model as model_lib

    return model_lib.criteria_from_config(
        model, ((point_cfg.model, "ptv3_config:model.criterion"),
                (data_cfg.model, "data_config:model.criterion")))


def build_optimizer(point_cfg, protocol, model):
    """AdamW，wd 0.005，峰值 0.002 / block 组 0.0002（=0.002×0.1）。"""
    from pointcept.utils.config import ConfigDict
    from pointcept.utils.optimizer import build_optimizer as upstream

    optimizer_cfg = deepcopy(point_cfg.optimizer)
    optimizer_cfg.lr = float(protocol["max_lr"])
    optimizer_cfg.weight_decay = float(protocol["weight_decay"])
    parameters = [ConfigDict(keyword="block",
                             lr=float(protocol["max_lr"]) * float(protocol["block_lr_ratio"]))]
    return upstream(optimizer_cfg, model, parameters)


def build_scheduler(point_cfg, protocol, optimizer, total_steps):
    """OneCycleLR：50 轮总步数、余弦、pct_start .04、div 10、final_div 100。"""
    from torch.optim.lr_scheduler import OneCycleLR

    config = deepcopy(point_cfg.scheduler)
    if config.get("type") != "OneCycleLR":
        raise SystemExit(f"协议要求 OneCycleLR，配置是 {config.get('type')}")
    for key, value in (("pct_start", protocol["scheduler"]["pct_start"]),
                       ("div_factor", protocol["scheduler"]["div_factor"]),
                       ("final_div_factor", protocol["scheduler"]["final_div_factor"]),
                       ("anneal_strategy", protocol["scheduler"]["anneal_strategy"])):
        config[key] = value
    config.total_steps = int(total_steps)
    groups = len(optimizer.param_groups)
    peak = float(protocol["max_lr"])
    block = peak * float(protocol["block_lr_ratio"])
    config.max_lr = [peak, block] if groups == 2 else (peak if groups == 1 else [peak] * groups)
    options = {key: value for key, value in config.items() if key not in {"type", "verbose"}}
    return OneCycleLR(optimizer, **options)


def amp_enabled(point_cfg, protocol):
    if not protocol.get("amp", True):
        return False
    return bool(point_cfg.get("enable_amp", True))


def audit_augmentation(data_cfg, point_cfg, protocol):
    """登记并核对增强：只记录实际生效值，不覆盖上游配置（点侧增强从配置继承）。"""
    registered = protocol["augmentation"]
    actual = {}
    for step in data_cfg.data.train.transform:
        name = step["type"]
        values = {key: value for key, value in step.items() if key not in {"type", "keys"}}
        if name in registered:
            actual[name] = values
        elif name.startswith("Image"):
            actual.setdefault("image_transforms", []).append(name)
    checks = {}
    for name, expected in registered.items():
        if not isinstance(expected, dict) or name not in actual:
            continue
        differences = {key: {"expected": value, "actual": actual[name].get(key)}
                       for key, value in expected.items()
                       if key in actual[name] and actual[name][key] != value}
        if differences:
            checks[name] = differences
    grid = actual.get("GridSample", {}).get("grid_size")
    return {"data_config": None, "actual": actual, "differences": checks,
            "grid_size": grid, "mix_prob_config": float(data_cfg.get("mix_prob", -1)),
            "mix_prob_protocol": float(protocol["mix_prob"]),
            "enable_amp_config": bool(point_cfg.get("enable_amp", True)),
            "point_augmentation_source": "上游配置原样保留（§2.2 点增强列表）"}
