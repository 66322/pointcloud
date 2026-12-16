"""PTv3 底座的配置装配：官方 base 配置 + 协议覆盖、优化器/OneCycleLR、AMP、口径核对。

只使用入口模板里已出现过的上游接口：`default_config_parser`、`build_optimizer`、`build_scheduler`。
模型、数据、损失（criteria）全部来自官方 base 配置，本模块不做拼接：

- 优化器：AdamW，wd 0.005；`param_dicts` 必须只有 keyword="block" 组（峰 0.0002），其余 0.002。
- 调度器：OneCycleLR，`total_steps = plan_epochs × steps_per_epoch`，pct_start 0.04、
  div_factor 10、final_div_factor 100、cosine；只有成功更新才 step（见 train.py）。
- 损失：核对 `cfg.model.criteria` 为 CrossEntropyLoss + LovaszLoss 且各权重 1（不在代码里另拼损失）。
- 网格：核对训练变换里存在 5 cm 的 GridSample；验证/测试网格原样从配置取，写入 summary。
"""
from copy import deepcopy


def _overrides(values, output, evaluate):
    return dict(save_path=str(output), weight=None, resume=False, seed=values["seed"],
                epoch=values["epochs"], eval_epoch=values["epochs"],
                batch_size=values["batch_size"], num_worker=values["workers"],
                enable_amp=True, mix_prob=values["mix_prob"],
                wandb_project=None, evaluate=bool(evaluate))


def _set_data_root(cfg, paths):
    for split in ("train", "val", "test"):
        if split in cfg.data:
            cfg.data[split].data_root = paths["data_root"]


def build_config(paths, values, output):
    """训练配置：官方 base 配置 + 协议覆盖（数据/增强/模型/criteria 原样）。"""
    from pointcept.engines.defaults import default_config_parser

    cfg = default_config_parser(paths["ptv3_config"], _overrides(values, output, False))
    cfg.hooks = []          # 训练/评测由本包入口驱动，清空上游 default_runtime 的 hook
    _set_data_root(cfg, paths)
    enforce_optimizer(cfg, values)
    enforce_criteria(cfg.model)
    check_splits(cfg)
    check_train_grid(cfg)
    return cfg


def build_eval_config(paths, values, output):
    """评测配置：官方 base 配置 + 协议覆盖；测试增强由 evaluate.py 按 --tta 显式设置。"""
    from pointcept.engines.defaults import default_config_parser

    cfg = default_config_parser(paths["ptv3_config"], _overrides(values, output, True))
    cfg.hooks = []
    _set_data_root(cfg, paths)
    check_splits(cfg)
    return cfg


def enforce_optimizer(cfg, values):
    """核对/落实到协议：AdamW wd 0.005、block 组 0.0002、其余 0.002、OneCycleLR 常量。"""
    if str(cfg.optimizer.type) != "AdamW":
        raise SystemExit(f"官方 base 配置优化器应为 AdamW，实际 {cfg.optimizer.type}")
    cfg.optimizer.lr = values["max_lr"]
    cfg.optimizer.weight_decay = values["weight_decay"]
    groups = list(cfg.param_dicts or [])
    keywords = [str(group.get("keyword")) for group in groups]
    if keywords != ["block"]:
        raise SystemExit("官方 base 配置应只有 block 参数组（keyword='block'，峰 0.0002）；"
                         f"实际 param_dicts keyword={keywords}，请先核对配置")
    groups[0]["lr"] = values["block_lr"]
    scheduler = cfg.scheduler
    if str(scheduler.type) != "OneCycleLR":
        raise SystemExit(f"该协议要求 OneCycleLR，实际 {scheduler.type}")
    scheduler.max_lr = [values["max_lr"], values["block_lr"]]
    scheduler.pct_start = values["pct_start"]
    scheduler.anneal_strategy = "cos"
    scheduler.div_factor = values["div_factor"]
    scheduler.final_div_factor = values["final_div_factor"]


def enforce_criteria(model_cfg):
    """分割目标必须是配置自带的 CE + Lovász 各 1（不在此处重新组装损失）。"""
    criteria = list(model_cfg.get("criteria") or [])
    kinds = [str(item.get("type")) for item in criteria]
    weights = [float(item.get("loss_weight", 1.0)) for item in criteria]
    if sorted(kinds) != ["CrossEntropyLoss", "LovaszLoss"] or any(w != 1.0 for w in weights):
        raise SystemExit("官方 base 配置 criteria 应为 CrossEntropyLoss + LovaszLoss 且权重各 1；"
                         f"实际 {kinds} 权重 {weights}")
    return criteria


def ignore_index(cfg):
    """主损失（CE）的 ignore_index，从配置 criteria 读取，用于训练期只记录的主损失。"""
    for item in cfg.model.get("criteria") or []:
        if str(item.get("type")) == "CrossEntropyLoss":
            return int(item.get("ignore_index", -1))
    raise SystemExit("cfg.model.criteria 里找不到 CrossEntropyLoss")


def check_splits(cfg):
    """纯点底座只做 nuScenes-lidarseg：train=原始训练，val/test 都必须是官方 val 划分。"""
    if str(cfg.data.train.get("split")) != "train":
        raise SystemExit(f"cfg.data.train.split 应为 train，实际 {cfg.data.train.get('split')}")
    if str(cfg.data.test.get("split")) != "val":
        raise SystemExit(f"cfg.data.test.split 应为 val，实际 {cfg.data.test.get('split')}")
    if "val" not in cfg.data:
        raise SystemExit("官方 base 配置缺少 data.val，无法做每轮普通验证")


def grid_sizes(transform):
    return [float(step["grid_size"]) for step in transform or []
            if str(step.get("type")) == "GridSample" and "grid_size" in step]


def grid_summary(cfg):
    """记录实际取到的采样网格（训练/验证/测试），写进 summary 供服务器核对。"""
    test_cfg = cfg.data.test.test_cfg
    voxelize = test_cfg.get("voxelize") or {}
    return {
        "train": grid_sizes(cfg.data.train.get("transform")),
        "val": grid_sizes(cfg.data.val.get("transform")),
        "test_voxelize": [float(voxelize["grid_size"])] if "grid_size" in voxelize else [],
    }


def check_train_grid(cfg):
    sizes = grid_sizes(cfg.data.train.get("transform"))
    if 0.05 not in sizes:
        raise SystemExit(f"训练网格应为 5 cm（GridSample grid_size=0.05），官方配置实际 {sizes}；"
                         "若上游配置不同请先在 README 记录差异再训练")


def build_training_optimizer(cfg, model):
    from pointcept.utils.optimizer import build_optimizer
    return build_optimizer(deepcopy(cfg.optimizer), model, deepcopy(cfg.param_dicts))


def build_training_scheduler(scheduler_cfg, optimizer):
    from inspect import signature
    from torch.optim.lr_scheduler import OneCycleLR
    if str(scheduler_cfg.type) != "OneCycleLR":
        raise SystemExit("该训练入口使用 OneCycleLR")
    runtime_cfg = deepcopy(scheduler_cfg)
    if "verbose" in signature(OneCycleLR).parameters:
        from pointcept.utils.scheduler import build_scheduler
        return build_scheduler(runtime_cfg, optimizer)
    options = {key: value for key, value in runtime_cfg.items()
               if key not in {"type", "verbose"}}
    return OneCycleLR(optimizer, **options)


def build_training_model(config):
    """DefaultSegmentorV2 的训练接口也保留分类分数，不额外跑骨干或改权重键。"""
    from types import MethodType
    from pointcept.models import build_model
    from pointcept.models.utils.structure import Point

    model = build_model(config)
    original = model.forward

    def forward(self, batch):
        if not self.training:
            return original(batch)
        point = self.backbone(Point(batch))
        logits = self.seg_head(point.feat if isinstance(point, Point) else point)
        result = {"seg_logits": logits}
        # 原点回填和类别平衡在各自训练入口构造完整目标。
        if not getattr(self, "custom_loss", False):
            result["loss"] = self.criteria(logits, batch["segment"])
        return result

    model.forward = MethodType(forward, model)
    return model
