"""F0 训练配置装配：模型/优化器/调度/AMP 与上游配置覆盖。

迁移自 ``origin/codex/redesign-202612-implementation`` 的
``pointcloud_lab/training_setup.py``（``configure_optimizer`` / ``build_training_optimizer`` /
``build_training_scheduler``）与 ``pointcloud_lab/model_init.py``（``checkpoint_only_dino_init``）。

协议里的 ``block_lr_ratio`` **确实生效**：``img_enc|block`` 参数组使用
``max_lr * block_lr_ratio``，OneCycleLR 的 max_lr 也按 [max_lr, max_lr*ratio] 设置。
"""
from contextlib import contextmanager
from copy import deepcopy


@contextmanager
def checkpoint_only_dino_init(timm_module):
    """先建 DINO 结构、跳过它的联网预训练权重；随后必须严格加载 DITR 检查点。"""
    original = timm_module.create_model

    def create_model(model_name, *args, **kwargs):
        if isinstance(model_name, str) and "dinov2" in model_name.lower():
            if args:
                args = (False,) + args[1:]
                kwargs.pop("pretrained", None)
            else:
                kwargs["pretrained"] = False
        return original(model_name, *args, **kwargs)

    timm_module.create_model = create_model
    try:
        yield
    finally:
        timm_module.create_model = original


def configure_optimizer(cfg, protocol):
    """按协议设置优化器学习率与 block 参数组（保持上游 OneCycleLR 约定）。"""
    from pointcept.utils.config import ConfigDict
    cfg.optimizer.lr = protocol["max_lr"]
    cfg.param_dicts = [ConfigDict(keyword=r"img_enc|block",
                                  lr=protocol["max_lr"] * protocol["block_lr_ratio"])]
    if cfg.scheduler.type != "OneCycleLR":
        raise ValueError("该配对协议要求使用 OneCycleLR")
    cfg.scheduler.max_lr = [protocol["max_lr"], protocol["max_lr"] * protocol["block_lr_ratio"]]


def build_training_optimizer(cfg, model):
    from pointcept.utils.optimizer import build_optimizer
    return build_optimizer(deepcopy(cfg.optimizer), model, deepcopy(cfg.param_dicts))


def build_training_scheduler(cfg, optimizer):
    """保留上游 OneCycle 调度（Torch 新版本移除了 verbose 参数）。"""
    from inspect import signature
    from torch.optim.lr_scheduler import OneCycleLR
    if cfg.type != "OneCycleLR":
        raise ValueError("该训练入口使用 OneCycleLR")
    runtime_cfg = deepcopy(cfg)
    if "verbose" in signature(OneCycleLR).parameters:
        from pointcept.utils.scheduler import build_scheduler
        return build_scheduler(runtime_cfg, optimizer)
    options = {key: value for key, value in runtime_cfg.items() if key not in {"type", "verbose"}}
    return OneCycleLR(optimizer, **options)


TRAIN_OVERRIDES = {"wandb_project": None, "evaluate": False,
                   "model.backbone.dinov2_frozen": False}


def build_config(paths, protocol, output):
    """上游配置 + 本实验协议覆盖（epochs/batch/seed/workers 全部来自协议）。"""
    from pointcept.engines.defaults import default_config_parser

    overrides = dict(TRAIN_OVERRIDES,
                     save_path=str(output), weight=paths["weight"], resume=False,
                     seed=protocol["seed"], epoch=protocol["epochs"],
                     eval_epoch=protocol["epochs"], batch_size=protocol["batch_size"],
                     num_worker=protocol["workers"])
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    # 本实验自己管 checkpoint 与评测节奏，不让上游 hooks 再跑一遍验证
    cfg.hooks = []
    configure_optimizer(cfg, protocol)
    return cfg
