"""P1 训练配置装配：上游配置覆盖、优化器/OneCycleLR、AMP、DINO 结构初始化。

迁移自分支 ``training_setup.py``（``configure_optimizer`` / ``build_training_optimizer`` /
``build_training_scheduler``）与 ``model_init.py``（``checkpoint_only_dino_init``）。
协议里的 ``block_lr_ratio`` 真实生效（``img_enc|block`` 参数组 lr 乘以该比例）。
"""
from contextlib import contextmanager
from copy import deepcopy


@contextmanager
def checkpoint_only_dino_init(timm_module):
    """先建 DINO 结构、跳过联网预训练权重；纯点路径随后把 img_enc 换成 Identity。"""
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
    from pointcept.utils.config import ConfigDict
    cfg.optimizer.lr = protocol["max_lr"]
    cfg.param_dicts = [ConfigDict(keyword=r"img_enc|block",
                                  lr=protocol["max_lr"] * protocol["block_lr_ratio"])]
    if cfg.scheduler.type != "OneCycleLR":
        raise ValueError("该协议要求使用 OneCycleLR")
    cfg.scheduler.max_lr = [protocol["max_lr"], protocol["max_lr"] * protocol["block_lr_ratio"]]


def build_training_optimizer(cfg, model):
    from pointcept.utils.optimizer import build_optimizer
    return build_optimizer(deepcopy(cfg.optimizer), model, deepcopy(cfg.param_dicts))


def build_training_scheduler(cfg, optimizer):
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
    from pointcept.engines.defaults import default_config_parser

    overrides = dict(TRAIN_OVERRIDES,
                     save_path=str(output), weight=paths["weight"], resume=False,
                     seed=protocol["seed"], epoch=protocol["epochs"],
                     eval_epoch=protocol["epochs"], batch_size=protocol["batch_size"],
                     num_worker=protocol["workers"])
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    cfg.hooks = []
    configure_optimizer(cfg, protocol)
    return cfg


def build_eval_config(paths, protocol, output):
    from pointcept.engines.defaults import default_config_parser

    overrides = {"save_path": str(output), "weight": paths["weight"], "resume": False,
                 "seed": protocol["seed"], "epoch": protocol["epochs"], "wandb_project": None,
                 "evaluate": True, "model.backbone.dinov2_frozen": False}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    cfg.hooks = []
    return cfg
