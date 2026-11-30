"""Apply fine-tuning overrides using the upstream configuration container types."""


def configure_optimizer(cfg, protocol):
    # Config.__setattr__ wraps a dict, but does not recursively wrap dicts inside
    # an assigned list. The upstream optimizer accesses each group's .lr/.keyword.
    from pointcept.utils.config import ConfigDict
    cfg.optimizer.lr = protocol["max_lr"]
    cfg.param_dicts = [ConfigDict(
        keyword=r"img_enc|block",
        lr=protocol["max_lr"] * protocol["block_lr_ratio"],
    )]
    if cfg.scheduler.type != "OneCycleLR":
        raise ValueError("This paired protocol expects the existing OneCycleLR scheduler")
    cfg.scheduler.max_lr = [protocol["max_lr"], protocol["max_lr"] * protocol["block_lr_ratio"]]


def build_training_scheduler(cfg, optimizer):
    """Preserve the pinned OneCycle schedule when Torch removes verbose."""
    from inspect import signature
    from torch.optim.lr_scheduler import OneCycleLR

    if cfg.type != "OneCycleLR":
        raise ValueError("This training entry uses OneCycleLR")
    if "verbose" in signature(OneCycleLR).parameters:
        from pointcept.utils.scheduler import build_scheduler
        return build_scheduler(cfg, optimizer)
    options = {key: value for key, value in cfg.items() if key not in {"type", "verbose"}}
    return OneCycleLR(optimizer, **options)
