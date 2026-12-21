"""D0 训练装配：上游配置覆盖、DDP 包装、优化器/OneCycle 调度、AMP、冻结复核。

协议（configs/ditr_nuscenes_50ep.json → protocol）：

- 优化器 AdamW，weight decay 0.005；``^(?!.*img_enc).*block`` 组峰值 LR 0.0002，其余 0.002；
- OneCycleLR 以 50 轮**总步数**一次性构建，``pct_start=0.04``、``div_factor=10``、``final_div_factor=100``；
- 强制 ``cfg.sync_bn = False``（作者 nuScenes 日志关闭同步 BN，本实现也不调用 convert_sync_batchnorm）；
- 正式训练整网初始权重为空，DINOv2 ViT-L/14 由上游 ``build_model`` 从
  ``HF_HOME``（paths.hf_cache）离线加载，随后由 ``pipeline.freeze_vision`` 显式冻结；
- AMP 与 FlashAttention 用上游配置（``cfg.enable_amp``、上游模型实现），不覆盖。

DDP 默认 ``broadcast_buffers=False``（keep 每卡 BN 统计，不把跨卡调整当成等价于同步 BN）与
``find_unused_parameters=False``；两者都是**待服务器核对**的默认值，见 README「未验证」。
"""
from copy import deepcopy


def protocol_body(protocol):
    """接受整份配置 JSON（含 ``protocol`` 段）或已展开的协议体。

    ``train.py``/``evaluate.py`` 传整份 JSON，实验包的配置同样带 ``protocol`` 段；
    统一在这里展开一次，避免调用方各自判断。
    """
    return protocol["protocol"] if isinstance(protocol, dict) and "protocol" in protocol else protocol


def training_layout(protocol, world, args):
    """V3 核对已登记布局；旧协议按实际卡数分配全局批量。"""
    body = protocol_body(protocol)
    total = body["global_batch_size"]
    if args.probe_batch is not None:
        if world != 1 or args.probe_batch <= 0 or args.resume or args.epochs is not None:
            raise SystemExit("--probe-batch 只用于单卡新目录，传正整数，不与 --resume/--epochs 合用")
        total = args.probe_batch
    if world not in (1, 2) or total % world:
        raise SystemExit(f"无法将全局批量 {total} 平分给 {world} 张卡")
    if (protocol.get("v3") or {}).get("enabled"):
        from experiments.v3.protocol import verify_config_protocol_hash

        verify_config_protocol_hash(protocol)
        if (world != body["gpus"] or total != body["global_batch_size"]
                or total // world != body["batch_size"]):
            raise SystemExit("V3 实际卡数或 probe batch 与固定协议布局不一致；请使用登记的布局")
        return
    body.update(gpus=world, batch_size=total // world, global_batch_size=total)
    body["distributed"]["launcher"] = f"torchrun --nproc_per_node={world}"


def build_training_model(config, paths, *, probe):
    """实测可从历史文件单独取 ViT。正式训练仍由上游加载预训练 DINO。"""
    from pathlib import Path
    import sys
    import timm
    import torch
    from pointcept.models import build_model

    if not probe or not paths.get("weight"):
        return build_model(config), {"source": "timm_pretrained", "cache": paths["hf_cache"]}

    # 两种上游 DINO 包装均有 .vit，但 FrozenDINOv2 本身不是 nn.Module。
    source = Path(paths["weight"])
    if not source.is_file():
        raise FileNotFoundError(f"实测需要本地兼容权重，检查 paths.weight：{source}")
    repo = str(Path(__file__).resolve().parents[4])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from pointcloud_lab.model_init import checkpoint_only_dino_init

    with checkpoint_only_dino_init(timm):
        model = build_model(config)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    prefix = "backbone.img_enc.vit."
    visual = {key[len(prefix):]: tensor for name, tensor in state.items()
              if (key := name.removeprefix("module.")).startswith(prefix)}
    if not visual:
        raise ValueError(f"{source} 中没有 {prefix} 参数，不能用随机视觉特征继续实测")
    vit = model.backbone.img_enc.vit
    vit.load_state_dict(visual, strict=True)
    vit.requires_grad_(False).eval()
    print(f"实测只载入 {source.name} 中 {len(visual)} 个 {prefix} 张量，其他层全新初始化", flush=True)
    return model, {"source": "probe_compat_vit_only", "file": str(source),
                   "prefix": prefix, "tensors": len(visual), "strict": True}


def build_config(paths, protocol, output, *, evaluate):
    """上游作者配置 + D0 协议覆盖。返回 ``(cfg, audit)``，audit 记录被覆盖前的原值。"""
    from pointcept.engines.defaults import default_config_parser

    protocol = protocol_body(protocol)
    overrides = {"save_path": str(output), "resume": False, "weight": None,
                 "seed": protocol["seed"], "epoch": protocol["epochs"],
                 "eval_epoch": protocol["epochs"], "batch_size": protocol["batch_size"] * protocol.get("gpus", 1),
                 "num_worker": protocol["workers"] * protocol.get("gpus", 1), "wandb_project": None,
                 "evaluate": bool(evaluate)}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        if split in cfg.data:
            cfg.data[split].data_root = paths["data_root"]
    if "test" not in cfg.data:
        raise SystemExit("上游配置缺少 data.test（普通验证与终评的数据来源）")
    if not cfg.data.test.get("test_cfg"):
        raise SystemExit("上游配置缺少 data.test.test_cfg（分片与测试增强的来源）")

    backbone = cfg.model.get("backbone") or {}
    audit = {
        "mix_prob_config": cfg.get("mix_prob"),
        "sync_bn_config": cfg.get("sync_bn"),
        "optimizer_lr_config": cfg.optimizer.get("lr"),
        "weight_decay_config": cfg.optimizer.get("weight_decay"),
        "scheduler_config": dict(cfg.scheduler),
        "dinov2_frozen_config": backbone.get("dinov2_frozen",
                                             "未提供（上游结构开关，按作者配置使用）"),
        "test_aug_transform_config": repr(cfg.data.test.get("test_cfg", {}).get("aug_transform")),
        "enable_amp_config": cfg.get("enable_amp"),
    }

    # 本入口自己做验证与选模，不让上游 hooks 再跑一遍；验证用单次恒等变换（非 TTA）
    cfg.hooks = []
    cfg.mix_prob = float(protocol["mix_prob"])
    if not float(protocol["mix_prob"]) >= 0:
        raise SystemExit("mix_prob 非法")
    cfg.data.test.test_cfg.aug_transform = [[]]
    # 作者日志关闭同步 BN：跨卡调整不能默认为等价，这里显式关掉而不是留着配置值
    cfg.sync_bn = False
    if cfg.scheduler.type != "OneCycleLR":
        raise SystemExit(f"该协议要求 OneCycleLR，上游配置给的是 {cfg.scheduler.type}")
    configure_optimizer(cfg, protocol)
    return cfg, audit


def configure_optimizer(cfg, protocol):
    """按 D0 协议设置两组学习率（保持上游 OneCycleLR 约定）。"""
    from pointcept.utils.config import ConfigDict

    protocol = protocol_body(protocol)
    cfg.optimizer.lr = protocol["max_lr"]
    cfg.optimizer.weight_decay = protocol["weight_decay"]
    cfg.param_dicts = [ConfigDict(keyword=protocol["param_group_keyword"],
                                  lr=protocol["block_lr"])]
    scheduler = protocol["scheduler"]
    cfg.scheduler.pct_start = scheduler["pct_start"]
    cfg.scheduler.div_factor = scheduler["div_factor"]
    cfg.scheduler.final_div_factor = scheduler["final_div_factor"]
    cfg.scheduler.anneal_strategy = scheduler["anneal_strategy"]


def build_training_optimizer(cfg, model):
    from pointcept.utils.optimizer import build_optimizer

    return build_optimizer(deepcopy(cfg.optimizer), model, deepcopy(cfg.param_dicts))


def build_training_scheduler(scheduler_cfg, protocol, optimizer, total_steps):
    """保留上游 OneCycle 调度（Torch 新版本移除了 verbose 参数）。

    ``max_lr`` 按**实际参数组数**给（上游 build_optimizer 在给 param_dicts 时产生 2 组：
    其余参数一组、``^(?!.*img_enc).*block`` 一组），不写死顺序。
    """
    from inspect import signature

    from torch.optim.lr_scheduler import OneCycleLR

    protocol = protocol_body(protocol)
    if scheduler_cfg.type != "OneCycleLR":
        raise SystemExit("该训练入口使用 OneCycleLR")
    runtime_cfg = deepcopy(scheduler_cfg)
    runtime_cfg.total_steps = int(total_steps)
    peak, block = float(protocol["max_lr"]), float(protocol["block_lr"])
    groups = len(optimizer.param_groups)
    runtime_cfg.max_lr = [peak, block] if groups == 2 else (peak if groups == 1 else [peak] * groups)
    accepted = set(signature(OneCycleLR).parameters)
    options = {key: value for key, value in runtime_cfg.items() if key in accepted}
    if "verbose" not in accepted:
        return OneCycleLR(optimizer, **options)
    from pointcept.utils.scheduler import build_scheduler

    return build_scheduler(runtime_cfg, optimizer)


def amp_enabled(cfg):
    """AMP 跟随作者配置；缺字段按 Pointcept 常见默认 True 并记录。"""
    return bool(cfg.get("enable_amp", True))


def build_scaler(cfg):
    import torch

    return torch.amp.GradScaler("cuda") if amp_enabled(cfg) else None


def build_ddp(model, local_rank, protocol):
    """单进程或双进程 DDP。broadcast_buffers=False 保持每卡 BN 统计（与"不开 SyncBN"一致）。"""
    import torch

    protocol = protocol_body(protocol)
    distributed = protocol.get("distributed") or {}
    return torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank,
        broadcast_buffers=bool(distributed.get("broadcast_buffers", False)),
        find_unused_parameters=bool(distributed.get("find_unused_parameters", False)))


def apply_optimizer_step(scaler, optimizer, scheduler):
    """AMP 正常跳步：溢出时跳过本步并降 scale，不抛异常；只有成功更新才推进调度器。"""
    if scaler is None:
        optimizer.step()
        successful = True
        before_scale = after_scale = None
    else:
        before_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        after_scale = scaler.get_scale()
        successful = before_scale <= after_scale
    if successful:
        scheduler.step()
    return successful, before_scale, after_scale


def assert_replicas_consistent(model, world_size):
    """DDP 参数一致性抽查：AMP 跳步若只在部分卡发生，参数会静默分叉 —— 直接终止。"""
    import torch
    import torch.distributed as dist

    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    base = getattr(model, "module", model)
    chosen = None
    for param in base.parameters():
        if param.requires_grad and param.numel() >= 64:
            chosen = param.detach().reshape(-1)[:64].clone()
            break
    if chosen is None:
        return
    gathered = [torch.zeros_like(chosen) for _ in range(world_size)]
    dist.all_gather(gathered, chosen)
    for rank, value in enumerate(gathered[1:], start=1):
        if not torch.equal(gathered[0], value):
            raise RuntimeError(
                f"DDP 参数分叉：rank{rank} 与 rank0 不一致。请先核对 AMP 跳步是否两卡同步、"
                "以及是否需要 find_unused_parameters；训练已终止，不保存最佳权重。")
