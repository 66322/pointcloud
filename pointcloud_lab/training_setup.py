"""Apply fine-tuning overrides using the upstream configuration container types."""

from copy import deepcopy

from .common import write_json


def forward_phase_modules(model, *, detailed=False):
    import torch

    backbone = model.backbone
    point = getattr(backbone, "point", backbone)
    decoder = getattr(point, "dec", None)
    encoder = getattr(point, "enc", None)
    modules = {"image_encoder": backbone.img_enc, "point_embedding": getattr(point, "embedding", None),
               "point_encoder": encoder, "point_decoder": decoder}
    for ordinal, stage in enumerate(decoder.modules() if decoder is not None else ()):
        if hasattr(stage, "proj_image_feat"):
            modules[f"fusion_projection_{ordinal}"] = stage.proj_image_feat
    method = getattr(model, "lab_phase4", None)
    if isinstance(method, torch.nn.ModuleDict):
        modules.update((f"method_{name}", layer) for name, layer in method.items()
                       if name not in {"teacher", "teacher_head"})
    elif method is not None:
        modules["method"] = method
    if detailed:
        for path, layer in point.named_modules():
            if layer.__class__.__name__ in {"SerializedPooling", "SerializedUnpooling", "SerializedAttention"} or (
                    layer.__class__.__module__.startswith("spconv.") and hasattr(layer, "kernel_size")):
                modules[f"{layer.__class__.__name__}/{path}"] = layer
        for group, prefix in ((encoder, "encoder"), (decoder, "decoder")):
            if group is not None:
                modules.update((f"{prefix}/{name}", layer) for name, layer in group.named_children())
    return modules


class ForwardPhaseProfile:
    """CUDA events for the short existing training profile window."""

    def __init__(self, model):
        from collections import defaultdict
        import torch

        self.active = False
        self._handles = []
        self._torch = torch
        self._starts = defaultdict(list)
        self._events = defaultdict(list)
        self._totals = defaultdict(float)
        for name, layer in forward_phase_modules(model).items():
            if isinstance(layer, torch.nn.Module):
                self._handles.append(layer.register_forward_pre_hook(
                    lambda _mod, _args, name=name: self._begin(name)))
                self._handles.append(layer.register_forward_hook(
                    lambda _mod, _args, _out, name=name: self._end(name)))

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def sample(self):
        values = {f"module_{name}_ms": sum(start.elapsed_time(end) for start, end in pairs)
                  for name, pairs in self._events.items()}
        self._events.clear()
        return values

    def _event(self):
        event = self._torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _begin(self, name):
        if self.active:
            self._starts[name].append(self._event())

    def _end(self, name):
        if self.active:
            self._events[name].append((self._starts[name].pop(), self._event()))

    def summary(self, profiled_steps):
        for name, pairs in self._events.items():
            self._totals[name] += sum(start.elapsed_time(end) for start, end in pairs)
        self._events.clear()
        return {name: total / profiled_steps for name, total in self._totals.items()} if profiled_steps else {}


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


def build_training_optimizer(cfg, model):
    from pointcept.utils.optimizer import build_optimizer

    # Pointcept adds parameter tensors and compiled regexes to its arguments.
    return build_optimizer(deepcopy(cfg.optimizer), model, deepcopy(cfg.param_dicts))


def build_training_scheduler(cfg, optimizer):
    """Preserve the pinned OneCycle schedule when Torch removes verbose."""
    from inspect import signature
    from torch.optim.lr_scheduler import OneCycleLR

    if cfg.type != "OneCycleLR":
        raise ValueError("This training entry uses OneCycleLR")
    # The pinned builder attaches the live optimizer to its ConfigDict.
    runtime_cfg = deepcopy(cfg)
    if "verbose" in signature(OneCycleLR).parameters:
        from pointcept.utils.scheduler import build_scheduler
        return build_scheduler(runtime_cfg, optimizer)
    options = {key: value for key, value in runtime_cfg.items() if key not in {"type", "verbose"}}
    return OneCycleLR(optimizer, **options)


def write_training_provenance(path, metadata, scheduler_cfg):
    write_json(path, {
        **metadata,
        "scheduler": {**dict(scheduler_cfg), "step_on": "successful_optimizer_update"},
    })
