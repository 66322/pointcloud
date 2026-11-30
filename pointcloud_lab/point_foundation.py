"""Frozen official Pointcept encoders on nuScenes geometry with matched random probes."""
from importlib import import_module
from pathlib import Path
import sys
from types import MethodType

import torch
from torch import nn

from .common import git_state, sha256
from .phase4_methods import POINT_PROBE_METHODS, point_probe_runtime_error
from .phase4_multimodal import model_result
from .training_models import frozen_train


def pointcept_api(resources):
    try:
        directory = Path(resources["pointcept_ptv3_repo"]).resolve(strict=True)
        pin = resources["pointcept_ptv3_commit"]
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("Point probes need a local official git checkout and pinned commit") from error
    source = git_state(directory)
    if source["sha"] != pin or source["dirty"]:
        raise ValueError("Pointcept PTv3 checkout must be clean and match its configured commit")
    if reason := point_probe_runtime_error():
        raise RuntimeError(reason)
    source_dir = directory / "src"
    sys.path.insert(0, str(source_dir))
    try:
        api = import_module("point_transformer_v3")
    finally:
        sys.path.remove(str(source_dir))
    if not Path(api.__file__).resolve().is_relative_to(source_dir):
        raise ImportError("Pointcept PTv3 imported a different package than the configured checkout")
    return api


class PointProbeBackbone(nn.Module):
    def __init__(self, api, encoder, preset):
        super().__init__()
        self.api, self.preset = api, preset
        self.color = 127.5 if api.get_preset(preset).prepare.color_range == "signed" else 0.
        self.encoder = encoder.requires_grad_(False).eval()
        self.encoder.train = MethodType(frozen_train, self.encoder)
        self.img_enc = nn.Identity().eval()
        self.img_enc.train = MethodType(frozen_train, self.img_enc)
        self.register_state_dict_post_hook(self.omit_frozen)
        self.register_load_state_dict_pre_hook(self.restore_frozen)

    @staticmethod
    def omit_frozen(module, state, prefix, _metadata):
        for key in [key for key in state if key.startswith(prefix + "encoder.")]:
            del state[key]

    @staticmethod
    def restore_frozen(module, state, prefix, *_):
        # This checkpointer reconstructs the immutable external weights on build.
        for key, value in module.encoder.state_dict().items():
            state.setdefault(prefix + "encoder." + key, value)

    @torch.no_grad()
    def forward(self, data):
        coords = data["coord"].float()
        ends = data.get("unmix3d_offset", data["offset"]).tolist()
        start, items = 0, []
        for end in ends:
            points = coords[start:end]
            if len(points) == 0:
                raise ValueError("Point probe received an empty nuScenes frame")
            items.append(self.api.prepare(points, color=torch.full_like(points, self.color),
                                          normal=torch.zeros_like(points), preset=self.preset,
                                          scale=.2, center=False, pick="first"))
            start = end
        if start != len(coords):
            raise ValueError("Point probe offsets do not cover all input points")
        output = self.api.upcast(self.encoder(self.api.collate([point for point, _ in items])))
        start, rows = 0, []
        for (_, inverse), end in zip(items, output.offset.tolist(), strict=True):
            rows.append(output.feat[start:end][inverse])
            start = end
        return torch.cat(rows, 0).float()


def build_point_probe(method, resources, seed):
    api = pointcept_api(resources)
    preset, pretrained = POINT_PROBE_METHODS[method]
    spec = api.get_preset(preset)
    if pretrained:
        weight = Path(resources[f"{preset}_weight"]).resolve(strict=True)
        if weight.stat().st_size != spec.weights.size or sha256(weight) != spec.weights.sha256:
            raise ValueError(f"Pointcept {preset} checkpoint does not match the official release")
        encoder = api.load(preset, device="cpu", precision="auto", warmup=False, head=False, weights=weight)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            encoder = api.PointTransformerV3(config=api.Config.from_dict(spec.config),
                                            precision="auto")
    return PointProbeBackbone(api, encoder, preset)


def install_point_probe(model, method, resources, seed):
    with torch.random.fork_rng(devices=[]):
        model.backbone = build_point_probe(method, resources, seed)
    channels = model.backbone.encoder.feature_channels
    model.lab_phase4 = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128), nn.GELU())
    model.seg_head = nn.Linear(128, model.seg_head.out_features)

    def forward(self, data):
        features = self.lab_phase4(self.backbone(data))
        return model_result(self, self.seg_head(features), data)

    model.forward = MethodType(forward, model)
