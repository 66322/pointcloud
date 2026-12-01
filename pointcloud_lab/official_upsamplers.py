"""Frozen DINOv2-S/14 upsampling arms with a common trainable DITR projection."""
from importlib import import_module
from pathlib import Path
import sys
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

from .common import git_state
from .phase4_methods import DIVEUP_METHODS, SMALL_UPSAMPLER_SOURCES
from .training_models import freeze_dino, frozen_train


class DinoV2Small(nn.Module):
    output_channels = 384
    patch_size = 14

    def __init__(self, weight, initialize):
        from safetensors.torch import load_file
        from timm import create_model

        super().__init__()
        self.model = create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False,
                                  num_classes=0, dynamic_img_size=True)
        if initialize:
            self.model.load_state_dict(load_file(str(weight)), strict=True)

    def forward(self, image):
        if image.shape[-2:] != (224, 224):
            raise ValueError("The matched DINOv2-S/14 arm requires 224x224 camera input")
        [(maps, prefix)] = self.model.forward_intermediates(
            image, 1, norm=True, return_prefix_tokens=True, intermediates_only=True)
        return maps, prefix[:, 0]


DIVEUP_PIN = "14710442dd9eeecd2dd37f933ca9a23674f0eb4f"
DIVEUP_SHA256 = "2e8eea1f5e8234d3733cae91ce5d7f553833fdd6b592dec276a7553ef49cddf4"


def load_diveup(resources, initialize=True):
    """Load pinned author code and the published weights without hub downloads."""
    from hashlib import sha256

    repo = Path(resources["diveup_repo"]).resolve(strict=True)
    if resources["diveup_commit"] != DIVEUP_PIN or git_state(repo) != {"sha": DIVEUP_PIN, "dirty": ""}:
        raise ValueError(f"DiveUp requires clean checkout {DIVEUP_PIN}")
    sys.path.insert(0, str(repo))
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = import_module("src.model.naf")
        if not Path(module.__file__).resolve().is_relative_to(repo):
            raise ImportError("DiveUp src package did not resolve to its pinned checkout")
        model = module.DiveUp(dim=256, heads_attn=4, heads_rope=4, kernel_size=9, use_encoder=True,
                              rope_rescale=2.0, rope_base=100., img_layers=2)
    finally:
        sys.dont_write_bytecode = previous_bytecode
        sys.path.remove(str(repo))
    if initialize:
        weight = Path(resources["diveup_weight"]).resolve(strict=True)
        if sha256(weight.read_bytes()).hexdigest() != DIVEUP_SHA256:
            raise ValueError("DiveUp checkpoint does not match the published release asset")
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False).eval()
    model.train = MethodType(frozen_train, model)
    return model


def diveup_grid(model, maps, images):
    target = (2 * maps.shape[-2], 2 * maps.shape[-1])
    with torch.no_grad(), torch.autocast(device_type=maps.device.type, enabled=False):
        values = [model(rgb.float(), feat.float(), target)
                  for rgb, feat in zip(images.split(1), maps.split(1), strict=True)]
    output = torch.cat(values)
    if output.shape != (*maps.shape[:2], *target):
        raise ValueError(f"DiveUp changed the feature channels or registered grid size: {tuple(output.shape)}")
    return output.to(maps.dtype)


def load_upsampler(method, resources, initialize=True):
    if method == DIVEUP_METHODS[0]:
        return load_diveup(resources, initialize=initialize)
    name = SMALL_UPSAMPLER_SOURCES[method]
    try:
        repo = Path(resources[f"{name}_repo"]).resolve(strict=True)
        pin = resources[f"{name}_commit"]
        weight = Path(resources[f"{name}_s14_weight"]).resolve(strict=initialize)
    except (KeyError, FileNotFoundError) as error:
        raise ValueError(f"{name} needs a local official git checkout, pinned commit and S/14 checkpoint") from error
    source = git_state(repo)
    if source["sha"] != pin or source["dirty"]:
        raise ValueError(f"{name} checkout must be clean and match its configured commit")

    if name == "uplift":
        from safetensors.torch import load_file

        upsampler = torch.hub.load(str(repo), "uplift_dinov2_s14", source="local",
                                   pretrained=False, include_extractor=False, fast=False)
        if initialize:
            upsampler.load_state_dict(load_file(str(weight)), strict=True)
        upsampler.enable_iterative(1)
    elif name == "jafar":
        sys.path.insert(0, str(repo))
        try:
            module = import_module("src.upsampler.jafar")
            if not Path(module.__file__).resolve().is_relative_to(repo):
                raise ImportError("JAFAR's src package must resolve to the configured checkout")
            upsampler = module.JAFAR(input_dim=3, qk_dim=128, v_dim=384, kernel_size=1, num_heads=4)
        finally:
            sys.path.remove(str(repo))
        if initialize:
            checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
            upsampler.load_state_dict(checkpoint["jafar"], strict=True)

        def forward_on_input_device(self, image, features, output_size):
            # The pinned author's forward builds the coordinate grid on hard-coded CUDA.
            encoded = self.image_encoder(image)
            height, width = encoded.shape[-2:]
            coords = module.create_coordinate(height, width, device=encoded.device)
            tokens = self.rope(encoded.flatten(2).transpose(1, 2), coords)
            encoded = tokens.transpose(1, 2).reshape_as(encoded)
            values = self.upsample(encoded, features, output_size)
            return values.transpose(1, 2).unflatten(2, output_size)

        upsampler.forward = MethodType(forward_on_input_device, upsampler)
    else:
        upsampler = torch.hub.load(str(repo), "loftup_dinov2s", source="local", pretrained=False)
        if initialize:
            upsampler.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    upsampler.requires_grad_(False).eval()
    upsampler.train = MethodType(frozen_train, upsampler)
    return upsampler


def upsample_grid(upsampler, method, maps, images):
    target = (2 * maps.shape[-2], 2 * maps.shape[-1])
    if upsampler is None:
        return F.interpolate(maps, size=target, mode="bilinear", align_corners=False)
    if method == DIVEUP_METHODS[0]:
        return diveup_grid(upsampler, maps, images)
    name = SMALL_UPSAMPLER_SOURCES[method]
    output = []
    with torch.no_grad(), torch.autocast(device_type=maps.device.type, enabled=False):
        # Processing one guide at a time caps the official modules' intermediate memory.
        for values, image in zip(maps.split(1), images.split(1)):
            values, image = values.float(), image.float()
            if name == "uplift":
                grid = upsampler(image, values)
            elif name == "jafar":
                grid = upsampler(image, values, target)
            else:
                guide = F.interpolate(image, size=target, mode="bilinear", align_corners=False, antialias=True)
                grid = upsampler(values, guide)
            if grid.shape != (1, DinoV2Small.output_channels, *target):
                raise ValueError(f"{name} returned an unexpected S/14 upsampling grid: {tuple(grid.shape)}")
            output.append(grid)
    return torch.cat(output).to(maps.dtype)


def install_small_upsampling(model, image_module, method, resources, reloading=False):
    try:
        weight = Path(resources["dinov2_s14_weight"]).resolve(strict=not reloading)
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("Matched upsampling needs the DINOv2-S/14 checkpoint in addition to any local official git checkout") from error
    backbone = model.backbone
    channels = backbone.img_enc.output_channels
    backbone.img_enc = DinoV2Small(weight, initialize=not reloading)
    freeze_dino(backbone)
    modules = nn.ModuleDict({"projection": nn.Conv2d(DinoV2Small.output_channels, channels, 1)})
    if method in SMALL_UPSAMPLER_SOURCES or method == DIVEUP_METHODS[0]:
        modules["upsampler"] = load_upsampler(method, resources, initialize=not reloading)
    model.add_module("lab_phase4", modules)
    original = image_module.get_image_feat

    def extract(encoder, data):
        maps, prefix, patch = original(encoder, data)
        guides = data["image"].flatten(0, 1)
        upsampled = upsample_grid(modules["upsampler"] if "upsampler" in modules else None,
                                  method, maps.flatten(0, 1), guides)
        projected = modules["projection"](upsampled)
        return projected.unflatten(0, maps.shape[:2]), prefix, patch // 2

    image_module.get_image_feat = extract
