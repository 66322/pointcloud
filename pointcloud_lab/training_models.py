"""Registered-DINO freezing, identity-initialized fusion gates and camera dropout."""
from types import MethodType, SimpleNamespace

import torch
from torch import nn

from .interventions import assign_variant
from .phase4_methods import LIDAR_DISTILL_METHODS, AUTONOMOUS_EXTERNAL_VISION, AUTONOMOUS_FUSED, BACKBONE_METHODS, BLOCKED_METHODS, FRESH_POINT_METHODS, NATIVE_HOOK_METHODS
from .sampling import LocalTokenAttention, assign_sampled, local_average, point_validity
from .training_protocol import METHODS, PROPOSAL_METHODS
from .validity import POOL_INTERVENTIONS, VISUAL_MEAN_METHODS, assign_patch_votes, install_visual_pool


class FusionGate(nn.Module):
    def __init__(self, channels, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(channels * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, point_feature, image_feature):
        return 1 + torch.tanh(self.net(torch.cat((point_feature, image_feature), dim=-1)))


def gated_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point = self.proj(point)
    parent = self.proj_skip(parent)
    image_feature = self.proj_image_feat(parent.image_feat)
    base = parent.feat + point.feat[inverse]
    parent.feat = base + self.lab_gate(base, image_feature) * image_feature
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def frozen_train(self, mode=True):
    # Keep the original registered module and checkpoint names.
    return nn.Module.train(self, False)


def freeze_dino(backbone):
    encoder = backbone.img_enc
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.train = MethodType(frozen_train, encoder)


class AssignmentPolicy:
    def __init__(self, backbone, original, method, protocol):
        self.backbone, self.original, self.method = backbone, original, method
        self.probability = .5 if method == "camera_dropout_half" else protocol["camera_dropout"]
        self.generator = torch.Generator(device="cpu").manual_seed(protocol["seed"] + 73)
        self.calls = self.dropped = 0

    def __call__(self, data, features, patch, missing=None):
        if self.method.startswith("valid_") or self.method in VISUAL_MEAN_METHODS:
            valid = point_validity(data, features, patch)
            data["lab_image_valid"] = valid.any(-1)
            if self.method == "redesign_patch_votes":
                return assign_patch_votes(data, features, patch, valid)
            if self.method in {"valid_isolated", "redesign_point_votes"}:
                return self.original(dict(data, image_mask=valid), features, patch, None)
        if self.method in {"center_select", "center_weighted", "bilinear", "local_attention"}:
            return assign_sampled(data, features, patch, missing, mode=self.method,
                                  local=getattr(self.backbone, "lab_local", None))
        if self.method == "local_average":
            return self.original(data, local_average(features), patch, missing)
        if self.method == "mean":
            return assign_variant(data, features, patch, missing, mode="mean")
        if self.method not in {"camera_dropout", "whole_camera_dropout",
                               "camera_dropout_half", "uniform_camera_dropout"} or not self.backbone.training:
            return self.original(data, features, patch, missing)
        shape = (features.shape[0], 1) if self.method == "whole_camera_dropout" else features.shape[:2]
        if self.method == "uniform_camera_dropout":
            counts = torch.randint(0, features.shape[1] + 1, (features.shape[0], 1), generator=self.generator)
            ranks = torch.rand(features.shape[:2], generator=self.generator).argsort(dim=1).argsort(dim=1)
            keep = ranks < counts
        else:
            keep = (torch.rand(shape, generator=self.generator) >= self.probability).expand(features.shape[:2])
        self.calls += 1
        self.dropped += int((~keep).sum())
        offsets = data.get("unmix3d_offset", data["offset"]).long()
        lengths = torch.diff(torch.cat((offsets.new_zeros(1), offsets)))
        if len(lengths) != features.shape[0]:
            raise ValueError("Camera dropout/image batch offsets disagree")
        point_keep = torch.repeat_interleave(
            keep.to(offsets.device), lengths, dim=0, output_size=data["image_mask"].shape[0])
        modified = dict(data)
        modified["image_mask"] = data["image_mask"] & point_keep
        return self.original(modified, features, patch, missing)


def run_point_backbone(backbone, point_type, data):
    """Run the point path from DITR f66d1da after the image-assignment boundary."""
    point = point_type(data)
    point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
    point.sparsify()
    point = backbone.enc(backbone.embedding(point))
    return point if backbone.cls_mode else backbone.dec(point)


def install_treatment(model, image_module, method, protocol, *, extract=None, assign=None,
                      resources=None, reloading=False, teacher_training=False):
    if method not in METHODS:
        raise ValueError("Unsupported training treatment")
    if method in BLOCKED_METHODS:
        raise ValueError(f"{method}: {BLOCKED_METHODS[method]}")
    backbone = model.backbone
    if getattr(backbone, "lab_treatment", None) is not None:
        raise ValueError("A treatment is already installed on this model")
    backbone.lab_treatment = method
    if method == "b5_dinov3_vitl16" or method.endswith("_dinov3"):
        from .image_branch import load_dinov3

        backbone.img_enc = load_dinov3(resources or {}, initialize=not reloading)
    if method in AUTONOMOUS_EXTERNAL_VISION:
        from .autonomous import load_vision_backbone

        backbone.img_enc = load_vision_backbone(method, resources or {}, initialize=not reloading)
    if ((method in AUTONOMOUS_FUSED and method not in AUTONOMOUS_EXTERNAL_VISION)
            or (method in BACKBONE_METHODS and method.endswith("_dinov2"))) and not reloading:
        checkpoint = torch.load((resources or {})["weight"], map_location="cpu", weights_only=False)
        prefix = "backbone.img_enc."
        full = {name.removeprefix("module."): value for name, value in checkpoint["state_dict"].items()}
        backbone.img_enc.load_state_dict({name[len(prefix):]: value for name, value in full.items()
                                         if name.startswith(prefix)}, strict=True)
    freeze_dino(backbone)
    # Keep strategy state instance-local. Upstream functions are shared by all
    # models in the process, including the checkpoint reloading comparison.
    image_module = SimpleNamespace(**{
        name: getattr(image_module, name, None)
        for name in ("Point", "SerializedPooling", "SerializedUnpooling",
                     "get_image_feat", "assign_image_feat")
    })
    if extract is not None:
        image_module.get_image_feat = extract
    if assign is not None:
        image_module.assign_image_feat = assign
    if protocol.get("proposal_inputs"):
        if method != "control":
            from .proposal_model import install_proposal
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(protocol["seed"] + 41).get_state())
                install_proposal(model, image_module, method, protocol)
        else:
            # Keep full geometric coordinates through resize/flip, then mask camera evidence.
            original_assign = image_module.assign_image_feat

            def proposed_control(data, features, patch, missing=None):
                offsets = data.get("unmix3d_offset", data["offset"]).long()
                lengths = torch.diff(offsets, prepend=offsets.new_zeros(1))
                keep = data["lab_keep"].repeat_interleave(lengths, dim=0,
                                                           output_size=len(data["image_mask"]))
                return original_assign(dict(data, image_mask=data["image_mask"] & keep),
                                       features, patch, missing)

            image_module.assign_image_feat = proposed_control
    if method == "local_attention":
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(protocol["seed"] + 41).get_state())
            backbone.add_module("lab_local", LocalTokenAttention(
                backbone.img_enc.output_channels, protocol["gate_hidden"]))
    if method in POOL_INTERVENTIONS:
        install_visual_pool(model, image_module, method)
    if method == "gate":
        # Initialize new CPU modules without changing the pretrained model's RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(protocol["seed"] + 41).get_state())
            count = 0
            for module in list(backbone.modules()):
                if isinstance(module, image_module.SerializedUnpooling):
                    linear = next(x for x in module.proj.modules() if isinstance(x, nn.Linear))
                    gate = FusionGate(linear.out_features, protocol["gate_hidden"])
                    module.add_module("lab_gate", gate.to(device=linear.weight.device, dtype=linear.weight.dtype))
                    module.forward = MethodType(gated_unpool_forward, module)
                    count += 1
        if count != 4:
            raise ValueError(f"Expected four DITR decoder injection stages, found {count}")
    policy = AssignmentPolicy(backbone, image_module.assign_image_feat, method, protocol)
    image_module.assign_image_feat = policy
    if method in NATIVE_HOOK_METHODS:
        from .phase4_hooks import install_phase4_treatment
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(protocol["seed"] + 41).get_state())
            install_phase4_treatment(model, image_module, method, protocol, policy, resources=resources,
                                     reloading=reloading, teacher_training=teacher_training)
    if method not in PROPOSAL_METHODS[1:] and image_module.Point is not None:
        def forward(self, data):
            maps, _, patch = image_module.get_image_feat(self.img_enc, data)
            inputs = dict(data)
            inputs["image_feat"] = image_module.assign_image_feat(
                inputs, maps, patch, self.missing_feature_embedding)
            return run_point_backbone(self, image_module.Point, inputs)

        if method not in FRESH_POINT_METHODS and method not in {"b9_lidar_only", *LIDAR_DISTILL_METHODS}:
            backbone.forward = MethodType(forward, backbone)
    return policy


def load_full_state(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = {key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return checkpoint


def mmpareto_weights(primary_norm2, auxiliary_norm2, dot, gamma=1.5):
    """Two-objective Pareto direction and summed-gradient magnitude (Eq. 5, 16)."""
    separation = (primary_norm2 + auxiliary_norm2 - 2 * dot).clamp_min(1e-24)
    alpha = torch.where(dot < 0, ((auxiliary_norm2 - dot) / separation).clamp(0, 1), .5)
    beta = 1 - alpha
    norm = (alpha.square() * primary_norm2 + beta.square() * auxiliary_norm2
            + 2 * alpha * beta * dot).clamp_min(0).sqrt()
    magnitude = (primary_norm2 + auxiliary_norm2 + 2 * dot).clamp_min(0).sqrt()
    nonconflict = gamma * magnitude / norm.clamp_min(1e-12)
    multiplier = torch.where(norm > 1e-12, nonconflict, 0.)
    cosine = dot / (primary_norm2 * auxiliary_norm2).clamp_min(1e-24).sqrt()
    factors = (alpha * multiplier, beta * multiplier)
    return factors, cosine


def backward_mmpareto(model, result, scale, factor):
    primary, pointwise, visual = result["lab_mmpareto"]
    groups = {
        "point_encoder": (pointwise, [p for name, p in model.backbone.named_parameters()
                                      if p.requires_grad and name.startswith(("embedding.", "embed.", "enc."))]),
        "visual_adapter": (visual, list(model.lab_phase4["modality_image_encoder"].parameters())),
    }
    replacements, cosines = [], {}
    for name, (unimodal_loss, parameters) in groups.items():
        a = torch.autograd.grad(scale(primary), parameters, retain_graph=True, allow_unused=True)
        b = torch.autograd.grad(scale(unimodal_loss), parameters, retain_graph=True, allow_unused=True)
        energy_a = sum((x.float() / factor).square().sum() for x in a if x is not None)
        energy_b = sum((x.float() / factor).square().sum() for x in b if x is not None)
        dot = sum(((x.float() / factor) * (y.float() / factor)).sum()
                  for x, y in zip(a, b) if x is not None and y is not None)
        coefficients, cosines[name] = mmpareto_weights(*(torch.as_tensor(v, device=primary.device)
                                                       for v in (energy_a, energy_b, dot)))
        for parameter, x, y in zip(parameters, a, b):
            if x is not None or y is not None:
                replacements.append((parameter, (coefficients[0] * x if x is not None else 0)
                                     + (coefficients[1] * y if y is not None else 0)))
    scale(result["loss"]).backward()
    for parameter, updated in replacements:
        parameter.grad = updated
    result["lab_modality_gradient_cosines"] = cosines


def backward_treatment(model, result, scaler=None):
    """Optionally project conflicting auxiliary gradients on the shared head."""
    scale = scaler.scale if scaler is not None else lambda value: value
    if "lab_sam" in result:
        from .modality_sam import backward_sam

        return backward_sam(model, result, scale, scaler.get_scale() if scaler is not None else 1.)
    if "lab_mmpareto" in result:
        return backward_mmpareto(model, result, scale, scaler.get_scale() if scaler is not None else 1.)
    if "lab_aux_loss" not in result:
        scale(result["loss"]).backward()
        return
    params = tuple(model.seg_head.parameters())
    primary = torch.autograd.grad(scale(result["lab_primary_loss"]), params, retain_graph=True)
    auxiliary = torch.autograd.grad(scale(result["lab_aux_loss"]), params, retain_graph=True)
    # Compute the angle unscaled to avoid overflow with mixed precision.
    factor = scaler.get_scale() if scaler is not None else 1.
    dot = sum(((p.float() / factor) * (a.float() / factor)).sum() for p, a in zip(primary, auxiliary))
    norm = sum((p.float() / factor).square().sum() for p in primary)
    aux_norm = sum((a.float() / factor).square().sum() for a in auxiliary)
    result["lab_gradient_cosine"] = dot / (norm * aux_norm).clamp_min(1e-24).sqrt()
    conflict = (dot / norm.clamp_min(1e-12)).clamp_max(0.)
    scale(result["loss"]).backward()
    for parameter, grad in zip(params, primary):
        parameter.grad.sub_(conflict * grad)


def after_treatment_update(model):
    update = getattr(model, "lab_after_update", None)
    if update is not None:
        update()
