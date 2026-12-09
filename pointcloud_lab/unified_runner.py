"""Verify the fourth-stage methods with a causal mock or one real nuScenes frame."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from .common import fresh_dir, git_state, read_json, timestamp, write_json
from .phase4_methods import INCIDENCE_METHODS, LIDAR_DISTILL_METHODS, AUTONOMOUS_C, BACKBONE_METHODS, BLOCKED_METHODS, EXTERNAL_METHODS, DEPTH_METHODS, DINO_TRAINABLE_METHODS, FRESH_POINT_METHODS, NATIVE_HOOK_METHODS, RAW_DEPTH_METHODS, RING_METHODS, TEMPORAL_METHODS, PAST_IMAGE_METHODS, POINT_ONLY_METHODS
from .training_protocol import validate_protocol
from .phase4_methods import AUTONOMOUS_PMM, AUTONOMOUS_PROPAGATION, AUTONOMOUS_REGION, PURE_DETAIL_METHODS
from .point_lineage import C0_METHODS, validate_c0


FRESH_SMOKE_METHODS = PURE_DETAIL_METHODS | {"b9_fresh_lidar", "autonomy_lite_only"}
NEIGHBOR_SMOKE_METHODS = {"ptv3_b34_boundary", "autonomy_c_prop_fixed", "autonomy_c_prop_reliable"}
VISUAL_RECOVERY_SMOKE_METHODS = {"b1_anchorup_l14_official", "b1_grid_2x_linear", "b3_official_freqfusion",
                                 "b3_freqfusion_projection_guard", "b3_freqfusion_pair_control"}
VIEW_SMOKE_TARGETS = {
    "p_center": "lab_fusion.inject", "p_asym": "lab_fusion.to_image",
    "p_asym_independent": "lab_fusion.to_image",
    "p_offset": "lab_fusion.offset", "p_offset_metric": "lab_fusion.offset",
    "p_offset_metric_local": "lab_fusion.offset", "p_offset_token_template": "lab_fusion.offset",
    "p_offset_cov_constant": "lab_fusion.offset", "p_offset_cov_geometry": "lab_fusion.offset",
    "p_detail_uniform": "lab_fusion.pixel_refine", "p_detail_geometry": "lab_fusion.pixel_refine",
    "p_gate_appearance": "lab_fusion.appearance", "p_gate_factored": "lab_fusion.appearance",
    "p_context_fixed": "lab_fusion.context", "p_context_adaptive": "lab_fusion.context",
    "p_state_uniform": ".lab_state_token.", "p_state_reason": ".lab_state_token.",
    "p_state_pool": ".lab_state_token.", "b25_route_dense": ".proj_image_feat.",
    "b25_route_fixed": ".proj_image_feat.", "b25_route_support": ".proj_image_feat.",
    "autonomy_redesign_residual_joint": "lab_phase4.2.",
    "autonomy_redesign_residual_isolated": "lab_phase4.2.",
    **dict.fromkeys(AUTONOMOUS_REGION, "lab_phase4.detail"),
    "autonomy_region_semantic": "lab_phase4.semantic",
}


def mock_ditr():
    import torch
    from torch import nn

    class Point(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

        def serialization(self, order, **_):
            keys = self.coord[:, 1 if order == ("hilbert",) else 0]
            start, chunks = 0, []
            for end in self.offset.tolist():
                chunks.append(keys[start:end].argsort() + start)
                start = end
            indices = torch.cat(chunks)
            self.serialized_order = indices[None]
            self.serialized_inverse = indices.argsort()[None]
            self.serialized_depth = 3
            grid = self.get("grid_coord", self.coord.floor())
            self.serialized_code = grid[:, :1].T.long() << 3

        def sparsify(self):
            pass

    class Pool(nn.Module):
        reduce = "max"

        def forward(self, point):
            out = Point(feat=point.feat, coord=point.coord, offset=point.offset,
                        pooling_parent=point, pooling_inverse=torch.arange(len(point.feat), device=point.feat.device))
            if "image_feat" in point:
                out.image_feat = point.image_feat
            return out

    class PointLinear(nn.Sequential):
        def forward(self, value):
            if isinstance(value, Point):
                value.feat = super().forward(value.feat)
                return value
            return super().forward(value)

    class Unpool(nn.Module):
        traceable = True

        def __init__(self):
            super().__init__()
            self.proj = PointLinear(nn.Linear(16, 16))
            self.proj_skip = PointLinear(nn.Linear(16, 16))
            self.proj_image_feat = nn.Sequential(nn.Linear(16, 16), nn.BatchNorm1d(16))

        def forward(self, point):
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = self.proj_skip(parent.feat) + self.proj(point.feat)[inverse] + self.proj_image_feat(parent.image_feat)
            return parent

    class ToyViTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(16, 48)

        def forward(self, tokens):
            return tokens + self.attn.qkv(tokens).reshape(*tokens.shape[:2], 3, 16).mean(2)

    class ToyViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(3, 16, 4, stride=4)
            self.blocks = nn.ModuleList(ToyViTBlock() for _ in range(2))

        def forward_intermediates(self, image, indices=None, **_):
            maps = self.patch(image)
            values = maps.flatten(2).transpose(1, 2)
            layers = []
            for block in self.blocks:
                values = block(values)
                layers.append(values.transpose(1, 2).reshape_as(maps))
            return values, layers if indices is None else [layers[index] for index in indices]

    class ImageEncoder(nn.Module):
        output_channels, patch_size = 16, 4

        def __init__(self):
            super().__init__()
            self.vit = ToyViT()

        def forward(self, image):
            tokens, maps = self.vit.forward_intermediates(image)
            return maps[-1], tokens[:, 0]

    def extract(encoder, data):
        image = data["image"]
        b, v = image.shape[:2]
        maps, cls = encoder(image.flatten(0, 1))
        return maps.reshape(b, v, *maps.shape[1:]), cls.reshape(b, v, -1), encoder.patch_size

    def assign(data, maps, patch, missing=None):
        from .interventions import assign_variant
        return assign_variant(data, maps, patch, missing, mode="last")

    class Backbone(nn.Module):
        cls_mode, shuffle_orders, order = False, False, "z"

        def __init__(self):
            super().__init__()
            self.img_enc = ImageEncoder()
            self.missing_feature_embedding = None
            self.embed = nn.Linear(4, 16)
            self.enc = nn.Sequential(*(Pool() for _ in range(4)))
            self.dec = nn.Sequential(*(Unpool() for _ in range(4)))

        def embedding(self, point):
            point.feat = self.embed(point.feat)
            return point

        def forward(self, data):
            maps, _, patch = extract(self.img_enc, data)
            return self.dec(self.enc(self.embedding(Point(dict(data, image_feat=assign(data, maps, patch))))))

    class Segmentor(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone()
            self.seg_head = nn.Linear(16, 16)
            self.criteria = nn.CrossEntropyLoss(ignore_index=-1)

        def forward(self, data):
            logits = self.seg_head(self.backbone(data).feat)
            if self.training:
                return {"loss": self.criteria(logits, data["segment"])}
            return {"seg_logits": logits}

    api = SimpleNamespace(Point=Point, SerializedPooling=Pool, SerializedUnpooling=Unpool,
                          assign_image_feat=assign, get_image_feat=extract)
    return Segmentor, api


def read_protocol(path):
    payload = read_json(path)
    if payload.get("schema") == "proposal_v1":
        return validate_protocol(dict(payload["protocol"], seed=payload["seeds"][0]))
    return validate_protocol(payload.get("screen_protocol", payload))


def verify_update(model, train_input, optimizer, *, scaler=None, device="cpu", amp=False, steps=1,
                  require_point_update=False, mechanism=None, parameter_target=None):
    import torch
    from .phase4_methods import LSS_METHODS, REDESIGN_BLUR_METHODS, SLOT_METHODS
    from .training_models import after_treatment_update, backward_treatment

    groups = [p for name, p in model.named_parameters() if p.requires_grad and (
        "lab_phase4." in name or "lab_fusion." in name or "lab_point_gate." in name or "lab_missing_token" in name
        or name.startswith("backbone.img_enc."))]
    head = model.seg_head.weight if require_point_update else None
    if head is not None:
        groups.append(head)
    detail = (model.lab_phase4["point_detail"].mlp[-1].weight
              if mechanism in {"ptv3_b33_absolute", "ptv3_b33_relative"} else None)
    if mechanism in LSS_METHODS:
        detail = model.lab_phase4["local_structure"].net[-1].weight
    if mechanism in SLOT_METHODS:
        detail = model.lab_phase4["semantic_slots"].classify[-1].weight
    if mechanism in REDESIGN_BLUR_METHODS:
        detail = model.lab_token_residual.project[-1].weight
    predictor = model.lab_pmm[-1].weight if mechanism in AUTONOMOUS_PMM else None
    tracked = detail if detail is not None else predictor
    tracked_before = tracked.detach().clone() if tracked is not None else None
    if tracked is not None and id(tracked) not in {id(p) for p in groups}:
        groups.append(tracked)
    targets = {name: p for name, p in model.named_parameters()
               if parameter_target and parameter_target in name and p.requires_grad}
    if parameter_target and not targets:
        raise RuntimeError(f"No trainable mechanism parameter matches {parameter_target}")
    target_before = {name: p.detach().clone() for name, p in targets.items()}
    target_grads = {}
    parameters = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if any(id(p) not in parameters for p in [*groups, *targets.values()]):
        raise RuntimeError("New trainable parameters are missing from the optimizer")
    before = [p.detach().clone() for p in groups]
    connected = point_changed = False
    mechanism_evidence = {}
    if mechanism:
        train_input = dict(train_input, lab_mechanism_stats=True,
                           lab_boundary_gradient_probe=mechanism == "ptv3_b34_boundary",
                           lab_pmm_gradient_probe=mechanism == "autonomy_c_pmm",
                           lab_validate_appearance=mechanism in REDESIGN_BLUR_METHODS)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=amp):
            result = model(train_input)
        loss = result["loss"]
        if not loss.isfinite():
            raise RuntimeError(f"Non-finite smoke loss: {loss.detach().item()}")
        if mechanism == "ptv3_b34_boundary":
            boundary, features = result["lab_boundary_graph"]
            actual, = torch.autograd.grad(loss, features, retain_graph=True)
            control, = torch.autograd.grad(loss - boundary, features, retain_graph=True)
            delta = (actual.float() - control.float()).norm().item()
            if not 0 < delta < float("inf"):
                raise RuntimeError("B34 smoke frame did not exercise boundary gradients; select --frame-index")
            mechanism_evidence["boundary_feature_gradient_delta_l2"] = delta
        if mechanism in AUTONOMOUS_PMM:
            if int(result.get("lab_pmm_points", 0)) == 0:
                raise RuntimeError("PMM smoke frame has no legal withheld target; select --frame-index")
            if mechanism == "autonomy_c_pmm":
                auxiliary, features = result["lab_pmm_graph"]
                gradient, = torch.autograd.grad(auxiliary, features, retain_graph=True)
                norm = gradient.detach().float().norm().item()
                if not 0 < norm < float("inf"):
                    raise RuntimeError("PMM loss did not send a finite nonzero gradient to point features")
                mechanism_evidence["pmm_point_feature_gradient_l2"] = norm
        if mechanism == "redesign_blur_consistency":
            auxiliary, maps = result["lab_appearance_graph"]
            gradient, = torch.autograd.grad(auxiliary, maps, retain_graph=True)
            norm = gradient.float().norm().item()
            if not 0 < norm < float("inf"):
                raise RuntimeError("Appearance smoke needs nonidentical supported clean/blurred tokens")
            mechanism_evidence["appearance_token_gradient_l2"] = norm
        if "lab_mechanism_stats" in result:
            mechanism_evidence.update({k: float(v) for k, v in result["lab_mechanism_stats"].items()})
        backward_treatment(model, result, scaler)
        if scaler:
            scaler.unscale_(optimizer)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            raise RuntimeError("Smoke did not produce finite gradients")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("A frozen parameter received gradients")
        connected |= any(p.grad is not None and bool(p.grad.abs().amax() > 0) for p in groups)
        if head is not None:
            point = next((p for name, p in model.backbone.named_parameters()
                          if not name.startswith("img_enc.") and ".proj_image_feat." not in name
                          and p.grad is not None and p.grad.any()), None)
            if point is None or head.grad is None or not head.grad.any():
                raise RuntimeError("Smoke did not produce nonzero point-backbone and semantic-head gradients")
            if id(point) not in parameters:
                raise RuntimeError("Point-only smoke backbone is missing from the optimizer")
            before_point = point.detach().clone()
            mechanism_evidence["point_backbone_probe_gradient_l2"] = point.grad.detach().float().norm().item()
        for name, p in targets.items():
            if p.grad is not None:
                norm = p.grad.detach().float().norm().item()
                if 0 < norm < float("inf"):
                    target_grads[name] = norm
        if tracked is not None:
            nonzero = tracked.grad is not None and bool(tracked.grad.any())
            if nonzero == (mechanism == "autonomy_c_pmm_zero"):
                raise RuntimeError("Unexpected B33 residual-head or PMM predictor gradient")
            mechanism_evidence["mechanism_head_gradient_nonzero"] = nonzero
        if scaler:
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                raise RuntimeError("Smoke skipped the optimizer update under AMP")
        else:
            optimizer.step()
        after_treatment_update(model)
        if head is not None:
            point_changed |= not torch.equal(before_point, point)
    changed = sum(not torch.equal(previous, p.detach()) for previous, p in zip(before, groups))
    if groups and not (connected and changed):
        raise RuntimeError("New trainable parameters did not receive nonzero gradients and update")
    evidence = {"loss": float(loss.detach()), "updated_tensors": changed, "new_trainable_tensors": len(groups)}
    if parameter_target:
        changed_targets = {name: norm for name, norm in target_grads.items()
                           if not torch.equal(target_before[name], targets[name].detach())}
        if not changed_targets:
            raise RuntimeError(f"{parameter_target} had no nonzero gradient and parameter update; select --frame-index")
        evidence["updated_mechanism_grad_l2"] = changed_targets
    if tracked is not None:
        updated = not torch.equal(tracked_before, tracked.detach())
        if mechanism != "autonomy_c_pmm_zero" and not updated:
            raise RuntimeError("Mechanism output weights did not update")
        mechanism_evidence["mechanism_head_updated"] = updated
    if mechanism_evidence:
        evidence["mechanism"] = mechanism_evidence
    if head is not None:
        if torch.equal(before[next(i for i, p in enumerate(groups) if p is head)], head.detach()):
            raise RuntimeError("Point-only smoke did not update the semantic head")
        if not point_changed:
            raise RuntimeError("Point-only smoke did not update the point backbone")
        evidence.update(point_backbone_gradient_nonzero=True, point_backbone_parameter_updated=True, point_head_updated=True)
    return evidence


def predictions(model, data, *, amp=False, with_loss=False):
    import torch
    model.eval()
    device = data["coord"].device
    devices = [device.index] if device.type == "cuda" else []
    with torch.inference_mode(), torch.random.fork_rng(devices=devices), torch.autocast(device.type, enabled=amp):
        torch.manual_seed(20261101)
        result = model(data)
        logits = result["seg_logits"]
    if logits.ndim != 2 or len(logits) != len(data["coord"]) or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid real-point prediction tensor")
    if with_loss:
        if not result["loss"].isfinite():
            raise RuntimeError("Nonfinite real-frame evaluation loss")
        return logits, float(result["loss"])
    return logits


def verify_mock_ditr_method(method, device="cpu", resources=None):
    import torch
    from .phase4_methods import SLOT_METHODS, SMALL_UPSAMPLING_METHODS
    from .training_models import install_treatment, load_full_state

    dev = torch.device(device)
    named = method in LIDAR_DISTILL_METHODS
    protocol = validate_protocol({
        "id": f"smoke_{method}", "epochs": 2, "batch_size": 2, "workers": 0, "prefetch_factor": 1,
        "seed": 20261101, "max_lr": .001, "block_lr_ratio": .1, "gate_hidden": 16,
        "camera_dropout": .2, "methods": ["control", method],
        **({"het_training": "only_front"} if named else {}),
    })
    gen = torch.Generator(device=dev).manual_seed(20261101)
    torch.manual_seed(20261101)
    build, api = mock_ditr()
    model = build()
    install_treatment(model, api, method, protocol, resources=resources, reloading=method in BACKBONE_METHODS,
                      teacher_training=named)
    model.to(dev).train()
    matched_small = method in SMALL_UPSAMPLING_METHODS
    n, v = 24, 2 if matched_small else 6
    image_size = 224 if matched_small else 16
    data = {
        "coord": torch.randn(n, 3, device=dev, generator=gen),
        "feat": torch.randn(n, 4, device=dev, generator=gen),
        "grid_coord": torch.arange(n, device=dev)[:, None].expand(-1, 3).int(),
        "offset": torch.tensor([n], device=dev),
        "unmix3d_offset": torch.tensor([n // 2, n], device=dev),
        "image": torch.randn(2, v, 3, image_size, image_size, device=dev, generator=gen),
        "image_mask": torch.rand(n, v, device=dev, generator=gen) > .2,
        "image_coord": torch.rand(n, v, 2, device=dev, generator=gen) * (image_size - 1),
        "lab_depth": torch.rand(n, v, device=dev, generator=gen) * 28 + 2,
        "lab_incidence": torch.rand(n, v, device=dev, generator=torch.Generator(device=dev).manual_seed(17)),
        "lab_history": torch.tensor([1., .5, .1, .2, .4], device=dev).expand(n, -1),
        "lab_ring": torch.arange(n, device=dev) % 4,
        "lab_scan_index": torch.arange(n, device=dev),
        "segment": torch.randint(0, 16, (n,), device=dev, generator=gen),
    }
    if method in PAST_IMAGE_METHODS:
        data.update(lab_past_image=torch.randn(data["image"].shape, device=dev, generator=gen),
                    lab_past_mask=torch.ones_like(data["image_mask"]),
                    lab_past_coord=data["image_coord"].clone(),
                    lab_past_age=torch.full(data["image"].shape[:2], .5, device=dev))
    data["image_mask"][::3] = False
    if method in SLOT_METHODS:
        # Exercise occupied windows in both physical frames, with distinct
        # rows inside the same Cartesian cell for the matched grid control.
        data["coord"] = .2 + .6 * data["coord"].sigmoid()
    distillation_points, student_before = None, None
    if named:
        data["image_mask"][:, 1:] = False
        observed = model(data)
        if "lab_distillation_loss" not in observed or observed["lab_distillation_points"] <= 0:
            raise RuntimeError("Distillation received no supervised visible points")
        distillation_points = int(observed["lab_distillation_points"])
        student_before = model.seg_head.weight.detach().clone()
        supervised = model(dict(data, image_mask=torch.zeros_like(data["image_mask"])))
        student_parameter = (model.seg_head.weight if method == "het_lidar_distill" else model.backbone.embed.weight)
        observed_grad, = torch.autograd.grad(observed["loss"], student_parameter)
        supervised_grad, = torch.autograd.grad(supervised["loss"], student_parameter)
        if torch.allclose(observed_grad, supervised_grad):
            raise RuntimeError("Teacher loss did not change a student gradient")
    if method in RAW_DEPTH_METHODS:
        from .phase4_data import BuildRawDepthBuffer

        rasters = []
        for b in range(len(data["image"])):
            frame = slice(b * n // 2, (b + 1) * n // 2)
            raw = {name: data[name][frame].cpu().numpy() for name in ("image_coord", "image_mask", "lab_depth")}
            raw["image"] = data["image"][b].permute(0, 2, 3, 1).cpu().numpy()
            rasters.append(torch.from_numpy(BuildRawDepthBuffer()(raw)["lab_raw_depth_buffer"]))
        data["lab_raw_depth_buffer"] = torch.cat(rasters).to(dev)
    data["segment"][0] = -1
    optical = data["image_mask"].clone()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.01, weight_decay=0.)
    teacher_head = model.lab_phase4["teacher_head"] if method in {
        "b19_fixed_slkd", "b19_ema_slkd", "b19_selective_ema_slkd"} else None
    teacher_before = teacher_head.weight.detach().clone() if teacher_head is not None else None
    result = verify_update(model, data, opt, device=dev.type, steps=1 if matched_small else 3,
                           require_point_update=method in {"b9_fresh_lidar", "autonomy_lite_only"})
    if named:
        if torch.equal(student_before, model.seg_head.weight):
            raise RuntimeError("The LiDAR student head did not update")
        result.update(distillation_points=distillation_points, student_head_updated=True)
    if teacher_head is not None:
        updated = not torch.equal(teacher_before, teacher_head.weight)
        if teacher_head.training or teacher_head.weight.grad is not None or updated != ("ema" in method):
            raise RuntimeError("Fixed/EMA teacher did not follow its declared update policy")
    expected = predictions(model, data)
    altered = predictions(model, dict(data, image=-data["image"]))
    visual_effect = bool((expected - altered).abs().amax() > 1e-6)
    no_images = method in POINT_ONLY_METHODS
    if no_images == visual_effect:
        raise RuntimeError(f"{method}: unexpected dependency on image evidence")
    missing = dict(data, lab_camera_keep=torch.zeros_like(optical), image_mask=torch.zeros_like(optical))
    a = predictions(model, missing)
    b = predictions(model, dict(missing, image=-missing["image"]))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    if method in PAST_IMAGE_METHODS:
        old_changed = predictions(model, dict(missing, lab_past_image=-missing["lab_past_image"]))
        effect = bool((old_changed - a).abs().amax() > 1e-6)
        if effect != (method == "b21_previous_image_transient"):
            raise RuntimeError("Historical observation was used under the wrong outage policy")
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "mock.pth"
        torch.save({"state_dict": model.state_dict()}, state)
        other = build()
        install_treatment(other, api, method, protocol, resources=resources,
                          reloading=method in BACKBONE_METHODS or resources is not None)
        load_full_state(other.to(dev), state)
        torch.testing.assert_close(predictions(other, data), expected, rtol=0, atol=0)
        torch.testing.assert_close(predictions(model, data), expected, rtol=0, atol=0)
    return dict(result, method=method, visual_effect=visual_effect, strict_reload=True)


def read_smoke_protocol(protocol_file, method, named_condition=None):
    source = read_json(protocol_file)
    if source.get("schema") == "phase4_suite_v1":
        from . import campaign, phase4_campaign

        protocols, jobs, _ = phase4_campaign.expand(source, campaign.ROOT, Path("smoke-preview"))
        matches = [protocols[job["phase"]] for job in jobs if job["kind"] == "train" and job["method"] == method]
        if not matches or len(matches) != 1:
            raise ValueError("Smoke plan must resolve to exactly one registered training protocol for the method")
        protocol = matches[0]
    elif source.get("schema") == "proposal_v1":
        protocol = validate_protocol(dict(source["protocol"], seed=source["seeds"][0]))
    else:
        protocol = read_protocol(protocol_file)
    if named_condition:
        protocol = validate_protocol(dict(protocol, het_training=named_condition,
                                          methods=["control"] if method == "control" else ["control", method]))
    if method not in protocol["methods"]:
        raise ValueError("Requested method is absent from the selected protocol")
    return protocol


def smoke_resources(method, neighbor_steps=0):
    paths = ["config", "data_root", "ditr_root", "expected_upstream_commit", "hf_cache"]
    if method not in FRESH_SMOKE_METHODS:
        paths.append("weight")
    runtime = ["pinned DITR / Pointcept, PyTorch CUDA and compiled spconv"]
    if method == "b1_anchorup_l14_official":
        runtime.append("NATTEN CUDA and official DINOv2-L/14 AnchorUp weight")
    if method in {"b3_official_freqfusion", "b3_freqfusion_projection_guard"}:
        runtime.append("pinned FreqFusion and working MMCV CUDA CARAFE")
    if method in C0_METHODS:
        paths.append("info")
        runtime.append("completed C0 point receipt and verified checkpoint lineage")
    if neighbor_steps:
        runtime.append("pinned pointops.knn_query CUDA extension plus SciPy reference")
    return {"paths_keys": paths + list(EXTERNAL_METHODS.get(method, ())), "runtime": runtime,
            "initialization": "C0 point checkpoint + frozen DINOv2-L subtree" if method in C0_METHODS else
            "random point model" if method in FRESH_SMOKE_METHODS else
            "random point model + frozen DINOv2-L subtree" if method in AUTONOMOUS_PROPAGATION else
            "full DITR checkpoint (plus declared author resources, if any)"}


def missing_smoke_resources(paths, prerequisites):
    missing = []
    for key in prerequisites["paths_keys"]:
        value = paths.get(key)
        if not value:
            missing.append(key)
        elif key.endswith("commit"):
            if len(value) != 40 or any(letter not in "0123456789abcdef" for letter in value.lower()):
                missing.append(key)
        elif not Path(value).is_absolute() or not Path(value).exists():
            missing.append(key)
    return missing


def verify_neighbor_backends(model, batch, policy, steps, *, amp):
    import torch
    from .neighbors import neighbor_backend

    model.train()
    device = batch["coord"].device
    buffers = [(value, value.detach().clone()) for value in model.buffers()]
    policy_state = policy.generator.get_state()
    propagation = getattr(model, "lab_visual_propagation", None)
    parameters = [model.seg_head.weight, *(propagation.parameters() if propagation is not None else ())]
    batch = dict(batch, lab_boundary_gradient_probe=propagation is None,
                 lab_propagation_gradient_probe=propagation is not None)

    def reset():
        with torch.no_grad():
            for value, initial in buffers:
                value.copy_(initial)
        policy.generator.set_state(policy_state)

    def trial(backend, *, evidence=False):
        reset()
        with torch.random.fork_rng(devices=[device.index]), neighbor_backend(backend):
            torch.manual_seed(20261101)
            with torch.autocast("cuda", enabled=amp):
                result = model(dict(batch, lab_mechanism_stats=evidence))
            features = (result["lab_boundary_graph"][1] if propagation is None else result["lab_propagation_features"])
            gradients = torch.autograd.grad(result["loss"], [*parameters, features], allow_unused=True)
        if evidence:
            return result["loss"].detach(), gradients, result.get("lab_mechanism_stats", {})

    try:
        cpu_loss, cpu_grad, stats = trial("scipy", evidence=True)
        gpu_loss, gpu_grad, _ = trial("compare", evidence=True)
        support = stats.get("boundary_points" if propagation is None else "propagated_points", 0)
        if int(support) <= 0:
            raise RuntimeError("Neighbor parity requires a frame with active boundary or propagation points")
        torch.testing.assert_close(gpu_loss, cpu_loss, atol=1e-5, rtol=1e-4)
        for candidate, reference in zip(gpu_grad, cpu_grad):
            torch.testing.assert_close(candidate, reference, atol=1e-5, rtol=1e-4)
        if not all(value is not None and bool(value.isfinite().all()) for value in gpu_grad):
            raise RuntimeError("Neighbor diagnostic did not produce finite gradients for each comparison tensor")
        timings = {}
        for backend in ("scipy", "pointops"):
            trial(backend)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(steps):
                trial(backend)
            torch.cuda.synchronize()
            timings[backend] = 1000 * (time.perf_counter() - started) / steps
        return {"single_frame_index_distance_and_gradient_parity": True, "active_points": int(support),
                "steps_per_backend": steps, "forward_backward_ms_per_step_same_frame": timings}
    finally:
        reset()


def paired_view_batches(batch, camera_names, *, proposal):
    """Keep point order and geometry fixed while changing current camera availability."""
    from .eval_conditions import RING

    optical = batch["image_mask"].bool()
    if len(camera_names) != len(RING) or set(camera_names) != set(RING) or optical.shape[1] != len(RING):
        raise ValueError("View smoke requires the six named nuScenes camera slots")
    cases = {}
    for name, cameras in (("clean", RING), ("only_front", ("CAM_FRONT",)), ("none", ())):
        keep = optical.new_tensor([camera in cameras for camera in camera_names])
        if proposal:
            cases[name] = dict(batch, lab_keep=keep.expand_as(batch["lab_keep"]))
        else:
            cases[name] = dict(batch, image_mask=optical & keep, lab_camera_keep=keep.expand_as(optical))
    if not optical[:, camera_names.index("CAM_FRONT")].any() or not optical[:, [
            slot for slot, camera in enumerate(camera_names) if camera != "CAM_FRONT"]].any():
        raise RuntimeError("Choose a real frame with projected points in both front and other cameras")
    return cases


def check_paired_view_predictions(model, cases, *, amp, proposal):
    import torch

    from .validity import VISUAL_ROUTE_METHODS

    fusion = getattr(model, "lab_fusion", None)
    routes = [layer for layer in model.modules() if getattr(layer, "lab_route_method", None) in VISUAL_ROUTE_METHODS]
    cases_report = {}
    outputs = {}
    for condition, batch in cases.items():
        if fusion is not None:
            fusion.reset_diagnostics()
        for layer in routes:
            layer.lab_route_audit = (0, 0, 0)
        outputs[condition], loss = predictions(model, batch, amp=amp, with_loss=True)
        optical = batch["image_mask"].bool()
        visible = optical & batch["lab_keep"] if proposal else optical
        row = {"available_projected_points": int(visible.any(1).sum()),
               "points": len(visible), "finite_logits": True, "loss": loss}
        if proposal:
            row.update(geometrically_unseen_points=int((~optical.any(1)).sum()),
                       withheld_geometry_points=int((optical.any(1) & ~visible.any(1)).sum()))
        if fusion is not None:
            row.update(fusion.diagnostics())
        if routes:
            row["decoder_assigned_rows"] = [layer.lab_route_audit[1] for layer in routes]
        cases_report[condition] = row
    missing = cases["none"]
    torch.testing.assert_close(predictions(model, dict(missing, image=-missing["image"]), amp=amp),
                               outputs["none"], rtol=0, atol=0)
    cases_report["none"]["withheld_rgb_invariant"] = True
    return cases_report, outputs


def run_real_ditr_smoke(paths_file, protocol_file, method, gpu, named_condition=None, *, frame_index=0,
                        neighbor_steps=0, work_dir=None, verify_resume=False):
    from .diagnostic_upstream import audit_upstream, configure_hf_cache, verify_imports
    from .phase4_methods import REDESIGN_BLUR_METHODS, REDESIGN_POOL_METHODS

    if gpu not in {"0", "1"}:
        raise ValueError("Only physical GPU 0 or 1 is permitted")
    protocol = read_smoke_protocol(protocol_file, method, named_condition)
    paths = read_json(paths_file)
    if missing := missing_smoke_resources(paths, smoke_resources(method, neighbor_steps)):
        raise ValueError("Missing or invalid smoke resources: " + ", ".join(missing))
    if method in C0_METHODS:
        paths["c0_source"] = validate_c0(paths, protocol)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    configure_hf_cache(paths)
    root = Path("/home/jovyan/zzx").resolve()
    ditr = Path(paths["ditr_root"]).resolve()
    if not ditr.is_relative_to(root) or not root.is_dir():
        raise ValueError("Real DITR smoke requires the authorized Linux project tree")
    source = audit_upstream(paths)
    upstream = source[0]["sha"]
    view_matrix = method in VIEW_SMOKE_TARGETS
    sys.path.insert(0, str(ditr))
    os.chdir(ditr)
    import torch
    import timm
    from pointcept.engines.defaults import default_config_parser, default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed
    from .eval_conditions import EvaluationAssignment
    from .model_init import checkpoint_only_dino_init
    from .phase4_data import PastFrameReader, PointMetadataReader, configure_phase4_data, configure_point_backbone
    from .training_models import install_treatment, load_full_state
    from .training_checkpoint import restore_training_checkpoint, save_training_checkpoint
    from .training_setup import build_training_optimizer, build_training_scheduler, configure_optimizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real DITR smoke")
    visible = torch.cuda.device_count()
    if visible != 1:
        raise RuntimeError(f"Expected one explicitly selected GPU, found {visible}")
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(prefix="pointcloud_smoke_", dir=work_dir or root) as tmp:
        cfg = default_config_parser(paths["config"], {
            "save_path": tmp, "weight": None if method in FRESH_POINT_METHODS else paths["weight"],
            "seed": protocol["seed"],
            "model.backbone.dinov2_frozen": False, "batch_size": 1, "num_worker": 1,
            "epoch": protocol["epochs"], "eval_epoch": protocol["epochs"], "resume": False,
        })
        cfg.data.train.data_root = paths["data_root"]
        named = protocol.get("het_training")
        distilling = method in LIDAR_DISTILL_METHODS
        from .phase4_methods import CAMERA_LAYOUT_METHODS, NAMED_ROUTE_METHODS

        configure_phase4_data(cfg.data.train, {method}, named_views=bool(named), teacher_training=distilling)
        configure_point_backbone(cfg.model.backbone, method)
        proposal = protocol.get("proposal_inputs")
        from .training_protocol import CALIBRATED_OFFSET_METHODS, RANGE_CONTEXT_METHODS

        camera_calibration = protocol.get("proposal_training") == "se3_calibration"
        point_range = method in RANGE_CONTEXT_METHODS
        metric_intrinsics = method in CALIBRATED_OFFSET_METHODS
        if proposal:
            from .proposal_data import ProposalReader, configure_fields
            configure_fields(cfg.data.train, calibration=camera_calibration, intrinsics=metric_intrinsics,
                             point_range=point_range)
        configure_optimizer(cfg, protocol)
        cfg = default_setup(cfg)
        set_seed(protocol["seed"])
        dataset = build_dataset(cfg.data.train)
        if proposal:
            dataset.get_data = ProposalReader(dataset, "se3_joint" if camera_calibration else "clean",
                                              calibration=camera_calibration, intrinsics=metric_intrinsics, point_range=point_range)
        elif method in DEPTH_METHODS | INCIDENCE_METHODS | RING_METHODS:
            dataset.get_data = PointMetadataReader(dataset, method)
        if named or method in CAMERA_LAYOUT_METHODS:
            from .het_coverage import NamedCameraReader

            dataset.get_data = NamedCameraReader(dataset, dataset.get_data, "clean" if view_matrix else named or "clean",
                                                 route_cameras=method in NAMED_ROUTE_METHODS,
                                                 camera_metadata=method in CAMERA_LAYOUT_METHODS)
        if method in TEMPORAL_METHODS:
            dataset.get_data = PastFrameReader(dataset, paths.get("nuscenes_samples"), dataset.get_data,
                                               read_images=method in PAST_IMAGE_METHODS)
        if method in TEMPORAL_METHODS:
            row = next((i for i, info in enumerate(dataset.data_list)
                        if dataset.get_data.metadata[info["token"]]["prev"] in dataset.get_data.by_sample), None)
            if row is None:
                raise ValueError("No causal adjacent keyframes in the smoke split")
        else:
            row = frame_index
        if not 0 <= row < len(dataset):
            raise ValueError("Frame index outside the training split")
        batch = point_collate_fn([dataset[row]])
        batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if batch["segment"].shape != batch["coord"].shape[:1] or not (batch["segment"] >= 0).any():
            raise ValueError("Expected aligned real nuScenes-lidarseg labels")
        api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
        verify_imports(source)

        fresh_point = method in FRESH_SMOKE_METHODS
        observed_rgb = any("image" in key for key in batch)
        if fresh_point and (dataset.with_images or observed_rgb or distilling):
            raise RuntimeError("Fresh point smoke received a visual training input")

        def build(initial):
            with checkpoint_only_dino_init(timm):
                model = build_model(cfg.model)
            if cfg.sync_bn:
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            if initial and method not in FRESH_POINT_METHODS:
                load_full_state(model, paths["weight"])
            extract = None
            if method == "control" and read_json(protocol_file).get("schema") == "phase4_suite_v1":
                from .phase4_hooks import audit_original_visual_grid

                extract = audit_original_visual_grid(model.backbone.img_enc, api.get_image_feat)
            policy = install_treatment(model, api, method, protocol, resources=paths, extract=extract, reloading=not initial,
                                       teacher_training=distilling and initial)
            return model.cuda(), policy

        cases = None
        if view_matrix:
            names = tuple(dataset.data_list[row % len(dataset.data_list)]["cams"])
            cases = paired_view_batches(batch, names, proposal=proposal)
            batch = cases["only_front" if method.startswith("p_state_") else "clean"]

        model, policy = build(True)
        model.train()
        if method not in DINO_TRAINABLE_METHODS and model.backbone.img_enc.training:
            raise RuntimeError("Frozen visual backbone is in training mode")
        optimizer = build_training_optimizer(cfg, model)
        amp = bool(cfg.enable_amp)
        if view_matrix and not amp:
            raise RuntimeError("View qualification requires AMP enabled in the DITR config")
        scaler = torch.amp.GradScaler("cuda") if amp else None
        mechanism = method if method in (*PURE_DETAIL_METHODS, *AUTONOMOUS_PMM, *AUTONOMOUS_REGION,
                                         *REDESIGN_BLUR_METHODS) else None
        resumable = (verify_resume or view_matrix or fresh_point
                     or method in (*REDESIGN_BLUR_METHODS, *REDESIGN_POOL_METHODS)
                     or read_json(protocol_file).get("schema") == "phase4_suite_v1")
        update_point = resumable and model.seg_head.weight.requires_grad
        if resumable:
            # Two verified optimizer steps in a small schedule with space to resume.
            cfg.scheduler.total_steps = 8
            scheduler = build_training_scheduler(cfg.scheduler, optimizer)
        if fresh_point:
            if next(model.backbone.img_enc.parameters(), None) is not None:
                raise RuntimeError("Fresh point smoke retained image encoder parameters")
        result = verify_update(model, batch, optimizer, scaler=scaler, device="cuda", amp=amp,
                               steps=3 if method in PAST_IMAGE_METHODS else 1,
                               require_point_update=update_point, mechanism=mechanism,
                               parameter_target=VIEW_SMOKE_TARGETS.get(method))
        if method in AUTONOMOUS_REGION[2:]:
            measured = result.get("mechanism", {})
            required = ("region_fine_points", "region_coarse_points")
            if method == "autonomy_region_affinity_aux":
                required += ("region_supervised_points",)
            if not all(measured.get(key, 0) > 0 for key in required):
                raise RuntimeError("Region smoke needs observations at both scales and auxiliary labels when enabled; "
                                   "select --frame-index")
        if neighbor_steps:
            result["neighbor_parity"] = verify_neighbor_backends(model, batch, policy, neighbor_steps, amp=amp)
        state = Path(tmp) / "real.pth"
        if resumable:
            scheduler.step()
            save_training_checkpoint(state, model, optimizer, scheduler, scaler, policy,
                                     method=method, protocol=protocol, epoch=0, next_batch=1, attempts=1, updates=1)
            saved_lr = scheduler.get_last_lr()
            saved_scaler = scaler.state_dict() if scaler else None
        else:
            torch.save({"state_dict": model.state_dict()}, state)
        if named or proposal or method in POINT_ONLY_METHODS:
            evidence = batch
        else:
            evidence = EvaluationAssignment(None).prepare(batch)
        if cases:
            view_report, view_logits = check_paired_view_predictions(model, cases, amp=amp, proposal=proposal)
            result.update(views=view_report, update_condition="only_front" if method.startswith("p_state_") else "clean",
                          train_frame_index=row, train_frames=1, torch_version=str(torch.__version__),
                          torch_cuda=torch.version.cuda, cuda_device=torch.cuda.get_device_name(0),
                          parent_input=str(paths["weight"]), registered_training_protocol=protocol)
            expected = view_logits["only_front" if method.startswith("p_state_") else "clean"]
        else:
            expected = predictions(model, evidence, amp=amp)
        if recovery := getattr(model.backbone.img_enc, "lab_recovery_audit", None):
            result["visual_feature_recovery"] = recovery
        labels = batch["segment"]
        valid = labels >= 0
        correct = (expected.argmax(-1)[valid] == labels[valid]).float().mean().item()
        if resumable:
            del scheduler
        del model, optimizer
        reloaded, policy = build(False)
        if resumable:
            scaler = torch.amp.GradScaler("cuda") if amp else None
            optimizer = build_training_optimizer(cfg, reloaded)
            scheduler = build_training_scheduler(cfg.scheduler, optimizer)
            cursor = restore_training_checkpoint(state, reloaded, optimizer, scheduler, scaler, policy,
                                                 method=method, protocol=protocol)
            if (cursor != (0, 1, 1, 1) or scheduler.get_last_lr() != saved_lr
                    or (scaler and scaler.state_dict() != saved_scaler) or not optimizer.state):
                raise RuntimeError("Smoke resume did not restore the training state")
        else:
            load_full_state(reloaded, state)
        torch.testing.assert_close(predictions(reloaded, evidence, amp=amp), expected, rtol=1e-4, atol=1e-4)
        if cases:
            for condition, case in cases.items():
                torch.testing.assert_close(predictions(reloaded, case, amp=amp), view_logits[condition],
                                           rtol=1e-4, atol=1e-4)
            result["strict_reload_all_views"] = True
        if resumable:
            reloaded.train()
            verify_update(reloaded, batch, optimizer, scaler=scaler, device="cuda", amp=amp,
                          require_point_update=update_point,
                          mechanism=mechanism if method in (*PURE_DETAIL_METHODS, *REDESIGN_BLUR_METHODS) else None)
            scheduler.step()
            result.update(resume_cursor=list(cursor), resumed_optimizer_update=True)
        if fresh_point:
            result.update(initial_checkpoint=None, rgb_input=False, visual_encoder_parameters=0)
        reloaded.eval()
        if method in AUTONOMOUS_C:
            teacher_before = getattr(reloaded, "lab_pmm_teacher_calls", None)
            calls = []
            encoder = reloaded.backbone.img_enc.register_forward_pre_hook(lambda *_: calls.append(1))
            missing = dict(evidence, image_mask=torch.zeros_like(evidence["image_mask"]),
                           lab_capture_point_reference=True)
            with torch.inference_mode(), torch.autocast("cuda", enabled=amp):
                fallback = reloaded(missing)
            encoder.remove()
            if calls or not torch.equal(fallback["seg_logits"], fallback["point_reference_logits"]):
                raise RuntimeError("C zero-image route must return the exact point head without encoding")
            result["missing_image_route"] = {"encoder_calls": len(calls), "exact_point_logits": True}
            if teacher_before is not None:
                # The same keep mask makes changes to withheld camera pixels irrelevant at inference.
                retained = evidence["image_mask"].clone()
                retained[:, -1] = False
                withheld = dict(evidence, image_mask=retained)
                perturbed = evidence["image"].clone()
                perturbed[:, -1] = torch.nan
                torch.testing.assert_close(predictions(reloaded, withheld, amp=amp),
                                           predictions(reloaded, dict(withheld, image=perturbed), amp=amp), rtol=0, atol=0)
                if teacher_before != reloaded.lab_pmm_teacher_calls:
                    raise RuntimeError("PMM teacher ran during inference")
                result["pmm_inference"] = {"withheld_rgb_invariant": True, "teacher_calls": 0}
        return dict(result, status="real_ditr_smoke_ok", method=method, upstream=upstream,
                    points=len(labels), labeled_points=int(valid.sum()), labeled_point_accuracy=correct,
                    amp=amp, strict_reload=True, physical_gpu=gpu, cuda_device=torch.cuda.get_device_name(0),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())


def verify_dinov3_backbone(paths, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    from .image_branch import load_dinov3

    resources = read_json(paths)
    model = load_dinov3(resources).requires_grad_(False).eval().cuda()
    inputs = torch.zeros((1, 3, 448, 672), device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        grid, cls = model(inputs)
    if grid.shape != (1, 1024, 28, 42) or cls.shape != (1, 1024) or not (
            torch.isfinite(grid).all() and torch.isfinite(cls).all()):
        raise ValueError("Unexpected DINOv3 ViT-L/16 outputs on registered image dimensions")
    return {"status": "real_dinov3_backbone_ok", "physical_gpu": gpu, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "patch_shape": list(grid.shape), "dtype": str(grid.dtype),
            "dinov3_commit": resources["dinov3_commit"], "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def verify_litept_backbone(paths, gpu):
    import io

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    from .point_backbones import load_litept

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("LitePT smoke requires one selected CUDA GPU")
    torch.manual_seed(20261101)
    resources = read_json(paths)
    torch.cuda.reset_peak_memory_stats()
    model = load_litept(resources).cuda().train()
    axis = torch.arange(12, device="cuda", dtype=torch.int32)
    grid = torch.cartesian_prod(axis, axis, axis).repeat(2, 1)
    coord = grid.float() * .1
    features = torch.cat((coord, coord.norm(dim=1, keepdim=True)), dim=1)
    data = {"grid_coord": grid, "coord": coord, "feat": features,
            "offset": torch.tensor([len(grid) // 2, len(grid)], device="cuda")}
    optimizer = torch.optim.SGD(model.parameters(), lr=.001)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = model(data).feat
        if pred.shape != (len(grid), 72) or not torch.isfinite(pred).all():
            raise ValueError("Invalid official LitePT per-point output")
        loss = pred.float().square().mean()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(g.isfinite().all() for g in gradients) or not any(g.any() for g in gradients):
        raise RuntimeError("Invalid LitePT AMP gradients")
    optimizer.step()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        torch.manual_seed(20261101)
        expected = model.eval()(data).feat
        state = io.BytesIO()
        torch.save(model.state_dict(), state)
        state.seek(0)
        reloaded = load_litept(resources).cuda().eval()
        reloaded.load_state_dict(torch.load(state, weights_only=True), strict=True)
        torch.manual_seed(20261101)
        torch.testing.assert_close(reloaded(data).feat, expected, rtol=1e-4, atol=1e-4)
    from libs.pointrope import PointROPE
    from importlib.metadata import packages_distributions, version

    packages = packages_distributions()
    extensions = {module: {name: version(name) for name in packages.get(module, ())}
                  for module in ("flash_attn", "spconv", "torch_scatter", "pointrope")}

    return {"status": "real_litept_backbone_ok", "physical_gpu": gpu, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "amp_dtype": "float16", "strict_reload": True,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": list(torch.cuda.get_device_capability(0)), "extensions": extensions,
            "pointrope_implementation": "pytorch" if PointROPE.__module__.endswith("pointrope_torch") else "cuda",
            "litept_commit": resources["litept_commit"], "pointrope": PointROPE.__module__,
            "points": len(grid), "loss": float(loss.detach()),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def main():
    from . import research_window

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock_ditr_e2e", "real_ditr_smoke", "real_dinov3_backbone",
                                           "real_litept_backbone"),
                        default="mock_ditr_e2e")
    parser.add_argument("--method", default="all")
    parser.add_argument("--paths")
    parser.add_argument("--protocol")
    parser.add_argument("--preview", action="store_true", help="Show protocol/resources without GPU; optionally inspect --paths")
    from .eval_conditions import HET_COVERAGE_LEVELS

    parser.add_argument("--named-condition", choices=(*HET_COVERAGE_LEVELS, "random_one"))
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--neighbor-steps", type=int, default=0,
                        help="Run real frame PointOps parity and repeated throughput diagnostics")
    parser.add_argument("--after", type=Path, help="Wait for an existing project GPU batch to finish")
    research_window.add_arguments(parser)
    parser.add_argument("--out", type=Path, help="Fresh receipt directory for a real smoke run")
    args = parser.parse_args()
    try:
        window = research_window.request(args)
    except ValueError as error:
        parser.error(str(error))
    if window and (args.mode != "real_ditr_smoke" or not args.out or args.method not in FRESH_SMOKE_METHODS
                   and args.method not in NEIGHBOR_SMOKE_METHODS
                   and args.method not in AUTONOMOUS_PMM and args.method not in VIEW_SMOKE_TARGETS
                   and args.method not in VISUAL_RECOVERY_SMOKE_METHODS):
        parser.error("Maintenance smoke supports registered pure-point, PMM, propagation and visual diagnostics with --out")
    if args.frame_index < 0 or not 0 <= args.neighbor_steps <= 200 or (
            args.neighbor_steps and (args.mode != "real_ditr_smoke" or args.method not in NEIGHBOR_SMOKE_METHODS)):
        parser.error("Invalid frame index or neighbor diagnostic (B34/propagation, 1–200 steps)")
    if args.mode == "real_ditr_smoke" and args.protocol and args.method != "all":
        try:
            protocol = read_smoke_protocol(args.protocol, args.method, args.named_condition)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif args.preview:
        parser.error("--preview requires a real_ditr_smoke protocol and one method")
    if args.preview:
        prerequisites = smoke_resources(args.method, args.neighbor_steps)
        resource_check = {}
        if args.paths:
            try:
                resource_check["missing_or_invalid_path_keys"] = missing_smoke_resources(read_json(args.paths), prerequisites)
            except FileNotFoundError:
                resource_check["paths_file_missing"] = args.paths
        print(json.dumps({"mode": args.mode, "method": args.method, "protocol": protocol,
                          "smoke_batch_size": 1, "frame_index": args.frame_index,
                          "view_matrix": ["clean", "only_front", "none"] if args.method in VIEW_SMOKE_TARGETS else None,
                          "expected_gradient": VIEW_SMOKE_TARGETS.get(args.method), **prerequisites, **resource_check}))
        return
    if args.mode == "mock_ditr_e2e":
        import torch
        torch.set_num_threads(1)
        methods = [m for m in NATIVE_HOOK_METHODS if m not in BLOCKED_METHODS and m not in EXTERNAL_METHODS] if args.method == "all" else [args.method]
        resources = read_json(args.paths) if args.paths else None
        results = [verify_mock_ditr_method(m, resources=resources) for m in methods]
        print(json.dumps({"verified_count": len(results), "methods": results, "blocked": BLOCKED_METHODS, "external": EXTERNAL_METHODS}, indent=2))
    else:
        if not args.paths or (args.mode == "real_ditr_smoke" and (not args.protocol or args.method == "all")):
            parser.error("Real smoke requires --paths. Real DITR also requires --protocol and one --method.")
        from .campaign import gpu_idle, project_gpu_lock, validate_server_output, wait_for_prior

        named = (args.named_condition is not None or args.method in LIDAR_DISTILL_METHODS or args.neighbor_steps or args.method in VIEW_SMOKE_TARGETS
                 or args.protocol and read_json(args.protocol).get("schema") == "phase4_suite_v1")
        if not window and (named or args.after or args.out) and not (args.after and args.out):
            parser.error("Phase 5 named CUDA checks require --after and a new --out receipt")
        project = Path("/home/jovyan/zzx/pointcloud")
        output = None
        if window:
            from .campaign import controller_lock

            output = args.out.resolve()
            with research_window.admit(window, output, gpu=args.gpu) as (proof, fds):
                fresh_dir(output)
                with controller_lock(output), research_window.record_execution(output, proof) as receipt:
                    write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
                    # Fixed worker entry point. The supervisor retains the old-project and device locks
                    # through both controller failure and worker-created descendants.
                    worker = ("import sys\n"
                              "from pathlib import Path\n"
                              "from pointcloud_lab.unified_runner import run_real_ditr_smoke\n"
                              "from pointcloud_lab.common import git_state, write_json\n"
                              "paths, protocol, method, gpu, condition, frame, steps, out = sys.argv[1:]\n"
                              "result = run_real_ditr_smoke(paths, protocol, method, gpu, condition or None, "
                              "frame_index=int(frame), neighbor_steps=int(steps), work_dir=out)\n"
                              "from pointcloud_lab import campaign\n"
                              "result['lab_git'] = git_state(campaign.ROOT)\n"
                              "write_json(Path(out) / 'summary.json', result)\n")
                    command, env = research_window.supervised_command([
                        sys.executable, "-c", worker, str(Path(args.paths).resolve()), str(Path(args.protocol).resolve()),
                        args.method, args.gpu, args.named_condition or "", str(args.frame_index),
                        str(args.neighbor_steps), str(output)
                    ], fds, os.environ)
                    try:
                        with (output / "smoke.log").open("wb") as log:
                            subprocess.run(command, env=env, pass_fds=fds, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, check=True)
                        print(json.dumps(read_json(output / "summary.json"), indent=2))
                        receipt["status"] = "completed"
                    except BaseException:
                        write_json(output / "status.json", {"status": "failed", "ended_at": timestamp()})
                        raise
                    write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if args.after:
            prior = args.after.resolve(strict=True)
            validate_server_output(prior)
            validate_server_output(args.out)
            if args.out.resolve().is_relative_to(prior):
                raise ValueError("Smoke output must be outside the prior run")
            output = fresh_dir(args.out)
        try:
            if output:
                wait_for_prior(prior, output)
            with project_gpu_lock(output or project):
                if not gpu_idle(args.gpu):
                    raise RuntimeError(f"Physical GPU {args.gpu} already has a compute process")
                if output:
                    write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
                if args.mode == "real_dinov3_backbone":
                    result = verify_dinov3_backbone(args.paths, args.gpu)
                elif args.mode == "real_litept_backbone":
                    result = verify_litept_backbone(args.paths, args.gpu)
                else:
                    result = run_real_ditr_smoke(args.paths, args.protocol, args.method, args.gpu, args.named_condition,
                                                 frame_index=args.frame_index, neighbor_steps=args.neighbor_steps,
                                                 work_dir=output)
            if output:
                result["lab_git"] = git_state(Path(__file__).resolve().parents[1])
                write_json(output / "summary.json", result)
                write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            print(json.dumps(result, indent=2))
        except BaseException as error:
            if output:
                write_json(output / "status.json", {"status": "failed", "ended_at": timestamp(), "error": str(error)})
            raise


if __name__ == "__main__":
    main()
