"""V3 condition adapters at the actual DITR pooling, decoder and visual readout boundaries."""
from types import MethodType

import torch
from torch import nn

from .condition_data import condition_names, origin_indices
from .conditions.point_conditions import (
    ParentChildRecovery, apply_parent_child, OriginRecovery, origin_recovery_loss, ReliabilityDemandGate,
    demand_features, NeighborDistributionDistillation, build_neighbor_graph, frame_ids_from_offsets,
)
from .conditions.visual_conditions import build_visual_condition, DinoIntermediateTap


VISUAL = {"I-continuous": "shallow_rgb", "I08a": "i08a", "I-layer": "hierarchy"}


def choose_visual(names, recipe):
    direct = [name for name in VISUAL if name in names]
    if len(direct) > 1:
        raise ValueError("A V3 candidate must have exactly one selected image branch")
    if not direct and names & {"PI", "I+D2", "I-control"}:
        raise ValueError("PI/I+D2/I-control requires the locked visual component in condition_recipe")
    if not direct:
        return None, None
    name = direct[0]
    variant = recipe.get("visual_variant")
    if "I-control" in names:
        control = {"I-continuous": "copy", "I08a": "rr", "I-layer": "both24"}[name]
        if variant not in (None, control):
            raise ValueError(f"I-control for {name} must use the capacity-matched {control!r} variant")
        variant = control
    return VISUAL[name], variant


def frames_for(data):
    return frame_ids_from_offsets(data.get("unmix3d_offset", data["offset"]), len(data["coord"]))


def camera_rows(views):
    columns = torch.arange(views.shape[-1], device=views.device).expand_as(views)
    return torch.where(views, columns, -1).max(-1).values


def legal_views(data, maps, patch):
    coord = data["image_coord"]
    u, v = coord.unbind(-1)
    return (data["image_mask"].bool() & torch.isfinite(coord).all(-1)
            & (u >= 0) & (v >= 0) & (u < maps.shape[-1] * patch) & (v < maps.shape[-2] * patch))


def segment_max(values, valid, inverse, rows):
    selected = values.masked_fill(~valid[:, None], float("-inf"))
    output = values.new_full((rows, values.shape[1]), float("-inf"))
    output.scatter_reduce_(0, inverse[:, None].expand_as(selected), selected, reduce="amax", include_self=True)
    count = torch.zeros(rows, dtype=torch.long, device=values.device).index_add_(0, inverse, valid.long())
    return output.masked_fill(count[:, None] == 0, 0), count > 0


class HostConditions(nn.Module):
    """Only registers parameters used by the selected methods; old base runs stay identical."""
    def __init__(self, model, api, protocol, *, late):
        super().__init__()
        names = condition_names(protocol)
        recipe = protocol.get("condition_recipe") or {}
        self.names = names
        self.late = late
        self.f04b_detail = getattr(model, "lab_scale_division", {}).get("finest_mode") == "detail"
        self.api = api
        self.visual = None
        visual, variant = choose_visual(names, recipe)
        if visual:
            self.visual = build_visual_condition(visual, variant)
        if "P-control" in names and not names & {"P10c", "C0"}:
            raise ValueError("P-control requires a locked P10c or C0 component")
        if "PI" in names and not names & {"P10c", "C0"}:
            raise ValueError("PI requires a locked point component")
        self.origin = (OriginRecovery(int(model.seg_head.in_features), classes=int(model.seg_head.out_features),
                                      mode="zero" if "P-control" in names else "geom", enabled=True)
                       if "C0" in names else None)
        self.reliability_gate = ReliabilityDemandGate(enabled=True) if names & {"D2", "I+D2"} else None
        if self.reliability_gate is not None and not late:
            raise ValueError("D2 is defined on the late-correction gate")
        self.student = None
        self.teacher = None
        self.b3 = None
        self._tap_maps = None
        self.data = None
        self.origin_feature = None
        self.origin_logits = None
        self.d2_parts = None
        self._setup_backbone(model)

    def _setup_backbone(self, model):
        backbone = model.backbone
        pools = [layer for layer in backbone.enc.modules() if isinstance(layer, self.api.SerializedPooling)]
        unpools = [layer for layer in backbone.dec.modules() if isinstance(layer, self.api.SerializedUnpooling)]
        if len(pools) != 4 or len(unpools) != 4:
            raise ValueError("V3 conditions require the four real PTv3 parent links")
        for index, layer in enumerate(pools):
            original = layer.forward

            def pool(module, point, original=original):
                frame = point.get("v3_frame")
                result = original(point)
                inverse = result["pooling_inverse"].long()
                if frame is not None:
                    rows = len(result.feat)
                    minimum = frame.new_full((rows,), torch.iinfo(frame.dtype).max)
                    maximum = frame.new_full((rows,), -1)
                    minimum.scatter_reduce_(0, inverse, frame, reduce="amin", include_self=True)
                    maximum.scatter_reduce_(0, inverse, frame, reduce="amax", include_self=True)
                    result["v3_frame"] = torch.where(minimum == maximum, minimum, -1)
                for key in ("v3_visual_coarse",):
                    if key in point:
                        result[key], result[key + "_valid"] = segment_max(
                            point[key], point[key + "_valid"], inverse, len(result.feat))
                return result

            layer.forward = MethodType(pool, layer)

        point_levels = (2, 3) if "P10c" in self.names else ()
        for index, layer in enumerate(unpools):
            original = layer.forward
            recovery = None
            if index in point_levels:
                recovery = ParentChildRecovery(layer.proj_skip[0].in_features, layer.proj[0].out_features,
                                               grid_width=(0.10 if index == 2 else 0.05), enabled=True,
                                               use_geometry="P-control" not in self.names)
                layer.v3_parent_child = recovery

            def unpool(module, point, original=original, index=index):
                parent = point["pooling_parent"]
                inverse = point["pooling_inverse"].long()
                child_feat, child_coord, child_frames = parent.feat, parent.coord, parent.get("v3_frame")
                visual_key = "v3_visual_coarse" if index == 0 else "v3_visual_fine" if index == 3 else None
                # F04b fine-level delta must be added to the original cross-block detail signal,
                # after the group mean subtraction. Its existing target-row gate owns that addition.
                if (not self.late and visual_key and visual_key in parent
                        and not (self.f04b_detail and index == 3)):
                    parent.image_feat = parent.image_feat + parent[visual_key].to(parent.image_feat.dtype)
                result = original(point)
                if hasattr(module, "v3_parent_child"):
                    residual = module.v3_parent_child(child_feat, child_coord, None, inverse, result.feat,
                                                       frames=child_frames)
                    result.feat = apply_parent_child(result.feat, residual)
                    if "sparse_conv_feat" in result:
                        # DITR's own unpool returns a full skip sum but keeps the pre-sum
                        # sparse features for the next CPE. Add the same residual to that
                        # stream so a zero-initialized head remains exactly host-equivalent.
                        sparse = result.sparse_conv_feat
                        result.sparse_conv_feat = sparse.replace_feature(
                            apply_parent_child(sparse.features, residual))
                return result

            layer.forward = MethodType(unpool, layer)
        if self.origin is not None:
            model.seg_head.register_forward_pre_hook(self._capture_origin)
            model.seg_head.register_forward_hook(self._capture_origin_logits)
        if "B3" in self.names:
            channels = unpools[2].proj_skip[0].in_features
            self.b3 = NeighborDistributionDistillation(channels, enabled=True)
            backbone.enc[1].register_forward_hook(self._capture_student)

    def _capture_origin(self, _module, args):
        self.origin_feature = args[0]

    def _capture_origin_logits(self, _module, _args, output):
        self.origin_logits = output

    def _capture_student(self, _module, _args, point):
        self.student = (point.feat, point["pooling_inverse"].long())

    def start(self, data):
        self.data = data
        self.student = self.teacher = self.origin_feature = self.origin_logits = None
        self.d2_parts = None
        data["v3_frame"] = frames_for(data).to(data["coord"].device)

    def get_image_feat(self, encoder, data, original):
        if self.visual is None or not hasattr(self.visual, "required_blocks"):
            self._tap_maps = None
            return original(encoder, data)
        image = data["image"]
        if image.ndim != 5 or image.shape[1] != 6 or tuple(image.shape[-2:]) != (378, 672):
            raise ValueError("V3 visual conditions require [B,6,C,378,672] images")
        flat = image.flatten(0, 1)
        tap = DinoIntermediateTap(encoder, self.visual.required_blocks())
        # FrozenDINOv2's compiled wrapper cannot safely run temporary Python hooks.
        with torch.no_grad(), tap.capture() as buffer:
            tokens = encoder.vit(flat)
        self._tap_maps = tap.read(buffer, len(flat))
        prefix = encoder.vit.num_prefix_tokens
        height, width = encoder.vit.patch_embed.dynamic_feat_size(flat.shape[-2:])
        maps = tokens[:, prefix:].reshape(len(flat), height, width, -1).permute(0, 3, 1, 2)
        return maps.reshape(*image.shape[:2], *maps.shape[1:]), tokens[:, 0].reshape(*image.shape[:2], -1), encoder.patch_size

    def visual_increments(self, data, views, base):
        if self.visual is None:
            return {}
        cameras = camera_rows(views)
        frames = frames_for(data).to(cameras.device)
        if views.shape[0] != len(base) or len(frames) != len(base):
            raise ValueError("Visual view, source frame, and features must refer to the same points")
        if frames.numel() and int(frames.max()) >= int(data["image"].shape[0]):
            raise ValueError("Original-frame offsets do not align with the image batch")
        levels = ("40cm", "5cm") if self.visual.condition == "hierarchy" else ("5cm",)
        outputs = {level: base.new_zeros(base.shape, dtype=torch.float32) for level in levels}
        # Evaluate every kept camera with points once; assign only to the actual last-legal-view rows.
        for frame in range(data["image"].shape[0]):
            for camera in range(views.shape[-1]):
                rows = ((frames == frame) & (cameras == camera)).nonzero(as_tuple=True)[0]
                if not rows.numel():
                    continue
                uv = data["image_coord"][rows, camera].unsqueeze(0)
                if self._tap_maps is None:
                    values = self.visual(data["image"][frame, camera].unsqueeze(0), uv)
                else:
                    position = frame * views.shape[-1] + camera
                    values = self.visual({key: feature[position:position+1] for key, feature in self._tap_maps.items()}, uv)
                if not isinstance(values, dict):
                    values = {"5cm": values}
                for level, value in values.items():
                    # AMP Linear/Conv outputs can be half precision while accumulators use fp32.
                    # Indexed assignment requires identical source and destination dtypes.
                    outputs[level][rows] = value.squeeze(0).to(dtype=outputs[level].dtype)
        # A fully missing-camera batch still participates in DDP.
        zero = sum((parameter.sum() * 0 for parameter in self.visual.parameters()), base.new_zeros(()))
        return {key: value + zero for key, value in outputs.items()}

    def filter_views(self, data, views):
        if "F05a-Z" in self.names:
            known, reject = data["v3_known"].bool(), data["v3_reject"].bool()
            if known.shape != views.shape or reject.shape != views.shape:
                raise ValueError("Depth support and rejection must align with each legal camera row")
            return views & ~(known & reject)
        return views

    def visual_readout(self, original, data, maps, patch, missing):
        views = self.filter_views(data, legal_views(data, maps, patch))
        safe = torch.where(views[..., None], data["image_coord"], 0)
        values = original(dict(data, image_coord=safe, image_mask=views), maps, patch, missing)
        increments = self.visual_increments(data, views, values)
        self.teacher = (values.detach(), views)
        if not self.late:
            for level, increment in increments.items():
                key = "v3_visual_coarse" if level == "40cm" else "v3_visual_fine"
                data[key], data[key + "_valid"] = increment, views.any(-1)
        return values, views, increments

    def gate(self, data, views, logits, base_gate):
        if self.reliability_gate is None:
            return base_gate
        camera = camera_rows(views)
        row = torch.arange(len(camera), device=camera.device)
        selected = camera.clamp_min(0)
        supported = (camera >= 0) & data["v3_known"][row, selected].bool()
        demand = demand_features(logits, data["v3_neighbor_count"], data["v3_range"])
        parts = self.reliability_gate(data["v3_reliability"][row, selected], demand, base_gate,
                                      supported, return_parts=True)
        self.d2_parts = {"lab_d2_supported": supported.detach().float().sum(),
                         "lab_d2_fallback": (~supported).detach().float().sum(),
                         "lab_d2_clamped": (supported & (parts["raw"].detach().reshape(-1) > 1)).float().sum()}
        return parts["gate"]

    def finish(self, result, training):
        data = self.data
        if self.visual is not None and training:
            # Host valid-row/cross-block gates may suppress every visual increment.
            # All enabled parameters must nevertheless take part in the DDP backward.
            zero = sum((p.reshape(-1)[:1].sum() * 0 for p in self.visual.parameters()),
                       result["loss"].new_zeros(()))
            result["loss"] = result["loss"] + zero
        if self.d2_parts is not None:
            result.update(self.d2_parts)
        if self.origin is not None:
            if "v3_origin_rep" not in data or self.origin_feature is None:
                raise RuntimeError("C0 requires actual original->representative inverse and head features")
            inverse = origin_indices(data)
            base = result.get("seg_logits", self.origin_logits)
            recovered = self.origin.recover(base, self.origin_feature, data["v3_origin_coord"],
                                            data["v3_origin_strength"], inverse)
            result["v3_origin_logits"] = recovered["origin_logits"]
            result["v3_origin_residual"] = recovered["residual"]
            if "point_logits" in result:
                result["v3_origin_point_logits"] = result["point_logits"].float()[inverse] + recovered["residual"]
            if "v3_origin_global" in data:
                result["v3_origin_global"] = data["v3_origin_global"].long()
                result["v3_origin_rep"] = inverse
            if training:
                loss = origin_recovery_loss(result["loss"], recovered["origin_logits"],
                                            data["v3_origin_segment"], inverse)
                result["loss"] = loss["loss"]
                result["lab_origin_ce"] = loss["origin_ce"].detach()
        if self.b3 is not None and training:
            student, cells = self.student
            teacher, views = self.teacher
            camera = camera_rows(views)
            rows = torch.arange(len(camera), device=camera.device)
            selected = camera.clamp_min(0)
            reliable = (camera >= 0) & data["v3_known"][rows, selected].bool() & ~data["v3_reject"][rows, selected].bool()
            uv = data["image_coord"][rows, selected]
            frame = frames_for(data).to(camera.device)
            block = (frame * 6 + selected) * (27 * 48) + (uv[:, 1] / 14).long() * 48 + (uv[:, 0] / 14).long()
            graph = build_neighbor_graph(data["v3_raw_geometry"].detach().cpu(), cells.cpu(), frame.cpu(), camera.cpu(), reliable.cpu(), block.cpu())
            loss = self.b3(student[cells], teacher_features=teacher, graph=graph)
            result["loss"] = result["loss"] + loss
            result["lab_b3_loss"] = loss.detach()
        self.data = self.teacher = self.student = self.origin_feature = self.origin_logits = self._tap_maps = None
        self.d2_parts = None
        self.increments = {}
        return result


def install_host_conditions(model, api, protocol, *, late=False):
    names = condition_names(protocol)
    if not names - {"F05a-G", "F07a"}:
        return
    runtime = HostConditions(model, api, protocol, late=late)
    model.v3_conditions = runtime
    original = model.forward

    def forward(self, data):
        runtime.start(data)
        if late:
            result = original(data)
        else:
            get_image, assign_image = api.get_image_feat, api.assign_image_feat

            def get(encoder, values):
                return runtime.get_image_feat(encoder, values, get_image)

            def assign(values, maps, patch, missing=None):
                return runtime.visual_readout(assign_image, values, maps, patch, missing)[0]

            api.get_image_feat, api.assign_image_feat = get, assign
            try:
                result = original(data)
            finally:
                api.get_image_feat, api.assign_image_feat = get_image, assign_image
        return runtime.finish(result, self.training)

    model.forward = MethodType(forward, model)
