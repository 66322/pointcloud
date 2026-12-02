"""Trace numerical boundaries on the first actual DITR training batch."""
from collections.abc import Mapping
from contextlib import contextmanager

import torch

from .common import write_json


@contextmanager
def trace_first_forward(model, api, batch, output):
    rows = []
    values = []
    hooks = []

    def record(name, tensor):
        if not isinstance(tensor, torch.Tensor) or not tensor.numel():
            return
        tensor = tensor.detach()
        metadata = {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        if tensor.is_floating_point():
            smallest, largest = torch.aminmax(tensor)
            value = (torch.isfinite(smallest) & torch.isfinite(largest)).long()
            key = "finite"
        elif tensor.dtype == torch.bool:
            value = tensor.sum()
            key = "true_count"
        else:
            return
        rows.append((metadata, key))
        values.append(value)

    def record_output(name, value):
        if isinstance(value, Mapping):
            for key in ("image_feat", "lab_image_valid", "feat", "loss"):
                record(f"{name}.{key}", value.get(key))
            sparse = value.get("sparse_conv_feat")
            if sparse is not None:
                record(f"{name}.sparse_features", sparse.features)
        elif isinstance(value, (tuple, list)):
            for i, tensor in enumerate(value):
                record(f"{name}.{i}", tensor)
        else:
            record(name, value)

    def after(name):
        def hook(_module, _args, value):
            record_output(name, value)

        return hook

    with torch.no_grad():
        for key in ("feat", "coord", "image", "image_mask"):
            record(f"batch.{key}", batch.get(key))
        if "image_coord" in batch and "image_mask" in batch:
            coords = batch["image_coord"].masked_fill(~batch["image_mask"].bool()[..., None], 0)
            record("batch.visible_image_coord", coords)

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, api.SerializedPooling):
                def before(_module, args, name=name):
                    record_output(name + ".input", args[0])

                hooks.append(layer.register_forward_pre_hook(before))
            if (isinstance(layer, (api.SerializedPooling, api.SerializedUnpooling))
                    or name in {"backbone.img_enc", "backbone.embedding", "backbone.enc",
                                "backbone.dec", "backbone", "seg_head", ""}
                    or ".proj_image_feat" in name):
                hooks.append(layer.register_forward_hook(after(name or "segmentor")))
        for index, criterion in enumerate(getattr(getattr(model, "criteria", None), "criteria", ())):
            if isinstance(criterion, torch.nn.Module):
                name = f"criteria.{index}.{type(criterion).__name__}"
                hooks.append(criterion.register_forward_hook(after(name)))
        yield
    finally:
        for hook in hooks:
            hook.remove()
        # All observations are scalars from the same device. Copy them once.
        scalars = torch.stack(values).tolist() if values else []
        records = [{**row, key: bool(value) if key == "finite" else value}
                   for (row, key), value in zip(rows, scalars)]
        first_bad = next((row["name"] for row in records if row.get("finite") is False), None)
        write_json(output / "first_step_trace.json", {"first_nonfinite_boundary": first_bad, "tensors": records})
