"""One real first update through the author's VINO models and data transforms."""
from copy import deepcopy
import tempfile


def view_batches(batch, rgb):
    if not rgb:
        return {"point": batch}
    from pointcloud_lab.eval_conditions import RING

    visible = batch["lab_visible"].bool()
    front = visible.new_tensor([camera == "CAM_FRONT" for camera in RING])
    if not (visible & front).any() or not (visible & ~front).any():
        raise RuntimeError("Choose a real batch with projected points in both front and other cameras")
    return {
        "clean": batch,
        "only_front": dict(batch, lab_visible=visible & front),
        "none": dict(batch, lab_visible=visible & False),
    }


def check_first_update(cfg, out, frame_index, frames, rgb):
    import torch
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed
    from pointcept.utils.optimizer import build_optimizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("VINO first update needs one explicitly selected CUDA GPU")
    if not cfg.enable_amp or cfg.gradient_accumulation_steps != 1:
        raise ValueError("The project VINO protocol requires AMP and one optimizer update per batch")
    frozen = cfg.model.freeze_backbone
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[cfg.amp_dtype]
    torch.cuda.reset_peak_memory_stats()
    set_seed(cfg.seed)
    dataset = build_dataset(cfg.data.train)
    if frame_index + frames > len(dataset.data_list):
        raise ValueError("Choose real frame indices inside the unlooped training split")
    if rgb:
        dataset.camera_condition = "clean"
    examples = [dataset[index] for index in range(frame_index, frame_index + frames)]
    batch = point_collate_fn(examples, mix_prob=cfg.mix_prob)
    batch = {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    if (batch["feat"].shape != (len(batch["coord"]), 7) or batch["segment"].shape != (len(batch["coord"]),)
            or not torch.isfinite(batch["feat"]).all() or not (batch["segment"] >= 0).any()
            or len(batch["offset"]) != frames):
        raise RuntimeError("Invalid native Volt seven-channel batch or label alignment")
    cases = view_batches(batch, rgb)

    model = build_model(deepcopy(cfg.model)).cuda().train()
    if model.backbone.training == frozen or any(p.requires_grad == frozen for p in model.backbone.parameters()):
        raise RuntimeError("Volt trainability differs from the requested backbone mode")
    if rgb and (model.online_rgb.encoder.training or any(p.requires_grad for p in model.online_rgb.encoder.parameters())):
        raise RuntimeError("Frozen DINO encoder must remain in eval mode")
    targets = {"seg_heads.Default.weight": model.seg_heads["Default"].weight}
    if rgb:
        targets["online_rgb.project.weight"] = model.online_rgb.project.weight
    if not frozen:
        for block in (0, cfg.model.backbone.depth - 1):
            name = f"blocks.{block}.attn.qkv.weight"
            targets[f"backbone.{name}"] = model.backbone.get_parameter(name)
    optimizer = build_optimizer(deepcopy(cfg.optimizer), model, deepcopy(cfg.param_dicts))
    optimizer.zero_grad(set_to_none=True)
    members = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if not all(id(parameter) in members for parameter in targets.values()):
        raise RuntimeError("A probe target is missing from the author optimizer")
    before = {name: p.detach().clone() for name, p in targets.items()}
    scaler = torch.amp.GradScaler("cuda")
    with torch.autocast("cuda", dtype=amp_dtype):
        loss = model(batch)["loss"]
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite VINO first training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    if any(p.grad is not None and (not p.requires_grad or not torch.isfinite(p.grad).all())
           for p in model.parameters()):
        raise RuntimeError("VINO produced a frozen or nonfinite gradient")
    grad_norms = {name: p.grad.detach().float().norm().item() if p.grad is not None else 0.
                  for name, p in targets.items()}
    if not all(0 < norm < float("inf") for norm in grad_norms.values()):
        raise RuntimeError(f"VINO first update missed a trainable parameter: {grad_norms}")
    if cfg.clip_grad is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad, error_if_nonfinite=True)
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < scale or any(torch.equal(before[name], p.detach()) for name, p in targets.items()):
        raise RuntimeError("AMP skipped the update or a tracked VINO parameter did not change")

    def infer(network, data):
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
            result = network(data)
        logits = result["seg_logits"]
        if (logits.shape != (len(batch["coord"]), 16) or not torch.isfinite(logits).all()
                or not torch.isfinite(result["loss"])):
            raise RuntimeError("VINO returned invalid logits or evaluation loss")
        return logits.detach(), float(result["loss"])

    train_loss = float(loss.detach())
    model.eval()
    observed, report = {}, {}
    calls = []
    # The adapter calls forward_features directly.
    hook = (model.online_rgb.encoder.patch_embed.register_forward_pre_hook(lambda *_: calls.append(1))
            if rgb else None)
    try:
        for name, data in cases.items():
            calls.clear()
            observed[name], val_loss = infer(model, data)
            report[name] = {"loss": val_loss, "finite_logits": True}
            if rgb:
                report[name].update(encoder_calls=len(calls), projected_points=int(data["lab_visible"].any(1).sum()))
                if bool(calls) != (name != "none"):
                    raise RuntimeError(f"Unexpected DINO invocation for {name}")
        if rgb:
            missing = cases["none"]
            altered, _ = infer(model, dict(missing, lab_rgb=255 - missing["lab_rgb"]))
            torch.testing.assert_close(altered, observed["none"], rtol=0, atol=0)
            report["none"]["withheld_rgb_invariant"] = True
    finally:
        if hook is not None:
            hook.remove()

    with tempfile.TemporaryFile(dir=out) as checkpoint:
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        del model, optimizer, targets, before, loss
        config = deepcopy(cfg.model)
        config.point_weights = None
        # Build the RGB architecture via the registered factory and strict-load the entire project state.
        reloaded = build_model(config)
        reloaded.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    reloaded.cuda().eval()
    for name, data in cases.items():
        logits, _ = infer(reloaded, data)
        torch.testing.assert_close(logits, observed[name], rtol=1e-4, atol=1e-4)
    return {"status": "vino_first_update_ok", "frames": frames, "frame_indices": list(range(frame_index, frame_index + frames)),
            "points": len(batch["coord"]), "labeled_points": int((batch["segment"] >= 0).sum()),
            "loss": train_loss, "updated_grad_l2": grad_norms,
            "amp_dtype": cfg.amp_dtype, "amp_update": True, "frozen_volt": frozen, "strict_reload": True,
            "views": report, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
