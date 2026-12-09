"""Rolling training state shared with the real single-frame smoke."""
import os
import random

import numpy as np
import torch

from .training_models import load_full_state


VISION_STATE = "backbone.img_enc."


def milestone_path(run, epoch):
    return run / "model" / f"model_epoch_{epoch:03d}.pth"


def save_milestone(path, model, *, method, protocol, epoch, attempts, updates):
    encoder = model.backbone.img_enc
    if encoder.training or any(parameter.requires_grad for parameter in encoder.parameters()):
        raise ValueError("Adaptation snapshots require the registered frozen image encoder")
    state = {key: value for key, value in model.state_dict().items() if not key.startswith(VISION_STATE)}
    temporary = str(path) + ".tmp"
    torch.save({"state_dict": state, "epoch": epoch, "attempts": attempts, "updates": updates,
                "lab": {"method": method, "protocol": protocol, "layout": "adaptation_frozen_vision_v1"}}, temporary)
    os.replace(temporary, path)


def load_milestone(path, model, *, experiment, epoch):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(experiment, layout="adaptation_frozen_vision_v1")
    if snapshot.get("lab") != expected or snapshot.get("epoch") != epoch:
        raise ValueError("Adaptation checkpoint does not match its training experiment and epoch")
    final = model.state_dict()
    learned = snapshot["state_dict"]
    if set(learned) != {key for key in final if not key.startswith(VISION_STATE)}:
        raise ValueError("Adaptation checkpoint differs from the registered model state")
    model.load_state_dict(dict(final, **learned), strict=True)


def save_training_checkpoint(path, model, optimizer, scheduler, scaler, policy, *,
                             method, protocol, epoch, next_batch, attempts, updates):
    payload = {
        "epoch": epoch, "next_batch": next_batch, "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "attempts": attempts, "updates": updates,
        "lab": {"method": method, "protocol": protocol},
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None},
        "camera_rng": policy.generator.get_state(),
        "camera_calls": policy.calls, "cameras_dropped": policy.dropped,
    }
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_training_checkpoint(path, model, optimizer, scheduler, scaler, policy, *,
                                method, protocol):
    state = load_full_state(model, path)
    if state["lab"] != {"method": method, "protocol": protocol}:
        raise ValueError("Checkpoint requires the identical saved method and training protocol")
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("Checkpoint AMP state disagrees with the active protocol")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler:
        scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    policy.generator.set_state(state["camera_rng"])
    policy.calls = state.get("camera_calls", 0)
    policy.dropped = state.get("cameras_dropped", 0)
    return state["epoch"], state["next_batch"], state["attempts"], state["updates"]
