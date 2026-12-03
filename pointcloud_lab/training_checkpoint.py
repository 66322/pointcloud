"""Rolling training state shared with the real single-frame smoke."""
import os
import random

import numpy as np
import torch

from .training_models import load_full_state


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
