"""Run the Gemini models on tiny mixed frames in CPU BF16, without loading external assets."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

FULL = Path(__file__).resolve().parents[1] / "full_training"
sys.path.insert(0, str(FULL))
from experiments.next_stage.runtime.fast_data import make_synthetic_batch
from experiments.next_stage.stage2_backbones.train_litept_variants import build_model
from experiments.next_stage.stage3_litept_region_ditr.train import build_stage3_model
from experiments.next_stage.stage4_point_teacher_distill.train import build_stage4_model
from experiments.next_stage.stage5_6_expansions.train import build_expansion_model

BUILDERS = {
    "stage2_backbones": build_model,
    "stage3_litept_region_ditr": build_stage3_model,
    "stage4_point_teacher_distill": build_stage4_model,
    "stage5_6_expansions": build_expansion_model,
}


def check(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    protocol = config["protocol"]
    builder = BUILDERS[path.parents[1].name]
    model = builder(config, {}, True)
    batch = make_synthetic_batch(
        batch_size=2, raw_points_per_frame=56, image_hw=(84, 140), mix_prob=1.0,
        with_images=builder != build_model,
        with_sam2=config["model"].get("require_sam2_cache", False) or builder == build_stage4_model,
        with_sweeps=protocol.get("num_sweeps", 1) > 1,
    )
    if protocol.get("camera_failure_aug") == "structured_hard_soft":
        batch["teacher_rgb"] = torch.randint(0, 255, (2, 6, 84, 140, 3), dtype=torch.uint8)
        batch["teacher_vitality"] = batch["image_vitality"].clone()
        batch["cam_alive"][0] = False
        batch["image_mask"][batch["orig_frame_id"] == 0] = False
        if "lowlabel_1pct" in path.name:
            batch["cam_alive"].zero_()
            batch["image_mask"].zero_()
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(batch)["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    model.eval()
    if builder == build_stage4_model or path.name.startswith("e6_1_"):
        for key in ("image", "image_vitality", "sam2_region_map", "sam2_conf_map"):
            batch.pop(key, None)
        batch["image_mask"].zero_()
        batch["cam_alive"].zero_()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(batch)["seg_logits"]
    assert logits.isfinite().all()
    model.load_state_dict(model.state_dict(), strict=True)
    print("PASS", config["id"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(3)
    for path in sorted((FULL / "experiments/next_stage").glob("stage*/configs/*.json")):
        check(path)
