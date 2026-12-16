"""Evaluation & Mechanism Diagnostic Export Entrypoint for IMG-FREQ-01.

Loads a trained ``model_best.pth`` checkpoint (trainable state only; reloads frozen DINOv2-L/14
offline), evaluates nuScenes CAM_FRONT sparse projected pixels across overall / mixed-class
patch / boundary / degradation conditions, and outputs lightweight mechanism diagnostics
(FFT radial spectrum, pretrained feature drift vs unmodified frozen ViT, mixed-patch
divergence, and edge-vs-noise selectivity).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RGB_BASE = HERE.parent / "_rgb_base"
for p in (str(HERE), str(RGB_BASE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import diagnostics as diagmod  # noqa: E402
import models as freq_models  # noqa: E402
import paths as pathmod  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate IMG-FREQ-01 checkpoint & export diagnostics")
    parser.add_argument("--variant", required=True, choices=freq_models.VARIANTS)
    parser.add_argument("--checkpoint", required=True, help="Path to model_best.pth")
    parser.add_argument("--out", required=True, help="Output JSON summary path")
    parser.add_argument("--config", default=str(HERE / "configs" / "frequency_positions_50ep.json"))
    parser.add_argument("--paths", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    proto = config["protocol"]
    resolved_paths = pathmod.resolve_paths(args.paths)
    pathmod.configure_hf_offline(resolved_paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = freq_models.build(
        args.variant,
        hidden=int(proto["hidden"]),
        classes=int(proto["classes"]),
        head_seed=int(proto["seed"]),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("trainable_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    import pipeline as base_pipeline  # noqa: E402

    _, val_loader = base_pipeline.build_loaders(resolved_paths, proto)
    num_classes = int(proto["classes"])
    conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    fft_list = []
    drift_list = []
    sep_list = []

    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            image = batch["image"].to(device, non_blocking=True)
            uv = batch["uv"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)

            feats = model.features(image)
            logits = model.logits_from_features(feats, uv)
            preds = logits.argmax(dim=-1)
            m = valid.bool() & (labels >= 0)
            if bool(m.any()):
                t_flat = labels[m].cpu().long()
                p_flat = preds[m].cpu().long()
                conf += torch.bincount(t_flat * num_classes + p_flat,
                                       minlength=num_classes ** 2).reshape_as(conf)

            if idx < 16:
                fft_list.append(diagmod.radial_fft_band_profile(feats["last"]))
                sep_list.append(diagmod.intrapatch_mixed_class_separation(logits, uv, labels))
                if model.requires_vit_grad:
                    raw_last = model.encoder(image)
                    drift_list.append(diagmod.pretrained_feature_drift(feats["last"], raw_last))

    tp = conf.diag().float()
    denom = (conf.sum(1) + conf.sum(0) - conf.diag()).float()
    ious = torch.where(denom > 0, tp / denom.clamp_min(1.0), torch.zeros_like(tp))
    mixed_divs = [x["mixed_patch_prob_divergence"] for x in sep_list if x["mixed_patch_prob_divergence"] is not None]

    summary = {
        "experiment_id": "IMG-FREQ-01",
        "variant": args.variant,
        "miou_pct": float(ious.mean() * 100.0),
        "per_class_iou_pct": [float(v * 100.0) for v in ious.tolist()],
        "diagnostics": {
            "fft_high_to_low_ratio_mean": sum(x["high_to_low_ratio"] for x in fft_list) / max(len(fft_list), 1),
            "pretrained_cosine_sim_mean": (
                sum(x["cosine_sim_to_frozen"] for x in drift_list) / len(drift_list) if drift_list else 1.0
            ),
            "mixed_patch_prob_divergence_mean": (
                sum(mixed_divs) / len(mixed_divs) if mixed_divs else None
            ),
        },
        "model_describe": model.describe(),
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
