"""Training entrypoint for IMG-FREQ-01 (50-epoch controlled frequency position benchmark).

Reuses ``full_training/experiments/image/_rgb_base`` data pipeline, sparse projection
labels, augmentations, loss, scheduler, and checkpoint protocol without modifying
``_rgb_base``. Adds:
- Support for BOTH ViT-grad variants (Positions A/B/C, with optional gradient checkpointing)
  and ViT-frozen variants (Positions D/E/Ctrl, zero backprop through ViT);
- Explicit audited parameter groups (immune to historical ``img_enc|block`` regex LR bug);
- Periodic lightweight mechanism diagnostics (2D FFT spectrum, pretrained drift, intra-patch
  mixed-class divergence, and gradient/update audit).

NOTE: This entrypoint is for server execution ONLY after explicit user authorization.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RGB_BASE = HERE.parent / "_rgb_base"
for p in (str(HERE), str(RGB_BASE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import diagnostics as diagmod  # noqa: E402
import models as freq_models  # noqa: E402
import paths as pathmod  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "frequency_positions_50ep.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="IMG-FREQ-01: Multi-position frequency guidance training")
    parser.add_argument("--variant", required=True, choices=freq_models.VARIANTS)
    parser.add_argument("--out", required=True, help="Output directory for checkpoints & metrics")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--paths", default=None, help="Path to paths.local.json")
    parser.add_argument("--grad-checkpointing", action="store_true",
                        help="Enable gradient checkpointing on frozen ViT for Positions A/B/C")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config, build model & parameter groups, print audit, and exit")
    return parser.parse_args(argv)


def _sparse_ce(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-image mean CE averaged across images that contain >= 1 valid projected point."""
    losses = []
    for bi in range(logits.shape[0]):
        mask = valid[bi].bool() & (labels[bi] >= 0)
        if bool(mask.any()):
            losses.append(F.cross_entropy(logits[bi, mask].float(), labels[bi, mask].long()))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        # Pure config + architecture audit without requiring nuScenes or HF weights
        report = {
            "variant": args.variant,
            "treatment": freq_models.TREATMENTS[args.variant],
            "requires_vit_grad": args.variant in freq_models.GRAD_THROUGH_VIT_VARIANTS,
            "grad_checkpointing": bool(args.grad_checkpointing),
            "config_protocol": config["protocol"],
            "diagnostic_hooks": config["diagnostics"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    import pipeline as base_pipeline  # noqa: E402
    import setup as base_setup  # noqa: E402

    resolved_paths = pathmod.resolve_paths(args.paths)
    pathmod.configure_hf_offline(resolved_paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proto = config["protocol"]
    base_setup.seed_everything(int(proto["seed"]))
    model = freq_models.build(
        args.variant,
        hidden=int(proto["hidden"]),
        classes=int(proto["classes"]),
        head_seed=int(proto["seed"]),
        grad_checkpointing=bool(args.grad_checkpointing or (args.variant in freq_models.GRAD_THROUGH_VIT_VARIANTS)),
    ).to(device)

    param_groups = model.parameter_groups(
        base_lr=float(proto["max_lr"]),
        weight_decay=float(proto["weight_decay"]),
    )
    optimizer = torch.optim.AdamW(param_groups)
    train_loader, val_loader = base_pipeline.build_loaders(resolved_paths, proto)
    total_steps = int(proto["epochs"]) * len(train_loader)
    scheduler = base_setup.build_scheduler(optimizer, proto, total_steps)

    provenance = {
        "experiment_id": "IMG-FREQ-01",
        "variant": args.variant,
        "treatment": freq_models.TREATMENTS[args.variant],
        "model_describe": model.describe(),
        "param_groups_audit": [
            {"name": g["name"], "lr": g["lr"], "num_params": sum(p.numel() for p in g["params"])}
            for g in param_groups
        ],
        "protocol": proto,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

    best_miou = -1.0
    diag_epochs = set(int(e) for e in config["diagnostics"].get("snapshot_epochs", [1, 2, 10, 25, 50]))
    diag_log_path = out_dir / "mechanism_diagnostics.jsonl"

    for epoch in range(1, int(proto["epochs"]) + 1):
        model.train()
        model.encoder.eval()  # Keep frozen DINOv2 strictly in eval mode
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        first_step_audit = None

        for step, batch in enumerate(train_loader, start=1):
            image = batch["image"].to(device, non_blocking=True)
            uv = batch["uv"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)

            before_snap = None
            if epoch == 1 and step == 1:
                before_snap = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                feats = model.features(image)
            logits = model.logits_from_features(feats, uv)
            loss = _sparse_ce(logits, labels, valid)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if epoch == 1 and step == 1:
                first_step_audit = diagmod.gradient_and_update_audit(model, optimizer, before_snap)

            loss_sum += float(loss.detach())
            steps += 1

        # Validation + optional mechanism diagnostic snapshot
        model.eval()
        conf = torch.zeros((int(proto["classes"]), int(proto["classes"])), dtype=torch.int64)
        fft_samples = []
        patch_sep_acc = []
        with torch.no_grad():
            for vstep, batch in enumerate(val_loader, start=1):
                image = batch["image"].to(device, non_blocking=True)
                uv = batch["uv"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                valid = batch["valid"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    feats = model.features(image)
                logits = model.logits_from_features(feats, uv)
                preds = logits.argmax(dim=-1)
                m = valid.bool() & (labels >= 0)
                if bool(m.any()):
                    t_flat = labels[m].cpu().long()
                    p_flat = preds[m].cpu().long()
                    conf += torch.bincount(t_flat * int(proto["classes"]) + p_flat,
                                           minlength=int(proto["classes"]) ** 2).reshape_as(conf)
                if epoch in diag_epochs and vstep <= 8:
                    fft_samples.append(diagmod.radial_fft_band_profile(feats["last"]))
                    patch_sep_acc.append(diagmod.intrapatch_mixed_class_separation(logits, uv, labels))

        tp = conf.diag().float()
        denom = (conf.sum(1) + conf.sum(0) - conf.diag()).float()
        ious = torch.where(denom > 0, tp / denom.clamp_min(1.0), torch.zeros_like(tp))
        miou = float(ious.mean() * 100.0)
        elapsed = time.perf_counter() - t0

        record_row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(steps, 1),
            "val_miou_pct": miou,
            "lr_groups": [float(g["lr"]) for g in optimizer.param_groups],
            "elapsed_sec": elapsed,
            "model_stats": dict(model.last_stats),
        }
        if first_step_audit is not None:
            record_row["first_step_audit"] = first_step_audit
        if fft_samples:
            record_row["fft_high_to_low_mean"] = sum(s["high_to_low_ratio"] for s in fft_samples) / len(fft_samples)
        with diag_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record_row, ensure_ascii=False) + "\n")

        if miou > best_miou:
            best_miou = miou
            torch.save(
                {"epoch": epoch, "val_miou_pct": miou, "variant": args.variant,
                 "trainable_state_dict": model.trainable_state_dict()},
                out_dir / "model_best.pth",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
