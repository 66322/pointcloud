"""Evaluation & Mechanism Diagnostic Export Entrypoint for IMG-FREQ-01 (wired to _rgb_base).

Strictly reuses ``_rgb_base`` evaluation semantics:
- Verified protocol & checkpoint identity via ``checkpoint.load_best`` (rejects cross-variant
  or cross-encoder checkpoints);
- Exact ``_rgb_base/pipeline.py:collate`` batch keys ``cls`` and ``mask``;
- Primary metric: ``sparse_miou_pct`` (projected valid pixels only; NOT dense image mIoU);
- Outputs standard ``metrics.json``, ``per_class.csv``, ``scene_confusion.npz``, ``summary.json``,
  plus full mechanism diagnostics (2D FFT radial spectrum, pretrained feature drift, mixed-class
  intra-patch separation, and edge-vs-noise selectivity).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RGB_BASE = HERE.parent / "_rgb_base"
for _p in (str(RGB_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import checkpoint  # noqa: E402
import diagnostics as diagmod  # noqa: E402
import models as freq_models  # noqa: E402
import paths as pathmod  # noqa: E402
import record  # noqa: E402
import setup  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "frequency_positions_50ep.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate IMG-FREQ-01 checkpoint & export mechanism diagnostics (wired to _rgb_base)"
    )
    parser.add_argument("--variant", required=True, choices=freq_models.VARIANTS)
    parser.add_argument("--paths", required=True, help="paths.local.json")
    parser.add_argument("--weight", required=True, help="Path to trained model/model_best.pth")
    parser.add_argument("--out", required=True, help="Evaluation output directory (refuses overwrite)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Protocol JSON")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args(argv)


def run_evaluation_loop(
    *,
    model: freq_models.FrequencyPositionSegmentor,
    loader,
    values: dict,
    config: dict,
    output: Path,
    device: torch.device,
    weight_path: Path,
    epoch: Optional[int] = None,
    validation: Optional[dict] = None,
    lab_identity: Optional[dict] = None,
    scene_list=None,
    scene_source: str = "unspecified",
    split: str = "val",
    limit: Optional[int] = None,
    use_autocast: Optional[bool] = None,
    max_diag_batches: int = 16,
) -> Dict[str, object]:
    """Reusable real-contract evaluation & diagnostic export loop."""
    import labels as labmod
    import pipeline

    amp_enabled = (device.type == "cuda") if use_autocast is None else bool(use_autocast)
    amp_dtype = str(values.get("amp", "bfloat16"))
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)
    model.eval()

    start = time.perf_counter()
    matrix = record.new_matrix()
    scenes = {}
    labels_stats = pipeline.merge_stats([])
    per_frame_seconds = []
    images = valid_pixels = empty_images = loss_images = 0
    loss_sum = 0.0
    fft_list, drift_list, sep_list = [], [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for b_idx, packed in enumerate(loader):
            t0 = time.perf_counter()
            image = packed["image"].to(device, non_blocking=True)
            uv = packed["uv"].to(device, non_blocking=True)
            cls = packed["cls"].to(device, non_blocking=True)
            mask = packed["mask"].to(device, non_blocking=True)

            with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                features = model.features(image)
            logits = model.logits_from_features(features, uv)

            per_pixel = pipeline.pixel_ce(logits, cls)
            per_image, has = pipeline.per_image_ce(per_pixel, mask)
            if bool(has.any()):
                loss_sum += float(per_image[has].sum())
                loss_images += int(has.sum())

            predicted = logits.argmax(-1).cpu().numpy()
            target = cls.cpu().numpy()
            keep = mask.cpu().numpy()
            indices = packed["index"].numpy()
            images += len(indices)
            valid_pixels += int(keep.sum())
            empty_images += int((~has.cpu().numpy()).sum())
            per_frame_seconds.extend([(time.perf_counter() - t0) / max(len(indices), 1)] * len(indices))
            if "stats" in packed:
                labmod.add_stats(labels_stats, pipeline.merge_stats(packed["stats"]))

            for row_i, frame_idx in enumerate(indices):
                rows = keep[row_i]
                if not rows.any():
                    continue
                record.accumulate(matrix, predicted[row_i][rows], target[row_i][rows])
                scene = scene_list[int(frame_idx)] if scene_list else "<scene-id-missing>"
                entry = scenes.setdefault(scene, [record.new_matrix(), 0])
                record.accumulate(entry[0], predicted[row_i][rows], target[row_i][rows])
                entry[1] += 1

            if b_idx < max_diag_batches:
                fft_list.append(diagmod.radial_fft_band_profile(features["last"]))
                sep_list.append(diagmod.intrapatch_mixed_class_separation(
                    logits, uv, cls, patch=model.patch, input_hw=model.input_hw,
                    ignore_index=pathmod.IGNORE,
                ))
                if model.requires_vit_grad:
                    with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                        raw_last = model.encoder(image)
                    drift_list.append(diagmod.pretrained_feature_drift(features["last"], raw_last))

        def _probe_fn(img_t: torch.Tensor) -> torch.Tensor:
            with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                f = model.features(img_t)
            if model.parallel_wavelet is not None:
                return model.parallel_wavelet(img_t.float())
            return f["last"]

        edge_noise = diagmod.edge_vs_noise_selectivity(
            _probe_fn, input_hw=model.input_hw, device=device, seed=int(values["seed"])
        )

    peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    metrics = record.scores(matrix)
    frames = max(int(images), 1)
    per_frame = np.asarray(per_frame_seconds, dtype=np.float64) * 1000.0
    mixed_divs = [x["mixed_patch_prob_divergence"] for x in sep_list
                  if x["mixed_patch_prob_divergence"] is not None]
    pure_divs = [x["pure_patch_prob_divergence"] for x in sep_list
                 if x["pure_patch_prob_divergence"] is not None]
    diagnostics_report = {
        "fft_high_to_low_ratio_mean": sum(x["high_to_low_ratio"] for x in fft_list) / max(len(fft_list), 1),
        "fft_low_share_mean": sum(x["low_band_share"] for x in fft_list) / max(len(fft_list), 1),
        "fft_high_share_mean": sum(x["high_band_share"] for x in fft_list) / max(len(fft_list), 1),
        "pretrained_cosine_sim_mean": (
            sum(x["cosine_sim_to_frozen"] for x in drift_list) / len(drift_list) if drift_list else 1.0
        ),
        "pretrained_rel_l2_drift_mean": (
            sum(x["relative_l2_drift"] for x in drift_list) / len(drift_list) if drift_list else 0.0
        ),
        "mixed_patch_prob_divergence_mean": (sum(mixed_divs) / len(mixed_divs)) if mixed_divs else None,
        "pure_patch_prob_divergence_mean": (sum(pure_divs) / len(pure_divs)) if pure_divs else None,
        "edge_vs_noise": edge_noise,
    }

    metrics.update(
        split=split, images=images, valid_pixels=valid_pixels, empty_images=empty_images,
        epoch=int(epoch) if epoch is not None else None, weight=str(weight_path),
        loss=(loss_sum / loss_images) if loss_images else None,
        coverage=record.coverage(labels_stats, frames),
        per_frame_ms_median=float(np.median(per_frame)) if len(per_frame) else None,
        per_frame_ms_p95=float(np.percentile(per_frame, 95)) if len(per_frame) else None,
        scene_source=scene_source, scene_ids_resolved=scene_list is not None,
        tta="无（二维任务不设 TTA；单次前向、无增强）",
        metric_scope=pathmod.METRIC_SCOPE,
        diagnostics=diagnostics_report,
    )
    order = sorted(scenes)
    record.write_scene_confusion(
        output / "scene_confusion.npz", order,
        [scenes[s][0] for s in order], [scenes[s][1] for s in order],
        int(epoch) if epoch is not None else -1, scene_source,
    )
    record.write_json(output / "metrics.json", metrics)
    with (output / "per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "iou_pct", "support", "predicted", "tp", "fp", "fn"])
        for name, entry in metrics["per_class"].items():
            writer.writerow([name, entry["iou_pct"], entry["support"], entry["predicted"],
                             entry["tp"], entry["fp"], entry["fn"]])

    summary = {
        "schema": "img_freq_positions_evaluate_v2",
        "status": "completed",
        "experiment_id": "IMG-FREQ-01",
        "variant": model.variant,
        "treatment": pathmod.TREATMENT,
        "metric_scope": pathmod.METRIC_SCOPE,
        "reads_point_cloud_at_inference": False,
        "subset_debug": {"limit": limit} if limit else None,
        "config": config,
        "values": values,
        "weight": str(weight_path),
        "best_epoch": int(epoch) if epoch is not None else None,
        "best_validation": validation,
        "weight_identity": lab_identity,
        "freeze_audit": audit,
        "model": model.describe(),
        "images": images,
        "valid_pixels": valid_pixels,
        "empty_images": empty_images,
        "sparse_miou_pct": metrics["sparse_miou_pct"],
        "miou_all16_pct": metrics["miou_all16_pct"],
        "macc_pct": metrics["macc_pct"],
        "oa_pct": metrics["oa_pct"],
        "diagnostics": diagnostics_report,
        "metrics_file": str(output / "metrics.json"),
        "per_class_file": str(output / "per_class.csv"),
        "scene_confusion": str(output / "scene_confusion.npz"),
        "wall_seconds": time.perf_counter() - start,
        "peak_gpu_mb": record.peak_mb(peak),
        "torch": torch.__version__,
    }
    record.write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    args = parse_args(argv)
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, resume=False)
    os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：评测跑冻结 DINOv2-L/14（CPU 检查请跑 smoke.py）")
    device = torch.device("cuda")
    weight = Path(args.weight).expanduser().resolve()
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}")

    import pipeline
    from pointcloud_lab.common import load_infos, select_infos

    original_treatment = pathmod.TREATMENT
    pathmod.TREATMENT = freq_models.TREATMENTS[args.variant]
    try:
        infos = (select_infos(load_infos(paths[f"{args.split}_info"]), limit=limit)
                 if limit else load_infos(paths[f"{args.split}_info"]))
        scene_list, scene_source = record.scene_ids(infos, pathmod.scene_samples_path(paths))
        model = freq_models.build(
            args.variant, hidden=values["hidden"], classes=values["classes"],
            head_seed=freq_models.HEAD_SEED,
        ).to(device)
        setup.freeze_encoder(model.encoder)
        protocol_identity = {"config": config, "values": values, "subset_limit": limit}
        epoch, validation, lab_identity = checkpoint.load_best(weight, model, protocol=protocol_identity)
        dataset = pipeline.FrameDataset(infos, paths, values, training=False)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=values["batch_size"], shuffle=False,
            num_workers=values["workers"], collate_fn=pipeline.collate,
            worker_init_fn=pipeline.initialize_worker, pin_memory=True,
            prefetch_factor=values["prefetch_factor"], drop_last=False,
        )
        summary = run_evaluation_loop(
            model=model, loader=loader, values=values, config=config, output=output,
            device=device, weight_path=weight, epoch=epoch, validation=validation,
            lab_identity=lab_identity, scene_list=scene_list, scene_source=scene_source,
            split=args.split, limit=limit,
        )
        summary["gpu"] = args.gpu
        summary["command"] = " ".join(sys.argv)
        record.write_json(output / "summary.json", summary)
        print(json.dumps({
            "variant": args.variant,
            "sparse_miou_pct": summary["sparse_miou_pct"],
            "miou_all16_pct": summary["miou_all16_pct"],
            "diagnostics": summary["diagnostics"],
        }, ensure_ascii=False, indent=1))
    finally:
        pathmod.TREATMENT = original_treatment
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
