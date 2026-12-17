"""ALIGN-CORR-01 & ALIGN-CORR-02: Real DITR Evaluation Entrypoint (clean / yaw / tx / overlap strata).

Evaluates trained ``model_best.pth`` on nuScenes-lidarseg 6,019 raw-point validation frames across:
- ``clean``, ``only_front``, ``none``
- Controlled calibration perturbations: ``yaw_p1``, ``yaw_m1``, ``yaw_p3``, ``yaw_m3`` (horizontal
  pinhole shift ``du = focal_px * tan(delta_yaw)``) and ``tx_020`` (depth-inverse lateral shift
  ``du = focal_px * 0.20 / max(z, 1.0)``)
- Dedicated **multi-camera overlap stratum (`overlap_in` vs `single_view` vs `frustum_out`)** to
  isolate ALIGN-CORR-02's real contribution on the 6.52% overlap zone!
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DITR_BASE = HERE.parents[1] / "fusion" / "_ditr_base"
for _p in (str(DITR_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from correspondence import CORR_MODES, install_ditr_prefusion_correspondence  # noqa: E402
import record  # noqa: E402
from train import (  # noqa: E402
    DEFAULT_CONFIG,
    DIAG_KEYS,
    corr_settings,
    freeze_vision_compat,
    protocol_for_mode,
)

EVAL_CONDITIONS = ("clean", "yaw_p1", "yaw_m1", "yaw_p3", "yaw_m3", "tx_020", "only_front", "none")
YAW_DEGREES = {"yaw_p1": 1.0, "yaw_m1": -1.0, "yaw_p3": 3.0, "yaw_m3": -3.0}


def perturb_projection_coords(
    image_coord: torch.Tensor,
    image_mask: torch.Tensor,
    coord: torch.Tensor,
    condition: str,
    *,
    focal_px: float = 530.0,
    image_hw: tuple = (378, 672),
):
    """Apply deterministic pinhole yaw or lateral translation shift to projected 2D coords."""
    if condition in ("clean", "only_front", "none"):
        return image_coord, image_mask
    ic = image_coord.clone().float()
    mask = image_mask.clone().bool()
    h, w = float(image_hw[0]), float(image_hw[1])
    if condition in YAW_DEGREES:
        du = float(focal_px) * math.tan(math.radians(YAW_DEGREES[condition]))
        ic[..., 0] = ic[..., 0] + du
    elif condition == "tx_020":
        z = coord.float().norm(dim=-1, keepdim=True).clamp_min(1.0)
        du = float(focal_px) * 0.20 / z
        ic[..., 0] = ic[..., 0] + du
    else:
        raise ValueError(f"Unknown calibration condition {condition!r}")
    in_img = (ic[..., 0] >= 0.0) & (ic[..., 0] < w) & (ic[..., 1] >= 0.0) & (ic[..., 1] < h)
    return ic.to(image_coord.dtype), mask & in_img


def _perturb_frame_fragments(frame: dict, condition: str, focal_px: float) -> dict:
    if condition in ("clean", "only_front", "none"):
        return frame
    out = dict(frame)
    frags = []
    for frag in frame["fragment_list"]:
        fc = dict(frag)
        if "image_coord" in fc and "image_mask" in fc:
            img_t = fc.get("image")
            hw = (int(img_t.shape[-2]), int(img_t.shape[-1])) if img_t is not None else (378, 672)
            ic, im = perturb_projection_coords(
                torch.as_tensor(fc["image_coord"]),
                torch.as_tensor(fc["image_mask"]),
                torch.as_tensor(fc["coord"]),
                condition, focal_px=focal_px, image_hw=hw,
            )
            fc["image_coord"] = ic.numpy() if not isinstance(fc["image_coord"], torch.Tensor) else ic
            fc["image_mask"] = im.numpy() if not isinstance(fc["image_mask"], torch.Tensor) else im
        frags.append(fc)
    out["fragment_list"] = frags
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=CORR_MODES)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--condition", required=True, choices=EVAL_CONDITIONS)
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    raw_protocol = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    settings = corr_settings(raw_protocol, args.mode)
    protocol = protocol_for_mode(raw_protocol, args.mode)

    import checkpoint
    import evaluate as base_eval
    import paths as paths_module
    import pipeline
    import setup

    paths = paths_module.load(args.paths)
    weight = paths_module.absolute(args.weight)
    output = paths_module.absolute(args.out) / args.condition
    output.mkdir(parents=True, exist_ok=True)

    state = checkpoint.load_best_state(weight)
    saved_run = (state.get("lab") or {}).get("run_id")
    if saved_run != protocol["id"]:
        raise SystemExit(f"权重 run_id={saved_run} 与协议 {protocol['id']} 不一致")

    torch.cuda.set_device(0)
    device = torch.device("cuda")
    provenance = paths_module.enter_upstream(paths)

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
    )
    cfg, audit = setup.build_config(paths, protocol, output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    cfg.dump(str(output / "eval_config.py"))

    model = build_model(cfg.model)
    frozen = freeze_vision_compat(model)
    matcher = install_ditr_prefusion_correspondence(model, image_api, **settings)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()}, strict=True)
    model.to(device).eval()

    pipelines = record.tta_pipelines(protocol, args.tta)
    cfg.data.test.test_cfg.aug_transform = pipelines
    cam_cond = args.condition if args.condition in ("clean", "only_front", "none") else "clean"
    dataset = pipeline.condition_dataset(build_dataset(cfg.data.test), cam_cond)
    frames = len(dataset)
    if frames != record.VALIDATION_FRAMES and not args.allow_subset:
        raise SystemExit(f"评测帧数 {frames} != {record.VALIDATION_FRAMES}")

    names = [dataset.get_data_name(i) for i in range(frames)]
    scene_mapping = record.frame_scene_map(paths, names)
    scene_tokens, scene_rows = record.scene_layout(scene_mapping, names)
    scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
    matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    strata_matrices = {}
    diag_sum = {k: 0.0 for k in DIAG_KEYS}
    frame_seconds = []

    # Wrap dataset.get_data to also record raw multi-view count per original point (for 6.52% overlap stratum!)
    orig_reader = dataset.get_data

    def reader_with_view_counts(index):
        frame = orig_reader(index)
        reader_with_view_counts.view_counts = np.asarray(frame["image_mask"], dtype=bool).sum(-1)
        return frame

    dataset.get_data = reader_with_view_counts

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for idx in range(frames):
            t0 = time.perf_counter()
            frame = _perturb_frame_fragments(dataset[idx], args.condition, settings["nominal_focal_px"])
            probs, labels, _, _, _, _ = record.frame_probabilities(model, frame, device, with_loss=False)
            coords, frustum, _ = orig_reader.original
            vc = reader_with_view_counts.view_counts
            masks = base_eval.strata_masks(coords, frustum, labels)
            masks["overlap_multiview"] = vc >= 2
            masks["single_view_only"] = vc == 1
            pred = probs.argmax(-1).cpu().numpy()
            conf = record.matrix_from(pred, labels)
            matrix += conf
            scene_matrix[scene_rows[idx]] += conf.reshape(-1)
            base_eval.accumulate_strata(strata_matrices, masks, pred, labels)
            for k in DIAG_KEYS:
                diag_sum[k] += float(matcher.last_diagnostics.get(k, 0.0))
            frame_seconds.append(time.perf_counter() - t0)

    seconds = np.asarray(frame_seconds, dtype=np.float64)
    metrics = record.scores(matrix)
    summary = {
        "schema": "ditr_align_corr_eval_v2",
        "experiment_id": "ALIGN-CORR-01-02",
        "mode": args.mode, "condition": args.condition, "weight": str(weight),
        "frames": frames, "test_aug_count": len(pipelines), "tta": args.tta, "run_id": saved_run,
        "perturbation_note": (
            "Analytic pinhole shift using nominal_focal_px on image_coord; exact 3D sensor-extrinsic "
            "reprojection is available via pointcloud_lab.proposal_data on server raw infos."
            if args.condition not in ("clean", "only_front", "none") else "Unperturbed camera mask condition"
        ),
        "overall": metrics, "per_class": metrics["per_class"],
        "strata": {k: record.scores(v) for k, v in sorted(strata_matrices.items())},
        "correspondence_diagnostics": {k: diag_sum[k] / max(frames, 1) for k in DIAG_KEYS},
        "scenes": len(scene_tokens),
        "scene_confusion": {tok: scene_matrix[r].tolist() for r, tok in enumerate(scene_tokens)},
        "timing": {"total_seconds": float(seconds.sum()), "median_ms": float(1000 * np.median(seconds))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "frozen": frozen, "settings": settings, "protocol": protocol, "config_audit": audit,
        "provenance": provenance,
    }
    record.write_json(output / "summary.json", summary)
    print(f"[ALIGN-CORR {args.mode}/{args.condition}/tta{len(pipelines)}] mIoU={metrics['miou_pct']:.2f} "
          f"overlap_mIoU={summary['strata'].get('overlap_multiview', {}).get('miou_pct')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
