"""IMG-FREQ-02 & IMG-FREQ-03: Real Full-4-Stage DITR Evaluation Entrypoint (wired to _ditr_base).

Evaluates trained ``model_best.pth`` on nuScenes-lidarseg 6,019 raw-point validation frames under:
- Camera coverage conditions: ``clean``, ``only_front``, ``none``
- Appearance degradations: ``blur`` (31x31 sigma=8 central half), ``motion_blur`` (15px horiz),
  ``dark`` (exact normalized-space alpha=0.2)
Supports both single-pass (``--tta 1``) and official 10-TTA (``--tta 10``) with full per-class,
distance/boundary/frustum strata, scene confusion matrices, and frequency-filter diagnostics.
"""
from __future__ import annotations

import argparse
import importlib
import json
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

from ditr_hook import (  # noqa: E402
    DITR_FREQ_MODES,
    apply_ditr_image_degradation,
    install_ditr_frequency_guidance,
)
from ditr_train import _arm_spec, _protocol_for_mode, freeze_vision_compat  # noqa: E402
import record  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "ditr_depth_barrier_freq_50ep.json"
EVAL_CONDITIONS = ("clean", "only_front", "none", "blur", "motion_blur", "dark")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=DITR_FREQ_MODES)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--condition", required=True, choices=EVAL_CONDITIONS)
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1)
    parser.add_argument("--weight", required=True, help="Trained model/model_best.pth")
    parser.add_argument("--out", required=True, help="Output root (<out>/<condition>/summary.json)")
    parser.add_argument("--upsample-2x", action="store_true")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args(argv)


def _degrade_frame_fragments(frame: dict, condition: str) -> dict:
    if condition not in ("blur", "motion_blur", "dark"):
        return frame
    out = dict(frame)
    frags = []
    for frag in frame["fragment_list"]:
        f_copy = dict(frag)
        if "image" in f_copy:
            f_copy["image"] = apply_ditr_image_degradation(f_copy["image"], condition)
        frags.append(f_copy)
    out["fragment_list"] = frags
    return out


def main(argv=None):
    args = parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    raw_protocol = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    arm_spec = _arm_spec(raw_protocol, args.mode, args.upsample_2x)
    protocol = _protocol_for_mode(raw_protocol, args.mode, arm_spec["upsample_2x"])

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
    freq_mod = install_ditr_frequency_guidance(
        model, image_api,
        mode=arm_spec["mode"], bottleneck=arm_spec["bottleneck"], upsample_2x=arm_spec["upsample_2x"],
    )
    stripped = {k.removeprefix("module."): v for k, v in state["state_dict"].items()}
    model.load_state_dict(stripped, strict=True)
    model.to(device).eval()

    pipelines = record.tta_pipelines(protocol, args.tta)
    cfg.data.test.test_cfg.aug_transform = pipelines
    cam_cond = args.condition if args.condition in ("clean", "only_front", "none") else "clean"
    dataset = pipeline.condition_dataset(build_dataset(cfg.data.test), cam_cond)
    frames = len(dataset)
    if frames != record.VALIDATION_FRAMES and not args.allow_subset:
        raise SystemExit(f"评测帧数 {frames} != {record.VALIDATION_FRAMES}（子集请加 --allow-subset）")

    names = [dataset.get_data_name(i) for i in range(frames)]
    scene_mapping = record.frame_scene_map(paths, names)
    scene_tokens, scene_rows = record.scene_layout(scene_mapping, names)
    scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
    matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    strata_matrices = {}
    frame_seconds = []
    diag_sums, diag_cnts = {}, {}

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for idx in range(frames):
            t0 = time.perf_counter()
            frame = _degrade_frame_fragments(dataset[idx], args.condition)
            probs, labels, _, _, _, _ = record.frame_probabilities(model, frame, device, with_loss=False)
            coords, frustum, _ = dataset.get_data.original
            masks = base_eval.strata_masks(coords, frustum, labels)
            pred = probs.argmax(-1).cpu().numpy()
            conf = record.matrix_from(pred, labels)
            matrix += conf
            scene_matrix[scene_rows[idx]] += conf.reshape(-1)
            base_eval.accumulate_strata(strata_matrices, masks, pred, labels)
            for dk, dv in freq_mod.last_diagnostics.items():
                if dv is not None:
                    diag_sums[dk] = diag_sums.get(dk, 0.0) + float(dv)
                    diag_cnts[dk] = diag_cnts.get(dk, 0) + 1
            frame_seconds.append(time.perf_counter() - t0)

    seconds = np.asarray(frame_seconds, dtype=np.float64)
    metrics = record.scores(matrix)
    summary = {
        "schema": "ditr_img_freq_eval_v2",
        "experiment_id": "IMG-FREQ-02-03",
        "mode": arm_spec["mode"], "upsample_2x": arm_spec["upsample_2x"],
        "condition": args.condition, "weight": str(weight), "frames": frames,
        "test_aug_count": len(pipelines), "tta": args.tta, "run_id": saved_run,
        "overall": metrics, "per_class": metrics["per_class"],
        "strata": {k: record.scores(v) for k, v in sorted(strata_matrices.items())},
        "freq_diagnostics": {k: diag_sums[k] / diag_cnts[k] for k in diag_sums},
        "scenes": len(scene_tokens),
        "scene_confusion": {tok: scene_matrix[r].tolist() for r, tok in enumerate(scene_tokens)},
        "timing": {"total_seconds": float(seconds.sum()), "median_ms": float(1000 * np.median(seconds))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "frozen": frozen, "protocol": protocol, "config_audit": audit, "provenance": provenance,
    }
    record.write_json(output / "summary.json", summary)
    print(f"[IMG-FREQ {args.mode}/{args.condition}/tta{len(pipelines)}] mIoU={metrics['miou_pct']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
