"""PT-GEOM-01 / 02 / 03: Real _ptv3_base-Wired Evaluation Entrypoint (1-pass & 10-TTA raw points).

Supports BOTH ``--arch ptv3_geom`` and ``--arch geolitept`` with exact ``_ptv3_base/evaluate.py``
semantics: 6,019 validation frames, batch size 1, ``fragment_list`` accumulation, ``origin_segment``/
``inverse`` raw-point restoration, distance/boundary strata, scene confusion, ``--compare-to``,
and mechanism diagnostics export.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PTV3_BASE = HERE.parent / "_ptv3_base"
for _p in (str(PTV3_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import blocks as geom_blocks  # noqa: E402
import paths as pathmod  # noqa: E402
import record  # noqa: E402
from train import (  # noqa: E402
    DEFAULT_CONFIG,
    GEOLITE_MODES,
    PTV3_MODES,
    build_geolite_model,
    load_base_evaluate,
    resolve_arm_settings,
    treatment_name,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=("ptv3_geom", "geolitept"))
    parser.add_argument("--mode", required=True,
                        help=f"ptv3_geom: {PTV3_MODES}; geolitept: {GEOLITE_MODES}")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--weight", required=True, help="Trained model/model_best.pth")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--backend", choices=("spconv", "torch"), default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare-to", default=None)
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    base_eval = load_base_evaluate()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    settings = resolve_arm_settings(protocol_json, args.arch, args.mode, backend_override=args.backend)
    treat = treatment_name(args.arch, args.mode)

    paths = pathmod.load(args.paths)
    output = pathmod.absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    weight = pathmod.absolute_path(args.weight)
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}")
    compare_to = pathmod.absolute_path(args.compare_to) if args.compare_to else None

    state = torch.load(weight, map_location="cpu", weights_only=False)
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded != treat:
        raise SystemExit(f"权重 treatment={recorded} 与当前 {treat} 不一致")

    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    import setup

    cfg = setup.build_eval_config(paths, values, output)
    _, tta_info = base_eval.apply_test_augments(cfg.data.test.test_cfg, args.tta)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    cfg.dump(str(output / "eval_config.py"))

    dataset = build_dataset(cfg.data.test)
    frames = len(dataset)
    if frames != values["validation_frames"] and not args.allow_subset:
        raise SystemExit(f"测试帧数 {frames} != {values['validation_frames']}")
    scenes, scene_source = record.scene_ids(dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))

    if settings["arch"] == "ptv3_geom":
        import pointcept.models.point_transformer_v3.point_transformer_v3m1_base as api

        model = build_model(cfg.model)
        geom_blocks.install_ptv3_geom_backbone(
            model, api,
            mode=settings["mode"], backend=settings["conv_backend"],
            base_grid=settings["base_grid"], bc_hidden=settings["bc_hidden"],
            region_kv_dim=settings["region_kv_dim"], region_heads=settings["region_heads"],
            region_stride=settings["region_stride"],
        )
    else:
        model = build_geolite_model(settings)

    model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    identity_index = base_eval.identity_group_index(cfg.data.test.test_cfg)
    geometry_group = identity_index if identity_index is not None else (0 if args.tta == 10 else None)

    matrix = record.new_matrix()
    strata, scene_matrices, scene_frames = {}, {}, {}
    frame_times = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for idx in range(frames):
            t0 = time.perf_counter()
            frame = dataset[idx]
            probs, labels, _, _ = base_eval.frame_probabilities(model, frame, device)
            pred = probs.argmax(-1).cpu().numpy()
            fmat = record.new_matrix()
            record.accumulate(fmat, pred, labels)
            matrix += fmat
            base_eval.accumulate_strata(
                strata,
                base_eval.strata_masks(base_eval.original_coords(frame, geometry_group), labels),
                pred, labels,
            )
            if scenes is not None:
                sc = scenes[idx]
                smat = scene_matrices.setdefault(sc, record.new_matrix())
                smat += fmat
                scene_frames[sc] = scene_frames.get(sc, 0) + 1
            frame_times.append(time.perf_counter() - t0)

    total_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    diag_snap = (
        dict(model.last_diagnostics) if settings["arch"] == "geolitept"
        else geom_blocks.collect_geom_diagnostics(model)
    )
    report = {
        "schema": "pt_geom_eval_v2", "status": "completed", "treatment": treat,
        "settings": settings, "weight": str(weight), "weight_epoch": state.get("epoch"),
        "frames": frames, "subset": frames != values["validation_frames"],
        "test_aug_count": tta_info["test_aug_count"], "tta": tta_info,
        **record.scores(matrix),
        "strata": {k: record.scores(v) for k, v in sorted(strata.items())},
        "geom_diagnostics": diag_snap,
        "scene": {
            "scenes": len(scene_matrices), "source": scene_source,
            "frame_count": {k: int(scene_frames[k]) for k in sorted(scene_matrices)},
            "confusion": {k: scene_matrices[k].tolist() for k in sorted(scene_matrices)},
        } if scenes is not None else {"scenes": 0, "source": scene_source},
        "timing": {"total_seconds": total_seconds, "mean_ms": float(1000 * np.mean(frame_times))},
        "peak_gpu_mb": record.peak_mb(peak), "torch": torch.__version__,
    }
    if compare_to:
        if args.tta != 10:
            raise SystemExit("--compare-to 只用于十组 TTA 与单次评测对比")
        base_rep = json.loads(compare_to.read_text(encoding="utf-8"))
        report["comparison"] = {
            "baseline_summary": str(compare_to),
            "delta_miou_pt": report["miou_pct"] - base_rep["miou_pct"],
        }
    record.write_json(output / "summary.json", report)
    print(f"[{treat}/tta{args.tta}] frames={frames} mIoU={report['miou_pct']:.2f} "
          f"mAcc={report['macc_pct']:.2f} OA={report['oa_pct']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
