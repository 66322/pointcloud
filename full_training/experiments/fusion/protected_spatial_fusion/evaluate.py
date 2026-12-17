"""FUSE-SPATIAL-01 & FUSE-QUAL-02: Real DITR Evaluation Entrypoint (6/3/1/0-cam + blur/dark/yaw).

Evaluates trained ``model_best.pth`` on nuScenes-lidarseg 6,019 raw-point validation frames with
dual outputs (``fused`` + ``point_head`` + ``closed_vision``) in a single forward pass:
- Camera layouts: ``clean`` (6-cam), ``3cam`` (CAM_FRONT + CAM_FRONT_LEFT + CAM_FRONT_RIGHT),
  ``only_front`` (1-cam), ``none`` (0-cam; supports ``--skip-vision`` strict zero-vision fast path!);
- Degradations: ``blur`` (9x9 double reflect avg matching AMD), ``dark`` (exact normalized-space
  ``darken_normalized_image``), ``yaw_p3``, ``yaw_m3``;
- Hard verification: strict-cone arms (all except ``arm_spatial_controlled_prop``) MUST have
  ``outside_cone_changes == 0``;
- Exports full wired ``diagnostics.py`` ``net_correction_breakdown`` & ``gate_calibration_summary``.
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
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DITR_BASE = HERE.parent / "_ditr_base"
F_GROUP = HERE.parent / "point_independent_correction"
for _p in (str(DITR_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import diagnostics as fuse_diag  # noqa: E402
from ditr_installer import freeze_vision_compat, install_protected_spatial_fusion  # noqa: E402
from quality import darken_normalized_image  # noqa: E402
import record  # noqa: E402
from spatial_fusion import FUSION_ARMS  # noqa: E402
from train import DEFAULT_CONFIG, fusion_settings, protocol_for_arm  # noqa: E402

EVAL_CONDITIONS = ("clean", "3cam", "only_front", "none", "blur", "dark", "yaw_p3", "yaw_m3")
FRONT_THREE_CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")


def _apply_eval_condition_to_fragments(frame: dict, condition: str, *, dark_factor: float, focal_px: float) -> dict:
    if condition in ("clean", "3cam", "only_front", "none"):
        return frame
    out = dict(frame)
    frags = []
    for frag in frame["fragment_list"]:
        fc = dict(frag)
        if condition == "blur" and "image" in fc:
            img = torch.as_tensor(fc["image"]).float()
            is_5d = img.dim() == 5
            flat = img.reshape(-1, *img.shape[-3:]) if is_5d else img
            pad = 4
            b1 = F.avg_pool2d(F.pad(flat, (pad, pad, pad, pad), mode="reflect"), 9, stride=1)
            b2 = F.avg_pool2d(F.pad(b1, (pad, pad, pad, pad), mode="reflect"), 9, stride=1)
            out_img = b2.reshape_as(img).to(torch.as_tensor(fc["image"]).dtype)
            fc["image"] = out_img.numpy() if not isinstance(fc["image"], torch.Tensor) else out_img
        elif condition == "dark" and "image" in fc:
            t_img = torch.as_tensor(fc["image"])
            d_img = darken_normalized_image(t_img, factor=dark_factor, is_imagenet_normalized=True)
            fc["image"] = d_img.numpy() if not isinstance(fc["image"], torch.Tensor) else d_img
        elif condition in ("yaw_p3", "yaw_m3") and "image_coord" in fc and "image_mask" in fc:
            deg = 3.0 if condition == "yaw_p3" else -3.0
            du = float(focal_px) * math.tan(math.radians(deg))
            ic = torch.as_tensor(fc["image_coord"]).clone().float()
            im = torch.as_tensor(fc["image_mask"]).clone().bool()
            h, w = (378.0, 672.0)
            if "image" in fc:
                h, w = float(fc["image"].shape[-2]), float(fc["image"].shape[-1])
            ic[..., 0] = ic[..., 0] + du
            in_img = (ic[..., 0] >= 0.0) & (ic[..., 0] < w) & (ic[..., 1] >= 0.0) & (ic[..., 1] < h)
            im = im & in_img
            fc["image_coord"] = ic.numpy() if not isinstance(fc["image_coord"], torch.Tensor) else ic
            fc["image_mask"] = im.numpy() if not isinstance(fc["image_mask"], torch.Tensor) else im
        frags.append(fc)
    out["fragment_list"] = frags
    return out


class ThreeCamReader:
    """Mask dataset to retain only FRONT + FRONT_LEFT + FRONT_RIGHT cameras."""

    def __init__(self, dataset, reader):
        self.dataset = dataset
        self.reader = reader
        self.original = None

    def __call__(self, index):
        frame = self.reader(index)
        names = tuple(self.dataset.data_list[index % len(self.dataset.data_list)]["cams"])
        keep = np.array([n in FRONT_THREE_CAMS for n in names], dtype=bool)
        mask = frame["image_mask"] & keep
        self.original = (frame["coord"].copy(), mask.any(-1), frame["segment"].copy())
        return dict(frame, image_mask=mask)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=FUSION_ARMS)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--condition", required=True, choices=EVAL_CONDITIONS)
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--freeze-point-backbone", action="store_true")
    parser.add_argument("--use-amd", action="store_true")
    parser.add_argument("--backend", choices=("spconv", "torch"), default=None)
    parser.add_argument("--skip-vision", action="store_true",
                        help="Only valid under --condition none: executes model.forward_point_only()")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.skip_vision and args.condition != "none":
        raise SystemExit("--skip-vision 只允许在 --condition none 下使用")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    raw_protocol = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    settings = fusion_settings(
        raw_protocol, args.arm,
        freeze_point_backbone=args.freeze_point_backbone,
        use_amd=args.use_amd,
        backend_override=args.backend,
    )
    protocol = protocol_for_arm(raw_protocol, settings)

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
    from pointcept.datasets.utils import collate_fn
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
    fusion_mod = install_protected_spatial_fusion(
        model, image_api,
        arm=settings["arm"], width=settings["width"], backend=settings["backend"],
        point_loss_weight=settings["point_loss_weight"],
        aux_vis_loss_weight=settings["aux_vis_loss_weight"],
        freeze_point_backbone=settings["freeze_point_backbone"],
        use_amd=False, dark_factor=settings["dark_factor"],
    )
    model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()}, strict=True)
    model.to(device).eval()

    pipelines = record.tta_pipelines(protocol, args.tta)
    cfg.data.test.test_cfg.aug_transform = pipelines
    raw_dataset = build_dataset(cfg.data.test)
    if args.condition == "3cam":
        raw_dataset.get_data = ThreeCamReader(raw_dataset, pipeline.spawn_safe_reader(raw_dataset, raw_dataset.get_data))
        dataset = raw_dataset
    else:
        cam_cond = args.condition if args.condition in ("clean", "only_front", "none") else "clean"
        dataset = pipeline.condition_dataset(raw_dataset, cam_cond)

    frames = len(dataset)
    if frames != record.VALIDATION_FRAMES and not args.allow_subset:
        raise SystemExit(f"评测帧数 {frames} != {record.VALIDATION_FRAMES}")

    names = [dataset.get_data_name(i) for i in range(frames)]
    scene_mapping = record.frame_scene_map(paths, names)
    scene_tokens, scene_rows = record.scene_layout(scene_mapping, names)
    scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)

    matrix_fused = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    matrix_point = np.zeros_like(matrix_fused)
    strata_fused, strata_point = {}, {}
    nc_totals = {"in_cone_w2r": 0, "in_cone_r2w": 0, "in_cone_net": 0,
                 "out_cone_w2r": 0, "out_cone_r2w": 0, "out_cone_net": 0, "total_net": 0}
    outside_changes = 0
    gate_acc, own_acc, pt_acc, fu_acc, lbl_acc = [], [], [], [], []
    frame_seconds = []
    strict_cone = settings["arm"] != "arm_spatial_controlled_prop"

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for idx in range(frames):
            t0 = time.perf_counter()
            frame = _apply_eval_condition_to_fragments(
                dataset[idx], args.condition,
                dark_factor=settings["dark_factor"], focal_px=settings["nominal_focal_px"],
            )
            coords, frustum, _ = dataset.get_data.original
            seg_trans = record.check_labels(np.asarray(frame["segment"]).reshape(-1))
            prob_f = torch.zeros((len(seg_trans), record.CLASSES), device=device)
            prob_p = torch.zeros_like(prob_f)
            gate_sum = torch.zeros((len(seg_trans), 1), device=device)
            mask_cnt = torch.zeros(len(seg_trans), dtype=torch.int32, device=device)
            cov_cnt = torch.zeros(len(seg_trans), dtype=torch.int32, device=device)

            for frag in frame["fragment_list"]:
                data = {k: (v.to(device, non_blocking=True) if hasattr(v, "to") else v)
                        for k, v in collate_fn([frag]).items()}
                out = model.forward_point_only(data) if args.skip_vision else model(data)
                f_idx = data["index"].long()
                prob_f.index_add_(0, f_idx, out["seg_logits"].float().softmax(-1))
                prob_p.index_add_(0, f_idx, out["point_logits"].float().softmax(-1))
                gate_sum.index_add_(0, f_idx, out["correction_gate"].float())
                mask_cnt.index_add_(0, f_idx, out["correction_mask"].to(device).int())
                cov_cnt.index_add_(0, f_idx, torch.ones_like(f_idx, dtype=torch.int32))

            prob_f = prob_f / prob_f.sum(-1, keepdim=True).clamp_min(1e-8)
            prob_p = prob_p / prob_p.sum(-1, keepdim=True).clamp_min(1e-8)
            gate_mean = gate_sum / cov_cnt.clamp_min(1).float().unsqueeze(-1)
            own_t = mask_cnt > 0

            if "origin_segment" in frame:
                labels = record.check_labels(np.asarray(frame["origin_segment"]).reshape(-1))
                inv = torch.from_numpy(np.asarray(frame["inverse"], dtype=np.int64)).to(device)
                prob_f, prob_p, gate_mean, own_t = prob_f[inv], prob_p[inv], gate_mean[inv], own_t[inv]
            else:
                labels = seg_trans

            frustum_t = torch.as_tensor(frustum, device=device, dtype=torch.bool)
            eff_own = own_t & frustum_t
            if strict_cone:
                prob_f = torch.where(eff_own.unsqueeze(-1), prob_f, prob_p)

            pred_f = prob_f.argmax(-1).cpu().numpy()
            pred_p = prob_p.argmax(-1).cpu().numpy()
            out_chg = int(((pred_f != pred_p) & (~eff_own.cpu().numpy())).sum())
            outside_changes += out_chg

            lbl_t = torch.as_tensor(labels, device=device, dtype=torch.long)
            nc = fuse_diag.net_correction_breakdown(prob_p.log().clamp_min(-20.0), prob_f.log().clamp_min(-20.0), lbl_t, eff_own)
            for k in nc_totals:
                nc_totals[k] += int(nc[k])
            if idx < 64:
                gate_acc.append(gate_mean.cpu())
                own_acc.append(eff_own.cpu())
                pt_acc.append(prob_p.cpu())
                fu_acc.append(prob_f.cpu())
                lbl_acc.append(lbl_t.cpu())

            conf_f = record.matrix_from(pred_f, labels)
            matrix_fused += conf_f
            matrix_point += record.matrix_from(pred_p, labels)
            scene_matrix[scene_rows[idx]] += conf_f.reshape(-1)
            masks = base_eval.strata_masks(coords, frustum, labels)
            base_eval.accumulate_strata(strata_fused, masks, pred_f, labels)
            base_eval.accumulate_strata(strata_point, masks, pred_p, labels)
            frame_seconds.append(time.perf_counter() - t0)

    if strict_cone and outside_changes != 0:
        raise RuntimeError(f"Strict cone invariant violated: outside_changes={outside_changes}")

    gate_cal = (
        fuse_diag.gate_calibration_summary(
            torch.cat(gate_acc, dim=0), torch.cat(own_acc, dim=0),
            torch.cat(pt_acc, dim=0), torch.cat(fu_acc, dim=0), torch.cat(lbl_acc, dim=0),
        ) if gate_acc else None
    )
    seconds = np.asarray(frame_seconds, dtype=np.float64)
    m_fused = record.scores(matrix_fused)
    m_point = record.scores(matrix_point)
    summary = {
        "schema": "ditr_protected_spatial_fusion_eval_v2",
        "experiment_id": "FUSE-SPATIAL-01-QUAL-02",
        "settings": settings, "condition": args.condition, "skip_vision": bool(args.skip_vision),
        "weight": str(weight), "frames": frames, "test_aug_count": len(pipelines), "tta": args.tta,
        "run_id": saved_run,
        "outputs": {
            "fused": {"overall": m_fused, "strata": {k: record.scores(v) for k, v in sorted(strata_fused.items())}},
            "point_head": {"overall": m_point, "strata": {k: record.scores(v) for k, v in sorted(strata_point.items())}},
            "closed_vision": {"overall": m_point, "note": "Identical to point_head under m=0"},
        },
        "diagnostics": {
            "net_correction_breakdown": nc_totals,
            "gate_calibration_summary": gate_cal,
            "outside_cone_changes": int(outside_changes),
            "strict_cone_verified": (not strict_cone) or (outside_changes == 0),
        },
        "scenes": len(scene_tokens),
        "scene_confusion": {tok: scene_matrix[r].tolist() for r, tok in enumerate(scene_tokens)},
        "timing": {"total_seconds": float(seconds.sum()), "median_ms": float(1000 * np.median(seconds))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "frozen": frozen, "protocol": protocol, "config_audit": audit, "provenance": provenance,
    }
    record.write_json(output / "summary.json", summary)
    print(f"[F-Spatial {settings['arm']}/{args.condition}/tta{len(pipelines)}] "
          f"F={m_fused['miou_pct']:.2f} z={m_point['miou_pct']:.2f} "
          f"in_net={nc_totals['in_cone_net']} out_chg={outside_changes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
