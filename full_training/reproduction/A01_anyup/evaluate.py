"""Compare five DITR image feature variants on the same original LiDAR points."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
FULL = HERE.parents[1]
LARGE = FULL / "experiments/image/large_image_inference"
sys.path.insert(0, str(LARGE))
import evaluate as large

from pointcloud_lab.common import sha256 as sha256_file
from pointcloud_lab.diagnostics_suite import compute_strata_masks
from pointcloud_lab.image_branch import load_anyup
from pointcloud_lab.model_init import checkpoint_only_dino_init
from pointcloud_lab.proposal_data import camera_geometry
from prepare import ANYUP_PIN, ANYUP_WEIGHT_SHA


BASE = large.experiment_paths.BASELINE_HW
TARGET = large.experiment_paths.TARGET_HW
SCHEMES = {"native": "a_baseline", "bilinear": "a_baseline", "anyup": "a_baseline",
           "highres": "c_direct", "uprgb": "b_upsampled"}
CONDITIONS = ("clean", "yaw_m3", "yaw_p3", "blur", "only_front")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Reader(large.LargeImageReader):
    def __call__(self, index):
        data = super().__call__(index)
        if self.condition == "only_front":
            keep = np.asarray([name == "CAM_FRONT" for name in self.last["cams"]])
            mask = data["image_mask"] & keep[None, :]
            data["image_mask"] = data["lab_geometry"]["image_mask"] = mask
            self.last["projected_mask"] = mask
        return data


def feature_extractor(original, scheme, upsampler, blur, timeline):
    def extract(encoder, data):
        if blur is not None:
            image = data["image"]
            data = {**data, "image": blur(image.flatten(0, 1)).reshape_as(image)}
        encoded = timeline.open("image_encode")
        maps, aux, patch = original(encoder, data)
        timeline.close(encoded)
        if scheme in ("bilinear", "anyup"):
            b, v, c, h, w = maps.shape
            if (h, w) != large.experiment_paths.BASELINE_GRID or patch != 14:
                raise ValueError(f"Unexpected DINOv2 grid/patch: {maps.shape}, {patch}")
            grid = large.experiment_paths.TARGET_GRID
            feature_maps = maps.flatten(0, 1)
            event = timeline.open("upsample")
            if scheme == "bilinear":
                result = F.interpolate(feature_maps, size=grid, mode="bilinear", align_corners=False)
            else:
                guides = data["image"].flatten(0, 1)
                with torch.autocast(device_type="cuda", enabled=False):
                    result = torch.cat([upsampler(image.float(), features.float(), output_size=grid, q_chunk_size=1024)
                                        for image, features in zip(guides.split(1), feature_maps.split(1))])
            timeline.close(event)
            maps = result.to(maps.dtype).reshape(b, v, c, *grid)
        return maps, aux, patch
    return extract


def summarize(matrix):
    result = large.scores(matrix)
    if not matrix.sum():
        result.update(miou_pct=None, macc_pct=None, oa_pct=None)
    tp = matrix.diagonal()
    predicted = matrix.sum(0)
    precision = np.divide(100.0 * tp, predicted, out=np.zeros(tp.shape), where=predicted > 0)
    result["class_precision_pct"] = {name: float(p) if den else None
                                     for name, p, den in zip(large.CLASS_NAMES, precision, predicted)}
    return result


def evaluate(args, output, weight):
    import timm
    from pointcept.datasets import build_dataset
    from pointcept.datasets.utils import collate_fn
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    api = import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    original = api.get_image_feat
    original_assign = api.assign_image_feat
    paths = large.experiment_paths.load_paths(args.paths)
    protocol = read_json(LARGE / "configs/large_image_inference.json")
    device = torch.device("cuda")
    large.register_transforms()
    resources = read_json(args.paths)
    root = args.paths.parent
    for key in ("anyup_repo", "anyup_paper_weight"):
        resources[key] = str((root / resources[key]).resolve()) if not Path(resources[key]).is_absolute() else resources[key]
    anyup_sha = sha256_file(resources["anyup_paper_weight"])
    if resources["anyup_commit"] != ANYUP_PIN or anyup_sha != ANYUP_WEIGHT_SHA:
        raise ValueError("AnyUp requires the pinned author checkout and released paper weights")
    upsampler = load_anyup(resources).to(device)
    blur = None
    if args.condition == "blur":
        sys.path.insert(0, str(FULL / "experiments/image"))
        from rgb_quality_consistency.model import central_gaussian_blur
        blur = central_gaussian_blur

    datasets, readers = {}, {}
    for scheme, resize in SCHEMES.items():
        folder = output / scheme
        folder.mkdir(exist_ok=True)
        cfg = large.build_config(paths, protocol, folder, weight)
        large.configure_image_input(cfg, resize, large.experiment_paths.input_hw(resize), BASE)
        large.configure_image_keys(cfg.data.test)
        cfg = default_setup(cfg)
        cfg.dump(str(folder / "eval_config.py"))
        dataset = datasets[scheme] = build_dataset(cfg.data.test)
        readers[scheme] = Reader(dataset, BASE if scheme == "native" else TARGET, args.condition)
        dataset.get_data = readers[scheme]
    names = [tuple(item.get("token", item.get("lidar_path")) for item in dataset.data_list) for dataset in datasets.values()]
    if any(name != names[0] for name in names[1:]):
        raise ValueError("The five evaluation datasets do not have the same frame order")
    full_frames = len(datasets["native"])
    if full_frames != protocol["validation_frames"] or (args.limit is not None and not 1 <= args.limit <= full_frames):
        raise ValueError(f"Unexpected nuScenes validation length or limit: {full_frames}, {args.limit}")
    frames = args.limit or full_frames
    set_seed(protocol["seed"])
    with checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    state = torch.load(weight, map_location="cpu", weights_only=False)
    lab = state.get("lab") or {}
    if lab.get("method") != "control" or (lab.get("protocol") or {}).get("id") != protocol["reuse_weights"]["protocol_id"]:
        raise ValueError("A01 uses the same registered EXP-L2 control checkpoint as the large-image comparison")
    model.load_state_dict({name.removeprefix("module."): value for name, value in state["state_dict"].items()}, strict=True)
    model.to(device).eval()
    model.backbone.img_enc.requires_grad_(False)
    model.backbone.img_enc.eval()
    torch.cuda.reset_peak_memory_stats()
    timelines = {scheme: large.Timeline(torch, device) for scheme in SCHEMES}
    wrappers = {scheme: feature_extractor(original, scheme, upsampler, blur, timelines[scheme]) for scheme in SCHEMES}
    matrices = {scheme: defaultdict(lambda: np.zeros((16, 16), dtype=np.int64)) for scheme in SCHEMES}
    coverage = {scheme: Counter() for scheme in SCHEMES}
    patches = {scheme: Counter() for scheme in SCHEMES}
    transitions = defaultdict(Counter)

    def assign(*args, **kwargs):
        event = timeline.open("correspondence")
        value = original_assign(*args, **kwargs)
        timeline.close(event)
        return value

    api.assign_image_feat = assign
    try:
        for index in range(frames):
            predictions, masks = {}, {}
            labels = xyz = None
            for scheme, dataset in datasets.items():
                timeline = timelines[scheme]
                timeline.active = index >= args.warmup
                start = time.perf_counter()
                frame = dataset[index]
                timeline.add_wall("read", time.perf_counter() - start)
                api.get_image_feat = wrappers[scheme]
                prob, target, mask = large.frame_probabilities(model, frame, device, collate_fn, timeline)
                last = readers[scheme].last
                if not np.array_equal(target, large.check_labels(last["label"])):
                    raise ValueError(f"Original LiDAR label order changed in {scheme} at frame {index}")
                if labels is None:
                    labels, xyz = target, last["xyz"]
                elif not (np.array_equal(labels, target) and np.array_equal(xyz, last["xyz"])):
                    raise ValueError(f"Original LiDAR points differ between schemes at frame {index}")
                predictions[scheme], masks[scheme] = prob.argmax(-1), mask.any(1)
                valid = (target >= 0) & (target < 16)
                projected = last["projected_mask"] & valid[:, None]
                coverage[scheme].update(labelled=int(valid.sum()), projected=int(projected.any(1).sum()),
                                        model_input=int((valid & masks[scheme]).sum()))
                coverage[scheme].update(dict(zip(last["cams"], map(int, projected.sum(0)))))
                hw = BASE if scheme == "native" else TARGET
                geometry_condition = args.condition if args.condition != "only_front" else "clean"
                patches[scheme].update(large.preprocess.mixed_patch_stats(
                    xyz, last["cams"], labels, last["native_hw"], hw=hw, condition=geometry_condition,
                    camera_names=("CAM_FRONT",) if args.condition == "only_front" else None))
                timeline.add_wall("end_to_end", time.perf_counter() - start)
            common = np.logical_and.reduce(tuple(masks.values()))
            reference = readers["native"].last
            projection = camera_geometry(xyz, large.preprocess.scale_intrinsics(reference["cams"], reference["native_hw"], BASE), BASE, "clean")
            visible = projection["image_mask"]
            front = visible[:, tuple(reference["cams"]).index("CAM_FRONT")]
            strata = {"all": np.ones(len(labels), dtype=bool), "inside_front": front,
                      "other_visible": visible.any(1) & ~front, "six_camera_blind": ~visible.any(1),
                      **large.distance_masks(xyz)}
            strata.update({name: labels == large.CLASS_NAMES.index(name)
                           for name in large.experiment_paths.DETAIL_CLASSES})
            strata.update({key: mask for key, mask in compute_strata_masks(
                xyz, visible, depth=projection["lab_depth"], label=np.where(labels < 16, labels, -1)).items()
                if key.startswith("density_") or key in ("boundary", "interior", "depth_jump")})
            valid = (labels >= 0) & (labels < 16)
            before, after = predictions["bilinear"], predictions["anyup"]
            for name, mask in strata.items():
                both = mask & common & valid
                for scheme, prediction in predictions.items():
                    matrices[scheme][name] += large.confusion(prediction[mask], labels[mask])
                    matrices[scheme]["common/" + name] += large.confusion(prediction[both], labels[both])
                transitions[name].update(fixed=int((both & (before != labels) & (after == labels)).sum()),
                                         broken=int((both & (before == labels) & (after != labels)).sum()),
                                         wrong_to_other_wrong=int((both & (before != labels) & (after != labels) & (before != after)).sum()))
            if (index + 1) % 100 == 0 or index + 1 == frames:
                print(f"{args.condition}: {index+1}/{frames}", flush=True)
    finally:
        api.get_image_feat = original
        api.assign_image_feat = original_assign

    timed = max(frames - args.warmup, 0)
    write_json(output / "summary.json", {
        "experiment": "A01", "condition": args.condition, "frames": frames, "subset": frames != full_frames,
        "seed": protocol["seed"], "weight": str(weight), "weight_sha256": sha256_file(weight),
        "anyup_commit": resources["anyup_commit"], "anyup_weight_sha256": anyup_sha,
        "target_grid": large.experiment_paths.TARGET_GRID, "transitions_anyup_vs_bilinear_common":
        {name: {**v, "net_fixed": v["fixed"] - v["broken"]} for name, v in transitions.items()},
        "scores": {scheme: {name: {**summarize(matrix), "confusion": matrix.tolist()} for name, matrix in strata.items()}
                   for scheme, strata in matrices.items()},
        "coverage_counts": coverage, "patch_counts": patches, "timed_frames": timed,
        "parameter_counts": {"ditr": sum(p.numel() for p in model.parameters()),
                             "anyup": sum(p.numel() for p in upsampler.parameters()), "trained_here": 0},
        "peak_allocated_bytes_combined": torch.cuda.max_memory_allocated(),
        "timing": {scheme: {"gpu_seconds": timeline.gpu_totals(), "wall_seconds": dict(timeline.walls)}
                   for scheme, timeline in timelines.items()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--weight", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="clean")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--limit", type=int, help="Record a smoke-only subset, with full data required in the config")
    args = parser.parse_args()
    args.paths = args.paths.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = large.experiment_paths.load_paths(args.paths)
    weight = args.weight.resolve() if args.weight else Path(paths["weight"])
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if paths["hf_cache"]:
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])
    try:
        evaluate(args, output, weight)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error)})
        raise
    write_json(output / "status.json", {"status": "completed", "subset": args.limit is not None})


if __name__ == "__main__":
    main()
