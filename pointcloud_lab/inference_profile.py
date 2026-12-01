"""EXP-EFF-1 deployment benchmark on matched nuScenes frames."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import MethodType

from .common import fresh_dir, read_json, timestamp, write_json


MODES = ("fusion_full", "fusion_mask", "fusion_skip_encoder", "fusion_no_rgb", "ptv3", "distilled")
PROJECTED_MODE = "fusion_projected_views"
SKIP_FUSION_MODE = "fusion_skip_projection"
POINT_RUNS = {"ptv3": "b9_lidar_only", "distilled": "het_lidar_distill"}
NO_RGB = {"fusion_no_rgb", *POINT_RUNS}


def deploy_path(model, api, mode):
    """Keep the registered zero-observation fusion feature and decoder projections."""
    from .training_models import run_point_backbone

    if mode == SKIP_FUSION_MODE:
        from .diagnostics_suite import install_stagewise_injection

        install_stagewise_injection(model, api, (False,) * 4)
    if mode == PROJECTED_MODE:
        extract = api.get_image_feat

        def projected_only(encoder, data):
            import torch

            image = data["image"]
            if image.shape[0] != 1:
                raise ValueError("Projected-camera profiling is a batch-1 intervention")
            enabled = data["image_mask"].any(0).nonzero().flatten()
            patch = encoder.patch_size
            views = image.shape[1]
            if not len(enabled):
                h, w = image.shape[-2:]
                return (image.new_zeros(1, views, encoder.output_channels, h // patch, w // patch),
                        image.new_zeros(1, views, encoder.output_channels), patch)
            maps, prefix, patch = extract(encoder, dict(data, image=image.index_select(1, enabled)))
            expanded = maps.new_zeros(1, views, *maps.shape[2:]).index_copy_(1, enabled, maps)
            class_tokens = prefix.new_zeros(1, views, *prefix.shape[2:]).index_copy_(1, enabled, prefix)
            return expanded, class_tokens, patch

        api.get_image_feat = projected_only
    if mode == "fusion_mask":
        assign = api.assign_image_feat

        def masked(data, maps, patch, missing=None):
            return assign(dict(data, image_mask=data["image_mask"] & False), maps, patch, missing)

        api.assign_image_feat = masked
    if mode in {"fusion_skip_encoder", "fusion_no_rgb"}:
        def no_visual(self, data):
            point_data = dict(data)
            missing = self.missing_feature_embedding
            count = len(data["coord"])
            point_data["image_feat"] = (missing.expand(count, -1).clone() if missing is not None
                                        else data["feat"].new_zeros(count, self.img_enc.output_channels))
            return run_point_backbone(self, api.Point, point_data)

        model.backbone.forward = MethodType(no_visual, model.backbone)


class DeploymentDataset:
    """One representative per voxel, restoring predictions to original point order."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.voxel = dataset.test_voxelize
        if self.voxel is not None and (self.voxel.__class__.__name__ != "GridSample"
                                       or self.voxel.return_displacement):
            raise ValueError("Deployment sampling expects the pinned GridSample without displacement")
        if dataset.test_crop is not None:
            raise ValueError("Deployment timing requires one uncropped forward per frame")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        import numpy as np

        dataset = self.dataset
        data = dataset.transform(dataset.get_data(i))
        labels, token = data.pop("segment"), data.pop("name")
        origin = data.pop("origin_segment", None)
        restore = data.pop("inverse", None) if origin is not None else None
        count = len(data["coord"])
        inverse = np.arange(count)
        if self.voxel is not None:
            grid = np.floor(data["coord"] / np.asarray(self.voxel.grid_size)).astype(int)
            minimum = grid.min(0)
            grid -= minimum
            _, rows, inverse = np.unique(grid, axis=0, return_index=True, return_inverse=True)
            inverse = inverse.reshape(-1)
            for field in self.voxel.keys:
                if field in data:
                    data[field] = data[field][rows]
            if self.voxel.return_grid_coord:
                data["grid_coord"] = grid[rows]
            if self.voxel.return_min_coord:
                data["min_coord"] = (minimum * np.asarray(self.voxel.grid_size))[None]
        data["index"] = np.arange(len(data["coord"]))
        if restore is not None:
            inverse, labels = inverse[restore], origin
        return {"name": token, "labels": labels, "inverse": inverse,
                "fragment": dataset.post_transform(data)}


def projection_occupancy(mask, coordinates, height, width, patch_size, *, image_sizes=None):
    """Count point, pixel and patch denominators separately on the prepared image grid."""
    import numpy as np

    views = mask.shape[1]
    sizes = np.broadcast_to([height, width], (views, 2)) if image_sizes is None else np.asarray(image_sizes)
    if not views and not sizes.size:
        sizes = np.empty((0, 2), dtype=np.int64)
    if (sizes.shape != (views, 2) or not np.issubdtype(sizes.dtype, np.integer)
            or np.any(sizes <= 0) or patch_size <= 0
            or coordinates.shape != (*mask.shape, 2)):
        raise ValueError("Expected positive size and one coordinate pair per point and camera")
    supported = np.zeros_like(mask, dtype=bool)
    pixels = patches = full_pixels = full_slots = roi_slots = nonempty_views = 0
    boxes = []
    for view, (h, w) in enumerate(sizes):
        ph, pw = (h + patch_size - 1) // patch_size, (w + patch_size - 1) // patch_size
        full_pixels += h * w
        full_slots += ph * pw
        xy = coordinates[:, view]
        x, y = xy.T
        valid = mask[:, view] & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        supported[:, view] = valid
        xy = np.floor(xy[valid]).astype(np.int64)
        if not len(xy):
            boxes.append(None)
            continue
        nonempty_views += 1
        pixels += len(np.unique(xy[:, 1] * w + xy[:, 0]))
        xy = xy // patch_size
        patches += len(np.unique(xy[:, 1] * pw + xy[:, 0]))
        x0, y0 = xy.min(0)
        x1, y1 = xy.max(0) + 1
        boxes.append([int(x0), int(y0), int(x1), int(y1)])
        roi_slots += (x1 - x0) * (y1 - y0)
    return {"prepared_points": len(mask), "prepared_covered_points": int(supported.any(1).sum()),
            "image_pixels": int(full_pixels), "occupied_pixels": pixels,
            "image_patch_slots": int(full_slots), "occupied_patches": patches, "projection_nonempty_views": nonempty_views,
            "roi_boxes_xyxy_patch": boxes, "roi_patch_slots_estimate": int(roi_slots)}


def latency_summary(values):
    import numpy as np

    mean, median, p95, p99 = (float(np.mean(values)), *map(float, np.percentile(values, [50, 95, 99])))
    return {"mean": mean, "median": median, "p95": p95, "p99": p99}


def run_profile(tester, mode, warmup, repeats):
    import imageio.v3 as imageio
    import numpy as np
    import torch
    from collections import Counter, defaultdict
    from unittest.mock import patch
    from pointcept.datasets.utils import collate_fn
    from .metrics import confusion, scores
    from .training_setup import ForwardPhaseProfile

    model = tester.model
    model.eval()
    base = model.module if hasattr(model, "module") else model
    read_image = imageio.imread
    calls = Counter()
    measured = []

    def counted_read(*args, **kwargs):
        calls["rgb_reads"] += 1
        return read_image(*args, **kwargs)

    def counted_encoder(_module, args):
        calls["dino_forwards"] += 1
        calls["encoded_images"] += len(args[0])

    def counted_projection(_module, _args):
        calls["fusion_projection_calls"] += 1

    def timestamp_event():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def one(it, measure):
        calls.clear()
        torch.cuda.synchronize()
        start = perf_counter()
        scan = next(it)[0]
        fragment = collate_fn([scan["fragment"]])
        read_done = perf_counter()
        begin = timestamp_event()
        data = {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value
                for key, value in fragment.items()}
        h2d_end = timestamp_event()
        profile.active = measure
        logits = model(data)["seg_logits"]
        forward_end = timestamp_event()
        profile.active = False
        torch.cuda.synchronize()
        logits_ready = (perf_counter() - start) * 1000
        if not measure:
            return None, None, None
        digest = {}
        predicted = logits.argmax(-1).cpu().numpy()[scan["inverse"]]
        elapsed = (perf_counter() - start) * 1000
        digest["name"] = str(scan["name"])
        digest["prediction_sha256"] = hashlib.sha256(predicted.astype("<i4").tobytes()).hexdigest()
        times = {"loader_ms": (read_done - start) * 1000, "h2d_ms": begin.elapsed_time(h2d_end),
                 "gpu_forward_ms": h2d_end.elapsed_time(forward_end), "gpu_logits_ready_wall_ms": logits_ready,
                 "end_to_end_ms": elapsed}
        times.update(profile.sample())
        views = fragment["image"].shape[-4] if "image" in fragment else 0
        expected = 0 if mode in NO_RGB else views
        expected_encoded = views if mode in {"fusion_full", "fusion_mask", SKIP_FUSION_MODE} else 0
        occupancy = {"executed_patch_tokens": 0, "rgb_tensor_bytes": 0}
        if mode == PROJECTED_MODE:
            expected_encoded = int(fragment["image_mask"].any(0).sum())
        if "image" in fragment:
            image = fragment["image"]
            occupancy = projection_occupancy(fragment["image_mask"].numpy(), fragment["image_coord"].numpy(),
                                             *image.shape[-2:], base.backbone.img_enc.patch_size)
            occupancy["executed_patch_tokens"] = (
                calls["encoded_images"] * (image.shape[-2] // base.backbone.img_enc.patch_size)
                * (image.shape[-1] // base.backbone.img_enc.patch_size)
            )
            occupancy["rgb_tensor_bytes"] = image.numel() * image.element_size()
        if (calls["rgb_reads"] != expected or calls["encoded_images"] != expected_encoded
                or (mode in NO_RGB and "image" in fragment)
                or (mode == SKIP_FUSION_MODE and calls["fusion_projection_calls"])
                or calls["dino_forwards"] != int(bool(expected_encoded))):
            raise RuntimeError(f"Measured RGB/encoder path differs from {mode}: {dict(calls)}")
        return ({"frame": digest["name"], **times, "rgb_reads": calls["rgb_reads"],
                 "dino_forwards": calls["dino_forwards"], "encoded_images": calls["encoded_images"],
                 "fusion_projection_calls": calls["fusion_projection_calls"],
                 **occupancy},
                (predicted, np.asarray(scan["labels"]).reshape(-1)), digest)

    dev = torch.device("cuda")
    profile = ForwardPhaseProfile(base)
    handle = base.backbone.img_enc.register_forward_pre_hook(counted_encoder)
    projections = [module.proj_image_feat.register_forward_pre_hook(counted_projection)
                   for module in base.backbone.modules() if hasattr(module, "proj_image_feat")]
    classes = tester.cfg.data.num_classes
    total = np.zeros((classes, classes), dtype=np.int64)
    digests = []
    try:
        with torch.inference_mode(), patch.object(imageio, "imread", counted_read):
            warmup = min(warmup, len(tester.test_loader))
            it = iter(tester.test_loader)
            for _ in range(warmup):
                one(it, False)
            torch.cuda.reset_peak_memory_stats(dev)
            for rep in range(repeats):
                it = iter(tester.test_loader)
                for _ in range(len(tester.test_loader)):
                    row, pair, digest = one(it, True)
                    measured.append(dict(row, repeat=rep))
                    if rep == 0:
                        total += confusion(*pair, classes)
                        digests.append(digest)
            peak = torch.cuda.max_memory_allocated(dev)
            macs = counted_macs(base, tester, collate_fn)
    finally:
        handle.remove()
        for projection in projections:
            projection.remove()
        profile.close()
    groups = defaultdict(list)
    for row in measured:
        for name, value in row.items():
            if name.endswith("_ms"):
                groups[name].append(value)
    metrics = scores(total)
    return {"mode": mode, "batch_size": 1, "tta": False, "measured_frames": len(digests),
            "warmup": warmup, "repeats": repeats, "frames": measured, "predictions": digests,
            "precision": "original FP32 without AMP", "data_cache": "OS page cache; decoded cache disabled",
            "accuracy": metrics, "peak_allocated_bytes": peak,
            "parameters": sum(param.numel() for param in model.parameters()),
            "parameters_without_visual_encoder": sum(p.numel() for p in model.parameters())
            - sum(p.numel() for p in base.backbone.img_enc.parameters()),
            "module_times_overlap": True, "latency": {name: latency_summary(vals) for name, vals in groups.items()},
            "learned_upsampler_ms": None, "macs_first_frame_subset": macs,
            "macs_scope": "torch Linear and Conv2d; excludes sparse conv, flash attention and functional ops"}


def counted_macs(model, tester, collate_fn):
    """Unprofiled extra pass for a reliable, explicitly incomplete operation count."""
    import math
    import torch

    total = 0

    def count(module, _args, out):
        nonlocal total
        if isinstance(module, torch.nn.Linear):
            total += out.numel() * module.in_features
        else:
            total += out.numel() * (module.in_channels // module.groups) * math.prod(module.kernel_size)

    handles = [layer.register_forward_hook(count) for layer in model.modules()
               if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d))]
    try:
        sample = next(iter(tester.test_loader))[0]["fragment"]
        model({key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value
               for key, value in collate_fn([sample]).items()})
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paths", "tokens", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--mode", choices=(*MODES, PROJECTED_MODE, SKIP_FUSION_MODE), action="append")
    parser.add_argument("--ptv3-run", type=Path)
    parser.add_argument("--distilled-run", type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    modes = args.mode or list(MODES)
    if args.warmup < 0 or args.repeats < 1 or len(set(modes)) != len(modes):
        parser.error("Provide nonnegative warmup, positive repetitions and distinct modes")
    registered = read_json(args.tokens)
    if not isinstance(registered, list) or not registered or len(registered) != len(set(registered)):
        parser.error("Use a nonempty list of unique ordered nuScenes tokens")
    run_paths = {"ptv3": args.ptv3_run, "distilled": args.distilled_run}
    for mode in set(modes) & POINT_RUNS.keys():
        run = run_paths[mode]
        if (run is None or read_json(run / "experiment.json")["method"] != POINT_RUNS[mode]
                or read_json(run / "status.json")["status"] != "completed"
                or not (run / "model/model_last.pth").is_file()):
            parser.error(f"{mode} requires its own completed trained run and retained final checkpoint")
    from .campaign import gpu_idle, project_gpu_lock, validate_server_output, wait_for_prior

    prior = args.after.resolve(strict=True)
    validate_server_output(prior)
    validate_server_output(args.out)
    if args.out.resolve().is_relative_to(prior):
        parser.error("Deployment profile output must be outside the prior run")
    output = fresh_dir(args.out)
    experiment = Path(__file__).resolve().parents[1] / "configs/experiments/default_assignment.json"
    aggregate = {}
    try:
        wait_for_prior(prior, output)
        with project_gpu_lock(output):
            if not gpu_idle(args.gpu):
                raise RuntimeError("Selected project GPU is busy")
            write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
            for mode in modes:
                command = [sys.executable, "-m", "pointcloud_lab.evaluate", "--paths", str(args.paths.resolve()),
                           "--tokens", str(args.tokens.resolve()), "--out", str(output / mode), "--gpu", args.gpu,
                           "--experiment", str(experiment), "--deployment-profile", mode, "--metrics-only",
                           "--io-workers", "0", "--prefetch-frames", "0", "--no-image-cache",
                           "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
                if mode in run_paths:
                    command.extend(("--trained-run", str(run_paths[mode].resolve())))
                subprocess.run(command, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu))
                result = read_json(output / mode / "summary.json")
                aggregate[mode] = {key: val for key, val in result.items() if key != "frames"}
        masked = aggregate.get("fusion_mask")
        equivalence = {mode: aggregate[mode]["predictions"] == masked["predictions"]
                       for mode in ("fusion_skip_encoder", "fusion_no_rgb") if masked and mode in aggregate}
        write_json(output / "summary.json", {"experiment": "EXP-EFF-1", "mode_order": modes, "modes": aggregate,
                                             "paired_prediction_equivalence_to_mask": equivalence,
                                             "projected_views_prediction_equivalence_to_full": (
                                                 aggregate[PROJECTED_MODE]["predictions"] ==
                                                 aggregate["fusion_full"]["predictions"]
                                                 if PROJECTED_MODE in aggregate and "fusion_full" in aggregate
                                                 else None)})
        if not all(equivalence.values()):
            raise ValueError("Same-weight zero-vision paths disagree; inspect each per-mode receipt")
        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "ended_at": timestamp(), "error": str(error)})
        raise


if __name__ == "__main__":
    main()
