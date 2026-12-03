"""Native DITR evaluation and opt-in exactness/throughput evidence for the study."""
import hashlib
from itertools import islice, zip_longest
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from .common import read_json, timestamp, write_json
from .data_pipeline import FrameImageCache
from .proposal_metrics import NuScenesPredictionMetrics


class IncompatibleEvaluation(ValueError):
    pass


def verify_batch_contract(model, fragments):
    if fragments <= 1:
        return
    # Native evaluation draws a separate permutation for each sample and pooling stage.
    if any(getattr(layer, "shuffle_orders", False) for layer in model.modules()):
        raise IncompatibleEvaluation("native PTv3 draws serialization permutations per forward, including during evaluation")
    if any(getattr(layer, "enable_flash", True) is False for layer in model.modules()):
        raise IncompatibleEvaluation("non-Flash attention dynamically derives one patch size from the collated samples")


def digest(arrays):
    result = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        result.update(repr((array.shape, array.dtype.str)).encode())
        result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def frame_layout(frame):
    fragments = frame["fragment_list"]
    layout = [fragment[key] for fragment in fragments
              for key in ("index", "grid_coord", "coord", "image_coord", "image_mask", "lab_keep") if key in fragment]
    if "inverse" in frame:
        layout.append(frame["inverse"])
    return {"token": str(frame["name"]), "fragments": len(fragments),
            "model_points": sum(len(fragment["index"]) for fragment in fragments),
            "tta_sha256": digest(layout)}


class HostVerifiedCache(FrameImageCache):
    """Use an exact CPU match instead of synchronizing a GPU equality comparison."""
    def __call__(self, encoder, data):
        # Compacted proposal views also require an exact host keep-mask match.
        import torch

        if torch.is_grad_enabled() or encoder.training:
            raise RuntimeError("Host-verified DINO cache requires frozen inference")
        self.calls += 1
        image = data["image"]
        signature = (encoder, tuple(image.shape), image.dtype, image.device, tuple(image.stride()))
        if self._host_match and self._signature == signature and self.output is not None:
            self.hits += 1
            return self.output
        self.computations += 1
        self.output = self.original(encoder, data)
        self._signature = signature
        return self.output

    _host_match = False
    _signature = None


def visible_camera_extractor(original, counts):
    def extract(encoder, data):
        images = data["image"]
        if "image_mask" not in data:
            return original(encoder, data)
        # Only installed for the audited native methods that consume maps through their mask.
        active = data["image_mask"].any(0)
        selected = active.nonzero().flatten()
        cameras, patch = images.shape[1], encoder.patch_size
        if selected.numel() == cameras:
            counts["encoded"] += cameras
            return original(encoder, data)
        counts["skipped"] += cameras - selected.numel()
        counts["encoded"] += selected.numel()
        if not selected.numel():
            height, width = encoder.vit.patch_embed.dynamic_feat_size(images.shape[-2:])
            channels = encoder.output_channels
            return (images.new_zeros(()).expand(1, cameras, channels, height, width),
                    images.new_zeros(()).expand(1, cameras, channels), patch)
        maps, cls, patch = original(encoder, {"image": images.index_select(1, selected)})
        return (maps.new_zeros(1, cameras, *maps.shape[2:]).index_copy_(1, selected, maps),
                cls.new_zeros(1, cameras, *cls.shape[2:]).index_copy_(1, selected, cls), patch)
    return extract


def fresh_predictions(tester, options, cache, counters):
    import torch
    from pointcept.datasets.utils import collate_fn

    fragments_per_call = options["fragment_batch"]
    frame_batch = options["frame_batch"]
    verify_batch_contract(tester.model, max(frame_batch, fragments_per_call))
    tester.model.eval()
    frames = iter(tester.test_loader)
    try:
        with torch.no_grad():
            while packs := list(islice(frames, frame_batch)):
                group = [pack[0] for pack in packs]
                probabilities = [torch.zeros((len(frame["segment"]), 16), device="cuda") for frame in group]
                if frame_batch > 1:
                    submissions = [(idx, part) for parts in zip_longest(*(frame["fragment_list"] for frame in group))
                                   for idx, part in enumerate(parts) if part is not None]
                else:
                    submissions = [(0, fragment) for fragment in group[0]["fragment_list"]]
                if any(not frame["fragment_list"] for frame in group):
                    raise ValueError("Missing TTA fragments")
                if cache is not None:
                    cache.begin_frame(tuple(str(frame["name"]) for frame in group))
                previous_rgb = previous_keep = device_rgb = None
                width = max(frame_batch, fragments_per_call)
                for start in range(0, len(submissions), width):
                    window = submissions[start:start + width]
                    if len({tuple(item["image"].shape) for _, item in window}) > 1:
                        windows = [[row] for row in window]
                    else:
                        windows = [window]
                    for batch in windows:
                        collated = collate_fn([item for _, item in batch])
                        rgb = collated["image"]
                        keep = collated.get("lab_keep")
                        compare_host = options["reuse_image_transfer"] or options["host_cache"]
                        same_image = (compare_host and previous_rgb is not None and previous_rgb.dtype == rgb.dtype
                                      and previous_rgb.stride() == rgb.stride() and torch.equal(previous_rgb, rgb))
                        same_keep = ((keep is None and previous_keep is None) or
                                     (keep is not None and previous_keep is not None and torch.equal(previous_keep, keep)))
                        if options["host_cache"]:
                            cache._host_match = same_image and same_keep
                            if not cache._host_match:
                                cache.output = None
                        data = {name: item.cuda(non_blocking=True) if torch.is_tensor(item) else item
                                for name, item in collated.items() if name != "image"}
                        if same_image and options["reuse_image_transfer"]:
                            counters["reused_image_transfers"] += 1
                        else:
                            device_rgb = rgb.cuda(non_blocking=True)
                            counters["image_transfers"] += 1
                        data["image"] = device_rgb
                        previous_rgb, previous_keep = rgb, keep
                        logits = tester.model(data)["seg_logits"]
                        if len(logits) != sum(len(item["index"]) for _, item in batch):
                            raise ValueError("Model changed TTA point count")
                        parts = logits.softmax(-1).split([len(item["index"]) for _, item in batch])
                        indices = data["index"].long().split([len(item["index"]) for _, item in batch])
                        for (idx, _), index, scores in zip(batch, indices, parts, strict=True):
                            # Preserve the upstream per-fragment sequential scatter/add order.
                            probabilities[idx][index, :] += scores
                        counters["forwards"] += 1
                        counters["effective_fragment_batch_max"] = max(counters["effective_fragment_batch_max"], len(batch))
                        counters["effective_frame_batch_max"] = max(counters["effective_frame_batch_max"],
                                                                    len({idx for idx, _ in batch}))
                for frame, prob in zip(group, probabilities, strict=True):
                    if not bool((prob.isfinite().all(1) & prob.sum(1).gt(0)).all()):
                        raise ValueError("Non-finite or uncovered original TTA point")
                    prediction = prob.argmax(1)
                    if "inverse" in frame:
                        prediction = prediction[frame["inverse"]]
                    yield frame, prediction.cpu().numpy()
    finally:
        if hasattr(frames, "close"):
            frames.close()


class ObserveNative:
    def __init__(self, loader):
        self.loader = loader
        self.rows = []
        self.seconds = 0.

    def __getattr__(self, key):
        return getattr(self.loader, key)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for pack in self.loader:
            started = perf_counter()
            self.rows.append(frame_layout(pack[0]))
            self.seconds += perf_counter() - started
            yield pack


def read_predictions(root, token):
    path = root / f"{token}_pred.npy"
    result = np.load(path, allow_pickle=False)
    if result.ndim != 1 or result.dtype.kind not in "ui" or np.any(result < 0) or np.any(result >= 16):
        raise ValueError(f"Invalid train-ID prediction array {token}")
    return result.astype(np.uint8, copy=False)


def compare_rows(rows, reference):
    before = reference.get("frames", [])
    ordered = len(rows) == len(before) and all(
        all(left.get(key) == right.get(key) for key in ("token", "points", "raw_sha256", "tta_sha256", "fragments",
                                                      "model_points"))
        for left, right in zip(rows, before))
    mismatches = sum(row.get("different_points", row["points"]) for row in rows)
    points = sum(row["points"] for row in rows)
    return {"same_original_points_and_tta": ordered, "different_points": mismatches,
            "point_agreement_pct": 100 * (points - mismatches) / points if ordered and points else None}


def evaluate_trial(tester, paths, tokens, condition, cache, spec, output):
    import torch

    options = spec["options"]
    started_at = timestamp()
    counters = dict(forwards=0, image_transfers=0, reused_image_transfers=0, effective_fragment_batch_max=0,
                    effective_frame_batch_max=0)
    rows, audit_seconds, metric_seconds = [], 0., 0.
    metric = NuScenesPredictionMetrics(paths, tokens, condition)
    reference = spec.get("reference")
    reference_rows = read_json(Path(reference["frames"])) if reference else None
    reference_files = Path(reference["predictions"]) if reference else None

    def observe(layout, prediction):
        nonlocal audit_seconds, metric_seconds
        start = perf_counter()
        token = layout["token"]
        if len(rows) >= len(tokens) or token != tokens[len(rows)]:
            raise ValueError("Evaluation changed the registered frame identities or order")
        audit_seconds += perf_counter() - start
        measuring = perf_counter()
        xyz, labels = metric.add(token, prediction)
        metric_seconds += perf_counter() - measuring
        start = perf_counter()
        value = prediction.astype(np.uint8, copy=False)
        row = {**layout, "points": len(value), "prediction_sha256": digest((value,)),
               "raw_sha256": digest((xyz, labels))}
        if reference_files is not None:
            target = read_predictions(reference_files, token)
            old = reference_rows["frames"][len(rows)]
            if digest((target,)) != old["prediction_sha256"]:
                raise ValueError(f"Reference predictions do not match the registered checksum for {token}")
            if value.shape != target.shape:
                raise ValueError(f"Original prediction point counts differ for {token}")
            row["different_points"] = int(np.count_nonzero(value != target))
        rows.append(row)
        audit_seconds += perf_counter() - start

    torch.cuda.synchronize()
    started = perf_counter()
    if options["native"]:
        monitor = ObserveNative(tester.test_loader)
        tester.test_loader = monitor
        tester.test()
        torch.cuda.synchronize()
        wall = perf_counter() - started
        audit_seconds = monitor.seconds
        for layout in monitor.rows:
            token = layout["token"]
            observe(layout, read_predictions(output / "result", token))
        # Keep compact references only. Inference always ran in an empty result directory.
        result_dir = output / "result"
        if (result_dir / "submit").is_dir():
            shutil.rmtree(result_dir / "submit")
        for token in tokens:
            np.save(result_dir / f"{token}_pred.npy", read_predictions(result_dir, token), allow_pickle=False)
        workload = wall - monitor.seconds + metric_seconds
        counters.update(forwards=sum(row["fragments"] for row in rows), effective_fragment_batch_max=1,
                        effective_frame_batch_max=1, image_transfers=sum(row["fragments"] for row in rows))
    else:
        for frame, prediction in fresh_predictions(tester, options, cache, counters):
            auditing = perf_counter()
            layout = frame_layout(frame)
            audit_seconds += perf_counter() - auditing
            observe(layout, prediction)
        torch.cuda.synchronize()
        wall = perf_counter() - started
        workload = wall - audit_seconds
    if len(rows) != len(tokens) or workload <= 0:
        raise ValueError("Incomplete or invalid evaluation window")
    result = metric.result(include_confusion=True)
    if options["native"]:
        from .results import read_test_metrics

        native_miou = read_test_metrics(output / "test.log")["miou_pct"]
        if result["miou_pct"] is None or abs(result["miou_pct"] - native_miou) > .011:
            raise ValueError("Native IoU and original-point confusion disagree")
    points = sum(row["points"] for row in rows)
    counts = dict(frames=len(rows), points=points, fragments=sum(row["fragments"] for row in rows),
                  model_points=sum(row["model_points"] for row in rows))
    cache_summary = cache.stats() if cache is not None else None
    write_json(output / "frames.json", {"frames": rows})
    comparison = compare_rows(rows, reference_rows) if reference_rows is not None else None
    return {"study_identity": spec["identity"], "counts": counts, "metrics": result,
            "agreement": comparison, "resources": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
             "peak_reserved_bytes": torch.cuda.max_memory_reserved()},
            "requested": options, "effective": {**counters, "image_cache": cache_summary,
                                                   "loader": tester.test_loader.stats()},
            "timing": {"kind": "ordinary_cold_start_full_TTA", "wall_seconds": wall,
                       "audit_seconds": audit_seconds, "stratified_metrics_seconds": metric_seconds,
                       "total_seconds_with_audit": perf_counter() - started, "seconds": workload,
                       "frames_per_second": len(rows) / workload, "points_per_second": points / workload,
                       "started_at": started_at, "ended_at": timestamp()}}
