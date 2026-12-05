"""B20 fit/evaluate positive temperatures on disjoint nuScenes scenes."""
import argparse
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import fresh_dir, read_json, write_json
from .metrics import confusion, scores
from .performance import OFF, point_count


def original_point_scores(tester, start=0, *, pre_propagation=False, point_reference=False, performance=None,
                          propagation_support=False):
    import torch
    from pointcept.datasets.utils import collate_fn

    if pre_propagation and point_reference:
        raise ValueError("Select one aligned point-logit reference")
    if propagation_support and not pre_propagation:
        raise ValueError("Propagation support requires the aligned same-weight reference")
    reference_key = ("pre_propagation_logits" if pre_propagation else
                     "point_reference_logits" if point_reference else None)
    classes = tester.cfg.data.num_classes
    tester.model.eval()
    scope = performance.scope if performance is not None else lambda *_args, **_kwargs: OFF

    def frames():
        with closing(iter(tester.test_loader)) as iterator:
            for _ in range(len(tester.test_loader)):
                start_wait = perf_counter()
                with scope("data_loader_wait", cuda=False):
                    pack = next(iterator)
                performance.eval_wait_ms = (perf_counter() - start_wait) * 1000
                yield pack

    with torch.inference_mode():
        for ordinal, pack in enumerate(tester.test_loader if performance is None else frames(), start):
            if len(pack) != 1:
                raise ValueError("Original-point TTA requires exactly one source frame per loader batch")
            frame = pack[0]
            name, labels = frame["name"], frame["segment"]
            if performance is not None:
                performance.cpu_samples_for_step(frame.get("_lab_frame_profile", ()))
                performance.eval_model_points = 0
                performance.eval_fragments = len(frame["fragment_list"])
            probabilities = torch.zeros((len(labels), classes), device="cuda")
            prior = torch.zeros_like(probabilities) if reference_key else None
            support = torch.zeros((len(labels), 2), device="cuda", dtype=torch.int32) if propagation_support else None
            for fragment in frame["fragment_list"]:
                with scope("fragment_collate", cuda=False):
                    collated = collate_fn([fragment])
                points = point_count(collated) if performance is not None else None
                if performance is not None:
                    performance.eval_model_points += points
                with scope("host_to_device", points=points):
                    data = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v
                            for k, v in collated.items()}
                del collated
                if pre_propagation:
                    data["lab_capture_pre_propagation"] = True
                if propagation_support:
                    data["lab_capture_propagation_support"] = True
                if point_reference:
                    data["lab_capture_point_reference"] = True
                with scope("forward", points=points):
                    result = tester.model(data)
                with scope("tta_accumulate", points=points):
                    logits = result["seg_logits"].float()
                    probabilities.index_add_(0, data["index"].long(), logits.softmax(-1))
                    if prior is not None:
                        prior.index_add_(0, data["index"].long(), result[reference_key].float().softmax(-1))
                    if support is not None:
                        flags = torch.stack((result["lab_direct_support"], result["lab_propagated_support"]), dim=1)
                        support.index_add_(0, data["index"].long(), flags.int())
            with scope("tta_finalize", points=len(labels)):
                masses = probabilities.sum(-1, keepdim=True)
                if not masses.gt(0).all():
                    raise ValueError(f"Uncovered TTA points in {name}")
                probabilities = probabilities / masses
                if prior is not None:
                    prior = prior / prior.sum(-1, keepdim=True)
                if "origin_segment" in frame:
                    labels = frame["origin_segment"]
                    inverse = np.asarray(frame["inverse"])
                    if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                            or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
                        raise ValueError(f"Invalid original-point inverse map in {name}")
                    probabilities = probabilities[inverse]
                    if prior is not None:
                        prior = prior[inverse]
                    if support is not None:
                        support = support[inverse]
            row = (ordinal, str(name), probabilities, np.asarray(labels, dtype=np.int64).reshape(-1))
            if support is not None:
                yield (*row, prior, support.gt(0).cpu().numpy())
            else:
                yield (*row, prior) if reference_key else row


def measure_tta(tester, tokens, performance, image_cache):
    """Exercise the existing streaming TTA path with full fragments and no shards."""
    if len(tester.test_loader) != len(tokens):
        raise ValueError("Performance evaluation loader must contain exactly the registered frames")
    classes = tester.cfg.data.num_classes
    total = np.zeros((classes, classes), dtype=np.int64)
    cache_before = None
    with closing(original_point_scores(tester, performance=performance)) as stream:
        for ordinal, token in enumerate(tokens):
            performance.begin(ordinal)
            if ordinal == performance.warmup and image_cache is not None:
                cache_before = image_cache.stats()
            _, observed, probabilities, labels = next(stream)
            if observed != token:
                raise ValueError("Performance evaluation changed registered token order")
            with performance.scope("prediction_and_d2h", points=len(labels)):
                prediction = probabilities.argmax(-1).cpu().numpy()
            with performance.scope("confusion_update", cuda=False, points=len(labels)):
                measured = confusion(prediction, labels, classes)
                if performance.active:
                    total += measured
            performance.end(frames=1, raw_points=len(labels), model_points=performance.eval_model_points,
                            fragments=performance.eval_fragments, blocking_data_wait_ms=performance.eval_wait_ms)
    cache_delta = ({key: image_cache.stats()[key] - cache_before[key]
                    for key in ("calls", "hits", "computations")} if cache_before is not None else None)
    performance.save(unit="complete_tta_frame", image_cache=cache_delta)
    return {**scores(total), "frames": performance.steps, "confusion": total.tolist(),
            "source": "measured frames only, original-point streaming TTA"}


def export_tta(tester, output, samples, condition, identity):
    from .training_protocol import sample_seed

    shards = output / "calibration"
    shards.mkdir()
    frames = []
    classes = tester.cfg.data.num_classes
    total = np.zeros((classes, classes), dtype=np.int64)
    for ordinal, name, probabilities, labels in original_point_scores(tester):
        total += confusion(probabilities.argmax(-1).cpu().numpy(), labels, classes)
        valid = np.flatnonzero(labels >= 0)
        if samples and len(valid) > samples:
            rng = np.random.default_rng(sample_seed(20261101, ordinal))
            valid = np.sort(rng.choice(valid, samples, replace=False))
        filename = f"{ordinal:06d}.npz"
        np.savez_compressed(shards / filename,
                            logits=probabilities[valid].clamp_min(1e-12).log().cpu().numpy(),
                            targets=labels[valid])
        frames.append({"id": name, "file": filename, "points": len(valid)})
    write_json(shards / "manifest.json", {
        "schema": 1, "condition": condition, "frames": frames, "checkpoint": identity,
        "score_type": "log_of_pointwise_tta_mean_probability", "samples_per_frame": samples,
    })
    result = scores(total)
    return {**result, "miou_pct": result["miou_fixed16_pct"], "macc_pct": result["macc_fixed16_pct"],
            "frames": len(frames), "calibration_points": sum(item["points"] for item in frames)}


def stream_tta_metrics(tester, tokens):
    from .metrics import CLASS_NAMES

    classes = len(CLASS_NAMES)
    total = np.zeros((classes, classes), dtype=np.int64)
    frame_names = []
    for _, token, probabilities, labels in original_point_scores(tester):
        total += confusion(probabilities.argmax(-1).cpu().numpy(), labels, classes)
        frame_names.append(token)
    if frame_names != tokens:
        raise ValueError("TTA metrics require every registered point frame exactly once")
    result = scores(total)
    accuracy = np.divide(100 * total.diagonal(), total.sum(1), out=np.zeros(classes), where=total.sum(1) != 0)
    per_class = {name: {"id": i, "iou_pct": result["iou_pct"][i], "accuracy_pct": float(accuracy[i])}
                 for i, name in enumerate(CLASS_NAMES)}
    return {**result, "miou_pct": result["miou_fixed16_pct"], "macc_pct": result["macc_fixed16_pct"],
            "per_class": per_class, "confusion": total.tolist(), "frames": len(frame_names),
            "source": "streamed original-point TTA metrics"}


def check_partition(fit, evaluation, frame_scenes):
    fit_frames = {row["id"] for m in fit for row in m["frames"]}
    heldout_frames = {row["id"] for m in evaluation for row in m["frames"]}
    if not fit_frames or not heldout_frames or fit_frames & heldout_frames:
        raise ValueError("Fit and evaluation require nonempty disjoint frame sets")
    missing = (fit_frames | heldout_frames) - frame_scenes.keys()
    if missing:
        raise ValueError(f"Scene provenance unavailable for {len(missing)} calibration frames")
    before = {frame_scenes[token] for token in fit_frames}
    after = {frame_scenes[token] for token in heldout_frames}
    if before & after:
        raise ValueError("Fit and evaluation must use disjoint scenes")
    checkpoints = {m["checkpoint"] for m in (*fit, *evaluation)}
    if len(checkpoints) != 1 or None in checkpoints:
        raise ValueError("A paired calibration experiment requires the same identified checkpoint")
    return {"fit_scenes": sorted(before), "eval_scenes": sorted(after),
            "fit_frames": len(fit_frames), "eval_frames": len(heldout_frames)}


class CalibrationBins:
    def __init__(self, bins=15):
        self.count = np.zeros(bins, dtype=np.int64)
        self.correct = np.zeros(bins)
        self.confidence = np.zeros(bins)
        self.log_loss = 0.

    def update(self, probabilities, labels):
        confidence, prediction = probabilities.max(1)
        nll = -probabilities.gather(1, labels[:, None]).clamp_min(1e-12).log().sum()
        confidence = confidence.numpy()
        index = np.minimum((confidence * len(self.count)).astype(int), len(self.count) - 1)
        self.count += np.bincount(index, minlength=len(self.count))
        self.confidence += np.bincount(index, weights=confidence, minlength=len(self.count))
        self.correct += np.bincount(index, weights=(prediction == labels).numpy(), minlength=len(self.count))
        self.log_loss += nll.item()

    def report(self):
        points = int(self.count.sum())
        return {"points": points, "ece_pct": 100 * np.abs(self.confidence - self.correct).sum() / points,
                "nll": self.log_loss / points} if points else {"points": 0, "ece_pct": None, "nll": None}


def batches(sources):
    import torch

    for path, manifest in sources:
        cameras = manifest["condition"]["camera_indices"]
        camera = torch.tensor([i in cameras for i in range(6)])[None]
        for frame in manifest["frames"]:
            name = Path(frame["file"])
            if name.name != str(name) or name.suffix != ".npz":
                raise ValueError("Invalid calibration shard location")
            with np.load(path / name, allow_pickle=False) as raw:
                x, y = torch.from_numpy(raw["logits"]).float(), torch.from_numpy(raw["targets"]).long()
            if x.ndim != 2 or len(y) != len(x) or len(y) != frame["points"]:
                raise ValueError("Each calibration shard must contain aligned labels and scores")
            if not torch.isfinite(x).all() or not ((0 <= y) & (y < x.shape[1])).all():
                raise ValueError("Invalid calibration scores or train IDs")
            if len(y):
                yield x, y, camera.expand(len(y), -1), manifest["condition"]["camera_count"]


def run(fit_paths, eval_paths, frame_scenes, epochs=5):
    import torch
    from torch.nn import functional as F
    from .quality_missing import MMALTSCalibrator

    fit = [(path, read_json(path / "manifest.json")) for path in fit_paths]
    val = [(path, read_json(path / "manifest.json")) for path in eval_paths]
    partition = check_partition([m for _, m in fit], [m for _, m in val], frame_scenes)
    torch.manual_seed(20261101)
    global_raw = torch.nn.Parameter(torch.tensor(.11))
    local = torch.nn.Linear(1, 1)
    torch.nn.init.zeros_(local.weight)
    torch.nn.init.constant_(local.bias, .11)
    missing = MMALTSCalibrator()
    optim = torch.optim.Adam([global_raw, *local.parameters(), *missing.parameters()], lr=.005)

    def calibrated(x, mask):
        logp = x.log_softmax(-1)
        entropy = -(logp.exp() * logp).sum(1, keepdim=True) / np.log(x.shape[1])
        return {"raw": x, "global": x / (F.softplus(global_raw) + .25),
                "local": x / (F.softplus(local(entropy)) + .25),
                "missing_aware": missing(x, entropy, mask)}

    for _ in range(epochs):
        for x, y, mask, _ in batches(fit):
            optim.zero_grad(set_to_none=True)
            loss = sum(F.cross_entropy(score, y) for name, score in calibrated(x, mask).items() if name != "raw")
            loss.backward()
            optim.step()
    by_camera = {}
    with torch.no_grad():
        for x, y, mask, count in batches(val):
            metrics = by_camera.setdefault(str(count), {})
            for name, score in calibrated(x, mask).items():
                if not torch.equal(score.argmax(-1), x.argmax(-1)):
                    raise RuntimeError("Positive temperature changed segmentation predictions")
                metrics.setdefault(name, CalibrationBins()).update(score.softmax(-1), y)
    if not by_camera:
        raise ValueError("Evaluation has no labeled calibration points")
    return {"partition": partition, "metrics_by_camera_count": {
        key: {name: metric.report() for name, metric in group.items()} for key, group in by_camera.items()},
        "fit_epochs": epochs, "difficulty": "pointwise predictive entropy", "git_checkpoint": fit[0][1]["checkpoint"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True, nargs="+")
    parser.add_argument("--eval", type=Path, required=True, nargs="+")
    parser.add_argument("--frame-scenes", required=True, help="JSON mapping lidar tokens to scene tokens")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = run(args.fit, args.eval, read_json(args.frame_scenes))
    write_json(fresh_dir(args.out) / "summary.json", result)


if __name__ == "__main__":
    main()
