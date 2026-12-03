"""Same-weight B28 comparison at the native DITR semantic head."""
from contextlib import closing

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .metrics import confusion, scores
from .temporal_memory import CausalSpatialCache


def identity_augmentation(augments):
    return len(augments) == 1 and (not augments[0] or (
        len(augments[0]) == 1 and augments[0][0].get("type") == "RandomRotateTargetAngle"
        and list(augments[0][0].get("angle", ())) == [0] and augments[0][0].get("p") == 1
    ))


class FeatureComparison:
    def __init__(self, head, options, dynamic_classes):
        if not isinstance(head, nn.Linear):
            raise ValueError("B28 requires the native pointwise linear DITR semantic head")
        self.head = head
        self.cache = CausalSpatialCache(**options)
        self.dynamic = torch.tensor(dynamic_classes, device=head.weight.device)
        self.fragment_points = self.cache_hits = self.head_calls = 0

    def begin(self, frame, pose, *, scene, timestamp):
        device = self.head.weight.device
        self.fragments = [torch.as_tensor(fragment["index"], device=device, dtype=torch.long).reshape(-1)
                          for fragment in frame["fragment_list"]]
        xyz = torch.cat([torch.as_tensor(fragment["coord"], device=device) for fragment in frame["fragment_list"]])
        if sum(map(len, self.fragments)) != len(xyz):
            raise ValueError("B28 fragment coordinates do not align with point indices")
        self.hits, self.values = self.cache.lookup(xyz, torch.as_tensor(pose, device=device),
                                                  scene=scene, timestamp=timestamp)
        self.alt = self.head.weight.new_zeros((len(frame["segment"]), self.head.out_features), dtype=torch.float32)
        self.cursor = self.offset = 0
        self.features, self.confidence, self.moving = [], [], []
        self.inverse = frame.get("inverse") if "origin_segment" in frame else None

    def observe(self, _head, args, baseline):
        feature, = args
        if self.cursor >= len(self.fragments) or baseline.ndim != 2:
            raise ValueError("Unexpected DITR semantic head call in B28")
        index = self.fragments[self.cursor]
        if len(index) != len(feature) or len(baseline) != len(feature):
            raise ValueError("B28 features are not aligned with the current fragment")
        stop = self.offset + len(feature)
        native = baseline.float().softmax(-1)
        confidence, klass = native.max(-1)
        moving = torch.isin(klass, self.dynamic)
        eligible = self.hits[self.offset:stop] & ~moving
        if self.values is not None and eligible.any():
            cached = self.values[self.offset:stop][eligible].to(feature.dtype)
            logits = F.linear(cached, self.head.weight, self.head.bias)
            native[eligible] = logits.float().softmax(-1)
        self.alt.index_add_(0, index, native)
        self.features.append(feature.detach())
        self.confidence.append(confidence)
        self.moving.append(moving)
        self.cache_hits += int(eligible.sum())
        self.fragment_points += len(feature)
        self.head_calls += 1
        self.offset = stop
        self.cursor += 1

    def finish(self):
        if self.cursor != len(self.fragments) or self.offset != len(self.hits):
            raise ValueError("B28 must observe every fragment before a frame can be committed")
        mass = self.alt.sum(-1, keepdim=True)
        if not torch.isfinite(self.alt).all() or not mass.gt(0).all():
            raise ValueError("B28 produced non-finite or uncovered validation points")
        # Write current native features only once, after all fragments have read prior state.
        features = torch.cat(self.features)
        if not torch.isfinite(features).all():
            raise ValueError("B28 refuses to cache non-finite semantic features")
        self.cache.commit(features, confidence=torch.cat(self.confidence), dynamic=torch.cat(self.moving))
        alternative = self.alt / mass
        return alternative if self.inverse is None else alternative[self.inverse]


def evaluate(tester, infos, metadata, tokens, options, dynamic_classes):
    from .calibration import original_point_scores

    if not identity_augmentation(tester.cfg.data.test.test_cfg.aug_transform):
        raise ValueError("B28 uses an identity geometric test recipe with all registered grid fragments")
    model = getattr(tester.model, "module", tester.model)
    comparison = FeatureComparison(model.seg_head, options, dynamic_classes)
    loader = tester.test_loader

    def frames():
        for index, pack in enumerate(loader):
            row = infos[index]
            scene = metadata[row["token"]]["scene_token"]
            global_to_lidar = np.asarray(row["ref_from_car"]) @ np.asarray(row["car_from_global"])
            comparison.begin(pack[0], np.linalg.inv(global_to_lidar), scene=scene, timestamp=row["timestamp"])
            yield pack

    rows = []
    classes = tester.cfg.data.num_classes
    base = np.zeros((classes, classes), dtype=np.int64)
    cached = np.zeros_like(base)
    changed = 0
    hook = model.seg_head.register_forward_hook(comparison.observe)
    tester.test_loader = frames()
    try:
        with closing(original_point_scores(tester)) as stream:
            for _, token, posterior, labels in stream:
                result = comparison.finish()
                a, b = posterior.argmax(-1).cpu().numpy(), result.argmax(-1).cpu().numpy()
                base += confusion(a, labels, classes)
                cached += confusion(b, labels, classes)
                changed += int(np.count_nonzero(a != b))
                rows.append(token)
    finally:
        hook.remove()
        tester.test_loader = loader
    if rows != tokens:
        raise ValueError("B28 requires the same ordered validation frames for both arms")
    return {"counts": {"frames": len(rows), "fragment_points": comparison.fragment_points,
                       "cached_feature_rows": comparison.cache_hits, "semantic_head_calls": comparison.head_calls,
                       "changed_original_points": changed},
            "results": {"frame": {**scores(base), "confusion": base.tolist()},
                        "cached_features": {**scores(cached), "confusion": cached.tolist()}},
            "cache_stage": "native DITR semantic head input", "backbone_computation_skipped": False}
