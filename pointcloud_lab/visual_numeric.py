"""Use the frozen assignment implementation in the first-update diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from types import ModuleType


FROZEN_REVISION = "515432451d4eba5c5e5e1a7a4e6df55680294c42"
STAGE = "STAGE1-DIAG-05-VISUAL"
METHODS = ("b12_dynamic", "b13_min_pool_3x3", "b14_semantic_only", "b23_valid_mean", "b23_attn")
SOURCES = ("extensions_b23_b25", "phase4_sampling")


def frozen_sources(root):
    """Read only the two historical modules on the affected execution path."""
    return {name: subprocess.check_output(
        ["git", "show", f"{FROZEN_REVISION}:pointcloud_lab/{name}.py"], cwd=root)
        for name in SOURCES}


def archive_frozen_sources(root, destination):
    sources = frozen_sources(root)
    destination.mkdir()
    for name, source in sources.items():
        (destination / f"{name}.py").write_bytes(source)


def assignment_for_audit(directory=None):
    """Instrument the original operations, using the same observers for each arm."""
    if directory:
        files = {name: Path(directory) / f"{name}.py" for name in SOURCES}
    else:
        files = {name: Path(__file__).with_name(f"{name}.py") for name in SOURCES}
    sources = {name: path.read_bytes() for name, path in files.items()}
    modules = {}
    for name, raw in sources.items():
        path = str(files[name])
        source = raw.decode("utf-8")
        module = ModuleType(f"pointcloud_lab._audit_{name}")
        module.__package__ = "pointcloud_lab"
        if name == "phase4_sampling":
            # Observer calls leave the old and new tensor operations in place.
            points = {
                "            return F.grid_sample": "            self._lab_trace_candidates('grid_backward', grid)\n",
                "        safe = pixels.masked_fill": "        self._lab_trace_candidates('geometric_valid', valid)\n",
                "        # Flatten camera and point": "        self._lab_trace_candidates('depth_valid', valid)\n",
                "        observed = valid.any": "        self._lab_trace_candidates('final_valid', valid)\n",
                "        return result, support.any": "        self._lab_trace_candidates('assignment_fusion', result)\n",
            }
            if directory:
                points["        observed = valid.any"] = (
                    "        self._lab_trace_candidates('sampled', values, valid)\n"
                    "        self._lab_trace_candidates('values_for_scoring', values, valid)\n"
                    "        self._lab_trace_candidates('final_valid', valid)\n")
            else:
                points["        values = values.masked_fill"] = (
                    "        self._lab_trace_candidates('sampled', values, valid)\n")
                points["        observed = valid.any"] = (
                    "        self._lab_trace_candidates('values_for_scoring', values, valid)\n"
                    "        self._lab_trace_candidates('final_valid', valid)\n")
            for anchor, observer in points.items():
                if source.count(anchor) != 1:
                    raise ValueError(f"Expected one diagnostic boundary {anchor!r} in {path}")
                source = source.replace(anchor, observer + anchor)
        exec(compile(source, path, "exec"), module.__dict__)
        modules[name] = module
    sampling = modules["phase4_sampling"]
    sampling.MultiViewAggregator = modules["extensions_b23_b25"].MultiViewAggregator
    assignment = sampling.CorrespondenceAssignment
    assignment._lab_trace_candidates = lambda self, *args: None
    metadata = {"variant": "frozen" if directory else "current",
                "frozen_revision": FROZEN_REVISION if directory else None,
                "source_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in sources.items()}}
    return assignment, metadata


def mask_diagnostic_camera(batch):
    """Drop the last camera's projection support, keeping all real RGB tensors."""
    mask = batch["image_mask"].clone()
    if mask.ndim != 2 or mask.shape[-1] != 6:
        raise ValueError("Visual numeric audit requires the six-camera projection mask")
    mask[:, -1] = 0
    batch["image_mask"] = mask


def compare_audits(frozen, current):
    if (frozen["visual_source"]["variant"], current["visual_source"]["variant"]) != ("frozen", "current"):
        raise ValueError("Pass the frozen audit followed by the current audit")
    same = ("method", "attempt", "amp", "initial_seed", "input_fingerprint", "camera_mask_disabled_indices",
            "checkpoint_identity", "upstream_commit", "upstream_config", "initial_head", "initial_assignment",
            "training_protocol", "torch_version", "torch_cuda_version", "cuda_device")
    mismatches = [key for key in same if frozen.get(key) is None or frozen[key] != current.get(key)]
    if frozen["visual_source"].get("frozen_revision") != FROZEN_REVISION:
        mismatches.append("frozen_revision")
    fields = ("first_nonfinite_boundary", "first_uncontained_boundary", "candidate_boundaries", "loss",
              "grid_gradient", "backward_observed", "nonfinite_unscaled_gradient_parameters",
              "amp_skipped", "optimizer_step_observed", "segmentation_head_changed", "candidate_parameters",
              "failure", "coverage_failure")
    return {"method": frozen["method"], "attempt": frozen["attempt"], "matched": not mismatches,
            "mismatches": mismatches,
            **{audit["visual_source"]["variant"]: {key: audit.get(key) for key in fields}
               for audit in (frozen, current)}}


def main():
    from .common import read_json

    parser = argparse.ArgumentParser(description="Compare a frozen/current visual first-update pair")
    parser.add_argument("frozen_audit", type=Path)
    parser.add_argument("current_audit", type=Path)
    args = parser.parse_args()
    result = compare_audits(read_json(args.frozen_audit), read_json(args.current_audit))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["matched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
