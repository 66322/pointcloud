"""Verify a local Pointcept weight or fetch its pinned author preset."""
import argparse
import importlib
import json
import os
from pathlib import Path

from .common import sha256
from .phase4_methods import POINTCEPT_PTV3_PIN, POINT_PROBE_PRESETS
from .point_foundation import pointcept_api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(POINT_PROBE_PRESETS.values()), required=True)
    parser.add_argument("--existing-weight", type=Path, help="Verify existing bytes without downloading")
    parser.add_argument("--workspace", type=Path, default=Path("/home/jovyan/zzx/pointcloud/workspace"))
    args = parser.parse_args()
    paths = {"pointcept_ptv3_repo": str(args.repo.resolve(strict=True)),
             "pointcept_ptv3_commit": POINTCEPT_PTV3_PIN}
    api = pointcept_api(paths)
    source = api.get_preset(args.preset).weights
    if args.existing_weight:
        weight = args.existing_weight.resolve(strict=True)
        if sha256(weight) != source.sha256:
            parser.error(f"{weight} differs from the official {args.preset} digest")
    else:
        resources = (args.workspace / "resources/pointcept").resolve()
        if not resources.is_relative_to(Path("/home/jovyan/zzx")):
            parser.error("Pointcept download caches must resolve under /home/jovyan/zzx")
        os.environ.update(PTV3_CACHE=str(resources / "verify"), HF_HOME=str(resources / "hf"),
                          HF_HUB_CACHE=str(resources / "hf/hub"))
        weight = importlib.import_module("point_transformer_v3.weights").fetch(source)
    paths[f"{args.preset}_weight"] = str(weight.resolve(strict=True))
    print(json.dumps({"paths": paths, "revision": source.revision, "sha256": source.sha256}, indent=2))


if __name__ == "__main__":
    main()
