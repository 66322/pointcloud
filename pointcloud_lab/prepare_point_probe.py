"""Fetch and verify one Pointcept checkpoint using its official pinned preset."""
import argparse
import importlib
from pathlib import Path

from .common import read_json, replace_record, write_json
from .phase4_methods import POINTCEPT_PTV3_PIN, POINT_PROBE_PRESETS
from .point_foundation import pointcept_api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.json"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(POINT_PROBE_PRESETS.values()), required=True)
    args = parser.parse_args()
    paths = read_json(args.paths)
    paths.update(pointcept_ptv3_repo=str(args.repo.resolve(strict=True)), pointcept_ptv3_commit=POINTCEPT_PTV3_PIN)
    api = pointcept_api(paths)
    source = api.get_preset(args.preset).weights
    weight = importlib.import_module("point_transformer_v3.weights").fetch(source)
    paths[f"{args.preset}_weight"] = str(weight.resolve(strict=True))
    pending = args.paths.with_suffix(".json.tmp")
    write_json(pending, paths)
    replace_record(pending, args.paths)
    print(f"Prepared {args.preset} at {source.revision} (SHA-256 {source.sha256})")


if __name__ == "__main__":
    main()
