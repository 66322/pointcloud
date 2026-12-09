"""Inspect pinned AnchorUp artifacts or load the author FreqFusion backend on the host."""
import argparse
import json
from pathlib import Path

from pointcloud_lab.common import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("anchorup", "freqfusion"))
    parser.add_argument("--paths", type=Path, required=True)
    args = parser.parse_args()
    paths = read_json(args.paths)
    if args.method == "anchorup":
        from pointcloud_lab.anchorup import ANCHORUP_COMMIT, ANCHORUP_WEIGHT_SHA256, anchorup_resources

        _, checkpoint = anchorup_resources(paths, initialize=True)
        result = {"source_commit": ANCHORUP_COMMIT, "weight_sha256": ANCHORUP_WEIGHT_SHA256,
                  "model_config": checkpoint["model_config"]}
        try:
            from pointcloud_lab.anchorup import load_anchorup

            load_anchorup(paths, initialize=True)
            result["strict_cpu_load"] = True
        except RuntimeError as error:
            result.update(strict_cpu_load=False, backend_error=str(error))
        ready = result["strict_cpu_load"]
    else:
        from pointcloud_lab.image_branch import load_freqfusion

        model, compiled = load_freqfusion(paths)
        result = {"source_commit": paths["freqfusion_commit"], "compiled_carafe_imported": compiled,
                  "frequency_parameters": sum(parameter.numel() for parameter in model.parameters())}
        ready = compiled
    result["cuda_smoke_validated"] = False
    print(json.dumps(result, indent=2))
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
