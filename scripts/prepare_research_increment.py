"""Combine registered r03 and r04 definitions for one deduplicated preview or new run."""
import argparse
import json
from pathlib import Path

from pointcloud_lab.campaign import ROOT
from pointcloud_lab.common import read_json


HISTORICAL_PARENTS = ("p_asym", "p_center", "p_offset")


def build_plan(permit_parent_training=()):
    configs = ROOT / "configs" / "training"
    first = read_json(configs / "research_continuation_r03.json")
    second = read_json(configs / "research_methods_r04.json")
    return dict(first, stages=[*first["stages"], *second["stages"]], validation_frames=6019,
                require_reused_training=[method for method in HISTORICAL_PARENTS
                                         if method not in permit_parent_training])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--permit-parent-training", choices=HISTORICAL_PARENTS, action="append", default=[],
                        help="Allow a deliberate new training run for this historical parent")
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(build_plan(args.permit_parent_training), indent=2) + "\n")


if __name__ == "__main__":
    main()
