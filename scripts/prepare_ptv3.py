"""Write a standalone 50-epoch PTv3 plan using the registered full-budget arm."""
import argparse
from pathlib import Path
import json

from pointcloud_lab.common import read_json


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs/training/phase5_heterogeneous_suite.json"
STAGE = "STAGE2-PT-01-FULL-PTV3"


def solo_plan():
    suite = read_json(SUITE)
    full = next(stage for stage in suite["stages"] if stage["id"] == "STAGE2-PT-01-FULL")
    if full["epochs"] != 50 or full["pairs"].get("autonomy_lite_only") != "b9_fresh_lidar":
        raise ValueError("The registered full-budget PTv3 arm has changed")
    solo = dict(full, id=STAGE, protocol_id="autonomous_ptv3_scratch_50ep",
                pairs={"b9_fresh_lidar": "b9_fresh_lidar"}, require_complete_pairs=False)
    return dict(suite, stages=[solo])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    payload = solo_plan()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{args.out}: {STAGE}, b9_fresh_lidar, 50 epochs")


if __name__ == "__main__":
    main()
