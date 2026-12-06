"""Check official SemanticKITTI and SemanticSTF layouts without touching training state."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import semantic_kitti as sk, semanticstf as stf
from .sensor_profile import SEMANTICSTF


def stf_inventory(root, splits, contents=False):
    from PIL import Image

    cameras, hw = stf.calibration(root)
    rows = {}
    for split in splits:
        counts = Counter()
        errors = []
        names = stf.manifest(root, split)
        for token, weather in names.items():
            folder = root / split
            scan, label, rgb = (folder / relative for relative in
                               (f"velodyne/{token}.bin", f"labels/{token}.label", f"images/{token}.png"))
            try:
                size = scan.stat().st_size
                raw_points, remainder = divmod(size, 4 * SEMANTICSTF.point_columns)
                if not raw_points or remainder or label.stat().st_size != 4 * raw_points:
                    raise ValueError("point records and labels must have equal nonzero counts")
                with Image.open(rgb) as image:
                    if image.size[::-1] != hw:
                        raise ValueError("image shape disagrees with calibration")
                    if contents:
                        image.verify()
                if contents:
                    points, labels = stf.raw_scan(root, token, split)
                    from .geometry import project
                    _, visible = project(points[:, :3], cameras[SEMANTICSTF.front], hw)
                    counts["geometry_visible_points"] += int(visible.sum())
                    counts["common9_points"] += int((stf.train_labels(labels, "common9") >= 0).sum())
                counts["valid_frames"] += 1
                counts["raw_points"] += raw_points
                counts[weather] += 1
            except (OSError, ValueError) as error:
                counts["failed_frames"] += 1
                if len(errors) < 8:
                    errors.append({"token": token, "error": str(error)})
        rows[split] = {"ready": len(names) == counts["valid_frames"] == stf.SPLITS[split]
                      and (split != "val" or set(names.values()) == set(stf.WEATHER)),
                      "official_count": stf.SPLITS[split], "manifest_count": len(names), **counts,
                      "examples": errors}
    return {"ready": all(row["ready"] for row in rows.values()),
            "camera": SEMANTICSTF.front, "content_verified": contents, "splits": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("semantickitti", "semanticstf"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--color-root", type=Path)
    parser.add_argument("--split", action="append", choices=("train", "val", "test"))
    parser.add_argument("--contents", action="store_true", help="Decode STF point labels and verify images")
    args = parser.parse_args()
    if (args.contents and args.dataset == "semantickitti"
            or args.color_root and args.dataset == "semanticstf"):
        parser.error("--contents is for STF; --color-root is for SemanticKITTI")
    root = args.root.resolve(strict=True)
    if args.dataset == "semantickitti":
        color = sk.sequences(args.color_root) if args.color_root else None
        result = sk.layout_inventory(root, color, args.split or tuple(sk.SPLITS))
    else:
        result = stf_inventory(root, args.split or tuple(stf.SPLITS), args.contents)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
