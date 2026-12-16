"""Training & dry-run audit entrypoint for FUSE-SPATIAL-01 & FUSE-QUAL-02.

NOTE: For server execution ONLY after explicit user authorization.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from spatial_fusion import FUSION_ARMS, ProtectedSpatialFusionModule  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "protected_spatial_fusion_50ep.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="FUSE-SPATIAL-01 & FUSE-QUAL-02 training entrypoint")
    parser.add_argument("--arm", required=True, choices=FUSION_ARMS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--freeze-point-backbone", action="store_true")
    parser.add_argument("--use-amd", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        mod = ProtectedSpatialFusionModule(arm=args.arm, backend="torch")
        report = {
            "experiment_id": "FUSE-SPATIAL-01-QUAL-02",
            "arm": args.arm,
            "fusion_module_params": int(sum(p.numel() for p in mod.parameters())),
            "freeze_point_backbone": bool(args.freeze_point_backbone),
            "use_amd": bool(args.use_amd),
            "protocol": config["protocol"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    raise SystemExit("Server 50-epoch multimodal training requires explicit user authorization.")


if __name__ == "__main__":
    raise SystemExit(main())
