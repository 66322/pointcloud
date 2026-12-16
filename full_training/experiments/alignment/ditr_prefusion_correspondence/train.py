"""Training & dry-run audit entrypoint for ALIGN-CORR-01 / 02 (full 4-stage DITR).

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

from correspondence import CORR_MODES, PreFusionRegionalMatcher  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "prefusion_correspondence_50ep.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ALIGN-CORR-01/02 pre-fusion correspondence training")
    parser.add_argument("--mode", required=True, choices=CORR_MODES)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        matcher = PreFusionRegionalMatcher(point_channels=32, image_channels=1024, query_dim=32, mode=args.mode)
        report = {
            "experiment_id": "ALIGN-CORR-01-02",
            "mode": args.mode,
            "matcher_trainable_params": int(sum(p.numel() for p in matcher.parameters())),
            "protocol": config["protocol"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    raise SystemExit("Server DITR 50-epoch training requires explicit user authorization.")


if __name__ == "__main__":
    raise SystemExit(main())
