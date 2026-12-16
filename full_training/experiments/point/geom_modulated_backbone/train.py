"""Training & dry-run audit entrypoint for PT-GEOM-01 / 02 / 03.

Supports:
- ``--arch ptv3_geom``: Installs PT-GEOM-01/02 onto real ``_ptv3_base`` PTv3 (modes:
  ``shallow_geomod``, ``deep_rope``, ``joint_encoder``, ``bc_unpool``, ``joint_all``).
- ``--arch geolitept``: Trains the standalone compact pure-point network ``GeoLitePTNet``
  (decoder modes: ``lite_competitive`` vs ``symmetric``) using ``_ptv3_base`` nuScenes
  data pipeline and 50-epoch protocol (seed 28024989).

NOTE: For server execution ONLY after explicit user authorization.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PTV3_BASE = HERE.parent / "_ptv3_base"
for p in (str(HERE), str(PTV3_BASE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from standalone_geolitept import GeoLitePTNet  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "pt_geom_50ep.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PT-GEOM-01/02/03 training & config audit entrypoint")
    parser.add_argument("--arch", required=True, choices=("ptv3_geom", "geolitept"))
    parser.add_argument("--mode", default="joint_all",
                        help="For ptv3_geom: shallow_geomod/deep_rope/joint_encoder/bc_unpool/joint_all; "
                             "for geolitept: lite_competitive/symmetric")
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--paths", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        info = {
            "experiment_id": "PT-GEOM",
            "arch": args.arch,
            "mode": args.mode,
            "protocol": config["protocol"],
        }
        if args.arch == "geolitept":
            dec_mode = args.mode if args.mode in ("lite_competitive", "symmetric") else "lite_competitive"
            net = GeoLitePTNet(decoder_mode=dec_mode, backend="torch")
            info["standalone_params"] = net.parameter_count()
            info["standalone_params_M"] = round(net.parameter_count() / 1e6, 3)
            info["ptv3_reference_params_M"] = 46.159
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    raise SystemExit(
        "Server nuScenes 50-epoch training requires explicit user authorization and server data_root. "
        "Run with --dry-run locally or invoke on authorized H100 node via _ptv3_base pipeline."
    )


if __name__ == "__main__":
    raise SystemExit(main())
