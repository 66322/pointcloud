"""Verify the pinned LitePT-S source and, optionally, its public nuScenes checkpoint."""
import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path

from pointcloud_lab.common import sha256
from pointcloud_lab.point_backbones import LITEPT_COMMIT, litept_source


OFFICIAL_CONFIG = "configs/nuscenes/semseg-litept-small-v1m1.py"
CONFIG_SHA256 = "9cf4aafc4955cb3356b9ff124fd325a142148a52cd37d113620a47b7a9ca826b"
WEIGHT_REVISION = "a8e76e92efbb2061639f5c683968bc5d248ee002"
WEIGHT_BYTES = 152723619
WEIGHT_SHA256 = "95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30"


def resources(repo, weight=None):
    source = litept_source({"litept_repo": repo, "litept_commit": LITEPT_COMMIT})
    config = (source / OFFICIAL_CONFIG).read_bytes().replace(b"\r\n", b"\n")
    if hash_bytes(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("LitePT nuScenes config differs from the official pinned file")
    result = {"source": str(source), "commit": LITEPT_COMMIT, "official_config": OFFICIAL_CONFIG,
              "config_sha256": CONFIG_SHA256, "source_license": "MIT", "author_weight_required_for_training": False}
    if weight is not None:
        weight = Path(weight)
        if weight.stat().st_size != WEIGHT_BYTES or sha256(weight) != WEIGHT_SHA256:
            raise ValueError("Author LitePT-S nuScenes checkpoint differs from its published LFS identity")
        result["official_eval_checkpoint"] = {"revision": WEIGHT_REVISION, "bytes": WEIGHT_BYTES, "sha256": WEIGHT_SHA256}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--author-weight", type=Path, help="Optional. Use only for the separate author weight reference.")
    args = parser.parse_args()
    print(json.dumps(resources(args.repo, args.author_weight), indent=2))


if __name__ == "__main__":
    main()
