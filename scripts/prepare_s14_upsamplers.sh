#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/prepare_s14_upsamplers.sh {dinov2|uplift|jafar|loftup}" >&2
  exit 2
fi
name="$1"
repo_url=""
pin=""
case "$name" in
  dinov2)
    url=https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors
    sha=04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081
    suffix=safetensors
    ;;
  uplift)
    repo_url=https://github.com/mwalmer-umd/UPLiFT.git
    pin=e58d213d79c125d5cceaa7af0fefb6a94677bf55
    url=https://huggingface.co/UPLiFT-upsampler/uplift_dinov2-s14/resolve/main/uplift_dinov2-s14.safetensors
    sha=eb6ecab99ec684c5dff3a9319f9a5811755c45b59b1ad74f513b762404467031
    suffix=safetensors
    ;;
  jafar)
    repo_url=https://github.com/PaulCouairon/JAFAR.git
    pin=25321a2def9b00d06a8a8794ca0a799dcfd18d86
    url=https://github.com/PaulCouairon/JAFAR/releases/download/Weights/vit_small_patch14_dinov2.lvd142m.pth
    sha=139e683d1aadf9ad5a15e33e0908df1ae3e1bf338f21468b8430526723cb7e3
    suffix=pth
    ;;
  loftup)
    repo_url=https://github.com/andrehuang/loftup.git
    pin=0751a9b3cf7d5d4d1be181abc6f44fe3f43c77d8
    url=https://huggingface.co/haiwen/loftup-dinov2s/resolve/main/pytorch_model.bin
    sha=715d71f171ecaa557bf2f1b6f317b1285805f738aae84a3cd52b1a2d92f0d867
    suffix=pth
    ;;
  *) echo "Unknown S/14 resource: $name" >&2; exit 2 ;;
esac
test -f configs/paths.local.json
mkdir -p external/s14
repo="$PWD/external/s14/$name"
weight="$PWD/external/s14/$name-s14.$suffix"
if [[ -n "$repo_url" ]]; then
  if [[ ! -d "$repo/.git" ]]; then
    git clone "$repo_url" "$repo"
    git -C "$repo" switch --detach "$pin"
  fi
  if [[ "$(git -C "$repo" rev-parse HEAD)" != "$pin" || -n "$(git -C "$repo" status --porcelain)" ]]; then
    echo "Existing checkout does not match clean pin $pin: $repo" >&2
    exit 1
  fi
fi
if [[ ! -f "$weight" ]]; then
  pending="$(mktemp "$weight.XXXXXX")"
  trap 'rm -f -- "$pending"' EXIT
  curl -fLsS --retry 3 -o "$pending" "$url"
  printf '%s  %s\n' "$sha" "$pending" | sha256sum --check --quiet
  mv -- "$pending" "$weight"
fi
printf '%s  %s\n' "$sha" "$weight" | sha256sum --check --quiet
python - "$name" "$repo" "$pin" "$weight" <<'PY'
import json
from pathlib import Path
import sys

name, repo, pin, weight = sys.argv[1:]
target = Path("configs/paths.local.json")
data = json.loads(target.read_text(encoding="utf-8"))
data[f"{name}_s14_weight"] = weight
if pin:
    data.update({f"{name}_repo": repo, f"{name}_commit": pin})
temp = target.with_suffix(".json.tmp")
temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
temp.replace(target)
PY
