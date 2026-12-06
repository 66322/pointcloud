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
    url=https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/4610ca143709d58a633b6397a74412c2c3842454/model.safetensors
    sha=04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081
    suffix=safetensors
    ;;
  uplift)
    repo_url=https://github.com/mwalmer-umd/UPLiFT.git
    pin=e58d213d79c125d5cceaa7af0fefb6a94677bf55
    url=https://huggingface.co/UPLiFT-upsampler/uplift_dinov2-s14/resolve/ed577d64dcebb305592e58141a048e56f2add48e/uplift_dinov2-s14.safetensors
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
    url=https://huggingface.co/haiwen/loftup-dinov2s/resolve/bee2049195b60005ea4ec74fb65fcdc28daf0ba9/pytorch_model.bin
    sha=715d71f171ecaa557bf2f1b6f317b1285805f738aae84a3cd52b1a2d92f0d867
    suffix=pth
    ;;
  *) echo "Unknown S/14 resource: $name" >&2; exit 2 ;;
esac
project="$(realpath -m -- "${POINTCLOUD_PROJECT_ROOT:-/home/jovyan/zzx/pointcloud}")"
if [[ "$project" != /home/jovyan/zzx/* || ! -d "$project" ]]; then
  echo "Expected an existing project root under /home/jovyan/zzx" >&2
  exit 2
fi
repo="$(realpath -m -- "$project/workspace/third_party/s14/$name")"
weights="$(realpath -m -- "$project/workspace/resources/s14")"
if [[ "$repo" != "$project/workspace/third_party/s14/$name" ||
      "$weights" != "$project/workspace/resources/s14" ]]; then
  echo "S/14 destinations must resolve inside the project workspace" >&2
  exit 2
fi
mkdir -p -- "$weights"
weight="$weights/$name-s14.$suffix"
if [[ -L "$weight" ]]; then
  echo "Register the verified existing weight path separately: $weight" >&2
  exit 2
fi
export GIT_OPTIONAL_LOCKS=0
if [[ -n "$repo_url" ]]; then
  if [[ ! -e "$repo" ]]; then
    mkdir -p -- "$(dirname -- "$repo")"
    git clone "$repo_url" "$repo"
    git -C "$repo" switch --detach "$pin"
  fi
  if [[ "$(git -C "$repo" rev-parse --show-toplevel)" != "$repo" ||
        "$(git -C "$repo" rev-parse HEAD)" != "$pin" || -n "$(git -C "$repo" status --porcelain)" ]]; then
    echo "Existing checkout does not match clean pin $pin: $repo" >&2
    exit 1
  fi
fi
if [[ ! -f "$weight" ]]; then
  pending="$(mktemp "$weight.XXXXXX")"
  trap 'rm -f -- "$pending"' EXIT
  curl -fLsS --retry 3 -o "$pending" "$url"
  printf '%s  %s\n' "$sha" "$pending" | sha256sum --check --quiet
  ln -- "$pending" "$weight" || test -f "$weight"
fi
printf '%s  %s\n' "$sha" "$weight" | sha256sum --check --quiet
python - "$name" "$repo" "$pin" "$weight" <<'PY'
import json
import sys

name, repo, pin, weight = sys.argv[1:]
resources = {f"{name}_s14_weight": weight}
if pin:
    resources.update({f"{name}_repo": repo, f"{name}_commit": pin})
print(json.dumps(resources, indent=2))
PY
