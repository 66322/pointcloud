#!/usr/bin/env bash
# Five variants evaluated together so the original-point intersection is computed in memory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-python}"
PATHS="${PATHS:-$REPO/configs/paths.local.json}"
OUT_ROOT="${OUT_ROOT:-$HERE/runs}"

case "${1:-}" in
  prepare)
    shift
    exec "$PY" "$HERE/prepare.py" --paths "$PATHS" --out "$OUT_ROOT/prepare" "$@"
    ;;
  eval)
    condition="${2:-clean}"
    gpu="${3:-0}"
    if [ "$#" -ge 3 ]; then shift 3; else shift "$#"; fi
    args=(--paths "$PATHS" --condition "$condition" --gpu "$gpu" --out "$OUT_ROOT/$condition")
    [ -z "${A01_WEIGHT:-}" ] || args+=(--weight "$A01_WEIGHT")
    exec "$PY" "$HERE/evaluate.py" "${args[@]}" "$@"
    ;;
  *)
    echo "Usage: $0 {prepare [--dry-run]|eval [clean|yaw_m3|yaw_p3|blur|only_front] [gpu] [--limit N]}" >&2
    exit 2
    ;;
esac
