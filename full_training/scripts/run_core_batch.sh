#!/usr/bin/env bash
# 小规模核心实验队列。
#
# 5 次新训练。D0/F0 读取上一批最佳权重，只做三条件补评。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FULL_TRAINING="$(cd "${HERE}/.." && pwd)"
cd "${FULL_TRAINING}"

ACTION="${1:-plan}"
if (( $# )); then shift; fi
BATCH="${BATCH:-/home/jovyan/zzx/pointcloud/runs/full_training/20261218_core}"
if [[ -z "${PATHS:-}" ]]; then
  PATHS=configs/paths.local.json
  if [[ ! -f "$PATHS" ]]; then PATHS=../configs/paths.local.json; fi
fi
GPUS="${GPUS:-0 1}"
STALE_AFTER_MINUTES="${STALE_AFTER_MINUTES:-60}"

read -r -a GPU_ARGS <<< "${GPUS}"
EXTRA=()
if [[ -n "${FUSION_FROM:-}" ]]; then EXTRA+=(--fusion-from "$FUSION_FROM"); fi
if (( $# )); then EXTRA+=(--include "$@"); fi
case "${ACTION}" in
  preflight)
    python experiments/image/_rgb_base/preflight.py --paths "$PATHS" --gpu "${GPU_ARGS[0]}"
    ;;
  plan|run|status)
    python scripts/launch_batch.py "${ACTION}" \
      --batch "${BATCH}" --paths "${PATHS}" --gpus "${GPU_ARGS[@]}" \
      --profile core --stale-after-minutes "${STALE_AFTER_MINUTES}" "${EXTRA[@]}"
    ;;
  collect)
    python scripts/collect_core_results.py --batch "${BATCH}"
    ;;
  *)
    echo "用法：bash scripts/run_core_batch.sh {plan|preflight|run|status|collect} [任务名或通配符 ...]" >&2
    echo "环境变量：BATCH PATHS GPUS FUSION_FROM STALE_AFTER_MINUTES" >&2
    exit 2
    ;;
esac
