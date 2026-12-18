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
GPUS="${GPUS:-0}"
STALE_AFTER_MINUTES="${STALE_AFTER_MINUTES:-60}"

read -r -a GPU_ARGS <<< "${GPUS}"
EXTRA=()
if [[ -n "${FUSION_FROM:-}" ]]; then EXTRA+=(--fusion-from "$FUSION_FROM"); fi
if (( $# )); then EXTRA+=(--include "$@"); fi
case "${ACTION}" in
  preflight)
    python experiments/image/_rgb_base/preflight.py --paths "$PATHS" --gpu "${GPU_ARGS[0]}"
    ;;
  retry-rgb)
    # 原批次有调度器时只等锁。待其退出后再核对两个共用入口的最终状态。
    source_batch="${BATCH%/}"
    if [[ ! -f "$source_batch/paths.effective.json" || ! -f "$source_batch/.launch.lock" ]]; then
      echo "找不到原批次配置或调度锁，请检查 BATCH=$source_batch" >&2
      exit 1
    fi
    exec 9>>"$source_batch/.launch.lock"
    echo "[wait] 等待原批次释放调度锁，等待期间不占 GPU：$source_batch"
    flock -x 9
    jobs=()
    for name in rgb-_rgb_base rgb-rgb_feature_variants-semantic_detail; do
      out="$source_batch/$name"
      if [[ -f "$out/status.json" && ! -e "$out/first_step.json" && ! -e "$out/model" ]] &&
          grep -Fq "NameError: name 'offline_env' is not defined" "$out/status.json"; then
        jobs+=("$name" "$name-eval")
      fi
    done
    if (( ! ${#jobs[@]} )); then
      echo "[skip] 没有因 offline_env 在首步前失败的 RGB 任务"
      exit 0
    fi
    echo "[retry] ${source_batch}_rgb_retry：${jobs[*]}"
    PATHS="$source_batch/paths.effective.json" BATCH="${source_batch}_rgb_retry" \
      bash "$HERE/run_core_batch.sh" run "${jobs[@]}"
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
    echo "用法：bash scripts/run_core_batch.sh {plan|preflight|run|status|collect|retry-rgb} [任务名或通配符 ...]" >&2
    echo "环境变量：BATCH PATHS GPUS FUSION_FROM STALE_AFTER_MINUTES" >&2
    exit 2
    ;;
esac
