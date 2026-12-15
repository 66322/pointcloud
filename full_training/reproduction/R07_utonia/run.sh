#!/usr/bin/env bash
# R07 Utonia 官方下游复现入口。
#
# 只调用官方 Pointcept 的 scripts/train.sh（作者原生入口），不改官方代码、不改配置；
# 唯一例外是 ADAPT=accum 时直接调用官方 tools/train.py 并额外传
#   --options batch_size=32 gradient_accumulation_steps=2
# 用于每卡 32 帧 OOM 时的显存适配（有效更新数变化见 README §8，必须登记）。
#
# 用法：
#   POINTCEPT_ROOT=/path/to/Pointcept UTONIA_WEIGHT=/path/utonia_stagev2.pth \
#       bash run.sh lin
#   DRY_RUN=1 bash run.sh lin                  # 只打印将执行的命令
#   ADAPT=accum DRY_RUN=1 bash run.sh ft       # 打印梯度累积适配命令
#
# 环境变量：
#   POINTCEPT_ROOT  官方 Pointcept 检出（必须 clean 且等于 protocol.json 的 commit）
#   UTONIA_WEIGHT   预训练权重（primary: pretrain-utonia-v1m1-0-base_stagev2.pth）
#   EXP_NAME        实验名（默认 R07-<STAGE>），决定 exp/utonia/<EXP_NAME>
#   GPUS            卡数（默认 2）
#   ADAPT           none|accum（默认 none）
#   DRY_RUN         1 只打印
#   LOG_DIR         日志目录（默认本目录 logs）
set -euo pipefail

STAGE="${1:-}"
case "$STAGE" in
  lin|dec|ft|lin_nocolor|dec_nocolor|ft_nocolor|lin_nonormal|dec_nonormal|ft_nonormal) ;;
  *)
    echo "用法: bash run.sh <lin|dec|ft|lin_nocolor|dec_nocolor|ft_nocolor|lin_nonormal|dec_nonormal|ft_nonormal>" >&2
    exit 2
    ;;
esac

case "$STAGE" in
  lin)            CONFIG="semseg-utonia-v1m1-4a-nuscenes-lin" ;;
  dec)            CONFIG="semseg-utonia-v1m1-4b-nuscenes-dec" ;;
  ft)             CONFIG="semseg-utonia-v1m1-4c-nuscenes-ft" ;;
  lin_nocolor)    CONFIG="semseg-utonia-v1m1-4d-nuscenes-nocolor-lin" ;;
  dec_nocolor)    CONFIG="semseg-utonia-v1m1-4e-nuscenes-nocolor-dec" ;;
  ft_nocolor)     CONFIG="semseg-utonia-v1m1-4f-nuscenes-nocolor-ft" ;;
  lin_nonormal)   CONFIG="semseg-utonia-v1m1-4g-nuscenes-nonormal-lin" ;;
  dec_nonormal)   CONFIG="semseg-utonia-v1m1-4h-nuscenes-nonormal-dec" ;;
  ft_nonormal)    CONFIG="semseg-utonia-v1m1-4i-nuscenes-nonormal-ft" ;;
esac

HERE="$(cd "$(dirname "$0")" && pwd)"
EXP_NAME="${EXP_NAME:-R07-${STAGE}}"
GPUS="${GPUS:-2}"
ADAPT="${ADAPT:-none}"
LOG_DIR="${LOG_DIR:-${HERE}/logs}"
LOG="${LOG_DIR}/${STAGE}.log"

case "${ADAPT}" in
  none|accum) ;;
  *) echo "ADAPT 只能是 none 或 accum，收到 ${ADAPT}" >&2; exit 2 ;;
esac

: "${POINTCEPT_ROOT:?需要 POINTCEPT_ROOT 指向官方 Pointcept 检出}"
: "${UTONIA_WEIGHT:?需要 UTONIA_WEIGHT 指向预训练权重}"

if [ ! -d "${POINTCEPT_ROOT}/configs/utonia" ]; then
  echo "POINTCEPT_ROOT 下没有 configs/utonia：${POINTCEPT_ROOT}" >&2
  exit 3
fi
if [ ! -f "${POINTCEPT_ROOT}/configs/utonia/${CONFIG}.py" ]; then
  echo "缺少官方配置 configs/utonia/${CONFIG}.py" >&2
  exit 3
fi
if [ ! -f "${UTONIA_WEIGHT}" ]; then
  echo "权重不存在：${UTONIA_WEIGHT}" >&2
  exit 3
fi
if [ ! -d "${POINTCEPT_ROOT}/data/nuscenes" ]; then
  echo "警告：${POINTCEPT_ROOT}/data/nuscenes 不存在；官方配置 data_root='data/nuscenes' 是相对仓库根" >&2
  echo "      请自行建软链（本脚本不替你创建/移动数据）" >&2
fi
if [ -d "${POINTCEPT_ROOT}/data/nuscenes/info" ]; then
  for split in train val; do
    if [ ! -f "${POINTCEPT_ROOT}/data/nuscenes/info/nuscenes_infos_10sweeps_${split}.pkl" ]; then
      echo "警告：缺 info/nuscenes_infos_10sweeps_${split}.pkl（Utonia 数据类用 sweeps_max=10 命名）" >&2
    fi
  done
fi

mkdir -p "${LOG_DIR}"
# wandb：官方 default_runtime 默认 enable_wandb=True，无 wandb 账号时用环境变量关掉上报；
# 这不改变优化/数据/评测行为，属于环境适配。
export WANDB_MODE=disabled

echo "stage=${STAGE} config=${CONFIG} name=${EXP_NAME} gpus=${GPUS} adapt=${ADAPT}"
echo "weight=${UTONIA_WEIGHT}"
echo "log=${LOG}"

if [ "${ADAPT}" = "accum" ]; then
  # 每卡 32 帧 OOM 时：global batch 仍 64（32 global x 2 累积），但每卡前向 16 帧。
  CMD=(
    python "${POINTCEPT_ROOT}/tools/train.py"
    --config-file "${POINTCEPT_ROOT}/configs/utonia/${CONFIG}.py"
    --num-gpus "${GPUS}"
    --num-machines 1
    --machine-rank 0
    --dist-url auto
    --options "save_path=exp/utonia/${EXP_NAME}" "weight=${UTONIA_WEIGHT}"
              "batch_size=32" "gradient_accumulation_steps=2"
  )
else
  CMD=(sh "${POINTCEPT_ROOT}/scripts/train.sh"
       -m 1 -g "${GPUS}" -d utonia -c "${CONFIG}" -n "${EXP_NAME}" -w "${UTONIA_WEIGHT}")
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  printf 'DRY RUN: cd %s && ' "${POINTCEPT_ROOT}"
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

cd "${POINTCEPT_ROOT}"
"${CMD[@]}" 2>&1 | tee -a "${LOG}"

echo "训练结束；解析: python ${HERE}/collect.py --log ${LOG} --stage ${STAGE} --out ${HERE}/metrics.csv"
