# 官方 PTv3 nuScenes 与项目纯点基线核验

## 官方 PTv3 已完成的复现结果

用户明确要求：选定论文不仅复评作者权重，还按原作者代码和完整训练方式复现，除硬件适配外尽量保持训练与评测协议。项目内部 Batch6、两轮、seed20261101 与官方复现分账。

PTv3 实际独立复现已经采用固定原生 Pointcept 代码（v1.5.1 基础 72a7993，服务器兼容提交 f3dc35d）、官方随机初始化、50轮、seed28024989、单 H800 全局 Batch12，作者公开四卡每卡3、全局12。保留官方训练配置及十组 TTA 精测。单卡每卡12与四卡每卡3即使全局一致，非同步 BN、Mix3D 局部组批、DDP采样及随机流仍可能不同；因此登记为**官方协议的单卡硬件适配复现**，不是逐细节等价的四卡复现。发布配置历史执行 Git SHA 未完全公开，不能声称完全重建作者环境。

北京时间 12-06 15:35:59 回执确认原协议完整复现终态。官方报告 80.30%，作者权重完整 TTA 80.31/87.24/94.63，自训最佳权重完整 TTA 80.62/86.63/94.73（mIoU/mAcc/OA）。自训 117,155 次有效更新，训练期 5 cm 采样验证最佳 78.17% 来自用户日志。同一自训权重的完整分片单组恒等增强成绩在现有回执未找到。 [配置与权重 SHA、逐类和预算](../../../../records/experiments/continuous_r01_window/README.md#2-官方基线独立协议)

进一步明确：作者最终公开成绩对应十组 TTA，必须用自训最佳权重进行同协议精测；作者训练期验证/选模与最终精测是不同阶段，并非每轮必须十组 TTA。必要时另对同一最佳 checkpoint 做项目普通评测，若已有训练期验证严格满足该普通协议可复用，否则单独补评。普通验证78.17%不能替代十 TTA 成绩。双评不是重新训练，也不是默认所有候选重复评测。新增完整论文复现（包括 DITR、LitePT、VINO 等候选）先与用户讨论获批准，不自动派发。

既有 b9_fresh_lidar 的 Batch6、2轮、单TTA 62.99% 属项目独立纯点筛选，非官方完整复现。下方原审计的四卡严格等价要求保留为差异分析，不要求实际改用四张卡；未来以用户授权 GPU0/1 的硬件适配方案为准。不改现有训练或重跑已完成任务。

## 原始点恢复与 OPR 待确认诊断

固定 DITR 和本次原生 PTv3 的正式完整分片评测先对原始扫描做 2.5 cm 初步采样，保留原标签及 inverse。之后按每次增强做 5 cm 测试分片，轮换每格代表点，用分片的 index 回到 2.5 cm 代表点域归并概率，最后按 inverse 恢复原始点。能共享最终预测的是同一初步 inverse 组。完整 5 cm 分片会依次覆盖格中的不同代表点；若独立做单次 5 cm 推理再回填，则需要另外定义其共享预测和点序。训练期的 5 cm 采样验证也单独登记。 [Pointcept 固定测试器](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/test.py) · [项目原点聚合](../../../../pointcloud_lab/calibration.py)

OPR 先做只读 CPU 采样审查。对同一帧顺序和原始标签取真实 2.5 cm inverse，并按实际恒等变换另建单次 5 cm 回填索引。累积每个组的原始点数、有效标签数、混合标签组数、组内非多数点数，以及边界、小目标、距离分层。用多数标签在每组共享预测下的 `Σ组内最大类计数 / Σ有效标签点数` 给出 OA 上限；该决策产生一份参考混淆和 mIoU，各类 IoU 的最优选择不必等同多数标签。已有匹配恒等与单次预测时再比较其实际 Δ，不需要训练。缺真实 nuScenes 标签/原点映射时以诊断设计交接，跨库单帧只能验证接口。如需新正式推理请求另列待讨论。

### OPR 真实数据 CPU 入口

在独立固定 DITR 源码与兼容环境下使用。入口只构造原作者验证集和变换，使用已登记的 6,019 帧索引：默认由 seed 20261101 选 24 个不同场景各一帧，也可用 `--tokens` 传入明确 token。真帧读取包括六路相机来保留原始几何视野，会发生实际 CPU/磁盘读取。先做单帧，适合低负载时再扩到 24 帧。`--instance-strata` 仅在官方框标注齐全时启用体积小于 1m³ 的辅助统计。

```bash
cd "$lab"
base=/home/jovyan/zzx/pointcloud
work="$base/workspace/tmp"
mkdir -p "$work"
paths="$base/runs/phase4_full_20261130_r01/paths.json"
CUDA_VISIBLE_DEVICES='' TMPDIR="$work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nice -n 15 ionice -c 3 python -B -m pointcloud_lab.opr_nuscenes --paths "$paths" --frames 1 \
  >"$work/opr_$(date -u +%Y%m%d_%H%M%S).json"
```

结果记录固定 DITR 提交、配置摘要、实际 token、scene、原点映射 SHA、完整分片覆盖、逐帧/逐场景/全局 16×16 混淆矩阵。完整分片（含 TTA）的共享约束用真实 2.5 cm inverse；单次恒等 5 cm 用相同代码的组合索引。统计以混淆矩阵求和后再算 IoU，使用原始距离 0–15/15–35/35+ 米、1 米密度格 ≤3/4–15/>15、同格多语义边界代理、small 类别及相机几何可见性。忽略标签不进分母。全局多数标签 OA 是每组共享输出的上限，参考 mIoU 是该规则产生的指标。完整分片与单次推理的真实 mIoU 不在这次 CPU 诊断中。Windows 已用冻结上游 `GridSample` 核对真实算法的合成索引；服务器完整真帧数据证据仍待执行。下一节保留手工复核路径。

### OPR 小样本手工复核

先使用固定 DITR 源码、同一 nuScenes token 和已授权路径，只跑 CPU 读帧和变换。原始点标签须是测试数据类返回的 `origin_segment`（项目 0–15，忽略为 -1）。从与本观察相同的初步变换得到 `inverse_25`；单次 5 cm 口径对这组代表点做同样的恒等几何增强、用作者 5 cm test voxelizer 的组映射 `inverse_50`，合成 `inverse_50[inverse_25]`。不要用从原始点直接取整的 5 cm 分组替代。这里单次 5 cm 表示每 5 cm 格只保留一个预测；模式 `test` 的组映射可用于在同一组选择一个预测，其返回的所有分片不用于此项单次比较。完整分片每个 2.5 cm 代表点可获得独立归并结果。

下面 Python 片段放在已经构造好固定验证 `dataset` 的 CPU 读帧入口。写入使用 `workspace/tmp` 内的独立目录，记录同一次初步抽样、帧 token、种子、配置摘要及 DITR HEAD。样本只做一个有限场景切片，首次确认实际 `test_crop`、原始 velodyne 点数与输出对应。源函数见 [DITR 测试数据流](https://github.com/RWTHVision/ditr/blob/f66d1dadb82e97ded7750567a043e4783305b01c/pointcept/datasets/defaults.py) 和项目的 [原点归并](../../../../pointcloud_lab/calibration.py)。

```python
from copy import deepcopy
from pathlib import Path
import numpy as np

np.random.seed(20261101)
sample = dataset.transform(dataset.get_data(index))  # 固定验证集，通过实际 LiDAR token 取 index
inverse_25 = sample.pop("inverse").reshape(-1)
labels = sample.pop("origin_segment").reshape(-1)
sample.pop("segment")
sample.pop("name")
assert len(inverse_25) == len(labels)
assert inverse_25.max() < len(sample["coord"])
# 先在构造验证配置时明确设置 test_cfg.aug_transform = [[]]。
assert len(dataset.aug_transform) == 1
identity = dataset.aug_transform[0](deepcopy(sample))
voxelizer = deepcopy(dataset.test_voxelize)
assert voxelizer.mode == "test" and float(voxelizer.grid_size) == 0.05
voxelizer.return_inverse = True
voxelizer(identity)
inverse_50 = identity["inverse"].reshape(-1)
assert inverse_50.shape == (len(sample["coord"]),)
out = Path(opr_sample_dir)
np.save(out / "labels.npy", labels, allow_pickle=False)
np.save(out / "inverse_25.npy", inverse_25, allow_pickle=False)
np.save(out / "inverse_50_composed.npy", inverse_50[inverse_25], allow_pickle=False)
```

```bash
# 从新 PR #3 检出运行；$frame 指上述独立目录，$token 指实际 LiDAR token。
for item in 'ditr_2p5_inverse:inverse_25' 'single_5cm_composed:inverse_50_composed'; do
  mapping="$(cut -d: -f1 <<< "$item")"
  file="$(cut -d: -f2 <<< "$item")"
  python -B -m pointcloud_lab.opr_diagnostic --mapping "$mapping" --token "$token" \
    --inverse "$frame/$file.npy" --labels "$frame/labels.npy"
done
```

对齐原点布尔 mask 后追加 `--stratum 'boundary=/…/boundary.npy'`、`small`、`far` 或 `sparse`。边界、小目标、距离和密度沿现有分层协议或预登记定义，取原始坐标和原点标签/实例来源，报有效点分母。全帧的多数标签 OA 是每组只给一个预测时的上限；分层使用全帧同一个多数决策和实际点子集。多数决策的 mIoU 为参考；跨帧合并混淆矩阵再算 mIoU。报告混合组比例、组内非多数点、真实错误、同权完整分片 vs 单次各自的受影响子集、推理与全链耗时。若主要误差发生在纯标签组、且完整分片下碰撞极少，优先改分类或几何；若真实误差集中于有足够支持的混合组，再评是否值得逐点恢复。无新增 GPU 推理或全量 I/O 授权时仅核代表帧和现存预测。

## 已完成 50 轮权重的恒等复评

从实现本入口的独立检出执行。默认读取连续窗口内正式训练/十组 TTA 的实际路径与身份，因此不需要手填权重位置。预览只核回执和文件存在；同一个自训权重的完整分片单组恒等在获准的独立 GPU 窗口执行，严格校验记录中的 SHA-256。保持原点 inverse、数据、点序及 6,019 帧，新增独立输出，与训练期间采样验证分开。

~~~bash
base=/home/jovyan/zzx/pointcloud
out="$base/runs/official_ptv3_identity_01"
python -B -m pointcloud_lab.official_ptv3_identity --out "$out"
# 仅在本评测获批且实际上一个项目 GPU 批次（例如 AB）终态后执行。
python -B -m pointcloud_lab.official_ptv3_identity --out "$out" --after "$prior" --gpu 0 --run
~~~

已完成的输出会拒绝重复运行；若中断，同配置身份和独立结果目录追加 `--resume`。该入口不会产生新训练。使用与官方运行一致的已验证解释器。生产结果仍待实际回执。

## 官方复现执行方案

以下为本次已完成复现的执行记录与命令。新比较优先复用已保存的官方与自训权重。

独立登记为 `PTV3-OFFICIAL-NUSCENES`。检验作者权重在本机原生评测下能否接近模型库的 **80.3%**，以及同一评测下单 H800 从零训练的差距。采用 Pointcept `v1.5.1`（`72a799353c568c29a3365c02a15129ebe7fe637a`）和同一作者发布归档的配置与 `model_best.pth`。归档未记录精确的训练源码 SHA。作者使用四卡、全局 Batch 12；本次单卡同样使用 Batch 12、50 轮及发布配置的 seed `28024989`。逐卡 BatchNorm、Mix3D 和随机流可能不同，比较结果应保留这一协议区别。 [源码](https://github.com/Pointcept/Pointcept/tree/72a799353c568c29a3365c02a15129ebe7fe637a) · [发布成绩](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/README.md) · [发布资产](https://huggingface.co/Pointcept/PointTransformerV3/tree/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base)

本地核对了发布配置、固定源码以及 checkpoint 的 Git LFS 指纹和文件头。权重记录 `epoch=48`，含 `state_dict`、优化器和调度器，带 `module.` 前缀。单卡官方测试器会处理此前缀并严格加载。旧版官方 OneCycleLR 仍用 `verbose`，优先复用项目现有 Torch 2.5.x/cu124 Conda 环境。官方 PTv3 需要 spconv、torch-scatter、FlashAttention，完整入口还会导入 Pointcept 的其他依赖。目标环境导入、严格重载、CUDA 与真实 Batch 12 须以服务器检查结果为准。 [官方加载器](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/test.py#L57)

### 准备与只读兼容性检查

获批后在服务器运行。先复用已下载的同版本源码、配置、权重和数据，可用下面的环境变量指定其绝对路径。只有对应资产缺失才获取。生成的 `train_config.py` 只移除训练完成后自动启动的 `PreciseEvaluator`，保留训练过程中的验证、按验证选优和每轮断点。两份正式 TTA 成绩都由独立的同一 `tools/test.py` 生成。

```bash
set -euo pipefail
conda activate pointcept-torch2.5.0-cu12.4
project=/home/jovyan/zzx/pointcloud
run="$project/runs/ptv3_official_nuscenes_r01"
pc=${POINTCEPT_ROOT:-/home/jovyan/zzx/Pointcept_ptv3_v1.5.1}
data=${NUSCENES_ROOT:-/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR}
cfg=${PTV3_CONFIG:-$run/author_config.py}
weight=${PTV3_WEIGHT:-$run/author_model_best.pth}
asset=https://huggingface.co/Pointcept/PointTransformerV3/resolve/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base
mkdir -p "$run"
if [[ ! -e "$pc/.git" ]]; then
  git clone --depth 1 --branch v1.5.1 https://github.com/Pointcept/Pointcept.git "$pc"
fi
test "$(git -C "$pc" rev-parse HEAD)" = 72a799353c568c29a3365c02a15129ebe7fe637a
test -z "$(git -C "$pc" status --porcelain --untracked-files=no)"
if [[ ! -s "$cfg" ]]; then
  curl -fL --retry 3 "$asset/config.py" -o "$cfg.part" && mv "$cfg.part" "$cfg"
fi
if [[ ! -s "$weight" ]]; then
  curl -fL --retry 3 "$asset/model/model_best.pth" -o "$weight.part" && mv "$weight.part" "$weight"
fi
printf '%s  %s\n' e76714dbd93b7eed2e436df0cc2041072d17b1225ef0fd9897283d47edb68804 "$cfg" \
  e2774d2fa1dd33e640a514afe0bd1e5af94eb08be19d08d1f9402f20dfd6db94 "$weight" | sha256sum -c -
cd "$pc"
export PYTHONPATH="$pc" PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES="" python - "$cfg" "$data" "$run/train_config.py" <<'PY'
import inspect
import sys
import torch
import flash_attn
import spconv.pytorch
import torch_scatter
from pointcept.datasets.nuscenes import NuScenesDataset
from pointcept.datasets import build_dataset
from pointcept.engines.test import TESTERS
from pointcept.engines.train import TRAINERS
from pointcept.utils.config import Config

cfg = Config.fromfile(sys.argv[1])
assert "verbose" in inspect.signature(torch.optim.lr_scheduler.OneCycleLR).parameters
assert (cfg.batch_size, cfg.epoch, cfg.seed, cfg.weight) == (12, 50, 28024989, None)
assert cfg.data.test.split == "val" and len(cfg.data.test.test_cfg.aug_transform) == 10
assert callable(flash_attn.flash_attn_varlen_qkvpacked_func)
for split, count in (("train", 28130), ("val", 6019)):
    ds = NuScenesDataset(split=split, data_root=sys.argv[2])
    assert len(ds) == count == len({row["lidar_token"] for row in ds.data_list})
    assert "gt_segment_path" in ds.data_list[0]
    frame = ds.get_data(0)
    assert len(frame["coord"]) == len(frame["segment"]) and (frame["segment"] >= 0).any()
    print(split, count, ds.get_data_name(0), len(frame["coord"]))
sample = build_dataset(dict(cfg.data.test, data_root=sys.argv[2]))[0]
assert sample["fragment_list"] and len(sample["inverse"]) == len(sample["origin_segment"])
print("Torch", torch.__version__, "CUDA build", torch.version.cuda)
print("Official engines", TRAINERS.get(cfg.train.type), TESTERS.get(cfg.test.type))
cfg.hooks = [hook for hook in cfg.hooks if hook["type"] != "PreciseEvaluator"]
cfg.dump(sys.argv[3])
PY
conda list --export >"$run/environment.txt"
```

已有 `info/nuscenes_infos_10sweeps_{train,val}.pkl` 与 `raw/` 的布局符合固定 Pointcept 读取契约。它使用单个 LiDAR keyframe、XYZ 和归一化强度，不读取 RGB。若预检仅发现根路径不同，先指向现有兼容目录。仅在已确认索引格式不兼容时另建索引目录。导入或 ABI 检查失败时，保留既有环境，单独克隆 Conda 环境修复缺少的依赖后再做真机检查。

### GPU 0 探针、从零训练与恢复，GPU 1 统一评测

等现有服务器任务自然结束，核对 Phase 4 前序已终态并获得执行授权。每次启动持有项目共用锁和单卡独占锁，任一卡有活动进程就拒绝。已有 Phase 4 维护诊断授权不涵盖这项 50 轮训练。以下命令在同一个 Bash 环境执行。

```bash
run_gpu() (
  set -euo pipefail
  gpu=$1
  shift
  [[ "$gpu" == 0 || "$gpu" == 1 ]]
  exec 8<>"$project/.gpu01.controller.lock"
  flock -sn 8
  exec 9<>"$project/.gpu${gpu}.diagnostic.lock"
  flock -xn 9
  python - "$project/runs/phase4_full_20261130_r01" <<'PY'
import json
from pathlib import Path
import sys

prior = Path(sys.argv[1])
status = json.loads((prior / "status.json").read_text())["status"]
jobs = json.loads((prior / "queue.json").read_text())["jobs"]
terminal = {"completed", "reused", "failed", "blocked"}
if status not in {"completed", "completed_with_failures", "failed"} or not jobs or any(
    job["status"] not in terminal for job in jobs
):
    raise SystemExit("Phase 4 has live or pending jobs")
PY
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  [[ -z "$active" ]] || { printf 'GPU %s is busy\n' "$gpu" >&2; exit 1; }
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader,nounits)
  [[ "$uuid" == GPU-* ]]
  exec env CUDA_VISIBLE_DEVICES="$uuid" "$@"
)
export -f run_gpu
export project
roots=("data.train.data_root=$data" "data.val.data_root=$data" "data.test.data_root=$data")

# 首次只跑 8 个真实 Batch 12，每步使用官方 DefaultTrainer.run_step。
mkdir "$run/batch12_probe"
run_gpu 0 python - "$run/train_config.py" "$run/batch12_probe" "${roots[@]}" <<'PY' | tee "$run/batch12_probe/console.log"
from itertools import islice
import sys
import torch
from pointcept.engines.defaults import default_config_parser, default_setup
from pointcept.engines.train import TRAINERS

options = dict(item.split("=", 1) for item in sys.argv[3:])
cfg = default_setup(default_config_parser(sys.argv[1], {**options, "save_path": sys.argv[2]}))
assert cfg.weight is None and cfg.batch_size_per_gpu == 12
trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
trainer.model.train()
torch.cuda.reset_peak_memory_stats()
initial_step = trainer.scheduler.last_epoch
step = 0
for step, batch in enumerate(islice(trainer.train_loader, 8), 1):
    trainer.comm_info["input_dict"] = batch
    trainer.run_step()
    loss = trainer.comm_info["model_output_dict"]["loss"].detach()
    assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
    print(f"step={step} input_points={len(batch['coord'])} loss={loss.item():.6f}", flush=True)
updates = trainer.scheduler.last_epoch - initial_step
assert step == 8 and updates > 0 and trainer.optimizer.state
gib = 1024**3
print(f"PASS updates={updates}/8 peak_alloc={torch.cuda.max_memory_allocated()/gib:.2f} GiB "
      f"peak_reserved={torch.cuda.max_memory_reserved()/gib:.2f} GiB "
      f"total={torch.cuda.get_device_properties(0).total_memory/gib:.2f} GiB")
PY

# 探针通过后，从零启动正式训练。GPU 1 可同时评测作者权重。
mkdir "$run/train" "$run/eval_author"
nohup bash -c 'run_gpu "$@"' _ 0 python -u tools/train.py --num-gpus 1 \
  --config-file "$run/train_config.py" --options "${roots[@]}" "save_path=$run/train" \
  </dev/null >"$run/train/console.log" 2>&1 &
echo "$!" >"$run/train/pid"

eval_weight() {
  local checkpoint=$1 out=$2
  test -s "$checkpoint"
  nohup bash -c 'run_gpu "$@"' _ 1 python -u tools/test.py --num-gpus 1 \
    --config-file "$cfg" --options "${roots[@]}" "weight=$checkpoint" "save_path=$out" \
    </dev/null >"$out/console.log" 2>&1 &
  echo "$!" >"$out/pid"
}
eval_weight "$weight" "$run/eval_author"
```

探针记录峰值和实际更新，八批通过只能确认所测输入，长训仍需观察后续大帧。若出现 OOM，保留日志，先复核显存占用和环境。确认为 Batch 12 单卡资源不足时另议 DDP，不更改 Batch 12，也不追加 Batch Size 对照。长训若中断，沿用同一次训练保存的官方配置和完整断点。完成 50 轮后，评价自行训练的 `model_best.pth`。以下两段分别对应中断和正常完成。

```bash
# 中断后复用已落盘的官方完整断点。
test -s "$run/train/model/model_last.pth"
nohup bash -c 'run_gpu "$@"' _ 0 python -u tools/train.py --num-gpus 1 \
  --config-file "$run/train/config.py" \
  --options resume=True "weight=$run/train/model/model_last.pth" \
  </dev/null >>"$run/train/console.log" 2>&1 &
echo "$!" >"$run/train/pid"
```

```bash
# 确认训练 50 轮结束、GPU 1 空闲后，在全新目录评测自行训练的最佳权重。
mkdir "$run/eval_scratch"
eval_weight "$run/train/model/model_best.pth" "$run/eval_scratch"
```

### 记录与比较

两次正式评测固定同一 Pointcept SHA、完整 6,019 帧 val、官方 16 类映射、seed 和五个尺度各带原版与翻转的十组 TTA。结果目录分开，避免官方测试器复用其他权重生成的 `*_pred.npy`。训练内逐轮验证用于选权重，最终表以官方测试器完整结果为准。分别列作者公布的 80.3%、作者权重实测和自行训练权重实测，后两项保留 16 类 IoU、mIoU、mAcc 和 allAcc。归档 `train.log` 的逐轮类指标使用训练内验证，作者 80.3% 的逐类 TTA 成绩暂无证据。将实际源码 SHA、有效配置、Conda 包版本、两个权重 SHA、显存与轻量结果同步 GitHub，权重和原点预测留在服务器。 [作者训练日志](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base/train.log) · [官方 TTA 与逐类指标](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/test.py#L152)

## 历史核验与项目内纯点对照

审计基准为项目 GitHub `main` 的 `c0bd4b35f120f1610190c6a9f4eda1e04feb2831`。本轮在本地读取源码、配置和已归档回执，检查 CPU 回归与队列展开。新的真实帧 CUDA、断点续跑和科研精度仍待验证。

## r01 训练入口与依赖验收

2026-12-03，复核开发基点 `3efd466a` 的正常入口和本地证据。

| 检查 | 现场代码与 CPU 证据 | 真实执行仍需核对 |
|---|---|---|
| `b9_fresh_lidar` 从零训练 | `STAGE2-PT-01` 可单选。从零分支跳过 DITR 初始权重，临时 DINO 壳抑制载权，随后去除视觉编码和投影。`configure_phase4_data` 设置 `with_images=False` 并移除图像变换及 Collect 字段。替身验证输入只含点字段、RGB 扰动无效、点主干非零梯度和语义头更新。 [训练](../../../../pointcloud_lab/train.py) · [纯点替身测试](../../../../tests/test_pure_point_execution.py) | 固定真实 nuScenes 数据配置、点标签映射和一帧 CUDA/AMP 更新。 |
| 计划及对照 | 两轮单臂 `STAGE2-PT-01__b9_fresh_lidar_{train,point_only}` 离线为一训一评，两轮使用一个恒等增强。`scripts.prepare_ptv3` 写入独立 `STAGE2-PT-01-FULL-PTV3`，50 轮同样一训一评，原静态 `STAGE2-PT-01-FULL` 的 PTv3/LitePT-S 配对继续保留。 [计划生成器](../../../../scripts/prepare_ptv3.py) · [实用入口](../../../NEXT_PHASE_EXECUTION_PLAN.md#50-epoch-充分训练) | 50 轮的评测继承生效配置。采用十视图 TTA 时显式覆盖，核对 `test_aug_count=10`。新训练继续统一 Batch 6。 |
| 严格重载及断点 | `load_full_state` 使用严格 state dict，独立末轮权重供 `evaluate` 加载。`training_checkpoint` 保存优化器、调度器、AMP、位置、实际更新与 RNG。CPU 使用与训练相同的保存／恢复函数，验证后续 loss、参数和优化器更新一致。 [断点](../../../../pointcloud_lab/training_checkpoint.py) · [评测](../../../../pointcloud_lab/evaluate.py) | 真实 CUDA 断点重启后检查同批输入、AMP 步进和严格原点复评。 |
| 纯点评测 | `point_only` 使用完整体素分片和原点 inverse，以 16 类混淆矩阵计分。几何分层从 RGB 文件头获取尺寸，模型推理不读取 RGB 像素。完全无图文件时采用 `--metrics-only --trained-run …` 路线取总体指标。 [原点评测实现](../../../../pointcloud_lab/calibration.py) · [覆盖分层](../../../../pointcloud_lab/het_coverage.py) | 报告真实 token 顺序、原点数、标签一致性、mIoU 与各类。单增强和十增强分别登记。 |
| `autonomy_lite_only` 与 C-Fast | `scripts.check_litept_resources` 实跑通过。作者 MIT 源码为 `436d04801c8151faebe66a1b2d368a9711e7e6aa`，官方 nuScenes 配置 SHA-256 `9cf4aafc4955cb3356b9ff124fd325a142148a52cd37d113620a47b7a9ca826b`。从零训练不加载作者分割权重。CPU 以接口替身验证四通道输入、72 通道点输出、点路更新及无图兜底。 [源码校验](../../../../scripts/check_litept_resources.py) · [加载器](../../../../pointcloud_lab/point_backbones.py) | 作者环境以 Torch 2.4.1/cu124 为参考，项目目标 Torch 2.5.1/cu124。需在隔离环境核对 Python/Torch/CUDA ABI、FlashAttention、spconv/cumm、torch-scatter 和 PointROPE（sm_90 扩展或作者纯 Torch 回退）。待真实前反向、AMP、重载及短训回执。 [依赖手册](../../../PROPOSAL_RUNBOOK.md#litept-算子检查与真实单帧冒烟) |

项目纯 PTv3 的完整训练与评测入口已经接通，状态 E。LitePT-S 实现随外部 CUDA ABI 资格放行，状态 D。当前 CPU 证据支持复用既有实现。这轮没有新增纯点评测成绩。官方 80.3% 仍作为下文协议对应的外部参照。

## 结论

`b9_fresh_lidar` 可以复用为**项目内从零训练的独立纯点 PTv3 基线**。它保留 PTv3 的点云编码器、解码器与语义头，从随机权重开始，训练和网络推理均不读取 RGB 像素、不加载 DITR 权重、不接入图像教师。标准分层评测为定义固定几何分组会读取图像头部尺寸。它与官方发布配置的网络规格一致，实际点算子来自固定 DITR 分支，训练更新数和评测协议也有实质差异。当前成绩只能以“项目纯点 PTv3，单 H800，Batch 6，项目协议”署名。

两轮路径已经接通，无需补模型代码。50 轮需要选择现有完整配对，或改用独立的单臂计划文件。后一种只需要配置级调整。如果登记为十视图 TTA，必须在独立评测中显式配置并核实十组变换。当前正常继承的 DITR 配置只有一个恒等几何增强。复用项目现有 nuScenes 数据是首选，先核验 split、token、原点顺序及标签，发现不兼容再单独重建索引。没有证据支持现在重跑全量预处理。

## 取证版本

- **公开分数的配置依据**为 Pointcept 发布的 `nuscenes-semseg-pt-v3m1-0-base/config.py`，归档 `5e25cfaf759289b03db1f90f143b3dc5172929d3`，本地下载 SHA-256 为 `e76714dbd93b7eed2e436df0cc2041072d17b1225ef0fd9897283d47edb68804`。作者表列 nuScenes 验证 mIoU **80.3%**、4 GPU、无额外数据。 [作者发布结果](https://huggingface.co/Pointcept/PointTransformerV3) · [归档训练配置](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base/config.py)
- **官方源码对照**采用 Pointcept `v1.5.1` 的 `72a799353c568c29a3365c02a15129ebe7fe637a`。用其模型、数据、DDP 配置解析和评测器解释归档参数，也核对了当前官方 main 的同名配置。归档配置未给出其训练时 Git SHA，历史 tag 对照不等于重建了 80.3% 的完整运行环境。 [固定配置](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/configs/nuscenes/semseg-pt-v3m1-0-base.py) · [当前官方入口](https://github.com/Pointcept/Pointcept/blob/main/configs/nuscenes/semseg-pt-v3m1-0-base.py) · [PTv3 作者仓库](https://github.com/Pointcept/PointTransformerV3)
- **项目源码与配置**使用 DITR `f66d1dadb82e97ded7750567a043e4783305b01c` 和 DINOv2-L 的发布配置。读取的 DITR 配置归档为 `0a84ac16213afb3ad7a922240e75c0aade84c446`，SHA-256 `2f642d2fd5bedea3e5123f70d3b87a2ae4fa996e06527c1a2fbf4a42c0bd19fe`。三组已有 clean 回执与该配置一致，`test_aug_count=1`。新的纯点任务仍要记录实际文件校验值和生效值。 [固定 DITR 源码](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c) · [DITR 作者资产](https://huggingface.co/rwthvision/ditr/tree/0a84ac16213afb3ad7a922240e75c0aade84c446/nuscenes/semseg-ptv3_dino-L)

## 逐项差异

“完全一致”用于已核对的字段或函数，“有合理差异”用于可明示并保留的项目口径。“可能影响精度”需作为协议差异解释。“必须修复”指当前路径会阻碍相应运行或导致报告口径错误，适用范围见表。细分证据见 [CSV](../../../../records/analyses/ptv3_official_parity.csv)。

| 项目 | Pointcept 发布配置 | 项目有效行为 | 判定 |
|---|---|---|---|
| 网络配置 | Embedding 4 输入，5 级编码、4 级解码，步幅 `2×4`。编码深度 `2/2/2/6/2`、通道 `32/64/128/256/512`、头 `2/4/8/16/32`。解码按配置次序深度 `2/2/2/2`、通道 `64/64/128/256`、头 `4/4/8/16`。各级 Patch 1024，线性头 `64→16` | 归档 DITR 配置的这些字段相同，也保留 PreNorm、MLP ratio 4、DropPath 0.3，以及关闭 RPE 的设置 | 完全一致 |
| 序列化与实现 | `z / z-trans / hilbert / hilbert-trans`，`shuffle_orders=True` | 同参数，`Point.serialization`、Embedding 和 `SerializedAttention` 的所核对函数 AST 一致。image 类的池化只在存在 `image_feat` 时额外处理图像，纯点替换的 Unpooling 保留 `proj_skip + proj(coarse)[inverse]` | 完全一致（列出的参数和点数据路径） |
| 点 Block | 对照 tag 的 `Block.forward` 末尾调用 `replace_feature` | DITR 显式接回 `replace_feature` 的返回值。多了可选 LayerScale 包装，当前 `init_values=None`，为 Identity。保持固定实现并记录差别，实际影响取决于 spconv 行为，未在 CUDA 上做逐层差分 | 可能影响精度 |
| 输入与原点 | 单个 LiDAR keyframe，变换前从 Nx5 读取 XYZ、强度除 255，忽略 ring，原始点数随帧变化 | 固定 DITR 数据类同样读取同字段。训练体素采样抽点，评测通过逆索引回到原点。运行时需核验逐帧原始点数与标签顺序，帧总数本身不足以确认 | 完全一致（读取及字段） |
| Sweep、划分与类别 | legacy `10sweeps` info 中保存历史 sweep，所核对的 `get_data` 只读取 keyframe。v1.0-trainval 的 train/val，16 类，忽略 `-1` | 同类 info 和读法，没有拼 10 帧。两个上游 `get_learning_map` AST 相同，项目固定 16×16 混淆矩阵使用同映射。冻结回执支持 train 28,130 / val 6,019 的规模，项目待运行资产的 token 与原点仍需核验 | 完全一致（数据契约），待核输入身份 |
| 点增强 | Z 旋转 `[-π,π]` 概率 .5，缩放 `[.9,1.1]`，翻转 .5，Jitter σ=.005、clip=.02 | 删除图像变换后点变换参数对齐。项目按 seed、epoch、row 派生各样本增强随机数，使用配对采样/CUDA 随机状态。两种协议不要求逐样本增强抽样相同 | 有合理差异（随机流） |
| Mix3D | 概率 .8，按 DDP 每 rank 的 3 帧批次重写 offset | 同概率。单卡每批 6 帧，混合组成不同，`PairedCollator` 用独立可复现随机流 | 可能影响精度 |
| GridSample | FNV，训练 0.05 m，评测先 0.025 m 保留 inverse，再按 0.05 m 构造分片 | 体素尺寸、模式与点字段同源。先核验输入点序及每帧分片/逆映射，再宣称真实验证协议匹配 | 完全一致（配置） |
| Loss 与 Optimizer | CE + Lovász 各权重 1、ignore=-1。AdamW 峰值 LR .002、Block .0002、WD .005 | 配置匹配。项目额外用 `img_enc` 前缀归类低 LR，纯点状态中图像编码器无参数 | 完全一致（纯点参数组） |
| Scheduler | OneCycleLR，`pct_start=.04`、cosine、`div_factor=10`、`final_div_factor=100`。成功更新才步进 | 相同规则，按本次 `len(loader) × epochs` 建立总步数。由于 batch 与总尝试数不同，LR 随数据进度的有效轨迹不等价 | 可能影响精度 |
| Batch | 全局 12，四卡 DDP 单卡 3，`sync_bn=False`，无累积 | 每任务单卡且全局 6，默认无累积。两项任务双卡并行时各自仍为 6 | 可能影响精度 |
| Epoch 与更新 | 50 轮。在 28,130 帧、DDP 4 卡且 DataLoader drop-last 的条件下，名义 2,344 次/轮，117,200 次尝试。公开分数未提供成功计数 | 同帧数时 4,688 次/轮，2 轮 9,376 次、50 轮 234,400 次尝试，训练回执另计成功与 AMP 跳过。两种协议名义都是每轮 28,128 个帧输入 | 可能影响精度 |
| 初始化、AMP、Flash | 无初始权重，seed 28024989，AMP 和 FlashAttention 启用 | 无点权重、无蒸馏，seed 20261101，AMP/Flash 开关对齐。构建临时 DINO 壳与训练随机流会改变初始化抽样。需记录 Torch/CUDA/spconv/FlashAttention 版本与实际核实现 | 可能影响精度 |
| 原点逆映射和指标 | `SemSegTester` 在分片 index 位累加 softmax，回到原始点集。按 16 类累计交并集后计算 mIoU | `original_point_scores` 累计分片、按 inverse 回原点。`stream_tta_metrics` / `stream_nuscenes` 按 16 类累加混淆矩阵，排除 ignore。全量对照要报 fixed16 mIoU、各类支持及混淆矩阵 | 完全一致（指标定义），真实点对齐待核 |
| TTA | 五尺度 .9/.95/1/1.05/1.1 各用原版及确定性翻转，共 10 组 | 2 轮强制单增强 `[[]]`。50 轮的开关只是继承配置，当前归档 DITR 只设 1 组零角旋转。两者都保留完整分片 | **必须修复**（若登记十组 TTA），使用独立评测覆盖并核对 `test_aug_count=10` |
| 验证选权重 | `eval_epoch=50`，`PreciseEvaluator(test_last=False)` 选择 `model_best` 做精测 | 项目训练不做内部逐轮选优，严格读末轮 `model_last.pth`。需保留选模差别，匹配官方需独立受控复现 | 可能影响精度 |
| 50 轮单臂入口 | 独立 PTv3 配置 | `STAGE2-PT-01-FULL` 要完整 PTv3/LitePT 配对。只指定 `b9_fresh_lidar` 的离线展开已拒绝 | **必须修复**（若单独充分训练），仅用隔离计划拆出单臂 |

[官方模型](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py) · [DITR 模型目录](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c/pointcept/models/point_transformer_v3) · [官方 legacy 数据类](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/datasets/nuscenes.py) · [官方 DDP Batch 定义](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/defaults.py#L134) · [训练循环](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/train.py) · [精测钩子](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/hooks/evaluator.py)

## 从训练到评测的实际入口

1. [两轮训练协议](../../../../configs/training/phase5_autonomous_training.json) 定义 seed 20261101、Batch 6、Workers 16、Prefetch 2、峰值 LR .002 与 Block 比率 .1。训练与评测依赖由 [Phase 5 suite](../../../../configs/training/phase5_heterogeneous_suite.json) 的 `STAGE2-PT-01`、`STAGE2-PT-01-FULL` 及 [het_training_jobs](../../../../pointcloud_lab/phase4_campaign.py#L330) 建立。命令经 `pointcloud_lab.campaign` 下发到 `pointcloud_lab.train`、`pointcloud_lab.evaluate`。
2. [train.main](../../../../pointcloud_lab/train.py#L158) 计算 `read_rgb=False`，绕过解码缓存。`FRESH_POINT_METHODS` 跳过 DITR 初始 state dict。构造期间的 `checkpoint_only_dino_init` 抑制 DINO 权重拉取。`b9_lidar_only` 是继承权重对照，蒸馏变体有教师，均有独立初始化身份。固定 DITR 配置与导入环境仍是本基线的执行依赖。
3. [configure_phase4_data](../../../../pointcloud_lab/phase4_data.py#L26) 关闭 `with_images` 并移除相关变换和收集字段。[install_multimodal](../../../../pointcloud_lab/phase4_multimodal.py#L192) 将实际 DINO 模块与各级视觉投影换成 Identity，解码使用 [point_only_unpool](../../../../pointcloud_lab/proposal_model.py#L306)。[run_point_backbone](../../../../pointcloud_lab/training_models.py#L90) 以 `coord/grid_coord/feat/offset` 执行原有点云 Embedding、Encoder、Decoder，保留原语义头与联合分割损失。
4. [train checkpoint](../../../../pointcloud_lab/train.py#L267) 更新同一任务的 `model/model_resume.pth`，恢复时严格加载模型以及 optimizer、scheduler、scaler、epoch/batch、计数及 RNG。完成会单独写 `model/model_last.pth` 供评测。Suite 对纯点训练启用 split checkpoint、权重保护和 optimizer 保留。[evaluate.main](../../../../pointcloud_lab/evaluate.py#L340) 用同方法重建再严格读终态权重。真实 CUDA 上的同断点续跑和首评另行验证。
5. Suite 的 `point_only` 同时报告固定可见性分层。[nuscenes_frame](../../../../pointcloud_lab/het_coverage.py#L123) 读取图像头部尺寸构建参考几何，不解码 RGB 像素，也不将图像交给模型。完全无图像文件的总体指标可走 `pointcloud_lab.evaluate --metrics-only --trained-run …`，省略 `--het-condition`，由 [stream_tta_metrics](../../../../pointcloud_lab/calibration.py#L140) 在原点计算。落盘时分别登记总体口径与固定几何分层口径。

## 数据资格与官方 80.3% 的使用范围

- 运行前对已存在的 legacy info 和原始数据核验 v1.0-trainval、train/val 唯一 token，期望规模 28,130/6,019，记录 token 集合及顺序哈希。按每帧核对 LiDAR 二进制大小为 5×float32 的整数倍且点数等于标签字节数。抽查跨场景原点文件和标签映射，确认训练正标签与评测 inverse 一致。不同实现的 loader 内部顺序允许有差异，复用预测时逐帧点序必须一致。已经符合时复用原文件。若 info 缺失、split 或字段不符，才在独立目录按 legacy 脚本补导出。原始数据与 Phase 4 路径维持现状。 [官方旧版导出脚本](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_info.py)
- 可以将 80.3% 与项目成绩列在同一外部参照表，明确同数据集、纯点 XYZI、16 类 mIoU、同 PTv3 架构规格。50 轮数相同也可列明。Batch、更新预算、随机性、稀疏特征实现、TTA 和 checkpoint 取法不同。两轮是可靠性初筛，50 轮是项目充分预算，不能用任何一者与 80.3% 的差值归因 PTv3 实现、融合或项目优化。
- 若后续要声明官方协议复现，另立受控条目，固定作者源码和执行环境，核对数据、4-rank 的每 rank Batch 3、实际更新预算、seed、十组 TTA、选模及原点指标。现有两项单卡并行的资源方案不能提供这一训练条件。可以单独验证作者发布权重和十组 TTA 的分值再现，证据类型是官方权重复评。 [发布目录](https://huggingface.co/Pointcept/PointTransformerV3/tree/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base)

执行顺序、分批放行与可复核的计划展开见 [下一阶段执行计划](../../../NEXT_PHASE_EXECUTION_PLAN.md)。
