# 实验启动与回执

服务器根目录为 `/home/jovyan/zzx/pointcloud`。GitHub `main` 同步代码、配置和结果摘要。以下是可选的运行方式，先根据实际队列选择一项。显卡使用 0、1，每卡一次执行一个独立任务。[研究问题与比较规则](../../../research/20261126_proposal_experiments.md)

| 选择 | 训练及评测上限 | 实际比较 |
|---|---:|---|
| [默认正常融合](../../../../configs/training/proposal_20261126.json) | 2 训 + 2 评 | 20261101，十轮。原四级解码注入的 control / mean，正常六路完整验证。 |
| [与旧实验合跑](../../../../configs/training/fusion_with_legacy_10ep.json) | 6 训 + 21 评 | 同种子、十轮。一个 control 和 mean，加原来的四种 dropout。六组评正常输入，原五组另评固定 3、1、0 路。该队列已经包含默认两组。 |
| [对应误差筛查](../../../../configs/training/proposal_alignment_pilot.json) | 3 训 + 9 评 | 20261101，两轮。原多级 control、解码后固定中心 p_center、相同位置的局部候选 p_offset。三组均评 clean、−3°、+3°。 |

上限按新建队列计算。匹配的原生队列产物从已有记录复用。三个入口都只用一个训练种子。完整验证按相同的最后权重、6,019 帧和 TTA 运行。单种子记录差值，后续复核只选有依据的候选和直接对照。外部天气和其余开题原型可按研究问题另列配置。[历史 14 模型规划与旧运行手册](https://github.com/66322/pointcloud/blob/5a79e3cf2787c6beeb1e1a00b82c35d579ec140b/docs/PROPOSAL_RUNBOOK.md)

## Phase 5 异构传感器与有限视觉覆盖

### Phase 4 冻结队列只读核查

Phase 4 本轮仅审计和导出终态单项。审计对照现行静态表、冻结选择、任务状态和逐个诊断产物，并检查读取期间队列是否更新。若 `queue_unchanged_during_read` 为 false，在独立目录用新时间戳重读。`current_only` 是 ID 差，具体原因需与冻结配置、资源选择、复用和已有产物匹配。[去重依据](../../../../records/analyses/phase5_phase4_reuse_20261201.md)

~~~bash
set -euo pipefail
project=/home/jovyan/zzx/pointcloud
phase5=/home/jovyan/zzx/pointcloud_phase5
if [ ! -e "$phase5/.git" ]; then
  git clone --branch main https://github.com/66322/pointcloud.git "$phase5"
fi
cd "$phase5"
git pull --ff-only
test -f configs/paths.local.json || cp "$project/configs/paths.local.json" configs/paths.local.json
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointcept-torch2.5.0-cu12.4
prior="$project/runs/phase4_full_20261130_r01"
mkdir -p audits runs/_launch
realpath "$prior" "$phase5/runs" records/experiments
audit="audits/phase4_$(date +%Y%m%d_%H%M%S).json"
( set -o noclobber; CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.phase4_audit --run "$prior" > "$audit" )
~~~

已有共享 runs 链接时，上述实际路径必须指向登记的 runs 根目录。独立 runs 也通过同一 `/home/jovyan/zzx/pointcloud/.gpu01.controller.lock` 协调。前序路径指向实际的最后一个项目 GPU 队列。读取真实终态节点 ID 后，导出到独立检出中的新路径。导出目录中 `job_receipt.json` 存在时才表示证据包已写完。

~~~bash
read -r -p '已核对的 Phase 4 终态任务 ID: ' job
record="records/experiments/$(basename "$prior")/server_export_$(date +%Y%m%d_%H%M%S)/$job"
CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.export_record --run "$prior" --job "$job" --record "$record"
~~~

### 已有回执的离线检查

在独立同步检出执行。索引选取最新一次队列读取期间未变化的结构化回执，保留所有观测的历史状态。使用 `--snapshot 20261201_081813_942693_UTC` 可固定分析到本次归档，使用 `--phase 5` 可分析后续 Phase 5 回执。索引的 `plan_difference` 写出具体 ID、差异、依赖及选择字段，`matched_deltas` 仅在权重血缘和配对协议可核对时输出百分点。静态独有节点的实际选择原因用服务器只读核查补齐。

~~~bash
cd /home/jovyan/zzx/pointcloud_results_sync
git pull --ff-only origin main
mkdir -p audits
out="audits/phase4_index_$(date -u +%Y%m%d_%H%M%S).json"
( set -o noclobber; CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.receipt_index \
    --run-id phase4_full_20261130_r01 > "$out" )
command du -sh "$out"
~~~

### CPU 几何覆盖和数据准备

新结果写入独立目录。D1 已归档 250 帧，本地包或标定更新时才复算。D0 有已核对的 clean 预测时，选第二个启动块，汇总覆盖率与性能只读一遍完整验证。无缓存时选第一个，完成纯几何统计。确认 CPU、内存和数据盘有余量再启动。完整 nuScenes val 需要 6,019 帧、点云、标签、RGB 尺寸和标定。以下命令二选一。第一条经 CPU 独立队列写 `runs/<run>/jobs/EXP-HET-D0__coverage/summary.json`，第二条写 `runs/<run>/summary.json`。

~~~bash
suite=configs/training/phase5_heterogeneous_suite.json
python -m pointcloud_lab.campaign --plan "$suite" --preview
bash scripts/start_campaign.sh phase5_het_d0_20261201_r01 --plan "$suite" --group EXP-HET-D0
~~~

~~~bash
cache=$(python -c 'import json; print(json.load(open("configs/paths.local.json"))["baseline_predictions"])')
run=phase5_het_d0_cache_20261201_r01
mkdir -p runs/_launch
mkdir "runs/_launch/$run"
CUDA_VISIBLE_DEVICES='' nohup python -u -m pointcloud_lab.het_coverage --dataset nuscenes \
  --paths configs/paths.local.json --confirmed-baseline-predictions "$cache" --out "runs/$run" \
  > "runs/_launch/$run/console.log" 2>&1 < /dev/null &
echo "$!" > "runs/_launch/$run/pid"
~~~

SemanticKITTI 优先在 `/home/jovyan/zzx/pointcloud_data/` 下准备原始包。登录 KITTI Odometry 下载 Velodyne（80 GB）、彩色相机（65 GB）和标定（约 1 MB），单扫标签约 179 MB。标签、标定和点云解压到共同的 `dataset/sequences`，RGB 可单独解压，保留 `image_2` 与 `times.txt`。`semantickitti_color_root` 留空时从主目录同一序列读图。下载和解压并存按约 300 GB 的工程预算核查实际空间。前视图使用原生标定和尺寸，固定网络尺寸沿用 DITR 配置。官方单扫使用训练 00–07、09–10，验证 08，测试 11–21，19 类 mIoU。正式测试按官方 API 做 train-ID 逆映射和逐点提交；此入口输出本地验证指标。[KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) · [SemanticKITTI 下载](https://semantic-kitti.org/dataset) · [评测与提交](https://semantic-kitti.org/tasks.html) · [官方 API](https://github.com/PRBonn/semantic-kitti-api)

SemanticKITTI DITR 基准使用作者 ViT-L 权重及其固定配置版本。源代码为 `f66d1dadb82e97ded7750567a043e4783305b01c`，可放独立工作树并在路径配置指向该根。原生冻结 DINO 需要本地缓存 `vit_large_patch14_reg4_dinov2`，现有 nuScenes 合并权重保留原用途。独立 PTv3 配置允许从头训练，或明确提供匹配的 19 类权重。两个训练条件采用同样的单卡 batch、轮数、种子和作者 AdamW/OneCycle 配方。运行依赖现有 Pointcept PyTorch/CUDA、spconv、FlashAttention、torch-scatter、timm 与图像处理依赖。完整训练保存滚动 `model_last.pth`。轮数和有效批次数进入回执。[作者代码与依赖](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c) · [作者 SemanticKITTI 权重与配置](https://huggingface.co/rwthvision/ditr/tree/main/semantic_kitti/semseg-ptv3_dino-L)

~~~bash
model_root=/home/jovyan/zzx/pointcloud_repro/weights
HF_HOME="$model_root/hf_cache" hf download rwthvision/ditr --revision 054f3ed \
  semantic_kitti/semseg-ptv3_dino-L/model/model_best.pth \
  semantic_kitti/semseg-ptv3_dino-L/config.py --local-dir "$model_root"
~~~

| 后续数据 | 下载与评测准备 |
|---|---|
| SemanticSTF | 本地训练、验证、测试分别有 1,326、250、500 套扫描、标签和左图。读取五字段点记录，使用真实 XYZ 和反射强度，第五字段未验证为原生 ring。从真实天气、固定可见/不可见、类别、距离和方位分层评分。原生 19 类独立计分，common9 接收 nuScenes 16 类预测，九类以外的预测保留为错误。已有原生分割数据适配，可接 19 类固定前视或独立纯点模型。实际训练配置、权重和 CUDA 待验证。[SemanticSTF 发布](https://github.com/xiaoaoran/SemanticSTF#dataset) · [原始 STF](https://github.com/princeton-computational-imaging/SeeingThroughFog) |
| Waymo | 先申请 Perception 数据许可。固定版本后仅下载有语义标注的片段和必要 Parquet 表（LiDAR、语义、相机影像/投影、校准、pose）；依据对象清单统计容量。先复核 TOP LiDAR、return 和官方类别/忽略规则，独立记录保长宽比与裁顶的覆盖差。需维护独立 Waymo SDK 依赖。[官方数据与下载](https://waymo.com/open/) · [官方 3D 语义教程](https://github.com/waymo-research/waymo-open-dataset/blob/master/tutorial/tutorial_3d_semseg.ipynb) |
| ScanNet200 | 先提交 ScanNet 数据协议。取官方 train/val 划分、带语义的网格、RGB-D、内参和帧位姿，按授权分批核算 `.sens` 与缓存空间。按官方 ScanNet200 类表、mesh 顶点和评测脚本核验，深度过滤后再测历史覆盖。DITR 公开权重可作为原生参照。[ScanNet 数据协议](https://www.scan-net.org/ScanNet/) · [ScanNet200 评测](https://github.com/ScanNet/ScanNet/tree/master/BenchmarkScripts/ScanNet200) · [DITR 权重](https://huggingface.co/rwthvision/ditr/tree/main/scannet200) |

~~~bash
run=phase5_het_sk_inputs_20261201_r01
CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.semantic_kitti_benchmark inventory \
  --paths configs/paths.local.json --out "runs/$run"
python -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["ready"]); sys.exit(not p["ready"])' \
  "runs/$run/summary.json"
~~~

清点验证官方 train/val/test 各 19,130 / 4,071 / 20,351 帧，检查标定与时间、连续帧名、RGB 存在和点云/标签文件字节数。尺寸及原始点标签值在评测时按帧读取。可用 `--split train --split val` 先核验训练所需数据。完整训练、正式验证会检查所需划分，原生官方首帧已有真实 CPU 回执。[首帧回执](../../../../records/experiments/het_p2_sk_native_frame08_20261201/README.md)

SemanticSTF 有现成模型预测时可只用 CPU 评价。每个官方验证 ID 对应一个 `<id>_pred.npy`，内容为原始点序的一维训练 ID。同行 `provenance.json` 标明 `dataset=SemanticSTF`、`split=val`、`point_order=raw_scan`、`label_space=native19` 或 `common9`、`model_id`、整数 `test_aug_count` 及官方顺序的 `frames` 数组。native19 预测为 0–18，common9 预测为 nuScenes 0–15。固定左相机几何、天气与有效标签计数源于官方文件，历史输入为空。

~~~bash
mkdir -p audits
root=$(python -c 'import json; print(json.load(open("configs/paths.local.json"))["semanticstf_root"])')
read -r -p '已核对的 SemanticSTF 预测目录绝对路径: ' predictions
out="audits/semanticstf_native19_$(date -u +%Y%m%d_%H%M%S).json"
( set -o noclobber; CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.semanticstf \
    --root "$root" --predictions "$predictions" --provenance "$predictions/provenance.json" \
    --label-space native19 > "$out" )
~~~

### 使用 GPU 0 和 1 的后续队列

拿到 Phase 4 终态及诊断回执后，优先核查同权重、同视角、同 TTA 的历史结果。只缺一项 D2 时，使用 `--group EXP-HET-D2 --method only_back` 这种单条件选法。需要全六路 D2 补跑时加入 `--group EXP-HET-D2-CLEAN`。`--after` 等待既有控制器和批次，多个 Phase 5 组由同一控制器派发。固定前视、随机一路与完整六路都评同一矩阵，独立 PTv3 只推理一次。

~~~bash
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-HET-D2 --group EXP-HET-P1-A --preview
bash scripts/start_campaign.sh phase5_het_gpu_20261201_r01 --plan "$suite" \
  --group EXP-HET-D2 --group EXP-HET-P1-A --workers 16 --prefetch-factor 2 --after "$prior"
~~~

`--group EXP-HET-P1-A-10EP` 采用同一矩阵和原始初始化，单独登记十轮。选择新 run ID，由同一锁在上批终态后派发。历史覆盖的固定前视首个 CPU 条件复用 `pointcloud_lab.view_coverage --condition only_front --outage persistent`，按真实时间戳记录，不与旧 D4 的三路结果合并。

原生 SemanticKITTI 另跑，`prior` 指已先执行的 Phase 5 GPU 批次，或直接指实际最后一批现有 GPU 作业。以作者对应权重完成一次真实验证帧检查，通过后移除 `--limit 1`，用新的 run ID 进行完整验证。`--mode ditr_off` 同一权重遮蔽图像，`--mode ptv3` 加载独立点云权重。

~~~bash
run=phase5_het_sk_ditr_smoke_20261201_r01
prior=$(realpath runs/phase5_het_gpu_20261201_r01)
weight=/home/jovyan/zzx/pointcloud_repro/weights/semantic_kitti/semseg-ptv3_dino-L/model/model_best.pth
mkdir -p runs/_launch
mkdir "runs/_launch/$run"
CUDA_VISIBLE_DEVICES=0 nohup python -u -m pointcloud_lab.semantic_kitti_benchmark evaluate --mode ditr \
  --paths configs/paths.local.json --weight "$weight" --after "$prior" --gpu 0 --limit 1 --out "runs/$run" \
  > "runs/_launch/$run/console.log" 2>&1 < /dev/null &
echo "$!" > "runs/_launch/$run/pid"
~~~

独立训练示例以纯 PTv3 为例。选择 `--mode ditr` 和新 run ID 执行同预算固定前视融合对照。两臂的新训练都省略任务 checkpoint 参数，保留 DITR 原配方的冻结图像预训练。作者已训练 DITR 只作独立公开权重基准。两轮初筛用 `--epochs 2`，保留充分训练的独立 run。原生张量 DataLoader 以 16 workers、prefetch 2、batch 6 为请求，按实际 CPU、内存、I/O 和共享内存估算降配。

~~~bash
run=phase5_het_sk_ptv3_20261201_r01
prior=$(realpath runs/phase5_het_sk_ditr_smoke_20261201_r01)
mkdir -p runs/_launch
mkdir "runs/_launch/$run"
CUDA_VISIBLE_DEVICES=0 nohup python -u -m pointcloud_lab.semantic_kitti_benchmark train --mode ptv3 \
  --paths configs/paths.local.json --after "$prior" --gpu 0 --epochs 50 --batch-size 6 --out "runs/$run" \
  > "runs/_launch/$run/console.log" 2>&1 < /dev/null &
echo "$!" > "runs/_launch/$run/pid"
~~~

## Phase 5 机制对照与逐项回执

### 有效池化首步诊断

`STAGE1-DIAG-05` 复用 RECOVERY 的两轮训练协议与初始化，按服务器回执请求 batch 6、16 workers、prefetch 2，实际资源按共享预算记录。运行包含原 control、valid_pool 和 valid_both 的新旧 Max 后端各一臂。有效池化同臂的唯一区别是视觉 Max 后端。训练从同一随机种子、权重和数据顺序开始。每臂仅尝试首批，记录点云、标签、图像、遮罩和投影的输入指纹，以及分阶段有限性、分类 logits 与 loss。成功需首批前向有限、反向梯度有限并进入点云与语义头、语义头权重实际更新、AMP 未跳步。失败直接退出并保留当前证据。

从 Phase 5 独立检出先预览。仅当前序 GPU 批次终态且此次工作允许执行服务器任务时，从独立输出启动。控制器借用项目 GPU 0/1 共享锁及前序状态。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
git pull --ff-only origin main
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
run=phase5_valid_pool_first_update_20261202_r01
bash scripts/start_campaign.sh "$run" --plan "$suite" --group STAGE1-DIAG-05 --preview --preview-details
bash scripts/start_campaign.sh "$run" --plan "$suite" --group STAGE1-DIAG-05 --after "$prior"
~~~

用新诊断批次的 `first_update_audit.json`、`first_step_trace.json`、`first_step.json`、`summary.json` 和 `status.json` 对照。单选 `--method valid_pool` 或 `--method valid_both` 时共用 control。先确认首批输入指纹一致、control 通过，再读每臂第一异常边界。两组掩码均需覆盖有效和无效位置，`valid_pool` 检查四级池化，`valid_both` 另检查四级投影后遮罩的即时残差。训练态投影 BN 仍用整层输入。本次诊断无无效点样本时，隔离证据不足。若仅旧臂失败且首个异常位于目标归约附近，可支持 CSR 边界假设。若新旧均通过、共同失败或指纹不一致，先核实复现条件及最早失败阶段。两轮稳定性与指标使用独立 Phase 5 新队列，优先复用匹配的既有 control。十轮 `valid_both` 继续依赖两轮修复证据及十轮匹配对照。 [原失败与依赖](../../../../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-补充公开纯点云参照及失败日志)

### 视觉候选数值验证

`STAGE1-DIAG-05-VISUAL` 复用首步训练入口和 RECOVERY 的 Batch 6、seed 20261101、初始化与学习率日程。它单独登记 B12 Dynamic、B13 Min Pool 3×3、B14 Semantic Only、B23 Valid Mean、B23 Attention 的十臂配对。同一方法仅替换候选赋值和多视角聚合源码，冻结臂由 Git 提取实际执行版本 `5154324` 的两个文件到新诊断快照中。其余用同一独立检出的训练、数据、融合及上游，校验 DITR 来源与 checkpoint 身份，并记录语义头、候选模块和实际 batch 指纹。两臂对六路真实图像保留 RGB，仅屏蔽第六路的投影有效性。B13 配对还核对光轴深度指纹。无合成污染注入。

要区分三个可能观察。若旧臂在采样、学习模块或反传首次污染，且修复臂在相同输入下完成更新，可支持相应遮罩边界解释。若两臂都通过，登记这一真实窗口未触发。若两臂同失败或创建配对时条件不匹配，先查共同输入、算子、AMP 或覆盖。Control 与两种池化在原 `STAGE1-DIAG-05` 单独解释。

以下命令供后续获允且前序安全终态后从 Phase 5 独立检出执行。选择当前最后一批项目 GPU 任务作为 `prior`。一个控制器持有项目 GPU 0/1 的既有锁，每卡最多一个独立任务，并使用既有共享 CPU 预算。冻结 Git 对象须在独立检出可用。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
git pull --ff-only origin main
git cat-file -e '515432451d4eba5c5e5e1a7a4e6df55680294c42^{commit}'
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
run=phase5_visual_numeric_first_update_r01
bash scripts/start_campaign.sh "$run" --plan "$suite" \
  --group STAGE1-DIAG-05 --group STAGE1-DIAG-05-VISUAL --preview --preview-details
bash scripts/start_campaign.sh "$run" --plan "$suite" \
  --group STAGE1-DIAG-05 --group STAGE1-DIAG-05-VISUAL --after "$prior"
~~~

已有匹配池化回执时只选 `--group STAGE1-DIAG-05-VISUAL`。优先逐方法时加 `--method b12_dynamic`，将只生成该方法的冻结/当前两臂。首步覆盖不足才复制计划到独立输出位置，只把该诊断项的 `audit_steps` 改成 2 或 3，并用新 run ID、相同方法和最新前序路径。后续步两臂仍使用同 seed、初始化和 batch 序列，权重随各自实际更新演化。数值失败当步停止。默认每臂只尝试一步，完整协议轮数只用于原学习率日程，诊断不保存训练权重。

~~~bash
pair="$PWD/runs/$run/jobs/STAGE1-DIAG-05-VISUAL__b12_dynamic"
python -m pointcloud_lab.visual_numeric \
  "${pair}_frozen/first_update_audit.json" "${pair}_current/first_update_audit.json"
~~~

每对先看 `matched`。检查 `first_step_trace.json` 的原始视觉特征、几何/深度/最终掩码计数、采样前后有效和无效行、融合、logits 和 loss。对照首个非有限边界、进入学习或融合的首个异常边界、B12 按反传顺序记录的网格 VJP、未缩放梯度的参数名、AMP 是否跳步，以及语义头和方法参数是否实际更新。loss 已非有限时，反向和 AMP 更新会被明确记为未观察。B13 要覆盖深度拒绝，B23 Attention 要覆盖同一点多视角。窗口无该支持时 `summary.json` 返回 `coverage_insufficient`。后续步记录在 `step_002/` 等独立子目录。保留两臂的 `status.json` 和可能的失败日志。CPU 合成回归与 CUDA/AMP 完成情况分别登记。 [数值边界与风险清单](../../../../records/analyses/phase4_invalid_visual_risk_20261203.md)

### 只读风险队列检查

从独立检出指定 Phase 4 的实际 `queue.json`。可以加 `--receipt`，指向同批次的 `records/server_uploads/<run_id>/<观察时间>/progress.json`，以便索引先前及当次回传的终态单项。离线演练可直接把该 `progress.json` 传给 `--queue`。

~~~bash
python -m scripts.check_visual_risk_queue \
  --queue /home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01/queue.json
~~~

输出区分已完成、复用、运行、等待、暂停、失败和阻塞。待执行按快照队列顺序显示依赖就绪、等待或阻塞。实际派发还取决于当时的 GPU、资源预算及维护状态。权重、日志及轻量回执只判断可用性，离线回执无法核对服务器文件。脚本只读文件，不查看进程或设备。快照标签和涉险任务数量不代表历史结果有效性判定。

### 纯点云两轮与充分训练

两臂的输入都是 nuScenes-lidarseg 16 类、XYZ+强度，使用相同 train/val 划分、点增强、seed 20261101 和 Batch 6。短训选择现有 `STAGE2-PT-01` 的两臂，比两轮预算和全量 val 原点 single-augmentation 结果，保留单个几何增强的全部点分片。50 轮是后续可选预算，按相同完整原点 TTA 成对评测。两组都是从零初始化。作者公开权重、DITR 继承和训练期图像教师分别登记。 [执行程度与血缘核查](../../../research/autonomous_baseline_202612/13_execution_and_resources_20261202.md)

本地或独立检出只读审计。省略 `--paths` 可只核对冻结字段，无需目标机器的配置文件。

~~~bash
receipt=records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/progress.json
python -B -m pointcloud_lab.resource_audit --progress "$receipt" --paths configs/paths.local.json
suite=configs/training/phase5_heterogeneous_suite.json
bash scripts/start_campaign.sh phase5_pure_point_2ep_r01 --plan "$suite" \
  --group STAGE2-PT-01 --method autonomy_lite_only --preview --preview-details
bash scripts/start_campaign.sh phase5_pure_point_50ep_r01 --plan "$suite" \
  --group STAGE2-PT-01-FULL --method autonomy_lite_only --preview --preview-details
~~~

获准使用 GPU 且前序批次已终态后，在独立 `/home/jovyan/zzx/pointcloud_phase5` 用以下命令逐项验证。`prior` 必须指实际前序项目批次，若已有独立诊断应更新为该批次。LitePT 源码与算子预检沿用下节固定版本说明。

~~~bash
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -m pointcloud_lab.unified_runner --mode real_litept_backbone \
  --paths configs/paths.local.json --gpu 0 --after "$prior" \
  --out "$PWD/runs/litept_s_ops_r01"
for method in b9_fresh_lidar autonomy_lite_only; do
  python -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
    --paths configs/paths.local.json --protocol configs/training/phase5_pure_point_smoke.json \
    --method "$method" --gpu 0 --after "$prior" --out "$PWD/runs/${method}_smoke_r01" || break
done
~~~

冒烟单帧独立协议覆盖两种纯点主干。回执需含有限 loss、点主干有效梯度、语义头更新、严格重载及恢复后成功更新。复核冒烟与资源后将对应短训预览的 `--preview --preview-details` 替换为 `--after "$prior"`。LitePT 尚未就绪时，可改用 `--method b9_fresh_lidar` 单独验证 PTv3 就绪；此时没有主干比较结果。两臂两轮全部训练和评测完成、实际有效更新和保留权重核对后，再单独批准 50 轮预览所示队列并更新 `prior`。后者缺任何一臂时显示整组待补。纯 PTv3 独跑五十轮用 `python -m scripts.prepare_ptv3 --out <新计划.json>`，预览方法见[下一阶段命令](../../../NEXT_PHASE_EXECUTION_PLAN.md#50-epoch-充分训练)。

### 自主基础网络实验

从独立 Phase 5 检出执行。`prior` 指当前实际使用 GPU 0/1 的前序项目批次。所有实际执行经相同项目锁，预览可在活动训练期间运行。开始正式队列前可选一次真实点云冒烟，已验证的源、权重和配置无需重复冒烟。A1 两个固定权重诊断从 `STAGE1-DIAG-04` 选择，匹配初始化微调用 `STAGE1-A-SYNC`。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
git pull --ff-only origin main
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
bash scripts/start_campaign.sh phase5_autonomy_20261202_r01 --plan "$suite" \
  --group STAGE1-DIAG-04 --group STAGE1-A-SYNC --group STAGE2-PT-01 \
  --group STAGE2-FUS-01 --group STAGE4-ARCH-MVP --preview
bash scripts/start_campaign.sh phase5_autonomy_20261202_r01 --plan "$suite" \
  --group STAGE1-DIAG-04 --group STAGE1-A-SYNC --group STAGE2-PT-01 \
  --group STAGE2-FUS-01 --group STAGE4-ARCH-MVP --after "$prior"
~~~

`STAGE2-PT-01 --method autonomy_lite_only` 选独立纯 PTv3 与 LitePT-S 两臂。`STAGE4-ARCH-CORE` 单选 A/B/C/C-Fast，复用 MVP 的同协议节点。`STAGE2-FUS-01` 为 B 的共享、单向、双向、梯度隔离和辅助监督。`STAGE4-ARCH-MVP` 包含 C 的点云监督、保护与缺失训练。C-Fast 使用官方 LitePT-S，先取得下文的 LitePT 算子兼容回执。`STAGE4-ARCH-TTA` 和 `STAGE5-ARCH-STF` 共用匹配的训练，分开无 TTA、TTA 和官方 STF 名单。`STAGE2-C-TRANSFER` 将 `autonomy_c0_pt_run` 指向完成的 `b9_fresh_lidar` 训练目录，初始化还要求队列父 ID、固定输入和实际更新回执，按[父权重检查](../../../NEXT_PHASE_EXECUTION_PLAN.md#c0-冻结与联合微调)操作。

~~~bash
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
  --paths configs/paths.local.json --protocol configs/training/phase5_autonomous_training.json \
  --method autonomy_c --named-condition clean --gpu 0 --after "$prior" \
  --out "$PWD/runs/autonomy_c_smoke_20261202_r01"
~~~

`STAGE2-IMG-01` 保持 PTv3 与共同晚融头，实际加载 DINOv2-g 与 DINOv3-L。项目模型入口对原图仅在右下补齐 patch 边界，投影坐标不动，真实图像外点仍排除。DINOv2-L/g 默认 14、DINOv3-L 16。`STAGE2-IMG-02` 比较 2× 双线性整图、同坐标稀疏查询、相对点云量程门以及作者 NAF。相对量程组是几何代理，B13 的光学深度缓冲保留独立。审计保存实际视觉编码调用、有效投影对、特征载荷、采样 CUDA 事件、全量墙钟及分配显存。

| 资源 | `configs/paths.local.json` 中所需字段与条件 |
|---|---|
| LitePT-S | `litept_repo`、`litept_commit`，沿用下文官方 `436d048…` 和 ABI 检查。现配置训练点云权重建议与 PTv3 同预算。作者分割权重需独立核对配置和键名后登记正式评测。 |
| DINOv2-g/14 | `dinov2_repo`、`dinov2_commit`、`dinov2_vitg14_reg_weight`，官方注册架构 `dinov2_vitg14_reg`。已查代码接口的提交为 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`。 [源代码与权重](https://github.com/facebookresearch/dinov2) |
| DINOv3-L/16 | `dinov3_repo`、`dinov3_commit`、`dinov3_vitl16_weight`，复用现有权重授权和冒烟流程。 |
| NAF | `naf_repo`、`naf_commit`、`naf_weight`，官方 `naf_release.pth`，已查源码 `37f2dfc180f2de53d98bd601109c0da0dd6b0f43`。需要当前 Torch/CUDA 兼容的 NATTEN。 [官方源码](https://github.com/valeoai/NAF/tree/37f2dfc180f2de53d98bd601109c0da0dd6b0f43) · [权重来源](https://github.com/valeoai/NAF/releases/tag/model) |
| 待接入视觉与点云候选 | ViT-Up 作者发布的是 S/B 系列，需使用同一基础及 LoRA 权重比较，L 权重仍待取得。INSID3 需固定训练拟合图像划分与正交基协议。SigLIP 2 与 C-RADIOv4 需各自 RGB 归一化及非方形 token 网格适配。VaViT-B 需固定本地代码、分割权重、BEV 点序适配和算子自检。 [ViT-Up](https://github.com/krispinwandel/vit-up#pretrained-models) · [INSID3](https://github.com/visinf/INSID3) · [C-RADIOv4](https://github.com/NVlabs/RADIO) · [VaViT](https://github.com/valeoai/VaViT) |
| 多数据集 | SemanticKITTI 原生 19 类，固定左图，复用已有真帧与完整目录检查。SemanticSTF 以原生天气和共同九类评测，沿用已有 250 帧证据。Waymo 使用独立数据及转换链路，需真实帧、多相机标定、原始点序及官方标签协议核验。通用网络输入沿用点属性和配置，不推造 ring。 |

SemanticKITTI 自主臂的预览及实跑入口如下。`kitti_visual` 应指实际可读取、与原生 DINOv2-L 结构匹配的作者 DITR 权重。独立 PTv3 参考沿用 `--mode ptv3`，独立 LitePT-S 使用 `--treatment autonomy_lite_only`。已训自主权重用 `evaluate --treatment 对应方法 --weight 该运行的model/model_last.pth`，保留 `--after` 控制。真 CUDA 及真实数据结果均待回执。

~~~bash
python -m pointcloud_lab.semantic_kitti_benchmark train --treatment autonomy_c --epochs 2 --preview
kitti_visual=/home/jovyan/zzx/pointcloud_repro/DITR/_weights/semantic_kitti/model_best_compat.pth
python -m pointcloud_lab.semantic_kitti_benchmark train --treatment autonomy_c --epochs 2 \
  --visual-weight "$kitti_visual" --gpu 0 --after "$prior" --out "$PWD/runs/autonomy_sk_c_20261202_r01"
~~~

### 竞争方案补齐实验

使用一个项目控制器统一选择旧组和新组，共用匹配的训练权重和评测。以下例子选择入射角、对应、蒸馏、两种覆盖曲线及原对照。实际启动前检查真实资源。`prior` 指服务器实际前序批次，若自主基线批次已经先入队则使用它。Phase 4 原目录仅供已有控制器与终态核查。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
git pull --ff-only origin main
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
run=phase5_competitive_20261202_r01
groups=(--group STAGE2-VIEW-01 --group STAGE2-CORR-01 --group STAGE2-DIST-01
        --group STAGE5-COV-CURVE --group STAGE5-COV-C1 --group EXP-HET-P1-C)
bash scripts/start_campaign.sh "$run" --plan "$suite" "${groups[@]}" --preview
bash scripts/start_campaign.sh "$run" --plan "$suite" "${groups[@]}" --after "$prior"
~~~

- 图像使用 `STAGE2-IMG-01/02/03` 分别预览。点云属性和几何池化使用 `STAGE2-PT-02` 与 `STAGE2-PT-POOL`。取单个方法可加 `--method`，例如 `b33_learned_geometry_mean`，同阶段直接对照会一起被选择。
- 质量用 `STAGE2-QUAL-01`，缺失用 `STAGE2-MISS-01`，传播用 `STAGE2-PROP-01`。需要逐点跨模型转移审计时按已有参数 `--archive-paired-predictions` 选择固定前视单机制对照，常规评测用轻量流式指标。`STAGE5-COV-C1` 同权重点头对比流式汇总，按实际几何覆盖率报告而不预设临界值。
- LitePT、官方 Rein、FreqFusion、NAF 和 DINO 外部臂依现有 pin 及资源目录。作者方法和项目代理在矩阵分别标注。普通 CPU 预览不会生成假权重或跳过身份验证，真机先用既有单帧冒烟。

### 单模态迁移实验

从独立 Phase 5 检出、已登记 Pointcept 环境和 GPU 0/1 执行。先以锁定上游的官方 DITR 权重测试固定前视池化，结果归类为权重保持的推理干预。两轮同初始化微调使用各自 UNI 组。比较图像、点云和融合结构单因素时可合选 UNI-1/2/3，控制组、兼容权重和正式评测由已有派发器去重。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
git pull --ff-only origin main
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-UNI-2-WEIGHTS --preview
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-UNI-1 --group EXP-UNI-2 --group EXP-UNI-3 --preview
bash scripts/start_campaign.sh phase5_uni_pool_20261201_r01 --plan "$suite" \
  --group EXP-UNI-2-WEIGHTS --after "$prior"
~~~

UNI-4 中合成暗化使用同一已登记变换，报告分割、RGB 恢复 MSE/PSNR、调用数和执行开销。恢复模型的净清晰监督只来自同帧的合成配对。原生 SemanticSTF 使用真实验证名单，按天气和覆盖分层，不使用合成变换或历史。路径未配置时仅标记外部评测等待。UNI-5 使用完整的同场景顺序及原始帧坐标，需 nuScenes `sample.json`。输出的无框运动兼容性分数属于代理度量。UNI-6 沿用 B31 的同帧可见来源及原始点序。各组预览可用 `--group EXP-UNI-4`、`EXP-UNI-5` 或 `EXP-UNI-6`。GPU 启动的 `--after` 指实际前序批次。

UNI-3 将语义边界、几何深度跳变和官方标注框小于 1 m³ 的分组独立保存。按类 Precision 与 IoU 由原始点混淆矩阵产生，标注文件缺失时报告小实例分组不可用。视觉中间图载荷和参数量落入模型审计，墙钟和分配峰值落入运行回执。组合实验等待单项独立证据。

### 多邻居与多候选原型

沿用固定前视训练与原测试矩阵。两轮用下列组，十轮加 `-10EP`。同批选择已有分组时自动复用严格匹配的 B6、DITR、原 1-NN/原型及 B27 对照。独立 PTv3 及同固定覆盖蒸馏见 P1-A/C，按训练预算、权重、点序和固定参考点重用，不把插入前的 DITR 解码分数视作独立纯 PTv3。

~~~bash
suite=configs/training/phase5_heterogeneous_suite.json
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-P2-BoundaryK --group EXP-P2-ProtoCandidates --preview
~~~

正式评测默认流式保留混淆矩阵和固定可见区分层。新 B31 增加同模型传播前后的按类错误变化与错误置信度统计，推理前向无真值标签和未来帧。确需两个已训练模型在原始点级做配对时，使用现有 `--archive-paired-predictions` 为指定候选与直接对照保留固定前视预测，并记录 CPU 配对分析依赖。 [原有预测归档和配对入口](#phase-5-深化机制与部署效率)

EXP-EFF-1 可加 `--mode fusion_skip_projection`，仍读取 RGB 和编码图像，实际跳过四级融合投影。与 `fusion_mask`、`fusion_skip_encoder`、`fusion_no_rgb` 分别比较 RGB 读取、编码及投影调用。矩形网格 ROI 只量化投影预算，实际裁剪编码、像素坐标修正和 positional embeddings 配对列为后续实验。

以下命令在 Phase 5 独立检出及已登记的 Conda 环境中执行。优先运行需要的独立机制及直接对照。队列支持 `--method b6_knn_prop`、`--method b19_unshared` 等单机制选择。P1-C 采用实际覆盖点比例输出 `coverage_curve.csv`。两轮、十轮各有独立组，默认队列仅包括 D0、D2，D1 回执按原协议复用。可按研究优先级分批选择，选择共同批次时自动合并匹配节点。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-HET-P1-A --group EXP-HET-P1-B \
  --group EXP-HET-P1-C --preview --preview-details
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-HET-P1-A-10EP \
  --group EXP-HET-P1-C-10EP --preview --preview-details
~~~

配置了本机路径时，预览会显示阻塞原因和实际可派发节点。尚未部署数据时，可显式指定一个不存在的 `--paths` 文件查看纯静态矩阵。前序 GPU 队列终态、控制器和登记任务均已退出后，用锁保护一次真实单帧验证。该验证需要兼容 nuScenes 权重、固定 DITR checkout、Pointcept CUDA 环境和数据。检查 `runs/$run/{status,summary}.json` 中的梯度更新、AMP 与严格重载，再选择正式节点。已有同协议结果优先复用。部署时延需要单独测量时，`pointcloud_lab.evaluate --trained-run … --metrics-only` 的无命名条件入口只进行纯点 TTA，须由同一项目 GPU 锁保护。科研队列的 `--het-condition point_only` 在推理后按 RGB 尺寸计算固定参考覆盖，记录的是推理和分层统计合计耗时。[资源记录](../../../RESOURCE_EXPERIMENT_RUNBOOK.md#phase-5-常规资源检查)

~~~bash
run=phase5_distill_smoke_20261201_r01
mkdir -p runs/_launch
mkdir "runs/_launch/$run"
CUDA_VISIBLE_DEVICES=0 nohup python -u -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
  --paths configs/paths.local.json --protocol configs/training/phase5_view_training.json \
  --method het_lidar_distill --named-condition only_front --gpu 0 --after "$prior" --out "runs/$run" \
  > "runs/_launch/$run/console.log" 2>&1 < /dev/null &
echo "$!" > "runs/_launch/$run/pid"
~~~

~~~bash
prior=$(realpath runs/phase5_distill_smoke_20261201_r01)
python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$prior/status.json" || exit 1
run=phase5_p1abc_20261201_r01
bash scripts/start_campaign.sh "$run" --plan "$suite" --group EXP-HET-P1-A --group EXP-HET-P1-B \
  --group EXP-HET-P1-C --workers 16 --prefetch-factor 2 --after "$prior"
~~~

正式批次的等待或运行状态写入 `runs/$run/status.json`。选组、复用、派发及任务依赖见 `selection.json`、`reuse.json` 和 `queue.json`。按队列选择已经终态的节点，归档产物及其前置、后续消费者。保存到新目录后补充目的、配对差值、观察限制与下一步。正在运行的父批次继续派发。

~~~bash
job=EXP-HET-P1-B__b6_knn_prop_only_front
CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.export_record --run "runs/$run" --job "$job" \
  --record "records/experiments/$run/server_export_$(date +%Y%m%d_%H%M%S)/$job"
~~~

## Phase 5 深化机制与部署效率

沿用本页开头的独立检出、只读审计和原项目 GPU 锁。`prior` 指实际前序 GPU 批次。下列 GPU 命令按需要选择，后续批次把 `prior` 改成上一批实际输出。无匹配权重或数据时先预览，保留 pending 记录。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointcept-torch2.5.0-cu12.4
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -m pointcloud_lab.campaign --plan "$suite" --preview --preview-details \
  --group EXP-P2-BoundaryProp --group EXP-P2-ProtoMatch --group EXP-P2-RegionProp
python -m pointcloud_lab.campaign --plan "$suite" --preview --group EXP-EFF-5 \
  --group EXP-B-UP-S14-DIVEUP --group EXP-B-UP-L14-DIVEUP
~~~

优先用原 nuScenes 权重验证固定前视的一帧。需要单项原点配对预测时，显式追加 `--archive-paired-predictions`，只给所选机制及直接对照的固定前视评测保存每点一字节。两轮仅为机制筛查，十轮使用相应 `-10EP` 组及新 run ID。

~~~bash
stamp=$(date +%Y%m%d_%H%M%S)
mkdir -p audits runs/_launch
smoke="$PWD/runs/b30_smoke_$stamp"
CUDA_VISIBLE_DEVICES=0 nohup python -u -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
  --paths configs/paths.local.json --protocol configs/training/phase5_view_training.json \
  --method b30_sem_soft --named-condition only_front --gpu 0 --after "$prior" --out "$smoke" \
  > "runs/_launch/b30_smoke_$stamp.log" 2>&1 < /dev/null &
~~~

单帧 `$smoke/status.json` 完成，核对 `summary.json` 的梯度更新与权重重载后，选择固定前视的直接对照。三组同跑时共用训练和评测节点。正式结果看 `runs/<run>/queue.json`、`summary.json` 和已完成节点。

~~~bash
python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$smoke/status.json" || exit 1
bash scripts/start_campaign.sh "b30_pair_$stamp" --plan "$suite" --after "$smoke" \
  --group EXP-P2-BoundaryProp --method b30_sem_soft --archive-paired-predictions
~~~

配对诊断在两边都完成之后使用同条件、同原始 token 列表并读取节点目录。若有覆盖和协议匹配的预测，直接读取已有产物。结果文件包含固定盲区、远距、小目标、语义边界和深度跳变各自的退化/恢复率。

~~~bash
pair="$PWD/runs/b30_pair_$stamp"
group=EXP-P2-BoundaryProp
CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.run_diagnostics --task propagation_pair \
  --paths configs/paths.local.json --tokens "$pair/tokens.json" \
  --pred-dir "$pair/jobs/${group}__b30_sem_soft_only_front" \
  --lidar-pred-dir "$pair/jobs/${group}__b30_sem_aux_control_only_front" \
  --out "audits/b30_pair_$stamp.json"
~~~

EFF-1 默认六条路径。`ptv3_run` 与 `student_run` 必须是各自已完成且有最后权重的训练节点。若外部资源未齐，可以用多次 `--mode` 先测试同权重四臂。仅在 `fusion_full` 之外选入 `fusion_projected_views` 才分测 B26 的视图级压缩。输入 token 表选自实际验证帧。固定帧顺序，另用新 run ID 反转模式顺序，核对热缓存与运行顺序影响。每个模式各自产生 `summary.json`，根目录汇总同权重预测指纹的配对一致性。

~~~bash
read -r -p '已核实的前序 GPU 运行目录: ' prior
read -r -p '已登记的测试帧 tokens.json: ' tokens
read -r -p '独立 PTv3 训练节点: ' ptv3_run
read -r -p '蒸馏学生训练节点: ' student_run
stamp=$(date +%Y%m%d_%H%M%S)
mkdir -p runs/_launch
CUDA_VISIBLE_DEVICES=0 nohup python -u -m pointcloud_lab.inference_profile \
  --paths configs/paths.local.json --tokens "$tokens" --gpu 0 --after "$prior" \
  --ptv3-run "$ptv3_run" --distilled-run "$student_run" --warmup 5 --repeats 2 \
  --out "runs/eff1_$stamp" > "runs/_launch/eff1_$stamp.log" 2>&1 < /dev/null &
~~~

端到端壁钟从取数开始，包含 H2D、GPU 前向、类别回读和原点序恢复。另报 GPU logits 就绪壁钟，精度汇总不计入延迟。设备 H2D、前向及子模块时间用 CUDA Event，模块区间可能重叠。计数中的 MACs 只覆盖可可靠审计的 Linear/Conv2d 算子。跳过 DINOv2 的同权重路径仍可保留该权重驻留，真实显存回执照实解释。无 TTA 部署精度单独登记，正式精度仍用全 TTA。

DiveUp 以冻结作者源和已校验的发布权重运行。另备兼容的 NATTEN（以及 einops、NumPy），先在独立 Torch/CUDA 环境验证。S/14 需现有 DINOv2-S/14 权重及 Batch 4 共同对照，L/14 使用原有 L/14 初始化与 Batch 6。下面把三个路径字段填入独立检出的 `configs/paths.local.json`。

~~~bash
base=/home/jovyan/zzx/pointcloud_repro
mkdir -p "$base"
git clone https://github.com/Xiaoqiong-Liu/DiveUp.git "$base/DiveUp"
git -C "$base/DiveUp" checkout --detach 14710442dd9eeecd2dd37f933ca9a23674f0eb4f
curl -fL https://github.com/Xiaoqiong-Liu/DiveUp/releases/download/v1.0/model_25000steps.pth \
  -o "$base/diveup_model_25000steps.pth"
echo "2e8eea1f5e8234d3733cae91ce5d7f553833fdd6b592dec276a7553ef49cddf4  $base/diveup_model_25000steps.pth" | sha256sum -c -
~~~

配置键为 `diveup_repo`、`diveup_commit`、`diveup_weight`。先通过命令行预览检查 NATTEN 和对应 DINOv2 权重。完整方案、旧结果复用与外部下载出处见 [证据索引](../../../../records/analyses/phase5_deep_mechanisms_20261201.md)。

## 第四阶段统一队列与验证

以下是 Phase 4 原有运行与维护入口。当前 Phase 5 接续使用本页上方的只读审计和终态导出。

### Linux 服务器从核查到归档

按顺序分段执行。仓库内的 paths.local.json 保存服务器绝对路径。先确认旧控制器的登记 PID 和进程工作目录。旧快照可能早于项目锁。

~~~bash
set -euo pipefail
cd /home/jovyan/zzx/pointcloud
git status --short
git switch main
git pull --ff-only origin main
git log -1 --oneline
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointcept-torch2.5.0-cu12.4
nvidia-smi -i 0,1 --query-gpu=index,uuid,memory.total,memory.used,utilization.gpu --format=csv
test -r configs/paths.local.json
python - <<'PY'
import json
from pathlib import Path
from pointcloud_lab.campaign import process_alive

paths = json.loads(Path("configs/paths.local.json").read_text())
for key in ("ditr_root", "data_root", "info", "config", "weight", "hf_cache", "baseline_predictions"):
    path = Path(paths[key])
    assert path.is_absolute() and path.exists(), (key, path)
    print(key, path)
samples = Path(paths.get("nuscenes_samples") or Path(paths["data_root"]) / "raw/v1.0-trainval/sample.json")
assert samples.is_file(), samples
for run in sorted(Path("runs").iterdir()):
    if run.is_symlink() or not (run / "status.json").is_file():
        continue
    read = lambda name: json.loads((run / name).read_text()) if (run / name).is_file() else {}
    state, ctl, q = read("status.json"), read("controller.json"), read("queue.json")
    live = bool(ctl.get("pid") and process_alive(ctl["pid"], run.resolve()))
    print(run.name, state.get("status"), "verified_pid", ctl.get("pid") if live else None,
          "completed_jobs", sum(j["status"] in ("completed", "reused") for j in q.get("jobs", [])),
          "retained_train_weights", sum((Path(j["output"]) / "model/model_last.pth").is_file()
                                       for j in q.get("jobs", []) if j["kind"] == "train"))
PY

suite=configs/training/phase4_b1_b25_suite.json
python -m pointcloud_lab.campaign --plan "$suite" --preview
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-L-RECOVERY --group EXP-L1 --preview
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-D0 --group EXP-D2 --group EXP-D3 --group EXP-D4 --preview
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-B-POINT --method b13_raw_depth_3x3 --preview
~~~

确认旧控制器已结束且物理 GPU 0 空闲后，使用项目锁启动真实 DITR 冒烟。以下产物记录实际退出码、日志和 PID。

~~~bash
smoke=phase4_smoke_rawdepth_r01
mkdir -p runs/_launch
mkdir "runs/_launch/$smoke"
nohup bash -c '
  launch=$1
  rc=0
  python -u -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
    --paths configs/paths.local.json --protocol configs/training/b_suite/b6_b14_point_fusion_2ep.json \
    --method b13_raw_depth_3x3 --gpu 0 || rc=$?
  printf "%s\n" "$rc" > "$launch/exit_code"
  exit "$rc"
' _ "runs/_launch/$smoke" > "runs/_launch/$smoke/console.log" 2>&1 < /dev/null &
echo "$!" > "runs/_launch/$smoke/pid"
tail -n 30 "runs/_launch/$smoke/console.log"
~~~

退出码为 0 且日志含 real_ditr_smoke_ok 后启动正式批次。回执包含实际 AMP、更新步、点数、CUDA 峰值和严格重载。验证历史影像时选 b21_previous_image_persistent，改用 b15_b25_quality_missing_2ep.json 和一个新的 smoke ID。

旧实验补跑和新实验可以合并为同一个双卡队列。prior 设为核查确认的实际既有批次 ID。此前无可匹配队列时设为空。具备官方资源后可加 EXP-B-VFM 和 EXP-B-BACKBONE。

~~~bash
run=phase4_continuation_r01
prior=multi_route_20261101_r01
after=()
if [[ -n "$prior" ]]; then
  test -r "runs/$prior/status.json"
  after=(--after "runs/$prior")
fi
bash scripts/start_campaign.sh "$run" --plan "$suite" "${after[@]}" \
  --group EXP-L-RECOVERY --group EXP-L1 --group EXP-L2 --group EXP-L-ALIGN \
  --group EXP-D0 --group EXP-D2 --group EXP-D3 --group EXP-D4 \
  --group EXP-B-IMG --group EXP-B-POINT --group EXP-B-QUALITY --group EXP-B-TIME-ONLINE \
  --group EXP-B-INSTANCE-SIZE --group EXP-B-OVERLAP
~~~

EXP-L-RECOVERY 覆盖有效性修复短训、历史四像素及缺相机补评、其余十轮结构对照。控制器扫描本项目中登记的终态队列，优先尝试明确指定的前序。权重、样本顺序和协议一致时才复用。已登记清理的完成权重保留回执，需要原权重的新增评测记为阻塞。

~~~bash
cat "runs/$run/status.json"
tail -n 50 "runs/_launch/$run/console.log"
# 仅在旧控制器已退出且需要恢复时执行
bash scripts/resume_campaign.sh "$run"
tail -n 30 "runs/_launch/$run/resume_console.log"
~~~

仍存活的原队列子进程由控制器接管。丢失进程且有完整断点的训练自动续一次。正式计算终态后核对证据和归档。

~~~bash
cat "runs/$run/artifact_finalize.json"
cat "runs/$run/retention_plan.json"
python -m pointcloud_lab.artifact_cleanup --run "runs/$run"
python -m pointcloud_lab.artifact_cleanup --run "runs/$run" \
  --record "runs/$run/evidence" --policy "runs/$run/retention_plan.json"
record="records/experiments/$run/final"
python -m pointcloud_lab.export_record --run "runs/$run" --record "$record"
git pull --ff-only origin main
git add -- "$record"
git diff --cached --stat
git commit -m "Record Phase 4 results for $run"
git push origin main
~~~

提交前核对回执中的权重来源、条件、数据划分、预算、指标、失败、清理与复用信息。更新交接和矩阵时把实际变更的文档一起提交。新原生缺视角、像素错位和局部遮挡评测流式累计 TTA 混淆矩阵。队列归档后会按登记审查诊断临时产物和训练文件。关键权重、共享缓存和用途未明确的文件继续保留。

实例诊断默认使用 sample.json 同目录的 sample_annotation.json、instance.json 和来自 nuScenes-lidarseg 的 category.json。自定义位置使用 nuscenes_annotation_root。重叠收益诊断的 first_predictions、mean_predictions 指向历史同原始点索引的完整 result 目录。缺路径会在预览中看到阻塞原因。使用样本与权重回执核实缓存所属协议。

| 验证层级 | 执行方式 |
|---|---|
| 正确性 | 真实一帧、实际 AMP、有限梯度和严格重载。历史图像路径跑三次更新。 |
| 两轮摸底 | 图像、几何、融合和缺失机制。比较同条件直接对照并保留曲线。 |
| 十轮验证 | 登记的 Adapter、LoRA、几何传播、置信和历史路线。重新从官方权重初始化，独立于两轮轨迹。 |
| 更充分的训练 | 显式选择 EXP-B-CONFIRM 的二十四轮实验及直接对照，保留正式相机、像素错位和遮挡条件。 |
| 骨干完整训练 | B8 从头训练点分支 50 轮，冻结配对视觉权重。 |
| 鲁棒性与泛化 | 固定相机子集、像素错位及开题扰动。外部 SemanticSTF 使用独立条件与类别映射。 |

EXP-B-TIME-ONLINE 对 8 个完整场景按采集顺序推理，每一相机条件共用一遍 DITR TTA 概率。单帧、EMA、动态类门控 EMA、两帧注意力、分快权重在相同输入上比较。完成一次 TTA 后记录状态和指标累计。重启原控制器可以恢复状态文件完整、状态仍为 running 的中断推理。任务完成且证据导出后自动移除临时状态。

EXP-B-MOTION-EMA 在相同推理中增加同跟踪 ID 的刚体运动补偿。配置 nuscenes_tracking_predictions 为已有文件绝对路径。确认 tracker 每帧只依赖当前和过去 LiDAR，保存原始逐帧分数后，设 nuscenes_tracking_causal 为 true。跟踪文件使用官方 sample_token、tracking_id、世界坐标框和每帧分数，所选场景允许某帧结果为空。相机、雷达或地图输入跟踪结果会改变缺失对照，入口要求仅 LiDAR。[nuScenes 跟踪格式](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#results-format)

~~~bash
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-B-MOTION-EMA --preview
# 具备跟踪产物时可在正式队列中用 EXP-B-MOTION-EMA 替换 EXP-B-TIME-ONLINE。
~~~

已有两轮与十轮轨迹后可使用同一控制器启动更长预算。下面的两条分别预览和启动从同一官方权重重新初始化的 24 轮遮挡对照。选择新 run ID。

~~~bash
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-B-CONFIRM --method b18_local_rgb_occlusion --preview
bash scripts/start_campaign.sh phase4_occlusion_24ep_r01 --plan "$suite" \
  --group EXP-B-CONFIRM --method b18_local_rgb_occlusion --after "runs/$run"
~~~

### 官方 AnyUp 与 DINOv3 资源

AnyUp 采用原论文的窗口注意力与公开权重，需 Python 3.10 或更高。固定源码和下载校验如下。[AnyUp 官方仓库](https://github.com/wimmerth/anyup)

~~~bash
mkdir -p /home/jovyan/zzx/pointcloud/workspace/{third_party,resources/pretrained}
anyup_repo="/home/jovyan/zzx/pointcloud/workspace/third_party/anyup"
anyup_pin=351807a9c4287368732cc247f26c7c81c9139af4
anyup_weight="/home/jovyan/zzx/pointcloud/workspace/resources/pretrained/anyup_paper.pth"
if [[ ! -d "$anyup_repo/.git" ]]; then
  git clone https://github.com/wimmerth/anyup.git "$anyup_repo"
fi
git -C "$anyup_repo" switch --detach "$anyup_pin"
if [[ ! -f "$anyup_weight" ]]; then
  curl --fail --location --retry 2 \
    https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth \
    --output "$anyup_weight"
fi
printf '%s  %s\n' 9d035c0f27114a6f32bdd3d8ed93b6cd39dad4b8f8bf94e69fddbfbf022901b2 "$anyup_weight" \
  | sha256sum --check -
python - "$anyup_repo" "$anyup_pin" "$anyup_weight" <<'PY'
import json
import sys
from pathlib import Path

target = Path("configs/paths.local.json")
cfg = json.loads(target.read_text())
cfg.update(zip(("anyup_repo", "anyup_commit", "anyup_paper_weight"), sys.argv[1:]))
temp = target.with_suffix(".json.tmp")
temp.write_text(json.dumps(cfg, indent=2) + "\n")
temp.replace(target)
PY
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-B-IMG --method b1_anyup_official --preview
~~~

AnyUp 正式冒烟采用 b1_anyup_official 与 configs/training/b_suite/b1_b4_image_2ep.json，沿用上面的项目锁和日志模式。

### UPLiFT、JAFAR 和 LoftUp 的匹配上采样对照

四组共享冻结的 DINOv2-S/14 无寄存器权重、224×224 相机输入、原生 16×16 token、32×32 输出和相同的可训练 384→1024 投影。双线性为直接对照。UPLiFT 运行作者模块的一次原生 2×，JAFAR 用全图引导直接查询 32×32，LoftUp 用缩放至 32×32 的引导并保留作者的 ChannelNorm。公开 checkpoint 与源码均按脚本内固定值校验。[UPLiFT](https://github.com/mwalmer-umd/UPLiFT) · [JAFAR](https://github.com/PaulCouairon/JAFAR) · [LoftUp](https://github.com/andrehuang/loftup)

~~~bash
suite=configs/training/phase4_b1_b25_suite.json
python -m pip install 'timm==1.0.24' 'huggingface-hub==0.36.0' 'omegaconf==2.3.0' \
  'safetensors==0.6.2' 'einops==0.8.1' matplotlib
# 脚本打印登记 JSON，不再编辑当前 checkout 的注册表。
bash scripts/prepare_s14_upsamplers.sh dinov2
bash scripts/prepare_s14_upsamplers.sh uplift
bash scripts/prepare_s14_upsamplers.sh jafar
bash scripts/prepare_s14_upsamplers.sh loftup
bash scripts/start_campaign.sh phase4_s14_upsampling_r01 --plan "$suite" --group EXP-B-UP-S14 --preview
~~~

~~~bash
protocol=configs/training/b_suite/b1_s14_upsamplers_2ep.json
for method in b1_dinov2s_grid_2x b1_uplift_s14_official b1_jafar_s14_official b1_loftup_s14_official; do
  python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths configs/paths.local.json \
    --protocol "$protocol" --method "$method" --gpu 0
done
bash scripts/start_campaign.sh phase4_s14_upsampling_r01 --plan "$suite" --group EXP-B-UP-S14
~~~

如果某个公开资源不可用，逐条准备其余资源，并用预览确认缺项。遇到真机冒烟失败时先选通过的单个方法，用 `--method` 启动其直接对照。前序运行仍活跃时，实际启动追加 `--after runs/PREVIOUS_RUN_ID`。

### DINOv3 官方权重

从官方入口申请 DINOv3 的 ViT-L/16 LVD1689M 权重访问。把批准邮件中的对应下载 URL 输入服务器，保留原文件名。官方全套环境文档要求 PyTorch ≥2.7.1。本项目先验证当前 Pointcept 环境里的 PyTorch Hub 骨干路径。若 Torch 或编译扩展不兼容，用独立环境重建 spconv/FlashAttention 并复验 DITR 冒烟。[授权与环境说明](https://github.com/facebookresearch/dinov3#pretrained-backbones)

~~~bash
mkdir -p /home/jovyan/zzx/pointcloud/workspace/{third_party,resources/pretrained}
dino_repo="/home/jovyan/zzx/pointcloud/workspace/third_party/dinov3"
dino_pin=6876159a11b4df116f30f667f8c9888617df0751
dino_weight="/home/jovyan/zzx/pointcloud/workspace/resources/pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
if [[ ! -d "$dino_repo/.git" ]]; then
  git clone https://github.com/facebookresearch/dinov3.git "$dino_repo"
fi
git -C "$dino_repo" switch --detach "$dino_pin"
if [[ ! -s "$dino_weight" ]]; then
  read -rsp 'DINOv3 ViT-L/16 authorized download URL: ' dino_url
  printf '\n'
  printf 'url = "%s"\n' "$dino_url" | curl --config - --fail --location --retry 2 --output "$dino_weight.partial"
  unset dino_url
  mv -- "$dino_weight.partial" "$dino_weight"
fi
sha256sum "$dino_weight"
python - "$dino_repo" "$dino_pin" "$dino_weight" <<'PY'
import json
import sys
from pathlib import Path

target = Path("configs/paths.local.json")
cfg = json.loads(target.read_text())
cfg.update(zip(("dinov3_repo", "dinov3_commit", "dinov3_vitl16_weight"), sys.argv[1:]))
temp = target.with_suffix(".json.tmp")
temp.write_text(json.dumps(cfg, indent=2) + "\n")
temp.replace(target)
PY
python -m pointcloud_lab.unified_runner --mode real_dinov3_backbone --paths configs/paths.local.json --gpu 0
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths configs/paths.local.json \
  --protocol configs/training/b_suite/b5_visual_backbone_2ep.json --method b5_dinov3_vitl16 --gpu 0
~~~

### LitePT 算子检查与真实单帧冒烟

从零训练的 `autonomy_lite_only` 和 `autonomy_c_fast` 共用作者独立版 `litept.model.LitePT`。固定代码 `prs-eth/LitePT@436d04801c8151faebe66a1b2d368a9711e7e6aa`，MIT。官方配置 `configs/nuscenes/semseg-litept-small-v1m1.py` 定义四通道和 72 通道点输出。项目复用此骨干，以项目 Batch 6、共同增强和独立语义头从零训练。作者 82.2% 以及官方 Batch 12、50 轮、十组 TTA 另列外部参照。 [MIT](https://github.com/prs-eth/LitePT/blob/436d04801c8151faebe66a1b2d368a9711e7e6aa/LICENSE) · [官方配置](https://github.com/prs-eth/LitePT/blob/436d04801c8151faebe66a1b2d368a9711e7e6aa/configs/nuscenes/semseg-litept-small-v1m1.py)

作者安装说明给出 Torch 2.4.1+cu124。项目继续用现有 Torch 2.5.1+cu124；这个组合与目标 FlashAttention、spconv-cu124、torch-scatter 的实际 ABI 尚须在 H800 验证。纯 PyTorch PointROPE 是官方回退，CUDA 编译的起点为固定 `setup.py` 里的 sm_90。先记录实际包版本和回退类型。如果要替换包或自行编译，只在同一 Torch/CUDA 的独立 Conda 副本和单独构建目录做。保留另一份源码检出供导入审计。 [官方环境](https://github.com/prs-eth/LitePT#environment) · [固定 PointROPE 构建](https://github.com/prs-eth/LitePT/blob/436d04801c8151faebe66a1b2d368a9711e7e6aa/libs/pointrope/setup.py)

~~~bash
# 先审既有 litept_repro 或已登记原位源码，确认缺失才使用下列新检出路径。
mkdir -p /home/jovyan/zzx/pointcloud/workspace/third_party
litept_repo="/home/jovyan/zzx/pointcloud/workspace/third_party/litept"
litept_pin=436d04801c8151faebe66a1b2d368a9711e7e6aa
if [[ ! -e "$litept_repo" ]]; then
  git clone --no-checkout https://github.com/prs-eth/LitePT.git "$litept_repo"
  git -C "$litept_repo" switch --detach "$litept_pin"
fi
python -m scripts.check_litept_resources --repo "$litept_repo"
# 在本独立检出的 configs/paths.local.json 中登记 litept_repo 与 litept_commit。
python -c 'import torch, flash_attn, spconv.pytorch, torch_scatter; print(torch.__version__, torch.version.cuda)'
~~~

~~~bash
# 仅在现有依赖不兼容或需要对照 CUDA PointROPE 时执行。
env_path=/home/jovyan/zzx/pointcloud/workspace/resources/litept/env-t251
mkdir -p "$(dirname "$env_path")"
conda create -p "$env_path" --clone "$CONDA_PREFIX"
conda activate "$env_path"
python -c 'import torch; assert torch.__version__ == "2.5.1+cu124"; print(torch.version.cuda)'
nvcc --version
mkdir -p /home/jovyan/zzx/pointcloud/workspace/tmp
pointrope_build=$(mktemp -d /home/jovyan/zzx/pointcloud/workspace/tmp/pointrope.XXXXXX)
cp -R "$litept_repo/libs/pointrope" "$pointrope_build/src"
python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$pointrope_build/wheels" "$pointrope_build/src"
python -m pip install --no-deps "$pointrope_build"/wheels/pointrope-*.whl
~~~

若克隆环境的扩展缺失，可以仅在该环境获取对应构建。spconv 与 cumm 每次只保留一套 CUDA 变体。不要把下载命令用于已通过导入的扩展。先根据 pip 的平台结果、Python ABI、`torch._C._GLIBCXX_USE_CXX11_ABI` 和 CUDA 工具链选轮子。下面三个下载/构建项各自独立，根据缺项执行。安装所选包后再次运行真实冒烟。 [spconv-cu124](https://pypi.org/project/spconv-cu124/2.3.8/) · [PyG Torch 2.5/cu124 wheel](https://data.pyg.org/whl/torch-2.5.0%2Bcu124.html) · [FlashAttention 固定发布](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.4.post1)

~~~bash
wheel_dir="/home/jovyan/zzx/pointcloud/workspace/resources/litept/wheels"
mkdir -p "$wheel_dir"
python -m pip download --only-binary=:all: --dest "$wheel_dir" 'spconv-cu124==2.3.8'
python -m pip download --only-binary=:all: --no-deps --no-index \
  --find-links 'https://data.pyg.org/whl/torch-2.5.0%2Bcu124.html' \
  --dest "$wheel_dir" 'torch-scatter==2.1.2+pt25cu124'
python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" 'flash-attn==2.7.4.post1'
~~~

将 `prior` 设置为当前实际前序项目批次。在该批次终态并获批后按[纯点冒烟段](#纯点云两轮与充分训练)验证。先跑 `--mode real_litept_backbone` 的合成点 CUDA 正反向、AMP、更新和严格加载。记录 Torch、GPU 计算能力、扩展版本及实际编译/回退路径。再跑 `autonomy_lite_only` 的真实纯点单帧恢复及 `autonomy_c_fast` 的真实融合单帧。后者复用[自主结构的按方法冒烟入口](#自主基础网络实验)。真实回执通过后才放行 PT-01 或 C-Fast；Torch ABI 或回退路径变更须重新核对效果。

作者分割权重只用于另行核准的官方权重复评。模型库修订 `a8e76e92efbb2061639f5c683968bc5d248ee002` 标为 MIT。原件 152,723,619 字节，哈希与许可证登记在校验脚本。该修订的模型目录只发布 checkpoint，配置从上述固定 Git 提交取。作者权重头和键的公开复评入口仍按作者仓库执行。 [作者模型库](https://huggingface.co/prs-eth/LitePT) · [发布文件身份](https://huggingface.co/api/models/prs-eth/LitePT/tree/a8e76e92efbb2061639f5c683968bc5d248ee002/nuscenes-semseg-litept-small-v1m1/model)

~~~bash
# 可选，独立下载作者复评原件。项目随机训练可跳过。
mkdir -p /home/jovyan/zzx/pointcloud/workspace/resources/litept/reference
revision=a8e76e92efbb2061639f5c683968bc5d248ee002
reference="/home/jovyan/zzx/pointcloud/workspace/resources/litept/reference/nuscenes_litept_s_best.pth"
if [[ ! -e "$reference" ]]; then
  curl --fail --location --output "$reference.part" \
    "https://huggingface.co/prs-eth/LitePT/resolve/$revision/nuscenes-semseg-litept-small-v1m1/model/model_best.pth"
  python -m scripts.check_litept_resources --repo "$litept_repo" --author-weight "$reference.part"
  mv -n "$reference.part" "$reference"
fi
python -m scripts.check_litept_resources --repo "$litept_repo" --author-weight "$reference"
~~~

### SemanticSTF 真实天气验证

在 `configs/paths.local.json` 设置 `semanticstf_root` 为已授权解包目录的绝对路径。目录需提供 `val/val.txt` 的 250 条官方记录、`val/velodyne`、`val/labels`、`val/images`，及 `calib` 下的左相机和外参 JSON。统一队列用同一批 nuScenes 训练权重，对 SemanticSTF 校正左相机流式计算共同 9 类和雪、雨、轻雾、浓雾的原始点指标。预览会区分缺少验证集的天气任务。与 `EXP-L2` 同一次启动会共享训练节点。

~~~bash
suite=configs/training/phase4_b1_b25_suite.json
bash scripts/start_campaign.sh phase4_weather_r01 --plan "$suite" --group EXP-B-WEATHER --preview
bash scripts/start_campaign.sh phase4_weather_r01 --plan "$suite" --group EXP-B-WEATHER
~~~

### B8 点云预训练探针

本组使用作者 Pointcept 的统一 PTv3 接口，选择 Sonata-small、原论文 Concerto-base 和 Utonia-tiny。各自与同结构冻结随机初始化成对训练十轮。输入统一为 nuScenes 几何，缺 RGB 和法线用各模型的中性值，保持各自作者体素配置。按官方逆映射将特征返回到 DITR 采样点。结果权重仅存探针，原预训练权重从快照登记的固定路径恢复。

该组需要 Python 3.10+、Torch 2.10+，以及和该 Torch ABI 兼容的 DITR CUDA 扩展。请在单独验证的环境启动，本手册前面的 Torch 2.5 队列可继续运行。预览会单独报告环境版本或权重不足。获取前核对各权重的研究使用条款。[作者接口及权重说明](https://github.com/Pointcept/PointTransformerV3/tree/4e277e6802eb3a6299fd71f707394d918b96f5fc)

~~~bash
suite=configs/training/phase4_b1_b25_suite.json
repo="/home/jovyan/zzx/pointcloud/workspace/third_party/official_ptv3"
pin=4e277e6802eb3a6299fd71f707394d918b96f5fc
if [[ ! -d "$repo/.git" ]]; then
  mkdir -p /home/jovyan/zzx/pointcloud/workspace/third_party
  git clone https://github.com/Pointcept/PointTransformerV3.git "$repo"
fi
git -C "$repo" switch --detach "$pin"
# 逐条审阅输出并仅登记于新检出的本地 paths，脚本不直接写注册表。
for preset in sonata_small concerto_origin utonia_tiny; do
  python -m pointcloud_lab.prepare_point_probe --repo "$repo" --preset "$preset"
done
bash scripts/start_campaign.sh phase4_point_probe_r01 --plan "$suite" --group EXP-B-POINT-FM --preview
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths configs/paths.local.json \
  --protocol configs/training/b_suite/b8_point_foundation_probe_10ep.json \
  --method b8_utonia_tiny_pretrained --gpu 0
bash scripts/start_campaign.sh phase4_point_probe_r01 --plan "$suite" --group EXP-B-POINT-FM \
  --method b8_utonia_tiny_pretrained
~~~

### B6 状态空间、B9 注入位置和 B16 训练机制

B6 按 Morton 和 Hilbert 序列做每帧双向对角状态空间残差。核保留最近 128 个位置，和只保留零时滞的等结构控制做两轮及十轮比较。B9 固定等容量残差和可见点，比较编码前、解码后及原四级注入。B16 组比较联合训练、MMPareto、普通 SAM 和 M-SAM 的 DITR 任务适配。每种优化机制保留两轮和十轮完整配对。M-SAM 使用有效投影点的单模态类别响应分摊融合损失，记录模态贡献和原始优化步。[M-SAM 作者论文](https://openreview.net/pdf?id=22O1ejTxj3)

~~~bash
suite=configs/training/phase4_b1_b25_suite.json
bash scripts/start_campaign.sh phase4_point_ssm_r01 --plan "$suite" --group EXP-B-POINT-SSM --preview
bash scripts/start_campaign.sh phase4_fusion_position_r01 --plan "$suite" --group EXP-B-FUSION-POS --preview
bash scripts/start_campaign.sh phase4_modality_sam_r01 --plan "$suite" --group EXP-B-MM-SAM --preview
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths configs/paths.local.json \
  --protocol configs/training/b_suite/b16_modality_sam_2ep.json --method b16_msam --gpu 0
~~~

使用常规启动命令时只选择完成真机冒烟的组。有仍在运行的前序时，通过 `--after runs/PREVIOUS_RUN_ID` 串接。位置、优化机制、点云探针和 S/14 的独立验证默认只保存指标。

### B12 可学习的相机外参补偿

EXP-B-SE3 使用 nuScenes 原标定和可追溯的相机坐标系扰动。六个方法从相同 DITR 权重训练两轮，数据配方为 30% 原标定和 70% 每相机独立的随机旋转和平移。三轴旋转向量分量范围为 ±3°，平移分量范围为 ±0.20 m。评测涵盖原标定、±0.5°/±3° 偏航、俯仰、横滚、横向平移和一个复合条件。

补偿器以十三个候选汇聚点云和图像特征，推理用预测的外参重算像素、深度及可见性。主要对照训练相同的补偿头和辅助损失，融合使用原输入投影。另有固定中心、局部偏移和已知合成逆变换参考。流式回执记录原始点及 0–15 m、15–35 m、35 m 以上距离指标、各相机访问的角度与平移误差，以及同为可见点的前后重投影误差。真实车辆漂移评测需要额外的独立参考标定。

~~~bash
suite=configs/training/phase4_b1_b25_suite.json
protocol=configs/training/proposal_camera_calibration_2ep.json
bash scripts/start_campaign.sh phase4_extrinsic_r01 --plan "$suite" \
  --group EXP-B-SE3 --method p_calib_se3 --preview
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths configs/paths.local.json \
  --protocol "$protocol" --method p_calib_se3 --gpu 0
bash scripts/start_campaign.sh phase4_extrinsic_r01 --plan "$suite" \
  --group EXP-B-SE3 --method p_calib_se3
~~~

指定学习组会自动带上原始 DITR、固定中心和等容量辅助控制。需要局部偏移与已知逆变换参考时选择完整组。已有控制器仍在运行时，追加 `--after runs/PREVIOUS_RUN_ID`。

### 官方 FreqFusion 与 Rein 资源

两组从 DITR 权重初始化，额外模块在本项目监督下训练。FreqFusion 使用 CUDA CARAFE。在服务器的 Pointcept 环境核对 mmcv.ops.carafe 可用，编译时匹配现有 Torch、CUDA 和 H100 架构。Rein 使用作者发布的 simple_reins 特征适配器。[FreqFusion 官方仓库](https://github.com/Linwei-Chen/FreqFusion) · [Rein 特征代码](https://github.com/w1oves/Rein/tree/train/simple_reins)

~~~bash
mkdir -p /home/jovyan/zzx/pointcloud/workspace/third_party
freq_repo="/home/jovyan/zzx/pointcloud/workspace/third_party/freqfusion"
freq_pin=3fb0c70637a3c194fb74294d3ce4681958b26241
rein_repo="/home/jovyan/zzx/pointcloud/workspace/third_party/rein"
rein_pin=38b688ea7236b0aa58d1186dcaf37a240816bd81
if [[ ! -d "$freq_repo/.git" ]]; then
  git clone https://github.com/Linwei-Chen/FreqFusion.git "$freq_repo"
fi
if [[ ! -d "$rein_repo/.git" ]]; then
  git clone --branch train https://github.com/w1oves/Rein.git "$rein_repo"
fi
git -C "$freq_repo" switch --detach "$freq_pin"
git -C "$rein_repo" switch --detach "$rein_pin"
python - "$freq_repo" "$freq_pin" "$rein_repo" "$rein_pin" <<'PY'
import json
import sys
from pathlib import Path

target = Path("configs/paths.local.json")
cfg = json.loads(target.read_text())
cfg.update(zip(("freqfusion_repo", "freqfusion_commit", "rein_repo", "rein_commit"), sys.argv[1:]))
temp = target.with_suffix(".json.tmp")
temp.write_text(json.dumps(cfg, indent=2) + "\n")
temp.replace(target)
PY
python -c 'from mmcv.ops.carafe import carafe, normal_init, xavier_init; print(carafe.__module__)'
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-B-IMG --method b3_official_freqfusion --preview
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-B-IMG --method b4_official_rein --preview
~~~

### 从单组开始

先确认旧的已授权 runs/ 中的 queue.json、status.json 和实际权重。旧快照的控制器可能早于项目锁。如果有未结束批次，使用 --after 指向该批次。查看显卡时显式使用 nvidia-smi -i 0,1，只在项目根目录操作。新队列使用同一控制器分配两张卡，每卡一个任务。

~~~bash
cd /home/jovyan/zzx/pointcloud
git pull --ff-only
conda activate pointcept-torch2.5.0-cu12.4
python -m pointcloud_lab.campaign --plan configs/training/phase4_b1_b25_suite.json --preview
python -m pointcloud_lab.campaign --plan configs/training/phase4_b1_b25_suite.json --group EXP-B-POINT --method b14_null --preview
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths configs/paths.local.json \
  --protocol configs/training/b_suite/b6_b14_point_fusion_2ep.json --method b14_null --gpu 0
~~~

真实入口读取一帧（历史输入挑选有真实前序的帧），复用正式数据及优化器配置，检查有限损失、梯度/参数更新和重载推理，将轻量 JSON 打印到控制台。实际 AMP 值、点数、CUDA 峰值和状态在回执中。其他代表性方法替换为 b9_path_consistency、b19_unshared_slkd 等，并使用对应配置。当前本地只有模拟与静态证据。

选择完成必要核验的组并用新 run ID 启动：

~~~bash
bash scripts/start_campaign.sh phase4_correspondence_r01 \
  --plan configs/training/phase4_b1_b25_suite.json --group EXP-B-POINT --method b14_null
~~~

省略 --method 选择组，省略 --group 选择全部已配置分支。预览列出的设计项、未接入依赖或外部资源未配置分支另行显示。选定同协议的已完成既有队列可使用 --after 指定，保留条件一致且路径可读的结果。中断后使用现有 resume_campaign.sh。活着的同队列子进程由控制器接管。失去进程但仍为 running 且存在完整断点的训练自动续一次；真实运行报错保留日志并由独立任务继续。

- DINOv3 本地路径字段为 dinov3_repo、dinov3_commit、dinov3_vitl16_weight。使用官方授权的 ViT-L/16 权重和原始文件名，核对官方代码与许可证。B5 比较输入固定 448×672。
- LitePT 本地路径字段为 litept_repo、litept_commit。使用官方独立实现，检查 FlashAttention、spconv 及 PointROPE 依赖的兼容性。B8 四组使用统一末端融合、从头训练点分支，DINOv2 预训练子树来自兼容基线权重。LitePT 严格依赖例见[官方源码](https://github.com/prs-eth/LitePT)，DINOv3 权重许可与接口见[官方仓库](https://github.com/facebookresearch/dinov3)。
- 前一关键帧 LiDAR 和图像实验默认从 data_root/raw/v1.0-trainval/sample.json 读取场景关系，特殊布局使用 paths.local.json 中的 nuscenes_samples。统计历史图像新增覆盖使用既有 view_coverage.py。历史图像模型只读取早于当前 LiDAR 的曝光，使用同场景位姿对齐，无状态配对在 TTA 中不会重复写入。用相同 0、1、3 路保留条件比较历史同样掉线与仅当前掉线。
- D0 使用 run_diagnostics --task d0_stratified，提供相同 tokens 的融合和纯点云预测目录，按原点索引流式统计。evaluate 的 --injection-stages none、0 至 3、drop0 至 drop3 分别用于 24 帧同权重干预，编号 0/1/2/3 对应从粗到细的 dec3/dec2/dec1/dec0。原视觉池化使用 segment_csr 的 max 归约。--counterfactual 支持中心擦除、纹理移位和投影类别区域干预。语义干预使用 class_erase 或 class_texture，搭配可重复的 --counterfactual-class 指定 nuScenes 训练类 ID。干预在原始图像上先于 TTA，使用逐点标签仅为划定诊断区域。

### B20 独立校准

用官方 sample.json 将验证序列的场景划分为独立拟合与评价组，同一场景的帧全部处于同一侧。保存两个 lidar token 列表与 lidar token 到 scene token 的映射。分别对每组和每个拟采用的相机条件使用相同模型权重、TTA 和随机种子保存概率。例如：

~~~bash
python -m pointcloud_lab.evaluate --gpu 0 --paths configs/paths.local.json \
  --experiment configs/experiments/default_assignment.json \
  --trained-run runs/SELECTED_TRAIN_JOB --tokens runs/cal_fit_tokens.json \
  --camera-count 3 --calibration-samples-per-frame 1024 --out runs/cal_fit_cam3_r01
~~~

评价侧使用不同的 token 列表和输出目录。按条件登记全部输入目录，运行 fit/eval：

~~~bash
python -m pointcloud_lab.calibration --fit runs/cal_fit_cam3_r01/calibration \
  --eval runs/cal_eval_cam3_r01/calibration --frame-scenes runs/cal_frame_scenes.json \
  --out runs/cal_report_r01
~~~

同一 checkpoint 的 0、1、3、6 路可各提供一组拟合和独立评价目录。全量推理以 nohup 启动并按既有运行规则留 PID 和日志。拟合与评价提供重复帧或重复场景时直接报错。只长期归档 summary，逐点概率属于有依赖的临时产物。

### 大型产物归档和清理

新的 Phase 4 队列将训练断点写入 `model/model_resume.pth`，完成后将评估权重写入 `model/model_last.pth`。已有快照沿用各自保存格式。终态首先导出轻量证据，再检查本队列的评测、直接下游和其他登记批次的权重引用。只有证据齐全、无依赖且审查为 D 的项目登记文件才会自动清理。独立全量重训的优化器断点保留。八个 B9 逐层两轮探针的权重按事先登记的诊断用途审查，短训 mIoU 不参与删除判定。

`weight_retention.json` 分别登记权重与断点等级。A 为保护项，B 为研究模型或依赖项，C 为待确定用途，D 为证据归档后可删除。批次间的 checkpoint/教师引用通过相邻运行的队列、路径和来源凭据检查。尚未登记的计划可在审查文件 `future_dependencies` 中说明，也可主动指定 B。`weights` 与 `resume` 必须各自给出等级和共同 `reason`，`training` 键使用 `queue.json` 中的完整训练 ID。

~~~json
{"schema":1,"training":{"EXP-B-POINT__screen_b9_only_dec0_train":{"weights":"B","resume":"D","reason":"组合消融会复用最终权重","future_dependencies":["下一批逐层组合"]}}}
~~~

~~~bash
run=runs/RUN_ID
record=records/experiments/RUN_ID/final
python -m pointcloud_lab.export_record --run "$run" --record "$record"
cat "$run/weight_retention.json" "$run/retention_plan.json"
python -m pointcloud_lab.artifact_cleanup --run "$run" \
  --review "$run/retention_review.json"
python -m pointcloud_lab.artifact_cleanup --run "$run" \
  --review "$run/retention_review.json" --apply
~~~

先按上面的 JSON 格式将人工决定写到 `retention_review.json`。启动前也可给 `start_campaign.sh` 传入 `--retention-review FILE`，让控制器冻结该决定。日志 `artifact_cleanup.jsonl` 和状态 `artifact_state.json` 记录删除路径和释放空间。与历史协议一致的已清理训练保留完成回执。其新增推理若依赖已删除权重，单独标为阻塞。已有通用产物的 `--policy` 入口继续接受审查后的明确文件清单。

## 预览和启动

保留已验证的 `configs/paths.local.json`。下列预览只读计划，不用数据和 GPU。

~~~bash
cd /home/jovyan/zzx/pointcloud
git pull --ff-only
conda activate pointcept-torch2.5.0-cu12.4
python -m pointcloud_lab.campaign --plan configs/training/proposal_20261126.json --preview
python -m pointcloud_lab.campaign --plan configs/training/fusion_with_legacy_10ep.json --preview
python -m pointcloud_lab.campaign --plan configs/training/proposal_alignment_pilot.json --preview
~~~

两卡可用，只验证正常六路时运行这一条。输出名使用新批次 ID。

~~~bash
bash scripts/start_proposal.sh clean_fusion_10ep_r01
~~~

如果也打算做旧四种 dropout，选用下面这条合并入口。调度器在同一队列内向两卡派发，直接对照共享同一份权重。

~~~bash
bash scripts/start_proposal.sh fusion_with_legacy_10ep_r01 --with-legacy
~~~

两种入口选其一。若服务器有上一批在跑，或要读取已完成的十轮产物，在所选命令末尾加 `--after runs/实际批次名`。该目录应是服务器实际存在的上一批。例如已运行过 11 月 8 日的五组，可用 `--after runs/resource_stage1_20261108_r01`。同一对 GPU 用一个活动控制器。新原生队列等上一批终态后，核对训练种子、预算、数据、最后权重和评价条件，按匹配情况补缺。对照缺少有效产物时才重新执行。已有独立的 11 月 1 日 4px、门控、局部注意力等任务保留自己的快照。[旧队列与恢复](../../../CAMPAIGN_RUNBOOK.md)

单独检验局部对应时选下面的入口，两卡已有批次时同样加 `--after`。这批的三组从同一原权重出发，共用按样本固定的训练抽样，50% 为 clean、25% 为 −3°、25% 为 +3°，图像暗化、点云稀疏和相机掩码均不加入这次额外扰动。其 control 的数据配方有别于正常融合队列，需要独立训练。

~~~bash
bash scripts/start_proposal.sh alignment_pilot_2ep_r01 --alignment
~~~

## 先核查历史图像能新增多少覆盖

这个 CPU 诊断可以与训练独立使用。读取关键帧点云、相机标定、图像尺寸和原始 `sample.json`，通过 `sample.prev` 找同场景前一关键帧，把当前点变换到前一帧 LiDAR 坐标系，再投到历史相机。历史相机曝光必须早于当前 LiDAR。默认从 `data_root/raw/v1.0-trainval/sample.json` 读取元数据，其他布局用 `--samples 实际文件`。可传 `--limit N` 或已有 `--tokens` 文件分析同一批点。[覆盖统计代码](../../../../pointcloud_lab/view_coverage.py)

~~~bash
cd /home/jovyan/zzx/pointcloud
run=coverage_triple_a_persistent_r01
mkdir -p "runs/_launch/$run"
nohup python -u -m pointcloud_lab.view_coverage --condition triple_a --outage persistent \
  --out "runs/$run" > "runs/_launch/$run/console.log" 2>&1 < /dev/null &
echo $! > "runs/_launch/$run/pid"
~~~

临时丢帧取 `--outage current-only` 并换新输出名。持续掉线屏蔽同一组历史相机，当前单帧丢失则允许历史六路。输出 `coverage.json` 包含同帧其余视角能接手的点数、可配对帧中当前全部存活相机均看不到的点数、过去帧新增覆盖数、分母及覆盖率、历史年龄范围。没有上一帧的场景起点单列，分母为零时比例记 null。结果表示静态场景假设下的视锥覆盖；实际可用性和分割收益需再检验。时间邻近的模型仍是待验证的方案。

## 核对结果并同步

三种 GPU 启动器共用 nohup、独立运行目录、日志和代码快照。下面把 `run` 设为实际批次。

~~~bash
run=clean_fusion_10ep_r01
cat "runs/$run/status.json"
tail -n 20 "runs/_launch/$run/console.log"
cat "runs/$run/comparison.csv"
~~~

`comparison.csv` 的同条件差值以百分点计。正常融合看 mean 减同预算 control；缺相机看相同保留子集；对应筛查看 `seed_deltas.csv` 中 p_offset 相对 p_center 的差。固定索引 [0,2,4] 的旧三路成绩与按相机名定义的掩码分别注明。恢复已有控制器用 `bash scripts/resume_campaign.sh "$run"`，先区别控制器退出与整机重启，并保留原现场。复用的权重和成绩在新报告中标来源，不能算独立重复。

终态导出再同步。对应筛查还可用 `python -m pointcloud_lab.proposal_record --run "runs/$run" --snapshot "records/experiments/$run/snapshots/新时间戳.json"` 保存中途快照。旧的三种子批次如已开始，沿用自己的快照和已保存队列。

~~~bash
python -m pointcloud_lab.export_record --run "runs/$run" --record "records/experiments/$run/final"
git pull --ff-only
git add -- "records/experiments/$run" docs/HANDOFF.md docs/EXPERIMENT_MASTER.md docs/EXPERIMENT_MATRIX.md
git commit -m "Record results for $run"
git push origin main
~~~

核对原始回执后再更新交接和总表。记录种子、初始化、预算、数据划分、相机名或扰动、执行提交、复用来源、最终指标和失败原因。大权重、预测和完整日志留服务器。CPU 覆盖分析可单独提交轻量摘要，注明采样范围和分母。

## r03 独立续做

以 [Draft PR #3](https://github.com/66322/pointcloud/pull/3) 的已审核提交建立新的服务器检出。保留原冻结 Phase 4、连续控制器和官方 PTv3 快照。先查 GitHub 最新回执，确认 `continuous_r01` 的阶段、前序终态和已有父权重后，再通过既有 GPU 0/1 共用锁接续。源码、计划及新运行目录均位于 `/home/jovyan/zzx/`。 [任务矩阵与对照](../../../EXPERIMENT_MATRIX.md#2026-12-05-claude-续做-r03)

本地无资产预览，及服务器将来使用同一命令显式增加 `--paths "$paths"` 做资源筛查。

```bash
python -m pointcloud_lab.campaign --plan configs/training/research_continuation_r03.json --preview --preview-details
python -m pointcloud_lab.campaign --plan configs/training/research_continuation_r03.json --group EXP-R03-METRIC-LOCAL --preview
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --protocol configs/training/r03_metric_local.json --method p_offset_metric_local --gpu 0 --preview
```

实际派发前核对真实源帧的有效投影、每相机变换后内参、完整/部分/全部缺图、第一步 AMP 更新和预期参数梯度。先复用同训练预算与有效版本已证实匹配的直接对照。对于冻结 Phase 4 训练权重，分别核对有效初始化、更新预算、数据变换和源码，合格的旧权重可用于当前版本的独立评测，不因现有分数缺场景边车直接重训。未证实可复用的预览节点仍为计划节点。场景统计路径需要原始 nuScenes `sample.json`、原点标签和验证索引。

新评测默认流式写出 `scene_confusions.json`，同时留档门、候选覆盖、原始像素投影位移及分层摘要。点预测通过 fragment 索引还原并核对标签顺序，整场景配对摘要区分完整 val 与同子集。可在本地对两个完成评测目录执行以下命令。需要正式检验时，先确认场景可交换性和多重比较口径，再显式设置 `--permutations`。

```bash
python -m pointcloud_lab.compare --reference "$reference" --candidate "$candidate" --scene-confusions --out "$comparison"
python -m pointcloud_lab.receipt_index --run-id "$run_id" --suite r03
```

服务器后续采集仍使用 `python -m scripts.collect_server_receipts --run "$run"` 的既有轻量回执入口。原计划中的 74 个冻结视觉风险节点以登记 ID、原始回执、代表 CUDA 样例和独立补跑批次继续管理。 [风险表](../../../../records/analyses/phase4_invalid_visual_risk_20261203.md) · [分项复核](../../../../records/analyses/claude_review_20261205.md)

VINO 先检查独立作者环境与公开户外权重，再用 `python -m scripts.prepare_vino --help` 生成单卡作者配置的预检。该入口只读取路径与固定源码，输出拟执行参数。真实权重加载、法向预处理、CUDA ABI、验证集索引和推理精度分别留档。 [VINO 执行设计](../../../research/claude_continuation_20261204.md#vino-预检与复现分臂)

## 2026-12-05 r04 接续与资源

[Draft PR #3](https://github.com/66322/pointcloud/pull/3) 使用独立方案 `configs/training/research_methods_r04.json`。完整预览七组共 19 训、87 评，含 15 个新实验臂和 4 个既有父臂。六组 Proposal 共享可合并的训练节点与评测；原生路由三臂另走 HET 入口。项目内采用 seed 20261101、Batch 6、两轮初筛。正式效果、H800 显存和吞吐待回执。

### 单组检查与跨快照接续

以下预览从独立检出中执行，服务器仍运行 PR #2 快照时也可在本机运行。第二条在将来用真实路径加 `--paths "$paths"` 做资源检查。实验条件、场景统计和直接对照由方案固定。

```bash
suite=configs/training/research_methods_r04.json
python -m pointcloud_lab.campaign --plan "$suite" --preview
python -m pointcloud_lab.campaign --plan "$suite" --group EXP-R04-TOKEN-TEMPLATE --preview --preview-details
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke --protocol "$suite" \
  --method p_offset_token_template --gpu 0 --preview
```

1. GitHub 拉取 PR #3 分支到独立检出，使用本地忽略文件登记资源。原 PR #2 的活动快照、队列、控制器与输出继续分别保留。等实际回执确认在用批次结束、既有控制器退出及 GPU 0/1 可用，再按既有项目控制器锁执行新作业。一次仅有一个项目 GPU 批次。
2. 优先核对四个历史父臂 `p_offset`、`p_offset_metric`、`p_center`、`p_asym_independent`。复用需要一致的有效模型实现、初始化与训练预算、数据划分和变换、标签空间、点顺序，以及权重 SHA。旧评测还需同条件和场景证据。对已有合格权重、缺新条件或场景边车的臂，按新版本 `evaluate --trained-run` 向新目录补所缺评测。跨快照模型可证明同算法但自动复用未识别时，用所属训练配置的 `train --method` 显式运行新增候选，逐条件使用 `evaluate` 接上已核对的旧父臂。检查明细后再整组派发，避免默认节点重复历史训练。
3. 新组和同运行时缺项用已有 `scripts/start_campaign.sh`，沿用 `--after` 指向真实先前批次。先取各组代表臂一帧更新回执，再跑现有两轮配对。保留原点混淆、范围/深度/可用性、原生路由 projected rows 及耗时。短训用于归因与可行性筛查。单次负结果先核查观测条件与训练预算。

有新回执后使用 `python -m pointcloud_lab.receipt_index --run-id "$run_id" --suite r04`。Proposal 的同条件数据满足原点和场景契约时继续用 `pointcloud_lab.compare --scene-confusions`。

### VINO 与 Volt 的作者复现和项目配对

| 轨道 | 模型与预算 | 证据口径 |
|---|---|---|
| 作者线性 | 固定作者提交，Volt-B、户外 stage1 与 stage2 各一臂，原配置 Batch 4 / 5 轮 | 16 类、官方 Train/Val 十扫元数据、原生验证与十组 TTA。记录单卡执行口径和权重 SHA。先跑同一原点输入、标签逆映射及一批真实 CUDA |
| 作者微调 | 固定作者提交与公开初始化，原配置 Batch 16 / 3 轮 | 单列复现计划，记录资源与划分。作者监督 Volt-B 成绩另作公开参照 |
| 项目线性探针 | random、stage1、stage2 三种初始化各自配纯点／实时 RGB。在一个初始化内冻结相同 Volt、同一头起点，Batch 6 / 两轮，seed 20261101 | 六个训练臂，加每个纯点一次与每个 RGB 的 clean、only_front、none 三条件，共 12 个去重评测定义。两个不同预训练权重之间的差异单列。作者公布的成绩进入其原协议表 |

作者权重的下游 CheckpointLoader 把 `state_dict` 的点骨干键映射到 `module.backbone.*`。项目适配直接严格加载 Volt，接受作者无前缀键或统一 `module.` 前缀，缺键和多键报错。真实 release tensor 仍待本机或真机读入。作者输入是 `strength / 255` 加估计法向的六项外积投影，按 5 cm 体素索引输入 Volt-B。12 层、宽度 768、最后 3 层拼接为 2304 维，通过原生逆索引对齐传入点。项目用小规模调度验证，作者训练、监督及预训练成绩各有独立表格。stage2 用同步图像的教师特征做预训练，运行期纯点臂无实时图像。项目独立 RGB 臂按投影提取冻结 DINOv2-S/14 token，取有效视图均值，零初始化无偏置残差后进入同一语义头。训练固定按 LiDAR token 以 25% 全缺、25% 仅前、50% 六路模拟，保持两臂点增强 RNG 一致。标定仅使用原始 LiDAR 点，像素和有效掩码沿作者原点索引同步采样。全缺图时颜色编码器调用为零。延迟、显存和正式分数待测。 [作者论文](https://arxiv.org/html/2611.07176v1) · [权重发布](https://huggingface.co/adrkruse/VINO) · [点云配置](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/configs/nuscenes/semseg-vino-lin.py) · [timm 视觉权重](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/tree/4610ca1)

独立 VINO 环境使用 Linux x86_64、Python 3.12、Torch 2.8.0 / CUDA 12.6、torchvision 0.23、spconv-cu126、FlashAttention、torch-scatter 和作者本地 pointops/pointgroup_ops/pointseg。按固定源码的依赖文件构建。项目 DITR 与 LitePT 沿用各自已登记环境。LitePT-S 复用已有 C-Fast、原生纯点与末端融合，下一台电脑按已固定的 LitePT 源和现有真帧入口验证 CUDA、FlashAttention、PointROPE 和严格加载。随机 Volt 是同一作者网络的初始化控制，无须再移植一个 Volt。 [VINO 依赖](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/pyproject.toml) · [LitePT 已有入口](#litept-算子检查与真实单帧冒烟)

```bash
# 以下命令默认只预检，路径指向将来已准备的本地资产。
python -m scripts.prepare_vino --source "$vino_source" --data-root "$vino_data" \
  --weights-dir "$vino_weights" --run-dir "$author_run" --python "$vino_python" \
  --gpu 0 --stage 1 --track linear
"$vino_python" -m scripts.vino_online --source "$vino_source" --data-root "$vino_data" \
  --out "$probe_out" --initialization stage1 --point-weights "$vino_weights/vino_outdoor_stage1.pth" \
  --arm rgb --camera-root "$ditr_data" --train-info "$camera_train_info" \
  --val-info "$camera_val_info" --rgb-weights "$timm_dino_local" --gpu 0
```

项目入口将来在空窗追加 `--run` 才进入作者训练器，并检查固定源码、资产、专用新输出目录、项目锁与所选设备使用状态。点云和 RGB 均用同一个 launcher。换成 `--arm point` 时省略相机与 RGB 参数。随机初始化省略点权重参数。项目评测用训练产出的明确 checkpoint，传 `--checkpoint`，为每条件选新路径和 `--eval-views`。用 `probe_inputs.json` 记录作者基础配置、权重、索引和评测 checkpoint 摘要。先核对 train/val 的 LiDAR token 和扫描路径、真实法向和七通道、原点大小、至少一次权重严格加载、AMP 更新及缺图。随后才安排两轮配对。

### 74 项冻结视觉风险的独立验证

以下 12 月 4 日 14:52:06 的归档是风险表历史基点。12 月 6 日 15:35 回执仍无 74 项的新资格证据。离线检查 28 训、46 评的全部 74 个登记 ID 均为 pending。当前活跃进度以新的真实回执为准。 `c17e194` 在本地对象和 GitHub 提交端点均未解析，实际部署源码、补丁和有效池化血缘需新回执确认。 [风险原始登记](../../../../records/analyses/phase4_invalid_visual_risk_20261203.md) · [最后稳定快照](../../../../records/server_uploads/phase4_full_20261130_r01/20261204_065206_682483_UTC/progress.json)

- 接到真实归档后先用 `scripts.check_visual_risk_queue --queue` 按冻结 ID 只读筛选。记录完整源码 SHA、快照 SHA、固定 DITR SHA、权重摘要和实际首步 AMP。索取与 `c17e194` 对应源码包或提交，在独立本地检出逐段核对 `validity.masked_visual_max` 与 legacy CSR 路径，作输入、归约、梯度和检查点血缘对照。视觉候选 NaN 传播与 Valid Pool/Valid Both 的首步数值问题各用自己的回执。
- 保留 B12 Dynamic、B13 Min Pool 3×3、B14 Semantic Only、B23 Valid Mean、B23 Attention 的五个旧/修正直接对照。用既有 `STAGE1-DIAG-05-VISUAL` 验证同初始化同 batch、有效候选数、loss、unscaled gradient、AMP step 与权重。另用 `STAGE1-DIAG-05` 验证有效池化路径或登记通过证明。真实 CUDA 代表项先于组内扩展。
- 合格训练和完整评测直接引用原 ID。有合格权重而原评测的遮罩分支有影响时，先同 checkpoint 和同 frame/TTA 配对补评。若原训练实证受污染，只复训对应最短合格对照及确有依赖的评测。缺血缘先标为待核，缺权重先查留存回执。补修批次、产物目录和轻量回执单独编号，附原 ID 映射，原实验定义和已经归档的原件各自保留。
- 每条受影响链保留冻结任务 ID、父 ID、完整 `c17e194…` SHA 或可核源码包、执行补丁与文件摘要、DITR 上游 SHA、实际 train/eval 分支、相机条件和权重摘要。对五个候选归约核对全有效、部分无效、全无效，以及无效值 NaN/Inf 是否在归约前排除。对 Valid Pool／Both 另核原点逆映射、CSR/Scatter、有梯度归约和 AMP step。收到完整证据后将以下分支写入原风险表的后续分析。

| 所获证据 | 资格决定 |
|---|---|
| 训练和评估均未触及问题，或同输入输出及必要梯度证实与修正路径等价 | 复用原权重和匹配评测，保留原任务状态与实际源码身份。 |
| 训练合格，误差仅在评测或原点统计路径 | 独立同权重、同帧同 TTA 补评。保留旧指标并注明适用条件。 |
| 训练前向、梯度或更新受影响，或证实训练产物不能支撑新对照 | 优先修正后配对代表首步，证实后对受影响的原预算臂补训和依赖评测。 |
| 源码/运行身份、训练状态或权重证据待收 | 保持待核。原快照中的 74 个 ID 不因某个代表显卡测试通过而批量放行。 |

## 增量资源与真实首步

部署时由获授权操作者在 `/home/jovyan/zzx/` 下从 [Draft PR #3](https://github.com/66322/pointcloud/pull/3) 选定已审核的完整提交，检出到独立目录。下文 `$lab` 指该独立检出，`$paths` 指它为 DITR 单独准备的本地路径文件，`$phase4` 指原冻结批次，`$maint` 指实际已归档的增量维护 ID。任何带 `--run` 或 `--authorize-maintenance` 的命令以 [自然边界](../../../CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续) 所列条件为准。CPU 下载和文件预检可先做，独立安装和构建产生的文件、缓存及临时文件均位于 `/home/jovyan/zzx/`。

### VINO 环境、数据和已核验发布摘要

| 资源 | 固定版本或文件 | SHA-256 |
|---|---|---|
| VINO/Volt 源码 | `AdrianKruse/VINO@16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2`，用同一提交的 `uv.lock` | Git 完整提交 |
| 户外 stage1 | HF `adrkruse/VINO@cb9c7e6b88a0cd92640e05164194d589801d4db5`，`vino_outdoor_stage1.pth`，343,119,145 字节 | `1ae4b92954b42b8d22321032d24a1c7d90fbbe33f91d7129274ed12cfcdbbc84` |
| 户外 stage2 | 同一发布修订，`vino_outdoor_stage2.pth`，343,119,145 字节 | `5dd91840c260faa6eb52e47255229767d11fbcafc03de169742a3ae655b057a1` |
| RGB DINOv2-S/14 | HF `timm/vit_small_patch14_dinov2.lvd142m@4610ca143709d58a633b6397a74412c2c3842454`，`model.safetensors`，88,240,510 字节 | `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081` |

目标环境为 Linux x86_64、Python 3.12、Torch 2.8.0/cu126、torchvision 0.23.0、spconv-cu126、FlashAttention、torch-scatter 及作者本地 pointops、pointgroup_ops、pointseg。编译选择与 Torch ABI 匹配的 CUDA 12.6 工具链及 sm_90，保留 `uv pip freeze` 和扩展实测。作者环境从与 DITR 无关的解释器启动，下载和构建也使用独立目录。 [作者依赖与锁](https://github.com/AdrianKruse/VINO/tree/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2) · [Volt 发布元数据](https://huggingface.co/api/models/adrkruse/VINO/revision/cb9c7e6b88a0cd92640e05164194d589801d4db5?blobs=true) · [RGB 发布元数据](https://huggingface.co/api/models/timm/vit_small_patch14_dinov2.lvd142m/revision/4610ca143709d58a633b6397a74412c2c3842454?blobs=true)

```bash
workspace=/home/jovyan/zzx/pointcloud/workspace
base="$workspace/resources/vino"
source="$workspace/third_party/VINO"
weights="$base/weights"
export TMPDIR="$base/tmp" UV_CACHE_DIR="$base/cache/uv" UV_PYTHON_INSTALL_DIR="$base/python"
export UV_PROJECT_ENVIRONMENT="$base/env" XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf"
export TORCH_HOME="$base/cache/torch" PIP_CACHE_DIR="$base/cache/pip" UV_LINK_MODE=copy
mkdir -p "$TMPDIR" "$weights" "$(dirname "$source")"
if [[ ! -e "$source" ]]; then
  git clone --no-checkout https://github.com/AdrianKruse/VINO.git "$source"
  git -C "$source" switch --detach 16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2
fi
test "$(git -C "$source" rev-parse HEAD)" = 16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2
test -z "$(git -C "$source" status --porcelain)"
CUDA_VISIBLE_DEVICES='' TORCH_CUDA_ARCH_LIST=9.0 uv sync --project "$source" --locked --python 3.12
vino_python="$UV_PROJECT_ENVIRONMENT/bin/python"
CUDA_VISIBLE_DEVICES='' "$vino_python" -B -c 'import torch, torchvision, spconv.pytorch, flash_attn, torch_scatter, pointops, pointgroup_ops, pointseg; assert torch.__version__.split("+")[0]=="2.8.0" and torch.version.cuda=="12.6"; print(torch.__version__, torchvision.__version__)'
uv pip freeze --python "$vino_python" > "$base/installed.txt"

fetch_checked() {
  local url="$1" dest="$2" digest="$3" part
  if [[ ! -e "$dest" ]]; then
    part=$(mktemp "$dest.XXXXXX")
    curl --fail --location --retry 3 --output "$part" "$url" || return
    printf '%s  %s\n' "$digest" "$part" | sha256sum --check --status || return
    mv -n -- "$part" "$dest"
  fi
  printf '%s  %s\n' "$digest" "$dest" | sha256sum --check
}
release=https://huggingface.co/adrkruse/VINO/resolve/cb9c7e6b88a0cd92640e05164194d589801d4db5
fetch_checked "$release/vino_outdoor_stage1.pth" "$weights/vino_outdoor_stage1.pth" 1ae4b92954b42b8d22321032d24a1c7d90fbbe33f91d7129274ed12cfcdbbc84
fetch_checked "$release/vino_outdoor_stage2.pth" "$weights/vino_outdoor_stage2.pth" 5dd91840c260faa6eb52e47255229767d11fbcafc03de169742a3ae655b057a1
fetch_checked https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/4610ca143709d58a633b6397a74412c2c3842454/model.safetensors \
  "$weights/dinov2s14.safetensors" 04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081
```

原始数据用已授权 nuScenes v1.0 trainval 点云、lidarseg 和 **panoptic**，需要 RGB 时另有六路 JPEG 与相机标定。Volt 的固定读取器将 `samples/LIDAR_TOP` 的 float32 原点按每行 5 项读取，lidarseg 为同点序 uint8，panoptic 为标签同长的 `npz["data"]`。VINO 通过作者 info 中的 `lidar_token/lidar_path/gt_segment_path/gt_panoptic_path` 定位数据，训练 28,130 帧、验证 6,019 帧。点模型使用强度和六项法向外积，法向经固定作者在线变换生成。相机分支用单独的 DITR train/val info，先以 `lidar_token` 联接，再核对原始扫描相对路径，并检查每相机尺寸及变换后的投影。 [nuScenes 官方下载](https://www.nuscenes.org/nuscenes) · [VINO 原生数据读取器](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/pointcept/datasets/nuscenes.py)

如果现有索引缺 `gt_panoptic_path`，在新目录生成作者索引。作者脚本同时读取 v1.0-test 元数据与其依赖数据，trainval 和 test 共享 `raw` 根目录。已有合格 VINO train/val 索引时直接复用，不为项目探针额外下载 test。预处理依赖单独安装。 [固定预处理脚本](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_info.py)

```bash
# raw_nuscenes 指项目现有的绝对数据根。新目录用 raw 符号链接复用原件。
vino_data="$base/nuscenes"
mkdir -p "$vino_data"
if [[ ! -e "$vino_data/raw" ]]; then ln -s -- "$raw_nuscenes" "$vino_data/raw"; fi
test -d "$vino_data/raw/panoptic/v1.0-trainval"

# 仅当没有匹配的原生索引时执行，输出须是新目录。
uv venv --python 3.12 "$base/preprocess"
uv pip install --python "$base/preprocess/bin/python" 'nuscenes-devkit==1.2.0'
CUDA_VISIBLE_DEVICES='' "$base/preprocess/bin/python" -B \
  "$source/pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_info.py" \
  --dataset_root "$vino_data/raw" --output_root "$vino_data" --max_sweeps 10
```

用已授权数据生成的可信本地 pickle 检查每个 split 的帧数、token 唯一性与原件抽样。以下预检不会启动 CUDA。正式训练前还需单卡真实首步。作者线性、端到端微调使用 `--track linear/finetune` 预检各自的预算。

```bash
cd "$lab"
"$vino_python" -B - "$vino_data" <<'PY'
import pickle
from pathlib import Path
import sys

root = Path(sys.argv[1])
for split, count in (("train", 28130), ("val", 6019)):
    with (root / "info" / f"nuscenes_infos_10sweeps_{split}.pkl").open("rb") as stream:
        rows = pickle.load(stream)
    assert len(rows) == len({row["lidar_token"] for row in rows}) == count
    for key in ("lidar_path", "gt_segment_path", "gt_panoptic_path"):
        assert all(key in row for row in rows)
        assert all((root / "raw" / rows[i][key]).is_file() for i in (0, count // 2, count - 1))
    print(split, count)
PY
"$vino_python" -B -m scripts.prepare_vino --source "$source" --data-root "$vino_data" \
  --weights-dir "$weights" --run-dir "$base/runs/author_stage1_lin" --python "$vino_python" \
  --gpu 0 --stage 1 --track linear
```

### DITR 共享资产、LitePT-S 和视觉恢复模块

| 资源 | 核验与验证 |
|---|---|
| 基线 DITR 与场景统计 | 原 DITR 固定干净提交、兼容 checkpoint 和配置，继承实际发布的加载方式。用 `git rev-parse HEAD` 记录源码身份，用 `sha256sum` 对新搬运的 checkpoint 登记一次摘要。核对本地 paths 的 `info`、算法实际读取的 train/val 索引与 6,019 个验证 token。保留相机标定和原始相机 JPG，`nuscenes_samples` 指向原始 `sample.json`。 [前置资源](#r03-独立续做) |
| LitePT-S | 源码 `436d04801c8151faebe66a1b2d368a9711e7e6aa`，同样的 nuScenes 原点 → 四通道项目输入。随机训练只需源码和算子。作者权重 revision `a8e76e92efbb2061639f5c683968bc5d248ee002`，152,723,619 字节，SHA-256 `95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30`。依次走资源校验、LitePT CUDA/AMP 严格恢复、`autonomy_lite_only` 真实首步，再验需要 C-Fast 的融合臂。 [下载、固定扩展及命令](#litept-算子检查与真实单帧冒烟) |
| AnchorUp | 作者源码 `8e899109dab1d6f09577b9c81923a34eac4633f2`，发布件 683,236 字节，摘要见下。原 378×672 输入、1024 通道 DINOv2-L Token 网格和同尺寸 54×96 双线性对照。优先在独立 DITR 环境副本测试 NATTEN，Torch 2.5.0+cu124 可从作者 NATTEN 0.17.5 对应 wheel 起步，实际 Torch 2.5.1 时按同 ABI 单独构建候选并测真实内核。 [作者权重](https://github.com/KotaroHorikawa/AnchorUp/releases/tag/weights) · [NATTEN 历史构建](https://natten.org/install/#0175) |
| FreqFusion | 作者源码 `3fb0c70637a3c194fb74294d3ce4681958b26241`，项目模块从 DITR 初始化并训练。项目实验没有独立作者分割 checkpoint。需匹配实际 Torch/CUDA 的 MMCV CARAFE 编译扩展，先验证前后传，再跑作者臂与深度保护臂。 [固定源码与 Rein 资源](#官方-freqfusion-与-rein-资源) · [MMCV 构建](https://mmcv.readthedocs.io/en/latest/get_started/build.html) |
| 其他已登记资源 | PMM 等同更新预算的合格 C0 点权重及教师；STF 等官方 250 帧名单及左相机标定；KITTI 等原生 08 点、图、标定、标签及实际模型类别映射。DINOv3/AnyUp/Rein 等按既有注册和授权使用，缺项只阻塞对应选组。 [实际预览与跨库资源](#自主基础网络实验) · [已登记外部模型](../../../RESOURCE_EXPERIMENT_RUNBOOK.md) |

```bash
extras=/home/jovyan/zzx/pointcloud/workspace/resources/r03_r04
mkdir -p "$extras"
anchorup_repo=/home/jovyan/zzx/pointcloud/workspace/third_party/anchorup
mkdir -p "$(dirname "$anchorup_repo")"
anchorup_pin=8e899109dab1d6f09577b9c81923a34eac4633f2
if [[ ! -e "$anchorup_repo" ]]; then
  git clone --no-checkout https://github.com/KotaroHorikawa/AnchorUp.git "$anchorup_repo"
  git -C "$anchorup_repo" switch --detach "$anchorup_pin"
fi
anchorup_weight="$extras/anchorup-bilinear-d128-25k.pth"
fetch_checked https://github.com/KotaroHorikawa/AnchorUp/releases/download/weights/anchorup-bilinear-d128-25k.pth \
  "$anchorup_weight" 5f0deb4d14bab3088bde642c8649eb2a36b92e6d0d346d2ee4f5d1375441805c
# 将 anchorup_repo、anchorup_commit、anchorup_weight 写入新检出的 paths。
CUDA_VISIBLE_DEVICES='' python -B - "$paths" <<'PY'
import sys
from pointcloud_lab.anchorup import anchorup_resources
from pointcloud_lab.common import read_json
print(anchorup_resources(read_json(sys.argv[1]), initialize=True)[0])
PY
# 在分别具备依赖的 DITR 副本先确认扩展导入。真实 CUDA 算子通过下面的单帧运行核证。
CUDA_VISIBLE_DEVICES='' python -B -c 'from natten.functional import na2d_av, na2d_qk'
CUDA_VISIBLE_DEVICES='' python -B -c 'from mmcv.ops import carafe; import mmcv; print(mmcv.__version__, carafe.__module__)'
```

如克隆的 DITR 环境需自编 CARAFE，可用 MMCV v2.2.0 源码 `3a5fb4b96ab1b241e7379adf7c326ef6edef6515` 作为固定候选。先检查 `python -c 'import torch; print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI)'` 和 `nvcc --version`，在与实跑包一致的独立环境、CUDA 工具链和 `/home/jovyan/zzx/` 下的缓存目录构建。该组合待 H800 实证。

```bash
mmcv_src=/home/jovyan/zzx/pointcloud/workspace/third_party/mmcv_2_2_0
if [[ ! -e "$mmcv_src" ]]; then
  git clone --no-checkout https://github.com/open-mmlab/mmcv.git "$mmcv_src"
  git -C "$mmcv_src" switch --detach 3a5fb4b96ab1b241e7379adf7c326ef6edef6515
fi
test "$(git -C "$mmcv_src" rev-parse HEAD)" = 3a5fb4b96ab1b241e7379adf7c326ef6edef6515
mkdir -p "$extras/tmp" "$extras/pip_cache" "$extras/wheels"
TMPDIR="$extras/tmp" PIP_CACHE_DIR="$extras/pip_cache" CUDA_VISIBLE_DEVICES='' \
  FORCE_CUDA=1 MMCV_WITH_OPS=1 TORCH_CUDA_ARCH_LIST=9.0 \
  python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$extras/wheels" "$mmcv_src"
# 在独立副本安装刚构建的确切 wheel 路径，先登记 sha256sum，再复查导入。
```

AnchorUp、FreqFusion 和深度保护的真帧命令沿用下节，令 `protocol=configs/training/research_model_r02.json`，分别取 `b1_anchorup_l14_official`、`b1_grid_2x_linear`、`b3_official_freqfusion`、`b3_freqfusion_projection_guard`、`b3_freqfusion_pair_control`。通过后记录 NATTEN 或 CARAFE 的包版本、代码身份和实际恢复网格峰值显存。环境修复后重新跑配对的代表臂。

### 真实 H800 资格与评测复用

优先各组选一个有真实机制支持的帧，检查有限 loss，AMP 未跳步，语义头与点主干改变、注册机制张量有非零梯度并更新，严格加载父权重和新权重后预测一致。相机条件固定为同一批原点和投影的 clean、only_front、none，单帧保留实际相机名。Observation 臂在 only_front 更新，以检验有几何但相机停用的分支。常规单帧核对显存作入口证据，两轮 Batch 6 的实际负载仍以生产首步为准。 [模型机制边界](../../../research/20261205_methods_r04.md)

```bash
cd "$lab"
method=p_offset_metric_local
protocol=configs/training/r03_metric_local.json
python -B -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths "$paths" \
  --protocol "$protocol" --method "$method" --gpu 0 --preview
smoke="/home/jovyan/zzx/pointcloud/runs/r03r04_smoke_${method}_01"
python -B -m pointcloud_lab.unified_runner --mode real_ditr_smoke --paths "$paths" \
  --protocol "$protocol" --method "$method" --frame-index 0 --gpu 0 --out "$smoke" \
  --maintenance-run "$phase4" --maintenance-id "$maint" --authorize-maintenance
```

其他 Proposal 臂使用对应的 `configs/training/r03_*.json` 或 `r04_*.json`。原生 `b25_route_*` 用 `configs/training/research_methods_r04.json`，保持该组的 `random_one` 训练登记，同一真帧三条件诊断提供机制覆盖。真实满图无有效候选、仅前相机无覆盖、条件缺失码无梯度等应保留失败回执，按原点和相机支持选择另一帧。归档 `summary.json`、`status.json`、维护回执和实际代码/配置身份。非维护模式可在合法终态后用 `--after "$prior" --out "$smoke"`。

VINO 先各取一个随机纯点与一组 stage1 RGB 真实首步，stage1/2 权重分别严格核验，再各做相关纯点/RGB 臂。RGB 合格项要求 Volt 与 DINO 保持冻结、语义头与 RGB 投影矩阵均更新，全缺图 DINO 调用为零、替换缺图像素不改变 logits，并严格重载整套项目权重。用 `--smoke-frames 1` 优先验证数据和算子，再可用 `--smoke-frames 6` 实测 Batch 6。评估完整场景前确认实际 fragment 的原点逆索引、16 类和作者十组 TTA。

```bash
# camera_root 指含 raw/ 的 DITR 资源目录，两个 camera info 指实际 train/val pickle。
common=(--source "$source" --data-root "$vino_data" --initialization stage1
        --point-weights "$weights/vino_outdoor_stage1.pth" --gpu 0)
rgb=(--arm rgb --rgb-weights "$weights/dinov2s14.safetensors"
     --camera-root "$camera_root" --train-info "$train_camera_info" --val-info "$val_camera_info")
"$vino_python" -B -m scripts.vino_online "${common[@]}" "${rgb[@]}" \
  --smoke-frames 1 --frame-index 0 --out "$base/runs/stage1_rgb_first_01"
"$vino_python" -B -m scripts.vino_online "${common[@]}" "${rgb[@]}" \
  --smoke-frames 1 --frame-index 0 --out "$base/runs/stage1_rgb_first_01" --run \
  --maintenance-run "$phase4" --maintenance-id "$maint" --authorize-maintenance
```

项目 VINO 端到端对照使用同一 2304 维 Volt-B 架构、同一 stage1 或 stage2 权重、输入和两轮 Batch 6 协议，仅切换 `--backbone-mode frozen|finetune`。DINO 继续冻结。首步需见 Volt 第 1/12 层 QKV、语义头及 RGB 臂投影头实际更新，检查完整、仅前、全缺图和严格重载。项目此臂使用同一项目优化器，仍与作者原生端到端配置分开记录。只有同一 checkout、输入摘要和实验臂下通过 Batch 6 H800 首步，才可用 `--qualification` 放行未来正式微调。 [固定 Volt 实现](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/pointcept/models/volt/volt_base.py) · [作者端到端配置](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/configs/nuscenes/semseg-vino-ft.py)

```bash
# 沿用上方的独立解释器和 common/rgb 数组。仅在前批终态且本操作获批后使用 --run。
qual="$base/runs/vino_stage1_rgb_finetune_first_01"
"$vino_python" -B -m scripts.vino_online "${common[@]}" "${rgb[@]}" \
  --backbone-mode finetune --smoke-frames 6 --frame-index 0 --out "$qual"
"$vino_python" -B -m scripts.vino_online "${common[@]}" "${rgb[@]}" \
  --backbone-mode finetune --smoke-frames 6 --frame-index 0 --out "$qual" --after "$prior" --run
"$vino_python" -B -m scripts.vino_online "${common[@]}" "${rgb[@]}" \
  --backbone-mode finetune --qualification "$qual" --out "$base/runs/vino_stage1_rgb_finetune_01" \
  --after "$qual" --run
```

最新回执显示既有 L2 训练合格且保有真实权重时，保留原分数，并按需要用同权重补缺失条件和 `scene_confusions.json`。核对 `p_asym`、`p_center`、`p_offset` 的实际执行源码与 checkpoint 身份，现有自动复用要求相同运行源码或已有审查过的等价快照。创建新批次后核对 `reuse.json`，没有通过时合并计划会拒绝发起重复训练。只有明确证实需要重新采集训练证据时，才另生成带 `--permit-parent-training <方法>` 的独立计划。若只是评测条件或场景边车变化，独立保留新结果，比较时确认同场景、同点序、同标签和同 TTA。 [配对矩阵](../../../EXPERIMENT_MATRIX.md#2026-12-05-执行资格与跨批次复用)

同权补评可用登记的生产评测器。下例以 L2 Center 的 sparse 为例，`$trained` 指完成的训练目录，`$tokens` 指原配对的完整 token 列表，`$reeval` 使用新目录。脚本拿到单卡维护许可后运行，外层与子进程共用已验证的锁；结果在 `$reeval/evaluation`。为两个配对臂采用相同的评测器和显式参数。

```bash
python -B - "$phase4" "$maint" "$paths" "$trained" "$tokens" "$reeval" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

from pointcloud_lab.common import fresh_dir
from pointcloud_lab.research_window import admit, record_execution, supervised_command

phase4, maintenance_id, paths, trained, tokens, runs = sys.argv[1:]
out = Path(runs).resolve()
with admit({"run": str(Path(phase4).resolve()), "id": maintenance_id}, out, gpu="0") as (proof, fds):
    fresh_dir(out)
    with record_execution(out, proof) as receipt:
        argv = [sys.executable, "-B", "-m", "pointcloud_lab.evaluate", "--paths", paths,
                "--trained-run", trained, "--tokens", tokens, "--expected-frames", "6019",
                "--experiment", "configs/experiments/default_assignment.json", "--gpu", "0",
                "--proposal-condition", "sparse", "--metrics-only", "--scene-confusions",
                "--out", str(out / "evaluation")]
        command, env = supervised_command(argv, fds, os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        with (out / "evaluation.log").open("wb") as log:
            subprocess.run(command, env=env, pass_fds=fds, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt["status"] = "completed"
PY
```

使用 `python -m pointcloud_lab.compare --reference "$reference" --candidate "$candidate" --scene-confusions --out "$comparison"` 汇总匹配场景区间。两个评测的权重各自追溯到其父臂。补评是同一组实验的新度量，不计独立训练重复。
