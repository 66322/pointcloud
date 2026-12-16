# R04 — VaViT（arXiv 2605.31177）：Vanilla ViT 车载点云语义分割（nuScenes，VaViT-B，drop 0.3）

计划条目：`基线论文复现/20261215_新增基线复现与科研诊断计划.md` §2 R04。
本目录只放**复现入口、协议、采集与核对**，不含网络实现；训练/评测全部在官方仓库里跑。

## 1. 来源与许可

| 项 | 值 | 来源 |
|---|---|---|
| 论文 | Vanilla ViT for Automotive Point Cloud Semantic Segmentation | <https://arxiv.org/abs/2605.31177> |
| 官方仓库 | <https://github.com/valeoai/VaViT> | — |
| **固定 commit** | `8eddcd054954ff3b88d48acb572b651bfd876686` | `git ls-remote https://github.com/valeoai/VaViT HEAD`（2026-12-15） |
| 许可 | 代码 Apache-2.0（README 声明）；Lovász 实现 MIT；SemanticKITTI 配置 MIT；**nuScenes 权重受 nuScenes 使用条款约束** | README |
| 无子模块 / 无 overlay | 直接 `git clone` 即可（`git clone https://github.com/valeoai/VaViT`） | 仓库结构 |

⚠️ 计划 §1 记“仓库标注 WACV 2027”；pinned README 的引用只写 `arXiv`（2026），未见 WACV 标注，按 arXiv 登记。
⚠️ 计划 §2 写“drop_prob .3 / Token 丢弃”：代码中 `vit.drop_prob` 传给 `Segmenter(drop_path=...)` →
Transformer 的 **stochastic depth（逐层 drop path）**，不是 token 丢帧/剪枝（见 §3、§7）。

## 2. 官方入口（pinned 代码）

```bash
# 0) 独立环境（不得改动现有 DITR 环境；VaViT 无自定义 CUDA 扩展，不需 pip install -e .）
conda create -n vavit && conda activate vavit
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.4 -c pytorch
pip install pyaml==25.7.0 tqdm==4.67.1 scipy==1.15.3 tensorboard==2.20.0
git clone https://github.com/valeoai/VaViT && cd VaViT
# info 文件（帧清单与类别映射）
wget https://github.com/valeoai/WaffleIron/files/10294733/info_datasets.tar.gz
tar -xvzf info_datasets.tar.gz && rm info_datasets.tar.gz
# 确认 list_files_nuscenes.npz / mapping_class_index_nuscenes.npy 落在 datasets/（代码从 datasets/ 读取）

# 1) 训练（官方 README）
python train.py --dataset nuscenes --path_dataset <raw_nuscenes> --log_path <run> \
  --config configs/nuscenes/VaViT_B-drop_0.3.yaml --gpu 0
#    多卡（单机）：把 --gpu 0 换成 --multiprocessing-distributed

# 2) 评测（官方 README；无 TTA）
python train.py --dataset nuscenes --path_dataset <raw_nuscenes> --log_path <run> \
  --config configs/nuscenes/VaViT_B-drop_0.3.yaml --gpu 0 --restart --eval last
#    --eval best 复评最佳权重；last/best 均可
```

本目录 `run.sh` 的 `train` / `eval-author` / `eval-selftrain` 就是上述命令（原文登记在 `protocol.json -> stages`），
只做环境变量展开、`cwd` 指定、日志落地（`_shared.official.launch`）与 `provenance.json` 记录；
**不下载权重、不安装依赖、不改官方脚本、不加 TTA**。

## 3. 协议表（作者值 vs 本项目适配值）

| 项 | 作者/pinned 配置 | 本项目（2×H800） | 差异说明 |
|---|---|---|---|
| 入口 | `train.py --dataset nuscenes --path_dataset <raw> --log_path <run> --config configs/nuscenes/VaViT_B-drop_0.3.yaml --gpu 0`；多卡 `--multiprocessing-distributed` | 同 | `--gpu 0` 会强制关闭 data parallel，不能与 DDP 同用 |
| 模型 | ViT-B：`dim=768, depth=12, num_heads=12, expansion=4`；`drop_prob=0.3`→`drop_path`；`bev_size=0.5` | 同 | 不剪 token |
| 输入 | `input_feat=[intensity, xyz, radius]`、`cin=5`；`voxel_size=0.1` m、`neighbors=16`、`chidden=128`、`num_layers=4` | 同 | 单帧纯 LiDAR；无相机/多帧 |
| batch | config `batch_size=8` 为**全局**：DDP 时每卡 `int(8/ngpus)`；单卡 `--gpu 0` 时每卡 8 | 2 卡 DDP：每卡 4、全局 8；或单卡 8 | 全局 batch 与更新数不变（3516/epoch）；每卡样本数与 BN 语义不同 |
| 轮数/步数 | 45 轮；每 epoch `28130/8=3516` 次更新（`drop_last=True`），总 158,220 | 同 | — |
| 优化器 | AdamW `lr=0.001`、`weight_decay=0.003`（betas/eps 为 torch 默认） | 同 | — |
| 调度 | `LambdaLR(WarmupCosine(warmup=4×len(loader), total=45×len(loader), min_lr/lr=0))` | 同 | LR 只写 tensorboard，不打印 |
| 精度 | 默认 **BF16**（`autocast(dtype=bfloat16)`，无 GradScaler）；`--fp16` 才用 FP16+GradScaler | 同（保持默认 BF16） | README 提醒 FP16 数值不稳 |
| 损失 | `SemSegLoss(lovasz_weight=1.0)` | 同 | 具体逐项组成未逐行核对（见 §8） |
| 增强 | rotation `[[2,6]]`；flip `[[0,1],[4,5]]` p=0.66；scale range 0.1；`PillarMix(7.5, 3, 8)` | 同 | nuScenes 不支持 instance cutmix（代码断言） |
| DDP 细节 | `SyncBatchNorm`、`find_unused_parameters=True`、`DistributedSampler`、`num_workers=ceil(16/ngpus)` | 2 卡 DDP | 单卡路径用普通 BN，与 DDP 的 SyncBN 语义不同（作者 81.3 用哪种未说明） |
| 评测 | `--restart --eval last|best`；val 6019 帧；bs=8；无增强、**无 TTA** | 同 | 不擅自加 TTA |
| seed | `--seed` 默认 `None`（不设随机种子）；作者未公布 | 保持默认 `None`（需决策，见 §10） | 见“需决策” |

### 评测口径

- `TrainingManager.one_epoch(training=False)`：`model.eval()` → val 6019 帧（`distributed` 时按 rank 切分，`gather_scores` 归并）→
  `out = net(*inputs)[upsample]` 恢复到**原始点数** → 仅统计 `labels != 255` → 16 类 IoU 的 `nanmean` 为 mIoU。
- 输出日志三段：`Loss = x - oAcc = a - mAcc = b - mIoU = c`、16 类逐类 IoU、`Best mIoU was c.`；
  训练循环在刷新最佳后额外打印 `*** New best mIoU: c.`。
- 作者参考成绩：**last 81.3 / best 81.3**（README 权重表）。

## 4. 权重与 SHA

| 项 | 值 |
|---|---|
| 来源 | <https://github.com/valeoai/VaViT/releases/download/v0.1.0/nuscenes.tgz>（release v0.1.0） |
| 大小 | **637,386,490 B**（HTTP HEAD，2026-12-15 核对） |
| SHA256 | **作者未公布** → 下载后 `sha256sum` 回填 `protocol.json` 与 `provenance.json` |
| 解压 | README：解压到 `VaViT/` 后出现在 `./checkpoints/`；评测命令的 `log_path` 为 `./checkpoints/nuscenes/VaViT_B-drop_0.3/` → 实际文件应为该子目录下 `ckpt_last.pth`、`ckpt_best.pth`（tar 内层级待解压确认） |
| 本项目约定 | 把 `ckpt_last.pth`、`ckpt_best.pth` 复制/链接到 `${R04_AUTHOR_RUN_DIR}`（默认 `<包>/runs/author_release/`），`run.sh eval-author` 直接以 `--log_path` 指向它 |

```bash
# 手工下载（本目录不下载权重）
mkdir -p runs/author_release
wget https://github.com/valeoai/VaViT/releases/download/v0.1.0/nuscenes.tgz -P /tmp
tar -xzf /tmp/nuscenes.tgz -C /path/to/VaViT/
find /path/to/VaViT/checkpoints -name 'ckpt_*.pth'
cp /path/to/VaViT/checkpoints/nuscenes/VaViT_B-drop_0.3/ckpt_{last,best}.pth runs/author_release/
sha256sum runs/author_release/ckpt_*.pth     # 回填 protocol.json -> weights[*].sha256
```

## 5. 阶段与本目录入口

| 阶段 | 含义 | `run.sh` |
|---|---|---|
| 训练 | VaViT-B 45 轮从零训练（官方 `train.py`） | `bash run.sh train`（默认 `R04_LAUNCH_FLAG="--gpu 0"`；2 卡设 `R04_LAUNCH_FLAG="--multiprocessing-distributed"`） |
| 作者复评 | 作者 `ckpt_last.pth` 与 `ckpt_best.pth`，无 TTA | `bash run.sh eval-author` |
| 自训复评 | 自训 `ckpt_last.pth` 与 `ckpt_best.pth`，无 TTA | `bash run.sh eval-selftrain` |
| 核对 | 只读检查清单 + `provenance.json` | `bash run.sh prepare --dry-run` |
| 采集 | 官方日志 → `metrics.csv` | `bash run.sh collect --log <log> --stage <stage> --out metrics.csv [--eval-kind last\|best]` |
| 状态 | 产物/日志/指标概览 | `bash run.sh status` |

示例（2 卡 DDP 训练 + 采集）：

```bash
export R04_VAVIT_DIR=/path/VaViT NUSCENES_RAW=/datasets/nuscenes
bash run.sh prepare --dry-run
R04_LAUNCH_FLAG="--multiprocessing-distributed" R04_NPROC=2 bash run.sh train
bash run.sh collect --log runs/self_train/train.log --stage self_train --out metrics.csv
bash run.sh eval-selftrain
bash run.sh collect --log logs/R04_eval_selftrain_best.log --stage eval_selftrain_best --out metrics.csv --eval-kind best
```

> `--log_path` 的官方输出（`ckpt_last.pth`/`ckpt_best.pth`/`tensorboard/`）默认写到本包 `runs/` 下，不污染官方仓库。
> 日志由 `run.sh` 额外落到本包 `logs/`（官方命令自身的 stdout 已含全部指标）。

## 6. 逐轮解析（`collect.py`）

| 日志行（`utils/trainer.py::print_log`） | 写入列 |
|---|---|
| `Training: 0/45 epochs` / `Validation: 0/45 epochs` | 标记当前块是训练还是验证阶段 |
| `Epoch: e :` + ` Loss = x - oAcc = a - mAcc = b - mIoU = c` | 训练阶段 → `train_loss`；验证阶段 → `val_miou/val_macc/val_oa` |
| 16 类逐类行 `barrier: .. - ... - vegetation: ..` | 验证块 → `extra.val_class_iou`（训练块丢弃，避免混作验证逐类） |
| `Best mIoU was c.` | `best_val_miou`（截至该块的 best） |
| `*** New best mIoU: c.` | `best_epoch`、`extra.new_best_mIoU` |
| `{n} x 10^6 trainable parameters` | 仅记入解析 `meta`（provenance 可查） |
| `--eval last|best` 日志 | 单行：`val_*` + `eval_kind`；`epoch` 沿用官方打印值（= ckpt.epoch+1 = 已完成轮数） |

- **epoch 口径**：官方训练打印 0..44（0-based），本脚本训练行统一为 `epoch=已完成轮数`（0→1..45）；
  评测行沿用官方打印值（last → 45，best → 最佳轮+1），两者语义一致并在 `extra.printed_epoch` 保留原值。
- **训练阶段那组 mIoU 是训练集混淆矩阵**，不是验证 mIoU → 只放进 `extra.train_phase`；`val_*` 只取 `Validation:` 块。
- 官方日志**不打印**逐轮耗时、峰值显存、AMP 跳步、逐轮 LR、loss 分量 → 对应列留空，**不填 0**。
- `metrics.csv` 表头 = `_shared.epochs.EPOCH_COLUMNS` + `eval_kind`。
- 若日志中找不到 `Epoch: N :` + 指标块（官方格式变更），`collect.py` **显式失败**并把 blocker 写入 `provenance.json`。
- `python collect.py --self-check` 用合成日志验证（训练阶段/验证阶段分离、best 不上升时保留旧 best、16 类 IoU、eval last 行、CSV 表头）。

## 7. 公共诊断挂接（计划 §6）

诊断读固定 `ckpt`、复用同一次前向；不改官方训练代码，字段/分母/统计阶段先写入 README 再采数：

1. **全局**：mIoU/mAcc/OA、16 类 IoU/P/R/TP/FP/FN、16×16 混淆矩阵（全部有效点，label=255 忽略），val 6019 帧。
2. **距离/几何/覆盖/场景/效率**：按计划 §6.2 的公共定义（0–20/20–40/≥40 m、边界/薄结构、前视/其他/不可见、150 场景、参数量/吞吐/显存）。
3. **R04 专项**：
   - **Token 化**：每帧原始点数、BEV(0.5 m) 占用 token 数、空/填充 token 数（`idx_pad`）、占用率/稀疏度、每 token 点数分布与类别混杂度；
   - **Merge head 前后**：BEV token 特征数 vs 逐点特征数；位置恢复经 `idx_to_bev`/`upsample` 回到原始点数（应等于原始点数，验证索引覆盖 100%）；恢复前后边界误差；
   - **耗时**：EmbeddingLayer 4 层、BEV scatter、ViT 12 层注意力、MergeHead、classif 各自前向耗时（预热+同步计时+重复）与峰值显存；
   - **drop_path（drop_prob=0.3）**：逐层/逐样本被 drop 的 block 比例；按类别/距离分层的 token 保留比例（drop 作用于层，不是 token；口径以此为准）；训练显存与吞吐（2 卡 DDP vs 单卡）。
4. **落盘**：`runs/<stage>/diagnostics.json` 只存轻量统计；大特征/逐点预测不进仓库。

## 8. 已核实 / 未核实 / 阻塞

**已核实（`protocol.json` 中 `verified: true`）**
- 官方 commit、许可、无子模块/无自定义 CUDA 扩展；
- 配置全部超参（embedding/vit/merge/classif/dataloader/augmentations/loss/optim/scheduler）；
- `train.py` 入口与 DDP/单卡语义（batch 8 全局、`int(8/ngpus)`、SyncBN、find_unused_parameters、`--gpu` 关 DP、seed 默认 None、BF16 默认/FP16 可选）；
- `utils/trainer.py`：每 epoch 验证、按 val mIoU 存 `ckpt_best.pth`、存 `ckpt_last.pth`、`upsample` 恢复原始点、无 TTA；
- 数据集：28130/6019 断言、16 类名、标签 -1（0 类→255）、info 文件名与代码读取路径；
- 权重 URL 与文件大小（HEAD 637,386,490 B）、info tar URL 与大小（1,665,024 B）；
- 参考成绩 last/best = 81.3。

**未核实**
- 作者权重 SHA256（未下载）与 tar 内目录层级；
- `info_datasets.tar.gz` 解压后是否落在 `datasets/`；
- `SemSegLoss` 内部 CE/Lovasz 具体组成与日志是否打印分量；
- H800 上 torch 2.5.1+cu124 BF16 训练、2 卡 DDP 显存与 45 轮耗时；
- 作者 81.3 来自单卡还是多卡（BN 语义）以及训练 seed。

**阻塞（详见 `protocol.json -> blockers`）**
- B1 权重无公布 SHA256，tar 结构待确认；
- B2 H800 / 2 卡 DDP 未实测，耗时未知；
- B3 seed 未定（作者未公布，代码默认 None）→ 需决策；
- B4 info 解压路径 + 原始数据需在服务器核对；
- B5 `SemSegLoss` 组成未逐行核对；
- B6 作者训练卡数/BN 语义未知。

## 9. 与计划/官方文档不一致处

1. **drop_prob 语义**：`vit.drop_prob` → `drop_path`（stochastic depth，逐层丢弃 block），不是 token 丢弃/压缩；“Token 稀疏度/drop 分层”专项按此口径采集。
2. **WACV 2027 标注**：pinned README 仅写 arXiv 2026，未见 WACV。
3. **batch 8**：已核实为全局 batch；DDP 每卡 4（2 卡），单卡每卡 8；`--gpu` 会关闭 data parallel，多卡必须用 `--multiprocessing-distributed`。
4. **评测无 TTA**：官方只提供 `--restart --eval last|best`，无 TTA 入口/配置；不追加。
5. **权重目录**：README 说“解压后出现在 `./checkpoints/`”，但评测 `log_path=./checkpoints/nuscenes/VaViT_B-drop_0.3/` → 需该子目录；本包统一复制到 `runs/author_release/` 并显式传 `--log_path`。
6. **seed**：README/代码默认不设 seed；固定 seed 属于项目决定（待确认）。

## 10. 需决策

- **是否显式传 `--seed`**：作者未公布 seed、官方入口默认 `None`（不可复现）。候选：
  (a) 保持 `--seed` 不传（贴合作者代码默认路径，但每次训练不同）；
  (b) 显式 `--seed 20261215`（本项目选用，记录理由：日期型项目 seed，非将历史 20261101 套用到所有论文；便于 2 卡/单卡可比）。
  建议 (b)，但需用户确认后写入 `protocol.json` 与命令。

## 11. 文件

| 文件 | 作用 |
|---|---|
| `README.md` | 本文（来源/协议/命令/解析/诊断/阻塞/决策） |
| `protocol.json` | 结构化协议 + verified 标记 + 来源 URL + 权重 + 期望成绩 + 阶段命令 + 资源 + blockers + discrepancies |
| `prepare.py` | 只读核对（commit/配置/train.py 语义/数据/info/权重/环境/启动参数），`--dry-run` 离线可跑，写 `provenance.json` |
| `collect.py` | 官方日志 → `metrics.csv`（`_shared.EpochCSV`）；`--self-check` 合成日志自检；格式未知显式失败并登记 blocker |
| `run.sh` | `prepare / train / eval-author / eval-selftrain / collect / status` |
