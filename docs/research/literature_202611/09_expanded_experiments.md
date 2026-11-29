# 第二阶段拓展实验总规划（Phase 0 – Phase 3）

> **规划原则**：严格继承并拓展本项目既有实验体系（详见 [EXPERIMENT_MASTER.md](../../EXPERIMENT_MASTER.md)、[EXPERIMENT_MATRIX.md](../../EXPERIMENT_MATRIX.md)、[20261101_multi_route_plan.md](../20261101_multi_route_plan.md) 与 [20261126_proposal_experiments.md](../20261126_proposal_experiments.md)），不擅自修改现有训练脚本与核心模型代码，仅构建**单变量受控、兼容层清晰分离、评测维数完备**的新增对照研究清单。
> **评估规范强制对齐**：所有新立项实验均需**关闭（至少独立汇报）chunking + TTA 单遍前向指标**，固定汇报：① `Clean Full mIoU`、② `mIoU_visible` vs `mIoU_invisible`、③ 小物体与细结构均值（`pedestrian`, `bicycle`, `motorcycle`, `traffic_cone`, `pole`）、④ `CR`（反直觉退化率 `SimMLM`）与 `CR_rec`（条件恢复率 `MSCR`）、⑤ `SensorFailureBench` 缺失矩指标与 `ECE` 校准误差。

---

## 阶段 0：零训练/超低成本科学诊断实验（必做先行，验证问题真实存在）

| 实验代号 | 关联问题 & 突破 | 具体做法（严格单变量 / 离线验证） | 预期科学结论与决策门槛 |
|---|---|---|---|
| **EXP-D0** | 主线 F / baseline 基线校准 | 在既有 [BASELINE_AND_DATAFLOW.md](../../BASELINE_AND_DATAFLOW.md) 与 [proposal_model.py](../../../pointcloud_lab/proposal_model.py) 上彻底拆开汇报 **`mIoU_visible` vs `mIoU_invisible`**（基于 nuScenes `44.45%` 无像区分布）、**TTA vs 单遍无 TTA** 及 **DITR Table 5 原生四级 (`83.1`) vs 末级 (`82.5`, `-0.6 pp`) 对照锚点** | 确立干净统一的基线参照系，杜绝把 `ScanNet200` `-3.6` 误差安到 `nuScenes` 上的归因幻觉 |
| **EXP-D1** | `B12` (`anchors` 先验之谜) | **唯一修改 [proposal_model.py](../../../pointcloud_lab/proposal_model.py) L95 `anchors`**：对比 `[0,0; ±1,0; 0,±2]`（现行垂直优先）vs `[0,0; ±1,0; ±2,0]`（水平扩展）vs 各向同性 `[0,0; ±1,±1]`，同时在输入外参人为施加 `±0.5°, ±1.0°, ±2.0°` 扰动 | 直接用受控实验判决垂直/水平先验孰优，顺便测出原有 ±2 px 局部候选盒到底几度外参偏转即完全失灵（回应 `BEVCalib`） |
| **EXP-D2** | `B11` (`HalluSegBench` 反事实探针) | **零训练推理评估**：冻结当前融合模型与 nuScenes GT 点云，将验证集前景 `car/pedestrian/barrier` 投影范围内的 2D RGB 像素人为置灰或贴换为背景路面像素，统计 $\Delta \mathrm{IoU}_{\text{visual}}$、`CMS_counterfact` 与 `CR` | 定量判断当前融合头是**真正根据物理 3D+2D 综合推理**，还是**过度偏信 2D 纹理而触发像素错判** |
| **EXP-D3** | `SensorFailureBench` 细粒度摸底 | 利用 [eval_conditions.py](../../../pointcloud_lab/eval_conditions.py) 扩增：除 `Full` 和 `No-Cam (EMM)` 外，补充 `1/3/5-Cam Dropout (RMM, r=0.25/0.5/0.75)` 与 `Dark / Fog / Glare / Gaussian Noise (NM)` | 精确量化当前模型在“半盲相机”及“像质重噪（Rein++ 仅剩 6~23% 的痛点区间）”的失稳斜率与 `ECE` |

---

## 阶段 1：高兼容低改造成本突破实验（保持 DITR/PT-v3m1 主体不动）

> 本阶段所有实验严格尊重原有预训练结构权重分布，能在最短研发周期内完成清晰单变量消融。

| 实验代号 | 关联突破 | 对照设置（控制变量要点） | 改动位置 | 检验的核心科学与工程指标 |
|---|---|---|---|---|
| **EXP-P1-ImgUp** | **B1** (`AnyUp` / `UPLiFT` vs `LoftUp` 对照) | 保持 PTv3 权重与融合头不变，仅把 2D DINOv2 `1/14` 插值采样器替换为：① `Bilinear` (Baseline)、② `AnyUp-v2`、③ `UPLiFT_FAST`；独立增设 ④ `LoftUp` 验证流形漂移假设 | 图像投影接口 `grid_sample` 之前 | 6 相机高清总推理延迟、`mIoU_vis`、`bicycle/pedestrian/traffic_cone` 细分 IoU；检验 `LoftUp` 是否重现 `AnyUp Tab 11` 的探针掉点 |
| **EXP-P1-SINDER** | **B2** (`SINDER` + 可控 `FreqFusion`) | ① 原生 `DINOv2` vs ② **`SINDER` 仅奇异值平滑微调前 10 层权重**；在此基础上增量接入 ③ 门控保护 `FreqFusion (ALPF+AHPF)` | 图像分支权重加载与浅层融合处 | 验证高范数伪影（434 vs 57）引发的投影跳变错判是否大幅下降，并测试 `AHPF` 在干净日间 vs 强高斯噪声图下的双刃剑效应 |
| **EXP-P1-Splat** | **B13** (`PointGS` 启发单前向半径深度缓冲) | **无需额外微调训练的推理对照 + 联合微调对照组**：把离散像素深度比较升级为依 `1/d` 半径扩散的最小缓冲核 `Depth-Splat` | [proposal_data.py](../../../pointcloud_lab/proposal_data.py) / `depth_buffer` 构建逻辑 | **近景遮挡远景边界带（0.5m 内深度阶跃区）的假前景纹理误判率**与总体 `mIoU_vis` |
| **EXP-P1-AlignUnc** | **B14** (`SEA-RAFT` 双 Laplace 重尾拒止) | 在 `ProposalFusion` 5-anchor 偏移输出旁增设标量重尾离群权重 $\alpha_p \in (0,1)$ 抑制低置信候选（按 Eq. 2 对数尺度思想构建似然对齐与离散拒止惩罚） | [proposal_model.py](../../../pointcloud_lab/proposal_model.py) offset head 与融合输出前 | 验证当外参抖动 `±1.5°` 或存在窄遮挡错位时，$\alpha_p$ 是否自动激活以防止强灌错位图像特征 |
| **EXP-P1-Opt** | **B16 + B10** (`MMPareto`/`M-SAM` + `MSCR`) | **零推理参数增量实验**：模型架构完全一致，仅在优化与损失处对照：① 默认联合 CE、② `MMPareto` 无害范数重放缩梯度、③ `M-SAM` 主导平坦更新、④ `MSCR` 仅作用融合头的 `L_syn`+`L_dom` | 训练优化循环与损失计算脚本 | **Conditional Recovery (`CR_rec`)** 提升幅度、弱视觉独立分支精度以及极端少数类过拟合缓解情况 |

---

## 阶段 2：深度机制创新与安全闭环实验（面向核心论文章节与创新点深化）

| 实验代号 | 关联突破 | 核心实验构想与严谨对照设计 | 重点检验的新指标与科学反证 |
|---|---|---|---|
| **EXP-P2-QualEv** | **B15 + B17** (`UP-Fuse` 漂移场 + 条件动态证据融合 `Deep Evidential`) | 对照组：① 原始 `ProposalFusion` 门控、② **静态原始 `Deep Evidential Fusion`（验证静态 $\beta_k^t$ 对未见夜间退化失效）**、③ **`UP-Fuse` 合成特征漂移监督场 $U(u,v)$ 驱动的条件动态证据折扣 $\beta_k^{\text{img}}(x)$**、④ 对 Top-$K$ 冲突点加 `MURTreeFormer SURM` 语义局部修复 | **关键消融**：证实 $U(u,v)$ 与真夜间/雾天/曝光偏移图像真实退化相关性（期望对标 `0.72–0.95`）及“静态证据 vs 条件动态证据”在 OOD 天气下的显著分野 |
| **EXP-P2-Path** | **B9** (`AlignMiF GAA` 分级对齐 + `PathFusion` 诱导正则) | 在原生 DITR 四级 PTv3 解码架构（非末端删减版）上验证：在中粗层 `stage 2-3` 启用 `PathFusion` 特征变换路径一致性损失，在细高分辨率输出端按 `GAA` 解耦放开三维自由度；对比无正则四级注入 vs 末端 `ProposalFusion` | 澄清多级注入相比末级融合在 nuScenes `-0.6 pp` 之差究竟有多少可归因于深层前背景混淆，路径正则是否能在细长柱体/车辆边界恢复净增益 |
| **EXP-P2-MissSafe** | **B18 + B19 + B20** (`MetaBEV` + `SimMLM L_MoFe-3D` + `AdaMM 非共享头` + `MMA-LTS`) | **按 UniMRSeg 3 阶段策略训练**：① 基线仅 `ModDrop`、② 加 `MetaBEV` (`1/3 L + 1/3 RMM + 1/3 Full`)、③ 再加 `SimMLM` 单调防退化锁 $\mathcal{L}_{\text{MoFe-3D}}$ 与 `AdaMM` 独立缺相机适应头、④ 外置 40 epoch 验证集极速拟合 `MMA-LTS` | 同时交出三项完美安全证书：**全模态不掉（保持 F）+ `EMM/RMM` 下界稳 + `CR` 相比基线砍半 + 各种丢相机组合下 `ECE` 降约 30–50% 且预测 `mIoU` 零波动** |

---

## 阶段 3：前沿架构换代与统一时空突破实验（独立对照组 & 杀手级叙事）

> **严谨隔离声明**：阶段 3 涉及更换主干或输入范式，**绝不可不加注明地直接与阶段 1/2 权重兼容实验混表吹捧**，必须标明参数规模、预训练来源与公平重训预算。

| 实验代号 | 关联突破 | 科学定位与对照设计 | 重点检验指标 |
|---|---|---|---|
| **EXP-P3-TTT** | **B6 + B21** (`PoinTTT LaCT` 快权重打通单帧盲区与跨帧 4D 时序记忆) | ① 原生 `PT-v3m1`（单遍无 TTA）vs ② **在同权重下零初始化渐进插拔 `LaCT` 层（单帧内：有像区块 Update $\rightarrow$ 全帧含 `44.45%` 盲区 Apply）** vs ③ **`SAM4D` 自车运动变换对齐 + 在线连续 `3-frame/5-frame` 流式 `LaCT`**（对照模拟前摄突断黑屏 1~3 帧与动态目标重影门控） | 突破 DITR Table 8 中室外 `44.45%` 盲区仅 `+0.2 pp` 的历史瓶颈！并测算 `Peak VRAM`、`NMP` 时序跳变稳定性、短时黑屏保持率 |
| **EXP-P3-LiteArch** | **B8 + B5 + B7** (`LitePT-S` + `DINOv3` + `FRNet 1×3` 激光表面副流) | **下一代极简轻量全重训基准**：`LitePT-S (12.7M)` + `DINOv3 ViT-B/L` + `FRNet 1×3 水平表面增强流` + `Concerto LoRA (0.2% 参数)` 微调上限对标 `PTv3 (46.1M) + DINOv2 (86M+)` | 验证以 `1/3.6` 稀疏网络参数量 + 无 TTA 单遍实时延迟下能否逼近并反超庞大传统多级架构，树立学位论文的“架构前瞻视野章节” |

---

## 四、 推荐推进顺序与闭环衔接

1. **先打底（第 1–2 周）**：跑完 **`EXP-D0 ~ D3`**（完全不需大改网络，直接产出论文引言与方法动机的铁证诊断图表，包括 `visible/invisible`、`anchors` 正交对比、反事实幻觉 `CMS` 与 `SensorFailureBench` 缺失矩）；
2. **快速拿稳单帧核心涨点（第 3–6 周）**：优先在兼容主线上推行 **`EXP-P1-ImgUp (UPLiFT/AnyUp) + EXP-P1-Splat + EXP-P1-AlignUnc (SEA-RAFT α) + EXP-P1-Opt (MSCR/MMPareto)`**，并用 **`EXP-P2-QualEv (UP-Fuse 动态证据)`** 与 **`EXP-P2-MissSafe (SimMLM + MetaBEV + MMA-LTS)`** 分别锁定主线 Q 与主线 M 的机制创新章；
3. **冲击高区分度核心亮剑章节（第 7–10 周）**：集中突破 **`EXP-P3-TTT`（零初值残差 `LaCT` 快权重解决室外 `44.45%` 盲区扩散与相机短暂失效持续感知）** 搭配 **`EXP-P3-LiteArch` (`LitePT-S` 参数效率标杆)**。
