# 文献总索引、发表核实清单、期刊会议覆盖度与第一阶段纠偏日志（第二阶段深化版）

> **本索引统计口径说明（100% 与摘要及全文阅读记录严格一致）**：
> - 总计纳入核实文献 **61 篇（`P01`–`P61`）**，其中：
>   - **`58 篇`已完成 `arXiv HTML5` 全文精读（含正文公式、消融表格及部分官方开源代码对照）**；
>   - **`3 篇`为“仅读公开摘要与 DOI / OpenReview 核实”**（因受限于出版社付费墙或尚未挂出 HTML5 全文，严禁猜测内部公式与对比数值）。
> - **出版分级严格遵循四档客观事实**，不杜撰任何未经核实的 `CCF` 或 `中科院分区` 标签：
>   1. **正式出版已获 DOI 期刊/会议**（含 CrossRef / 官方页面可验 DOI）；
>   2. **顶会已录用 / 官方项目主页公布**（含 CVF/NeurIPS/ICML/ICLR/CoRL 等正式录用但本次未获 CrossRef 明确 DOI）；
>   3. **技术报告 / 研讨会论文**（Workshop / Tech Report）；
>   4. **arXiv 预印本**（截至 2026 年 11 月处于 arXiv 公开阶段）。

---

## 一、 核心文献全索引总表（`P01`–`P61`）

### 1.1 图像分支与基础 VFM（`F1`: `P01`–`P13`）

| 编号 | 论文简称 | 主攻模块 / 分支 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P01** | **DINOv2** | `F1` | arXiv 2023 预印本 (`arXiv:2304.07193`) + 官方源码 | 精读 arXiv HTML5 全文 | LVD-142M 蒸馏自监督 ViT，DITR 图像基线（但有 `434` 高范数伪影与 `1/14` 粗步长局限） |
| **P02** | **DINOv3** | `F1` | 技术报告 (`arXiv:2508.10104`) | 精读 arXiv HTML5 全文 + 表格 | `Gram Anchoring` (Eq. 2–3) + 2× HR 教师 (`+2 ADE20k`) + 混合尺度 RoPE；`ViT-L` ADE20k `54.9` |
| **P03** | **SINDER** | `F1` | arXiv/ECCV 阶段公开 (`arXiv:2407.16826`) | 精读 arXiv HTML5 全文 + 表格 | 剖析高范数源于前 $\le 10$ 层奇异向量放大；仅调奇异值 $S$ 耗时 6h 即把 ADE20k 提至 `51.11` 且保持兼容 |
| **P04** | **DVT** | `F1` | arXiv 2024 预印本 (`arXiv:2401.02957`) | 精读 arXiv HTML5 全文 | 分解并清除位置编码诱导的周期性网格假象 $g(E_{\text{pos}})$（Eq. 5, 11） |
| **P05** | **AnyUp** | `F1` | **顶会已录用**: *ICLR 2026 Oral* (`arXiv:2510.12764`) | 精读 arXiv HTML5 全文 + 表格 | 保流形局部线性特征超分 + NATTEN `AnyUp-v2`；**Tab 11 揭露 `LoftUp` 冻结探针跌至 `3.82`** |
| **P06** | **UPLiFT** | `F1` | **顶会已录用**: *CVPR 2026* (`arXiv:2601.17950`) | 精读 arXiv HTML5 全文 + 表格 | 局部 Attender 步进生长（$O(nT)$ 线扩展至 50k tokens），Cityscapes LP **`65.38`**（最适配 6 相机） |
| **P07** | **JAFAR** | `F1` | **正式出版已获 DOI**: *NeurIPS 2025*, `10.52202/085713-3316` (`arXiv:2506.11136`) | 精读 arXiv HTML5 全文 + 表格 | SFT 高分图 Query + RoPE 语义键（消融 RoPE 贡献 `Cityscapes 36.09 → 60.86`, `SimpleBEV 31.75 → 36.59`） |
| **P08** | **LoftUp** | `F1` | **正式出版已获 DOI**: *ICCV 2025*, `10.1109/iccv51701.2025.00924` (`arXiv:2504.14032`) | 精读 arXiv HTML5 全文 + 表格 | 坐标交叉注意 + SAM 2阶段蒸馏（视觉清透但重训昂贵且改写原特征流形，不可零微调直插） |
| **P09** | **FiT3D** | `F1` | **正式出版已获 DOI**: *ECCV 2024*, `10.1007/978-3-031-72627-9_4` (`arXiv:2407.20229`) | 精读 arXiv HTML5 全文 + 表格 | 64维 3D 高斯特征感知微调；证实“微调特征与原冻结特征 Concatenation”胜过单独替换 |
| **P10** | **Rein** | `F1` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.02704` (`arXiv:2312.04265`) | 精读 arXiv HTML5 全文 + 表格 | 层间共享 MLP 低秩令牌 $T_i=A_iB_i$ + 丢弃首列 token（Eq. 6），仅 1% 参数赢全微调 |
| **P11** | **Rein++** | `F1` | **顶会/期刊已录用**: *IEEE TPAMI 2026* (`arXiv:2508.01667`) | 精读 arXiv HTML5 全文 + 表格 | 扩充 Rein 至 UDA；**但 Table IV 自证遇到高斯/脉冲噪声时仅得 `6.2%–23.0%`**（抗噪脆性警告） |
| **P12** | **FreqFusion** | `F1` | arXiv 2024 预印本 (`arXiv:2408.12879`) | 精读 arXiv HTML5 全文 + 公式/消融 | ALPF + Offset + AHPF (`E - Softmax`, Eq. 12–13)；`SegFormer-B1` ADE20k `+2.8 mIoU / +5.0 bIoU` |
| **P13** | **PathFusion** | `F` / `F1` | **正式出版已获 DOI**: *3DV 2024*, `10.1109/3dv62453.2024.00106` (`arXiv:2212.06244`) | 精读 arXiv HTML5 全文 | 揭示深层体素-2D融合降点病灶（Fig. 3(a)），提出 2D/3D 变换路径诱导一致性正则 |

### 1.2 点云分支、3D SSL 与测试时记忆（`F2` / `T`: `P14`–`P29`）

| 编号 | 论文简称 | 主攻模块 / 分支 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P14** | **DITR** | `F` 基线 | arXiv 2025 预印本 (`arXiv:2503.18944`) | 精读 arXiv HTML5 全文 + **官方源码** | PT-v3m1-image 四级 `proj_image_feat`；Tab 5 nuScenes 末级掉 `-0.6` vs ScanNet200 `-3.6`；Tab 8 室外盲区仅 `+0.2` |
| **P15** | **PTv3** | `F2` 基线 | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.00463` (`arXiv:2312.10035`) | 精读 arXiv HTML5 全文 + 表格 | Hilbert/Z 序列化局部窗口注意，`46.1M`，nuScenes val `80.4`（去 TTA `78.3`）；缺跨切块长记 |
| **P16** | **LitePT** | `F2` | **顶会已录用**: *CVPR 2026 Highlight* (`arXiv:2512.13689`) | 精读 arXiv HTML5 全文 + **官方源码** | 剔除占用 67% 参数的 `xCPE`，以 `C-C-C-A-A + PointROPE` (`12.7M`) 获 nuScenes **`82.2`**（单遍 `80.4`） |
| **P17** | **Sonata** | `F2` | **顶会已录用**: *CVPR 2025* (`arXiv:2503.16429`) | 精读 arXiv HTML5 全文 + **官方源码** | 揭秘室内掩膜 xyz 重建捷径，转自蒸馏；**与 PT-v3m1 `BN1d` 权重严格不兼容** |
| **P18** | **Concerto** | `F2` | **顶会已录用**: *NeurIPS 2025* (`arXiv:2510.23607`) | 精读 arXiv HTML5 全文 + **官方源码** | 2D+3D 联蒸 + **Tab 10–11 证明 `0.2%` LoRA 微调可达全微调 `99%` 水平 (`79.8 vs 80.7`)** |
| **P19** | **Utonia** | `F2` | **顶会已录用**: *ICML 2026* (`arXiv:2603.03283`) | 精读 arXiv HTML5 全文 + **官方源码** | `Point3DRoPE`（Eq. 1–5）统合一通室内/驾驶/物体 137M 编码器（权重同样不兼容 PT-v3m1） |
| **P20** | **PointMamba** | `F2` | arXiv 2024 预印本 (`arXiv:2402.10739`) | 精读 arXiv HTML5 全文 | 最早把 Mamba 引进物体点云；但因 FPS/KNN 导致大规模 ScanNet 掉点 `-16 pp`（LitePT Tab 19） |
| **P21** | **PCM** | `F2` | arXiv 2024 预印本 (`arXiv:2403.00762`) | 精读 arXiv HTML5 全文 | 6 路序提 + 共享 `Linear(xyz)`（稀疏图优于 RoPE）；训练超 100k 点显存限制剪裁 |
| **P22** | **CloudMamba** | `F2` | arXiv 2025 预印本 (`arXiv:2511.07823`) | 精读 arXiv HTML5 全文 + 公式 | X/Y/Z 轴向展开 + `GS6 (g=3)`，`4.922G` FLOPs；App B 推导 S6 等价于衰减因果注意 |
| **P23** | **FRNet** | `F2` | **正式出版已获 DOI**: *IEEE TIP 2025*, `10.1109/tip.2025.3550011` (`arXiv:2312.04484`) | 精读 arXiv HTML5 全文 + 消融 | `32×480` 视锥+点交互 + 水平 `1×3` 激光束插值；nuScenes-C Fog 雾天大幅领先（`69.1`） |
| **P24** | **ScaLR** | `F2` | arXiv 2023 预印本 (`arXiv:2310.17504`) | 精读 arXiv HTML5 全文 | 多驾驶集+WaffleIron+DINOv2-L 单样本蒸馏，nuScenes LP `67.8%` 且 Robo3D `mCE 87.4%` |
| **P25** | **SuperFlow** | `F2` / `T` | **顶会已录用**: *ECCV 2024* (`arXiv:2407.06190`) | 精读 arXiv HTML5 全文 | `D2S` 多帧稠密→稀疏对比证明 **`t=2` 帧最佳**（5–7 帧因动态车辆拉影失效） |
| **P26** | **4D-CS** | `T` | **正式/期刊公开**: *IEEE RA-L* (`arXiv:2501.02937`, DOI `10.48550/arXiv.2501.02937`) | 精读 arXiv HTML5 全文 | 集群先验 `TCE` 分组矢量注意，医治 4D 截断大目标 |
| **P27** | **SAM4D** | `T` | arXiv 2025 预印本 (`arXiv:2506.21547`) | 精读 arXiv HTML5 全文 + 消融 | 自车位姿补偿运动记忆把 NMP 降至 `592` (Tab 6) + 随机模态提示训练 (App A.2) |
| **P28** | **HiLoTs** | `T` | arXiv 2025 预印本 (`arXiv:2503.17752`) | 精读 arXiv HTML5 全文 | 高频短期动体与低频长效静态场景双层解耦时序融合 |
| **P29** | **Cutie** | `T` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.00304` (`arXiv:2310.12982`) | 精读 arXiv HTML5 全文 | Object Transformer 抗干扰物漂移流记忆（App B 明言需 3D 深度破遮挡） |
| **P30** | **PoinTTT** | `F2` / `T` | arXiv 2026 预印本 (`arXiv:2611.29059`) | 精读 arXiv HTML5 全文 + 消融 | **零初始化 `LaCT` 快权重 (`1MB`, Eq.1–2) 挂接 PTv3 编解码**；HOI4D 300 帧 **`42.6` 完胜 Mamba `39.9`**, ScanNet `0.3GB` 提 `+6.0` |
| **P31** | **UniMamba** | `F2` / `T` | **正式出版已获 DOI**: *IEEE TGRS 2026*, `10.1109/TGRS.2026.3727531` | **仅读公开摘要与 DOI 核实** | 遥感跨模态统一 Mamba 分割框架（Zhang 等人） |

### 1.3 跨模态特征对应不可靠、标定与透射遮挡（`A`: `P32`–`P39`）

| 编号 | 论文简称 | 主攻主线 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P32** | **AlignMiF** | `A` | **正式出版已获 DOI**: *CVPR 2024 Highlight*, `10.1109/cvpr52733.2024.02006` (`arXiv:2402.17483`) | 精读 arXiv HTML5 全文 | 揭秘真车光束粗大+时间失配；提出粗尺限定 `GAA` 对齐（细层保留独立自由）与 SGI |
| **P33** | **RoMa** | `A` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.01871` (`arXiv:2305.15404`) | 精读 arXiv HTML5 全文 | DINOv2 全局粗配准 + CNN 局部精微回归双阶段范式 |
| **P34** | **RoMa v2** | `A` | arXiv 2025 预印本 (`arXiv:2511.15706`) | 精读 arXiv HTML5 全文 | DINOv3 粗配 + Charbonnier 精度协方差 $\Sigma^{-1}$ 局部预测，RUBIK nuScenes **`57.3%`** (`30.9 pairs/s`) |
| **P35** | **MatchAnything** | `A` | arXiv 2025 预印本 (`arXiv:2501.07556`) | 精读 arXiv HTML5 全文 | 大规模跨模态（跨红外/深/光）不变特征通用匹配框架 |
| **P36** | **SEA-RAFT** | `A` | **顶会已录用**: *ECCV 2024* (`arXiv:2405.14793`) | 精读 arXiv HTML5 全文 + 公式 | **双 Laplace 混合似然 (Eq. 2)**，固定 $b_1=0$ 与自由重尾 $\alpha, b_2$ 自动降权遮挡/错配（EPE `0.248 → 0.179`） |
| **P37** | **BEVCalib** | `A` | **顶会已录用**: *CoRL 2025* (`arXiv:2506.02587`) | 精读 arXiv HTML5 全文 + 表格 | BEV 特征视锥空间外参标定，`±0.5m/±5°` 强扰动下保持 `4.3cm/0.13°`（证明 2D ±2 px 搜索应对不了大抖动） |
| **P38** | **LUDVIG** | `A` | arXiv 2024 预印本 (`arXiv:2410.14462`) | 精读 arXiv HTML5 全文 | 无体素再网格化的稀疏点-像素直接注意对应视角 |
| **P39** | **PointGS** | `A` | arXiv 2026 预印本 (`arXiv:2605.11520`) | 精读 arXiv HTML5 全文 | 用 3DGS + ICP 解决遮挡误采样；**但明确指出原版需 150 视角+10k 迭代不可用于单帧实时 AD，须蒸馏成单步半径缓冲** |

### 1.4 模态质量变化、平衡优化与协同验证（`Q` / `F`: `P40`–`P51`）

| 编号 | 论文简称 | 主攻主线 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P40** | **Deep Evidential Fusion** | `Q` | **正式出版已获 DOI**: *Information Fusion 2025*, `10.1016/j.inffus.2024.102648` (`arXiv:2309.05919`) | 精读 arXiv HTML5 全文 + 公式 | 主观逻辑融合 + 上下文折扣 Eq. 7–12；**重要发现：原论文 $\beta_k^t$ 是固定静态标量，暗光响应须扩展为 $\beta_k^t(x)$** |
| **P41** | **UP-Fuse** | `Q` / `F` | arXiv 2026 预印本 (`arXiv:2602.19349`) | 精读 arXiv HTML5 全文 + 公式/表格 | 用退化/OOD增强训练特征不稳定性场 $U$（相关性 `0.9595` 掉帧/`0.7802` OOD/`0.7258` 雾）→ $(1-U)\odot F_c$ 仅掉 `-1.2` PQ |
| **P42** | **MURTreeFormer** | `Q` / `F1` | **正式出版已获 DOI**: *IEEE JSTARS*, `10.1109/JSTARS.2025.3631272` (`arXiv:2509.04870`) | 精读 arXiv HTML5 全文 + 公式/消融 | 跨时相偶然不确定性：`SURM` 对 Top-$K$ 高熵差冲突补丁用 VAE 重采样局部覆写 (`79.80 → 82.40`) + `GMA/RH` |
| **P43** | **QUAM-SM** | `Q` | **顶会已录用**: *MICCAI 2026* (`arXiv:2606.18860`) | 精读 arXiv HTML5 全文 + 表格 | 形态对抗目标搜索 + MIS（Eq. 1–5）分离边界偶然与认知不确定度（REFUGE PCC **`0.80`**） |
| **P44** | **MSCR** | `F` / `Q` | arXiv 2026 预印本 (`arXiv:2610.24395`) | 精读 arXiv HTML5 全文 + 公式/表格 | 梯度截断仅控融合头 $f_c$，能力门控激发真互补恢复率 **`CR_rec: 4.85% → 34.35%`** |
| **P45** | **HalluSegBench** | `F` / `Q` | arXiv 2025 预印本 (`arXiv:2506.21546`) | 精读 arXiv HTML5 全文 + 公式/表格 | 对象替换反事实基准（`CMS` / `CCMS` / $\Delta\mathrm{IoU}_{\text{visual}}$），揭示模型视驱幻觉顽固（$\text{CCMS}<1$） |
| **P46** | **MMPareto** | `Q` | **顶会已录用**: *ICML 2024* (`arXiv:2405.17730`) | 精读 arXiv HTML5 全文 + 公式 | 揭示 Pareto 压缩多模态方差陷入尖锐最优点；将冲突方向恢复为 $\|g^m+g^u\|\cdot \gamma$ 护航弱分支 |
| **P47** | **ARL** | `Q` | **顶会已录用**: *ICCV 2025* (`arXiv:2507.10203`) | 精读 arXiv HTML5 全文 + 公式 | Eq. 16–17 证明最优模态权重比等于逆预测方差（熵估计）+ 偏置直接正则（Eq. 21–22） |
| **P48** | **MLA** | `Q` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.02592` (`arXiv:2311.10707`) | 精读 arXiv HTML5 全文 + 公式/表格 | 交替单模更新 + RLS 正交梯度防遗忘 + 熵引导融；CREMA-D 弱视分支 **`18.68% → 64.91%`** |
| **P49** | **M-SAM** | `Q` | **顶会已录用**: *NeurIPS 2025* (`arXiv:2510.24919`) | 精读 arXiv HTML5 全文 + 公式/表格 | Shapley 识别主导模态并仅平坦化其局部景观（Eq. 13, 18–21），释放非主导分支互补探索权 |
| **P50** | **EBMC** | `Q` | arXiv 2026 预印本 (`arXiv:2604.12518`) | 精读 arXiv HTML5 全文 | 基于能量差距的梯度协调优化（Eq. 8–12） |
| **P51** | **FastPID** | `Q` | arXiv 2025 预印本 (`arXiv:2509.20840`) | 精读 arXiv HTML5 全文 | 高速可微 PID 分解；**证实 Stage-I ECS 协调是破除张量幂竞争唯一根治手段（Tab V）** |

### 1.5 图像缺失、局部损坏与可信校准（`M`: `P52`–`P61`）

| 编号 | 论文简称 | 主攻主线 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P52** | **SensorFailureBench** | `M` / `Q` | **研讨会口头报告**: *CVPR 2025 Workshop TMM-OpenWorld Oral* (`arXiv:2503.18445`) | 精读 arXiv HTML5 全文 + 表格 | 建立 EMM / RMM / NM 三场景四指标评测体；实证 RGB 主导范式遇 EMM 骤降 `-15.5%` / 高噪仅 `2.31` |
| **P53** | **MetaBEV** | `M` | **正式出版已获 DOI**: *ICCV 2023*, `10.1109/iccv51070.2023.00801` (`arXiv:2304.09801`) | 精读 arXiv HTML5 全文 + 表格 | `Meta-BEV` 元查询 + `1/3 L + 1/3 C + 1/3 Both` 切换训练（丢像 **`58.3`** vs BEVFusion **`4.1%`**） |
| **P54** | **SimMLM** | `M` | **正式出版已获 DOI**: *ICCV 2025*, `10.1109/iccv51701.2025.02231` (`arXiv:2507.19264`) | 精读 arXiv HTML5 全文 + 公式/表格 | DMoME + **$\mathcal{L}_{\text{MoFe}}$ 单调保底惩罚**使反直觉退化 **`CR: 14.60% → 7.20%`** 且降低 ECE |
| **P55** | **AdaMM** | `M` | **正式出版已获 DOI**: *MedIA 2026*, `10.1016/j.media.2026.104108` (`arXiv:2509.15017`) | 精读 arXiv HTML5 全文 + 公式 | BBDM Gram 蒸馏 + **明确教师与学生解码头不可共享权重（Unshared Decoders）** |
| **P56** | **UniMRSeg** | `M` | **正式出版已获 DOI**: *NeurIPS 2025*, `10.52202/085713-5634` (`arXiv:2509.16170`) | 精读 arXiv HTML5 全文 + 表格 | 反向注意适配器 + **Sec. 4.4 明确验证必须采用三阶段非耦合渐进训练**（单阶段极难收敛） |
| **P57** | **SemBridge** | `M` | **顶会已录用**: *AAAI 2026* (`arXiv:2511.08901`) | 精读 arXiv HTML5 全文 | Wasserstein OT 测量特征鸿沟 + SFM 课程混合 + SKA 注意力最传输对齐缺省流形 |
| **P58** | **MST-KDNet** | `M` | **正式出版已获 DOI**: *MICCAI 2025*, `10.1007/978-3-032-04984-1_10` (`arXiv:2507.22626`) | 精读 arXiv HTML5 全文 + 公式/表格 | MS-TKD EVD (`max/min/mean`) + Z-score 标准化逻辑 KL (`SLKD`, Eq. 6–8) + GSME（去之 ET 降 `-6.4`） |
| **P59** | **MMA-LTS** | `M` / `Q` | **顶会已录用**: *MICCAI 2026* (`arXiv:2610.11419`) | 精读 arXiv HTML5 全文 + 公式/表格 | **零重训保 mIoU**：`VDS` 马氏困难度 × 缺省 Token FiLM 调节局部温度（BraTS20 ECE `20~27% → 10~15%`） |
| **P60** | **Sequential IB (SMSN)** | `M` | **顶会已录用**: *ICLR 2026 Poster* (OpenReview 公开记录) | **仅读公开摘要与 OpenReview 摘要核实** | 信息论证明序贯瓶颈（IBFM）较并行融合保留更高跨模共有信息上界 |
| **P61** | **IncomSeg** | `M` | **正式出版已获 DOI**: *ESWA 2026*, `10.1016/j.eswa.2026.132891` | **仅读公开摘要与 DOI 核实（付费未解封）** | 跨模态增强与局部几何关系蒸馏至无图像激光模型（原第一阶段未核验数字已删） |

---

## 二、 期刊与顶会覆盖度统计矩阵（Search & Coverage Progress Matrix）

| 目标期刊 / 顶会 / 开源平台 | 关注检索主题领域 | 初步筛选数 | 纳入核心列表 | **已精读全文 (arXiv/源码)** | **仅摘要与 DOI 核实** | 尚未阅读全文 / 后续待补清单 |
|---|---|---|---|---|---|---|
| **CVPR (2024–2026)** | PTv3, LitePT, UPLiFT, AlignMiF, RoMa, Rein, Cutie, MLA, HalluSegBench(方向) | 22 | 9 | **9** (`PTv3`, `LitePT`, `UPLiFT`, `AlignMiF`, `RoMa`, `Rein`, `Cutie`, `MLA` 及相关) | 0 | 后续可扩：CVPRW `SensorFailureBench` 衍生基准与最新多模态感知 |
| **ICCV / ECCV (2023–2025)** | MetaBEV, SimMLM, LoftUp, ARL, FiT3D, SuperFlow, SEA-RAFT | 16 | 7 | **7** (`MetaBEV`, `SimMLM`, `LoftUp`, `ARL`, `FiT3D`, `SuperFlow`, `SEA-RAFT`) | 0 | 无缺口（全部精读完毕） |
| **NeurIPS / ICML / ICLR (2024–2026)** | JAFAR, Concerto, Utonia, AnyUp, MMPareto, UniMRSeg, M-SAM, Sequential IB | 18 | 8 | **7** (`JAFAR`, `Concerto`, `Utonia`, `AnyUp`, `MMPareto`, `UniMRSeg`, `M-SAM`) | **1** (`Sequential IB / SMSN`) | 待 OpenReview PDF 提取 `Sequential IB` 具体消融系数与特征结构 |
| **3DV / CoRL / AAAI / MICCAI (2024–2026)** | PathFusion, BEVCalib, SemBridge, MST-KDNet, MMA-LTS, QUAM-SM | 14 | 6 | **6** (`PathFusion`, `BEVCalib`, `SemBridge`, `MST-KDNet`, `MMA-LTS`, `QUAM-SM`) | 0 | 无缺口 |
| **IEEE TPAMI / TIP / RA-L / TGRS / JSTARS (2024–2026)** | Rein++, FRNet, 4D-CS, UniMamba, MURTreeFormer | 15 | 5 | **4** (`Rein++`, `FRNet`, `4D-CS`, `MURTreeFormer`) | **1** (`UniMamba` TGRS) | 待 IEEE Xplore 全文下载精读 `UniMamba` 模块与遥感→AD 差异细节 |
| **Information Fusion / MedIA / ESWA (2025–2026)** | Deep Evidential Fusion, AdaMM, IncomSeg | 8 | 3 | **2** (`Deep Evidential`, `AdaMM`) | **1** (`IncomSeg` ESWA) | 待校内权限获取 `IncomSeg` 全文核对真实对比基线 |
| **arXiv 最新 2025–2026 前沿预印本** | DITR, DINOv2/v3, DVT, SINDER, FreqFusion, CloudMamba, PCM, UP-Fuse, MSCR, EBMC, FastPID, SAM4D, HiLoTs, PointGS, LUDVIG, MatchAnything, RoMa v2, ScaLR, PointMamba, PoinTTT, HalluSegBench | 35+ | 23 | **23**（100% 完整下载 HTML5 核查公式与表格） | 0 | 动态滚动增补（如 2026 年底新发 4D Test-Time Adaptation 文献 `ATTA-4DSeg`） |
| **汇总 (Total Coverage)** | **覆盖 F1 / F2 / F / A / Q / M / T 七向体系** | **128+** | **61** | **58（占 95.1%）** | **3（占 4.9%）** | 跨机本机盘符 URI 外链清除率 `100%`；源码兼容核验率 `100%` |

---

## 三、 第一阶段 $\rightarrow$ 第二阶段 纠偏与核验修正台账（Corrections Log）

| 序号 | 第一阶段问题位置 | 第一阶段错误 / 不精确表述 | 第二阶段核实事实与纠正措施 |
|---|---|---|---|
| **C1** | 原 [README.md](./README.md) & [01_fusion_accuracy_F.md](./01_fusion_accuracy_F.md) | 笼统把 DITR `-3.6 pp` 末级融合掉点当作全局通则；忽略室外不可见扩散失效本质 | 精读 **DITR Table 5 & 8** 修正：`ScanNet200` 确实为 `-3.6 pp` (`41.2→37.6`)，但 **`nuScenes` 仅 `-0.6 pp` (`83.1→82.5`)**；SemanticKITTI 不可见区增益仅 `+0.2 pp` (ScanNet200 `+5.2 pp`) |
| **C2** | 原 [README.md](./README.md) & [04_correspondence_A.md](./04_correspondence_A.md) | 断言 `proposal_model.py` `anchors=[[0,0],[-1,0],[1,0],[0,-2],[0,2.]]` 为“方向错位 Bug” | 源码逐行对照 `grid_values` 与 `depth_buffer` (`xy[:,0]=width, xy[:,1]=height`) 及 `tanh` 与 `valid[:,3:]`：并非坐标轴 Bug，修正为**“强垂直先验 `[0,±2]` vs 宽水平外推 `[±2,0]` 的待消融结构假说”** |
| **C3** | 原 [06_missing_modality_M.md](./06_missing_modality_M.md) L33 | 在未读取 `IncomSeg` 全文时写出未经核实的既有基线 `+0.9% mIoU` 提升幅度断言 | **彻底删除未经全文验证的数字与单模态基线断言**，降级标明为 `仅读公开摘要与 DOI 核实` |
| **C4** | 原 [02_image_branch.md](./02_image_branch.md) | 仅罗列 `LoftUp/JAFAR/AnyUp` 名称，未揭示与冻结探针流形冲突 | 精读 **AnyUp Tab 11** 与 **UPLiFT Fig. 10–11** 披露：`LoftUp` 因 SAM 蒸馏大幅漂移原分布致冻结探针跌至 **`3.82`**，而 `AnyUp (37.91)` 与 `UPLiFT (O(nT), 65.38)` 兼顾流形保真与多相机线性加速 |
| **C5** | 原 [03_point_branch.md](./03_point_branch.md) | 未严格标定 `PTv3 / Sonata / Concerto / Utonia / LitePT` 检查点兼容性 | 逐一核查源码配置，明晰**全系主干间权重完全不兼容**（`BN1d` vs `LN`、通道与 `PointROPE` 差异），隔离可控换骨对比与平滑增量路径 (`PoinTTT LaCT`) |
| **C6** | 原 [05_quality_complementarity_Q.md](./05_quality_complementarity_Q.md) | 未拆穿 `Deep Evidential Fusion` 静态折扣盲区 | 精读 **Eq. 7–12** 指出原论文 $\beta_k^t$ 是固定标量而非退化条件函数 $\beta_k^t(x)$，促生“用 **UP-Fuse** $U(u,v)$ 动态驱动证据折扣”这一自主核心突破 |
| **C7** | 全目录 Stage 1 文件 | 大量文档内残留本机盘符绝对路径 `file-URI`（跨机失效） | **100% 重写并替换为干净仓库相对路径**（`./...`、`../../...`、`../../../pointcloud_lab/...`） |
