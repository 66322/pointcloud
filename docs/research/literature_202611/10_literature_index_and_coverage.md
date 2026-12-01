# 文献总索引、发表核实清单、期刊会议覆盖度与多阶段纠偏日志（第六阶段扩容至 151 篇）

> **本索引统计口径说明（100% 与摘要及全文阅读记录严格一致）**：
> - 总计纳入核实文献 **151 篇（`P01`–`P151`）**（含一至五阶段 `P01–P98` + 第六阶段二维视觉与三维点云单模态/跨领域增补 `P99–P151` `53` 篇；与 [sensor_heterogeneity_202611](../sensor_heterogeneity_202611/02_论文检索范围与遍历记录.md) 专题 50 篇并行零重复复核），其中：
>   - **`145 篇`已完成全文精读（`139` 篇 `arXiv HTML5` + `6` 篇 `CVPR OpenAccess` 完整 PDF：`P65, P69, P78, P94, P97, P98`，含正文公式、消融表格、实测硬件与开源代码对照）**；
>   - **`6 篇`为“仅读公开摘要 / DOI / 仓库或 OpenReview 记录”**（`P31 UniMamba`、`P60 Sequential IB/SMSN` [OpenReview PDF 网关受限返回 134B 非 PDF 响应]、`P61 IncomSeg`、`P95 PatchFusion`、`P96 DynaFusion`、**`P151 FTransUNet`** [IEEE TGRS 付费全文未得，仅核 DOI `10.1109/tgrs.2024.3373033` 与官方仓库]；因受限于出版社付费墙或网关拦截，**严禁猜测未披露的内部公式与缺省硬件数据**）。
> - **出版分级严格遵循四档客观事实**，不杜撰任何未经核实的 `CCF` 或 `中科院分区` 标签：
>   1. **正式出版已获 DOI 期刊/会议**（含 CrossRef / 官方页面可验 DOI）；
>   2. **顶会已录用 / 官方项目主页公布**（含 CVF/NeurIPS/ICML/ICLR/CoRL/ICRA/AAAI 等正式录用但本次未获 CrossRef 明确 DOI）；
>   3. **技术报告 / 研讨会论文**（Workshop / Tech Report）；
>   4. **arXiv 预印本**（以 `export.arxiv.org` 元数据为最终准绳，未在 metadata 见录用注记者绝不擅自升档）。

---

## 一、 核心文献全索引总表（`P01`–`P98`）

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
| **P14** | **DITR** | `F` 基线 | **顶会已录用**: *3DV 2026* (`arXiv:2503.18944`) | 精读 arXiv HTML5 全文 + **官方源码** | PT-v3m1-image 四级 `proj_image_feat`；Tab 5 nuScenes 末级掉 `-0.6` vs ScanNet200 `-3.6`；Tab 8 室外盲区仅 `+0.2` |
| **P15** | **PTv3** | `F2` 基线 | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.00463` (`arXiv:2312.10035`) | 精读 arXiv HTML5 全文 + 表格 | Hilbert/Z 序列化局部窗口注意，`46.1M`，nuScenes val `80.4`（去 TTA `78.3`）；缺跨切块长记 |
| **P16** | **LitePT** | `F2` | **顶会已录用**: *CVPR 2026 Highlight* (`arXiv:2512.13689`) | 精读 arXiv HTML5 全文 + **官方源码** | 剔除占用 67% 参数的 `xCPE`，以 `C-C-C-A-A + PointROPE` (`12.7M`) 获 nuScenes **`82.2`**（单遍 `80.4`） |
| **P17** | **Sonata** | `F2` | **顶会已录用**: *CVPR 2025* (`arXiv:2503.16429`) | 精读 arXiv HTML5 全文 + **官方源码** | 揭秘室内掩膜 xyz 重建捷径，转自蒸馏；**与 PT-v3m1 `BN1d` 权重严格不兼容** |
| **P18** | **Concerto** | `F2` | **顶会已录用**: *NeurIPS 2025* (`arXiv:2510.23607`) | 精读 arXiv HTML5 全文 + **官方源码** | 2D+3D 联蒸 + **Tab 10–11 证明 `0.2%` LoRA 微调可达全微调 `99%` 水平 (`79.8 vs 80.7`)** |
| **P19** | **Utonia** | `F2` | **顶会已录用**: *ICML 2026* (`arXiv:2603.03283`) | 精读 arXiv HTML5 全文 + **官方源码** | `Point3DRoPE`（Eq. 1–5）统合一通室内/驾驶/物体 137M 编码器（权重同样不兼容 PT-v3m1） |
| **P20** | **PointMamba** | `F2` | arXiv 2024 预印本 (`arXiv:2402.10739`) | 精读 arXiv HTML5 全文 | 最早把 Mamba 引进物体点云；但因 FPS/KNN 导致大规模 ScanNet 掉点 `-16 pp`（LitePT Tab 19） |
| **P21** | **PCM** | `F2` | arXiv 2024 预印本 (`arXiv:2403.00762`) | 精读 arXiv HTML5 全文 | 6 路序提 + 共享 `Linear(xyz)`（稀疏图优于 RoPE）；训练超 100k 点显存限制剪裁 |
| **P22** | **CloudMamba** | `F2` | **顶会已录用**: *AAAI 2026* (`arXiv:2511.07823`) | 精读 arXiv HTML5 全文 + 公式 | X/Y/Z 轴向展开 + `GS6 (g=3)`，`4.922G` FLOPs (4090)；App B 推导 S6 等价于衰减因果注意 |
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

### 1.6 第四阶段：高效融合网络、Token 裁剪、超点加速与时序缓存（`P62`–`P81`）

> 算力/Params/FLOPs/Latency/VRAM/Hardware 完整 8 维实测表与 18 项要素详表见 [16_efficient_fusion_and_resource_optimization.md](./16_efficient_fusion_and_resource_optimization.md)。

| 编号 | 论文简称 | 主攻模块 / 分支 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P62** | **OA-CNNs** | `F2` / 效率 | **正式/顶会已录用**: *CVPR 2024* (`arXiv:2403.14418`) | 精读 arXiv HTML5 全文 + 表格 | 无自注意稀疏 CNN（动态感受野+ARConv），RTX 3090 `213ms / 3.6G`, nuScenes `78.9` |
| **P63** | **LION** | `F2` / 效率 | arXiv 2024 预印本 (`arXiv:2407.18232`, 项目主页公布) | 精读 arXiv HTML5 全文 + 表格 | 大分组线性 RNN (`4096`), WOD `1.4M / 58.5G`, 坦承因果扫描并行延迟仍逊于最优化窗口注意 |
| **P64** | **Voxel Mamba** | `F2` / 效率 | arXiv 2024 预印本 (`arXiv:2406.10700`) | 精读 arXiv HTML5 全文 + 表格 | 无分组单序列 Hilbert 扫描 + DSB + IWP, A6000 显存 `3.7 GB`, Hilbert (`67.5`) > Z (`67.0`) |
| **P65** | **CamPoint** | `F2` / 效率 | **顶会已录用**: *CVPR 2025* (CVF OpenAccess 全文, pp. 11822–11832) + `github.com/freekatz/CamPoint` | **精读 CVPR 2025 完整 PDF** | 单卡 RTX 4090 实测：S3DIS Area5 `83.3` / 6-fold `94.7` (`22ms / 3.70G / 7h`)、ScanNetV2 `77.7 val / 77.5 test` (`28ms / 1.80G / 44h`)；Sec. 6 明确承认在**动态场景中失效** |
| **P66** | **SEPatch3D** | `F1` / 效率 | **顶会已录用**: *CVPR 2026* (`arXiv:2604.14563`) | 精读 arXiv HTML5 全文 + 表格 + 官方源码 | 实证直接剪枝令 `mFP 35.4->53.2%`; 源码核实 `SPSS` 基于时序参考点为整帧选单一 `ps=(18,20)`，经 `CGFE` 拼回单栅格（单帧 DITR 须重构选块条件） |
| **P67** | **ALGM** | `F1` / 效率 | **正式/顶会已录用**: *CVPR 2024* (`arXiv:2406.09936`) | 精读 arXiv HTML5 全文 + 表格 + 官方源码 | 零新参 CLAP+GBM 2D 合并 (`A100` `-34.8%` FLOPs, `+60%` 吞吐); 源码核实 `sqrt(N)` 强方阵隐患（DITR `27×48=1296` 会误折为 `36×36`） |
| **P68** | **MVPruner** | `F1` / 效率 | **顶会已录用**: *ECCV 2026* (`arXiv:2606.27660`) | 精读 arXiv HTML5 全文 + 表格 | 多视角动态预算分配，保留 10% Token 提速 `3.80×–4.97×`, 精保率 `94.5%–98.5%` |
| **P69** | **DAR-TR-PEFT** | `F1` / 效率 | **顶会已录用**: *CVPR 2025* (CVF OpenAccess 全文, pp. 14954–14964) + `github.com/AVC2-UESTC/DAR-TR-PEFT` | **精读 CVPR 2025 完整 PDF** | 单卡 RTX 4060 Ti (`DINOv2-B 518×518`)：`Total 87.86M / Trainable 2.57M (2.92%)`, `90.83–91.54 GFLOPs` (`k=0.5`), rank-48 `TC`, Eq.(9) `M⊙FFN(X)` 防偏置坍塌（Eq.(10) 含 `h=w=sqrt(p)` 方阵假设） |
| **P70** | **DiveUp** | `F1` / 效率 | arXiv 2026 预印本 (`arXiv:2603.13571`) | 精读 arXiv HTML5 全文 + 表格 | 多 VFM COM 共识场 + 峰度 $K(p)$ 去伪影，A6000 `0.66M / 17.8 FPS / 1.7 GB` (`3.5×` 省于 AnyUp) |
| **P71** | **EZ-SP** | `F2` / 传播 / 效率 | **顶会已录用**: *ICRA 2026* (`arXiv:2512.00385`) | 精读 arXiv HTML5 全文 + 表格 | `60k` 边嵌入 CNN + GPU WCC 合并，`0.39M / 1.7M pt/s / 0.25GB`, **`72×`** 快于 PTv3 且可阻断越界溢出 |
| **P72** | **SPT** | `F2` / 传播 / 效率 | **正式/顶会已录用**: *ICCV 2023* (`arXiv:2306.08045`) | 精读 arXiv HTML5 全文 + 表格 | 层级超点图 Transformer (`0.21M`, 3h 训练), 依赖 CPU PCP 预分（为 `EZ-SP` 前代） |
| **P73** | **DynMM** | `Q` / 效率 | **研讨会已录用**: *CVPRW 2023 MULA* (`arXiv:2204.00102`) | 精读 arXiv HTML5 全文 + 表格 | Gumbel MoE 条件计算网关，NYU-Dv2 省深度分支 **`21.1%–55.1%`** MAdds |
| **P74** | **SparseLIF** | `A` / 效率 | **正式/顶会已录用**: *ECCV 2024* (`arXiv:2403.07284`) | 精读 arXiv HTML5 全文 + 表格 | 全稀疏检测省 BEV 网格 (`PAQG+RIAS+UAF`), A100 端到端 `340ms` (`V2-99` 图骨干仍是主要耗时) |
| **P75** | **LRS4Fusion** | `F2` / 远距 | arXiv 2025 预印本 (`arXiv:2508.13995`) | 精读 arXiv HTML5 全文 + 表格 | 稀疏点云直接交互+Vim MGU 深度补全至 `250m` (`64ms / 1.3GB`), 避开 $O(R^2)$ BEV 内存爆炸 |
| **P76** | **UniSeg** | `F` 基线参照 | **正式/顶会已录用**: *ICCV 2023* (`arXiv:2309.05573`) | 精读 arXiv HTML5 全文 + 表格 | 体素+点+距离+RGB 四流融合 (`147.6M / 145ms`, 0.2× `28.8M / 84.6ms`), 重算力负面警示 |
| **P77** | **2DPASS** | `M` / 效率 | **正式/顶会已录用**: *ECCV 2022* (`arXiv:2207.04397`) | 精读 arXiv HTML5 全文 + 表格 | MSFSKD 蒸馏全推理 0 相机，Tesla V100 `40–44 ms` (vs 多支路 `2374 ms`, `nuScenes 79.4%`) |
| **P78** | **IPFP** | `M` / `A` / 效率 | **顶会已录用**: *CVPR 2026* (CVF OpenAccess 全文, pp. 42049–42060) | **精读 CVPR 2026 完整 PDF** | 训练期深度反投非对齐图中心 (`+0.03M` 轻量 Conv, `N/N_p=5%`, nuScenes 随机 3 图 + Eq.8 异步补偿), 测时纯 LiDAR (`46.160M`)：RTX 4090 `bs=1` PTv3* SK `68.6->71.1±0.3`, nuScenes `80.3->81.4±0.2`, Waymo `71.2->72.4±0.1` (Tab 6 证重 2D 预训反逊轻量 Conv) |
| **P79** | **SpaceCache** | `T` / 效率 | arXiv 2026 预印本 (`arXiv:2610.21207`) | 精读 arXiv HTML5 全文 + 表格 | 免训 Stage 3/4 空间哈希缓存 (`LitePT-B` Waymo `1.65×`), `ΔSta=0.0`, 验证不能缓浅层与须置信驱逐 |
| **P80** | **LADY** | `T` / 效率 | **正式/期刊录用**: *IEEE RA-L 2025/2026* (`arXiv:2512.15038`) | 精读 arXiv HTML5 全文 + 表格 | RWKV-7 线性交叉注意，Jetson AGX Orin `N=10/30/50` 帧均恒定 **`187ms / 350–480MB`** |
| **P81** | **MambaMOS** | `T` / 动态 | **正式/顶会已录用**: *ACM MM 2024* (`arXiv:2404.12794`) | 精读 arXiv HTML5 全文 + 表格 | 时间线索自举嵌入 `TCBE` + 运动感知 `MSSM`, Sem.KITTI-MOS val `82.3` (`F=10` OOM 显存警示) |

### 1.7 第四阶段：边界阻断、跨区域语义传播与不确定度理论增补（`P82`–`P98`）

> 18 项要素与八大方向深度剖析见 [17_deep_mechanisms_propagation_and_open_problems.md](./17_deep_mechanisms_propagation_and_open_problems.md)。

| 编号 | 论文简称 | 主攻模块 / 分支 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P82** | **BFANet** | `F2` / 传播阻断 | arXiv 2025 预印本 (`arXiv:2503.12539`) | 精读 arXiv HTML5 全文 + 表格 + 官方源码 | 语义-边界分离 QKV + CUDA `sem_margin.cu` (`3.9×`), 4090 无 TTA `60.7ms`, ScanNet200 `37.3`; **源码实审暴露 `BFANet_SegHeader K=1` Softmax 恒 1.0 退化与 `O(N^2)` CPU 拷贝边界核陷阱** |
| **P83** | **NTN** | `F2` / 天气域泛化 | **顶会已录用**: *CVPR 2025* (`arXiv:2503.15910`) + `github.com/engineerJPark/NTN` | 精读 arXiv HTML5 全文 + 表格 + 官方源码 | **超类特征绑定 (`FB`) + 线束级蒸馏 (`BFD`)**：`SK->STF 38.9 (+2.6)`, `POSS->STF 46.2 (+7.9)`, nuScenes 真雨 `47.8->49.6`, nuScenes-C Things `40.7->53.1`；源码核实 `get_ringID` 强依赖扫描角回绕顺序 |
| **P84** | **BALViT** | `F2` / 少标泛化 | **正式出版已获 DOI**: *IEEE IROS 2025*, `10.1109/IROS60139.2025.11247689` (`arXiv:2503.03299`) | 精读 arXiv HTML5 全文 + 表格 | 冻结 Cityscapes ViT 处理 RV + 并行 BEV 双向自适应，1% SemKITTI 达 `51.80` (远超 LoRA `46.27`) |
| **P85** | **Mlpfseg** | `A` / 遮挡对齐 | arXiv 2025 预印本 (`arXiv:2510.06687`) | 精读 arXiv HTML5 全文 + 表格 | `TrafficScene` 光场+雷达基线；点像素重构 `PFFM` + 跨模深度差感知 `DDPM` 抑制遮挡混叠 |
| **P86** | **3D-AVS** | `Q` / 弱光互补 | **顶会已录用**: *CVPR 2025* (`arXiv:2406.09126`) | 精读 arXiv HTML5 全文 + 表格 | 图像词表+雷达局部扇区 `SMAP`, nuScenes OV `36.2`, Fig. 5 证实夜间大雨下 LiDAR TPSS 反超图像 |
| **P87** | **IGLOSS** | `F2` / 原型匹配 | **顶会已录用**: *NeurIPS 2026* (`arXiv:2604.01361`) | 精读 arXiv HTML5 全文 + 表格 | 文生图提取 DINOv2 类原型 + 逻辑回归 `LR` 适配 `ScaLR+`, nuScenes OV **`47.5`** (纯 3D `200ms`) |
| **P88** | **LogoSP** | `F2` / 负参照 | **顶会已录用**: *CVPR 2025* (`arXiv:2506.07857`) | 精读 arXiv HTML5 全文 + 表格 | 局域-全局超点自监督分组（ScanNet `35.8`, **nuScenes 仅 `20.1`**, 警示纯无监督 DINO 室外稀疏陷阱） |
| **P89** | **PointCSP** | `F2` / 跨样传播 | arXiv 2026 预印本 (`arXiv:2605.01759`) | 精读 arXiv HTML5 全文 + 表格 | 批内序列化 SSM 跨样扩散 `CSP` + 异构稳定蒸馏 `SPD` 消除测试批依赖（`S3DIS Area5 88.2`, 给 CamPoint `+2.0`） |
| **P90** | **GAFusion** | `A` / 稀疏引导 | arXiv 2024 预印本 (`arXiv:2411.00340`) | 精读 arXiv HTML5 全文 + 表格 | LiDAR 稀疏占用 `LOG` + 深度 `SDG` 先行约束视觉提升 (`nuScenes test 74.9 NDS`) |
| **P91** | **QMF** | `Q` / 动态理论 | **顶会已录用**: *ICML 2023* (`arXiv:2306.02050`) | 精读 arXiv HTML5 全文 + 理论公式 | Rademacher 复杂度证明权重须与单模损失负相关，加能量不确定度秩正则 $\mathcal{L}_{\text{reg}}$ |
| **P92** | **PDF** | `Q` / 相对校准 | **顶会已录用**: *ICML 2024* (`arXiv:2406.04802`) | 精读 arXiv HTML5 全文 + 表格 | Co-Belief (`Mono+Holo Confidence`) + 分布均匀度相对校准 (`DU`), $\epsilon=10$ 高噪最优 |
| **P93** | **SAL-4D** | `T` / 时序界限 | arXiv 2025 预印本 (`arXiv:2504.00848`) | 精读 arXiv HTML5 全文 + 表格 | SAM2+CLIP 4D 蒸馏：**证明语义4帧顶、追踪8帧顶、16帧反衰；`10% 不对齐 Mix` 反提动态 `IoU_th +5.7`** |
| **P94** | **GeoID** | `T` / 损坏 TTT | **顶会已录用**: *CVPR 2026* (CVF OpenAccess 全文, pp. 24206–24216) + `github.com/hskim617/GeoID` | **精读 CVPR 2026 完整 PDF** | 几何内点判别 (`GeoID`) + 双向不可靠过滤 (`BiUPF`)；A6000 ~2 FPS (`stride=1`) / >12 FPS (`stride=30`), SK-C `42.33->46.96`, nuScenes-C `51.25->56.73`（Tab 4 证去 `BiUPF` 在 Cross Sensor 跌 `-2.7`） |
| **P95** | **PatchFusion (ISPRS)** | `A` / `Q` 驾驶融 | **正式出版已获 DOI**: *ISPRS JPRS 2026*, `10.1016/j.isprsjprs.2026.09.008` | **仅读摘要/DOI与作者元数据核实** | 面向自动驾驶错位、遮挡与光照变换的弹性雷达-相机融合分割（付费正文未得） |
| **P96** | **DynaFusion** | `Q` / 效率参照 | **正式发表摘要核实**: *IEEE Access 2025*, Vol.13, pp.213140–213150 | **仅读公开检索摘要与主数核实** | 体素熵难度 $\delta$ + 仅 Top-$p\%$ 难样本走双视角可变形融 + Top-$q\%$ 走 $k$-NN (`nuScenes test 82.4`, `SK 70.2`) |
| **P97** | **SAG-GNN** | `A` / GNN | **顶会已录用**: *CVPR 2026* (CVF OpenAccess 全文, pp. 31410–31420) + `github.com/tinxu0203/SAG-GNN` | **精读 CVPR 2026 完整 PDF** | `ProxyCLIP` `l=16` 概率分布输入 `C×C` 通道 + `N×N` 空间双向对齐与 `Z=S^A(S^B)^T` 调制交叉注意（4×RTX 3090, MegaDepth `k=10` AUC `21.02/65.81/74.20 > A2-GNN 17.29/54.41/62.24`） |
| **P98** | **MORE-STEM** | `T` / 4D 查询 | **顶会已录用**: *CVPR 2026* (CVF OpenAccess 全文, pp. 31462–31471) | **精读 CVPR 2026 完整 PDF** | 4×V100 32GB 冻结 `LLaMA2-7B` + 3 帧 `CFTVA` + `STEM` 状态空间 `h_t(v)` + `LTM/STM` `w_i^bias` 类平衡，SemKITTI val `74.6` (`0.19s/query, 28.9GB`) |

### 1.8 二维视觉前沿、纯三维点云深化与跨领域迁移新增文献（`P99–P151`，`53` 篇，详述见 [19](./19_unimodal_vision_and_pointcloud_research.md) 与 [20](./20_cross_domain_transfer_and_new_research_problems.md)）

| 编号 | 论文简称 | 主攻模块 / 分支 | 出版分类 & 精确出处 / 标识符 | 阅读深度 | 核心贡献与关键发现摘要 |
|---|---|---|---|---|---|
| **P99** | **ViT Registers** | `2D §2.1` | **顶会已录用**: *ICLR 2024* (`arXiv:2309.16588`, `dinov2_reg4`) | 精读 arXiv HTML5 全文 | Register token 剥离 ViT 高范数伪影（DINOv2+reg ADE20k `47.9 > 46.6`）；**源码实证上游 DITR 已调用 `reg4`** |
| **P100** | **Probe3D** | `2D §2.1` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.02059` (`arXiv:2404.08636`) | 精读 arXiv HTML5 全文 | 冻结 VFM 深度-法线像素误差相关仅 `0.13`；学到“视角依赖”非大角度 3D 一致（纠正盲信 VFM 几何假说） |
| **P101** | **AM-RADIO** | `2D §2.1` | **正式出版**: *CVPR 2024*, pp.12490–12500 (`arXiv:2312.06709`) | 精读 arXiv HTML5 全文 | 聚合 CLIP+DINOv2+SAM 单主干（`ADE20k 51.34`, `VOC 86.20`），长边自适缩放减 `20%` tokens |
| **P102** | **SegDINO** | `2D §2.1` | arXiv 2025 预印本 (`arXiv:2509.00833`) | 精读 arXiv HTML5 全文 | 冻结 DINOv3 + 极简轻量 MLP 即可精准分割（TN3K `DSC 0.8318`），无需重型解码器 |
| **P103** | **SegDINO v2** | `2D §2.1` | **正式出版已获 DOI**: *MICCAI 2026*, `10.1007/978-3-032-38085-2_48` (`arXiv:2606.17972`) | 精读 arXiv HTML5 全文 | `TPA` 伪金字塔重组 + `SAD`（`27.68M`, `51 FPS`），免多算提取中间多尺度增强小目标边界 |
| **P104** | **ViT-CoMer** | `2D §2.1` | **顶会已录用**: *CVPR 2024* (`arXiv:2403.07392`) | 精读 arXiv HTML5 全文 | 免重训向平层 ViT 内部双向喂回 `MRFP` 卷积多尺度局部细节（`COCO 64.3 AP`, `ADE20k 62.1 mIoU`） |
| **P105** | **MambaVision** | `2D §2.1` | **顶会已录用**: *CVPR 2025* (`arXiv:2407.08083`) | 精读 arXiv HTML5 全文 | 对称视觉 Mamba + 每阶段后半 `N/2` 自注意力（`82.3 > 81.4`，`MambaVision-B ADE20k 49.1`） |
| **P106** | **VSSD** | `2D §2.1` | **正式出版已获 DOI**: *ICCV 2025*, `10.1109/iccv51701.2025.01007` (`arXiv:2407.18559`) | 精读 arXiv HTML5 全文 | 非因果状态空间对偶 `NC-SSD`（`VSSD-T 83.7%`, ADE20k `+3.5 vs Swin-T`），但自承密集增量仍限 |
| **P107** | **BiRefNet** | `2D §2.2` | **正式出版已获 DOI**: *CAAI AIR 2024*, `10.26599/AIR.2024.9150038` (`arXiv:2401.03407`) | 精读 arXiv HTML5 全文 | 未缩放高清原图梯度双边参考 `InRef/OutRef`，`DIS5K S_m +6.8%`；启发局部切块精炼 |
| **P108** | **OverLoCK** | `2D §2.2` | **正式出版已获 DOI**: *CVPR 2025 Oral*, `10.1109/cvpr52734.2025.00021` (`arXiv:2502.20087`) | 精读 arXiv HTML5 全文 | **`Stage4->3` 硬拼循环掉至 `76.8%/39.5%`**；`DDS+ContMix` 用先验调动态卷积核（COCO `52.4/45.4`） |
| **P109** | **FADC** | `2D §2.3` | **顶会已录用**: *CVPR 2024 Highlight* (`arXiv:2403.05369`) | 精读 arXiv HTML5 全文 | `AdaDR + AdaKern + FreqSelect` 仅 `+0.5M` 参让 `PIDNet-M` 达 `81.0` (`37.7 FPS` 3090)，兼救细杆大车 |
| **P110** | **Histoformer** | `2D §2.4` | **正式出版已获 DOI**: *ECCV 2024*, `10.1007/978-3-031-72670-5_7` (`arXiv:2407.10172`) | 精读 arXiv HTML5 全文 | 排序动态强度分箱双向注意 `DHSA`（`Outdoor-Rain 32.08 dB`），启发同质退化分箱降噪（$C\times B\le 44$） |
| **P111** | **EDTR** | `2D §2.4` | **顶会已录用**: *ICCV 2025* (`arXiv:2507.22459`) | 精读 arXiv HTML5 全文 | **关键警示**：`SR4IR PSNR 22.85` 却分割仅 `56.2%`；`EDTR-4step` 部分扩散+`FM/HLF` 达 `65.3%`（`PSNR 21.48`） |
| **P112** | **SSR** | `2D §2.4` | arXiv 2026 预印本 (`arXiv:2608.01760`) | 精读 arXiv HTML5 全文 | 超像素中心引导扫 `Mamba`（`7.05M`, `Outdoor 33.22 dB > Hilbert 32.03`）；坦言实测慢于 FlashAttn ViT |
| **P113** | **MambaIRv2** | `2D §2.4` | **顶会已录用**: *CVPR 2025* (`arXiv:2411.15269`) | 精读 arXiv HTML5 全文 | `ASE` 非因果语义 Prompt 嵌入 `C+P` 以单次扫取代 4 路（省参 `43%` / 省算 `50%` 反涨 `0.34 dB`） |
| **P114** | **Ultra** | `2D §2.4` | arXiv 2026 预印本 (`arXiv:2608.16589`) | 精读 arXiv HTML5 全文 | `CTDN` 方向协商 + `CMIL` 因果去偏打破恢复-分割幻觉环（`HRDA ACDC 73.0`, `Dark Zurich 59.3`） |
| **P115** | **SSP** | `2D §2.5` | **顶会已录用**: *ECCV 2022* (`arXiv:2207.11549`) | 精读 arXiv HTML5 全文 | 查询自支持原型 `SSM` + 自适应背景负原型 `ASBP` + `SSL` 损失（PASCAL-$5^i$ `64.8->68.2`） |
| **P116** | **VRP-SAM** | `2D §2.5` | **顶会已录用**: *CVPR 2024* (`arXiv:2402.17726`) | 精读 arXiv HTML5 全文 | 冻结重型 SAM + `1.6M` 轻量视觉参考编码器转出 `~50` 视觉 prompt tokens（`COCO-20^i 53.9`） |
| **P117** | **GF-SAM** | `2D §2.5` | **顶会已录用**: *NeurIPS 2024 Spotlight* (`arXiv:2410.06964`) | 精读 arXiv HTML5 全文 | **重要反证**：裸单点相似掉 `-0.4`，加 `PNA` 正负点+图聚+距离一致反涨 `+1.6`（无距离跌 `-8.0`），救 `B31` |
| **P118** | **CAT-Seg** | `2D §2.5` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.00394` (`arXiv:2303.11797`) | 精读 arXiv HTML5 全文 | `Cost Agg`（`35.3`）胜 `Feature Agg`（`23.6` ADE-150），证明聚合低维类代价体比特征直接融合防过拟合 |
| **P119** | **ProxyCLIP** | `2D §2.5` | **顶会已录用**: *ECCV 2024* (`arXiv:2408.04883`) | 精读 arXiv HTML5 全文 | 免训练借 DINO 自亲和矩阵当代理注意力平滑 CLIP Value（8 集均 mIoU `40.3->44.4`） |
| **P120** | **Depth Anything V2** | `2D §2.6` | **正式出版已获 DOI**: *NeurIPS 2024*, `10.52202/079017-0688` (`arXiv:2406.09414`) | 精读 arXiv HTML5 全文 | 合成高精度教师 + 62M 真图伪标签碾压真感含噪标（`DA-2K 89.7 > 80.2`），缺物理绝对尺度 |
| **P121** | **Depth Pro** | `2D §2.6` | **顶会已录用**: *ICLR 2025* (`arXiv:2410.02073`) | 精读 arXiv HTML5 全文 | 深度空间导数边缘损失（`Sintel F1 0.409` / `DIS R 0.077`, `341ms`），助 2D 边缘跳变校验（`nuScenes 49.1` 非 LiDAR） |
| **P122** | **SAM 2** | `2D §2.8` | **顶会已录用**: *ICLR 2025* (`arXiv:2408.00714`) | 精读 arXiv HTML5 全文 | 流式视频掩码+遮挡判断头 `Occlusion Score` 护航 FIFO 记忆库（`17` 集零样本 `79.3`, `130.1 FPS`） |
| **P123** | **SAMURAI** | `2D §2.8` | arXiv 2024 预印本 (`arXiv:2411.11922`) | 精读 arXiv HTML5 全文 | 免重训加卡尔曼运动轨迹与亲和评分（$\alpha=0.2$）优选进记忆库，解决 SAM2 拥挤误累积（`LaSOT AUC 74.23`） |
| **P124** | **DToP** | `2D §2.9` | **正式出版已获 DOI**: *ICCV 2023*, `10.1109/iccv51070.2023.00078` (`arXiv:2308.01045`) | 精读 arXiv HTML5 全文 | 辅助分割置信早退减 `20–35%` FLOPs；**Warning**：`@Direct -1.8 mIoU` (`47.9`)，`@Finetune` 才回 `49.8%` |
| **P125** | **Swin3D** | `3D §3.1` | **正式出版已获 DOI**: *Computational Visual Media (CVM) 2025*, `10.26599/cvm.2025.9450383` (**非 TPAMI**) | 精读 arXiv HTML5 全文 | `cRSE` 多信号差位置编码 + Structured3D 预训（`S3DIS 6-fold 78.2`，`Swin3D-L 60.75M / 554.6ms` 仅测室内） |
| **P126** | **KPConvX** | `3D §3.1` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.00528` (`arXiv:2405.13194`) | 精读 arXiv HTML5 全文 | 深度核点卷积 `KPConvD` + 核自注意（`S3DIS Area5 73.5`, `ScanNetv2 val 76.3 / 13.5M`, `+3.9 vs KPConv`） |
| **P127** | **PTv2** | `3D §3.1` | **顶会已录用**: *NeurIPS 2022* (`arXiv:2210.05666`) | 精读 arXiv HTML5 全文 | `GVA` 分组矢量注意 + Partition-based Grid Pooling（`ScanNet val 75.4`, `test 75.2`），PTv3 池化源头 |
| **P128** | **SPVCNN** | `3D §3.1` | **顶会已录用**: *ECCV 2020* (`arXiv:2007.16100`) | 精读 arXiv HTML5 全文 | 体素流+无邻域高分连续点流并发保小目标，SemanticKITTI `66.4 mIoU / 259ms`（`2.7×` 快于 MinkowskiNet） |
| **P129** | **OneFormer3D** | `3D §3.1` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.01979` (`arXiv:2311.14405`) | 精读 arXiv HTML5 全文 | 统一可学习实例+语义 Query 共训解耦（**Tab 7 证合训防重解码过拟合，助语义净涨 `+3.4 mIoU`**） |
| **P130** | **CBL** | `3D §3.2` | **顶会已录用**: *CVPR 2022* (`arXiv:2203.05272`) | 精读 arXiv HTML5 全文 | 跨类边界 InfoNCE + 子场景多尺度均值分布标签 `Eq. 5–7`（`S3DIS 6-fold 69.7->73.1`，零推理开销） |
| **P131** | **TLSFNet** | `3D §3.2` | arXiv 2025 预印本 (`arXiv:2504.02454`) | 精读 arXiv HTML5 全文 | 泰勒级数拆低频+高次差分 `HiConv` + `APP` 自适推拉对齐（室内 `1m×1m` 少样本评估 `+2.85%`） |
| **P132** | **SphereFormer** | `3D §3.3` | **顶会已录用**: *CVPR 2023* (`arXiv:2303.12766`) | 精读 arXiv HTML5 全文 | 球极坐标径向窗口 + 指数分裂位置编码，WOD 远点 **`+9.3%`** / 消融远点 **`+13.39%`**, nuScenes test `81.9` |
| **P133** | **APES** | `3D §3.4` | **正式出版已获 DOI**: *CVPR 2023 Highlight*, `10.1109/cvpr52729.2023.00516` (`arXiv:2302.14673`) | 精读 arXiv HTML5 全文 | 注意力方差采样轮廓边缘点（`ShapeNet Ins. 85.8`）；**Sec 6 坦言过度选边破坏最近邻插值上采样** |
| **P134** | **SAMBLE** | `3D §3.4` | **正式出版已获 DOI**: *CVPR 2025*, `10.1109/cvpr52734.2025.00133` (`arXiv:2504.19581`) | 精读 arXiv HTML5 全文 | $k$-NN 频次非对称区分“边缘/近边/内部”，动态分箱采样权衡（`ModelNet 94.2`, `ShapeNet Ins. 86.7`） |
| **P135** | **D-FINE** | `跨域 §2D 检测` | **顶会已录用**: *ICLR 2025* (`arXiv:2410.13842`) | 精读 arXiv HTML5 全文 | `FDR` 概率残差迭代 + `GO-LSD` 终层回哺 + `TargetGate Eq. 7`（`COCO 54.0% AP @ 124 FPS`；Tab 5 `Logit Mimic` 跌 `-0.4`） |
| **P136** | **LiDiff** | `3D §3.6` | **正式出版已获 DOI**: *CVPR 2024*, `10.1109/cvpr52733.2024.01399` (`arXiv:2403.13470`) | 精读 arXiv HTML5 全文 | 局部偏移扩散实现大场景 LiDAR 补全（`SemKITTI CD 0.375`），多步推理极慢不宜在线前置生成假点 |
| **P137** | **AdaPoinTr** | `3D §3.6` | **正式出版已获 DOI**: *IEEE TPAMI 2023*, `10.1109/tpami.2023.3309253` (`arXiv:2301.04545`) | 精读 arXiv HTML5 全文 | 几何自适应局部缺失 `Adaptive Queries` 补全（`ShapeNet-55 CD 0.81`, `KITTI MMD 0.392`），启发隐特征 Query 而非坐标造假 |
| **P138** | **Robo3D** | `3D §3.6` | **正式出版已获 DOI**: *ICCV 2023*, `10.1109/ICCV51070.2023.01830` (`arXiv:2303.17597`) | 精读 arXiv HTML5 全文 | 8 类 3 级损坏基准（`SemKITTI-C`: `SPV 34` `mCE 98.1` < `MinkU 100.0` < `PolarNet 118.6` < `SqueezeSeg 164.9`），证实稀疏体素+点稳健度 |
| **P139** | **PointDR** | `3D §3.6` | **正式出版已获 DOI**: *CVPR 2023*, `10.1109/CVPR52729.2023.00905` (`arXiv:2304.00690`) | 精读 arXiv HTML5 全文 | 发布实测恶劣天气 **`SemanticSTF`** 与几何随机域泛化 `PointDR`（`SemKITTI->STF 24.4->28.6` vs Oracle `54.7`） |
| **P140** | **TripleMixer** | `3D §3.6` | **正式出版已获 DOI**: *IEEE TIP 2025*, `10.1109/tip.2025.3629047` (`arXiv:2408.13802`) | 精读 arXiv HTML5 全文 | 空间-通道-频域三混合高速脱雪噪（`WADS mIoU 90.73 / F1 95.13`, `Weather-NuScenes Avg 96.87`）远超旧滤波 |
| **P141** | **CDSegNet** | `3D §3.6` | **正式出版已获 DOI**: *CVPR 2025*, `10.1109/cvpr52734.2025.02545` (`arXiv:2411.16308`) | 精读 arXiv HTML5 全文 | 条件-噪声反转框架 `CNF` 配 `GLS` 训练扰动正则且**单步推理**（**nuScenes `81.2`**, `Tab 4` `PTv3+CNF` 大幅防噪防稀，`101.4M`） |
| **P142** | **DeFlow** | `3D §3.8` | **顶会已录用**: *ICRA 2024* (`arXiv:2401.16122`) | 精读 arXiv HTML5 全文 | 4 步 `GRU` 渐进融入隐流状态（**`Tab III`: 硬扩拼反恶化，`GRU` 降 EPE `0.0852->0.0564`**, `20.49 FPS`） |
| **P143** | **SeFlow** | `3D §3.8` | **顶会已录用**: *ECCV 2024* (`arXiv:2407.01702`) | 精读 arXiv HTML5 全文 | 免标 `Ray-Casting` 动静分离聚簇自监督场景流（`42–48ms` 提速 NSFP `700×`, Waymo `0.0598`），极远稀疏点仍漏检 |
| **P144** | **Flow4D** | `3D §3.8` | **正式出版已获 DOI**: *IEEE RA-L 2025*, `10.1109/lra.2025.3542327` (`arXiv:2407.07995`) | 精读 arXiv HTML5 全文 | 4D 时空分解块 `STDB`（比真 4D 降 `61.4%` GFLOPs，AV2 `Dyn IoU 0.5227->0.6909`），**迁移时严禁保留 `t+1` 未来帧** |
| **P145** | **VoxelNeXt** | `3D §3.9` | **正式出版已获 DOI**: *CVPR 2023* (`arXiv:2303.11301`) | 精读 arXiv HTML5 全文 | 全稀疏无稠密头表面直接预测（头算力 `123.7G->5.1G`）；**Sec 5 警示理论 FLOPs 减 5× 高于 GPU 实测延时降幅** |
| **P146** | **HEDNet** | `3D §3.9` | **顶会已录用**: *NeurIPS 2023* (`arXiv:2310.20234`) | 精读 arXiv HTML5 全文 | 多尺度嵌套稀疏编解码 `SED` 跨越 `SubMConv3d` 断开点（nuScenes `72.0 NDS`）；`DED` 聚心检测不宜直接入逐点分割 |
| **P147** | **3PNet** | `3D §3.9` | arXiv 2025 预印本（自注 CVIU, `arXiv:2509.10841`） | 精读 arXiv HTML5 全文 | 异构多平面 2D 投影 + **`Geometry-Aware Instance CutMix`** 在极小数据 SemKITTI 单序列达 `27.8`（超 Cylinder3D `23.7`） |
| **P148** | **GeoTransformer** | `3D §3.7` | **正式出版已获 DOI**: *IEEE TPAMI 2023*, `10.1109/tpami.2023.3259038` (`arXiv:2308.03768`) | 精读 arXiv HTML5 全文 | 旋转平移不变的成对欧氏距离+角度正弦超点位置编码 `Eq. 4–5`（KITTI `6.5cm / 0.24° / RR 99.5%`, 免 RANSAC） |
| **P149** | **BUFFER-X** | `3D §3.7` | **顶会已录用**: *ICCV 2025 Highlight* (`arXiv:2503.07940`) | 精读 arXiv HTML5 全文 | 密度自适应 `Geometric Bootstrapping` 自动推算体素和半径 `v,r`（跨 10 集零样本均值 `95.58%`），低重叠基数上限局限 |
| **P150** | **MM2D3D** | `跨域 3D-2D` | arXiv 2026 预印本（自注 *ISPRS JPRS*, `arXiv:2602.18869`） | 精读 arXiv HTML5 全文 | 2D 透视图交叉滤波+双伪监督（`74.72->79.68%`）；**Tab 2 证原 RGB 直滤崩至 `67.92%`，须用 `Cam-Low`**，极稀锥桶仍断裂 |
| **P151** | **FTransUNet** | `跨域 遥感` | **正式出版已获 DOI**: *IEEE TGRS 2024*, `10.1109/tgrs.2024.3373033` (**CCF B / 非 CCF A**) | **仅读公开摘要/DOI与仓库 (`sstary/SSRS`)** | 遥感多模态分阶段浅深非对称交融架构灵感（付费正刊未得，不杜撰数值；正射对齐前提不适用于透视盲区） |

---

## 二、 期刊与顶会覆盖度统计矩阵（Search & Coverage Progress Matrix，更新至 151 篇）

| 目标期刊 / 顶会 / 开源平台 | 关注检索主题领域 | 初步筛选数 | 纳入核心列表 | **已精读全文 (`arXiv / CVF PDF`)** | **仅摘要 / DOI / OpenReview 核实** | 尚未阅读全文 / 后续待补清单 |
|---|---|---|---|---|---|---|
| **CVPR (2022–2026)** | `P01–P98` 既有 21 篇 + 新增 `Probe3D, AM-RADIO, ViT-CoMer, MambaVision, OverLoCK, FADC, MambaIRv2, VRP-SAM, CAT-Seg, KPConvX, OneFormer3D, CBL, SphereFormer, APES, SAMBLE, LiDiff, PointDR, CDSegNet, VoxelNeXt` (19 篇) | 55+ | **40** | **40** (`34` HTML5 + `6` PDF) | **0** | 无缺口（CVPR 40 篇全部精读） |
| **ICCV / ECCV (2020–2026)** | 既有 12 篇 + 新增 `VSSD, Histoformer, EDTR, SSP, ProxyCLIP, DToP, SPVCNN, Robo3D, SeFlow, BUFFER-X` (10 篇) | 35+ | **22** | **22** | **0** | 无缺口（全部精读完毕） |
| **NeurIPS / ICLR / ICML (2022–2026)** | 既有 11 篇 + 新增 `ViT Registers, GF-SAM, Depth Anything V2, Depth Pro, SAM 2, D-FINE, PTv2, HEDNet` (8 篇) | 32+ | **19** | **18** | **1** (`P60 Sequential IB/SMSN`) | OpenReview PDF 网关拦截（返回 134B 非 PDF），待可用镜源下载全文核对消融 |
| **3DV / CoRL / AAAI / ICRA / IROS / ACM MM / MICCAI (2024–2026)** | 既有 11 篇 + 新增 `SegDINO v2` (`MICCAI'26`), `DeFlow` (`ICRA'24`) | 24+ | **13** | **13** | **0** | 无缺口 |
| **IEEE 期刊 (TPAMI / TIP / RA-L / TGRS / JSTARS / Access)** | 既有 7 篇 + 新增 `AdaPoinTr` (`TPAMI`), `GeoTransformer` (`TPAMI`), `TripleMixer` (`TIP`), `Flow4D` (`RA-L`), `FTransUNet` (`TGRS`) | 25+ | **12** | **9** (`Rein++`, `FRNet`, `4D-CS`, `LADY`, `MURTreeFormer`, `AdaPoinTr`, `GeoTransformer`, `TripleMixer`, `Flow4D`) | **3** (`UniMamba`, `DynaFusion`, **`FTransUNet TGRS`**) | 待 IEEE Xplore 订阅库下载 `UniMamba`/`DynaFusion`/`FTransUNet` 付费正刊 PDF |
| **CVM / CAAI AIR / InfoFusion / MedIA / ESWA / ISPRS JPRS (2024–2026)** | 既有 4 篇 + 新增 `Swin3D` (`CVM 2025`), `BiRefNet` (`CAAI AIR 2024`) | 14+ | **6** | **4** (`Deep Evidential`, `AdaMM`, `Swin3D`, `BiRefNet`) | **2** (`IncomSeg`, `PatchFusion ISPRS`) | 待校内订阅库下载两篇付费正刊全文与表格 |
| **技术报告 / 研讨会 / arXiv 2024–2026 前沿预印本** | 既有 32 篇 + 新增 `SegDINO (v1)`, `SSR`, `Ultra`, `SAMURAI`, `TLSFNet`, `3PNet (自注CVIU)`, `MM2D3D (自注ISPRS)` (7 篇) | 55+ | **39** | **39**（含 `CVPRW`: `SensorFailureBench`, `DynMM`） | **0** | 持续追踪其审稿正式录用状态与代码更新 |
| **汇总 (Total Coverage)** | **覆盖 F / F1 / F2 / A / Q / M / T + 效率算力 + 2D/3D 单模态与跨领域迁移** | **240+** | **151** | **145（占 96.0%）** | **6（占 4.0%）** | 严格区分实测硬件、未披露项标记、与 6 篇非全文受限文献 |

---

## 三、 多阶段纠偏与核验修正台账（Corrections Log）

| 序号 | 问题位置 / 编号 | 原先问题 / 隐含误判 / 状态更新 | 本次核实事实与纠正措施 |
|---|---|---|---|
| **C1** | 原 [README.md](./README.md) & [01_fusion_accuracy_F.md](./01_fusion_accuracy_F.md) | 笼统把 DITR `-3.6 pp` 末级融合掉点当作全局通则；忽略室外不可见扩散失效本质 | 精读 **DITR Table 5 & 8** 修正：`ScanNet200` 确实为 `-3.6 pp` (`41.2→37.6`)，但 **`nuScenes` 仅 `-0.6 pp` (`83.1→82.5`)**；SemanticKITTI 不可见区增益仅 `+0.2 pp` (ScanNet200 `+5.2 pp`) |
| **C2** | 原 [README.md](./README.md) & [04_correspondence_A.md](./04_correspondence_A.md) | 断言 `proposal_model.py` `anchors=[[0,0],[-1,0],[1,0],[0,-2],[0,2.]]` 为“方向错位 Bug” | 源码逐行对照 `grid_values` 与 `depth_buffer` (`xy[:,0]=width, xy[:,1]=height`) 及 `tanh` 与 `valid[:,3:]`：并非坐标轴 Bug，修正为**“强垂直先验 `[0,±2]` vs 宽水平外推 `[±2,0]` 的待消融结构假说”** |
| **C3** | 原 [06_missing_modality_M.md](./06_missing_modality_M.md) L33 | 在未读取 `IncomSeg` 全文时写出未经核实的既有基线 `+0.9% mIoU` 提升幅度断言 | **彻底删除未经全文验证的数字与单模态基线断言**，降级标明为 `仅读公开摘要与 DOI 核实` |
| **C4** | 原 [02_image_branch.md](./02_image_branch.md) | 仅罗列 `LoftUp/JAFAR/AnyUp` 名称，未揭示与冻结探针流形冲突 | 精读 **AnyUp Tab 11** 与 **UPLiFT Fig. 10–11** 披露：`LoftUp` 因 SAM 蒸馏大幅漂移原分布致冻结探针跌至 **`3.82`**，而 `AnyUp (37.91)` 与 `UPLiFT (O(nT), 65.38)` 兼顾流形保真与多相机线性加速 |
| **C5** | 原 [03_point_branch.md](./03_point_branch.md) | 未严格标定 `PTv3 / Sonata / Concerto / Utonia / LitePT` 检查点兼容性 | 逐一核查源码配置，明晰**全系主干间权重完全不兼容**（`BN1d` vs `LN`、通道与 `PointROPE` 差异），隔离可控换骨对比与平滑增量路径 (`PoinTTT LaCT`) |
| **C6** | 原 [05_quality_complementarity_Q.md](./05_quality_complementarity_Q.md) | 未拆穿 `Deep Evidential Fusion` 静态折扣盲区 | 精读 **Eq. 7–12** 指出原论文 $\beta_k^t$ 是固定标量而非退化条件函数 $\beta_k^t(x)$，促生“用 **UP-Fuse** $U(u,v)$ 动态驱动证据折扣”这一自主核心突破 |
| **C7** | 全目录 Stage 1 文件 | 大量文档内残留本机盘符绝对路径 `file-URI`（跨机失效） | **100% 重写并替换为干净仓库相对路径**（`./...`、`../../...`、`../../../pointcloud_lab/...`） |
| **C8** | 四阶段动态元数据核对 | 原 `P14 DITR` / `P22 CloudMamba` 标为预印本；原 [02_论文检索范围与遍历记录](../sensor_heterogeneity_202611/02_论文检索范围与遍历记录.md) `IPFP` 仅限早期摘要 | 复核 `export.arxiv.org` 最新元数据更新 **`P14 DITR` 为 `3DV 2026` 录用**、**`P22 CloudMamba` 为 `AAAI 2026` 录用**；确认 **`P78 IPFP` 录用于 `CVPR 2026`** 并补实“深度反投非对齐图特征入 3D + 测时纯 3D 推理”机制（保留具体数值待读 PDF 标注） |
| **C9** | 四阶段 arXiv 编号误匹配拦截 | 检索候选曾触及误配 arXiv 编号 `2502.12009`（实为社交媒体新闻领域论文）及 `LION / LRS4Fusion / Voxel Mamba` 尚无官方会注 | 抓取正文核验时第一时间**彻底剔除误编号 `2502.12009`**，严禁混入正文；且严格按 arXiv API 元数据将未挂会议注释之 `P63/P64/P75` 降标为 `arXiv 预印本` |
| **C10** | 五阶段 CVPR PDF 补读与官方源码深入审计 | 原 11 篇受限非全文文献中含 6 篇 CVPR 2025/2026 缺实测硬件/消融；`B26–B31` 核心算法缺官方代码级张量形状与 Bug 风险核验 | 补齐 **`P65 CamPoint`, `P69 DAR-TR-PEFT`, `P78 IPFP`, `P94 GeoID`, `P97 SAG-GNN`, `P98 MORE-STEM`** 6 篇 CVPR OpenAccess 完整 PDF 全文精读（全文占比 **`87->93` 篇 (`94.9%`)**，仅剩 **`5` 篇 (`5.1%`)**：`P31, P60 [OpenReview 134B 非 PDF 拦截], P61, P95, P96`）；同步精读 **`EZ-SP, BFANet, IGLOSS, NTN, SEPatch3D, ALGM, SpaceCache, DynMM, DiveUp`** 官方开源代码，揭示 `ALGM` `sqrt(1296)=36` 隐式错折、`BFANet_SegHeader K=1` Softmax 退化、`SpaceCache float64+TF32 / bs=1`、`NTN get_ringID` 顺序敏感等实装工程陷阱（详见 [16](./16_efficient_fusion_and_resource_optimization.md) §4.5 与 [17](./17_deep_mechanisms_propagation_and_open_problems.md) §3.4） |
| **C11** | 六阶段：DITR/PTv3 上游源码核查与新增文献 (`P99–P151`) API 核实 | 原假定上游 DITR 运行无寄存器版 `DINOv2` 触发 `434` 高范数伪影；`PTv3 SerializedPooling` 对视觉特征具体聚合副作用未拆明；部分二手引用 arXiv ID 与刊物易误判（`Swin3D` 易误认 TPAMI） | ① **源码直接核查 `ditr_f66d1da`**：确认 `dinov2.py` 实际调用 **`vit_*_patch14_reg4_dinov2` (`reg4`)**，吻合 `EXP-D0` `max_patch_norm ~25.7–26.5`；揭示 **`point_transformer_v3m1_image.py` L136–139 `SerializedPooling(image_feat, reduce="max")` 会将零填盲区混合体素中之负值通道截断归零**、`utils.py` 无 `depth` 遮挡调用且 `.int()` 地板截断查表；② **arXiv API + Crossref 验真**：拦截 `3` 条错误 arXiv 号（`Probe3D` 为 `2404.08636` 非 `2306.00987`；`GF-SAM` 为 `2410.06964` 非 `2410.07817`；`CDSegNet` 为 `2411.16308` 非 `2504.02454`）；确认 **`P125 Swin3D` 为 *CVM 2025* (`10.26599/cvm.2025.9450383`) 非 TPAMI**、**`P151 FTransUNet` 为 *IEEE TGRS* (CCF B 非 CCF A，仅核摘要/DOI)**（详见 [19](./19_unimodal_vision_and_pointcloud_research.md) 与 [20](./20_cross_domain_transfer_and_new_research_problems.md)） |
