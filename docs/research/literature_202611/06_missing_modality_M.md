# 研究主线 M：图像模态缺失、随机局部失效与退化下的鲁棒语义分割（第二阶段深化版）

> **严谨审计与第一阶段纠偏声明**：
> 在第一阶段原文档（原第 33 行）中，针对 `IncomSeg` (*Expert Systems with Applications* 2026, DOI `10.1016/j.eswa.2026.132891`) 曾出现了未经全文核对的既有单模态基线横向对比幅度数字断言。**经第二阶段核实，该期刊全文尚属付费访问未完全打开，不能核验该数值与具体对比基线，因此本版予以彻底删除，仅保留 DOI 与可核实摘要事实。**
> 与之相对，本轮完成了对 [SensorFailureBench (*CVPRW 2025 Oral*)](https://arxiv.org/abs/2503.18445)、[MetaBEV (*ICCV 2023*)](https://doi.org/10.1109/iccv51070.2023.00801)、[SimMLM (*ICCV 2025*)](https://doi.org/10.1109/iccv51701.2025.02231)、[AdaMM (*MedIA 2026*)](https://doi.org/10.1016/j.media.2026.104108)、[UniMRSeg (*NeurIPS 2025*)](https://doi.org/10.52202/085713-5634)、[SemBridge (*AAAI 2026*)](https://arxiv.org/abs/2511.08901)、[MST-KDNet (*MICCAI 2025*)](https://doi.org/10.1007/978-3-032-04984-1_10) 与 [MMA-LTS (*MICCAI 2026*)](https://arxiv.org/abs/2610.11419) **8 篇高价值论文的 arXiv HTML5 全文精读（含完整公式、表格与训练剖析）**。

---

## 一、 为什么“缺失相机”在多模态语义分割中如此棘手？

如果只按朴素工程理解，“缺失相机不就是把 `img_feat` 置零或走纯点云支路吗？”。精读跨领域顶会全文后揭示出三个反直觉却致命的科研现实：

1. **真实自动驾驶多视相机失效并非全有/全无（`EMM`），更常见是局部断流、泥污遮挡与渐进噪化（`RMM` + `NM`）**：
   - **SensorFailureBench (*CVPR 2025 Workshop Oral*, `2503.18445`) Table 3–11** 指出，几乎所有既有缺失鲁棒工作仅测整模态全缺（**EMM**），而完全忽视了更具实战杀伤力的**随机部分缺失（RMM**, proportion $r=0.25/0.50/0.75$）与**物理噪化（NM**）。在 6 相机环视系统中，前左镜头沾水黑屏但其余 5 镜头正常正是典型部分随机失效（RMM）；若仍粗暴触发全局切换或无门控全置零，模型会直接陷入性能断崖。
   - **Table 3 & 11 架构范式崩塌对比**：以主模态为中心的非对称架构（如 Type ① `CMNeXt`）一旦缺失或严厉污染 RGB，在 DE/DL/DEL 下即骤降 **`-15.5%`**、高噪 NM 下暴跌至 **`2.31` mIoU**；双向强全连接融合（`GeminiFusion`）反而通过过密交互放大噪声扩散（高噪 3.30）；唯有自适应主 contributor 筛选（Type ③ `MAGIC++`）在极端 EMM/NM 最稳。

2. **全模态联合训练诱发的“反向退化诅咒（Counterintuitive Degradation）”与校准崩溃**：
   - **MetaBEV (*ICCV 2023*)** 实证：未经过模态切换正则训练的融合霸主 `BEVFusion` 在传感器丢失时准确率**灾难性跌至 `4.1%`**（接近瞎猜）。
   - **SimMLM (*ICCV 2025*, Eq. 3–4 & Table 2)** 用 **Counterintuitive Rate (CR)** 量化了更隐晦的问题：普通多模态融合在面对部分组合缺失或单模态弱质时，平均有 **`14.60%`** 的样本表现出“**接入多余模态之后效果反而比少模态子集更差**”（即 $o^+$ 劣于 $o^-$）！
   - **MMA-LTS (*MICCAI 2026*, Fig. 1 & Table 1)** 更揭示了安全自动驾驶不可回避的隐患：缺失鲁棒网络即使勉强保住了平均分，在部分关键辅助模态缺失下的边界置信度极度虚高（`DC-Seg` BraTS20 未校准 ECE 高达 **`20.07%–27.12%`**, TC 类缺失 FLAIR/T1ce 时高达 **`43.39%`**），这意味着车端规划器无法知道当前融合结果已不可信！

3. **共享权重与单阶段耦合训练引起的表示塌缩（Shared-Decoder Bias & Training Collapse）**：
   - **AdaMM (*MedIA 2026*, Sec. 3)** 明确揭示并实证：绝不能让缺失输入学生网络与全模态教师网络**共享解码器权重（must use Unshared Decoders）**！否则解码器会被全模态高频纹理统计牵引，遇到单模态缺失隐表示时直接误激活大量通道。
   - **UniMRSeg (*NeurIPS 2025*, Sec. 4.4)** 在消融中也警告：跨模态对齐与缺失适应**绝对不能使用单阶段耦合端到端训练**——不分离的 1-stage 共同优化难以收敛，必须采用分阶段渐进（3-stage Decoupled Training）。

---

## 二、 技术发展脉络演化（2021–2026）

| 代际划分 | 核心代表思想与经典方法 | 技术机制特点 | 解决与未解核心问题 |
|---|---|---|---|
| **第一代：固定零填充与模态随机丢弃 (ModDrop)** | ModDrop / Switchable Input Zeroing | 训练时以均匀或随机伯努利概率直接将视觉张量置零 | **未解**：仅靠裸置零会迫使共享后续卷积/注意力去适应巨大特征分布范数骤变，带来平时精度掉点（MetaBEV 前两代通病）且对局部损坏无力 |
| **第二代：多路共享特征蒸馏与隐空间映射重构 (2022–2025)** | **AdaMM** / **MST-KDNet** / `SMUNet` | 将全模态教师特征分布（如 Gram 矩阵 `M1, M2, M3`, 注意力极值 EVD, Z-score 标准化 KL 散度 `Eq. 6–8`）直接向缺省模态分支迁移 + **独立解码器防偏差** | 大幅缩窄缺失端与完整端间隙（`MST-KDNet` BraTS24 显著压低 HD95 边界距离至 `6.6mm`）；但若单靠静态教师蒸馏仍受限于教师对缺失子集的假设差异 |
| **第三代：架构原生抗失配——可学习元查询与切换训练 (2023–2025)** | **MetaBEV** / **UniMRSeg** / **SemBridge** | `MetaBEV` 构建先验 `Meta-BEV` Query + 1/3 L + 1/3 C + 1/3 Both 切换训练（20 epoch）；`UniMRSeg` 引入反向注意适配器与 3 阶段分步；`SemBridge` 用 Wasserstein 最优传输（OT）规划强行对齐缺失态与全态潜空间流形 | **MetaBEV Tab 6** 在缺失相机（`58.3`）/ 激光（`63.4`）同时维持 Full（`69.2`）超高表现；但 `UniMRSeg`/`SemBridge` 原域以密医疗影像或 2D 多图为主，尚未适配稀疏 3D 点云多视角投影盲区 |
| **第四代：单调性保障损失、信息瓶颈序列与事后组合自适应校准 (2025–2026)** | **SimMLM** / **SensorFailureBench** / **MMA-LTS** / **Sequential IB (SMSN)** | `SimMLM` 用 `L_MoFe` ($\max(0, \ell^+-\ell^-)$) 从数学上约束模态单调不劣化；`Sequential IB` 验证序贯信息瓶颈较并行融合保留更高共享互信息上界；`MMA-LTS` 首次将**基于缺失组合 Learn-able Token + Mahalanobis 困难度 VDS 的后置局部温度场校准**应用于密分割 | 直接攻克真实部署三大终极诉求：**不倒退（CR↓）、防局部部分失真（RMM↑）、真置信可告警（ECE↓）** |

---

## 三、 本主线重点文献与机制横评对比表

| 论文 / 方法 | 发表状态 & 标识符 | 阅读深度 | 核心算法机制 / 公式 | 核心实验结果（引自论文） | 对本项目“无相机 / 局部相机缺失”的可迁移性 |
|---|---|---|---|---|---|
| **SensorFailureBench** | *CVPR 2025 Workshop Oral* (`2503.18445`) | **精读 arXiv 全文 HTML5 + 公式/表格** | 正式定义 EMM / RMM ($r\in\{0.25,0.5,0.75\}$) / NM，建立 $mIoU_{EMM}^{Avg}, mIoU_{EMM}^E(p), mIoU_{RMM}^{Avg}, mIoU_{RMM}^E(p)$ 数学度量体系 (Eq. 1–5) | DELIVER 全方位横评证实：对称并行交互（GeminiFusion）在强噪 NM 仅得 `3.30–5.52`；自适应门控选择 (`MAGIC++`) 在 EMM 与强 RMM 均领跑 | **建立本项目标准测试规范**：立即把仓库单纯的 `full vs no_camera` 两档扩充为 `Full / 1-to-5 Cam Drop (RMM) / Noisy Cam (NM) / Zero Cam (EMM)` 完整曲线 |
| **MetaBEV** | *ICCV 2023* (`10.1109/iccv51070.2023.00801`) | **精读 arXiv 全文 HTML5 + 表格** | **Meta-BEV 元表征查询** + M2oE 调制跨注意 + **Switched Modality Training** (`1/3 LiDAR-only, 1/3 Cam-only, 1/3 Both`) | nuScenes BEV 分割：Full `69.2`, 丢 LiDAR `63.4`, **丢相机 `58.3`（而 BEVFusion 跌穿至 `4.1%`）**, Tab 6 验证不加切换训练会跌掉 >60% | **极其简便高效的基石协议**：直接在 DITR / ProposalFusion 上对比“默认 Joint Train vs `1/3 L + 1/3 C + 1/3 Both` 切换微调 + 盲区隐查询补全” |
| **SimMLM** | *ICCV 2025* (`10.1109/iccv51701.2025.02231`) | **精读 arXiv 全文 HTML5 + 公式/表格** | **DMoME**（动态模态专家混合物） + **MoFe 边际单调惩罚**：$\mathcal{L}_{\text{MoFe}} = \max(0, \ell(o^+, y) - \ell(o^-, y))$ (Eq. 3–4) | 将多模态反直觉退化率 **Counterintuitive Rate (`CR`) 从 `14.60%` 锐减至 `7.20%`**，同时降 Calibration ECE/SCE 且只需 MoMKE **`1/4` FLOPs** | **直接治病利器！** 本项目一直困扰“加相机后某些类别/帧反而不如纯点云”；直接引入 $\mathcal{L}_{\text{MoFe}} = \max(0, \mathcal{L}(P+I) - \mathcal{L}(P_{\text{only}}))$ 惩罚相机拖累点云现象 |
| **AdaMM** | *Medical Image Analysis 2026*, `10.1016/j.media.2026.104108` | **精读 arXiv/ScienceDirect 全文 + 公式** | Bottleneck Gram 风格迁移蒸馏 + 15 子集 Adapter 池 + GARM/LGRM + **明确非共享解码器（Unshared Decoders）** | 多种缺失组合下分割边界稳定性全面领先；消融验证共享解码器严重受损 | **明确工程红线**：如果未来从全模态蒸馏纯点云/弱模态分支，二者解码头必须解耦或携带独立缺失投影适配器，不可硬塞同一权重点云头 |
| **UniMRSeg** | *NeurIPS 2025* (`10.52202/085713-5634`) | **精读 arXiv 全文 HTML5 + 公式** | 冻结编码主体 + 反向注意适配器 (`1 - mutual_attn`) 提取补充信号；**Sec. 4.4 揭示必须三阶段分步训练** | 多缺失子集统一参数集下稳步提升且稳定收敛（单阶段直接崩） | 给后续结合多缺失适配器组设定了不可踩雷的三阶段训练时间表（Stage1 单/全基准 $\rightarrow$ Stage2 适配器解耦对齐 $\rightarrow$ Stage3 联合平衡微调） |
| **MST-KDNet** | *MICCAI 2025*, `10.1007/978-3-032-04984-1_10` (`2507.22626`) | **精读 arXiv 全文 HTML5 + 公式/表格** | **EVD 多尺度注意极值蒸馏** (`max/min/mean`, Eq. 2–4) + **Z-score 归一化逻辑 KL (`SLKD`, Eq. 6–8)** 摆脱死板全局温度 + **GSME 全局 Gram 矩阵风格对抗** (Eq. 9–11) | BraTS24 平均 Dice 提升显著（Tab 4：去 `GSME` ET 掉 `-6.4`, 去 `MS-TKD` ET 掉 `-5.6`）；HD95 边界距压低至 `6.6mm` | 将 `DINOv2+PTv3` 多模态注意力层中的跨尺度空间拓扑与 Gram 相关结构用 SLKD 软蒸馏至无相机 `PTv3` 特征层（注意结合 **PoinTTT** 或独立蒸馏旁路以避免劣化 PTv3 原空间） |
| **MMA-LTS** | *MICCAI 2026*, `arXiv:2610.11419` | **精读 arXiv 全文 HTML5 + 公式/表格** | **纯事后无重训校准**：Mahalanobis 困难度场 `VDS=RMD`（Eq. 1–2）× 模态可获性学得 Token 的 FiLM 仿射生成体素级局部温度 $T_n$（Eq. 3–4） | **零重训且绝对保持 mIoU/DSC 不变**，将 BraTS20 ECE 从 `20.07/27.12/24.82` 降至 **`10.18/14.49/15.12`**（显著碾压 TS / LTS / MC） | **自动驾驶安全性神器**：针对不同数量相机掉线组合（6选 $k$ 相机），事后 40 epoch 极轻拟合校准场即可大幅压制虚假高置信误判，且 100% 无损原本最高精度 |
| **SemBridge** | *AAAI 2026* (`2511.08901`) | **精读 arXiv 全文 HTML5** | Wasserstein 最优传输（OT）距离诊断分布鸿沟 + SFM 课程混合 + SKA 注意力 OT 映射桥接 | 在极其剧烈的语义不对称缺失下稳定对齐特征分布 | 在极小视角重叠或极低分辨仅剩单个广角相机时，用于把单视角仅存高维表征稳定转译进 3D PTv3 隐特征场 |
| **Sequential IB (SMSN)** | *ICLR 2026 Poster* | **仅基于公开摘要与 OpenReview 摘要核实** | 证明并行多模态融合易损失跨模态共有互信息，提出序贯信息瓶颈融合模块 IBFM（先抽取共有表示再重建差异信息） | BraTS18/20 缺失基准超越并行融合框架与跨中心迁移表现 | 从信息论提供与并行 `Concat/Gating` 对照的新结构假说：**先点云主导、相机作为条件残差信息瓶颈提纯补充**（而非并行混合污染） |
| **IncomSeg** | *ESWA 2026*, `10.1016/j.eswa.2026.132891` | **仅读公开摘要与 DOI 核实（未获取付费全文）** | 双阶段蒸馏：跨模态表征增强 + 局部几何关系迁移至无图像三维激光模型（具体公式与绝对数值待查） | （已删除第一阶段未核验数字；仅记录其研究范畴与 DOI，待后续机构库获取正文） | 待获取全文后与 `MST-KDNet` / `DITR` 进行精细机制比对 |

---

## 四、 对本项目 [proposal_model.py](../../../pointcloud_lab/proposal_model.py) 与已有研究的审视

1. **现有工程对研究主线 M 验证远远不足的根本原因**：
   - 在 [eval_conditions.py](../../../pointcloud_lab/eval_conditions.py) 与现有构想中，如果缺失鲁棒性只验证“把相机全关掉（`EMM: No-Cam`）时的精度不跌”，就漏掉了两个极其现实的物理场景：
     - **非全部相机的局部缺失/退化（RMM / NM）**：如 nuScenes 6 个相机中仅 `CAM_FRONT` 或侧视角受溅泥/眩光盲化，而其余 4–5 个相机完好。如何防止坏相机把全局点云或邻接重叠区拖垮？
     - **正常全传感器条件与缺失条件的代价权衡（Full vs Missing Tradeoff）**：许多 naive 缺失鲁棒模块以降低全模态正常 mIoU 为代价换取缺相机保底（违背主线 F 与 M 协同初衷）。应当用 **SimMLM 的 Counterintuitive Rate (CR)** 与 **MMA-LTS 的 ECE** 共同把关：**“多模态绝不应比只用单模态差；即使丢模态也要知道哪里不确定”**。
2. **DITR 原生解码注入特征分布偏移问题**：
   - 当全套 `ProposalFusion` 习惯了“点云特征与采样图像语义按一定均值和方差融合并经过后续线性头分类”后，直接将缺失相机投影特征置零会导致输入规范分布跳跃（Covariate Shift）；结合 **AdaMM（独立解码残差适配）**、**MetaBEV（切换训练）** 以及 **PoinTTT（时序历史帧记忆平滑补全，见 [11_spatiotemporal_memory_T.md](./11_spatiotemporal_memory_T.md)）** 可构成三位一体防御体系。

---

## 五、 跨领域“机制迁移 9 问”深度推演

### 5.1 案例一：`SimMLM L_MoFe` 单调防退化惩罚 + `Sequential IB` 主从残差瓶颈 $\rightarrow$ 根治“加相机反而掉点”
1. **研究问题与动机**：在 nuScenes 正常或微退化情况下，部分点或部分类目出现 `LiDAR+Camera` 性能比 `LiDAR-Only` 更差（即高 Counterintuitive Rate, CR），同时传统 ModDrop 在无相机条件下也无法保住纯点云下限。
2. **核心假设**：以三维几何为主锚（主干可单独前向预测出干净分支损失 $\ell(P_{\text{only}}, y)$），相机信息应当严格作为**“受控单调增量旁路（Monotonic Residual Information）”**——在每次前向配对比较有无图像分支时，要求联合损失 $\ell(P+I, y)$ 不得高于纯点云分支损失 $\ell(P_{\text{only}}, y)$。
3. **核心机制**：
   - **训练目标引入 `SimMLM Eq. 3–4` 变体**：
     $$\mathcal{L}_{\text{MoFe-3D}} = \frac{1}{|V_{\text{vis}}|}\sum_{i \in V_{\text{vis}}} \max\Big(0,\; \ell_{\text{ce}}(o_i^{\text{fused}}, y_i) - \operatorname{sg}\big(\ell_{\text{ce}}(o_i^{\text{lidar}}, y_i)\big) + m_{\text{safe}}\Big)$$
   - 其中 $o^{\text{lidar}}$ 是通过 **零视觉输入旁路或关闭相机门控** 经**独立适配器/解耦分支（遵循 AdaMM Unshared 原则！）**输出的纯点云逻辑；仅在可见区 $V_{\text{vis}}$ 且配合梯度截断（`sg`）计算单调安全余量，强迫 `ProposalFusion` 学会：**“如果某处图像对点云造成负增益，立刻学会彻底关断相机旁路而非硬融合拖累！”**
4. **成立条件与失效边界**：要求纯点云参考分支具备合理的单模态基准精度（如果共用一个强依赖相机参数的融合解码头直接置零推理，$o^{\text{lidar}}$ 本身偏弱则门槛太低）；因此结合 `MetaBEV` 的 **1/3 LiDAR-only / 1/3 Full / 1/3 Partial-Cam Drop (RMM)** 切换训练，先把纯点云参考性能维持在高水位再施加 $\mathcal{L}_{\text{MoFe-3D}}$，才能发挥最大威力！
5. **最小验证设计**：先不新增结构，在现有基线模型上对验证集统计原始 **`CR（% of points where LiDAR-only is right & Fusion is wrong）`**；随后开启 Switched Training (`MetaBEV`) + `L_MoFe-3D`，验证是否在不降全模态 mIoU 的前提下同时压低 CR、提高无相机/部分丢相机 `RMM` 下限。

### 5.2 案例二：`MMA-LTS` 事后组合感知温度场校准 $\rightarrow$ 面向多相机部分失灵的可信赖预警
1. **原始问题与动机**：Autonomous Driving 中感知系统一旦发生前向 1~2 个镜头损毁或强眩光，即使语义预测还凑合，决策系统更需要知道哪些点/像素的语义已经高度不可靠（Calibration Error）。
2. **核心机制与零重训优势**：利用每个视角的**相机可用性离散状态掩码 token $\bar{\mathbf{t}}_n$** 与 **3D 点特征马氏相对距离困难度 `VDS = M_{n,v} - M_{n,v}^{\text{agn}}`**（Eq. 1–4），在冻结主分割模型的验证集上仅用少量 epoch 拟合极轻量点级 FiLM 温度场 $T_p > 0$：
   $$p_{\text{cal}, p} = \mathrm{Softmax}(\mathbf{z}_p / T_p)$$
3. **绝对边界安全**：因为正温度标量 $T_p$ 严密保留各类别 Logit 排序（`argmax` 与原始预测 **100% 一致**），它永远不可能拉低原始 mIoU！却能按具体缺失哪一侧视角（前视 vs 侧后视），动态校正边界与盲区/失明区点的置信度输出（ECE 显著下滑），极适合作全篇研究主线 M/Q 的收官“可信评估闭环模块”。

---

## 六、 研究主线 M 扩展研究规范建议

1. **全面导入 `SensorFailureBench` 评测体系**：所有后续涉及缺失模态消融，均应同时汇报 `Clean Full`、`EMM (No-Cam)`、`RMM (1/3/5 of 6 cameras dropped)` 及 `NM (Glare/Gaussian/Rain on cameras)` 四组矩阵，以及 **`CR`（反直觉退化率）** 和 **`ECE`（期望校准误差）**。
2. **明确分离两套独立防线**：
   - *单帧内部防线*：`MetaBEV Switched Training` + `AdaMM 非共享残差适配器` + `SimMLM L_MoFe-3D 单调损失` + `MMA-LTS 无损事后校准`；
   - *跨时间防线*：引入 [11_spatiotemporal_memory_T.md](./11_spatiotemporal_memory_T.md) 中基于 **PoinTTT 快权重 / SAM4D 记忆注意力** 的时序视觉记忆，让传感器瞬时宕机 1~2 秒期间能从历史记忆库无缝平滑降级。
