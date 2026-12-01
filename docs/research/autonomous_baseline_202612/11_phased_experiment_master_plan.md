# 新一轮跨学科分阶段实验总体规划与结果登记册（Stages 1–7）

## 首批自主基线执行协议

统一用种子 `20261101`、相同训练样本和增强、batch 6、相同 epoch 与验证名单。初筛用两轮。采用官方评测点序和固定观测点集，同时记录全部点、可见、盲点、边界、距离、小实例与实际覆盖。正式结论另行登记真实更新数、耗时、显存、TTA 和预训练来源。充分训练预算事先登记，50 轮作为候选。四架构均保留进入后续比较的资格。

| 阶段 | 首批直接对照和可证伪问题 |
|---|---|
| 1 | `STAGE1-DIAG-04` 使用原权重，比较原始 Unpooling 与同步稀疏张量。固定投影等其他处理，以源码类体检查逆映射、CPE 输入及梯度。`STAGE1-A-SYNC` 同初始化微调。A2 使用 B25/B33，A3 使用 B13，B23 聚合沿用 EXP-L1。 |
| 2 | `STAGE2-IMG-02` 固定点云路径及融合头，比较同几何定义的整图双线性网格与稀疏坐标插值，再单开投影深度门。方法为本项目对照。B1–B5、UNI-1 保留。作者 NAF、ViT-Up、INSID3、SigLIP 2、C-RADIOv4 分别需要固定代码、权重和特征适配。 |
| 2–4 | `STAGE4-ARCH-MVP` 比较冻结同一 DINOv2-L 与随机初始化点云主干的 A、B、C、C-Fast。B 将几何专家与投影语义专家置于解码末端，设参数形状相同的共享融合、单向、双向和交互梯度隔离对照。可选视觉辅头只使用有效投影点的 3D 标签。C0 为独立纯 PTv3/LitePT-S，C1 以基础 logits 加可学习修正，完全无有效视觉时跳过编码和修正。按同权重检查原始 logits。C-Fast 复用官方 LitePT-S，保留 PTv3 配对臂。 |
| 2–4 | `STAGE2-PT-01` 比较独立纯 PTv3、纯 LitePT-S、原 DITR 拓扑及 LitePT-S 晚融合。追加 PTv3 晚融对照用于剥离主干与注入拓扑。已有 B8/EFF-5 的 50 轮晚融节点继续沿用，跨预算单列。 |
| 3–7 | 冻结 C0、监督控制、蒸馏初始化、GTF/SPE、CoRiM、超点、可靠对应和缺失训练分开验证。先做同协议单因素，再登记组合交互。异构验证沿用原生数据，真实天气与合成退化分别报告，后续复核以项目规则为准。 |


> **所属专题**：`docs/research/autonomous_baseline_202612/`
> **对应任务书要求**：第八章全部细则（`8.1` 基础对照、`8.2` 14 项受控变量、`8.3` 20 项指标映射、`8.4` 1–7 分阶段及防预训练泄漏规范）& 第九章第 `14、15、16` 项（总体规划、分阶段规划及结果登记文件；**已按 2026-12-02 规则修订恢复竞争对照与补缺验证**）
> **硬件与进程安全铁律**：涉及服务器执行时，**仅允许使用 `GPU 0` 与 `GPU 1`**，严格禁止查看、操作或干扰其他 GPU 进程；**绝不覆盖或干扰正在运行的 `Phase 4 (695)` 活动队列**；所有新实验在编码或入队前，**强制先明确“研究目的 + 并列可证伪竞争假设 + 直接对照（及唯一主要变化因素）”**，并初期固定单种子 **`20261101`**。
> **严格去重与恢复声明**：本规划全部采用不碰撞阶段化编号 **`STAGE1-*` 至 `STAGE7-*`**（在原 `36` 项基础上按 2026-12-02 规则修订新增恢复 `STAGE2-IMG-03 / PT-02 / VIEW-01 / CORR-01 / STAGE5-COV-CURVE` 对照槽位），严格避免与已有 `B0–B37` 或既有 `79` 个 `EXP-*` 碰撞；同时**坚决复用既有确切实测锚点，但不因“2 ep 短训差异小”或“存在新论文”淘汰未经同协议 3D 检验的竞争方案**。

---

## 一、基础对照组体系（`8.1` 10+ 组控制对照与防重复用锚点）

为精确剥离增益来源（到底是来自更换视觉基础模型、优化点云骨干、预训练红利还是全新跨模态交互机制？），强制设立如下 **11 组标准化对照线**：

| 对照编号 | 对照组名称 | 对应架构 / 权重条件 | 复用已有数据 vs 需补跑 | 核心科学控制目的 |
| :--- | :--- | :--- | :--- | :--- |
| **`CTRL-01`** | **原始纯点云 PTv3** | `PT-v3m1` From-Scratch（无 2D） | 参照 DITR/LitePT 官方及服务器自复现 | 纯 3D 上世纪锚点（含 `46.1M` / no-TTA 基数）。 |
| **`CTRL-02`** | **新一代纯点云 `LitePT-S`** | `LitePT-S (12.7M, LN)` From-Scratch | 须在本地 GPU 0/1 同条件补跑 (`STAGE4-BASE-01`) | 建立 2026 高速轻量化纯点独立强基线（对照 `PTv3` 架构增益）。 |
| **`CTRL-03`** | **原始 DITR 基线 (`control / mean`)** | `PTv3 + DINOv2-L/g + 解码相加` | **直接复用 `EXP-L1` 10ep (`82.58 / 82.70`)** | **严禁重跑！** 直接作为既有 6-cam 全量对照锚尺。 |
| **`CTRL-04`** | **原始 `D-DITR` 无图蒸馏基线** | 单层线性投影对齐 DINOv2 -> 无图微调 | 引用 DITR `Tab.4` (`nuScenes 80.9 / SK 69.8`) + 与 `CleverDistiller` 同底座微验对比 | 验证纯线性蒸馏退化瓶颈与 `3-MLP+Occ` (`Stage A`) 差距。 |
| **`CTRL-05`** | **仅优化图像分支 (VFM+上采样)** | `Plan A` 锁定 `PTv3(bug-fixed)`，换 `DINOv3(+INSID3)/C-RADIOv4 + NAF` | 补跑 (`STAGE2-IMG-*`) | 剥离**“仅强图像分支换代”**在旧点架构上的真实贡献天花板。 |
| **`CTRL-06`** | **仅优化点云分支（单模态）** | `LitePT-S + FastAdapter` vs `VaViT-B`（各自独立训） | 补跑 (`STAGE2-PT-*`) | 证明“即便一像素图像不加”，单靠换代强 3D 结构能追到多高、多快。 |
| **`CTRL-07`** | **双分支独立换代（不改解码叠加方式）** | **`Plan A Full`** (`LitePT-S + C-RADIOv4/DINOv3 + NAF + Bug修复`，仍用解码相加) | 补跑 (`STAGE4-BASE-02`) | **最关键科学公平锚**：检验“单纯各自升级分支 + 旧 DITR 融合加法”的真实总和。 |
| **`CTRL-08`** | **同骨干仅改跨模态融合方式** | 固定 `LitePT-S + DINOv3/C-RADIOv4`，仅换 `Sparse ViT-Up+GTF+CoRiM+DA-FSS` | 补跑 (`STAGE2-FUS-*`) | 在严格**等骨干参数及预算**下检验新融合交互机制相对原加法融合的净增益。 |
| **`CTRL-09`** | **重设计解耦双分支架构 (`Plan B`)** | **`Plan B: D²EF`**（双向 3D 距离防漏稀疏查询 + 双专家解耦 + `CoRiM`） | 补跑 (`STAGE4-BASE-03`) | 验证突破解码注入局限后的全态与强干扰极值上限。 |
| **`CTRL-10`** | **图像可选统一主干 (`Plan C`)** | **`Plan C: PCOI-Net`** (`Stage A CleverDistiller+CausalBlind` + `Stage B ConD/CBC-SLP/MCRM/AMD`) | 补跑 (`STAGE4-BASE-04`) | 验证 **$V=0\dots N$** 条件下“全态不低于最强融合 + 缺图与盲区显著领跑 + 0-cam 零延迟保底”。 |
| **`CTRL-11`** | **室外纯 ViT 极速架构 (`Plan C-Fast`)** | **`Plan C-Fast`** (`VaViT-B` + VFM 同构 BEV 融合，**仅限室外**) | 补跑 (`STAGE4-BASE-05`) | 探查去 SparseConv 后的室外超低毫秒极限 Pareto 前沿。 |

---

## 二、14 项严格受控变量矩阵（`8.2` 单一因素独立剥离规则）

> **铁规**：严禁在单组实验中同时更换“点骨干 + VFM + 上采样 + 融合 + 缺失策略”后拿一个孤立 `mIoU` 宣称某个新模块有效！全部 **14 项** 受控变量必须逐一单变量固定/切换：

| # | 受控变量因子 | 标准默认基准态 | 独立受控对比变化区间 (`Stages 1–6`) | 验证归因 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **图像骨干网络** | `DINOv2-L (reg4)` | `DINOv3-L (原生)` vs `DINOv3-L (+INSID3 正交消偏)` vs `C-RADIOv4-SO400M`（均全程冻结） | 剥离骨干语义+边界表达 vs 绝对位置偏置消偏增益。 |
| **2** | **点云骨干网络** | `PT-v3m1 (bug-fixed)` | `LitePT-S (12.7M, LN)` vs `VaViT-B (86M, 仅室外)`（**全部从零同预算训！**） | 剥离**纯结构**性能、参数量、显存与单遍延迟差。 |
| **3** | **预训练权重** | From-Scratch / 同源 VFM 冻结 | `From-Scratch LitePT` vs `Stage A 自蒸馏 (CleverDistiller)` vs `公开 Utonia/Concerto` | **彻底隔离“新网络架构增益”与“外部海量大库权重红利”**！ |
| **4** | **图像输入分辨率** | `378×672` (nuScenes 等) | `378×672` vs `518×924` vs Waymo 原长宽比无裁切对齐 (含 Padding mask) | 判断究竟直接拉高物理输入分率即可，还是须靠特征超分。 |
| **5** | **特征提取层级** | 仅 VFM 最末层 `Last` | `Last` vs 多中间层 `{4, 8, 12, Last}`（结合 `ViT-Up / GeoDINO 金字塔`） | 验证浅中层纹理结构 vs 末层全局类别在精细境界的不同贡献。 |
| **6** | **跨模态对应方式** | `points2image + .int() + last-overwrite` | `Weighted Mean` vs `3×3 Depth-Splat` vs `GTF+SPE` vs `+3D距控 Sparse ViT-Up` vs `+GeoFree Top-K` | 逐一验证遮挡穿透、亚像素泄漏、远近尺度差及标定微漂的单独误差削减。 |
| **7** | **融合位置** | 全解码 4 级 (`dec3..dec0`) | 解码注入 (`Plan A`) vs 中粗编码双专家隔离 (`Plan B`) vs `IPFP 5%` 编码物理空间并入 | 破解编码阶段不毁几何前提下加入视觉上下文的收益极限。 |
| **8** | **融合方式** | `Linear + BN + GELU + Add` | `Masked Add` vs `DGFM 差门` vs **`CoRiM-FW`** vs **`CBC-SLP` (`Shared+Masked Priv`)** | 剥离冲突挖掘、`Private` 防染与传统软门的差距。 |
| **9** | **训练策略** | 单阶段端到端 10/50 ep | 单阶段联合 vs `MuDDoS` 两阶段冻干 vs **`Plan C` 双段 `ConD`** vs `RobustSeg FSM` | 解耦收敛速度失衡与“保上限必损保底”训练悖论。 |
| **10** | **数据增强** | 图像/点云各自独立强增强 | 独立增强 vs **`IAL PieAug`**（同步极坐标扇区+图像外接盒） vs `Causal Blinding` | 测量仅仅保证跨模态坐标同步与去属性偷懒究竟涨多少点。 |
| **11** | **模态缺失训练** | 无缺失（全 6 路恒在） | 旧 `camera_dropout` vs `PanDA AMD`（边+实例非对称） vs `MCRM` 错点辅损 vs `ConD` 冻结 | 打破 `EXP-L1` 中掉洁净分的死局。 |
| **12** | **损失函数** | `CE + Lovasz` | `+ stop-grad PSA (N=32)` vs `+ MCRM` vs `+ L_MoFe-3D 单调惩罚` vs `+ 0.05 Occupancy` | 验证损失重塑造在无增加任何推理参数下的独立效力。 |
| **13** | **训练轮数** | 先跑快速 10 ep 筛查 | 筛查统一 `10 ep` -> 完整训练 **`50 ep`**（nuScenes/SK/Waymo）或 **`400/800 ep`**（ScanNet） | **严厉遵守规则：不得因 `10 ep` 尚未充分收敛而过早错杀需长周期才见效之蒸馏/`Point-MoE`/大型融合路线！** |
| **14** | **随机种子** | 初始阶段统一固定 **`20261101`** | **阶段 1–6 全员单统一随机种子 `20261101`**（承接 `EXP-L1` 对照一致性）；**Stage 7 最终冠军组再补跑 `3 个独立种子` (`20261101, 42, 3407`) 报均值 ± 标准差** | 极高效率：不把算力浪费在早期劣势对比项的多重种子上。 |

---

## 三、20 项多维评估指标与科学假设精确对应表（`8.3` 指标落地协议）

> 严格避免仅看单个泛化总 `mIoU`；**每一项指标必须明确说明“正在验证哪条核心研究假设”**：

| # | 评估指标名称 | 精确计算口径 | 正在验证的核心科学问题 / 假设 (`H-ID`) |
| :-: | :--- | :--- | :--- |
| **1** | **整体 `mIoU (%)`** | 有效类别（`16/19/22/9/200`）全部点平均 IoU | 全局总体性能上限（严分 `no-TTA` 与 `TTA`）。 |
| **2** | **各类别 IoU** | 单类逐点交并比 | 辨别增长究竟靠大平面路面刷分，还是实质提升前景交通参与者。 |
| **3** | **图像可见点 `mIoU_vis`** | 经 `3×3 Z-buffer` 验证真实可见且非盲点集合 `mIoU` | 直接衡量图像视觉融合分支的真实利用精度与对齐上限（假设：防泄漏查询+`CoRiM`必涨）。 |
| **4** | **图像不可见点 `mIoU_inv`** | **固定物理盲区点集**（不含随机抽盲与剔遮挡外的永久视野盲区） `mIoU` | 验证“纯点云底座强化 (`CleverDistiller`) + `SPCNet/DAPL` 盲区传播”的真正外部扩散效应（而非依赖偶然可见）。 |
| **5** | **不同距离分段 `mIoU`** | 按距车体中心 `0–15 m` / `15–35 m` / `35 m+` 分段评测 | 验证远距离稀点小目标是否因 `GTF+SPE`、亚像素 `ViT-Up` 与距离原型 `DAPL` 获益（解决远景坍缩）。 |
| **6** | **不同点云密度下表现** | 人工抽稀线数（32线->16线/8线）及跨 32/64 线束实测 | 验证 `FastAdapter P2A/A2P`、`LitePT` 与 `LayerNorm+去强度` 对几何稀疏与密度突变的免疫度。 |
| **7** | **小目标类别精细 IoU** | 专门追踪 `bicycle, traffic_cone, pedestrian, motorcycle, construction_vehicle` | 验证是“1/14粗网问题 (`NAF/ViT-Up`)”还是“长尾梯度被压制 (`PSA/MCRM`)”。 |
| **8** | **物体边界区域表现 (`bIoU / BR`)** | 前后相邻类别接触边缘带 `0.3m` / 2px 内精准率与边界召回 | 验证 `DFormerv2 3D距衰减门`、`Depth-Splat Z-buffer`、`B30 边界拦截门` 是否彻底堵住前景穿透与过平滑溢出。 |
| **9** | **不同图像覆盖率下表现** | nuScenes (`~55–77%`) vs Waymo (`~66%`) vs SK (`~19%`) vs STF (`~9%`) 横向对比 | 检验模型“是否随覆盖骤减而丧失稳定增益”，验证 `UnifiedSample` 不假定高覆盖。 |
| **10** | **不同相机数量下表现** | 同模型在 $V \in \{0, 1, 2, 3, 5, 6\}$ 下平滑降解斜率 | 验证变长接口与局部/部分视角冗余聚合的稳健性。 |
| **11** | **正常洁净全输入 (`Clean`)** | 传感器完全正常时全量评估得分 | **严格验证零退化红线**：校验 `Plan C / MCRM / AMD` 在全态下不似 `EXP-L1` 一样跌 `-0.32 pp`！ |
| **12** | **图像局部质量退化条件** | 真实 Night/Rain 分集 + 合成眩光/模糊/局部噪声遮罩 | 检验逐点 `CoRiM-FW` 与 `DGFM` 是否在冲突高分歧区精准保护几何不被坏像带偏（同时汇报 `CR_rec` 条件恢复率）。 |
| **13** | **部分图像缺失 (`RMM`)** | `1/3/5` 路等随机与特定缺失模式组合 | 检验单侧或固定多相机故障时 `CBC-SLP + 超点扩散` 的平缓兜底能力。 |
| **14** | **全部图像缺失 (`EMM, V=0`)** | 完全关闭相机输入（物理短路退回纯粹点模式） | **Plan C 最严苛基准考题**：检验全无图模式下能否依然远胜老 `control 36.8%` 且逼近甚至追上独立纯点最高值！ |
| **15** | **缺失降幅 $\Delta_{\text{miss}}$ 与反直觉恶化率 `CR`** | $\Delta_{\text{miss}} = \text{mIoU}_{\text{Full}} - \text{mIoU}_{\text{Miss}}$；`CR = P(融合错 & 纯点对 \| 融合)` | 验证是否彻底根除“加了辅助图反而错改掉原先点云已分对点”的恶性负作用（`SimMLM / MSCR` 准则）。 |
| **16** | **鲁棒性与置信度校准 (`mCE, mRR, ECE, NLL`)** | Robo3D 天气损毁标准 `mCE/mRR` 及期望校准误 `ECE` | 验证在未见恶劣天气和缺失组合下的分布可靠性与安全预警能力 (`MMA-LTS` 验证)。 |
| **17** | **模型参数量 (`Params`)** | 总参数 (`Total M`, 含冻结 VFM) 与可训练参数 (`Trainable M`) 严格分列 | 校验轻量化替换价值（如 PTv3 `46.1M` vs LitePT `12.7M`）。 |
| **18** | **计算复杂度 (`FLOPs / MACs`)** | 规定固定标准景输入统计前向总 `GFLOPs` | 验证 `Sparse ViT-Up` 省去全图空白像素算力与 `B29` 跳过节省量。 |
| **19** | **峰值显存 (`Peak VRAM GiB`)** | 训练时（注明 `batch`）与 `bs=1` 推理峰值 `max_memory_allocated` | 验证是否可稳健塞入单卡 `24GB`（GPU 0/1 工作站卡安全运行）。 |
| **20** | **训练耗时与双态推理延迟** | 单 Epoch 时长 + **单遍 `batch=1 no-TTA` 毫秒 (`ms`)** & 全景 `TTA (ms)` + `0-cam 短路耗时` | 彻底破除 PTv3 依靠极慢 TTA 掩盖真实线上速度的假象，核对实时可行性（如 `VaViT 17ms / LitePT 21ms`）。 |

---

## 四、7 阶段严谨递进式实验规划（`8.4` 规范 · 严格去重与 `GPU 0/1` 调度）

### 阶段 1（Stage 1）：小规模诊断实验（先用零训练 / 微调证明“问题真的存在”！）
> *严守先决条件：除已完成的 `EXP-D0/D2/D3/D4/HET-D1/HET-P2-SK` 外，仅补齐仍缺定量真值的少数轻诊断，不重复造轮！*

| 实验编号 | 关联既有号 | 具体输入与对照验证设计 | 运行硬件与成本 | 通过/推翻判据 |
| :--- | :---: | :--- | :--- | :--- |
| **`STAGE1-DIAG-01`** | `EXP-HET-D0` 补缺 | **nuScenes 全量 `6,019` 帧真有效 16 类点口径 + `3×3 Depth-Splat Z-buffer` 前景穿透率精确统计**（解决此前旧 `pilot100` 标签映射污染与仅 100 帧样本局限）。 | CPU 零训练 (<15 min) | 给出“全量有效点精确无图率”及“仅因缺深度检验导致背景穿孔占前景缘比率”，论证 `B13` 必要性。 |
| **`STAGE1-DIAG-02`** | `EXP-HET-P2-SK` 补全 | **SemanticKITTI 全验证序列 `08` (4,071 帧) `image_2` 真实有效点覆盖 + 遮挡后净可用比例统计**（衔接本地首帧检查，核对 DITR 报道之 `18.9%`）。 | CPU 零训练 (<10 min) | 实测给出序列 `08` 净有效率与远/中/近覆盖分布。 |
| **`STAGE1-DIAG-03`** | 衔接 `P157 INSID3` | **DINOv2-L vs DINOv3-L vs DINOv3-L+`INSID3 SVD 正交消偏` Top-1% 范数伪影及背景跨角误匹配诊断**（利用 nuScenes 6 图重叠与同景车背景点积探测绝对位置偏置）。 | GPU 0 单卡推理 (<10 min) | 验证 DINOv3 跨位置特征匹配是否受坐标偏置损害及消偏矩阵 `W_orth` 能否零参数显著清零偏置。 |
| **`STAGE1-DIAG-04`** | 衔接审计 BUG 1–4 | **nuScenes `Plan A Bug-Fix Micro Check` (2 ep 极短对照)**：在固定 2 ep 下单独剥离 ① `EXP-L1` 已验的 `mean` 之上叠加 **`L136` 负通道截断修 (`Masked Mean`)** + **`L182 parent.sparse_conv_feat` 刷新** + **`3×3 Depth-Splat`** 各自对收敛起点的即时作用。 | GPU 0/1 (`~1.3h/组`) | 核查修复底层 Bug 后模型是否更干净启动且消除了近景穿透噪声，**确认 `Plan A` 起跑基线干净**。 |

---

### 阶段 2（Stage 2）：单变量候选方法筛选与竞争对照恢复实验（独立检验每一方法家族！）
> *策略与编码前强制准入门槛（2026-12-02 修订）：① 初期统一固定单种子 **`20261101`** 与公平控制预算，每次只撬动 **1 个主要自变量**；② **每项实验在编码运行前必须具备表内所列“研究目的 + 并列竞争假设 + 直接对照”**；③ **严禁以“2 ep +0.01 pp”“2D 榜单或已有新论文”跳过未测竞争项**，完整恢复 `B1` (`AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp`)、`B2–B4` (`SINDER/DVT/FiT3D/FreqFusion`)、`QMF/PDF/Evidential`、`gate/local_attention 10 ep` 及单库线性 `D-DITR` 公平控制，同时增补遗漏方向（`PT->Image` 引导、`B23` 视角一致性、非 `intensity` 通道先验）。*

| 实验编号 | 关联主线/编号 | 研究目的与并列竞争假设 | 对照组 vs 实验臂（仅改单一主要变量） | 核心评测指标 | 评价与筛选依据 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`STAGE2-IMG-01`** | 主线一 / `B5` | **目的**：检验新一代多师/高分辨率 VFM 与正交坐标消偏对 3D 融合增益。<br>**竞争假设**：H1 `DINOv3+INSID3` 改善背景匹配；H2 `C-RADIOv4` 因融合 `SAM3/SigLIP2` 边缘胜出。 | 固定 `PTv3` 或 `LitePT-S`：对照 `DINOv2-L` (`EXP-L1`) vs `DINOv3-L` vs `DINOv3-L+INSID3` vs `C-RADIOv4-SO400M` | `mIoU_vis`, 小目标 IoU, 显存/FPS | 并列评估精度-速度-显存 Pareto，保留最优与代表对照组。 |
| **`STAGE2-IMG-02`** | 主线一 / `B1, C22` | **目的**：在 3D 点云分割而非 2D 榜单上公平比较所有流形保持上采样与 3D 引导稀疏查询。<br>**竞争假设**：H1 联合微调下 `AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp` 或 `NAF` 在 3D 有效点上各有优势；H2 `Sparse ViT-Up (+3D距门 & PT->Image 边界约束)` 既省背景计算又抑外观泄漏。 | 固定 VFM 与点主干：对照 `int()/Bilinear` vs **恢复 `B1` 全家族 (`AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp` 沿 `EXP-B-UP-S14` 同口径)** vs `NAF (0.66M)` vs `Sparse ViT-Up` vs `Sparse ViT-Up + 3D距门 & PT->Image 引导` | `bIoU`, `bicycle/cone` IoU, 6-cam 延时 `ms` | 同协议下分别对比 S/14 与 L/14，验证各自 3D 净收益与开销。 |
| **`STAGE2-IMG-03`** | **【恢复增补】**<br>主线一 / `B2–B4` | **目的**：检验 2D 特征微调/去噪 PEFT 能否缩小旧 `DINOv2` 与新 VFM 的差距，是否可协同提升 `DINOv3`。<br>**竞争假设**：H1 频域/几何 PEFT (`SINDER/DVT/FiT3D/FreqFusion/Rein`) 能有效补偿冻结视觉微调缺陷。 | 固定点主干：对照冻结 `DINOv2` vs `DINOv2 + (SINDER / DVT / FiT3D / FreqFusion / Rein)` vs `DINOv3(+INSID3)` | `mIoU_vis`, 参数/训练显存, 域适应表现 | 避免直接抛弃 `B2–B4` 改造路线，界定 PEFT vs 换壳真实性价比。 |
| **`STAGE2-PT-01`** | 主线二 / `B8, C03` | **目的**：分清纯结构架构改进与重预训练权重的纯 3D 基座上限。<br>**竞争假设**：H1 `LitePT-S` 无 TTA 精度与显存全面优于 `PTv3`；H2 `VaViT-B` 在室外实现更低延时。 | 纯点云（`Scratch` 栏与 `外部预训` 栏严格分开）：`PTv3` vs `LitePT-S (12.7M, LN)` vs `LitePT-S + FastAdapter (L=100)` vs `VaViT-B (室外 no-TTA)` | `no-TTA mIoU`, `TTA mIoU`, 参数/显存/`ms` | 核实单卡实测 `no-TTA` Pareto 与显存释放空间（支撑兼容对比）。 |
| **`STAGE2-PT-02`** | **【新补方向】**<br>主线二 / `B7, C18` | **目的**：检验在去除硬件耦合 `intensity` 后，缩放无关几何先验通道（`ring` 归一化俯仰角 + 局部 PCA / 亚体素补偿 `B33`）能否在单域不掉分且跨域暴涨。<br>**竞争假设**：H1 去 `intensity` 损单域但护跨传感；H2 加几何不变量与 `ring` 兼顾双域。 | 固定 `LitePT-S`：对照 `[xyz]` vs `[xyz+intensity]` vs `[xyz+norm_ring]` vs `[xyz+local_PCA/FastAdapter]` | `nuScenes mIoU`, `nuSc->SK/STF` 跨库 `mIoU`, 细结构 IoU | 验证硬件反射通道替代策略的纯几何上限（`0` 相机依赖）。 |
| **`STAGE2-DATA-01`** | 主线三四 / `C13` | **目的**：测定跨模态极坐标同步切块增强能否迁移改善稀疏体素协同分割。<br>**竞争假设**：消除增强异步错位带来的边缘正增益。 | 固定架构：对照 `原独立异步增强` vs `+ IAL PieAug (跨模态同步扇区增强)` | 全 `mIoU`, `mIoU_vis`, 边缘误判 | 单步验证跨模态对齐保真红利。 |
| **`STAGE2-VIEW-01`** | **【新补方向】**<br>主线一三 / `B23` | **目的**：超越简单视角均值 (`EXP-L1 mean 82.70`)，检验重叠视角区按物理视线与特征一致性加权是否进一步提分。<br>**竞争假设**：H1 视角等权均值已饱和；H2 按 `入射余弦角 + 局部点密度 + 跨视角特征一致性` 加权抑斜视/局部模糊视角更优。 | 复用 `EXP-L1 mean` 为直接控制：对照 `EXP-L1 B23.1 mean` vs `B23.2 几何入射角加权` vs `B23.3 跨视角余弦一致性动态加权` | `mIoU`, `Overlap ROI mIoU`, `CR` | 定量评估重迭相机区精细权重挖掘空间。 |
| **`STAGE2-CORR-01`** | **【恢复增补】**<br>主线 A / `B12–14` | **目的**：履行 `EXPERIMENT_MATRIX` 预设 `10 ep` 承诺，剥离 `2 ep` 欠收敛误差，对比局部特征对应、偏移纠偏与尺度遮挡滤波。<br>**竞争假设**：H1 10 ep 后 `local_attention` 在有偏移时显效；H2 自适应半径 $r(z)$ 遮挡优于定窗 `3×3 Depth-Splat`。 | 固定对应底座：对照 `center_select (EXP-L1 10ep)` vs **恢复 `local_attention (10ep, 含 ±4px)`** vs `SE(3) B12` vs `定窗 3×3 Depth-Splat` vs **自适应半径 $r(z)$ Depth-Splat** | `Clean mIoU`, `±4px mIoU`, 穿透误贴率 | 严防因 `2 ep +0.01 pp` 永久错杀对应微结构机制。 |
| **`STAGE2-FUS-01`** | **【恢复双向与B9】**<br>主线三 / `B9, B17, C23` | **目的**：在修复 DITR 4 大实现限制（`sparse_conv_feat` 等）后，重新比较注入位置、双向交互与双专家梯度隔离。<br>**竞争假设**：H1 解码末端或瓶颈仍各具优势；H2 `IAL GTF+SPE` + 双专家防塑性吞噬 + **双向 `PT->Image` 边界反哺**更优。 | 固定等容量底座：对照修复后 `DITR 原解码相加` vs **恢复 `B9` 编码/中粗/末位对照 (`EXP-B-FUSION-POS`)** vs `+ GTF+SPE` vs `+ 双专家隔离 (DA-FSS)` vs **`+ PT->Image 双向边界细化`** | `mIoU_vis`, `0-cam` 保留分, `35m+` | 解除有 Bug 历史 `Tab.5` 对注入位置的先验封锁，实证单项增量。 |
| **`STAGE2-QUAL-01`** | **【恢复全质量家族】**<br>主线三 / `B15, C08, C09` | **目的**：首次在三维稀疏 LiDAR 点云（而非仅 2D 文献）正面对比标量门、经典多模态门与冲突风险求解家族。<br>**竞争假设**：H1 `10ep gate` / `QMF` / `PDF` / `Deep Evidential` 在充分训练有效；H2 `CoRiM-FW` 与 **校准前置 `Calibrated CoRiM-FW`** 在强冲突退化区胜出。 | 固定骨干：对照 `无门` vs **恢复 `gate (EXP-L1 10ep)`** vs **恢复 `B15 QMF` / `PDF` / `Deep Evidential (B15.2)`** vs `DGFM` vs `CoRiM-FW` vs **校准前置 `Calibrated CoRiM-FW`**（Clean + Night/Rain/加噪） | Clean `mIoU`, **Night/Rain/Noise `mIoU`**, **`CR_rec`**, **`CR`** | 坚决按 3D 实测结果而非纯 2D 论文排名做公平取舍。 |
| **`STAGE2-DIST-01`** | **【恢复线性D-DITR】**<br>主线五 / `B19, C16, C24` | **目的**：在相同骨干（`LitePT-S` / `PTv3`）与相同单数据集（`nuScenes / SemKITTI / STF`）下评估纯点蒸馏家族。<br>**竞争假设**：H1 线性 `D-DITR` 是必要低覆盖基准；H2 `CleverDistiller (3-MLP+0.05 Occ)+PSA+ASD` 与 `IPFP` 缓解坍塌并推高长尾与盲区。 | 纯点云单库对照：`Scratch` vs **恢复单库线性 `D-DITR` (`CTRL-04`)** vs `CleverDistiller (3-MLP + 0.05 Occ) + PSA` vs `+ HAS-KD ASD` vs `IPFP` | `0-cam` 纯点云 `mIoU`, `RankMe`, 小目标 IoU | 建立完整 `D-DITR -> 3-MLP+Occ -> IPFP` 梯度证据链。 |
| **`STAGE2-MISS-01`** | 主线五 / `B18, C14, C15, C25` | **目的**：在不损害正常全模态上限（对照 `EXP-L1 dropout -0.32 pp`）前提下检验抗缺失配方，并验证 `Class-Balanced MCRM` 改进。<br>**竞争假设**：H1 `PanDA AMD + Class-Balanced MCRM` 在单模型兼护 Clean 与缺图；H2 反转 `ConD` + 双师 `FSM` 实现全态无损。 | 对照 `EXP-L1 clean (82.58)` 与 `dropout (82.26)`：测 `PanDA AMD` vs `MoBaNet MCRM` vs **`Class-Balanced MCRM`** vs `ConD 冻结底+零初控制` vs `RobustSeg FSM` | **`ΔClean`**, **`3/1/0 路 mIoU`**, `c_veh/bicycle` IoU, `CR` | 严格对比单模型均衡收益与两阶段冻结隔离收益边界。 |
| **`STAGE2-PROP-01`** | 主线二四 / `B27, B30, B31, B34, B37` | **目的**：同一强底座下彻底拆解区域/超点、边界阻断门、距离原型与对比一致性传播各元件的净贡献。<br>**竞争假设**：H1 `SPCNet` 与去 `rgb` 改造 `EZ-SP` 扩展盲区；H2 均衡 `B30` (`BFANet` 改) 防溢染但不误堵内部；H3 `B31/B37` 分箱与负边界原型降误配。 | 固定强基座 `LitePT-S / PTv3`：`无传播` vs `B6 KNN` vs `SPCNet 超点` vs **无 RGB 改造 `EZ-SP`** vs `+ B30 均衡边界门` vs `+ B31/B37 分箱+负原型 (含 τ_rej)` vs `B34 CBL/一致性对比` | **固定真盲区 `mIoU_inv`**, 内部/跨边界误差率, 缺席类误配率 | 通过严谨 `2×2` 解除骨干红利混杂，精确界定各传播器净效力。 |

---

### 阶段 3（Stage 3）：有效方法组合与冲突验证实验（正交增效验证，拒绝胡乱堆叠！）
> *仅吸收阶段 2 中已证明单一变量有效且经 [09_screening](./09_candidate_tech_screening_and_conflicts.md) 判断不冲突的组件做渐进叠层测试：*

1. **`STAGE3-IMG-COMB`**：验证 `最强 VFM (DINOv3+INSID3 / C-RADIOv4)` × `Sparse ViT-Up + 3D 距离衰减防泄漏门` 的组合交互增益（比各自单独使用再增多少边界 IoU 与推理耗时？）。
2. **`STAGE3-FUS-COMB`**：验证 `PieAug + Z-buffer + GTF+SPE`（前置准确对应套餐） + `双专家隔离 (DA-FSS)` + `CoRiM-FW + DGFM` 渐进叠加台阶曲线（Step 0 -> Step 1 -> Step 2 -> Step 3 逐级汇报 `ΔmIoU` 与 `CR_rec`）。
3. **`STAGE3-PLAN-C-COMB`**：验证 `Stage A (LitePT-S + CleverDistiller+Occ+PSA+Causal Blinding)` + `Stage B (ConD 0-Init + CBC-SLP + AMD + MCRM)` + `盲区传播 (SPCNet+B30 / DAPL)` 之间是否存在“内化知识已够用还是仍需超点原型”的正交互补率；同时对比 **`IPFP 5% 物理反投影 + VPE 过滤`** 路线是否比纯特征 `Conv_0` 旁路更有益。

---

### 阶段 4（Stage 4）：四套自主候选网络基线完整训练与深度对比（充足 Epoch！）
> *重要纪律：进入完整训练预算（如 nuScenes **`50 ep`** 充分周期，`seed=20261101`），严禁拿 `10 ep` 尚未充分舒展的大跨模态方法直接下最终死刑！同时严格汇报 **`no-TTA ms` 与 `TTA`** 成绩。*

| 实验编号 | 基线方案 | 完整模型构成 | 评测产出核心对比维度 |
| :--- | :--- | :--- | :--- |
| **`STAGE4-BASE-01`** | **`CTRL-02` 纯点云上限锚** | 独立充分训满 50 ep 纯 `LitePT-S (+FastAdapter)` vs 纯 `VaViT-B` | 确立 2026 新一代不靠图像的 3D 单模态标杆。 |
| **`STAGE4-BASE-02`** | **方案 A (`Plan A: DITR-Plus`)** | Bug 全修复 DITR 拓扑 + 阶段 2/3 优选 VFM/`NAF`/`LitePT-S`/`PieAug`（保持解码相加范式） | 确立“不革新总体结构、仅加强双支路+排错”的最强增强型 DITR 天花板。 |
| **`STAGE4-BASE-03`** | **方案 B (`Plan B: D²EF`)** | 解耦双专家 + `Sparse ViT-Up (3D距衰减)` + `GTF+SPE` + `CoRiM-FW` + 瓶颈超点扩散 + `PieAug/AMD/MCRM` | 校验“完全重构双分支融合交互流”对 Plan A 在精细边界、全态精度与强视觉冲突下的净超越。 |
| **`STAGE4-BASE-04`** | **方案 C (`Plan C: PCOI-Net`)** | Stage A 强铸点基座 + Stage B 冻结保护 + `ConD 0-Init` 控制视觉副支 + `CBC-SLP` + 校准 `CoRiM-FW` + 盲区原型与传播 + `MMA-LTS` | 四架构公平同台对比，实证检验是否兼顾全模态不降、大盲区增效与 `0-cam` 无损零延迟（未测前标为`潜在研究贡献`）。 |
| **`STAGE4-BASE-05`** | **方案 C-Fast (`Plan C-Fast`)** | 室外 `VaViT-B + 2D VFM` BEV-ViT 同构交叉融入 + `ConD` 零延迟短路 | 在纯室外驾驶榜单评测无 SparseConv 同构 ViT 融合的速度-精度极值前沿（对比 20ms 级表现）。 |

---

### 阶段 5（Stage 5）：多数据集、多域异构与联合适应实验
> *脱离单 nuScenes 环视舒适圈，彻底检验对相机数量、图像覆盖范围、密度及室内外普适适应能力！*

| 实验编号 | 对应数据集与硬件设置 | 核心验证设定与假设 |
| :--- | :--- | :--- |
| **`STAGE5-DS-SK`** | **`SemanticKITTI`** (`V=1`, 64 线, `19%` 可见 / `81%` 永久盲区) | 在单前视极大永久盲区上完整对比 `PTv3` / `LitePT-S` / `DITR-Plus` / `Plan B` / **`Plan C`**，严密拆分 **`mIoU_vis (19%)` vs `mIoU_inv (81%)`**！ |
| **`STAGE5-DS-WOD`** | **`Waymo Open Dataset`** (`V=5` 无后视, `1920×1280` vs `886` 异分辨率, 64 线 TOP) | 测试无砍顶 Padding 对齐处理 vs DITR 暴力裁切前窗上部 (`SKIP_IM_ROWS=394`) 对交通牌/树/车后盲区的收益。 |
| **`STAGE5-DS-SNPP`** | **`ScanNet200` + `ScanNet++ v2`** (极密集室内 + **DSLR 鱼眼 vs iPhone 视频双流**) | ① 对比室内 `ScanNet200` 不可见区传播；② **在 ScanNet++ 同一 0.9mm Faro 点云上切换不同品质相机输入，纯控制变量评估跨图像传感器适应性！**（严禁接入 `VaViT-Fast`！） |
| **`STAGE5-COV-CURVE`** | **【新补覆盖相变】<br>`<15%` 极窄视野临界测试** (`nuScenes` 受控视野裁剪 5%/10%/15%/25%/55% + `SemKITTI/STF`) | 沿用 `HET-P1-C` 口径，比较同一底座下：**`独立纯 3D` vs `线性 D-DITR` vs `CleverDistiller/IPFP` vs `全点共享融合` vs `仅可见点无共享统计稀疏残差 (`C1` 隔离)`**，精确界定何覆盖阈值下在线融合净收益低于离线蒸馏或破坏 BN 统计！ |
| **`STAGE5-MULTI-JOINT`** | **多数据集统一混合联合训 (`nuScenes + SemKITTI + Waymo (+ ScanNet200)`)** | ① 无领域标签 **`Point-MoE W_o`** ($\alpha=0$) vs 3 域分组 **`SNAP Norm`** + `PPT-LA` 语言原型头 vs 原始 `D-DITR` 独立 BN；② 核验 `Causal Blinding`（防 ScanNet 点 RGB 与去掉 `intensity` 影响）。 |
| **`STAGE5-ZERO-STF`** | **跨传感器跨天气零样本测试 (`nuScenes -> SemanticSTF val 250 / test 500`, 9 共同类)** | ① **极关键 `MuDDoS` 控制验证**：对比 `保 intensity + BN (PTv3)` vs **`去 intensity + LN (LitePT-S) + 先蒸馏后冻干调头`** 在真实 32线->64线 + 环视->39.6°超窄雪雾跨越上的巨幅改善！ |

---

### 阶段 6（Stage 6）：复杂环境、图像退化、缺失鲁棒性与测试时适应实验
1. **`STAGE6-ROBO-CORR`（极端点云+图像双模物理损毁 `Robo3D-C / 合成局部图像噪声`）**：对 `Plan A / B / C` 在 `nuScenes-C` 及加噪眩光/运动模糊/局部擦块上评测 `mCE`, `mRR`, `CR_rec` 与 `CR` 恶化率，对照 `CoRiM-FW` vs `静态加` vs `B35 极轻修复` 谁最耐打；
2. **`STAGE6-MISS-MATRIX`（`SensorFailureBench` 全组合缺失矩阵）**：统一评测 `EMM` (`0` 路) / `RMM` (`1, 2, 3, 5` 路任选或典型掉右背/前相机) / `NM`（局部噪声）下的平均得分、**相对于 Clean 正常输入的退步幅度 $\Delta_{\text{miss}}$** 与 **`MMA-LTS ECE/NLL` 置信校准误差**，并实测 **真拔除相机后 `Plan C B29` 端到端功耗加速与零开销收益**；
3. **`STAGE6-EXTRAP-ERR`（工程错位扰动测试）**：在 `nuScenes` 与 `SemanticKITTI` 验证集人为叠加 **`±0.5°, ±1°, ±2°, ±3°` 外参偏转 + 帧间滞后时间偏移**，评测 `GTF+SPE` 与 **`GeoFree-CoSeg` Top-$K$ 软配对回退** 的护航保底能力；
4. **`STAGE6-ONLINE-TTT`（测试期在线自适应三路线对决：`SemanticSTF / nuScenes-C`）**：同平台对比 ① 无需图像、**零反传 (`Backprop-Free`) 无遗忘的 `D3CTTA` (`DAPL+RanPAC`)**；② 无图纯点自监督几何内点 **`GeoID` (`stride=30` 保持 >12 FPS)**；③ 图像健全触发 **`TTT-KD` (`bs=1` 冻结 BN 统计)** 的在线精进增益 vs 单帧延迟代价。

---

### 阶段 7（Stage 7）：最终优胜方法多随机种子确证、最终消融及论文扩展实验
1. **`STAGE7-SEED-MULTI`（3 随机种子严密定论）**：从 Stages 4–6 筛选出最终 1–2 套核心创新模型（Plan C 主方案及其最强基线），统一在全量 `nuScenes / SemKITTI / SemanticSTF` 等集上补跑 **3 个独立随机种子 (`20261101, 42, 3407`)**，输出严谨的 **`mean ± std`**，彻底消弭偶然采样误差；
2. **`STAGE7-ABL-FULL`（论文主消融与可解释可视化全套）**：拆解证明每一个提出的论文创新模块独立及累积剔除效应，配合 **可见 vs 盲区、近 vs 远距、小目标 vs 边界带、反事实检验 (`HalluSegBench`)、`RankMe` 维度监测与推理耗时拆解图**；
3. **`STAGE7-TEMP-OPT`（可选时序拓展验证）**：若前期单帧空间架构圆满锁定结论，再基于 `Plan C` 解耦特征接入经 `EXP-B-TIME-ONLINE` 筛选出的 **`B28 SpaceCache`（动静隔离阶段 3/4 特征重索引）+ 动态护航 `EMA` memory**，检验在连续视频序列上短期掉图 (`EXP-D4 72.47%` 理论覆盖) 对动态/静态类别各自的真实提升与防拖影边界！

---

## 五、预训练数据防泄漏与公平对照审计规程（`8.4` 规范铁律）

由于 2025–2026 新点云与视觉基础模型广泛采用联合大图/跨源预训练，**在 Stage 2 / 4 / 5 进行实验比较时强制执行以下三条防数据泄漏与防错位比较纪律：**

| 被检预训练骨干 / 方法 | 已知上游预训练数据源构成 | 与下游评测集潜在重迭 / 泄漏风险点 | 本项目强制公平对照规避协议 |
| :--- | :--- | :--- | :--- |
| **`P161 Utonia` (137M)** / **`P162 Concerto`** / **`Sonata`** | `ScanNet + Structured3D + nuScenes + Waymo + SemanticKITTI` 等多集**训练集**联合自监督（具体 split 见原论文附录） | 虽然仅用无标签训练 split，但因参数高达 137M 且见过海量多域几何/纹理分布，**绝不可把用了海量 3D SSL 预训练的权重直接和“From-Scratch PTv3/LitePT”混排同一表格断言架构优劣！** | **强制分栏隔离**：`“纯架构从零训对比栏 (Scratch)` vs `“统一源域蒸馏对比栏 (同域 Stage A)` vs `“外部大模型热启动对照栏 (`Utonia/Concerto`)”` 三榜严格分列！ |
| **`P152 DINOv3` / `P153 C-RADIOv4`** | 海量互联网静态 2D 图像库 (`SigLIP2 + DINOv3 + SAM3`) | 虽不带驾驶传感器 ScanNet/nuScenes 特定序列 3D 标签，但仍须核验在测试多域迁移时是否依靠图像已预见过相似城市场景样式，确保 **`DINOv3 / C-RADIOv4` 与 `DINOv2` 均作同源冻结 VFM 比较，同时单列无图像纯 3D 组**。 | 禁止将 `DINO/RADIO` 特征用于需要“无先验零迁移”论证而不加说明；所有零样本跨库必须强调以同冻结 2D VFM 或纯 3D 为基准。 |
| **多数据集统一混合训 (`STAGE5-MULTI-JOINT`)** | `nuScenes train` + `SemanticKITTI train` + `Waymo train` + `ScanNet train` | 若未做场景 ID 彻底隔离（尤其 ScanNet++ / ScanNet 同大楼邻近 Scan 或 KITTI 同一序列抽样帧混放），极易造成空间邻近泄漏。 | **严守官方 Train / Val / Test 物理序列与场景边界拆分**；测试跨域零样本时，被测目标集（如 **`SemanticSTF` 全集 250 val / 500 test**）一帧都不允许以无标形式进入上游特征/词典校准，除非标明为有 UDA 适应臂 (`Stage 6 TTT`)！ |

---

## 六、标准实验结果统一登记模版（§9 第 16 项规范）

> 后续每当在 **GPU 0 / GPU 1** 执行完毕一项 `STAGE1..7` 实验后，均必须在结果记录目录严格落盘对应回执，并按以下 **10 项必填字段（任务书第九章规定）** 自动/人工追加入结果台账表格：

```markdown
### [实验编号 STAGE-X-YY] 实验名称
- **1. 实验编号**：`STAGE-X-YY`（关联历史：`EXP-...` / `B...` / `C...`）
- **2. 实验目的**：明确检验单一受控假设（例：验证仅将 Linear 蒸馏换成 `CleverDistiller 3-MLP+Occ` 对 `0-cam` 的独立增益）。
- **3. 对照组**：精确基线检查点 ID、同一随机种子 (`20261101`)、同一 GPU 型号与完全一致 DataLoader/Epoch 预算。
- **4. 实验方法**：清晰列出**唯一改变的自变量**或清晰拆分的新模块列表，附关联 Git commit hash。
- **5. 实验配置**：数据集（及划分）、GPU 编号 (`GPU 0 / 1`)、Batch Size、Epoch、AMP 设置、图像输入分辨率、Grid 尺度、优化器及 LR。
- **6. 实验结果**：完整输出 20 项核心指标子集：
  - `mIoU_clean (no-TTA / TTA)` | `mIoU_vis` | `mIoU_inv` | `0/1/3/6-cam mIoU` | `0-15 / 15-35 / 35m+` | 小类 IoU | `bIoU` | `CR / CR_rec` | `ECE` | `Params (Total/Train)` | `Peak VRAM (GiB)` | `Train Time (h)` | `Latency no-TTA (ms)`
- **7. 结果分析**：拆解增益主要落在可见/不可见区、近/远距还是特定困难小类别；分析单步耗时与收益性价比。
- **8. 是否支持研究假设**：**[支持 / 部分支持(需修正) / 推翻(负证留档)]** —— 一切按真实指标实事求是裁定，绝对不粉饰负结果。
- **9. 失败或未达预期原因分析**：从梯度主导、BN统计偏移、遮挡阈值误判、样本长尾收敛时长或数据泄漏角度解剖根因。
- **10. 后续研究建议**：决定该组件 **晋级下一阶段 / 修改超参复核 / 正式淘汰归档**。
```

### 当前待登记队列初始空白台账（严禁预设结果，虚位以待真实运行回执）

| 实验编号 | 关联架构/基线 | 优先级 | GPU 预算 (`0/1`) | 前置依赖条件 | 当前状态 |
| :--- | :--- | :-: | :--- | :--- | :--- |
| **`STAGE1-DIAG-01~03`** | CPU/GPU-0 零训练诊断 | **P0** | CPU / GPU0 (`<30m`) | `UnifiedSample` 基础覆盖统计脚本 | **`就绪待跑`** |
| **`STAGE1-DIAG-04`** | `Plan A Bug-Fix Check (2 ep)` | **P0** | GPU 0/1 (`~4h`) | 等待现有 `Phase 4` 运行中双任务 (`half/uniform`) 结束后空闲开启！ | **`等待空卡`** |
| **`STAGE2-PT-01`** | `LitePT-S` vs `VaViT-B` 纯点对照 | **P0** | GPU 0/1 | 接入开源 `prs-eth/LitePT` & `valeoai/VaViT` 接口并走完编码审核 | **`计划待编写`** |
| **`STAGE2-IMG-01/02`** | `DINOv3+INSID3 / C-RADIOv4` & `NAF / 稀疏 ViT-Up` | **P0** | GPU 0/1 | `STAGE1-DIAG-04` 验证清晰底座后推进 | **`计划待编写`** |
| **`STAGE2-DIST-01` & `STAGE2-MISS-01`** | `CleverDistiller` & `ConD/AMD/MCRM` | **P0** | GPU 0/1 | 支撑 **`Plan C Stage A/B`** 成型核心实验 | **`计划待编写`** |
| **`STAGE4-BASE-01~05`** | 完整基线全 50 ep 大赛 | **P0** | GPU 0/1 | 待 Stages 2–3 单变量与正交互补筛选定案后统筹发车 | **`中期核心目标`** |
