# Antigravity 48 篇扩展调研与项目映射

查阅 `survey/research-deepening-20261202@26c489100016e1b26a6839e2b203cefd38b97583` 的详细卡片和五主题报告。两份报告中的 12 月 2 日运行观察仅作历史问题背景。工程状态以 12 月 6 日 GitHub 上传及 16:32 用户回传为准。 [48 篇卡片](https://github.com/66322/pointcloud/blob/26c489100016e1b26a6839e2b203cefd38b97583/docs/research/autonomous_baseline_202612/01c_extended_cards_2025_2026_p201_plus.md) · [五主题报告](https://github.com/66322/pointcloud/blob/26c489100016e1b26a6839e2b203cefd38b97583/docs/research/autonomous_baseline_202612/14_deep_research_five_themes_20261202.md) · [当前状态](../HANDOFF.md)

| 外部条目 | 已有重叠与缺口 | 最小后续映射 |
| --- | --- | --- |
| P201 PhasorPT | B7 几何描述、Fourier 等补点特征，B9 比较纯点和融合位置；r04 的几何上下文用于传播邻域调整，当前都沿用原分层。作者改的是相位 pooling/unpooling 与 attention value。 | 先作为 B9、B7 的外部参照、原点恢复后续备选。源码和资产未固定前只记录，不开始实现。 |
| P202 MixPT | LitePT 已有作者主干＋C-Fast；B7/r04 邻域、B9 融合位置和 Autonomy A/B/C 的信息流属于其他层次。项目没有固定 TZ 搭配池化全局的交错架构。 | 先对账 `STAGE2-PT-01`；作者代码发布后才考虑增加单臂和同预算 PTv3/LitePT。作者记录只用作协议外参照。 |
| P203 Volt / P209 VINO | B8 当前是 Pointcept 冻结探针组。作者 Volt 已有 nuScenes 监督权重，VINO 已有户外 SSL 权重，两个数据/输入配置不同。r04 的 VINO 项目轨道比较冻结 Volt 读出和独立线上视觉。Autonomy A/B/C 现有结构不是作者 Volt 主干。 | 作者 Volt 只设固定权重参考；VINO author stage1/stage2 预检、linear 与 fine-tuning 各自登记，再考虑项目 6/12。先用既有臂回答强预训练能否保留在线 RGB 增益。 |
| P223 AnchorUp | B1 Full 518、局部高分辨率、固定网格恢复；B3 原始像素细节和频率融合；r04 按局部坐标查询原像素。作者的经典插值锚＋学习残差已由 `b1_anchorup_l14_official` 接入。 | 直接用 `EXP-R02-C33-ANCHORUP`，复用窗口 2× 对照。与 FreqFusion 双路及光轴深度门保持各自控制。 |
| P224 UnsupSeg Bias | 作者仓 `Kainmueller-Lab/ssl-rep-seg@aea891203d031ed05d589b7b05757b6b7c2c8651`，在冻结特征的聚类/读出中比较 LayerNorm 等偏置。B2 高范数抑制、DVT 位置和光滑代理、B4 适配器与本问题有关，各自作用不同。现有常规归一化和对官方 all-last 约定一致的无参逐 token 去偏需逐张量核验。 | 先检查当前 `x_norm_patchtokens` 与 pre-norm 取层、均值/范数、层级参考。可同本地已缓存的 train/val 代表帧做冻结张量诊断；若未来进入分割，只比相同骨干、相同层与同头的单一去偏开关。 [作者仓](https://github.com/Kainmueller-Lab/ssl-rep-seg/tree/aea891203d031ed05d589b7b05757b6b7c2c8651) · [论文](https://arxiv.org/abs/2605.29691) |
| P226 LFR | B2 `b2_multilayer`、B32 逐点语义选层、B4 learned adapters 已覆盖多层和适配。作者在单目深度估计中以最后层为主、选互补深层再训练 DPT 适配器（额外约 7–8M）；公开作者代码/权重未核实。r04 局部 RGB 查询处理空间粒度。 | 用池中 B2 的共享 Control 比较，另查 `EXP-UNI-1` 的等权、逐点和固定层控制。若选择补证，用同冻结骨干固定模型容量，先末层 vs 等间隔 vs 末层＋互补深层。不预先串联其他视觉模块。 [论文](https://arxiv.org/abs/2604.26454) |
| P233 CableMoE | B15 的 `b15_complement` 学点级视觉互补，B18 `b18_mofe` 对点路／部分／完整视觉预测做单调 CE 软惩罚；Autonomy C 在点 logits 上加视觉残差，`autonomy_c_protected` 用 detach 保护底座。CableMoE 是四个冻结专家后验的均值锚、固定标量残差和在锚预测正确点的非对称害罚。r03 非对称门和 r04 路由改变点级/层级输入，不能等同多专家方案。 | 先使用已有 B15 static/complement、B18 paired-CE/MoFe、C/aux/protected。评 clean 总分、参考纯点本已正确被拖错的比例、被纠正比例、盲区、列举残差系数并配无门基准；若后续采纳 harm penalty，仍属于有条件软损失，报告剩余错误。 [论文](https://arxiv.org/abs/2611.30859) |

补充 P210 DOS。论文在可观察点上学习 Zipf 原型软图，可用于比较 B8 局部几何预训练和现有 L2/B19 蒸馏输入；不能把项目同构冻结探针、VINO Stage2 离线多视角预训练、实时 RGB 混成同一种监督。当前候选只做资源与机制映射，等作者版本及可信权重。 [DOS 原论文](https://ojs.aaai.org/index.php/AAAI/article/download/39030/42992)

## r03、r04 真实机制与直接控制

| 方法及源码入口 | 比较及允许解释 |
| --- | --- |
| r03 不对称门、度量偏移和标定协方差（`r03_*.json`） | 各按协议复用已训练 `p_asym`、`p_center`、`p_offset` 及相应容量／几何控制。协方差作用受有效投影、雅可比与标定扰动回执限制；优先已有 L2 在相同条件评测的权重。 |
| r04 局部像素细节 | 从原始 RGB 附近获取细节，参数匹配的对照判断是否源于真实邻域。B1 518 改变全图编码分辨率，B1 ROI 高分路径实际重编码；r04 这一路没有全图或区域 DINO 动态变分辨率。 |
| r04 几何上下文 | 变化发生在有限传播邻域及权重，和 B7 Fourier/曲率及 B33 亚体素控制共同观察。PTv3 体素化、分片及 inverse 仍走原有路径。 |
| r04 观测状态 | 路由在可用相机和有效投影支持上编码，缺失时走受控分支。对应可靠性还需标定、遮挡、深度、移位及图像质量的分开测量；B13/B15/L2 做其中直接检验。 |
| r04 解码路由 | `b25_route_*` 直接注入限制到一个候选阶段；比较原四层和最细单层，点特征仍可传播此前看到的信息。真实首步检查选择器梯度、各层支持、固定前视和全缺。 |

四个核心方向同级。全局策略先看 clean、有效小目标和距离，再看覆盖压力和误伤。现阶段以可复用配对和作者资产为主要产出。 [r04 方法配对](20261205_methods_r04.md) · [A–E 计划](../NEXT_PHASE_EXECUTION_PLAN.md#四个核心方向与-abc-执行池)
