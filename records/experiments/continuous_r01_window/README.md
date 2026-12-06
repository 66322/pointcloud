# continuous_r01_window：官方基线、点云增强、自主融合与数值诊断

证据：main `8c1da8e`；北京时间 2026-12-05 15:01:13 队列观察、15:06:49 指标补充，不是实时状态。执行快照 a08b953，部分回执另记 lab_git=c0cdabe dirty、上游 f66d1da dirty，保留来源差异。 [29项终态及任务列表](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/progress.json) · [单项回执](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/) · [九项评测指标](../../analyses/continuous_r01_window_metrics_20261205_070649_791366_UTC.json) · [实验总表](../../../docs/EXPERIMENT_MASTER.md)

## 1. 做了什么实验，为什么做

| 研究组 | 目的 | 具体方法与对照 | 实际状态 |
|---|---|---|---|
| 官方PTv3 | 验证公开基线、评测环境和充分训练参照 | 作者权重 vs 单卡随机50轮，同一官方6019帧10 TTA | 资格、作者评测和训练完成；自训TTA当时运行 |
| B33/B34 | 点云几何和边界增强是否有效 | 随机纯点PTv3 vs 绝对/相对几何增强、边界增强 | 四组两轮训评完成 |
| Autonomy A | 实时图像辅助的整体价值与缺图退化 | 随机点骨干+冻结预训练DINOv2-L与融合结构 vs 纯点参照；同一A权重五种相机条件 | 训练、四条件完成；none当时运行 |
| 有效池化 | 旧CSR是否产生非有限数值 | Control、Valid Pool legacy CSR、Valid Both legacy CSR 同输入首步 | Control通过，旧CSR两臂失败 |
| 无效视觉 | 原路径与当前路径的代表输入执行资格 | B12 Dynamic、B13 Min Pool 3×3、B14 Semantic Only、B23 Valid Mean、B23 Attention 各旧/当前一对 | 十项 completed；不直接解除74项风险 |

58项：27完成（6训9评12 GPU诊断）、2失败（诊断）、2运行（评测）、27等待（7训20评）。原Phase4另计。

## 2. 官方基线独立协议

| 轨道 | mIoU% | mAcc% | OA% | 评价 |
|---|---:|---:|---:|---|
| 论文公布 | 80.30 | — | — | 外部参照 |
| 作者权重本机 | 80.31 | 87.24 | 94.63 | 完整6019帧、10 TTA |
| 本机50轮最佳普通验证 | 78.17 | 85.12 | 94.13 | 用户12-05 14:53日志，非精简指标原件 |
| 本机最佳权重完整TTA | — | — | — | 当时运行，待回执 |

单H800 Batch12、seed28024989、50轮、117155有效更新；训练队列墙钟约18h28m，作者复评约6h48m。参数46159312，八批资格检查7次有效更新。作者复评匹配公开值，不等于单卡训练完全复现多卡。78.17与80.31评测协议不同，不直接判定差距。 [作者](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__author.json) · [训练](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__train.json) · [资格](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__probe.json)

## 3. 项目内部实验结果

四组纯点及A：seed20261101、Batch6、2轮、9376次尝试、56256训练样本。点骨干随机初始化；A额外冻结预训练视觉骨干，训练相机dropout调用0次。评测6019帧、同帧序SHA、1组增强、最终权重。纯点不输入RGB（读取相机元数据供参考分层）。与官方50轮及历史继承DITR权重微调分开。

| 方法 / 回执 | mIoU% | mAcc% | OA% | 相对纯点 pp |
|---|---:|---:|---:|---:|
| [纯点 PTv3](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__b9_fresh_lidar_point_only.json) | 62.99 | 78.83 | 92.14 | +0.00 |
| [B33 Absolute](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__ptv3_b33_absolute_point_only.json) | 63.25 | 78.94 | 92.18 | +0.26 |
| [B33 Relative](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__ptv3_b33_relative_point_only.json) | 62.89 | 78.84 | 92.18 | -0.10 |
| [B34 Boundary](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B34-PTV3__ptv3_b34_boundary_point_only.json) | 63.04 | 78.85 | 92.18 | +0.04 |
| [Autonomy A 六路](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_clean.json) | 79.43 | 88.09 | 93.97 | +16.44 |
| [Autonomy A 三路](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_triple_a.json) | 64.53 | 71.15 | 91.16 | +1.54 |
| [Autonomy A 随机一路](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_random_one.json) | 42.89 | 47.77 | 86.77 | -20.11 |
| [Autonomy A 前视一路](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_only_front.json) | 39.38 | 44.29 | 85.97 | -23.61 |
| Autonomy A 全缺图 | — | — | — | — |

### 3.1 点云分支分析及代价

| 方法 | 参数量 | 有效更新 | 训练调用墙钟 min | 评测墙钟 s |
|---|---:|---:|---:|---:|
| 纯点 | 46159312 | 9370 | 41.52 | 3002.58 |
| Absolute | 46161584 | 9370 | 40.13 | 3006.26 |
| Relative | 46161584 | 9371 | 40.73 | 3026.72 |
| Boundary | 46159312 | 9370 | 64.87 | 2994.44 |

Absolute +0.2590pp，增2272参数（约0.0049%）；Relative -0.0999pp；Boundary +0.0414pp，训练墙钟约+56%。三臂均改善卡车、拖车，但行人、交通锥下降，可能与几何尺度有关，需专项检验。短训单种子不足以证明稳定优势，不以单次墙钟称加速。B34需检验边界收益。四个纯点原summary超过2MB；补充文件已有总体逐类，固定参考分层尚未抽出，先从原件补提取，不重评。

### 3.2 全16类及增量

纯点、A为IoU%；其余列为相对纯点的百分点差值。
| 类别 | 纯点 | Absolute Δ | Relative Δ | Boundary Δ | A六路 | A Δ |
|---|---:|---:|---:|---:|---:|---:|
| barrier | 71.20 | +0.23 | +0.09 | -0.41 | 76.91 | +5.71 |
| bicycle | 5.08 | +0.16 | +0.21 | -0.17 | 60.86 | +55.78 |
| bus | 80.11 | -0.05 | -0.04 | -0.47 | 94.63 | +14.53 |
| car | 86.69 | +0.22 | +0.62 | +0.23 | 93.17 | +6.48 |
| construction_vehicle | 23.94 | +0.26 | -0.17 | +0.65 | 55.31 | +31.36 |
| motorcycle | 46.14 | +0.90 | -2.46 | -1.61 | 88.58 | +42.43 |
| pedestrian | 66.42 | -0.82 | -0.88 | -1.08 | 79.30 | +12.88 |
| traffic_cone | 48.91 | -0.80 | -1.65 | -0.87 | 69.65 | +20.74 |
| trailer | 38.01 | +2.38 | +0.92 | +1.76 | 68.30 | +30.29 |
| truck | 65.00 | +1.85 | +1.39 | +1.74 | 84.77 | +19.77 |
| driveable_surface | 95.23 | -0.03 | -0.06 | +0.04 | 95.95 | +0.72 |
| other_flat | 64.60 | -0.05 | +0.44 | +0.74 | 75.12 | +10.52 |
| sidewalk | 69.22 | -0.12 | -0.10 | +0.24 | 73.66 | +4.44 |
| terrain | 73.69 | -0.06 | +0.06 | +0.05 | 76.64 | +2.95 |
| manmade | 87.28 | +0.02 | -0.02 | -0.07 | 89.92 | +2.64 |
| vegetation | 86.38 | +0.04 | +0.05 | -0.09 | 88.17 | +1.79 |

### 3.3 自主网络：覆盖、盲区、远距

A正常输入整体+16.44pp，16类均正向，尤其自行车、摩托车、工程车辆、拖车。增益包含预训练视觉与融合架构整体贡献，不是单模块因果效果；纯点仅2轮，充分训练差距可能变化。三路比纯点高1.54pp，随机一路、前视一路分别低20.11/23.61pp。A未进行相机dropout训练，需同结构训练增强和独立后备路径对照。

| 输入 | 全原始点覆盖% | 有效标签点覆盖% | 固定六路盲区mIoU% | <20m | 20–40m | ≥40m | 边界 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Autonomy A 六路 | 55.57 | 76.96 | 71.93 | 82.25 | 63.54 | 36.61 | 74.55 |
| Autonomy A 三路 | 29.21 | 40.45 | 65.22 | 66.83 | 45.31 | 27.43 | 60.84 |
| Autonomy A 随机一路 | 10.02 | 13.87 | 44.53 | 44.23 | 28.72 | 17.30 | 39.33 |
| Autonomy A 前视一路 | 8.08 | 11.20 | 34.38 | 39.18 | 34.59 | 22.09 | 33.69 |

分母：208978400原始点、150248550有效标签点。覆盖为原图正深度视锥机会，未排除遮挡。固定六路盲区同为34610789有效点，其他区域相机减少也会影响该组，支持进一步研究跨点传播与视觉依赖，不直接证明某层污染。远距退化还可能来自点密度、类别、视觉分辨率和对应误差。

## 4. 失败与诊断

[Control](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE1-DIAG-05__control.json) 有限loss且1次有效更新。[旧Valid Pool](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE1-DIAG-05__valid_pool_legacy_csr.json)、[旧Valid Both](../../server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE1-DIAG-05__valid_both_legacy_csr.json) 同输入首步前向非有限，首次记录边界 backbone.dec.dec3.up.proj_image_feat.1，未正常反向/更新。旧CSR对照失败不是新实现失败。B12旧/当前首步与覆盖通过，其他四对completed，完整边界统计尚待逐项深审。c17e194完整部署对象待核验，74个冻结风险ID分别决定复用、同权补评或补训。

## 5. 科研判断与下一步

优先补齐纯点分层、A none、官方scratch十TTA；复用父权重，不重复有效实验。分析A/B/C、同结构缺失训练及可靠传播；B33保留候选，B34按边界证据判断。对单次小差异不提前淘汰或宣布创新。LitePT、AnchorUp、FreqFusion、PMM父权重、SemanticSTF资源待就绪；PR3 r03/r04/VINO真实H800未取得。原PR2活动控制器和冻结队列保持不变，新增计划只在已授权自然边界接续。
