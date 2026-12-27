# STATUS — GPU 0 独立审查分支（2026-12-27）

**暂缓启动整队。** [审查结果与 21 项任务清单](audits/GPU0_REVIEW_20261227.md)对应 `gemini@b7a40e6`。已复现评测失败被算作完成、固定视野分区不一致、窗口受批内其他帧影响、教师状态缺失等问题。原分支和服务器未改变。

上次终端记录显示 E02 训练进度达到 50/50，最佳权重正常六路单次终评在统计汇总时报错。先在服务器项目根目录用 [单项工具](../scripts/e02_best_only.py) 默认只读核对逐轮显存和完成回执。只有显式指定 `--eval` 才执行该项补评，输出独立保存。缺少真实终评回执，尚无 E02 最终成绩。修复副本和审查结论待独立复检。

## 被审查版本的原交付说明（以下各项性能和完整性声明待实测）

> 基线：保持 `gemini` 分支独立演进（遵循 `AGENTS.md`，未合并其他 AI 工作分支或修改 `main`），已只读拉通核查远端 `origin/codex-e01-analysis-20261225`（PR #13《下一阶段完整实验计划》、E01 九项终评与 E02 第 38/50 轮中断状态）及本地 2026-12-26 方案评议文档。**本轮仅在 `gemini` 分支交付完整可执行代码、队列配置与本地自检回归测试，未自动连接服务器、未自动启动训练、未伪造任何实验指标。**

## 2026-12-27 本轮核心交付（[full_training/docs/GEMINI_GPU0_COMPLETE_PLAN_20261227.md](../full_training/docs/GEMINI_GPU0_COMPLETE_PLAN_20261227.md)）

围绕《下一阶段完整实验计划》第一至第七阶段全部实验设计，完成深度多模块协同代码落地与物理 **`GPU 0`（80GB H100/H800）** 单卡资源规划：

1. **高吞吐数据加载与 GPU 0 极速验证底座**（[`full_training/experiments/next_stage/runtime/`](../full_training/experiments/next_stage/runtime/)）：
   - 以 `LEARNING_LUT[256]` C 数组映射、OpenCV `IMREAD_REDUCED_COLOR_2` 半尺度 SIMD JPEG 解码、纯矩阵向量化相机坐标与 `K_scaled` 变换（输出真实相机系深度 `Z_cam` 与归一化前四通道原图物理活性图 `image_vitality`）消除历史 CPU/GIL 卡顿；
   - `CUDAPrefetcher` 独立 CUDA 侧流异步 H2D 预取 + `forkserver` 持久工作进程 + `MultiLayerFrozenDINOv2` 仅打包有效相机单次前向提取 12/18/24 多层高低频特征（自动排除于 `state_dict` 之外）；
   - `GPUBincountSliceEvaluator` 纯 GPU `torch.bincount` 一次统计全部有效原始点 14 维切片、150 场景分值与同点四象限转换（`keep_right / wrong_to_right / right_to_wrong / keep_wrong`），彻底消除历史每轮 20–35 分钟 0% GPU 验证停顿。
2. **第一、二阶段分析与新一代点云骨干单卡适配**：
   - 阶段一 E02/E01 同点四象限转换与距离/边界/盲区细粒度归因器（[`stage1_analysis/e02_and_baseline_audit.py`](../full_training/experiments/next_stage/stage1_analysis/e02_and_baseline_audit.py)）；
   - 多尺度单次重排 `BatchedPointROPEWindowBlock`（支持 3D 与 4D `Time-PointROPE`）及 `LitePT-S / LitePT-S* / Asym-D3` 骨干（[`common/litept_backbone.py`](../full_training/experiments/next_stage/common/litept_backbone.py)、[`stage2_backbones/`](../full_training/experiments/next_stage/stage2_backbones/)）；
   - `R01_litept`（新增 `train-star/eval-star`）、`R08_vino`（`V1–V4` + 25 cm 体块原点偏移翻转审计）、`R07_utonia`（`U1–U6` 单卡 `micro_bs=16 × grad_accum=4` 等效 `Global BS=64` + 修复 `collect.py` 指标解析）全部适配物理 `GPU 0` 单卡执行。
3. **严格真实离线 SAM2 轮廓缓存与第三、四阶段两套核心改进网络**：
   - 离线 SAM2 物体轮廓与实例边界提取流水线（[`sam2_contours/extract_sam2_cache.py`](../full_training/experiments/next_stage/sam2_contours/extract_sam2_cache.py)）：三维深度连续前景簇种子驱动 + 双峰深度不连续面自动切分；**严格要求真实 SAM2 权重/缓存，缺失时预检显式报告并由队列自动跳过 SAM2 依赖项，绝不静默伪造轮廓**；
   - **第一套核心模型（阶段三，`S3-Region-SAM2-Full`）**（[`stage3_litept_region_ditr/`](../full_training/experiments/next_stage/stage3_litept_region_ditr/)）：`LitePT-S` + `(fx, fy, Z_cam)` 自适应 9 候选区域匹配 + `1×3` 斜坡安全 Z-buffer 遮挡惩罚 + 多视角仲裁与 `Null` 图像拒绝令牌 + 4 层 `FiLM` 融合与纯点安全残差 + 5 项协同损失，配套 6 种受控跨尺度阻断/盲区传播评测器；
   - **第二套核心模型（阶段四，`S4-PointTeacher`）**（[`stage4_point_teacher_distill/`](../full_training/experiments/next_stage/stage4_point_teacher_distill/)）：`LitePT-S` + SAM2×3D 深度连通同物概率分布 KL 一致性 + 2 层几何关系图与近距难负例对比 + VINO 256 原型在线 EMA 中心化蒸馏；覆盖 `state_dict()` 自动剥离 `_train_only_aux.*`，确保推理 100% 零图像纯点运行。
4. **第五、六阶段五套深度多模块复合拓展网络 + 阶段七条件消融**：
   - [`stage5_6_expansions/`](../full_training/experiments/next_stage/stage5_6_expansions/)：`E5-1`（5 cm 亚体素原始点精修 + 父体素内竞争反池化 + 40 cm 曲面屏障非对称盲区传播）、`E5-2`（`504×896` `<2%` 点驱动稀疏保流形上采样 + SAM2 掩膜内激光锚定反投影虚拟点稠密化 `IPFP`）、`E6-1`（软硬相机失效 `Asym-ConflictGate` + `Dual-Mode LoRA` + 单向梯度阀 + 满→缺视角在线 EMA 自蒸馏，附 `1%/10%` 少标注与永久单前视专训配置）、`E6-2`（`10-Sweep` 激光多帧 + 帧内快门时间同步 + 4D `Time-PointROPE` 动态运动补偿）、`E6-3`（激光深度锚定 `256×256` BEV 道路拓扑桥接 + `Top-20%` 固定预算难例动态精修）；
   - [`stage7_ablations/run_ablations.py`](../full_training/experiments/next_stage/stage7_ablations/run_ablations.py)：完整方案见效后按需触发模块拆解与第二随机种子（`24549501`）复核。
5. **GPU 0 串行容错主队列**（[`gpu0_queue.py`](../full_training/experiments/next_stage/gpu0_queue.py) · [`configs/training/gemini_gpu0_master_queue_20261227.json`](../configs/training/gemini_gpu0_master_queue_20261227.json) · [`scripts/start_gemini_gpu0_queue.sh`](../scripts/start_gemini_gpu0_queue.sh)）：
   - 严格锁定 `GPU 0` 串行推进 21 项有序任务；仅在真实产物依赖处建立 `depends_on`，任一任务预检未就绪或运行失败自动登记原因并跳过，立即启动下一个独立实验。

---

## 历史规划与既有资产追溯

- **2026-12-23 双 H100 单卡满 Batch 50 轮总规划**：[docs/research/h100_50ep_master_plan_20261223/README.md](research/h100_50ep_master_plan_20261223/README.md)
- **Round 1–2 三层机制与历史验证报告**：[06_experiment_and_code_index.md](research/redesign_v2_20261217/06_experiment_and_code_index.md) · [07_local_verification_report.md](research/redesign_v2_20261217/07_local_verification_report.md)
- **固定台账入口**：[实验总表](EXPERIMENTS.md) · [论文复现](REPRODUCTION.md) · [方案入口](EXPERIMENT_PROPOSALS.md) · [深度与过程标准](DEPTH_STANDARD.md)
