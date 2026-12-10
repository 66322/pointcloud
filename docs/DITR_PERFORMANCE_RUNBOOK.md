# DITR 性能诊断执行手册

[源码审查与实验设计](research/ditr_performance_20261202.md) · [授权维护操作](PHASE4_MAINTENANCE_RUNBOOK.md) · [Gate 冻结协议核查](research/ditr_maintenance_20261202.md) · [结果模板](archive/RECORD_TEMPLATE.md#ditr-性能诊断记录)

## 读取冻结版本和确认工具

仅做版本核对时，在独立检出执行下列命令。清单比较冻结与当前 checkout 下整个 Python adapter 的文本 SHA-256，同时保留冻结快照声明。它不校验权重内容、数据集或上游工作树，运行时另核实上游 commit、配置和实际参数。

~~~bash
cd /home/jovyan/zzx
git clone https://github.com/66322/pointcloud.git pointcloud_perf
cd /home/jovyan/zzx/pointcloud_perf
conda activate pointcept-torch2.5.0-cu12.4

run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -m pointcloud_lab.throughput --run "$run" --audit-frozen \
  --job EXP-L-RECOVERY__medium_gate_train
nsys --version
nsys profile --help
ncu --version
~~~

版本检查不能确认 CUPTI 事件或 GPU 性能计数器权限。首次短采集以实际回执确认。Nsight Systems 采用命令启动的进程树 CUDA/NVTX/OS runtime trace，关闭 CPU 样本和全机上下文切换，使用 CUDA Profiler API 开关窗口。GPU 设备统计只读物理 0、1，CUDA 子进程通过所选物理卡的 UUID 仅暴露该卡。 [NVIDIA Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

## 维护前的上游 DITR 来源检查

使用冻结 Gate 的派发路径做只读预检。判定基于完整提交 `f66d1dadb82e97ded7750567a043e4783305b01c`、已跟踪文件、索引状态和 Pointcept 模块入口。该检查放行已识别的 `_eval/`、`_logs/`、`_weights/`、`core`、`hub/` 等运行产物。源码改动或未审查的影子文件会拦截诊断。诊断子进程隔离旧 bytecode 缓存，核对实际加载的 Pointcept 文件均来自审核过的工作树。运行回执记录配置文件 SHA-256、兼容 checkpoint 的冻结真实路径及文件身份，并在子进程加载前复核。有需要时在预检增加 `--hash-weight` 单独生成权重 SHA-256。

~~~bash
job=EXP-L-RECOVERY__medium_gate_train
python -B -m pointcloud_lab.throughput --run "$run" --job "$job" --audit-upstream
~~~

若原上游工作树有已跟踪改动或审计无法确认来源，可从原 repo 对象只读克隆到独立目录，检出同一 commit，再复查。该选项只替换上游源码根目录，继续使用原 Gate 配置、权重、数据和 Hugging Face 缓存。原工作树和运行产物均保留。

~~~bash
original=/home/jovyan/zzx/pointcloud_repro/DITR
isolated=/home/jovyan/zzx/DITR_diagnostics_f66d1da
git clone --no-local --no-checkout "$original" "$isolated"
git -C "$isolated" checkout --detach f66d1dadb82e97ded7750567a043e4783305b01c
python -B -m pointcloud_lab.throughput --run "$run" --job "$job" \
  --audit-upstream --upstream-root "$isolated"
~~~

使用独立上游时，每条诊断命令附加 `--upstream-root "$isolated"`，整组固定同一来源。

## 独立训练短窗

以下命令供后续获得授权并已有匹配的维护确认后执行，每条等上一条终态再启动。Phase 4 全部终态时可省略维护参数。启动器在两层锁内确认原队列已停止派发、两个物理 GPU 空闲。实验目录均在独立检出，诊断对原队列只读。配对固定同一张物理 GPU。Gate 保留原始兼容初始化、训练 epoch 和 OneCycle 更新预算，短试验在第 1 个 epoch 内停止。默认按 loader 实效回执、资源派发设置、任务协议的顺序取得 workers/prefetch，并核验新 DataLoader 参数。稳定模式保留正常日志节奏，禁用遗留 CUDA Event 明细，采用无训练权重保存的短窗。

~~~bash
job=EXP-L-RECOVERY__medium_gate_train
# maint 来自授权维护手册中的确认回执。
bash scripts/start_throughput.sh "$run" ditr_gate_throughput_r01 \
  --maintenance-id "$maint" --job "$job" --gpu 0 --mode throughput --warmup-steps 40 --steps 120
bash scripts/start_throughput.sh "$run" ditr_gate_modules_r01 \
  --maintenance-id "$maint" --job "$job" --gpu 0 --mode modules --warmup-steps 40 --steps 20
bash scripts/start_throughput.sh "$run" ditr_gate_nsys_r01 \
  --maintenance-id "$maint" --job "$job" --gpu 0 --mode nsys --warmup-steps 40 --steps 20
# 需要进一步确认算子或动态形状时执行。
bash scripts/start_throughput.sh "$run" ditr_gate_torch_r01 \
  --maintenance-id "$maint" --job "$job" --gpu 0 --mode torch --warmup-steps 40 --steps 5
~~~

`protocol_comparison.json` 登记冻结配置、实效 loader 来源和显式覆盖。用户已从实际 experiment.json 和派发回执确认 Gate 为 10 epochs、Batch 6、workers 16、prefetch 2、seed 20261101、AMP、pin memory、persistent workers、无训练解码缓存和 Torch 2.5.1+cu124。按上述命令自动沿用这些设置，首轮省略 workers 4 对照。Phase 4 的 Gate 长训窗口另列为历史观测。有了匹配的独立 checkout 基线，再从同一起点、同卡、同 protocol 比较一个实测支持的改动。

同 GPU 和协议按顺序测 Center Select 时改用 `EXP-L-RECOVERY__medium_center_select_train` 和新输出 ID。`--record-shapes` 用于确认动态形状，单独开短 PyTorch 窗。普通吞吐以 120–200 步测量。阶段、PyTorch 或 Nsight 窗限 5–20 步。20 步窗会覆盖一次原正常日志同步，较短窗口的退出日志同步独立标识。多层 module 采集有额外开销。`--checkpoint-probe` 可选加入训练 `modules` 并重设输出 ID。它在窗口后按训练原保存函数原子写一次临时组合 checkpoint，计 wall 和字节后清除。需要为 checkpoint 临时文件留足空间。断点恢复验证另走真实恢复流程。

## 独立 TTA 评测

后续单独登记评测时使用冻结运行登记的 nuScenes 验证 token 顺序，默认取前 40 个预热帧和后续指定帧。在维护窗口运行时同样为每条命令加 `--maintenance-id "$maint"`。帧内保留原 TTA、全部 fragments、原始点顺序和原始 DITR 兼容权重。独立评测复用流式 TTA 混淆矩阵，记录原始点、重复进入模型的点、fragment 和缓存命中，不生成密集预测或校准分片。已有完整验证如需评估其写盘成本，读取同版本常规 tester 的 `runtime.json`，或单独登记并跑同 token、权重、TTA 的原始 tester 配对。无 TTA 部署口径仍用 `inference_profile.py`。

~~~bash
tokens="$run/tokens.json"
bash scripts/start_throughput.sh "$run" ditr_tta_throughput_r01 \
  --eval-tokens "$tokens" --gpu 0 --mode throughput --warmup-steps 40 --steps 120
bash scripts/start_throughput.sh "$run" ditr_tta_modules_r01 \
  --eval-tokens "$tokens" --gpu 0 --mode modules --warmup-steps 40 --steps 5
bash scripts/start_throughput.sh "$run" ditr_tta_torch_r01 \
  --eval-tokens "$tokens" --gpu 0 --mode torch --warmup-steps 40 --steps 5
bash scripts/start_throughput.sh "$run" ditr_tta_nsys_r01 \
  --eval-tokens "$tokens" --gpu 0 --mode nsys --warmup-steps 40 --steps 5
~~~

图像复用对照仅给第二次评测增加 `--no-image-cache` 并换输出 ID。保持相同 token 序列和 TTA，用原始点预测一致性与完整验证指标判断等价。采集窗口以完整帧为单位，单帧可能包含许多 forward。PyTorch 原始 trace 与 Nsight 捕获文件均受每文件 128 MiB 限制。报告过大时保留可用的算子汇总或失败回执，缩短到 5 个完整帧/训练步或换用模块统计。

## 读报告与收敛假设

- `trial.json` 登记 Git、冻结差异、路径配置指纹、初始化和物理 GPU。`training/loader.json` 记录实际 workers、prefetch、pin 和 NumPy 传输。`evaluation/provenance.json` 记录 I/O、缓存、增强、权重及数据版本。确认 upstream、配置、权重、token 顺序、seed、实效 Batch 和成功更新后再成对比较。
- `summary.json` 含有效吞吐、host P50/P95、采样资源和 allocator 峰值。训练每步 host elapsed 反映提交与已有阻塞，稳定吞吐按首尾同步的整窗 wall 计算，后者含最终 GPU 排空。评测以完成当前帧的 D2H 和混淆更新计。利用率为 5 秒间隔点采样，极短窗可没有资源样本。缺值留空。
- 子目录 `performance.json` 的 `rows` 保留输入点数、阶段的流内合计及每步耗时。按场景点数、fragment 数、各层点数分位复核尾延迟。模块 stats 报调用数、平均、P50、P95、最大值和峰值显存。CUDA Event 区间含默认/当前流等待和 launch 空隙，按嵌套同流子区间计算独占。不同流的重叠由时间线判断。CPU wall、流事件、worker CPU 时间各自解释。分模块显存是该范围内 PyTorch allocator 的全进程高水位，嵌套值不可累加。并行 worker 的 raw read 与预处理耗时也不可累加作为每步等待。
- PyTorch Profiler 表列自耗时与关注算子，查看 `aten::item`、标量拷贝、sort/unique、scatter/gather、稀疏卷积、FlashAttention、GEMM。按 NVTX 分阶段将 Nsight 的 CUDA API 调用和 GPU kernel 时间线对齐，比较主机 launch 间隔、GPU 空窗、每 20 步日志和 AMP 前后读取。短期统计优先保存可审查的小 JSON。`nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,nvtx_sum PATH_TO_REPORT` 可生成轻量聚合，新生成的 sqlite 等留独立运行目录。 [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) · [NVIDIA Nsight Systems 指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- 仅在明确热点后安排 NCU，也沿用项目锁和单卡 UUID 的隔离启动。按已定位 NVTX 范围和代表 kernel 名设置 `--target-processes application-only`、`--kernel-name` 和 `--launch-count 1`，先取所需小节。权限失败登记回执，停在 Systems/PyTorch 证据。NCU replay 数据独立登记。 [NVIDIA Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)

## 优化后的检查

1. 用相同 initialization、样本 ID、seed 和 epoch，验证 collate 后输入、增强图像、采样索引和标签原始顺序。视觉复用逐帧检查确实交给 encoder 的增强后图像及 dtype、autocast、模型状态，度量缓存比较与传输代价。
2. 对齐同一批的 logits、Loss、未缩放梯度、梯度裁剪值和参数更新。数值误差阈值从同硬件同实现的重复波动设定，记录最大绝对/相对误差、非有限值及稀疏索引差异。
3. 另开验证进程在已知尝试步注入 AMP overflow，同时覆盖一次正常增长，比较成功/失败标志、scale、更新计数及 OneCycle 实际 LR。相同恢复点保存和恢复模型、optimizer、scaler、scheduler、采样位置、Python/NumPy/Torch/CUDA 及相机随机状态，比较不中断和恢复后的若干真实更新。
4. 在相同完整 nuScenes 验证集、TTA、相机、权重和类别汇总口径比较原始点预测、混淆矩阵、mIoU 和逐类差值。普通稳态吞吐单独复测。在单变量证据、更新正确性和精度都齐全时决定是否采用。
