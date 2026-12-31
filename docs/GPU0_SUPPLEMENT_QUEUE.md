# GPU 0 补充队列

这份队列用于服务器上当前 Gemini GPU 0 队列的后续切换。整理期间不要停止正在运行的旧队列。`plan`、`status` 和 `check` 只读，不启动训练，也不改旧状态文件。

## 已排除的重复实验

以下结果已有完整实验记录，队列不会重新训练。

- `S2_01_NATIVE_LITEPT_S_PURE_50EP`
- `S2_02_NATIVE_LITEPT_STAR_PURE_50EP`
- `S3_01_LITEPT_DITR_BASE_ADAPTER_50EP`

## 新增的 E02+

Gemini 最新提交 `0849dce9cf2c8b8d8b7275ffd439fd059c5f1242b` 实际落地了四组 E02+ 配置。Codex 队列保留了这些配置和 AB1 修正。

1. `E02P_ab1_grad_isolation_50ep`。关闭未训练纯图像头的可靠性评分，验证梯度隔离对融合的影响。
2. `E02P_ab2_multiview_boundary_50ep`。加入多视角边界约束。
3. `E02P_ab3_blind_diffusion_50ep`。在边界约束上加入盲区表面传播。
4. `E02P_full_multiview_50ep`。启用完整多视角、盲区传播、反事实门控和 V2P 蒸馏。

四组均为 50 轮、batch 12、训练 workers 16、验证 workers 8。它们保持 Gemini 原启动脚本的 `WARMSTART=none`，从各自配置的随机初始化开始。跳过已完成的 LitePT 训练不等于把 E02+ 改成 LitePT-S* 热启动实验。

## 关于 Gemini 之前提到的“六个实验”

Gemini 12 月 23 日的总规划还列了 `MM-01`～`MM-06` 六套缺图鲁棒性方案。这六项是研究方案和后续设计方向，不是 `0849dce` 提交中已经全部实现的六个可启动训练入口。它们分别覆盖冻结纯点残差、单向梯度隔离、双模式归一化与模态 LoRA、满视角到缺视角自蒸馏、盲区传播或原型补全，以及硬故障和软故障统一回退。

当前可以直接加入服务器队列的 E02+ 只有上面的四个配置。旧队列中的 `S6_01` 是已经落地的相机失效自蒸馏实验，和 MM-01～MM-06 的规划编号也不是一一对应关系。没有对应训练脚本、配置和输出契约的方案不会被虚构加入队列，避免出现“队列显示已安排、实际无法运行”的情况。

## 后续旧任务

切换计划会重新读取服务器产物，复用已完成子步骤，只重开未完成或历史跳过的任务。

- S6_01 先从最近有效断点续跑。若训练已完成，只补缺失的正常、仅前向和零相机评测。
- S2_03、S2_04、S2_05 重新做资源和官方代码预检，再补跑未完成阶段。
- `PREP_08` 用真实 SAM2 权重生成 28,130 帧训练轮廓缓存。
- S3_02、S3_03、S4_01、S4_02、S5_01、S5_02 等待 SAM2 缓存后按依赖执行。
- S6_02 至 S6_05 保留原配置，S7 条件消融暂不加入。

## 服务器命令

先在服务器创建 Codex 工作树并固定到发布提交。下面命令只获取代码，不会停止旧训练。

```bash
P=/home/jovyan/zzx/pointcloud
OLD="$P/runs/checkouts/gemini_gpu0_46c1370"
NEW="$P/runs/checkouts/codex_gpu0_supplement_9652cc9"
RUN="$P/runs/gemini_gpu0_next_stage_20261228_r02"
PY=/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4/bin/python

cd "$P"
git fetch --quiet origin codex
git cat-file -e 9652cc94b02a1454ad0e2538455da40f2cae1bdf^{commit}
mkdir -p "$P/runs/checkouts"
if [ -e "$NEW" ]; then
  test "$(git -C "$NEW" rev-parse --show-toplevel)" = "$NEW"
  test "$(git -C "$NEW" rev-parse HEAD)" = "9652cc94b02a1454ad0e2538455da40f2cae1bdf"
else
  git worktree add --detach "$NEW" 9652cc94b02a1454ad0e2538455da40f2cae1bdf
fi
```

现在可以执行只读预览和预检。旧训练仍在运行时，`check` 会显示正在运行，并延后读取 S6_01 的活动断点。

```bash
"$PY" -B "$NEW/scripts/gpu0_supplement.py" plan \
  --project "$P" --old "$OLD" --run-root "$RUN"

"$PY" -B "$NEW/scripts/gpu0_supplement.py" check \
  --project "$P" --old "$OLD" --run-root "$RUN"
```

看到缺少路径、权重、SAM2 缓存或官方依赖时，先按输出处理。`check` 返回 1 只表示发现待处理项，仍不会启动训练。

等决定切换并确认旧 GPU 0 进程已停止后，再运行 `run`。它会重新做 CPU 预检、GPU 小批实测，然后写入独立的补充队列并启动串行任务。切换前不要执行这条命令。

```bash
"$PY" -B "$NEW/scripts/gpu0_supplement.py" run \
  --project "$P" --old "$OLD" --run-root "$RUN"
```

若只想在正式切换前做 GPU 小批实测，可在旧进程停止后使用 `probe`。`run` 本身也会执行同样的实测。
