# R08 VINO（2026-11 预印本）— 2D 蒸馏前后两个发布阶段的下游复现

**性质**：论文下游复现（只复用两个发布权重；**基础模型全量预训练代码未公开，不重做**）。
**用途**：直接比较「无 2D 蒸馏」与「有 2D 蒸馏」两个阶段在 nuScenes 纯点下游的差别。

## 1 来源与固定版本（已联网核实）

| 项 | 值 |
|---|---|
| 仓库 | <https://github.com/AdrianKruse/VINO> |
| 固定 commit | `16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2`（唯一提交 "Add the VINO code"） |
| 上游 | Volt `8dcd608a…`；Pointcept `04a0232b…`（README 声明） |
| 代码许可 | MIT |
| 权重许可 | Waymo Dataset License **非商业**（HF LICENSE.md）→ 只作科研，不商用/不再分发 |
| 权重 | HF `adrkruse/VINO`：`vino_outdoor_stage1.pth`（2D 蒸馏前）、`vino_outdoor_stage2.pth`（蒸馏后）；[12 月 23 日资源清单](../../../records/server_uploads/resources/20261223/README.md)已登记两份文件各 343,119,145 字节。阶段身份、指纹与可加载性待核 |
| 入口 | `sh scripts/train.sh -g 4 -d nuscenes -c <semseg-vino-lin\|semseg-vino-ft> -n <name> -w <stage 权重>`；评测 `sh scripts/test.sh -g 4 -d nuscenes -n <name>` |

## 2 协议（来自官方配置，逐项核实见 `protocol.json`）

| 阶段 | 配置 | 轮数语义 | 全局 batch | 优化器 / LR / WD | 说明 |
|---|---|---|---|---|---|
| s1_lin | `configs/nuscenes/semseg-vino-lin.py` | epoch 5 / eval_epoch 1 | 4 | AdamW 0.002 / 0.005 | 冻结 backbone，只训 seg_head（2304→16）；`-w stage1` |
| s2_lin | 同上 | 同上 | 4 | 同上 | 只换 `-w stage2`（对照 76.7 → 80.6） |
| s1_ft | `configs/nuscenes/semseg-vino-ft.py` | epoch 3 / eval_epoch 1 | 16 | AdamW 0.001，backbone 组 0.00005，WD 0.1 | 全量微调（backbone+up_mlp+seg_head）；`-w stage1` |
| s2_ft | 同上 | 同上 | 16 | 同上 | 只换 `-w stage2` |

**引擎语义（必须保留，不能改数字后声称等量）**：`engines/defaults.py:122` `cfg.data.train.loop = cfg.epoch // cfg.eval_epoch`，`train.py:135` `max_epoch = cfg.eval_epoch` → 外层轮数 = eval_epoch，每层数据重复 `epoch/eval_epoch` 遍；`total_steps = len(train_loader) * eval_epoch // gradient_accumulation_steps`。改 `eval_epoch` 会同时改变外层轮数与数据重复，**默认不动**。

**输入核对（12 月 25 日）。** 按[固定版本数据类](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/pointcept/datasets/nuscenes.py#L21-L91)，`sweeps=10` 用于索引文件名，这条下游路径读取单帧激光点和标注。[线性探测](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/configs/nuscenes/semseg-vino-lin.py#L84-L103)和[微调](https://github.com/AdrianKruse/VINO/blob/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2/configs/nuscenes/semseg-vino-ft.py)都以强度和法向外积的六个独立分量作为七通道特征，没有输入相机颜色。详见[本地协议](protocol.json)和[阶段比较](../../../docs/EXPERIMENT_PROPOSALS.md#repro-1225)。

## 3 阶段依赖

```
s1_lin ──┐
s2_lin ──┤ 互不依赖，可并行
s1_ft  ──┤
s2_ft  ──┘
权重（stage1/stage2）→ 四个阶段；数据准备（nuScenes + panoptic + 10sweeps info）→ 全部
```

## 4 命令（服务器，工作目录 `full_training`）

```bash
export VINO_REPO=/home/jovyan/zzx/VINO
export WEIGHTS_DIR=/home/jovyan/zzx/vino_weights
export NUSCENES_DATA=/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR   # 与 R02 共用，需核 panoptic/10sweeps
export WORK=runs/R08_vino
bash reproduction/R08_vino/run.sh prepare
bash reproduction/R08_vino/run.sh train s1_lin
bash reproduction/R08_vino/run.sh train s2_lin
bash reproduction/R08_vino/run.sh train s1_ft
bash reproduction/R08_vino/run.sh train s2_ft
bash reproduction/R08_vino/run.sh eval s1_lin
bash reproduction/R08_vino/run.sh status
```

适配差异：作者 4 卡（lin 每卡 1、ft 每卡 4）；两卡时保持全局 batch 需每卡 2/8 或梯度累积，**必须记录实际有效更新数**（`protocol.json.budget` 给出按配置推算的步数，供 `prepare.py` 对照）。不擅自加 TTA；作者 `test.sh` 的评测口径即为本复现口径。

## 5 逐轮记录与诊断

- `collect.py` 把官方 `train.log` 解析为 `metrics.csv`：epoch、train_loss、lr、`Val result: mIoU/mAcc/allAcc`、逐类 IoU（`Class_i`）。**官方日志精确格式本轮未核实**：首次训练后若解析失败，按真实日志修正则并更新本 README；`--self-check` 用合成行验证当前正则。
- 专项（计划 §2 R08）：Stage2−Stage1 的逐类、距离、边界、固定前视与六路覆盖外差；线性探测 vs 微调收益；冻结特征相似度与混淆矩阵。结论**只能归因于两个发布阶段的整体差别**，不证明某个内部蒸馏损失。
- 公共诊断（16 类、原点、分层、覆盖、场景矩阵）在自训权重产出后由项目评测器补做；**本包不重复实现**，在 `protocol.json.queue` 中登记。

## 6 阻塞（`protocol.json.blockers`）

1. 基础模型全量预训练不可重做（代码未公开，按计划不安排）。
2. 优先核对已有权重的阶段身份、指纹和加载结果。相同大小不足以证明两个阶段可互换。
3. nuScenes panoptic 标注与 10sweeps info 未在服务器核实（缺则 dataset 直接报错）。
4. 非商业许可：只科研使用。

## 7 本机已验证 / 未验证

- 已验证：`prepare.py --dry-run`；`collect.py --self-check`；`py_compile`；`bash -n run.sh`；protocol 中配置值与源码行号来自联网读取的 commit（见 `protocol.json.verified`）。
- 未验证：H800/两卡下的真实训练与耗时、日志真实格式、权重 SHA、panoptic/10sweeps 数据可用性、`test.sh` 评测输出格式。
