# §5.1 图像细节、网格与偏航（large image inference，固定权重）

## 1　研究问题与对应章节

论文主线是"图像辅助点云"。DITR 的图像编码器是**冻结的 DINOv2-L/14**，训练与历史评测都用
378×672 输入（27×48 个 14×14 块）。本组问一个纯推理期的问题：

> **同一份权重、同一批点，直接读入更高分辨率的原图（518×924，37×66 块）保留原始细节，
> 是否比"先把普通分辨率图像放大到同一网格"更好？这种好处在 ±3° 偏航下还在吗？**

对应 [EXPERIMENT_PROPOSALS §5.1「图像细节、网格与偏航」](../../../docs/EXPERIMENT_PROPOSALS.md#image-alignment)。
**无训练、无新权重**：只改推理期图像输入与投影坐标，其余协议全部沿用历史评测
（[§2.2 旧权重推理行](../../../docs/EXPERIMENT_PROPOSALS.md#controls)、[§10.1](../../../docs/EXPERIMENT_PROPOSALS.md#reporting)）。

## 2　三行三列表格（每格一次完整评测）

| 六路输入 | 正常 | −3° | +3° |
|---|---:|---:|---:|
| **A** 原图直接 resize 到 378×672（27×48 块，已有三项，复用不重跑） | [82.320](../../../../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_control_clean.json) | [78.656](../../../../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_yaw_m3.json) | [78.859](../../../../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_yaw_p3.json) |
| **B** 先 378×672，再双三次放大到 518×924（37×66 块） | 待跑 | 待跑 | 待跑 |
| **C** 原图直接 resize 到 518×924（37×66 块） | 待跑 | 待跑 | 待跑 |

**主比较**：正常条件下 **C − B** 的全场 mIoU（原始点混淆矩阵，6019 帧）。
**次比较**：`[(C−B)@yaw_m3 + (C−B)@yaw_p3] / 2 − (C−B)@clean`，两个符号分列，不合并成绝对值。
出处的完整回执路径、未舍入值与任务名写在 `configs/large_image_inference.json` 的
`baseline_scores` / `reuse_weights`。

## 3　协议逐项核对表

| 项 | 值 | 出处 |
|---|---|---|
| 初始化 | **无**（不新建模型、不初始化新参数；只 `load_state_dict(strict=True)` 加载权重的 `state_dict`） | §2.2「旧权重推理」行；AGENTS §4 |
| 权重 | `EXP-L2__seed_20261101_control_train` 末轮 `model_last.pth`（`paired_mixed_14_2ep`，两轮微调） | §2.1「L2 四层融合对照」行；`reuse_weights` |
| 种子 | 20261101（只用于 `set_seed` 与数据顺序，无随机训练） | §2.2「旧权重推理」行；§10.1 第 2 条 |
| 批量 | 1 帧（`batch_size=1`，逐帧 `dataset[i]`） | §2.2「旧权重推理」行 |
| 帧数 | 6019（nuScenes-lidarseg val 全量，不丢难点样本） | §10.1 第 2 条；`validation_frames` |
| 变换 | 单次恒等变换（`test_cfg.aug_transform=[[]]`，无 TTA） | §10.1 第 2 条；`single_transform` |
| 归一化 | 沿用上游 `ImageNormalize` 的 mean/std；B/C 不改归一化 | §5.1 第一条要点；运行时读入并写入 `summary.json` |
| 插值位置 | 两次插值都在**归一化之前**（B 的双三次紧跟 `ImageResize`） | §5.1 第一条要点 |
| patch / 网格 | patch=14；A 为 27×48，B/C 为 37×66（518/14、924/14） | §5.1 表；`patch` / `grid` |
| 坐标口径 | `camera_geometry(xyz, cams 内参按目标比例换算, (518,924), cond)`，在 Image* 变换之后覆盖 | §5.1 第一条要点；`pointcloud_lab/proposal_data.py` 的 [`camera_geometry`](../../../../pointcloud_lab/proposal_data.py#L117-L180) |
| 偏航 | 各相机坐标系绕 y 轴 ±3°（不是固定像素平移）；只改投影坐标，图像不变 | §5 共同起点；`camera_geometry` 的 `ALIGN` |
| 相机 | 六路全开（`CAM_FRONT`/`FRONT_RIGHT`/`BACK_RIGHT`/`BACK`/`BACK_LEFT`/`FRONT_LEFT`） | §5.1 表头「六路输入」 |
| 指标 | 原始点混淆矩阵算 mIoU/mAcc/OA、逐类、距离分层；所有有点的点都参与 | §10.1 第 2、4 条 |
| 训练 | **不训练**，不写新权重，不 `git push` | AGENTS §1、§4；§2.2 |

**两条大图路径的实现落点**（避免误解成两套口径）：

- **C（原图直接到 518×924）**：把上游 `ImageResize` 的 `size` 改成 `[518, 924]`，由上游同一个
  插值核一次重采样完成。`preprocess.direct_resize` 是同一操作的参考实现，只在自检里用来核对
  尺寸、比例和视野，不参与真实评测。
- **B（先 378×672 再双三次到 518×924）**：上游 `ImageResize` 保持 `[378, 672]`，
  紧跟 `LabBicubicUpsample`（`preprocess.bicubic_resize`，PIL 双三次）在**归一化之前**放大。
- **几何（三个变体 + 三个角度）**：`LargeImageReader` 在原始帧上用
  `camera_geometry`（内参按 `目标/原始` 比例换算）算目标分辨率的 `image_coord`/`image_mask` 并暂存，
  `LabLargeImageGeometry` 在最后一个 Image* 变换之后写回，覆盖上游 `ImageResize` 对坐标的任何缩放。
  偏航只改这套投影坐标，图像本身不变。

## 4　与历史编号的关系

- 历史 **B1 高分辨率**（`b1_input_518`、`b1_local_hires_*`）**同时改了训练和推理分辨率**，
  属于 [图像特征上采样](../../../docs/EXPERIMENT_PROPOSALS.md#image) 那一批方法；本实验**只改推理**，
  权重、训练配置、冻结状态都不动。
- `docs/EXPERIMENTS.md` 里 B1 的「旧筛选参照 82.23」是跨协议线索，**不能**当本实验的对照；
  本实验的对照只有上表 A 行的 82.320 / 78.656 / 78.859，以及同批新增的 B 行。
- 历史 Phase/Stage/EXP-L2/B1 编号只作追溯信息，不作为本目录的方法名。

## 5　运行命令（服务器，仓库根目录，只用授权 GPU 0/1）

`configs/paths.local.json` 需要：`ditr_root`（DITR 源码根）、`data_root`（DITR 处理后 nuScenes 根）、
`config`（**378×672 的 DITR 配置**）、`l2_control_weight`（L2 control 末轮权重绝对路径，
运行时可被 `--weight` 覆盖）、`hf_cache`。示例见 `configs/paths.server.example.json`。

```bash
# 0) 本机/服务器都能先跑的纯 CPU 自检（不产科研结论）
bash experiments/image/large_image_inference/run.sh smoke

# 1) 六次真实评测（GPU 0；也可把 [gpu] 换成 1 分到另一张卡）
bash experiments/image/large_image_inference/run.sh sweep 0

#    等价于逐条：
bash experiments/image/large_image_inference/run.sh eval b_upsampled clean  0
bash experiments/image/large_image_inference/run.sh eval b_upsampled yaw_m3 0
bash experiments/image/large_image_inference/run.sh eval b_upsampled yaw_p3 0
bash experiments/image/large_image_inference/run.sh eval c_direct    clean  0
bash experiments/image/large_image_inference/run.sh eval c_direct    yaw_m3 0
bash experiments/image/large_image_inference/run.sh eval c_direct    yaw_p3 0

# 2) 可选：A 行口径自检（要和 82.320 / 78.656 / 78.859 对得上；不替代已有三项）
bash experiments/image/large_image_inference/run.sh a clean 1
```

输出默认写到 `runs/large_image_inference/<variant>_<condition>/eval/`（`OUT_ROOT` 可改）。
直接调用入口时参数见 `python experiments/image/large_image_inference/evaluate.py --help`。

## 6　产物清单

每次评测一个目录 `eval/`：

| 文件 | 内容 |
|---|---|
| `summary.json` | 全场 mIoU/mAcc/OA、逐类 IoU（含 TP/FP/FN/support/union）、`strata`（`range_lt20` / `range_20_40` / `range_ge40`，每层都有逐类，可取 20–40 m 与 ≥40 m 的行人/自行车/交通锥）、`coverage`（投影口径与模型输入口径 + 逐相机）、`diagnostics.mixed_patch`（普通分辨率 27×48 同块异类点，离线诊断）、`timing`（读盘 / 图像编码 / 点网络 / 对应 / 端到端 / 峰值显存）、`image_input`（实际尺寸、网格、归一化 mean/std）、`pipeline_steps`、`weights`（路径、字节数、lab 记录）、`reference`（与 A 行同条件成绩的差） |
| `eval_config.py` | 上游配置 dump（`cfg.dump`），用于核对数据、模型与变换 |
| `status.json` | running / completed / failed 与错误信息 |

跨条件比较（C−B 与偏航对比）不进评测程序，用 summary 直接算：

```bash
python - <<'PY'
import json
root = "runs/large_image_inference"
def m(v, c):
    with open(f"{root}/{v}_{c}/eval/summary.json", encoding="utf-8") as f:
        return json.load(f)["miou_pct"]
d_clean = m("c_direct", "clean") - m("b_upsampled", "clean")
d_m3    = m("c_direct", "yaw_m3") - m("b_upsampled", "yaw_m3")
d_p3    = m("c_direct", "yaw_p3") - m("b_upsampled", "yaw_p3")
print(f"C-B clean={d_clean:+.3f}  yaw_m3={d_m3:+.3f}  yaw_p3={d_p3:+.3f}  "
      f"偏航均值减正常={(d_m3 + d_p3) / 2 - d_clean:+.3f} pp")
PY
```

## 7　本机已验证 / 未验证

本机（Windows，Python 3.13 + torch 2.7.1 CPU）**没有 nuScenes、没有 DITR 源码、没有权重、没有 GPU**，
所以只做了编译与纯 CPU 自检；下面每一项都不是服务器结果。

**已验证**

- `python -m py_compile paths.py preprocess.py evaluate.py smoke.py` 全部通过。
- `python experiments/image/large_image_inference/smoke.py` 通过，输出可核对：
  `[size] a=(378,672) b=(518,924) c=(518,924)`；`[scale] x=0.577500 y=0.575556 (=924/1600, 518/900)`；
  `[grid] baseline=(27,48) target=(37,66) patch=14`；
  `[marker] expected=[693.0, 172.667] b=c=[692.843, 172.398]`（两条大图路径落在同一视野位置）；
  `[yaw-sign] +3deg du=[8.474, 14.506] -3deg du=[-8.474, -13.339]`，
  反算方位角变化 `[3.0, 3.0]° / [-3.0, -3.0]°`（像素位移两侧不对称是 tan 非线性，不是符号错误）；
  轴上点位移 `8.474 = fx_目标×tan(3°)`，离轴点差 `6.03 px` → **不是固定像素平移**；
  `[mask]` 用换算内参投影才保住靠近原始右边缘的点（直接用原生内参配 518×924 会误判为越界）；
  `[transform-b]` 合成图 `(2,378,672,3) → (2,518,924,3)`、坐标乘 `(1.3750, 1.3704)`、网格 `(37,66)`；
  `[transform-geometry]` 写回暂存 `image_coord/image_mask`，尺寸不符时报错。
- 代码层面已把"投影只在 `camera_geometry` 一处实现"固定下来：`evaluate.py` 只负责换算内参、
  指定条件、在 Image* 变换之后覆盖，不另写投影。

**未验证（需服务器核对）**

1. **上游变换链的实际顺序与实现**：本入口假设（a）`ImageResize` 与其它 `Image*` 步骤都在
   `data.test.transform` 里、`ImageNormalize` 在 `ImageResize` 之后（插值先于归一化），
   （b）`ImageResize` 恰好一个且基线尺寸是 `[378, 672]`。不满足时程序显式退出
   （"期望恰好一个 ImageResize" / "Image* 变换不全在 split['transform'] 里" /
   "ImageNormalize 出现在 ImageResize 之前" / "尺寸与登记基线不同" /
   "图像实际尺寸与目标不一致"），不会静默跑错协议。这些分支只在合成配置上验过，
   真实 DITR 配置需服务器确认一次。
2. **`image_coord` / `image_mask` 的覆盖是否被上游接受**：`LabLargeImageGeometry` 覆盖后这两个键
   必须能穿过测试期 `GridSample` 并进入 `Collect`（`configure_image_keys` 已把两键追加到 steps），
   片段里若拿不到会报错。服务器上要确认：片段确实带 (N,6,2)/(N,6)、值域是目标分辨率像素、
   模型收到的就是覆盖后的值。
3. **上游是否已经缩放过坐标**（DITR 的 `ImageResize` 会同步投影坐标）：我们的覆盖是权威值，
   但需要确认覆盖发生在它之后、没有被别的变换再缩放（程序里的尺寸断言只覆盖图像，不覆盖坐标）。
4. **`cams["camera_intrinsics"]` 是否原生分辨率（1600×900）**：本入口按"内参与原始图像同尺寸"换算。
   若上游已把内参按别的尺寸缩放过，坐标比例会错（A 行自检会立刻暴露）。
5. **`fragment_list` / `origin_segment` / `inverse` / `image_mask` 字段**：取自上游测试流水线与
   DITR 片段的实际键；服务器第一次跑要确认这几个键存在且语义与 `pointcloud_lab` 历史评测一致。
6. **A 行能否复现 82.320 / 78.656 / 78.859**：几何按目标分辨率重算，理论上与"原生投影后按比例缩放"
   等价；若 A 复跑偏离超过约 0.05 pp，先停下核对坐标口径，不要直接把 B/C 的差值当结论。
7. **37×66 的可行性**：2442 个 token 下 DINOv2-L 的位置编码插值规则与显存/时延需实测；
   六路同一批前向可能显存吃紧（§5.1 允许按相机依次冻结前向，但本入口**没有**实现这种拆分）。
8. **时延口径**：`read` 是包含解码与 CPU 变换的流水线墙钟；`image_encode`/`correspondence` 用 CUDA 事件；
   `point_network` 是"整次前向减前两项"的残差；端到端含离线诊断与逐帧同步。真实数字与
   同机并发情况只能在服务器测。
9. 未实现 §5.1 里"按投影相机相同且都有效的点重算、记录视角跳变与边界取整点数"这一项
   （需要成对逐点预测，本实验不落预测缓存）；如需再加。

## 8　判读规则

1. **只有 C 胜 B（正常条件下全场 mIoU 为正）**，才说明"保留原始细节 + 一次重采样"相对
   "先降到普通分辨率再放大"有作用；否则两种大图的差别只是插值/位置编码/采样网格的合计作用。
2. **正常有提升、偏航下丢失**：先解决对应问题（投影、边缘取整、遮挡），不要用偏航下的下降
   去否定正常条件下的细节收益，也不要反过来只报正常。
3. **两个方向符号相反**：按 §5.1 分列报告，并说明偏航不对称性；不取绝对值凑一致性。
4. **C 变差**：只否定**这份权重**的直接升分辨率；不能否定高分训练、超分辨率或 §8.1 里
   "把细节转给纯点学生"的路线。
5. **两种大图同升**：优先考虑特征重采样/位置编码插值，而不是图像细节本身。
6. **任何结论都要同时看**逐类 IoU、20–40 m 与 ≥40 m、覆盖率两个口径、延迟与显存；
   若收益只来自丢掉难点样本或覆盖率变化，按 §5.1 判为不成立。
7. 本组只有单权重、单种子、单次变换，**没有场景自助区间**；`strata` 与逐类只作探索性分层。

## 代码分工

| 文件 | 职责 |
|---|---|
| `paths.py` | 解析 `paths.local.json`；集中内部尺寸、patch、网格、角度、帧数、类别名 |
| `preprocess.py` | 两条大图路径的构造（归一化前）、内参/坐标按比例换算、patch 网格、同块异类点离线诊断、自检 |
| `evaluate.py` | 真实评测入口：上游配置装配与变换插入、`LargeImageReader` 目标分辨率投影、两个变换类、逐片段前向与原始点汇总、分层/覆盖率/计时/产物 |
| `smoke.py` | 纯 CPU 自检（尺寸、缩放比、网格、yaw 符号与非固定平移、掩码口径、两个变换类） |
| `run.sh` | 固定命令：`eval` / `a` / `sweep` / `smoke` |
| `configs/large_image_inference.json` | 协议记录：复用权重、基线成绩与回执、变体、条件、常量、逐项出处 |
