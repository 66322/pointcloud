# 10 · Codex 实现规格：接口、形状、测试与放行条件

> 编写日期：2026-12-09。本文件把 `08`/`09` 落成可编译的规格。**不含训练；所有条目给出可执行的验收测试。**
>
> 读者：Codex / 其他实现者。规则：**先写测试，再写实现；测试不过不进入下一任务。** 任何"顺手优化"不在本规格范围内（见 §10.9）。

---

## 10.0 交付边界

| 任务 | 是否需 GPU | 变更性质 | 放行条件 |
|:---:|:---:|---|---|
| **T0-A** 配对 bootstrap 接线 | 否 | 纯离线统计 | 单测通过 + 两臂相同时区间为 `[0,0]` |
| **T0-B** patch 复用率统计 | 否（CPU 单帧） | 诊断工具 | 单帧输出 `n_valid / n_patch` 表 |
| **T0-C** BN 污染量化 | 否（CPU 单帧 + 一份权重） | 诊断工具 | 四层 `running_mean/var` 与含盲点簇比例 |
| **T1** M0 安慰剂视觉 | 推理 | 新模块 + 封装 | 臂 A 与基线 logits **逐元素相同** |
| **T2** M1 退化一致性 | 训练 | 训练侧钩子 | step 0 与基线逐元素相同（`U` 零初始化） |
| **T3** D1 模态独立池化域 | 训练 | 新算子 | 与 `b33_masked_mean` 在"单点簇"构造输入下等价 |

**顺序强制**：`T0-A` → `T0-B`/`T0-C` → `T1` → `T2`/`T3`。理由：`T0-A` 给出噪声地板，没有它 T1 的差异无法判断；`T0-B` 决定 D1 是否成立；`T0-C` 决定 M0 的 E/F 臂是否可用。

---

## 10.1 文件与目录约定

| 内容 | 位置 |
|---|---|
| 新模块 | `pointcloud_lab/placebo_vision.py`（T1）、`pointcloud_lab/degradation.py`（T2）、`pointcloud_lab/pooling_domains.py`（T3） |
| 方法注册 | `pointcloud_lab/phase4_methods.py` 的 `PHASE4_METHODS` |
| 协议注册 | `pointcloud_lab/training_protocol.py` 的 `METHODS`（训练臂） |
| 安装入口 | `training_models.install_treatment()`（池化/分支类）、`phase4_multimodal.install_multimodal()`（融合类） |
| 测试 | `tests/test_placebo.py`、`tests/test_degradation.py`、`tests/test_pooling_domains.py`、`tests/test_metrics.py`（追加） |
| 配置 | `configs/training/phase5_wave2.json`（新文件，不改既有 14 个配置） |

**命名约定**（避免与 B1–B37 冲突）：

| 设计 | 方法字符串前缀 |
|---|---|
| M0 安慰剂 | `m0_{arm}`，`arm ∈ {real, permute, scene_swap, position_mean, constant, random_matched, equal_param}` |
| M1 退化一致性 | `m1_{variant}`，`variant ∈ {expose, cons, quality, full}` |
| D1 池化域 | `d1_{variant}`，`variant ∈ {read, stats, full}` |

---

## 10.2 T0-A · 配对 bootstrap 接线（最高优先级）

**现状**：`metrics.paired_bootstrap_scene_miou()` 与 `metrics.paired_scene_scenes()` 已实现但**无调用者**（`grep -rn paired_bootstrap_scene_miou` 仅命中定义处）。

### 10.2.1 需要新增的两个函数

```python
# pointcloud_lab/metrics.py

def paired_report(left, right, repeats=10000, seed=20261101):
    """left/right: {"scene_name": flat 256-list}. 返回配对报告 dict。"""
    pair = paired_scene_scenes(left, right)
    if pair is None:
        return {"status": "unusable", "reason": "need >=2 shared scenes"}
    a, b = pair
    ci = paired_bootstrap_scene_miou(a, b, repeats, seed)
    return {
        "status": "ok",
        "scenes": len(a),
        "delta_miou_pp": scores(np.asarray(b).sum(0))["miou_fixed16_pct"]
                        - scores(np.asarray(a).sum(0))["miou_fixed16_pct"],
        "delta_ci95_pp": ci,
        "p_delta_positive": _share_positive(a, b, repeats, seed),
        "noise_floor_note": "paired cluster bootstrap over validation scenes",
    }

def _share_positive(a, b, repeats, seed):
    """Fraction of bootstrap draws with candidate > reference."""
    ...
```

**要求**：
- `repeats` 默认 **10000**（`00` §0.4 要求 10⁴）。现有默认 500 是旧口径，不改默认值（避免破坏既有调用），但新函数显式传 10⁴。
- 返回的 `delta_miou_pp` 必须是**全量重算**的差值，不是 bootstrap 均值；且当 `repeats` 抽到全量时为同一数（用于自检）。

### 10.2.2 让评测产出 per-scene 混淆矩阵

在 `pointcloud_lab/evaluate.py` 已有的逐点混淆累加处（`evaluate.py:771` 附近的 `Original-point confusion and upstream mIoU disagree` 之后的写入路径），增加：

```python
from .metrics import dump_scene_confusions
# 已有 per-frame 混淆与 token→scene 映射时
scene_confusions.setdefault(scene_name, np.zeros((16, 16), np.int64))
scene_confusions[scene_name] += frame_confusion
...
write_json(output / "scene_confusions.json", dump_scene_confusions(scene_confusions))
```

**约束**：
- 仅在能取得 `scene_name` 时写出；取不到时**写 `null` 并记录原因**，不得用 token 冒充场景。
- 文件必须与 `summary.json` 的 `miou_fixed16_pct` **一致**：`scores(sum(scene_confusions))["miou_fixed16_pct"]` 与 `summary` 的差值必须 `< 1e-9`，否则抛错（这是防止两套混淆路径漂移的唯一手段）。

### 10.2.3 验收测试（`tests/test_metrics.py` 追加）

```python
def test_paired_report_is_zero_for_identical_arms():
    payload = {f"s{i}": np.eye(16)[i % 16].repeat(16).tolist() for i in range(8)}
    report = paired_report(payload, payload, repeats=200)
    assert report["delta_miou_pp"] == 0.0
    assert report["delta_ci95_pp"] == [0.0, 0.0]

def test_paired_interval_is_narrower_than_unpaired():
    # 用两组有共同场景难度方差的伪造矩阵；配对区间半宽必须更窄
    ...

def test_paired_report_rejects_unshared_scenes():
    assert paired_report({"a": [...]}, {"b": [...]})["status"] == "unusable"

def test_scene_confusions_round_trip_and_miou_agreement():
    # dump -> load -> scores 必须逐位复原
```

**放行**：四个测试全绿 → 对 `phase4_full_20261130_r01` 与 `20261209` 批次中**已留存逐点预测**的臂离线重算，输出一张"臂 × Δ × 95% CI"表。**无预测留存的臂标 `unrecoverable`，不参与结论。**

---

## 10.3 T0-B · patch 复用率统计（D1 的前提）

```python
# pointcloud_lab/view_coverage.py 追加（复用现有 project()/group_masks 依赖）

def patch_reuse_table(data, maps, patch, stages=(0, 1, 2, 3)):
    """每级：n_valid、n_patch、复用率 n_valid/n_patch 的均值与分位数。"""
```

**定义**：对解码级 `l` 的簇 `c`（`serialized_code >> (3·Σ_{d<l} pooling_depth_d)`），
`n_valid_c = |{i ∈ c : valid_i}|`，`n_patch_c = |{(h_i, w_i) : i ∈ c, valid_i}|`。

**输出**：`records/analyses/patch_reuse_<date>.json`，字段含 `stage`、`scenes`、`mean_ratio`、`p10/p50/p90`、`share_of_clusters_with_ratio_ge_2`。

**判据**（写进 `09`/D1 的机制判据）：`stage 0` 的 `mean_ratio ≥ 1.5` 且 `share(ratio ≥ 2) ≥ 0.3` → D1 前提成立；否则 D1 与 `01`/I1 **一并撤销**，并在 `EXPERIMENT_MASTER` 记一条负结果。

---

## 10.4 T0-C · BN 污染量化

```python
# pointcloud_lab/diagnostics_suite.py 追加

def bn_contamination_report(model, loader, max_frames=8):
    """四层 proj_image_feat 的 running_mean/var 范数，以及含盲点簇 / 全有效簇的输出分布差。"""
```

**必须记录**：
1. `type(model.dec.dec{0..3}.up.proj_image_feat[1])` 的实际类型（不要假设，打印）；
2. 四层 `running_mean.norm()`、`running_var.mean()`；
3. 同一次前向中"含至少一个盲点位的簇"占比；
4. 这两类簇在 `proj_image_feat` 输出上的均值差与标准差比。

**判据**：若第 3 项 > 5% 且第 4 项的均值差 > 0.1×输出标准差，则 `04`/F0 的 BN 处置为**必做项**；否则可只记录不改。

---

## 10.5 T1 · M0 安慰剂视觉（`pointcloud_lab/placebo_vision.py`）

### 10.5.1 接口

```python
ARMS = ("real", "permute", "scene_swap", "position_mean", "constant",
        "random_matched", "equal_param")

def install_placebo(model, api, arm, *, resources=None, seed=20261101):
    """Wrap api.get_image_feat so every downstream caller sees the substituted F.

    Raises if model.training — this is an inference-only intervention.
    """
```

**唯一插入点**：`api.get_image_feat` 的返回值 `F ∈ [B, 6, 1024, 27, 48]`。
**不得**改动 `image_mask`、`image_coord`、`valid`、点云或任何后续模块。

> **第二条路径必须同时覆盖**：`proposal_model.encode_views()`（`proposal_model.py:341`）走 `extract()` 而非 `api.get_image_feat`，且在没有可用视角时返回**全零 `maps`**（`:350`）。因此 `install_placebo` 必须同时包装 `encode_views` 的返回，否则 M0 在 proposal 底座上无效；且 `constant`/`position_mean` 臂不得把那条"全零"路径覆盖掉（否则等于人为恢复了图像）。测试须显式覆盖 `keep.all() == False` 的情况。

### 10.5.2 各臂实现要点

| 臂 | 实现 | 资源 |
|---|---|---|
| `real` | 直接返回 | — |
| `permute` | 每相机 `(h,w)` 展平后按**固定**置换重排；`perm` 由 `seed` 生成一次并缓存 | — |
| `scene_swap` | 用 `resources["placebo_features"]` 中"场景序号 +37 mod 150"的 `F`；缺失时按帧号回退并记录 | 预计算缓存 |
| `position_mean` | 查 `resources["position_mean"]`：`[6,1024,27,48]` 广播到 `B` | 15.9 MB fp16 |
| `constant` | 全数据集特征均值向量（`[1024]`）广播 | 2 KB |
| `random_matched` | 逐通道均值/标准差匹配的平滑随机场；平滑核使一阶空间自相关与真实 `F` 对齐（自相关用一次估计并缓存） | — |
| `equal_param` | 冻结随机 `nn.Linear(1024, 1024, bias=False)`（同参数量：1.05 M，与 `proj_image_feat` 一致）作用于 `position_mean` 臂 | 4.2 MB |

**`equal_param` 的参数匹配必须写死并断言**：

```python
assert count_parameters(frozen_random) == count_parameters(real_proj_image_feat)
```

### 10.5.3 验收测试（`tests/test_placebo.py`）

```python
def test_real_arm_is_bit_identical():
    """Arm 'real' must reproduce the untouched forward exactly (tolerance 0)."""
    with torch.no_grad():
        base = model(batch)["seg_logits"]
        install_placebo(model, api, "real")
        self.assertTrue(torch.equal(base, model(batch)["seg_logits"]))

def test_masks_are_not_modified():
    """Every arm must leave image_mask / image_coord untouched."""
    for arm in ARMS:
        ...
        assert torch.equal(before["image_mask"], after["image_mask"])
        assert torch.equal(before["image_coord"], after["image_coord"])

def test_permute_is_fixed_across_calls():
    """Two calls with the same seed must give the same permutation."""

def test_equal_param_matches_parameter_count():
    ...

def test_arms_refuse_training_mode():
    with self.assertRaises(RuntimeError):
        install_placebo(train_mode_model, api, "constant")
```

### 10.5.4 运行

`resources["position_mean"]` 与 `resources["placebo_features"]` 各需**一次**全训练/验证集前向；用 `EXP-EFF-1` 的同一计时口径记录。评测条件固定为 `clean` 与 `blur`，各 1500 帧子集（`configs/training/phase5_wave2.json` 中 `"frames": 1500, "scene_stride": 40`）。

---

## 10.6 T2 · M1 退化一致性（`pointcloud_lab/degradation.py`）

### 10.6.1 接口

```python
def degrade(image, kind, *, generator):
    """Registered degradation, byte-identical to proposal_data.corrupt_image's parameters.
    image: [B,6,3,H,W] ImageNet-normalized (upstream forward input, not the raw uint8)."""

def consistency_loss(read_clean, read_degraded, valid, *, beta=0.0, rho=None):
    """1 - cos(sg[clean], degraded), masked to valid; optional rho term."""

class QualityChannel(nn.Module):
    """U in R^{d x 2}, zero-initialised; adds U @ q to the injection."""
```

**关键实现约束（不满足则整个实验无效）**：

1. `degrade` 的强度参数必须与 `proposal_data.corrupt_image` **完全一致**：`blur = GaussianBlur(31, 31, σ=8)`，`dark = ×0.2`，且**只作用于中心 1/2 区域**（`image[h//4:3h//4, w//4:3w//4]`）。测试必须抓取两处实现并逐元素比较同一 `uint8` 输入的两个输出。
2. `degrade` 的输入是**归一化后**的张量（模型实际输入），而 `corrupt_image` 作用于 `uint8`。**两者的数值等价必须由测试证明**，不能假设。若归一化前后的退化不可交换（blur 与归一化可交换，dark 不可），则改为"在归一化空间定义并记录"，并在报告中声明与评测口径的差异。**这条是本设计最容易出错的地方。**
3. `consistency_loss` 的 `sg` 必须在**干净**一侧。
4. 退化在**帧级**独立抽样（`generator`），不是批级。

### 10.6.2 注册与训练接线

- `phase4_methods.PHASE4_METHODS += ("m1_expose", "m1_cons", "m1_quality", "m1_full")`
- `training_protocol.METHODS += (...)` 同上
- `training_models.install_treatment()` 中新增分支：`m1_*` 安装 `QualityChannel` 并挂 `forward_pre_hook` 到 `proj_image_feat`
- 损失在 `phase4_multimodal` 的训练步里聚合：`loss = loss + λ_cons * L_cons`，`λ_cons` 由 `protocol` 新增字段给出

**`validate_protocol` 的字段集必须同步扩展**（否则配置直接报错）：新增 `"degradation"`（dict：`{"p", "kinds", "lambda_cons", "beta"}`），并加校验：`0 < p ≤ 1`、`lambda_cons ≥ 0`、`kinds ⊆ {"blur","dark"}`。

### 10.6.3 验收测试（`tests/test_degradation.py`）

```python
def test_degrade_matches_registered_eval_corruption():
    """Same uint8 input -> identical output (tolerance 0)."""

def test_consistency_loss_is_zero_for_identical_reads():
    ...

def test_consistency_gradient_does_not_reach_point_branch():
    """dL_cons/d(theta_3D) must be zero: check that point-branch grads are None/zero."""
    ...

def test_stop_gradient_is_on_the_clean_side():
    """Perturb the clean read only; the degraded-side gradient must be unchanged."""

def test_quality_channel_zero_init_is_identity():
    """With U=0 the forward must be bit-identical to the base model."""
```

`test_consistency_gradient_does_not_reach_point_branch` 是 `09` §3 那条理论性质的直接验证，**必需**：它把"DCT 不会加重图像依赖"从论证变成事实。

---

## 10.7 T3 · D1 模态独立池化域（`pointcloud_lab/pooling_domains.py`）

### 10.7.1 接口

```python
def cluster_summary(inverse, uv, valid, size, *, stage):
    """Per-cluster: weight sum, image centroid ū_c, image diameter, n_valid, n_patch."""

def read_at_cluster(pyramid, uv_centroid, sigma_tokens):
    """Tri-linear look-up in the precomputed Gaussian pyramid (sigma grid {0.25,0.5,1,2,4})."""

class DomainInjection(nn.Module):
    """W_l: 1024+6 -> d_l, zero-initialised; consumes (mu_c || xi_c)."""

def install_domain_pooling(model, api, variant, *, stages=(0, 1, 2, 3)):
```

### 10.7.2 形状

| 张量 | 形状 |
|---|---|
| `inverse` | `[N_l]`（簇索引，`0..K_l-1`） |
| `uv` | `[N_l, 2]` 图像坐标（像素） |
| `uv_centroid` | `[K_l, 2]` |
| `diam` | `[K_l]`（token 单位，用中位数绝对偏差而非 max，见 `09` §7） |
| `sigma_tokens` | `[K_l]`，`clamp(diam/2, σ_min, 4.0)` |
| `mu_c` | `[K_l, 1024]` |
| `xi_c` | `[K_l, 6]` |
| `W_l` | `[d_l, 1030]`，`d_l ∈ {64, 64, 128, 256}` |

### 10.7.3 三个必须写进实现的守卫

1. **`σ_min` 不能为 0**：取 `sqrt(Σ_extrinsic)`（即 `03`/C1 的标定不确定度下限，默认 0.7 token）。若 C1 未实现，用常数 0.7 并在 `provenance.json` 记录该假设。
2. **空簇**：`Σ w_i = 0` 或 `ū_c` 越界 → `μ_c = μ_{k(c)}`（距离条件均值）。若 `μ_k` 未实现（`04`/F4 未做），退化为零向量并**记录退化比例**。
3. **`diam` 用中位数绝对偏差**：`diam = 2 · 1.4826 · MAD(||u_i - median(u)||)`，避免跨深度断层的簇把核拉宽。

### 10.7.4 验收测试（`tests/test_pooling_domains.py`）

```python
def test_single_point_cluster_equals_masked_mean():
    """A cluster with one valid point must give mu_c == that point's read (tol 1e-6)."""

def test_zero_init_injection_is_bit_identical():
    """W_l zero-initialised -> forward equals base model, tolerance 0."""

def test_sigma_is_monotone_in_cluster_size():
    """Larger clusters must not get smaller kernels."""

def test_empty_cluster_falls_back_to_prior():
    ...

def test_parameter_count_does_not_exceed_baseline():
    """W_l (1024+6) x d_l must be <= original Linear(1024, d_l) for every stage."""
```

### 10.7.5 与既有实现的对照纪律

- **直接对照必须是 `b33_masked_mean`，不是 `control`**（见 `08` §8.2.1）。
- 必须同时报告"原四层 / `b33_masked_mean` / `d1_full`"三者的**逐级消融**（删 dec1、dec2、dec3），因为 D1 的核心判据是"负交互消失"。
- `d1_read`（只换重读、不带 `ξ`）与 `d1_stats`（只带 `ξ`、仍用掩码均值）是**必需的单因素臂**，用于归因。

---

## 10.8 统一验收清单（每个任务提交前必须全绿）

| # | 检查 | 判定 |
|:---:|---|---|
| 1 | 零初始化/恒等路径与基线**逐元素相同**（容差 0，不是 1e-6） | `torch.equal` |
| 2 | 掩码、坐标、点序、RNG 未被意外修改 | 前后 `torch.equal` |
| 3 | 形状断言（`assert` 而非文档） | 每个新张量 |
| 4 | 参数量对比打印并断言不超基线 | `count_parameters` |
| 5 | 梯度存在性：可训参数 `grad is not None` 且非零 | 一次 `backward` |
| 6 | 梯度隔离：声明为"不进点分支"的损失项，点分支梯度为 `None` 或全零 | `09` §3 性质 |
| 7 | 新方法字符串已在 `PHASE4_METHODS` 与 `METHODS` 注册，配置可被 `validate_protocol` 接受 | 一次解析 |
| 8 | 新配置不修改既有 14 个 JSON | `git diff --stat configs/` |
| 9 | `provenance.json` 记录：方法名、生效比例（如 `p`、`λ_cons`）、退化参数、核宽假设 | 检查字段 |
| 10 | 与上游 checkout 的 diff 单独落盘（`pointcloud_lab` 之外的改动） | 见 `AGENTS.md` §4 |

---

## 10.9 明确**不要**做的事

以下是本轮判定后**不应实现**的项，Codex 若被要求实现应先回到本文件确认：

| 不做 | 依据 |
|---|---|
| SUF 面元足迹积分 | `08` §8.6：足迹 0.004–0.03 token，上限不足 I1 的 1/30 |
| DPA 传感器位置编码 | `08` §8.2.3：与 `b7_fourier_xyz` 同族，后者已 ±0.15 |
| 新的"多级注入"变体 | `00` 结论 C：负交互已由 B9 实证 |
| 任何新的门控/注意力/残差微调 | `00` 结论 A：该区间实测 ≤0.3 pp |
| 两轮筛选下的结构性改动 | `00` 结论 B：协议按适应速度排序 |
| 在 `p_offset` 而非 `p_offset_metric` 上做 C1 对照 | `08` §8.2.2 |
| 修改 `ditr_repo/` 上游文件 | `AGENTS.md` §4：走适配器 |
| 把 M0 的 `permute`/`scene_swap` 当作"精确贡献"报告 | `09` M0 §7：它们给的是上界 |

---

## 10.10 提交与记录规范

- 每个任务一个 commit，message 写明 `T0-A / T1 / T2 / T3` 编号与"未训练/未验证"状态。
- 不提交：逐点预测、特征缓存、`position_mean` 张量、完整日志。
- 新增配置与 `docs/` 的设计文档可提交；`configs/paths.local.json` 不可。
- 每个任务的**测试输出**贴进 `records/analyses/wave2_<task>_<date>.md`，含实际耗时。
- 收不到真实回执时写"尚未收到回执"，不得以本地模拟结果冒充。

---

## 10.11 本规格自身的已知不足

1. **没有真实数据验证过任何形状假设**（`K_l`、`n_c^patch` 的量级均来自几何推算）。`T0-B` 正是为此设计——若实测与推算差 3 倍以上，D1 的核宽设置需重标。
2. **M1 的退化数值等价性可能不成立**（blur 与归一化可交换、dark 不可）。测试若失败，应改为"在归一化空间重定义并在报告中声明"，而不是放宽测试。
3. **M0 的 `scene_swap` 需要一份跨场景特征缓存**，其体积（6019 帧 × 6 相机 × 1024 × 27×48 × fp16 ≈ 96 GB）不可接受。**改用"按需读取另一场景的图像重算 DINO"**；这样单臂成本 = 1 次 DINO 前向/帧，与 A 臂同量级。若仍不可行，则 `scene_swap` 只在 1500 帧子集上运行并标注。
4. 没有规定 `λ_cons`、`p`、`β` 之外的超参搜索范围。按 `06` §6.2 的"等调参预算"，每个臂只允许在固定网格中选一次，且选择必须在 200 帧留出子集上做。
