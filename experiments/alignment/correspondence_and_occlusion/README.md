# B12–B14 跨模态对应与遮挡

## 为什么做

跨模态融合的咽喉在**对应（correspondence）**：LiDAR 点投影到六路相机平面后，
"取到的图像特征"是否真等于"该点在该相机里的观测"。三类现实问题会破坏这个等式：

1. **对齐偏移**：标定/时间戳微小误差 → 投影落在像素邻域而非精确位置；
2. **遮挡**：点被别的物体挡住，但投影坐标仍落在图像上（看不见但可投影）；
3. **视角选择**：同一点在多路相机可见时选哪一路、怎么聚合。

这条线是本课题"点云为主、图像为辅、图像可能不完整"设定的核心机制。

## 研究问题与方法

| 组 | 方法（历史编号） | 机制 |
|---|---|---|
| B12 搜索 | `b12_center` | 单点坐标（基线） |
| | `b12_anchors_vert / _horiz / _iso / _ring9` | 多锚点预设（垂直 5 / 水平 5 / 各向同性 5 / 环形 9） |
| | `b12_dynamic` | 锚点偏移可学习（`offset` 线性层 + `tanh`，零初始化） |
| | `b12_coarse_to_fine` | 先 4 倍粗搜索加权定位，再在中心附近精采 |
| B13 遮挡 | `b13_single_pixel` | 直接取该像素深度 |
| | `b13_min_pool_3x3` | 3×3 邻域最小深度（更保守的可见性） |
| | `b13_depth_splat` | 点云深度 splat 成缓冲，再比较残差 |
| | `b13_adaptive_depth` | 按目标距离自适应决定搜索半径 |
| | `b13_raw_depth_3x3` | 用原始分辨率深度栅格 |
| B14 拒止 | `b14_softmax` | 只做注意力权重（基线） |
| | `b14_null` / `b14_sigmoid` | 单层拒止 / sigmoid 门 |
| | `b14_searaft_reject` | 双 Laplace 混合（SEA-RAFT 风格），带 NLL 监督 |
| | `b14_geometry_only` / `b14_semantic_only` | 单线索消融（只用深度误差 / 只用语义相似度） |

**遮挡判据**：点深度与图像表面深度之差 > 0.8 m 视为被遮挡（固定阈值，改动等于改协议）。
**对照**：同一帧、同一权重，仅改变上述唯一机制；内部协议 Batch 6 / seed 20261101。

## 代码分工

| 文件 | 职责 | 状态 |
|---|---|---|
| `pure.py` | 3 个可脱离模型验证的纯函数：自适应深度搜索、留一视角一致性、双线性模板有限性 | ✅ 已迁入（守卫 `tests/test_correspondence_consistency.py` 3 passed） |
| `assignment.py` | `CorrespondenceAssignment`（搜索/遮挡/拒止主逻辑，逐字迁入） | ✅ 已迁入（守卫：常量表、26 个方法参数结构、4 个方法前向输出、报错行为） |
| 共享原语 | `get_anchors`、`splat_depth_buffer`、`MultiViewAggregator`、`point_validity` | ✅ 已抽到 `pointcloud_lab/primitives.py`（D2 已解除，原位置 re-export，同一实现） |
| （迁移债 D5）| `SEARAFTOutlierRejector` 仍在 `pointcloud_lab/fusion_correspondence.py` | ⏳ 随 B14 完整迁移并入 |
| （迁移债 D6）| B23 多视角聚合（`VIEWS`）借道本类 | ⏳ 随 B23 组迁入 `decoder/` |

## 如何运行

安装由统一入口按 `--method` 调用，真实命令形如：

```bash
# 该机制只由 Phase 4/5 套件展开，没有独立训练协议文件。
# 不要用 train --protocol 传套件或计划文件（协议必须含 methods/epochs/batch_size/seed/max_lr）。
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group <stage> --preview
```

**未在本机验证**（无 nuScenes 数据与 GPU）。本地可验证：`pytest tests/test_correspondence_consistency.py`。

## 已有结果

- 回执侧：对齐/质量/缺失三组共 102 个 job 完成（`EXP-L2`，见 `records/server_uploads/`），
  另有 `EXP-B-POINT` 26 完成 / 64 阻塞。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，因此不给结论数字。
- 历史分析（`records/analyses/phase4_l2_review_20261204.md`）结论：Offset 相对 Center 有正收益，
  Geom 的额外抗扰动未证实；属已有证据，需按本实验协议复核后才引用。

## 限制

- `chunk_size=256` 固定，超长帧分块处理，块边界不影响结果但影响显存峰值。
- 遮挡阈值 0.8 m、各向同性/环形锚点预设都是**固定超参**，未做敏感性分析。
- 深度栅格依赖 `patch` 与 resize 后几何一致，换图像分辨率等于换协议。

## 迁移说明

`pure.py` 由 `pointcloud_lab/phase4_sampling.py` 复制（2026-12-10，逻辑未改）；
迁移期由 `tests/test_correspondence_consistency.py` 与旧实现逐项比对。类与原语迁移见上表"迁移债"。
