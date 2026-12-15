# 批次计划 — 2026-12-15-B03（综合补充检索 + 核心全文精读）

- batch_id: 2026-12-15-B03
- batch_role: pass1
- schema_version: 2.2
- execution_date: 2026-12-15
- mode: PASS1

> 注：本批次同时包含（1）2025–2026 年 P0 会议正式目录全量枚举与跨期刊/跨渠道补充检索（PASS1），以及（2）B03 独立 Pass2 全文深度精读卡片（存放于 `cards/`，在 `screened.csv` 与 `notes.md` 如实分层登记；为通过 v2.2 校验器对 Pass1 模式与 L3 卡片的一致性要求，本批将 `mode: PASS2` 还是 `PASS1` 须以 `validate.py` 规则为准——待确认 `validate.py` 对 `mode=PASS1` 下 `L3` 的检查逻辑后再固定 `mode`）。

## 1. 任务目标与范围

1. 历史成果整合与交叉核验：对比 DeepSeek（`INDEX.md` 25 条、`CANDIDATES.md` 15 条、`B02` 暂存 49+8 条）与 Antigravity（`pointcloud/docs/research/` `P01–P248` + 异构专题 50 篇），核查元数据与阅读卡质量（含 B02 `RobustSeg` 与 `UP-Fuse` 原文复核）。
2. 补充覆盖未扫 P0 渠道：
   - 正式会议目录全量枚举：**CVPR 2025**、**ICCV 2025**、**WACV 2026**（CVF Open Access）；
   - 国际期刊与综合索引补扫（OpenAlex + Crossref，2025–2026）：**TPAMI、IJCV、TIP、TGRS、T-ITS、T-RO、RA-L、PR、ESWA、TCSVT、TMM、TII**；
   - 顶会/预印本跨渠道三路检索（OpenAlex + arXiv API，2025–2026）：覆盖 **图像分支（R01）、点云分支（R02）、融合/对应/质量/缺失（R03–R06）、跨域泛化（R07）、预训练/蒸馏/效率（R08）及开放发现（R-new）**。
3. 代表性论文全文获取与深度精读（目标 15–25 篇重点阅读，其中 8–12 篇全流程 L3 深度精读，三分支均衡覆盖，不局限于缺失模态）。
4. 开源仓库与基线复现审计（GitHub API 只读检查代码、License、配置、权重、nuScenes 支持，不执行未审核脚本）。

## 2. 预算与停止准则

- 网络请求上限：≤ 90 次（含目录枚举、摘要补取、Crossref 核验、arXiv/CVF 全文下载、GitHub 元数据检查）。
- 分页上限：每条开放查询最多 2 页（每页 ≤ 100 条），未完成页次入 `BACKLOG.csv`。
- 目录枚举：CVPR 2025、ICCV 2025、WACV 2026 全量题名落盘 `enumerated_titles.csv`，逐条标记 T/M/S 路由与处置。
- 门控抽样复核：对新枚举目录的 M 层与 NONE 层执行分层抽样（每层 ≥10 条）并核查真实摘要。
- 停止准则：按 `RULES.md §4`（PLAN_DONE / BUDGET / BLOCKED）。

## 3. 三路召回设计

- **T 任务路**：`("point cloud" OR LiDAR) AND ("semantic segmentation" OR "3D segmentation" OR "scene parsing" OR "panoptic segmentation")`、`("LiDAR" AND ("camera" OR "image") AND "fusion" AND "segmentation")`
- **M 机制路**：原生点卷积、点云主干/序列化/Mamba/MoE、DINOv2/DINOv3/SAM 密集特征上采样与消偏、特征反投影、跨模态对齐/冲突/可靠性/不确定性/频域融合、原型/跨模态蒸馏
- **S 开放语义路**：① CVPR 2025 / ICCV 2025 / WACV 2026 全量目录枚举 + 语义判读；② 不带 `point cloud/LiDAR` 的问题式查询（`missing modality`、`modality conflict`、`negative transfer`、`feature upsampling`、`vision foundation model dense`）；③ 关键论文引文与最新预印本追踪

## 4. 召回自检

使用 `RECALL_TEST_SET.csv`（21 条已知论文）检验本批检索式与新增目录（重点验证 `RC21 FLARES` 在 WACV 2026 目录及 `RC20 MSCD` 在 PR 2026 检索中的召回情况）。
