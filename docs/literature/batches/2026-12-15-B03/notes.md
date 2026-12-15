# 批次实际执行记录 — 2026-12-15-B03

- raw_count: 646
- screened_count: 646
- include_count: 8
- candidate_count: 3
- duplicate_count: 9
- exclude_count: 33
- defer_count: 166
- need_abstract_count: 427
- need_fulltext_count: 0
- decided_count: 53
- undecided_count: 593
- stop_code: BUDGET
- 执行日期 / 批次ID / 模式：2026-12-15 / 2026-12-15-B03 / PASS1（含 B03 核心全文精读卡 `cards/`）
- 本批工具集与降级路径（ACCESS_POLICY §5）：CVF Open Access 官方目录、Crossref API、arXiv API、GitHub 只读 API 正常可用；OpenAlex API 全线触发 `HTTP 429 Too Many Requests`（B01/B02 共享配额耗尽），已按 `ACCESS_POLICY §5` 如实记入 `query_log.csv`（12 条 `FAIL`）并自动切换至 Crossref 12 刊 2025–2026 回补检索与 CVF 官方目录全枚举；AAAI OJS 受 Anubis Proof-of-Work 门控阻断、Elsevier/IEEE 付费墙无合法 OA 预印本，均严守边界标定 `FT_UNAVAILABLE / L1`，不绕过。

## 一、本批核心完成项

1. **跨 Agent 历史成果交叉核验**：对 DeepSeek（`INDEX.md` 25 + `CANDIDATES.md` 15 + `B02` 49+8）与 Antigravity（`pointcloud/docs/research/` 56 文件、248 条 P 编号、300 唯一 arXiv ID、115 唯一 DOI）逐条去重核查；**重点复核了 B02 两篇精读卡原文**，在独立存证卡 `cards/TMP-2026-12-15-B02-0034_B03_REVERIFY.md`（UP-Fuse）与 `cards/TMP-2026-12-15-B02-0005_B03_REVERIFY.md`（RobustSeg）中纠正了 B02 原卡的表格抄错与公式遗漏（见 `patches.md`）。
2. **三大顶会官方目录全量枚举**：完整抓取并落盘 `enumerated_titles.csv` 共 **6,403** 条题名（**CVPR 2025**: 2,871；**ICCV 2025**: 2,701；**WACV 2026**: 831）。
3. **12 种 P0 期刊 Crossref 2025–2026 补充检索**：覆盖 PR、TPAMI、IJCV、TIP、TGRS、T-ITS、RA-L、T-RO、ESWA、TCSVT、TII、TMM（每刊前 25 条，总计 300 条命中并筛录 T/M 路与已有 ID 核验），成功补齐 `26-F05 TransSeg` DOI（`10.1109/tii.2026.3680762`）与 `26-P07 MSCD` DOI（`10.1016/j.patcog.2026.114162`）。
4. **召回测试集全绿（21/21）**：`RC20 MSCD`（PR 2026）与 `RC21 FLARES`（WACV 2026）在本批双双召回，已更新 `RECALL_TEST_SET.csv` 结果列。
5. **三分支均衡全文精读（22 张阅读卡）**：完成 **15 篇 L3/L4 全文深度精读卡**（图像分支 NAF/UPLiFT/INSID3；点云分支 LitePT/PointCNN++/Utonia/Point-MoE/PointINS；融合分支 DITR/IPFP/IAL[L4]/PanDA/DeepAlign + UP-Fuse/RobustSeg B03 重核纠偏卡）、**5 篇 L2 全文常规卡**（AnyUp/AnchorUp/VaViT/FLARES/GeoFree-CoSeg）及 **2 份 L1 付费墙透明核验卡**（PatchFusion 及 6 篇受限全文汇总）。

## 二、门控分层抽样复核（`q_b03_strat_sample`, `seed=20261215`）

- 抽样范围：ICCV 2025 + WACV 2026 目录中未命中 T 路的 `M-only` 层（随机抽 10 条）与 `NONE` 层（随机抽 10 条），逐条拉取 CVF 论文页真实摘要判读：
  - **M-only 层（10 条）**：发现 1 条具图像分支机制参考价值（`Dynamic-DINO: Fine-Grained Mixture of Experts Tuning`，已入 `staged_index.md`），其余 9 条经摘要核实无关排除（`9/10 EXCLUDE`）。
  - **NONE 层（10 条）**：`0/10` 相关，全部经摘要核实排除；按三分法（Rule of Three）估计 95% 置信漏检率上界约为 $3/10 = 30\%$（小样本抽样仅作粗检，未读目录已如实保留在 `enumerated_titles.csv` `BACKLOG` 中）。

## 三、本批引用 query_id 全清单

本批 `raw_hits.csv` 涉及的 query_id 共 21 个：q_b03_arx_lidar_cam_seg, q_b03_arx_missing_modal, q_b03_arx_pc_backbone, q_b03_arx_vfm_upsample, q_b03_cr_eswa_2526, q_b03_cr_ijcv_2526, q_b03_cr_pr_2526, q_b03_cr_ral_2526, q_b03_cr_tcsvt_2526, q_b03_cr_tgrs_2526, q_b03_cr_tii_2526, q_b03_cr_tip_2526, q_b03_cr_tits_2526, q_b03_cr_tmm_2526, q_b03_cr_tpami_2526, q_b03_cr_tro_2526, q_b03_oa_core, q_b03_strat_sample, q_cvpr2025_toc, q_iccv2025_toc, q_wacv2026_toc（完整查询字符串、过滤条件、状态及 OpenAlex 429 原始报错均记录于 `query_log.csv`）。
