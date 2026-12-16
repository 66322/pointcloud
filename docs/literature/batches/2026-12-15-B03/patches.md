# 修订提议清单（patches）— 2026-12-15-B03

> 按 `START_HERE.md` 与 `RULES.md` 边界要求：本批**不直接改写**规范文件 `INDEX.md`、`CANDIDATES.md`、`COVERAGE.csv`、`CHANGELOG.md` 以及 B01/B02 历史目录；所有经本批 M2 元数据核验、全文精读升级与 B02 精读卡纠偏的建议统一汇总于此，待用户确认后合入。

## 一、对 `INDEX.md` 已有正式记录的核验升级提议（13 条）

| 目标 ID | 建议变更字段 | 原值 | 建议新值 | 证据与定位 |
|---|---|---|---|---|
| `26-F01` (DITR) | 第一作者 / M / L / 备注 | `NA / M1 / L0` | `Karim Knaebel / M2 / L3` | Crossref DOI `10.1109/3DV69130.2026.00178` 核验；B03 全文精读 `cards/26-F01.md`；核清 Table 2 ViT-g(`84.2`) vs Table 5/6/9 ViT-L(`83.1`) 及 Table 9 0-cam `37.5` |
| `26-F02` (PatchFusion) | M / L / C / 代码链接 | `M1 / L0 / C0 / NA` | `M2 / L1 / C1 / https://github.com/sssssyf/PatchFusion` | Crossref DOI `10.1016/j.isprsjprs.2026.09.008` 核验；GitHub 2★ 无 License；ScienceDirect 付费墙无 OA 预印本（`FT_UNAVAILABLE`，见 `cards/26-F02.md`） |
| `26-F03` (IPFP) | 第一作者 / M / L / 备注 | `NA / M1 / L0` | `Han / M2 / L3` | CVF CVPR 2026 PDF 全文 12 页精读 `cards/26-F03.md`；确认 5% 深度约束未对齐聚类反投影 + 0.03M 卷积纯点推理（nuSc `80.3→81.4`, SK `68.6→71.1`, Waymo `71.2→72.4`） |
| `26-F04` (IncomSeg) | 第一作者 / M / L | `NA / M1 / L0` | `Xin Ma / M2 / L1` | Crossref DOI `10.1016/j.eswa.2026.132891` 核验（ESWA Vol. 324）；付费墙无 OA 预印本（`FT_UNAVAILABLE`，见 `cards/PAYWALLED_L1_NOTES.md`） |
| `26-F05` (TransSeg) | DOI / M / L | `NA / M1 / L0` | `10.1109/tii.2026.3680762 / M2 / L1` | B03 Crossref IEEE TII 期刊回补成功补齐 DOI；公开摘要报 SK `70.9`/nuSc `80.4`（`FT_UNAVAILABLE`） |
| `26-P01` (LitePT) | L / 备注 | `L0` | `L3` | 全文精读 `cards/26-P01.md`（`arXiv:2512.13689v3`）；12.7M 参数 nuSc `82.2` TTA / `80.4` no-TTA；GitHub `prs-eth/LitePT` 471★ MIT |
| `26-P02` (Utonia) | 第一作者 / arXiv ID / L / C | `NA / NA / L0 / C0` | `Yujia Zhang / 2603.03283 / L3 / C1` | 全文精读 `cards/26-P02.md`；137M RoPE-PTv3 跨全领域编码器；`nuSc w/o color` 线性探测 `74.5 vs Concerto 42.7`；GitHub 804★ Apache-2.0 |
| `26-P03` (Point-MoE) | 第一作者 / arXiv ID / L / C / 代码链接 | `NA / NA / L0 / C0 / NA` | `Xuweiyi Chen / 2505.23926 / L3 / C1 / https://github.com/UVA-Computer-Vision-Lab/point_moe` | 全文精读 `cards/26-P03.md`；W_o Top-2 MoE、无负载均衡、BN>>LN>>RMSNorm；GitHub 15★ MIT |
| `26-P04` (MFINet) | 第一作者 / DOI / L / C / 代码链接 | `NA / NA / L0 / C0 / NA` | `Nan Ma / 10.1609/aaai.v40i10.37723 / L1 / C1 / https://github.com/anonymous-ai26/MFINet` | AAAI OJS 受 Anubis PoW 反爬门控（严守边界不绕过，`FT_UNAVAILABLE`）；GitHub 5★ 无 License |
| `26-P05` (PointINS) | 第一作者 / M / L | `NA / M1 / L0` | `Bin Yang / M2 / L3` | CVF CVPR 2026 PDF 全文 10 页精读 `cards/26-P05.md`（pp. 2938–2947）；ODR+SCR 教师端实例偏移自蒸馏（nuSc PQ `57.4→62.2` lin / `70.5→72.3` fin） |
| `26-P07` (MSCD) | DOI / M / L | `NA / M1 / L0` | `10.1016/j.patcog.2026.114162 / M2 / L1` | B03 Crossref PR 期刊检索成功召回并补齐 DOI（PR Vol. 180, 114162；验证 `RECALL_TEST_SET` `RC20`） |
| `26-P08` (FLARES) | 第一作者 / M / L / 代码链接 | `NA / M1 / L0 / NA` | `Bin Yang / M2 / L2 / https://binyang97.github.io/FLARES` | B03 WACV 2026 官方目录全枚举成功召回（验证 `RC21`）+ CVF PDF 全文 11 页阅读 `cards/26-P08.md`（CENet nuSc `76.8 / 24ms`；暴露 `motorcyclist` 掉点） |
| `26-P09` (PointCNN++) | 第一作者 / M / L / C / 代码链接 | `NA / M1 / L0 / C0 / NA` | `Yangyan Li / M2 / L3 / C1 / https://github.com/robbyant-research/pointelligence` | CVF CVPR 2026 PDF 全文 11 页精读 `cards/26-P09.md`；MVMR/VVOR 融合核使 ResUNet2 nuSc `74.4→78.2%` 且更快更省显存；Apache-2.0 81★ |

## 二、对 `CANDIDATES.md` 已有候选的核验升级提议（2 条）

| 目标 ID | 建议变更 | 证据与定位 |
|---|---|---|
| `Q02` (GeoFree-CoSeg) | 升格至 `INDEX.md`（`P-FORMAL / M2 / L2 / C0`），补齐第一作者 `Xin Duan`、正式出处 `CVPR 2026 (pp. 10778–10788)` 与 CVF 全文链接 | B03 全文 11 页阅读 `cards/Q02.md`；确认属物体级无监督二值协同分割（2048 点 S3DIS/ScanObjectNN），非室外场景直接基线 |
| `H07` (Sonata) | 补全正式题名 `Sonata: Self-Supervised Learning of Reliable Point Representations`、第一作者 `Xiaoyang Wu`、出处 `CVPR 2025` 与 CVF 链接 | B03 CVPR 2025 官方目录全枚举命中验证 |

## 三、对 B02 两张精读卡的重大事实纠偏提议（保留 B02 原文件不覆盖，独立存证）

1. **`TMP-2026-12-15-B02-0005`（RobustSeg, CVPR 2026）** — 详见 `batches/2026-12-15-B03/cards/TMP-2026-12-15-B02-0005_B03_REVERIFY.md`：
   - **严重错位纠正**：B02 原卡将 **MCubeS Table 1(d)** 数值（`31.92 / 39.78 / 15.88 / 29.19`）误填至 **MUSES Table 1(c)**；原文真实 MUSES Table 1(c) 为 **`37.47 / 38.65 / 21.62 / 32.58`**（对比 `Any2Seg [52]` `26.20`，`+6.38%`）。
   - **基线混淆纠正**：区分 `AnySeg [54]`（Table 1a DeLiVER MiT-B0, `+2.40%`）与 `Any2Seg [52]`（Table 1c–d MUSES/MCubeS MiT-B2）。
   - **遗漏补齐**：原型维度 `d ∈ {32, 64, 160, 256}`（line 468）、超参 `λ=50, α=100, β=12`（§5.4）。
2. **`TMP-2026-12-15-B02-0034`（UP-Fuse, RSS 2026）** — 详见 `batches/2026-12-15-B03/cards/TMP-2026-12-15-B02-0034_B03_REVERIFY.md`：
   - **公式/代码误报纠正**：B02 原卡误称公式丢失、无代码 URL；实际 `upfuse.txt` 完整包含 **Eq. (1)–(14)** 清晰 LaTeX 与项目主页 `http://upfuse.cs.uni-freiburg.de`。
   - **关键结果补齐**：Table I `L*` 全缺相机掉点（Panoptic-FusionNet `-5.0`、LCPS `-4.2`、IAL `-4.6`、**UP-Fuse `-1.2` 至 `73.7 PQ` vs `74.9 L`**）；Table VI OOD Day→Night（UP-Fuse `+0.1` vs IAL `-2.1`）；Table VIII Pearson $\rho$（dropout `0.9595`, OOD `0.7802`, fog `0.7258`）；§V 作者明示局限（固定外参、未建 LiDAR 退化模型）；并将 §16 实验目标由 SemanticKITTI 修正为 nuScenes。

## 四、对 `COVERAGE.csv` 的状态更新提议

建议将以下渠道单元由 `NOT_STARTED` 更新：
- `CVPR 2025`、`ICCV 2025`、`WACV 2026` $\to$ `TOC_CHECKED`（全量官方目录枚举 6,403 条 + T 路全入池 + M/NONE 分层抽样验证）；
- `PR / TPAMI / IJCV / TIP / TGRS / T-ITS / RA-L / T-RO / ESWA / TCSVT / TII / TMM`（2025–2026） $\to$ `PARTIAL`（Crossref 首页 25 条检索回补，受 OpenAlex 429 限制，剩余分页已入 `BACKLOG.csv`）。
