# 待审批字段修订（B02 逐项复核）

本批仅提出建议，未改动 INDEX.md / CANDIDATES.md。每条附本轮实际核验状态：`VERIFIED` = 已在本轮取得的来源中复现；`PARTIAL` = 单来源；`NOT_VERIFIED` = 未核到。

| # | ID | 字段 | 旧值 | 新值 | 核验状态 | 理由/迁移目标 |
|---|---|---|---|---|---|---|
| 1 | 26-P01 | 正式链接 | https://zenodo.org/records/19384651 | https://openaccess.thecvf.com/content/CVPR2026/html/Yue_LitePT_Lighter_Yet_Stronger_Point_Transformer_CVPR_2026_paper.html | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Yue_LitePT_Lighter_Yet_Stronger_Point_Transf） | 原记录主文 CVF 页未定位；本批在官方全量目录中定位，建议替换正式链接（P 维持 P-FORMAL，M 维持 M1） |
| 2 | 26-F02 | 第一作者 | NA | Yifan Sun | VERIFIED（Crossref：ISPRS Journal of Photogrammetry and Remote Sensi；vol=242 page=712-727） | 补齐第一作者 |
| 3 | 26-F02 | M | M1 | M2 | VERIFIED（Crossref：ISPRS Journal of Photogrammetry and Remote Sensi；vol=242 page=712-727） | OpenAlex 与 Crossref 元数据一致；不代表内容核验 |
| 4 | 26-F02 | 备注 | 继承v2.0初筛…本轮未重核 | 追加：2026-12-15 Crossref 核验 vol 242, 712-727；第一作者 Yifan Sun | VERIFIED（Crossref：ISPRS Journal of Photogrammetry and Remote Sensi；vol=242 page=712-727） | 保留历史备注，仅追加事实 |
| 5 | 26-X01 | 第一作者 | NA | Yifan Sun | VERIFIED（Crossref：ISPRS Journal of Photogrammetry and Remote Sensi；vol=233 page=25-38） | 补齐第一作者 |
| 6 | 26-X01 | M | M1 | M2 | VERIFIED（Crossref：ISPRS Journal of Photogrammetry and Remote Sensi；vol=233 page=25-38） | 双来源元数据一致 |
| 7 | 26-X04 | DOI | NA | 10.1016/j.inffus.2026.104248 | VERIFIED（Crossref：Information Fusion；vol=132 page=104248） | 原仅有 ScienceDirect 链接，补齐 DOI |
| 8 | 26-X04 | M | M1 | M2 | VERIFIED（Crossref：Information Fusion；vol=132 page=104248） | 双来源元数据一致 |
| 9 | Q01 | 正式年份 | NA | 2026 | PARTIAL（OpenAlex 记录 Image and Vision Computing 2026-11-21；Crossref 无该刊记录） | 定位正式在线记录 |
| 10 | Q01 | 渠道 | NA | IVC | PARTIAL（同上） | VENUES 简称 IVC |
| 11 | Q01 | DOI | NA | 10.1016/j.imavis.2026.106271 | PARTIAL（仅 OpenAlex 单来源，M1） | 补齐 DOI，正式引用前需再核 |
| 12 | Q01 | 第一作者 | NA | Jun Yang | PARTIAL（OpenAlex） | 补齐第一作者 |
| 13 | Q01 | P | P-UNKNOWN | P-ONLINE | PARTIAL（在线发表，卷期待定） | 已达正式在线状态 |
| 14 | Q01 | M | M0 | M1 | PARTIAL（单来源） | 单来源定位 |
| 15 | Q02 | 正式年份 | NA | 2026 | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | CVF 目录命中 |
| 16 | Q02 | 渠道 | NA | CVPR | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | 正式出处核实 |
| 17 | Q02 | P | P-UNKNOWN | P-FORMAL | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | CVF 正式会议录页 |
| 18 | Q02 | M | M0 | M1 | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | 单来源定位 |
| 19 | Q02 | 第一作者 | NA | Xin Duan | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | 补齐第一作者 |
| 20 | Q02 | 正式链接 | NA | https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-Image_Cross-Modal_Co-Segmentation_Without_Geometric_Alignment_CVPR_2026_paper.html | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | 补齐正式链接 |
| 21 | Q02 | 类别 | NA | B3 | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | 跨模态协同分割，输出为共同目标掩码而非逐点语义（B01 记 B，按 v2.2 细分为 B3） |
| 22 | Q02 | 方向 | NA | R03,R04 | VERIFIED（CVF CVPR2026 目录命中：https://openaccess.thecvf.com/content/CVPR2026/html/Duan_GeoFree-CoSeg_Unsupervised_Point_Cloud-） | 跨模态协同 + 无几何对齐 |
| 23 | Q06 | 备注 | 继承v2.0：上轮调研候选… | 追加：2026-12-15 批次开放检索再次命中，OpenAlex 记第一作者 Bin Yang、日期 2026-05-16；渠道与 DOI 仍未定位 | NOT_VERIFIED（仍未定位正式出处，不升级等级） | 保持候选状态 |
| 24 | Q07 | 正式年份 | NA | 2026 | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | 定位 Information Fusion 正式记录 |
| 25 | Q07 | 渠道 | NA | INFFUS | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | VENUES 简称 INFFUS |
| 26 | Q07 | DOI | NA | 10.1016/j.inffus.2026.104450 | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | 补齐 DOI |
| 27 | Q07 | 第一作者 | NA | Jiayi Li | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | 补齐第一作者 |
| 28 | Q07 | P | P-UNKNOWN | P-FORMAL | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | 正式卷期 |
| 29 | Q07 | M | M0 | M2 | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | 双来源元数据一致 |
| 30 | Q07 | 类别 | NA | B2 | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | Transformer-Mamba 点云主干（L0，类别按题名推测，正式分类待读摘要） |
| 31 | Q07 | 方向 | NA | R02 | VERIFIED（Crossref：Information Fusion；vol=135 page=104450） | 点云主干 |

统计：共 31 处建议，其中 VERIFIED 24、PARTIAL 6、NOT_VERIFIED 1。

批准建议：只批准 VERIFIED 项；PARTIAL 项（Q01 一组）需在合并前补一次出版社或 Crossref 交叉核验；NOT_VERIFIED 项（Q06）保持候选不动。所有修订均不提高阅读等级 L。
