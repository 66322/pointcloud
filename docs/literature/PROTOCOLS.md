# 数据集和评测协议基线卡

本表用于分类和对账，不代表项目已经下载、运行或验证全部数据集。来源未核到的细节用 NA。每个论文必须独立填写实际协议，不可用数据集默认值补造论文设置。

| 数据集 | 基础事实及默认对账口径 | 需额外检查 | 官方或作者入口 |
|---|---|---|---|
| nuScenes-lidarseg | 1000 scenes，标准 train/val/test 700/150/150；trainval 共850；6 RGB camera + LiDAR（另有雷达等）；原始32类映射到评测16类；逐点3D mIoU | val/test/mini；关键帧、历史 sweeps、类别映射、ignore、全场评测与自定义 FOV 子集分别记录；六相机不意味着所有点都可见；不能假设有RGB逐像素语义标注 | https://www.nuscenes.org/nuscenes?tutorial=lidarseg_panoptic ; https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/lidarseg/README.md |
| SemanticKITTI | LiDAR 逐点语义分割；标准单扫描19评测类；常用 train 00–07,09,10 / val 08 / test 11–21；前向相机可作为辅助输入，需明确选择哪路 | 不把整个 KITTI 采集系统说成只有一台相机；全场与前视FOV子集不得混比；单/多扫描、映射及同步 | https://semantic-kitti.org/dataset ; https://github.com/PRBonn/semantic-kitti-api |
| SemanticSTF | 恶劣天气逐点标注，原始STF重新标注；雨、雪、雾等；可研究跨域与天气鲁棒性 | 标签映射、split、相机文件可用性、训练是否接触目标域；类数按所用配置核对，禁止混比直接监督与零样本域泛化 | https://github.com/xiaoaoran/semanticstf |
| S3DIS | 室内点云；常用 Area 5 或 6-fold，不互换 | RGB来源（逐点颜色与独立图像不同）、类别、拆分、预训练 | 原论文/数据入口待逐项核验 |
| ScanNet v2 | 室内RGB-D重建与3D语义 | 20类协议、val/test、使用帧、坐标及外部数据按官方版本确认 | https://www.scan-net.org/ |
| ScanNet++ | 室内高质量三维场景 | 版本、标签集合及语义benchmark、RGB来源 | https://scannetpp.mlsg.cit.tum.de/ |
| Waymo Open Dataset | 车载多传感器候选 | 具体语义分割版本、相机和LiDAR标注、split/类数；未核不得默认 | https://waymo.com/open/ |

## 每条性能记录（独立于论文索引）

| ID | 数值来源 | 模型/版本 | 数据集/split | 全场/FOV | 类数/ignore | 训练模态 | 推理模态 | 外部预训练 | TTA/sweeps | mIoU % | 训练预算/seed | 权重/日志/表号 | 可比组 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

- 数值来源：作者报告 / 官方权重本地验证 / 本地自训；三者分行。全场、FOV、val、test、TTA、标签映射、外部数据不同不宣称严格同条件提升。对训练多模态、推理纯点云单列资源；无图消融不等于独立纯点云主干。
- 鲁棒性：自然不可见和人为相机掉线分开；记录相机数量和位置、退化类型/强度、投影偏差、mIoU/mCE/mRR的精确定义。报告边界、距离、逐类指标时明确划分。
- 本项目初筛 Batch 6/单种子等训练设置以仓库现行计划为准，非文献默认值；不能仅凭文件推断实际运行。正式实验另行审批。
