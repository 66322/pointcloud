# A01 AnyUp 五方案同点集评测

固定 EXP-L2 control 四层融合末轮权重。原始点上比较 NATIVE、BILINEAR、AnyUp、HIGHRES 和 UPRGB。BILINEAR 与 AnyUp 共用 27×48 DINOv2 特征，输出 37×66 网格，AnyUp 额外使用 378×672 RGB 引导。HIGHRES 和 UPRGB 编码前者的真实大图及后者的插值放大图。NATIVE 保留 27×48。

同一条件、同一帧分别前向五个方案，在内存对齐原始点并计算共同可见点交集。报告全场、交集，以及固定前视/其他相机/六路盲区、距离、边界、密度与薄结构类的混淆矩阵；保留逐相机覆盖率、混类 patch、AnyUp 相对双线性的净纠错和各阶段计时。37×66 的图像坐标与特征采样匹配，模糊沿用 RGB 质量组的中央高斯定义。

## 服务器

在 full_training/ 下使用本批次输出根目录。路径配置设置 ditr_root、config、data_root、hf_cache、l2_control_weight、anyup_repo、anyup_commit、anyup_paper_weight。首次可用 --limit 2 检查真实评测链路，正式评价用完整 6,019 帧并使用另一输出目录。

```bash
PATHS=/abs/paths.json OUT_ROOT=/abs/a01-check bash reproduction/A01_anyup/run.sh prepare
PATHS=/abs/paths.json OUT_ROOT=/abs/a01-check bash reproduction/A01_anyup/run.sh eval clean 0 --limit 2
PATHS=/abs/paths.json OUT_ROOT=/abs/a01-full bash reproduction/A01_anyup/run.sh eval clean 0
```

正式条件为 clean、yaw_m3、yaw_p3、blur、only_front，每个条件同时评五案。每个输出有 summary.json、status.json 和生效配置。启动批次前先核对 AnyUp 官方检出与权重。项目真实 GPU 指标待服务器执行。未登记的弱光、运动模糊和平移保持为条件候选。

作者固定提交、权重地址、校验和与各实验组详细定义见 [protocol.json](protocol.json)。 [AnyUp 作者仓库](https://github.com/wimmerth/anyup)
