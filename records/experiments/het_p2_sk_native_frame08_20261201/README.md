# EXP-HET-P2-SK 官方验证首帧读取

2026-12-01 01:11（北京时间），本地 Windows CPU 执行，代码 `df1f5893135558f03e34baed7f41df59008b6d49`。从 KITTI 官方 Odometry 档案读取序列 08 首帧点云、`image_2`、`P2/Tr` 标定和时间表。从 SemanticKITTI 官方标签档案取得对应 `000000.label`。下载使用范围读取。Git 仅保存统计与来源。[KITTI 档案](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) · [SemanticKITTI 标签](https://semantic-kitti.org/dataset.html) · [原始统计](summary.json) · [状态](status.json)

| 统计分母 | 点数 | 几何覆盖点数 | 左前视覆盖率 |
|---|---:|---:|---:|
| 全部原始点 | 123,389 | 19,961 | 16.18% |
| 19 类有效标签 | 116,465 | 17,521 | 15.04% |

原图尺寸 1226×370。以独立的齐次矩阵 `P2 @ Tr` 逐点核对有效投影坐标。时间表含 4,071 个扫描时间，当前文件集含第一帧。标签映射以单扫原生 19 类为准。这项结果支持原生读入、点序、投影和首帧分母检查。覆盖率受单帧场景影响。完整 08、服务器 CUDA、正式训练/评价和跨数据集比较仍待执行。
