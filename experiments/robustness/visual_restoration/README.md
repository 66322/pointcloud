# B35 图像修复与退化补偿

## 为什么做

图像退化（夜间、雨雾、过曝、运动模糊）时，冻结的 DINOv2 特征会整体偏移。
问题不是"能不能把图修好看"，而是：**先修再融 是否优于 直接融？**

## 研究问题与方法

| 方法（历史编号） | 路线 | 机制 |
|---|---|---|
| `b35_rgb_restore` | 像素域 | 在 RGB 上做局部中心增亮/对比修正，再提特征 |
| `b35_feature_restore` | 特征域 | 不修像素，只对 DINOv2 特征做补偿 |
| `b35_depth_filter` | 排除法 | 用点云相对距离把"投影 token 内不是最近表面"的区域过滤掉，**不修而是不信** |
| `b29_drop_*`（旁支） | 注入跳过 | `install_dino_skip`：整段跳过图像注入，用于衡量"图像不参与"的下界 |

**关键对照**：修复必须与"同样的退化但不修复"配对比较。
`darken_center` 就是**可复现的合成退化**（中心区域压到 25% + ImageNet 归一化黑电平），
`rgb_squared_error` 度量修复前后差异 —— 防止"修复"把图改成另一张。

## 关键判据

```
projected_range_keep(data, maps, patch, margin_m=1.0)
  逐 (点, 相机) 判断：该 token 内点云相对距离 <= 最近表面 + margin_m
  即"这个像素看到的就是这个点"；否则该点在该相机不可信。
```

## 代码分工

| 文件 | 职责 |
|---|---|
| `restoration.py` | `darken_center`（退化模拟）、`rgb_squared_error`（差异度量）、`projected_range_keep`（距离一致性掩码）、`install_dino_skip`（跳过注入）、`install_restoration`（三种修复安装）。约 115 行 |

依赖：torch + 共享原语（`model_result`、`point_validity`）+ `paired_decode`（**迁移债 D9**，仍是运行时辅助）。

## 如何运行

**本目录是独立实验**：机制在 `restoration.py`，接线在 `install.py`，配置在 `configs/`，
入口是本目录的 `train.py` / `evaluate.py`（经 `experiments/_runtime.py`，**不 import `pointcloud_lab`**）。

```bash
# 本机链路验证（CPU、无数据）：四臂各 2 步
for arm in control b35_rgb_restore b35_feature_restore b35_depth_filter; do
  python experiments/robustness/visual_restoration/train.py     --config experiments/robustness/visual_restoration/configs/b35_restoration_2ep.json     --backend mock --steps 2 --arm $arm --out runs/_b35_$arm
done
python experiments/robustness/visual_restoration/evaluate.py   --checkpoint runs/_b35_b35_rgb_restore/checkpoint.pth --backend mock --out runs/_b35_eval
```

本机实测（mock，2 步，首步 loss / 变更参数）：`control` 2.835364（37）/ `b35_rgb_restore` 2.912904（41）/
`b35_feature_restore` 2.842502（39）/ `b35_depth_filter` 2.825509（37）。
两条修复臂有额外损失（`lab_restore_loss`），control 与 depth_filter 没有 —— 修复正则只在该生效的臂生效。

**mock 限制**：没有真实 RGB，取 `image_pixels` 前 3 通道当"假 RGB"；特征臂的退化在特征域做（中心压暗 0.25），
与 RGB 退化同构但不等价。真实训练必须在服务器上用真实图像验证。

## 已有结果


- 回执侧：B35 相关 job 分布在同一批 `EXP-B-IMG` / `EXP-B-QUALITY` 里；
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史观察：特征域修复比像素域修复更稳（像素域易引入新伪影），但这需要按本实验协议复核。

## 限制

- `darken_center` 是**合成**退化，与真实雨雾/夜间分布不同；用它得出的结论不能直接外推到真实退化。
- `rgb_squared_error` 只度量差异大小，**不度量方向**：把图修成另一张同样"差异小"的图也会通过。
- `projected_range_keep` 依赖 `coord` 的欧氏距离与 `image_coord` 的像素对齐；`patch` 不一致会静默算错。
- `install_dino_skip` 里有函数内导入（`pointcloud_lab.inference_profile`），部署路径仍属共享运行时（债 D9）。

## 迁移说明

`restoration.py` 由 `pointcloud_lab/visual_restoration.py` 逐字复制（2026-12-10，逻辑未改）。
**发现并修正了一处复制陷阱**：原文件 `install_dino_skip` 内部有相对导入 `from .inference_profile import deploy_path`，
复制后解析成不存在的包；已改为显式 `from pointcloud_lab.inference_profile import deploy_path` 并登记为债 D9。
（逐字复制无法覆盖函数内的惰性相对导入 —— 这是本类迁移的已知盲区，后续迁移需检查 `from .` 出现在函数体内的情况。）
