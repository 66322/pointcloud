# B33 图像特征有效池化（visual pooling）

## 为什么做

DITR 把六路相机的 DINOv2 特征按投影赋到点上，再随 PTv3 的多级 max pooling 一起下采样。
但**多级 max 池化会穿过"无效投影"**：某点在某相机不可见、或落在图像范围外时，
图像特征位是占位值，池化仍会把它当候选参与 max/mean，等于让噪声参与融合。
本机制让视觉归约只看**有效观测**，并按不同权重聚合。

## 研究问题

在同样的有效掩码下，视觉特征怎么归约最好？

| 方法（历史编号） | 归约方式 | 备注 |
|---|---|---|
| `valid_pool` / `valid_mask` / `valid_both` | 掩码后 max / 注入端掩码 / 两者并用 | 对照基线 |
| `b33_mean` | 有效点算术平均 | 去掉 max 的极值敏感性 |
| `b33_masked_mean` | 仅有效点参与（等价 mask 均值） | 与上者的实现对照 |
| `b33_support_mean` | 以观测支撑度为权 | 多相机命中次数加权 |
| `b33_geometry_mean` | 点到池化中心的几何距离衰减为权 | 空间一致性 |
| `b33_learned_geometry_mean` | 同上，强度可学习 | 引入 1 个标量参数 |

## 实现

- 用 `MethodType` 把 4 级 `SerializedPooling.forward` 换成带有效掩码的版本；
- `valid_mask` / `valid_both` 另外替换 `SerializedUnpooling.forward`，在注入处再掩一次；
- 池化前后保存/恢复 `image_feat`，因为可追踪的 skip parent 引用同一对象；
- 层级数不符（不是 4 池化 + 4 反池化）直接 `ValueError`，不做静默降级。

## 代码分工

| 文件 | 职责 |
|---|---|
| `hook.py` | **本实验唯一代码**：方法表、三种归约、两个 forward、`install(model, api, method)`。只依赖 torch，不导入 `pointcloud_lab` |
| （共享） | 模型构建、数据管道、训练/评测循环仍由仓库共享底盘提供；本实验不复制训练入口 |

上游契约（调用方保证）：`model.backbone` 含 4×`SerializedPooling` + 4×`SerializedUnpooling`；
点字典含 `image_feat` 与 `lab_image_valid`。

## 如何运行

**本目录是独立实验**：机制在自己的 `hook.py`，配置在自己的 `configs/`，入口是本目录的 `train.py` / `evaluate.py`（用 `experiments/_runtime.py` 的循环，不经过 pointcloud_lab）。

```bash
# 本机链路验证（CPU、无数据）：三个臂各 1–3 步
for arm in valid_both b33_masked_mean b33_support_mean; do
  python experiments/decoder/visual_pooling/train.py     --config experiments/decoder/visual_pooling/configs/b33_pooling_2ep.json     --backend mock --steps 2 --arm $arm --out runs/_b33_$arm
done
python experiments/decoder/visual_pooling/evaluate.py   --checkpoint runs/_b33_b33_support_mean/checkpoint.pth --backend mock --out runs/_b33_eval

# 服务器真实训练（同一配置，换 --backend upstream 与 --paths）
python experiments/decoder/visual_pooling/train.py   --config experiments/decoder/visual_pooling/configs/b33_pooling_2ep.json   --paths configs/paths.local.json --backend upstream --arm b33_support_mean --out runs/b33_support
```

本机实测（mock，1 步）：`valid_both` 2.613386 / `b33_masked_mean` 2.625863 / `b33_support_mean` 2.625803 —— 三种归约真的走不同计算路径。

## 已有结果


- 回执侧：B33 相关方法有 job 登记（`EXP-B-POINT` 等），但**具体 mIoU 未从回执中提取回填**。
- 已知科研结论（来自历史分析，非本目录复算）：有效池化曾出现首步非有限值失败（`valid_pool` / `valid_both`），属执行问题，不等于算法无效。

## 限制

- 几何加权的 `spacing` 依赖同簇内点距分布；极稀疏簇上权重退化，已用 `clamp_min` 兜底但未做敏感性分析。
- 学习版只加 1 个标量（`lab_geometry_gain`），不是完整学习权重函数。
- 4/4 层级假设绑定当前 DITR 结构；换骨干需重写安装函数，这是刻意保留的硬约束。

## 迁移说明

本目录由 `pointcloud_lab/validity.py` 中的 B33 部分复制而来（2026-12-10，逻辑未改）。
迁移期由 `tests/test_visual_pooling_consistency.py` 守护；旧模块删除后该守卫一并移除。
