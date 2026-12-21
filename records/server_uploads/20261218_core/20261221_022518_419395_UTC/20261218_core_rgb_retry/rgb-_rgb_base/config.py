"""本次运行实际生效的配置（由 record.write_config_py 落盘，只读留档）。"""

CONFIG = {
 "protocol_config": {
  "schema": "image_rgb_base_v1",
  "id": "rgb_sparse_50ep",
  "treatment": "rgb_original_patch",
  "research_question": "冻结 DINOv2-L/14 的原块特征，在 nuScenes-lidarseg 稀疏投影监督下能区分哪些近邻类别（尤其小目标与同块异类）；这是 §4.1 四组与 §4.2/§4.3/§4.4 的共同底座",
  "comparison": {
   "only_with": "本任务自建 RGB 基线（同数据、同协议、同评测点的后续 RGB 变体）",
   "forbidden": "不使用点云网络或 DITR 作为本线对照；本线只和自建 RGB 基线比较"
  },
  "protocol": {
   "epochs": 50,
   "batch_size": 12,
   "batch_note": "单卡全局 12 张；本入口一进程只用一个物理 GPU",
   "seed": 24549500,
   "seed_note": "仅借用同一 nuScenes 图像源记录固定抽样；50 轮是本稀疏任务拟定的完整计划，不称作者二维复现",
   "workers": 12,
   "prefetch_factor": 2,
   "optimizer": {
    "type": "AdamW",
    "max_lr": 0.001,
    "weight_decay": 0.01,
    "scope": "只有分类头（§4.1 新参数）；冻结的 DINOv2 不进优化器"
   },
   "scheduler": {
    "warmup_ratio": 0.05,
    "warmup": "前 5% 步线性预热到峰值",
    "final_lr": 1e-05,
    "decay": "预热后余弦衰减到 0.00001",
    "total_steps_source": "50 轮 × steps_per_epoch（每轮 ceil(train_frames/batch)=2345；§4.1 记作约 2344）",
    "step_rule": "只有成功更新（有有效监督像素且 loss 有限）才推进一步"
   },
   "amp": {
    "enabled": true,
    "dtype": "bfloat16",
    "scope": "冻结编码器前向（no_grad + autocast）；分类头 fp32；无 GradScaler，不需要梯度缩放",
    "skip_rule": "整批没有有效监督像素或 loss 非有限 → 该批跳过并计入 amp_skipped"
   },
   "loss": {
    "type": "cross_entropy",
    "ignore_index": -1,
    "reduction": "每图先在有效监督像素上平均，再按有有效像素的图平均；空图不产生监督"
   }
  },
  "data": {
   "dataset": "nuScenes-lidarseg 官方 train/val（DITR 预处理 info 索引 + raw 原图/原点）",
   "camera": "CAM_FRONT",
   "camera_note": "只读单张前视 RGB；训练与推理都不输入点云",
   "input_hw": [
    378,
    672
   ],
   "native_hw_expected": [
    900,
    1600
   ],
   "native_hw_note": "原图尺寸从 JPEG 读取后使用；常量只作核对，不参与计算",
   "train_frames": 28130,
   "validation_frames": 6019,
   "temporal": "无时序（单帧）",
   "three_dimensional_input": "无（点云只在离线生成稀疏目标与评测口径中出现）"
  },
  "labels": {
   "source": "训练/验证帧自身的标注点投影（离线；帧内关键帧点，不聚合 sweeps）",
   "projection": "pointcloud_lab.proposal_data.camera_geometry（clean 条件、单相机），z>0 且有限且在图内",
   "same_pixel": "像素号 = round(u), round(v)（378×672 输入栅格的像素中心）；同像素只保留最近正深度点",
   "depth_tie_tolerance_m": 0.001,
   "depth_tie_rule": "最近深度的并列集合（|z - z_min| <= 容差）里出现两个以上类别 → 该像素整体忽略；同类别并列只留最近一个",
   "ignore": "无标签点（原始 lidarseg 映射为 -1）、越界、非正深度都不产生监督",
   "transform": "目标随图像变换同步映射：水平翻转只改横坐标 u -> (W-1) - u，标签不插值",
   "evaluation_points": "先用几何+标注在连续原像素坐标上固定同一批评测点，再让任意分辨率预测在这些点上双线性回采",
   "coordinate_map": "原图连续坐标 → 输入栅格 (u+0.5)*s-0.5（s=672/1600=378/900），与 PIL BILINEAR / align_corners=False 同口径"
  },
  "model": {
   "name": "vit_large_patch14_reg4_dinov2",
   "timm_note": "timm.create_model(..., pretrained=True, num_classes=0, img_size=(378,672), dynamic_img_size=True)；HF_HOME=paths.hf_cache 且 HF_HUB_OFFLINE=1，缓存缺失直接报错",
   "frozen": true,
   "frozen_note": "构造时 requires_grad_(False) + eval；不进优化器；审计见 setup.audit_frozen",
   "channels": 1024,
   "patch": 14,
   "grid": [
    27,
    48
   ],
   "hidden": 128,
   "classes": 16,
   "head": "1×1 卷积 1024→128 → GELU → 1×1 卷积 128→16",
   "head_seed": 24549500,
   "head_seed_note": "确定性初值；§4.2 三个变体必须复用同一分类头初值",
   "resample": "27×48 粗 logits 在连续原像素坐标上用 grid_sample(align_corners=False) 双线性回采（等价于先上采样到原坐标再取点，且与预测分辨率无关）"
  },
  "augmentation": {
   "brightness": 0.4,
   "contrast": 0.4,
   "saturation": 0.2,
   "hue": 0.1,
   "flip": 0.5,
   "order": "亮度 → 对比度 → 饱和度 → 色调 → 水平翻转",
   "random_stream": "每帧 default_rng(sample_seed(seed, epoch, index))，与全局 RNG、worker 数无关",
   "normalization": "ImageNet 均值/方差（DINOv2 口径）",
   "validation_augmentation": "无（每轮普通验证 = 原图、无增强）"
  },
  "validation": {
   "per_epoch": true,
   "frames": 6019,
   "selection": "每轮验证集投影有效位置上的 16 类稀疏 mIoU 最高者；同分保留较早轮",
   "best_checkpoint": "model/model_best.pth",
   "resume_checkpoint": "model/model_resume.pth（覆盖式，正常结束后删除）"
  },
  "evaluation": {
   "primary": "验证集投影有效像素上的稀疏 mIoU（16 类，只在有真值支持的类上平均）",
   "also": [
    "miou_all16（16 类等权，无并集记 0）",
    "mAcc",
    "OA",
    "逐类 IoU/TP/FP/FN/support",
    "每类监督覆盖",
    "场景×16×16 混淆矩阵"
   ],
   "not": [
    "密集图像 mIoU",
    "点云全场 mIoU",
    "TTA（二维任务不设）"
   ],
   "metric_scope": "这是「投影到的标注像素上的稀疏 mIoU」，不是密集图像 mIoU，也不是点云全场 mIoU"
  },
  "variants": {
   "implemented": [
    "rgb_original_patch"
   ],
   "deferred": [
    "multilayer_equal_capacity",
    "semantic_detail",
    "intra_patch_rgb"
   ],
   "deferred_note": "§4.2 的多层等容量 / 语义与细节 / 块内 RGB 细化只留接口桩（model.MultilayerEqualCapacity 等，构造即 NotImplementedError），由后续包实现，避免本包与后续包重复实现"
  },
  "records": {
   "epochs_csv": [
    "epoch",
    "train_images",
    "train_valid_pixels",
    "train_empty_images",
    "train_batches",
    "train_updates",
    "amp_skipped",
    "train_loss_total",
    "lr_first/last/min/max",
    "val_loss",
    "val_sparse_miou",
    "val_miou_all16",
    "val_macc",
    "val_oa",
    "逐类 val_iou/support/tp/fp/fn、train_support",
    "best_epoch",
    "best_val_sparse_miou",
    "train_seconds",
    "val_seconds",
    "train/val_peak_gpu_mb",
    "scene_confusion",
    "scene_frames",
    "scene_source"
   ],
   "trajectory": "trajectory.jsonl 每 20 步一行（epoch/step/lr/loss/有效像素/显存）",
   "scene_confusion": "scene_confusion.npz（验证集 场景×16×16，按帧所属 scene）",
   "config_py": "config.py（本次实际生效配置，只读留档）"
  },
  "protocol_source": {
   "data_labels_model_lr_augmentation_selection": "docs/EXPERIMENT_PROPOSALS.md §4.1「用现有 nuScenes 做 RGB 独立预测」（基线段 + 自定义完整周期建议 + 能证明什么）",
   "four_groups": "docs/EXPERIMENT_PROPOSALS.md §4.1 组名表（原块语义 / 多层等容量 / 语义与细节 / 块内 RGB 细化）",
   "deferred_interface": "docs/EXPERIMENT_PROPOSALS.md §4.2 第 1-4 步（第 12/18/24 层、3×3 低通、34 维块内 RGB、零初始化增量）",
   "records": "docs/EXPERIMENT_PROPOSALS.md §10.1 每轮记录字段与数值口径",
   "workspace_rules": "AGENTS.md §5 目录、§6 复用、§7 最小实现、§10 交付"
  },
  "unverified": [
   "info 索引里相机/标定字段的实际位置：cams[CAM_FRONT][sensor2lidar_rotation / sensor2lidar_translation / camera_intrinsics / data_path]、lidar_path、gt_segment_path、scene_token、lidar_token/token。本机没有服务器数据，未核对真实 pickle 的键名（写错会在第一帧读图/投影时就报错，不会静默）",
   "nuScenes CAM_FRONT 原图是否为 900×1600（代码以 JPEG 实际尺寸为准，常量只做核对）",
   "DINOv2-L/14 是否真的从 paths.hf_cache 离线加载成功（缓存缺失时 timm 会报错；未做权重内容校验）",
   "训练集帧数 28130 与官方 lidarseg trainval 划分一致（代码只在不是 28130 时告警并记录）",
   "稀疏投影点是否覆盖全部 16 类（用 labels.py --split train/val 的 --audit 在服务器上核对）"
  ]
 },
 "values": {
  "epochs": 50,
  "batch_size": 12,
  "seed": 24549500,
  "max_lr": 0.001,
  "weight_decay": 0.01,
  "warmup_ratio": 0.05,
  "final_lr": 1e-05,
  "amp": "bfloat16",
  "workers": 12,
  "prefetch_factor": 2,
  "input_hw": [
   378,
   672
  ],
  "camera": "CAM_FRONT",
  "hidden": 128,
  "classes": 16,
  "train_frames": 28130,
  "validation_frames": 6019,
  "tie_tolerance_m": 0.001,
  "augmentation": {
   "brightness": 0.4,
   "contrast": 0.4,
   "saturation": 0.2,
   "hue": 0.1,
   "flip": 0.5
  },
  "variants": [
   "multilayer_equal_capacity",
   "semantic_detail",
   "intra_patch_rgb"
  ]
 },
 "subset_limit": null,
 "paths": {
  "data_root": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR",
  "train_info": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_train.pkl",
  "val_info": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_val.pkl",
  "hf_cache": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache",
  "ditr_root": "/home/jovyan/zzx/pointcloud_repro/DITR",
  "paths_file": "/home/jovyan/zzx/pointcloud/runs/full_training/20261218_core_rgb_retry/paths.effective.json"
 },
 "metric_scope": "稀疏 mIoU：只在投影到的 nuScenes-lidarseg 标注像素上计算；不是密集图像 mIoU，也不是点云全场 mIoU",
 "forbidden_controls": "不使用点云网络或 DITR 作为本线对照；本线只与自建 RGB 基线比较",
 "offline_environment": {
  "hf_home": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache",
  "hf_hub_cache": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache/hub",
  "hf_hub_offline": true,
  "transformers_offline": true
 }
}
