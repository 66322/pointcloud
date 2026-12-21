"""本次运行实际生效的配置（由 train.py 落盘，只读留档）。"""

CONFIG = {
 "protocol_config": {
  "id": "learned_matching_40ep",
  "note": "§5.2 学习式局部匹配（方法 A 局部像素目标 / 方法 B 相机坐标目标）共享同一条数据、特征与评测。本文件与 paths.py 常量由 verify_protocol 逐项核对，改协议必须两边同时改。",
  "protocol": {
   "epochs": 40,
   "batch_size": 4,
   "seed": 20261101,
   "seed_source": "候选种子：复用 L2 的数据干预参照以便重复抽样，与原论文种子无关（不是作者种子）",
   "optimizer": "Adam",
   "max_lr": 0.0002,
   "weight_decay": 1e-06,
   "scheduler": "cosine",
   "final_lr": 2e-06,
   "amp": true,
   "workers": 6,
   "prefetch_factor": 2,
   "device": "cuda:0",
   "grad_clip": null
  },
  "image": {
   "input_hw": [
    378,
    672
   ],
   "native_hw": [
    900,
    1600
   ],
   "patch": 14,
   "grid": [
    27,
    48
   ],
   "cameras": [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT"
   ],
   "pixel_space": "全部像素指标属于 378×672 网络输入像素"
  },
  "model": {
   "dino": "vit_large_patch14_reg4_dinov2",
   "dino_frozen": true,
   "image_channels": 1024,
   "hidden": 128,
   "geometry_channels": [
    32,
    64,
    96,
    128
   ],
   "geometry_strides": [
    2,
    2,
    2,
    1
   ],
   "geometry_kernel": 3,
   "max_points": 2048,
   "depth_scale_m": 80.0
  },
  "matching": {
   "candidate_rows": 3,
   "candidate_columns": 7,
   "stride_px": 14,
   "fine_range_px": 7.0,
   "clip_px": 64.0,
   "hits": [
    2,
    5,
    10
   ],
   "smooth_l1_beta_px": 2.0,
   "smooth_l1_beta_m": 0.5,
   "reject_bce_weight": 0.1,
   "reject_threshold": 0.5,
   "robust_trim": 0.8,
   "robust_iterations": 3,
   "min_fit_points": 3
  },
  "sampling": {
   "clean_probability": 0.2,
   "yaw_max_deg": 4.0,
   "tx_max_m": 0.3,
   "distance_edges": [
    0.0,
    20.0,
    40.0
   ],
   "band_names": [
    "0-20",
    "20-40",
    "40+"
   ]
  },
  "validation": {
   "frames": 6019,
   "camera_rule": "固定每帧一台相机：按帧号轮换六路（index % 6）",
   "condition_rule": "按帧号平衡分配七种条件（index % 7）",
   "conditions": [
    "clean",
    "yaw_m1",
    "yaw_p1",
    "yaw_m3",
    "yaw_p3",
    "tx_m020",
    "tx_p020"
   ],
   "condition_values": {
    "clean": [
     0.0,
     0.0,
     0.0
    ],
    "yaw_m1": [
     -1.0,
     0.0,
     0.0
    ],
    "yaw_p1": [
     1.0,
     0.0,
     0.0
    ],
    "yaw_m3": [
     -3.0,
     0.0,
     0.0
    ],
    "yaw_p3": [
     3.0,
     0.0,
     0.0
    ],
    "tx_m020": [
     0.0,
     -0.2,
     0.0
    ],
    "tx_p020": [
     0.0,
     0.2,
     0.0
    ]
   },
   "generalization_conditions": [
    "pitch_m1",
    "pitch_p1",
    "pitch_m2",
    "pitch_p2",
    "combo_p3_tx020_pitch15"
   ],
   "generalization_note": "俯仰与组合偏差在训练中从未出现，只能据实报告失配，不得当训练分布成绩",
   "selection": "整体验证点截断平均重投影误差最小（同分保留较早轮）；同时列正常输入误修率"
  },
  "augmentation": {
   "brightness": 0.4,
   "contrast": 0.4,
   "saturation": 0.2,
   "hue": 0.1,
   "geometric": false,
   "note": "§5.2 仅颜色扰动，关闭未同步几何增强（不翻转、不抖动点云）"
  },
  "scoring": {
   "denominator": "原始参考点集合（名义标定下图内的抽样点），修正前后同一批点",
   "clip_px": 64.0,
   "rejected_counts_as": 64,
   "out_of_frame_counts_as": 64,
   "accepted_only": "另报接受样本的未截断统计",
   "forbidden": "不得只在两方法都接受的点上宣称总体改进"
  },
  "scope": {
   "is_paper_reproduction": false,
   "note": "本包不是论文复现；两方法都只研究匹配本身，不接语义分割"
  }
 },
 "values": {
  "epochs": 40,
  "batch_size": 4,
  "seed": 20261101,
  "optimizer": "Adam",
  "max_lr": 0.0002,
  "weight_decay": 1e-06,
  "scheduler": "cosine",
  "final_lr": 2e-06,
  "amp": true,
  "workers": 6,
  "prefetch_factor": 2,
  "device": "cuda:0",
  "dino": "vit_large_patch14_reg4_dinov2",
  "dino_frozen": true,
  "image_channels": 1024,
  "hidden": 128,
  "geometry_channels": [
   32,
   64,
   96,
   128
  ],
  "geometry_strides": [
   2,
   2,
   2,
   1
  ],
  "max_points": 2048,
  "candidate_rows": 3,
  "candidate_columns": 7,
  "candidate_stride_px": 14,
  "fine_range_px": 7.0,
  "clip_px": 64.0,
  "hits": [
   2,
   5,
   10
  ],
  "smooth_l1_beta_px": 2.0,
  "smooth_l1_beta_m": 0.5,
  "reject_bce_weight": 0.1,
  "reject_threshold": 0.5,
  "clean_probability": 0.2,
  "yaw_max_deg": 4.0,
  "tx_max_m": 0.3,
  "distance_edges": [
   0.0,
   20.0,
   40.0
  ],
  "validation_frames": 6019,
  "validation_conditions": [
   "clean",
   "yaw_m1",
   "yaw_p1",
   "yaw_m3",
   "yaw_p3",
   "tx_m020",
   "tx_p020"
  ],
  "generalization_conditions": [
   "pitch_m1",
   "pitch_p1",
   "pitch_m2",
   "pitch_p2",
   "combo_p3_tx020_pitch15"
  ],
  "augmentation": {
   "brightness": 0.4,
   "contrast": 0.4,
   "saturation": 0.2,
   "hue": 0.1
  },
  "geometric_augmentation": false,
  "input_hw": [
   378,
   672
  ],
  "cameras": [
   "CAM_FRONT",
   "CAM_FRONT_RIGHT",
   "CAM_BACK_RIGHT",
   "CAM_BACK",
   "CAM_BACK_LEFT",
   "CAM_FRONT_LEFT"
  ]
 },
 "subset_limit": null,
 "paths": {
  "data_root": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR",
  "train_info": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_train.pkl",
  "val_info": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_val.pkl",
  "hf_cache": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache",
  "ditr_root": "/home/jovyan/zzx/pointcloud_repro/DITR",
  "paths_file": "/home/jovyan/zzx/pointcloud/runs/full_training/20261218_core/paths.effective.json"
 },
 "selection_metric": "fitted 变体全点截断平均可重投影误差最小（上限 64 px，拒绝/无输出/图外记 64）",
 "pixel_space": "全部像素指标与阈值属于 378×672 网络输入像素",
 "scoring": {
  "denominator": "原始参考点集合（名义标定下图内的抽样点），修正前后同一批点",
  "clip_px": 64.0,
  "rejected_counts_as": 64,
  "out_of_frame_counts_as": 64,
  "accepted_only": "另报接受样本的未截断统计",
  "forbidden": "不得只在两方法都接受的点上宣称总体改进"
 }
}
