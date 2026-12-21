"""本次运行实际生效的配置（由 record.write_config_py 落盘，只读留档）。"""

CONFIG = {
 "protocol_config": {
  "schema": "image_rgb_feature_variants_v1",
  "id": "rgb_feature_variants_50ep",
  "treatments": {
   "multilayer_equal_capacity": "rgb_variant_multilayer_equal_capacity",
   "semantic_detail": "rgb_variant_semantic_detail",
   "intra_patch_rgb": "rgb_variant_intra_patch_rgb",
   "intra_patch_shuffled": "rgb_variant_intra_patch_shuffled"
  },
  "research_question": "在「原块语义」基线上（冻结 DINOv2-L/14 末层 + 线性头），把中间层语义、低频/局部差异分工、块内 RGB 与块内坐标分别加入同一分类头，能否在投影到的稀疏标注像素上更好地区分近邻类、小目标和同块异类；块内坐标打乱后收益是否消失（检验是否真需要空间关系）",
  "comparison": {
   "groups": {
    "multilayer_equal_capacity": "对照 experiments/image/_rgb_base 的原块语义（同数据、同协议、同评测点）",
    "semantic_detail": "对照 multilayer_equal_capacity（同为增容，差别只在分频）",
    "intra_patch_rgb": "对照 semantic_detail（只加块内 RGB 与块内坐标）",
    "intra_patch_shuffled": "对照 intra_patch_rgb（同结构同参数量，只把块内坐标在同块内置换）"
   },
   "only_with": "本任务自建 RGB 基线（同数据、同协议、同评测点的 RGB 变体）",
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
    "scope": "只有本组可训练分支与分类头（§4.1 新参数）；冻结的 DINOv2 不进优化器"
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
    "scope": "冻结编码器前向（no_grad + autocast）；可训练分支与分类头 fp32；无 GradScaler，不需要梯度缩放",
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
   "head_seed_note": "确定性初值；四组必须复用底座 initialize_head 的同一初值（HEAD_SEED=24549500）",
   "resample": "27×48 粗 logits 在连续原像素坐标上用 grid_sample(align_corners=False) 双线性回采（等价于先上采样到原坐标再取点，且与预测分辨率无关）",
   "layer_numbers": [
    12,
    18,
    24
   ],
   "layer_numbers_note": "1-based Transformer 块号（ViT-L 共 24 块，第 24 块即最后一层）；多层组用三层，分频/块内 RGB 组用第 12/18 层、第 24 层槽零填充",
   "reduced_channels": 64,
   "hidden_input_channels": 290,
   "hidden_input_note": "64 维末层语义 + 第 12/18/24 层中间层变化各 64 维（未用槽填零）+ 34 维块内通道（不用块内 RGB 时填零）",
   "detail_channels": 32,
   "side_channels": 34,
   "side_channels_note": "32 维块内 RGB 细节 + 2 维块内横纵相对坐标；不用块内 RGB 的两组按同一尺寸填零（不省略）",
   "lowpass": "3×3 归一化低通（均值），边缘复制填充；分频组以 [低通, 原值-低通] 作为 128 维频带",
   "band_note": "多层组不分频：原特征同时喂两个频带槽（[R,R]），与分频组共用同一 128→64 merge，参数量完全一致",
   "hidden_layer": "§4.2 第 2 步：64 维隐藏层 = Linear 290→64 + GELU，输入是「该位置」的末层 64 维语义、第 12/18/24 层中间层变化（未用槽填零）与 34 维块内通道（不用块内 RGB 时填零）",
   "intra_patch_rgb": "归一化图像经两次 3×3/stride 2/pad 1 卷积（3→16→32）+GELU 到 95×168；在投影位置双线性读取；读图坐标按卷积中心口径换算（输出 j 的中心在输入 4j；用特征图自身 95×168 算归一化坐标）",
   "coordinate_range": "块号 floor((u+0.5)/14)（= 像素号 round(u)//14，边界在 14k+13.5）；块内相对偏移 (u-(14k+6.5))/14 与 (v-(14j+6.5))/14，取值 −0.5~0.5",
   "shuffle_rule": "打乱对照：块内按（块号, 块内坐标量化散列）排序 + 由（块号, 块内点数, seed）派生的块内循环移位；不跨块、不消耗 RNG、同一批输入逐位一致",
   "zero_initialised": "只有 1024 维增量的末层 delta（Linear 64→1024）权重与偏置零初始化；隐藏层与逐通道门控为普通初值。step 0 时 delta 输出 0 ⇒ 增量 0，四组输出与底座原块语义逐元素相同",
   "gate": "§4.2 第 3 步：逐通道门控 = Linear 64→1024 → sigmoid，缩放 delta 的 1024 维增量；增量加回该点末层特征后走同一分类头（同一头差分，step 0 严格为 0）",
   "increment": "inc = gate ⊙ delta(hidden)；logits = sample_at(head(F), uv) + head(Fp+inc) − head(Fp)，Fp = sample_at(F, uv)"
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
    "multilayer_equal_capacity",
    "semantic_detail",
    "intra_patch_rgb",
    "intra_patch_shuffled"
   ],
   "deferred": [
    "multilayer_equal_capacity",
    "semantic_detail",
    "intra_patch_rgb"
   ],
   "deferred_note": "兼容键：底座 paths.verify_protocol 会逐字核对 variants.deferred（底座把这三组列为接口桩）。本包已在 experiments/image/rgb_feature_variants 实现这三组，并另加 intra_patch_shuffled 打乱对照；真正实现的四组见 implemented",
   "shared": "四组共用同一冻结 DINOv2-L/14、同一分类头初值（HEAD_SEED）、同一标签与评测点、同一增强/调度/选模；差别只在残差增量分支的输入与块内 RGB 支路"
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
   "config_py": "config.py（本次实际生效配置，只读留档）",
   "variant_identity": "summary.json 的 model 字段（model.describe()）记 treatment/variant/group/参数分解；检查点身份里也有 treatment，四组权重不能互串",
   "mechanism_evidence": "model.last_stats 提供门控均值与 1024 维增量绝对均值；同块异类/块内特征变化等专项分组按 §4.2 第 4 步在评测端另行统计（本包未实现专项统计入口）"
  },
  "protocol_source": {
   "four_groups": "docs/EXPERIMENT_PROPOSALS.md §4.1 组名表（原块语义 / 多层等容量 / 语义与细节 / 块内 RGB 细化）",
   "mechanism": "docs/EXPERIMENT_PROPOSALS.md §4.2 第 1-3 步（第 12/18/24 层、3×3 低通、34 维块内 RGB、零初始化增量）",
   "protocol_values": "docs/EXPERIMENT_PROPOSALS.md §4.1「自定义完整周期建议」（50 轮/单卡 12/seed 24549500/AdamW 0.001/wd 0.01/5% 预热+余弦到 1e-5/AMP/同增强/稀疏 mIoU 选模）",
   "records": "docs/EXPERIMENT_PROPOSALS.md §10.1 每轮记录字段与数值口径",
   "workspace_rules": "AGENTS.md §5 目录、§6 复用、§7 最小实现、§10 交付"
  },
  "unverified": [
   "timm 中间层 forward hook：vit.blocks[i] 的输出必须覆盖 forward_features 的整条链（否则该层抓不到 token 会直接报错）；vit.norm 用于中间层的口径按 get_intermediate_layers(norm=True) 复制，未在服务器核对数值",
   "timm 版本差异：DINOv2 的 num_prefix_tokens（cls / register）与 patch token 的行优先顺序；本包按 (batch, row, column, channel) reshape 回 27×48，未在服务器实测",
   "信息不足：第 12/18 层 token 是否为 1024 通道（ViT-L/14 假定是）；若 timm 返回 tuple 而非 tensor，hook 会显式报错而不是静默给错",
   "显存与耗时：四组比底座多出中间层 hook（缓存 2-3 层 27×48×1024）、块内 RGB 两次 stride 2 卷积（378×672）、逐点 290→64 隐藏层与 64→1024 门控/增量（两次分类头点级前向），单卡 batch 12 的峰值显存/每轮秒数本机无法实测",
   "块内 RGB 的读图坐标换算（按 3×3/stride 2/pad 1 卷积中心 = 4j 推导）只在本机用替身解析特征图验证；真实细节图的数值影响未实测",
   "打乱对照的置换实现为块内循环移位：模型接口拿不到帧号，置换随「帧在批里的位置」变化（验证/评测 shuffle=False，逐帧固定）；uv 补零的填充点会参与第 (0,0) 块的置换",
   "四组在 step 0 与底座逐元素相同只在本机用替身编码器断言；真实 DINOv2 + bf16 autocast 下未复测",
   "DINOv2-L/14 是否真的从 paths.hf_cache 离线加载成功（缓存缺失时 timm 会报错；未做权重内容校验）",
   "info 索引里相机/标定字段的实际位置（沿用底座读法，本机没有服务器数据）"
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
  "paths_file": "/home/jovyan/zzx/pointcloud/runs/full_training/20261218_core/paths.effective.json"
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
