"""纯 CPU 自检：不读真实 nuScenes、不建真实 DINOv2（用形状相同的替身编码器）。

覆盖（与 ``train.py`` / ``data.py`` / ``model_*.py`` / ``evaluate.py`` 的口径一一对应）：

1. 协议 JSON 与 ``paths.py`` 常量逐项一致（``verify_protocol``），关键值等于 §5.2；
2. 扰动采样：范围、20% 原标定比例、确定性、相机均匀性、训练不采样俯仰；
3. 候选网格几何：3×7、间隔 14 px、中心对称、搜索窗口 49/21 px；
4. 分层取点：≤2048、三档配额、升序、确定性、距离档边界；
5. 合成帧的输入/目标分离与拒绝标签（clean 恒等；失准后图外点成为拒绝目标）；
6. 真值修正口径与 Kabsch：已知 R,t 复原、截断重加权、点数不足不猜姿态；
7. 截断 64 px 与命中率手算：``evaluate.Board`` 与逐点定义逐项一致；方法 B 拒绝率 null；
8. 7 条件分配：按帧号轮换六路、条件平衡、42 帧覆盖 42 个（相机,条件）组合；
9. 模型前向形状（小张量）、初始化 = 不修正、细偏移 ±7 px 限幅、损失分项与梯度；
10. 训练纯函数：余弦端点、选模同分保留较早轮、``epochs.csv`` 列名唯一且行可写；
11. 权重接口：只存可训练参数（冻结编码器不进权重）、存取往返一致；
12. ``collate`` 变长补零与 ``point_mask``；``PairDataset.metas()`` 的条件序列。

运行：``python smoke.py``（在包目录或任意目录均可）。
"""
from __future__ import annotations

import csv
import inspect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import data as datamod                                       # noqa: E402
import evaluate as evmod                                     # noqa: E402
import features                                              # noqa: E402
import model_coords                                          # noqa: E402
import model_local                                           # noqa: E402
import paths as pathmod                                      # noqa: E402
import solve                                                 # noqa: E402
import train                                                 # noqa: E402

FAILURES: list[str] = []
CHECKS = 0
NATIVE_HW = (900, 1600)
FOCAL_NATIVE = 480.0 * 1600.0 / 672.0
K_NATIVE = np.array([[FOCAL_NATIVE, 0.0, 800.0],
                     [0.0, FOCAL_NATIVE, 450.0],
                     [0.0, 0.0, 1.0]])
K_NET = np.array([[480.0, 0.0, 336.0], [0.0, 480.0, 189.0], [0.0, 0.0, 1.0]])


def expect(condition, message):
    """记录一项检查；失败不抛异常，最后统一报（便于一次看全部问题）。"""
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        FAILURES.append(message)
        print(f"  FAIL {message}")
    return bool(condition)


def section(title):
    print(f"\n== {title}")


def synthetic_camera():
    return {"sensor2lidar_rotation": np.eye(3, dtype=np.float64),
            "sensor2lidar_translation": np.zeros(3, dtype=np.float64),
            "camera_intrinsics": K_NATIVE.copy(), "data_path": "synthetic"}
    # 相机系点 = 雷达系点（旋转/平移均为单位），便于手算真值


def synthetic_frame(seed=0, count=4000, yaw=0.0, tx=0.0, pitch=0.0, condition="clean"):
    """合成一帧：随机点 + 随机图 + 单位外参，走真实的 ``data.build_sample``。"""
    rng = np.random.default_rng(seed)
    xyz = np.stack((rng.uniform(-12.0, 12.0, count), rng.uniform(-2.0, 2.0, count),
                    rng.uniform(3.0, 60.0, count)), axis=1)
    intensity = rng.uniform(0.0, 255.0, count)
    image = rng.integers(0, 255, size=(pathmod.INPUT_HW[0], pathmod.INPUT_HW[1], 3),
                         dtype=np.uint8)
    episode = datamod.Episode("CAM_FRONT", yaw, tx, pitch, condition)
    return datamod.build_sample(xyz, intensity, image, NATIVE_HW, synthetic_camera(), 0,
                                pathmod.SEED, 0, episode)


class TinyEncoder(nn.Module):
    """DINOv2-L/14 的替身：同样输出 [B,1024,27,48]，不读 timm/HF 缓存、不做预训练。"""

    name = "tiny-dino-standin"
    grid = pathmod.GRID

    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(3, 8, kernel_size=pathmod.PATCH, stride=pathmod.PATCH)
        self.expand = nn.Conv2d(8, pathmod.DINO_CHANNELS, kernel_size=1)

    def forward(self, image):
        return self.expand(self.embed(image))


def tiny_extractor():
    return features.FeatureExtractor(encoder=TinyEncoder())


def synthetic_batch(rng, batch=2, limit=24):
    """与模型输入同结构的小批：点云/像素一致（先取相机系点再投影），避免假输入掩盖错误。"""
    q = np.stack((rng.uniform(-6.0, 6.0, (batch, limit)),
                  rng.uniform(-3.0, 3.0, (batch, limit)),
                  rng.uniform(4.0, 45.0, (batch, limit))), axis=-1)
    uv, depth, inside = datamod.project(q.reshape(-1, 3), K_NET, pathmod.INPUT_HW)
    radius = np.linalg.norm(q, axis=-1)
    return {
        "image": torch.from_numpy(rng.standard_normal(
            (batch, 3, pathmod.INPUT_HW[0], pathmod.INPUT_HW[1])).astype(np.float32)),
        "raster": torch.rand(batch, 3, pathmod.INPUT_HW[0], pathmod.INPUT_HW[1]),
        "intrinsics": torch.from_numpy(np.stack([K_NET] * batch).astype(np.float32)),
        "uv_obs": torch.from_numpy(uv.reshape(batch, limit, 2).astype(np.float32)),
        "q_obs": torch.from_numpy(q.astype(np.float32)),
        "radius": torch.from_numpy(radius.astype(np.float32)),
        "band": torch.from_numpy(datamod.band_of(radius).astype(np.int64)),
        "intensity": torch.from_numpy(rng.uniform(0, 255, (batch, limit)).astype(np.float32)),
        "obs_valid": torch.from_numpy(inside.reshape(batch, limit)),
    }


# ---------------------------------------------------------------- 1. 协议
def check_protocol():
    section("1. 协议 JSON 与常量")
    protocol = json.loads(pathmod.PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    try:
        values = pathmod.verify_protocol(protocol)
    except SystemExit as error:                     # verify_protocol 的不一致走 SystemExit
        expect(False, f"verify_protocol 失败：{error}")
        return None
    expect(True, "verify_protocol 通过")
    expect(values["epochs"] == 40 and values["batch_size"] == 4, "协议 40 轮 / batch 4")
    expect(abs(values["max_lr"] - 2e-4) < 1e-12 and abs(values["final_lr"] - 2e-6) < 1e-12,
           "协议 lr 2e-4 → 2e-6")
    expect(abs(values["weight_decay"] - 1e-6) < 1e-15, "协议 wd 1e-6")
    expect(values["seed"] == 20261101, "协议候选种子 20261101")
    expect(pathmod.CLIP_PX == 64.0 and tuple(pathmod.HIT_PIXELS) == (2, 5, 10),
           "截断上限 64 px / 命中 2·5·10 px")
    expect(pathmod.MAX_POINTS == 2048, "每帧至多 2048 点")
    expect(abs(pathmod.CLEAN_PROBABILITY - 0.20) < 1e-12
           and pathmod.YAW_MAX_DEG == 4.0 and pathmod.TX_MAX_M == 0.30,
           "20% 原标定 / ±4° / ±0.30 m")
    expect(tuple(pathmod.VALIDATION_CONDITIONS) == ("clean", "yaw_m1", "yaw_p1", "yaw_m3",
                                                    "yaw_p3", "tx_m020", "tx_p020"),
           "验证 7 条件名单")
    expect(pathmod.INPUT_HW == (378, 672) and pathmod.GRID == (27, 48)
           and pathmod.GEOMETRY_STRIDES == (2, 2, 2, 1)
           and pathmod.GEOMETRY_CHANNELS == (32, 64, 96, 128), "图像/特征形状常量")
    expect(not pathmod.AUGMENTATION["geometric"], "关闭几何增强（仅颜色）")
    return values


# ---------------------------------------------------------------- 2. 扰动采样
def check_sampling():
    section("2. 扰动采样范围与确定性")
    seed = pathmod.SEED
    episodes = [datamod.training_episode(seed, 0, index) for index in range(20000)]
    yaws = np.array([episode.yaw_deg for episode in episodes])
    txs = np.array([episode.tx_m for episode in episodes])
    clean = np.array([episode.condition == "clean" for episode in episodes])
    expect(np.abs(yaws).max() <= pathmod.YAW_MAX_DEG + 1e-12, "偏航不超过 ±4°")
    expect(np.abs(txs).max() <= pathmod.TX_MAX_M + 1e-12, "横移不超过 ±0.30 m")
    expect(np.allclose(yaws[clean], 0.0) and np.allclose(txs[clean], 0.0), "原标定帧扰动为 0")
    expect(abs(clean.mean() - 0.20) < 0.015, f"原标定比例 ≈20%（实测 {clean.mean():.4f}）")
    expect(all(episode.pitch_deg == 0.0 for episode in episodes), "训练不采样俯仰")
    expect(abs(np.abs(yaws[~clean]).max() - pathmod.YAW_MAX_DEG) < 0.01,
           "偏航连续采样覆盖到上界附近")
    cameras = [episode.camera for episode in episodes]
    expect(set(cameras) == set(pathmod.RING), "六路相机都会出现")
    expect(max(abs(cameras.count(name) / len(cameras) - 1 / 6) for name in pathmod.RING) < 0.015,
           "六路相机近似均匀")
    first = datamod.training_episode(seed, 0, 7).describe()
    again = datamod.training_episode(seed, 0, 7).describe()
    expect(first == again, "同一 (seed, epoch, frame) 抽到同一样本")
    changed = sum(datamod.training_episode(seed, 1, index).describe()
                  != datamod.training_episode(seed, 0, index).describe()
                  for index in range(200))
    expect(changed > 150, "换轮次后扰动会重抽（不是固定一帧一扰动）")


# ---------------------------------------------------------------- 3. 候选网格
def check_candidates():
    section("3. 候选网格与搜索窗口")
    offsets = datamod.candidate_offsets()
    expect(offsets.shape == (21, 2) and offsets.dtype == np.float32, "候选偏移 (21,2) float32")
    expect(sorted(set(offsets[:, 0].tolist())) == [-42.0, -28.0, -14.0, 0.0, 14.0, 28.0, 42.0],
           "横向 7 个候选、间隔 14 px")
    expect(sorted(set(offsets[:, 1].tolist())) == [-14.0, 0.0, 14.0], "纵向 3 个候选、间隔 14 px")
    expect(np.allclose(offsets.sum(0), 0.0) and np.allclose(offsets[10], 0.0),
           "网格中心对称、含零偏移（中心）")
    expect(all(any(np.allclose(-offset, other) for other in offsets) for offset in offsets),
           "每个候选都有反向对称候选")
    expect(datamod.search_window() == (49.0, 21.0), "搜索窗口 49/21 px = 最外圈 + 细偏移 ±7")


# ---------------------------------------------------------------- 4. 分层取点
def check_stratified():
    section("4. 分层取点")
    caps = datamod.band_caps()
    expect(caps == (683, 683, 682) and sum(caps) == pathmod.MAX_POINTS, "三档配额合计 2048")
    rng = np.random.default_rng(0)
    radius = rng.uniform(0.0, 80.0, 6000)
    index = datamod.stratified_indices(rng, radius)
    expect(len(index) <= pathmod.MAX_POINTS, "抽点数不超过 2048")
    expect(np.all(np.diff(index) > 0), "点号升序且不重复")
    bands = datamod.band_of(radius[index])
    counts = [int((bands == position).sum()) for position in range(3)]
    expect(counts == list(caps), f"三档各取满配额且不跨档补点（{counts}）")
    again = datamod.stratified_indices(np.random.default_rng(1), radius)
    first = datamod.stratified_indices(np.random.default_rng(1), radius)
    expect(np.array_equal(again, first), "同一随机流取点确定")
    expect(np.array_equal(datamod.band_of(np.array([19.99, 20.0, 39.99, 40.0])),
                          np.array([0, 1, 1, 2])), "距离档边界 [0,20)/[20,40)/[40,∞)")
    near = np.full(3000, 10.0)
    expect(len(datamod.stratified_indices(np.random.default_rng(3), near)) == 683,
           "单档点不足时不从别档补（只取该档 683 个）")


# ---------------------------------------------------------------- 5. 合成帧与拒绝标签
def check_sample_and_targets():
    section("5. 输入/目标分离、拒绝标签")
    expect(set(datamod.INPUT_TENSOR_KEYS).isdisjoint(datamod.TARGET_TENSOR_KEYS),
           "输入张量键与目标张量键互不相交")
    clean = synthetic_frame(yaw=0.0, tx=0.0, condition="clean", seed=11)
    inputs, targets = clean["inputs"], clean["targets"]
    expect(not (set(inputs) & set(datamod.TARGET_TENSOR_KEYS)), "inputs 里没有目标张量")
    uv_obs = inputs["uv_obs"].numpy().astype(np.float64)
    uv_ref = targets["uv_ref"].numpy().astype(np.float64)
    obs_valid = inputs["obs_valid"].numpy()
    ref_valid = targets["ref_valid"].numpy()
    expect(np.allclose(uv_obs, uv_ref, atol=1e-4), "原标定下失准投影 == 名义投影")
    expect(np.array_equal(obs_valid, ref_valid), "原标定下 obs_valid == ref_valid")
    expect(np.allclose(targets["target_offset"].numpy(), 0.0, atol=1e-5)
           and np.allclose(targets["target_coord"].numpy(), 0.0, atol=1e-6),
           "原标定下真值偏移为 0")
    expect(np.array_equal(targets["reject_target"].numpy() > 0.5, ~obs_valid),
           "拒绝目标 = 失准投影落在图外")
    expect(clean["meta"]["points"] == len(uv_ref) and len(uv_ref) <= pathmod.MAX_POINTS,
           "抽样点数 ≤2048 且与张量一致")
    expect(inputs["raster"].shape == (3, *pathmod.INPUT_HW)
           and float(inputs["raster"][2].max()) <= 1.0
           and float(inputs["raster"][0].max()) <= 1.0, "稀疏栅格三通道归一化")

    moved = synthetic_frame(yaw=4.0, tx=0.30, condition="sampled", seed=12)
    inputs2, targets2 = moved["inputs"], moved["targets"]
    obs2 = inputs2["obs_valid"].numpy()
    ref2 = targets2["ref_valid"].numpy()
    expect(np.array_equal(targets2["reject_target"].numpy() > 0.5, ~obs2),
           "失准后拒绝目标 = 失准投影图外")
    offset = targets2["target_offset"].numpy()
    expect(np.allclose(offset, targets2["uv_ref"].numpy() - inputs2["uv_obs"].numpy(),
                       atol=1e-4), "真值像素偏移 = uv_ref − uv_obs")
    expect(int((ref2 & ~obs2).sum()) > 0, "±4°/0.30 m 会把部分参考点推出画面（有拒绝正样本）")
    window_h, window_v = moved["meta"]["search_window"]
    expect((window_h, window_v) == (49.0, 21.0), "样本携带搜索窗口元信息")
    expect(np.all(np.isfinite(offset)) and np.abs(offset[:, 0]).max() < 2000.0,
           "真值偏移有限（近点放大量级受控）")


# ---------------------------------------------------------------- 6. Kabsch 与真值
def check_geometry_and_solver():
    section("6. 真值修正口径与 Kabsch")
    rng = np.random.default_rng(7)
    q = np.stack((rng.uniform(-5, 5, 60), rng.uniform(-2, 2, 60),
                  rng.uniform(8, 40, 60)), axis=1)
    yaw, tx = 3.2, -0.27
    moved = datamod.perturb_points(q, yaw, tx)
    rotation, translation = datamod.true_correction(yaw, tx)
    residual = np.abs(moved @ rotation.T + translation - q).max()
    expect(residual < 1e-12, f"true_correction 把失准点精确复原（残差 {residual:.2e}）")
    expect(abs(solve.rotation_error_deg(rotation, np.eye(3)) - abs(yaw)) < 1e-9,
           "真值旋转角 = |yaw|")
    expect(abs(solve.translation_error_m(translation, np.zeros(3)) - abs(tx)) < 1e-9,
           "真值平移模 = |tx|")
    fitted_rotation, fitted_translation = solve.kabsch(moved, q)
    expect(solve.rotation_error_deg(fitted_rotation, rotation) < 1e-5 and
           solve.translation_error_m(fitted_translation, translation) < 1e-9,
           "Kabsch 用已知 R,t 复原（无噪声）")
    corrected, inside = solve.corrected_pixels(moved, fitted_rotation, fitted_translation, K_NET)
    expect(inside.all(), "Kabsch 修正后所有点仍在图内")
    expect(abs(np.linalg.norm(corrected - datamod.project(q, K_NET, pathmod.INPUT_HW)[0],
                              axis=1).max()) < 1e-4, "修正后像素与名义投影一致")

    target = q.copy()
    outlier = np.arange(0, 60, 10)[:6]
    target[outlier] += rng.normal(0.0, 1.0, (len(outlier), 3))
    robust = solve.robust_fit(moved, target)
    expect(robust["ok"] and robust["fit_points"] == 48 and abs(robust["inlier_fraction"] - 0.8) < 1e-9,
           "截断重加权保留 80% 内点")
    expect(solve.rotation_error_deg(robust["R"], rotation) < 1e-5
           and solve.translation_error_m(robust["t"], translation) < 1e-9,
           "10% 外点下 Kabsch 仍精确复原")
    too_few = solve.robust_fit(moved[:2], q[:2])
    expect(too_few["ok"] is False and np.allclose(too_few["R"], np.eye(3))
           and too_few["reason"] == "too_few_points", "少于 3 点不猜姿态（单位变换 + ok=False）")
    expect(np.isfinite(datamod.perturbation_pose(yaw, tx)[0]).all()
           and abs(data_pitch_identity()) < 1e-12, "俯仰 0 时 perturbation_pose 与库口径一致")


def data_pitch_identity():
    return float(np.abs(datamod.pitch_matrix(0.0) - np.eye(3)).max())


# ---------------------------------------------------------------- 7. 截断与命中率
def check_clip_and_hits():
    section("7. 截断 64 px 与命中率手算")
    error = np.array([0.0, 2.0, 5.0, 10.0, 63.0, 100.0, 30.0])
    usable = np.array([True, True, True, True, True, True, False])
    inside = np.array([True, True, True, True, True, False, True])
    rejected = np.array([False, False, False, False, False, False, True])
    board = evmod.Board()
    board.add(error, usable, inside, np.zeros(len(error), bool), rejected)
    summary = board.summary()
    ok = usable & inside
    expected = np.where(ok, np.clip(error, 0.0, pathmod.CLIP_PX), pathmod.CLIP_PX)
    expect(summary["reference_points"] == len(error), "固定分母 = 全部参考点")
    expect(abs(summary["truncated_error"]["mean"] - expected.mean()) < 0.02,
           "截断平均 = 逐点 clip(误差,64) 的均值（拒绝/图外记 64）")
    expect(abs(summary["projection_success_rate_pct"] - ok.mean() * 100.0) < 1e-9,
           "成功率 = 有输出且在图内的比例")
    for threshold in pathmod.HIT_PIXELS:
        expected_hit = float((ok & (error <= threshold)).mean() * 100.0)
        got = summary["hit_rate_pct"][str(threshold)]
        expect(abs(got - expected_hit) < 1e-9, f"命中率 @{threshold}px 与手算一致")
    expect(abs(summary["rejection_rate_pct"] - rejected.mean() * 100.0) < 1e-9, "拒绝率分母是参考点")
    expect(abs(summary["out_of_frame_rate_pct"] - (~inside).mean() * 100.0) < 1e-9, "图外率分母是参考点")
    accepted = summary["accepted_error"]
    expect(accepted["count"] == int(ok.sum())
           and abs(accepted["mean"] - error[ok].mean()) < 0.2, "接受样本未截断统计单列")
    single = evmod.Board()
    single.add(np.array([0.0]), np.array([True]), np.array([True]),
               np.array([False]), np.array([True]))
    expect(abs(single.summary()["truncated_error"]["mean"] - pathmod.CLIP_PX) < 1e-9,
           "被拒绝的点即使几何误差为 0 也记 64 px")
    no_head = evmod.Board()
    no_head.add(error, usable, inside, np.zeros(len(error), bool), None)
    expect(no_head.summary()["rejection_rate_pct"] is None, "方法 B 没有拒绝头 → 拒绝率 null（不是 0%）")


# ---------------------------------------------------------------- 8. 7 条件分配
def check_conditions():
    section("8. 7 条件与六路相机分配")
    counts = datamod.condition_counts(42)
    expect(set(counts) == set(pathmod.VALIDATION_CONDITIONS)
           and all(value == 6 for value in counts.values()), "42 帧下 7 条件各 6 帧")
    episodes = [datamod.evaluation_episode(index) for index in range(42)]
    expect(all(episode.camera == pathmod.RING[index % 6]
               and episode.condition == pathmod.VALIDATION_CONDITIONS[index % 7]
               for index, episode in enumerate(episodes)),
           "相机按帧号轮换六路、条件按帧号平衡分配")
    expect(len({(episode.camera, episode.condition) for episode in episodes}) == 42,
           "42 帧覆盖 42 个（相机,条件）组合")
    for name in pathmod.VALIDATION_CONDITIONS:
        episode = datamod.evaluation_episode(pathmod.VALIDATION_CONDITIONS.index(name))
        yaw, tx, pitch = pathmod.CONDITION_VALUES[name]
        expect((episode.yaw_deg, episode.tx_m, episode.pitch_deg) == (float(yaw), float(tx), float(pitch)),
               f"条件 {name} 的扰动值正确")
    clean = datamod.evaluation_episode(0)
    expect(clean.yaw_deg == 0.0 and clean.tx_m == 0.0 and clean.pitch_deg == 0.0, "clean 无扰动")
    generalization = datamod.evaluation_episode(
        0, conditions=pathmod.GENERALIZATION_CONDITIONS)
    expect(generalization.pitch_deg == pathmod.CONDITION_VALUES["pitch_m1"][2],
           "未训练泛化条件用俯仰（训练分布之外）")


# ---------------------------------------------------------------- 9. 模型前向
def check_models():
    section("9. 模型前向形状 / 初始化 / 细偏移限幅 / 损失")
    torch.manual_seed(20261101)
    rng = np.random.default_rng(5)
    inputs = synthetic_batch(rng, batch=2, limit=24)
    count = torch.tensor([24, 24])

    model_a = model_local.build(extractor=tiny_extractor())
    expect(list(inspect.signature(model_a.forward).parameters) == ["inputs"],
           "方法 A 的 forward 只收 inputs（结构上读不到 targets）")
    expect(model_a.extractor.describe()["dino_frozen"], "冻结编码器审计：参数不训练")
    outputs = model_a(inputs)
    expect(outputs["uv_pred"].shape == (2, 24, 2) and outputs["q_pred"].shape == (2, 24, 3),
           "A 输出 uv_pred [B,N,2] / q_pred [B,N,3]")
    expect(outputs["reject_logit"].shape == (2, 24) and outputs["weights"].shape == (2, 24, 21)
           and outputs["fine"].shape == (2, 24, 2), "A 拒绝 logit / 21 候选权重 / 细偏移形状")
    expect(float((outputs["uv_pred"] - inputs["uv_obs"]).abs().max()) < 1e-2,
           "A 初始化时 uv_pred ≈ uv_obs（起点 = 不修正）")
    expect(float((outputs["q_pred"] - inputs["q_obs"]).abs().max()) < 1e-2,
           "A 初始化时 q_pred ≈ q_obs")
    weights = outputs["weights"]
    expect(float((weights.sum(-1) - 1.0).abs().max()) < 1e-5, "候选权重是 softmax（和为 1）")
    expect(float(weights.std()) < 1e-3, "初始化时权重均匀（打分末层零初始化）")
    expect(float(outputs["offset"].abs().max()) <= 42.0 + 1e-4, "加权候选偏移在网格范围内")

    targets = {"uv_ref": inputs["uv_obs"] + torch.tensor([[[2.0, -1.0]]]).expand(2, 24, 2),
               "ref_valid": torch.ones(2, 24, dtype=torch.bool),
               "reject_target": (~inputs["obs_valid"]).float(),
               "q_nom": inputs["q_obs"].clone(),
               "target_coord": torch.zeros(2, 24, 3)}
    stats = model_local.loss(outputs, targets, count)
    expect(set(stats) >= {"total", "pixel", "reject", "supervised", "points"},
           "A 损失分项齐全（像素 + 拒绝 BCE）")
    expect(abs(float(stats["total"]) - (stats["pixel"] + pathmod.REJECT_BCE_WEIGHT * stats["reject"])) < 1e-5,
           "A 总损失 = 像素 Smooth L1 + 0.1 × 拒绝 BCE")
    expect(stats["supervised"] == int(inputs["obs_valid"].sum()),
           "A 像素监督点数 = ref_valid & obs_valid 的真实点")
    stats["total"].backward()
    gradient = model_a.descriptor[-2].weight.grad
    expect(gradient is not None and float(gradient.abs().sum()) > 0,
           "A 首步就有梯度进入打分末层（零初始化不影响学习）")

    model_b = model_coords.build(extractor=tiny_extractor())
    expect(list(inspect.signature(model_b.forward).parameters) == ["inputs"],
           "方法 B 的 forward 只收 inputs")
    outputs_b = model_b(inputs)
    expect(outputs_b["delta"].shape == (2, 24, 3) and outputs_b["uv_pred"].shape == (2, 24, 2),
           "B 输出相机系坐标残差 [B,N,3] 并重投影")
    expect(float(outputs_b["delta"].abs().max()) == 0.0, "B 初始化时坐标残差 = 0（起点 = 不修正）")
    expect(float((outputs_b["uv_pred"] - inputs["uv_obs"]).abs().max()) < 1e-3,
           "B 初始化时 uv_pred ≈ uv_obs")
    expect(outputs_b["reject_logit"] is None, "B 没有拒绝头（拒绝率记 null）")
    stats_b = model_coords.loss(outputs_b, targets, count)
    expect(abs(float(stats_b["total"]) - float(stats_b["coord"])) < 1e-6,
           "B 总损失 = 米制 Smooth L1（无额外拒绝项）")

    with torch.no_grad():
        nn.init.normal_(model_a.fine[-1].weight, mean=0.0, std=50.0)
        nn.init.normal_(model_a.fine[-1].bias, mean=0.0, std=50.0)
        fine = pathmod.FINE_RANGE_PX * torch.tanh(
            model_a.fine(torch.randn(64, pathmod.HIDDEN + 21)))
    expect(float(fine.abs().max()) <= pathmod.FINE_RANGE_PX + 1e-4, "细偏移被 tanh 限制在 ±7 px")
    expect(float(fine.abs().max()) > pathmod.FINE_RANGE_PX - 0.1, "细偏移能取到 ±7 px 边界")


# ---------------------------------------------------------------- 10. 训练纯函数
def check_training_helpers():
    section("10. 训练纯函数与 epochs.csv")
    values = {"epochs": pathmod.EPOCHS, "max_lr": pathmod.MAX_LR, "final_lr": pathmod.FINAL_LR}
    first = train.cosine_lr(0, values["epochs"], values["max_lr"], values["final_lr"])
    last = train.cosine_lr(values["epochs"] - 1, values["epochs"], values["max_lr"],
                           values["final_lr"])
    expect(abs(first - values["max_lr"]) < 1e-12 and abs(last - values["final_lr"]) < 1e-15,
           "余弦调度首轮 2e-4、末轮 2e-6")
    series = [train.cosine_lr(index, values["epochs"], values["max_lr"], values["final_lr"])
              for index in range(values["epochs"])]
    expect(all(b <= a + 1e-15 for a, b in zip(series, series[1:])), "余弦调度单调不增")
    expect(train.is_better(0.5, 0.6) and not train.is_better(0.6, 0.6)
           and train.is_better(0.5, None) and not train.is_better(None, 0.5),
           "选模严格更小才算更好（同分保留较早轮）")
    empty = evmod.FrameScores(detail=False).summary()
    payload = {"overall": empty, "conditions": {}, "frames": 0}
    expect(train.selection_value({"overall": empty}) is None, "空验证集没有选模值（不当 0 分）")
    columns = train.epoch_columns()
    expect(len(columns) == len(set(columns)), "epochs.csv 列名唯一")
    row = train.epoch_row(epoch=1, training={
        "frames": 4, "steps": 1, "updates": 1, "amp_skipped": 0, "points": 8192,
        "supervised_points": 6000, "loss": 1.5, "pixel_loss": 1.4, "pixel_weighted": 1.4,
        "reject_loss": 0.69, "reject_weighted": 0.069, "coord_loss": None,
        "reject_positive_rate": 0.2, "lr_first": 2e-4, "lr_last": 2e-4,
        "lr_min": 2e-4, "lr_max": 2e-4}, validation=payload,
        best={"epoch": 1, "selection_px": 64.0},
        timings={"train_seconds": 1.0, "val_seconds": 2.0, "seconds_per_step": 1.0,
                 "peak_gpu_mb": 100.0})
    expect(all(name in row for name in columns), "epochs.csv 列名与行字段一一对应")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "epochs.csv"
        train.write_epoch_row(path, row, columns)
        train.write_epoch_row(path, row, columns)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = list(csv.reader(stream))
        expect(reader[0] == list(columns) and len(reader) == 3
               and all(len(line) == len(columns) for line in reader),
               "epochs.csv 表头 + 每轮一行、列数一致")
        expect(reader[1][0] == "1" and reader[1][columns.index("val_pose_rotation_mean_deg")] == "",
               "缺失值写空（不写 0，不把无样本当成绩）")


# ---------------------------------------------------------------- 11. 权重接口
def check_weights():
    section("11. 权重接口（只存可训练参数）")
    torch.manual_seed(0)
    for name, module in (("local", model_local), ("coords", model_coords)):
        model = module.build(extractor=tiny_extractor())
        state = model.trainable_state_dict()
        encoder_keys = [key for key in state if key.startswith("extractor.encoder.")]
        expect(not encoder_keys, f"{name}：权重不含冻结编码器")
        expect(all("offsets" not in key for key in state), f"{name}：不存缓冲区（候选网格可重建）")
        size = sum(value.numel() for value in state.values())
        expect(size < 2_000_000 and size > 0, f"{name}：权重张量数 {size} 在量级内")
        expect(set(state) == set(model.trainable_names()), f"{name}：键集合 = 可训练参数名")
        key = next(iter(state))
        first = state[key].clone()
        with torch.no_grad():
            dict(model.named_parameters())[key].add_(1.0)
        model.load_trainable_state(state)
        restored = dict(model.named_parameters())[key]
        expect(torch.equal(restored.detach(), first), f"{name}：存取往返一致")


# ---------------------------------------------------------------- 12. collate / metas
def check_dataset_helpers():
    section("12. 变长批补零、point_mask、metas()")
    one = synthetic_frame(seed=21)
    two = synthetic_frame(seed=22)
    batch = datamod.collate([one, two])
    counts = batch["count"]
    limit = int(counts.max())
    expect(batch["inputs"]["uv_obs"].shape == (2, limit, 2)
           and batch["targets"]["uv_ref"].shape == (2, limit, 2), "collate 补零到批内最大点数")
    expect(int(counts[0]) == len(one["inputs"]["uv_obs"])
           and int(counts[1]) == len(two["inputs"]["uv_obs"]), "count 记录每帧真实点数")
    mask = datamod.point_mask(counts, limit)
    expect(torch.equal(mask, torch.arange(limit).unsqueeze(0) < counts.unsqueeze(1)),
           "point_mask 与 count 一致")
    expect(bool((batch["inputs"]["q_obs"][1, int(counts[1]):] == 0).all()),
           "补零位置的点云为 0（由 mask 排除）")
    expect(len(batch["meta"]) == 2 and "condition" in batch["meta"][0], "meta 保留每帧条件")

    fake_infos = [{} for _ in range(42)]
    dataset = datamod.PairDataset(fake_infos, {}, training=False,
                                  conditions=pathmod.VALIDATION_CONDITIONS)
    metas = dataset.metas()
    expect(len(metas) == 42 and all("condition" in meta and "camera" in meta for meta in metas),
           "PairDataset.metas() 不读数据即可给出每帧条件")
    expect([meta["condition"] for meta in metas]
           == [pathmod.VALIDATION_CONDITIONS[index % 7] for index in range(42)],
           "metas 的条件序列 = 帧号平衡分配（evaluate 按条件分组依赖它）")


if __name__ == "__main__":
    started = __import__("time").perf_counter()
    print("learned_matching smoke（纯 CPU，不读真实数据、不建真实 DINOv2）")
    check_protocol()
    check_sampling()
    check_candidates()
    check_stratified()
    check_sample_and_targets()
    check_geometry_and_solver()
    check_clip_and_hits()
    check_conditions()
    check_models()
    check_training_helpers()
    check_weights()
    check_dataset_helpers()
    elapsed = __import__("time").perf_counter() - started
    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)}/{CHECKS} 项未通过（{elapsed:.1f}s）")
        for message in FAILURES:
            print(f"  - {message}")
        raise SystemExit(1)
    print(f"\nOK: learned_matching smoke passed ({CHECKS} checks, {elapsed:.1f}s)")
