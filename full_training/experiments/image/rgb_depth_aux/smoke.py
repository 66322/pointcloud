"""纯 CPU 自检：不读真实数据、不建 DINOv2、不训练（不代替服务器上的真实训练/评测）。

逐项断言（每条打印 ``[ok]``，失败直接非零退出）：

1. 协议：``configs/rgb_depth_aux_50ep.json`` 通过底座 ``paths.verify_protocol``（50 轮 / 单卡 12 /
   seed 24549500 / AdamW / 调度 / 增强 / 帧数）+ 本包深度口径（0.1 倍、beta=1.0、等容量分支）；
   改坏轮次或深度权重必须被拒。
2. 三组形状与参数量：``main``（底座）/ ``aux_head`` / ``depth_head`` 的 27×48×16 粗 logits、
   [B,N,16] 回采、[B,1,27,48] 深度图、[B,N] 深度预测；``aux_head`` 与 ``depth_head`` 可训练参数
   严格相等，且都比 ``main`` 多且只多一个 128→16 分支（2064）。
3. 零初始化不影响主头：三组主头逐参数相同、分支全零、深度图全零；把分支权重全部改成 1 后主头
   输出仍与底座逐元素相同（辅助/深度分支没有通往主头输出的边）。
4. 对数深度损失手算：``smooth_l1`` 两段、``0.1 × Smooth L1(log 预测, log 真值)`` 的数值、
   每图先平均再按有效图平均、以及梯度 ``0.1 × 残差``。
5. 无效深度不参与：``depth=0`` / 负值 / NaN / Inf / ``mask=False`` 都不进分子与分母；整批无有效
   深度时返回 ``None``（不产生深度监督），且不产生 NaN loss。
6. 推理接口无深度参数：``logits_from_features`` / ``inference_logits`` / ``features`` 的签名里没有
   任何深度参数（传 ``depth=`` 直接 TypeError）；``assert_inference_ready`` 未移除分支即报错、
   ``drop_aux_branch`` 后分支方法全部报错；``evaluate.depth_free_batch`` 拒收带深度键的批次。
7. 深度目标口径（合成相机）：保留像素的深度 = 同候选集（正深度 + 有标签）上最近点的光轴深度；
   更近但无标签的点不提供深度；并列冲突被忽略的像素不出现；翻转不改深度、与 ``uv`` 行对齐；
   空帧返回空深度数组；目标全部有限且 > 0。
8. 训练耦合：只用辅助/深度项反传时，零初始化分支对共享干的梯度为 0，分支更新一步后共享干
   （主头 1024→128 干）获得非零梯度——这就是「分支损失能塑形主头」的实现证据。
9. 检查点身份：``aux_head`` 权重装不进 ``depth_head``/``main`` 模型（变体与分支结构都核对了），
   装回自己成功；检查点只含可训练部分（不含冻结编码器）。
10. 记录：``epochs.csv`` = 底座列 + 本包辅助项列，行字段与表头严格对齐；``inference_depth_input``
    恒为 False。
"""
import importlib.util
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_rgb_base"
for _entry in (str(HERE), str(HERE) + os.sep):
    while _entry in sys.path:
        sys.path.remove(_entry)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import checkpoint                                            # noqa: E402  底座
import labels as labmod                                      # noqa: E402  底座
import paths as pathmod                                      # noqa: E402  底座
import pipeline                                              # noqa: E402  底座
import record                                                # noqa: E402  底座
import setup                                                 # noqa: E402  底座


def _load_own(name):
    module_name = f"rgb_depth_aux_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


modelmod = _load_own("model")
trainmod = _load_own("train")
evaluatemod = _load_own("evaluate")

PASSED = []
NATIVE_HW = (900, 1600)
FOCAL, CENTER_X, CENTER_Y = 100.0, 800.0, 450.0
SCALE_W = pathmod.INPUT_HW[1] / NATIVE_HW[1]
SCALE_H = pathmod.INPUT_HW[0] / NATIVE_HW[0]


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


def expect(condition, message):
    if not condition:
        raise SystemExit(f"[自检失败] {message}")


def raises(function, error=Exception, *args, **kwargs):
    """调用必须抛 ``error``；否则自检失败（返回异常文本供打印）。"""
    try:
        function(*args, **kwargs)
    except error as caught:
        return f"{type(caught).__name__}: {caught}"
    raise SystemExit(f"[自检失败] {getattr(function, '__name__', function)} 未抛出 {error.__name__}")


class FakeEncoder(torch.nn.Module):
    """CPU 用的假编码器（不加载 timm）：把图像池化到 27×48×C，只用于结构与审计检查。"""

    def __init__(self, channels=8):
        super().__init__()
        self.name = "fake-dino"
        self.channels = int(channels)
        self.patch = pathmod.PATCH
        self.grid = tuple(pathmod.GRID)
        self.input_hw = tuple(pathmod.INPUT_HW)
        self.stem = torch.nn.Conv2d(3, self.channels, kernel_size=1)

    def train(self, mode=True):
        return super().train(False)

    def forward(self, image):
        return torch.nn.functional.adaptive_avg_pool2d(self.stem(image), self.grid)

    def fingerprint(self):
        return "fake-encoder"


def synthetic_camera():
    return {"sensor2lidar_rotation": np.eye(3), "sensor2lidar_translation": np.zeros(3),
            "camera_intrinsics": np.array([[FOCAL, 0.0, CENTER_X], [0.0, FOCAL, CENTER_Y],
                                           [0.0, 0.0, 1.0]], dtype=np.float64),
            "data_path": "samples/CAM_FRONT/synthetic.jpg"}


def xyz_at(u, v, z):
    """原图像素坐标 (u, v) + 光轴深度 z → 雷达坐标系点（本相机是单位外参）。"""
    return [(u - CENTER_X) * z / FOCAL, (v - CENTER_Y) * z / FOCAL, z]


def native_for_canonical(cu, cv):
    """输入栅格连续坐标 → 原图连续坐标（``canonical_uv`` 的逆映射）。"""
    return (cu + 0.5) / SCALE_W - 0.5, (cv + 0.5) / SCALE_H - 0.5


def depth_of(points, labels):
    return trainmod.depth_targets(np.asarray(points, dtype=np.float64),
                                  np.asarray(labels), synthetic_camera(), NATIVE_HW,
                                  pathmod.INPUT_HW)


def trainable_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()
                   if parameter.requires_grad))


# ---------------------------------------------------------------- 1 协议与深度口径
def check_protocol():
    config = modelmod.load_config()
    values = modelmod.verify_config(config)
    expect((values["epochs"], values["batch_size"], values["seed"]) == (50, 12, 24549500),
           f"协议常量被改：{values['epochs']}/{values['batch_size']}/{values['seed']}")
    expect(modelmod.DEPTH_WEIGHT == 0.1 and modelmod.DEPTH_BETA == 1.0
           and modelmod.AUX_WEIGHT == 1.0, "深度/辅助损失常量与 §4.4 不一致")
    for field, broken_value in (("epochs", 10), ("batch_size", 6), ("seed", 1)):
        broken = json.loads(json.dumps(config))
        broken["protocol"][field] = broken_value
        raises(lambda broken=broken: modelmod.verify_config(broken), SystemExit)
    for block, field, broken_value in (("depth_supervision", "weight", 0.05),
                                       ("depth_supervision", "beta", 0.5),
                                       ("auxiliary_supervision", "weight", 0.0),
                                       ("model", "head_seed", 7)):
        broken = json.loads(json.dumps(config))
        broken[block][field] = broken_value
        raises(lambda broken=broken: modelmod.verify_config(broken), SystemExit)
    ok("协议核对（50 轮 / 单卡 12 / seed 24549500 + 0.1 倍对数深度 Smooth L1）",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"depth_weight={modelmod.DEPTH_WEIGHT} beta={modelmod.DEPTH_BETA}")


# ---------------------------------------------------------------- 2/3 三组形状、参数量、零初始化
def build_three():
    main = modelmod.base_model.RGBSparseSegmentor(FakeEncoder())
    aux = modelmod.build("aux_head", encoder=FakeEncoder())
    depth = modelmod.build("depth_head", encoder=FakeEncoder())
    return main, aux, depth


def check_shapes_and_capacity():
    main, aux, depth = build_three()
    image = torch.randn(2, 3, *pathmod.INPUT_HW)
    uv = torch.tensor([[[10.0, 20.0], [300.0, 150.0], [671.0, 377.0], [123.4, 250.7]],
                       [[5.0, 5.0], [100.0, 100.0], [400.0, 200.0], [600.0, 10.0]]])
    features = main.features(image)
    expect(tuple(features.shape) == (2, 8, *pathmod.GRID), f"编码器特征形状 {features.shape}")
    shapes = {"main": tuple(main.logits_from_features(features, uv).shape),
              "aux_head": tuple(aux.logits_from_features(features, uv).shape),
              "depth_head": tuple(depth.logits_from_features(features, uv).shape)}
    expect(set(shapes.values()) == {(2, 4, pathmod.CLASSES)}, f"三组回采形状不一致：{shapes}")
    expect(tuple(aux.branch_map(features).shape) == (2, pathmod.CLASSES, *pathmod.GRID),
           "辅助分类分支输出不是 27×48×16")
    expect(tuple(depth.depth_map(features).shape) == (2, 1, *pathmod.GRID),
           "深度分支输出不是 27×48×1")
    expect(tuple(depth.depth_at(features, uv).shape) == (2, 4), "深度预测回采形状不是 [B,N]")
    counts = {"main": trainable_parameters(main), "aux_head": trainable_parameters(aux),
              "depth_head": trainable_parameters(depth)}
    expect(counts["aux_head"] == counts["depth_head"],
           f"等容量对照失败：aux={counts['aux_head']} depth={counts['depth_head']}")
    branch = counts["aux_head"] - counts["main"]
    expect(branch == pathmod.HIDDEN * pathmod.CLASSES + pathmod.CLASSES,
           f"新增参数量 {branch} != 128×16+16")
    expect(aux.parameters_by_part()["branch"] == depth.parameters_by_part()["branch"] == branch,
           "两组分支参数量不相等")
    # 日志里用 describe()["frozen_parameters"]：setup.audit_frozen 没有这个键（写错会在第 0 批前 KeyError）
    setup.freeze_encoder(aux.encoder)
    audit = setup.audit_frozen(aux)
    expect("frozen_parameters" not in audit and "frozen_parameters" in aux.describe()
           and aux.describe()["frozen_parameters"] == audit["encoder_parameters"],
           "冻结参数量应取自 describe()，不是 audit_frozen()")
    ok("三组形状与参数量", f"main={counts['main']} aux=depth={counts['aux_head']}"
                           f"（+{branch} = 128→16 分支）")
    return main, aux, depth, features.detach(), uv     # 真实训练里冻结编码器前向是 no_grad


def check_zero_init(main, aux, depth, features, uv):
    main_head = main.head.state_dict()
    for name, model in (("aux_head", aux), ("depth_head", depth)):
        expect(set(model.head.state_dict()) == set(main_head)
               and all(torch.equal(model.head.state_dict()[key], main_head[key])
                       for key in main_head),
               f"{name} 的主头与底座初值不同（三组必须共用同一分类头初值）")
        expect(all(float(parameter.abs().sum()) == 0.0 for parameter in model.branch.parameters()),
               f"{name} 的辅助分支不是零初始化")
    zeros = torch.zeros(2, 1, *pathmod.GRID)
    expect(torch.equal(depth.depth_map(features), zeros), "零初始化深度图应全为 0")
    expect(torch.equal(aux.branch_at(features, uv), torch.zeros(2, 4, pathmod.CLASSES)),
           "零初始化辅助分类输出应全为 0")
    base_logits = main.logits_from_features(features, uv)
    for name, model in (("aux_head", aux), ("depth_head", depth)):
        expect(torch.equal(model.logits_from_features(features, uv), base_logits),
               f"{name} 在零初始化时的主头输出与底座不逐元素相同")
    with torch.no_grad():                              # 分支改成任意非零值也不能影响主头
        for model in (aux, depth):
            model.branch.weight.fill_(1.0)
            model.branch.bias.fill_(1.0)
    expect(torch.equal(aux.branch_at(features, uv), torch.zeros(2, 4, pathmod.CLASSES)) is False,
           "把分支权重改成 1 后辅助输出仍为 0（分支没有真正接上）")
    for name, model in (("aux_head", aux), ("depth_head", depth)):
        expect(torch.equal(model.logits_from_features(features, uv), base_logits),
               f"{name} 的分支非零后主头输出变了（分支不该有通往主头的边）")
    ok("零初始化不影响主头", f"三组主头逐参数相同，主头输出与底座 torch.equal；"
                             f"分支权重改成 1 后主头仍逐元素相同")


# ---------------------------------------------------------------- 4 对数深度损失手算
def check_depth_loss():
    valid = torch.ones(1, 3, dtype=torch.bool)
    loss, info = modelmod.depth_loss(torch.tensor([[0.0, 0.0, 0.0]]),
                                     torch.tensor([[float(np.e), float(np.e ** 2),
                                                    float(np.e ** 0.5)]]), valid)
    # 残差 −1 / −2 / −0.5 → Smooth L1 0.5 / 1.5 / 0.125 → 均值 0.708333…，乘 0.1
    hand = (0.5 + 1.5 + 0.125) / 3.0
    expect(abs(float(loss) - 0.1 * hand) < 1e-6,
           f"加权深度损失与手算不符：{float(loss)} != {0.1 * hand}")
    expect(abs(info["raw"] - hand) < 1e-6 and abs(info["weighted"] - 0.1 * hand) < 1e-6,
           f"未加权/加权记录不对：{info}")
    expect(abs(modelmod.smooth_l1(torch.tensor(0.5)) - 0.125) < 1e-7
           and abs(modelmod.smooth_l1(torch.tensor(2.0)) - 1.5) < 1e-7
           and abs(modelmod.smooth_l1(torch.tensor(0.0))) < 1e-7, "Smooth L1 两段公式不对")
    # 每图先平均再按有效图平均：图 A 两点（残差 0 与 1），图 B 一点（残差 0.2）
    per_image = modelmod.depth_loss(
        torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        torch.tensor([[1.0, float(np.e)], [float(np.e ** 0.2), 1.0]]),
        torch.tensor([[True, True], [True, False]]))[0]
    image_mean = ((0.0 + 0.5) / 2 + 0.5 * 0.2 ** 2) / 2
    pixel_mean = (0.0 + 0.5 + 0.5 * 0.2 ** 2) / 3
    expect(abs(float(per_image) - 0.1 * image_mean) < 1e-6,
           f"每图平均口径不对：{float(per_image)} vs {0.1 * image_mean}")
    expect(abs(float(per_image) - 0.1 * pixel_mean) > 1e-4, "退化成逐像素平均了")
    # 梯度：残差 0.5（|x|<beta 段）→ d/dpred = 0.1 × 0.5
    prediction = torch.tensor([[0.5]], requires_grad=True)
    gradient_loss, _ = modelmod.depth_loss(prediction, torch.tensor([[1.0]]),
                                           torch.ones(1, 1, dtype=torch.bool))
    gradient_loss.backward()
    expect(abs(float(prediction.grad) - 0.1 * 0.5) < 1e-6,
           f"深度项梯度与手算不符：{float(prediction.grad)}")
    ok("对数深度损失手算", f"0.1 × Smooth L1：raw={info['raw']:.6f} weighted="
                           f"{info['weighted']:.6f}；每图平均；梯度 {float(prediction.grad):.4f}")


# ---------------------------------------------------------------- 5 无效深度不参与
def check_invalid_depth():
    prediction = torch.zeros(1, 4)
    depth = torch.tensor([[0.0, -3.0, float("nan"), 2.0]])
    loss, info = modelmod.depth_loss(prediction, depth, torch.ones(1, 4, dtype=torch.bool))
    expect(info["valid_points"] == 1 and abs(info["raw"] - 0.5 * np.log(2.0) ** 2) < 1e-6,
           f"无效深度应被排除：{info}")
    masked = modelmod.depth_loss(prediction, torch.full((1, 4), 2.0),
                                 torch.tensor([[True, True, False, False]]))
    expect(masked[1]["valid_points"] == 2, "mask=False 的位未排除")
    padded = modelmod.depth_loss(torch.zeros(2, 3), torch.tensor([[1.0, 2.0, 0.0],
                                                                 [0.0, 0.0, 0.0]]),
                                 torch.tensor([[True, True, False], [False, False, False]]))
    expect(padded[1]["valid_points"] == 2 and padded[1]["valid_images"] == 1
           and torch.isfinite(padded[0]), f"补零位（depth=0）应被排除且不产生 NaN：{padded[1]}")
    empty = modelmod.depth_loss(torch.zeros(1, 2), torch.tensor([[0.0, float("inf")]]),
                                torch.ones(1, 2, dtype=torch.bool))
    expect(empty[0] is None and empty[1]["valid_points"] == 0,
           "整批没有有效深度时应返回 None（不产生深度监督）")
    ok("无效深度不参与", f"0 / 负值 / NaN / Inf / mask=False 都排除；全无效 → loss=None；"
                         f"有效点 {info['valid_points']}，raw={info['raw']:.6f}")


# ---------------------------------------------------------------- 6 推理接口无深度参数
def check_inference_guard(aux, depth, features, uv):
    one_uv = uv[:1]
    for function in (modelmod.DepthAuxSegmentor.__init__,
                     modelmod.DepthAuxSegmentor.features,
                     modelmod.DepthAuxSegmentor.logits_from_features,
                     modelmod.DepthAuxSegmentor.inference_logits,
                     modelmod.DepthAuxSegmentor.depth_at):
        names = [name for name in inspect.signature(function).parameters
                 if "depth" in name.lower() or name.lower() in modelmod.DEPTH_KEYS]
        expect(not names, f"{function.__name__} 的签名里出现深度参数：{names}")
    raises(lambda: depth.logits_from_features(features, uv, depth=torch.ones(1, 1)), TypeError)
    raises(lambda: depth.inference_logits(torch.zeros(1, 3, *pathmod.INPUT_HW), uv,
                                          depth=torch.ones(1, 1)), TypeError)
    for name, model in (("aux_head", aux), ("depth_head", depth)):
        raises(model.assert_inference_ready, RuntimeError)
        raises(lambda model=model: model.inference_logits(
            torch.zeros(1, 3, *pathmod.INPUT_HW), one_uv), RuntimeError)
        model.drop_aux_branch()
        model.assert_inference_ready()
        raises(lambda model=model: model.branch_map(features), RuntimeError)
        expect(model.describe()["branch_dropped"] is True
               and model.describe()["inference_depth_input"] is False,
               f"{name} 移除分支后 describe 仍报告分支存在")
        result = model.inference_logits(torch.zeros(1, 3, *pathmod.INPUT_HW), one_uv)
        expect(tuple(result.shape) == (1, 4, pathmod.CLASSES), f"{name} 推理输出形状不对")
    expect("branch" not in depth.state_dict(), "移除的深度分支仍留在 state_dict 里")
    raised = raises(lambda: evaluatemod.depth_free_batch(
        {"image": torch.zeros(1), "uv": torch.zeros(1, 1, 2), "cls": torch.zeros(1, 1, dtype=torch.long),
         "mask": torch.ones(1, 1, dtype=torch.bool), "depth": torch.ones(1, 1)}, where="评测"),
        RuntimeError)
    clean = {"image": torch.zeros(1), "uv": torch.zeros(1, 1, 2),
             "cls": torch.zeros(1, 1, dtype=torch.long),
             "mask": torch.ones(1, 1, dtype=torch.bool)}
    expect(evaluatemod.depth_free_batch(clean) is clean, "干净批次应直接返回")
    expect(modelmod.depth_keys({"image": 0, "z": 0, "log_depth": 0}) == ["log_depth", "z"],
           "深度键识别不对")
    ok("推理接口无深度参数与 entry 断言",
       f"签名无深度参数；传 depth= 抛 TypeError；{raised.splitlines()[0][:60]}")


# ---------------------------------------------------------------- 7 深度目标（合成相机）
def check_depth_targets():
    near = native_for_canonical(100.0, 200.0)
    target = depth_of([xyz_at(*near, 12.0)], [17])
    expect(len(target["uv"]) == 1 and len(target["depth"]) == 1
           and abs(float(target["depth"][0]) - 12.0) < 1e-5,
           f"单点深度目标不对：{target['depth']}")
    ok("深度目标 = 保留像素上最近正深度点的光轴深度",
       f"z=12.000 → depth={float(target['depth'][0]):.5f}，与 uv 行对齐")

    # 同像素一近一远（都有标签）：只留近点，深度取近点
    far = native_for_canonical(100.2, 200.1)
    target = depth_of([xyz_at(*near, 20.0), xyz_at(*far, 30.0)], [17, 23])
    expect(len(target["depth"]) == 1 and abs(float(target["depth"][0]) - 20.0) < 1e-5,
           f"同像素应取最近点深度：{target['depth']}")
    # 更近但**无标签**的点不提供深度（与 labels 的候选集一致）
    target = depth_of([xyz_at(*near, 5.0), xyz_at(*near, 20.0)], [0, 17])
    expect(len(target["depth"]) == 1 and abs(float(target["depth"][0]) - 20.0) < 1e-5,
           f"无标签近点不该提供深度：{target['depth']}")
    ok("深度用与语义标签同一候选集（正深度 + 有标签）",
       "无标签的近点 z=5 被排除，保留点深度仍为 20.0")

    # 并列冲突像素被忽略：不出现该像素；其它像素正常
    same = native_for_canonical(300.0, 150.0)
    tie = native_for_canonical(300.1, 150.1)
    other = native_for_canonical(500.0, 260.0)
    target = depth_of([xyz_at(*same, 10.0), xyz_at(*tie, 10.0), xyz_at(*other, 7.0)],
                      [17, 23, 30])
    expect(len(target["uv"]) == 1 and abs(float(target["depth"][0]) - 7.0) < 1e-5,
           f"并列冲突像素应整像素忽略：uv={target['uv'].tolist()} depth={target['depth']}")
    # 翻转不改深度，且与 uv 行对齐
    uv = target["uv"]
    flipped = labmod.augment_uv(uv, True, pathmod.INPUT_HW)
    flipped_again = labmod.augment_uv(flipped, True, pathmod.INPUT_HW)
    expect(np.allclose(flipped_again, uv, atol=1e-4)
           and not np.allclose(flipped, uv), "翻转同步映射不对")
    expect(len(target["depth"]) == len(uv) and np.all(np.isfinite(target["depth"]))
           and np.all(target["depth"] > 0), "深度与 uv 行数不一致或深度不合规")
    # 空帧：只有无标签点
    empty = depth_of([xyz_at(*near, 10.0)], [0])
    expect(empty["uv"].shape == (0, 2) and empty["depth"].shape == (0,)
           and empty["stats"]["frames_empty"] == 1, "空帧应返回空深度数组")
    # 多点多像素：逐像素最小 z、全部有限且 > 0
    points, labels = [], []
    for k, (cu, cv) in enumerate(((50.0, 80.0), (400.0, 250.0), (620.0, 330.0))):
        for z in (9.0 + k, 15.0 + k, 25.0 + k):
            points.append(xyz_at(*native_for_canonical(cu + 0.1, cv + 0.1), z))
            labels.append(17)
    target = depth_of(points, labels)
    expect(len(target["depth"]) == len(target["uv"]) == 3
           and np.all(np.isfinite(target["depth"])) and np.all(target["depth"] > 0),
           f"多点多像素深度不合规：{target['depth']}")
    expect(np.allclose(np.sort(target["depth"]), [9.0, 10.0, 11.0], atol=1e-5),
           f"每个像素应取最小 z：{target['depth']}")
    ok("深度目标覆盖、翻转与空帧",
       f"3 个像素取各自最小 z {sorted(np.round(target['depth'], 3).tolist())}；空帧 depth 形状 (0,)")


# ---------------------------------------------------------------- 8 训练耦合（辅助项塑形主头）
def check_coupling(features, uv, cls):
    depth = modelmod.build("depth_head", encoder=FakeEncoder())
    aux = modelmod.build("aux_head", encoder=FakeEncoder())
    mask = torch.ones_like(cls, dtype=torch.bool)
    targets = torch.full(cls.shape, 2.0)                     # 2 米：与零初始化预测的残差明显
    for name, model, term in (("aux_head", aux, "aux"), ("depth_head", depth, "depth")):
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
        optimizer.zero_grad(set_to_none=True)
        if term == "aux":
            loss, _ = pipeline.image_mean_ce(
                pipeline.pixel_ce(model.branch_at(features, uv), cls), mask)
        else:
            loss, _ = modelmod.depth_loss(model.depth_at(features, uv), targets, mask)
        loss.backward()
        first_grad = float(model.head.project.weight.grad.abs().sum())
        expect(first_grad == 0.0,
               f"{name}：零初始化分支在第一步就把梯度传到共享干了（应先是 0）")
        branch_grad = float(model.branch.weight.grad.abs().sum())
        expect(branch_grad > 0.0, f"{name}：辅助项没有更新分支")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if term == "aux":
            loss, _ = pipeline.image_mean_ce(
                pipeline.pixel_ce(model.branch_at(features, uv), cls), mask)
        else:
            loss, _ = modelmod.depth_loss(model.depth_at(features, uv), targets, mask)
        loss.backward()
        second_grad = float(model.head.project.weight.grad.abs().sum())
        expect(second_grad > 0.0,
               f"{name}：分支非零后辅助项仍到不了共享干（主头学不到东西）")
        expect(model.encoder.stem.weight.grad is None, f"{name}：梯度不该穿过冻结编码器")
        ok(f"{name} 辅助项塑形共享干",
           f"step0 共享干梯度 {first_grad:.3g} → 分支更新后 {second_grad:.3g}；"
           f"编码器无梯度")


# ---------------------------------------------------------------- 9 检查点身份
def check_checkpoint():
    main, aux, depth = build_three()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model_best.pth"
        protocol = {"config": {"epochs": 50}, "values": {"seed": 1}, "subset_limit": None,
                    "variant": "aux_head"}
        checkpoint.save_best(path, aux, protocol=protocol, epoch=3,
                             validation={"sparse_miou_pct": 12.5})
        metadata = checkpoint.load_best_metadata(path)
        expect(metadata["epoch"] == 3 and metadata["validation"]["sparse_miou_pct"] == 12.5,
               f"最佳权重元信息不符：{metadata}")
        state = torch.load(path, map_location="cpu", weights_only=False)["trainable"]
        expect(any(key.startswith("branch.") for key in state)
               and not any(key.startswith("encoder.") for key in state),
               "检查点应含辅助分支、不含冻结编码器")
        loaded = modelmod.build("aux_head", encoder=FakeEncoder())
        epoch, _, _ = checkpoint.load_best(path, loaded, protocol=protocol)
        expect(epoch == 3, "aux_head 权重回读失败")
        # 两组分支结构逐键相同（等容量），唯一区别是记录在身份里的变体名：
        # 真入口（evaluate.py --variant X）会带上自己的变体名，所以串用一定被拒。
        expect(set(aux.state_dict()) == set(depth.state_dict())
               and set(aux.state_dict()) == set(main.state_dict()) | {"branch.weight",
                                                                    "branch.bias"},
               "两组结构应与 main + 一个分支完全相同")
        raises(lambda: checkpoint.load_best(
            path, depth, protocol={**protocol, "variant": "depth_head"}), ValueError)
        raises(lambda: checkpoint.load_best(path, main, protocol=protocol), ValueError)
        ok("检查点身份与三组不串用",
           f"{path.stat().st_size} 字节（含分支 {sum(v.numel() for k, v in state.items() if k.startswith('branch.'))}"
           " 参数）；变体名不符或结构不符都被拒")


# ---------------------------------------------------------------- 10 记录列
def check_records():
    columns = trainmod.columns()
    expect(columns[:len(record.epoch_columns())] == record.epoch_columns(),
           "epochs.csv 表头未沿用底座列")
    missing = [column for column in trainmod.EXTRA_COLUMNS if column not in columns]
    expect(not missing, f"辅助项列缺失：{missing}")
    matrix = record.new_matrix()
    record.accumulate(matrix, np.array([0, 1, 1]), np.array([0, 1, 2]))
    row = trainmod.epoch_row(
        variant="depth_head", epoch=1,
        training={"images": 12, "valid_pixels": 900, "empty_images": 1, "batches": 2,
                  "updates": 2, "amp_skipped": 0, "loss": 1.25,
                  "class_support": [1] * record.CLASSES},
        extras={column: None for column in trainmod.EXTRA_COLUMNS},
        lr={"first": 0.001, "last": 0.00099, "min": 0.00099, "max": 0.001},
        validation=record.public_metrics(record.scores(matrix)),
        best={"epoch": 1, "validation": {"sparse_miou_pct": 1.0}},
        timings={"train_seconds": 1.0, "val_seconds": 2.0, "train_peak_bytes": 1024 ** 3,
                 "val_peak_bytes": 512 * 1024 ** 2, "scene_confusion": "scene_confusion.npz",
                 "scene_frames": 25, "scene_source": "self-check"})
    expect(set(row) == set(columns), "行字段与表头不对齐")
    expect(row["variant"] == "depth_head" and "inference_depth_input" in row,
           "辅助项列没进行")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "epochs.csv"
        record.write_epoch_row(path, row, columns)
        header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        expect(header == columns, "epochs.csv 表头与列定义不一致")
    ok("epochs.csv = 底座列 + 辅助项列",
       f"{len(columns)} 列（另加 {', '.join(trainmod.EXTRA_COLUMNS[:4])} …）")


def main():
    print(f"图像 §4.4 语义与深度几何自检（Python {sys.version.split()[0]}，"
          f"torch {torch.__version__}，CPU；不读真实数据、不建 DINOv2、不训练）")
    if "pointcept" in sys.modules or "timm" in sys.modules:
        raise SystemExit("[自检失败] 本自检不应导入 pointcept / timm")
    check_protocol()
    main_model, aux, depth, features, uv = check_shapes_and_capacity()
    check_zero_init(main_model, aux, depth, features, uv)
    check_depth_loss()
    check_invalid_depth()
    check_inference_guard(aux, depth, features, uv)
    check_depth_targets()
    check_coupling(features, uv, torch.tensor([[3, 10, 15, 3], [3, 3, 10, 15]]))
    check_checkpoint()
    check_records()
    print(f"自检通过：{len(PASSED)} 项（结构与规则检查，不代替服务器真实训练/评测）")


if __name__ == "__main__":
    main()
