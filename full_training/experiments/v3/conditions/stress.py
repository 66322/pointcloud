"""V3 固定压力测试与 TTA 入口（仅标签无关的输入扰动；不训练、不访问服务器）。

口径来源：``02_采集与评测协议.md`` §5「六份报表和固定压力测试」、``v3_protocol.json``
的 ``eval`` / ``stress`` 两节、``03_代码改动与验收.md`` T11。压力协议固定在 s1、last、
TTA=1 的 E01 与锁定候选；干扰一次只改一个条件；正常 / 仅前视 / 关图可复用已验证结果。
本文件只实现可本地 CPU 测试的扰动算子、清单、报告与实际计时入口，不读取标签或真值，
不包含任何训练或服务器操作。

内容
----
1. **TTA**（:func:`tta_plan`）：``tta=1`` 是**显式**单组恒等（``transforms=()``，有名字的
   ``TTAGroup``，不是空清单）；``tta=10`` 是显式十组清单：五尺度
   ``0.9, 0.95, 1.0, 1.05, 1.1`` × 原向/翻转，先五组原向再五组翻转（与旧
   ``fusion/_ditr_base/record.py:tta_pipelines`` 同序），每组写清变换字典与名称；
   恒等几何组是 scale=1.0、flip=False 的那组（index=2）。非法 TTA 数直接报错。
2. **临时掉线**：
   - 六个单路掉线条件（各固定少一路，名字 ``outage_<CAM>``）；
   - 连续 5 帧随机 2 路（``chunk5_drop2``）：每场景按时间排序，每连续 5 帧为一段，
     段号在场景内从 0 起，尾段不跨场景；每段用种子 24549500、场景 token、段号确定
     六路随机顺序，去掉前两路。随机顺序的派生方式见 :func:`chunk_camera_order`。
   :func:`apply_camera_condition` 只把对应相机列从掩码置假，不改图像/点/标签。
3. **外参偏航**（:func:`yaw_extrinsic` / :func:`project_ego_points` /
   :func:`yaw_projection_report`）：先把位姿统一到**相机到自车**坐标
   ``x_ego = R_c2e @ x_cam + t_c2e``；绕自车竖直轴（nuScenes 自车 z 轴，向上）
   左乘旋转只改朝向，保持相机中心不动::

       Rz(yaw) = [[cos,-sin,0],[sin,cos,0],[0,0,1]]
       R' = Rz(yaw) @ R_c2e,   t' = t_c2e
       x_cam' = R'^T (x_ego - t'),  uv = (K @ x_cam')[:2] / z_cam'

   正偏航使相机朝自车 +y（左）转，固定场景点向 +u（图像右）移动；−1°/−0.5°/+0.5°/+1°
   由协议固定。**0° 必须还原**：``yaw_extrinsic`` 对 0° 直接返回原 ``R,t`` 的拷贝，
   重投影 UV 与有效性逐位相同（报告里 ``zero_restore.exact``）。图像、点坐标和标签
   都不动；报告记录坐标约定、逐相机/合计的实际 UV 位移、边界越界（含
   ``u=671.99`` 合法而 ``u=672`` 非法的半开区间口径）与出界分解。注意旧
   ``alignment/geometry_calibration`` 的偏航是在相机系绕 y 轴扰动，本文件按 V3
   协议改为相机到自车位姿的 ego 竖直轴左乘，两者不可混用。
4. **前视中心局部退化**（:func:`front_central_gaussian_blur`、
   :func:`front_central_overexposure`、:func:`apply_front_stress`）：输入是 resize
   后、归一化前的 ``[0,1]`` RGB。前视中心半宽半高矩形 = 高、宽各取 50% 的居中区域
   （378×672 → 行 ``[94,283)``、列 ``[168,504)``，189×336 像素）。高斯模糊为 11×11、
   σ=2、反射边界：先对整幅图做可分离反射补边高斯卷积，再**只取模糊图的中心区域**
   替换原图（区域外逐位不变）；过曝为该区 ``clip(1.8x+0.10, 0, 1)``。两者不叠加。
   :func:`region_change_report` 记录区域内、区域外、全场的元素数/变化数/最大与
   平均绝对变化。
5. **实际计时入口**（:func:`timed_benchmark`、:func:`benchmark_stress`）：真实调用
   callable（warmup 次后 timed 次），CUDA 设备在每次计时窗口边界同步，CPU 如实记录
   ``cuda_synchronized=False``；返回逐次耗时汇总（mean/min/max/P50/P95/吞吐/墙钟）。
   不预填、不外推任何 GPU 数字；本机 CPU 测试只证明计时入口真实调用并可复算。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# 协议读取与常量（压力/TTA 契约以随附 v3_protocol.json 为准）
# ---------------------------------------------------------------------------
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "v3_protocol.json"

#: 六路相机固定列序（与 ``_ditr_base/pipeline.py:RING`` 一致）。只做输入扰动，不改列数。
RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
FRONT_VIEW = "CAM_FRONT"
FRONT_INDEX = RING.index(FRONT_VIEW)
REUSED_CONDITIONS = ("clean", "only_front", "none")


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """读取 V3 协议 JSON（默认随本模块同级的 ``v3_protocol.json``）。"""
    target = Path(path) if path is not None else PROTOCOL_PATH
    return json.loads(target.read_text(encoding="utf-8"))


_PROTOCOL = load_protocol()
_EVAL = _PROTOCOL["eval"]
_STRESS = _PROTOCOL["stress"]

#: TTA：探索固定 1（显式恒等），终评 10（五尺度 × 原/翻）。
TTA_COUNTS = (1, 10)
EXPLORATION_TTA = int(_EVAL["exploration_tta"])
FINAL_TTA = int(_EVAL["final_tta"])
TTA_SCALES = tuple(float(value) for value in _EVAL["tta10_scales"])
TTA_FLIPS = tuple(bool(value) for value in _EVAL["tta10_flip"])

#: 压力协议固定量（s1=24549500、last、TTA=1）。
STRESS_SEED = int(_STRESS["seed"])
STRESS_ROLE = str(_STRESS["role"])
STRESS_TTA = int(_STRESS["tta"])
STRESS_SLOT_PAIR = tuple(str(value) for value in _STRESS["slot_pair"])
SINGLE_CAMERA_OUTAGES = int(_STRESS["single_camera_outages"])
CHUNK_FRAMES = int(_STRESS["repeat_drop_chunk_frames"])
CHUNK_DROP_CAMERAS = int(_STRESS["drop_cameras"])
YAW_DEGREES = tuple(float(value) for value in _STRESS["yaw_degrees"])
#: 前视中心矩形的高、宽占比：(half_h, half_w) = (0.5, 0.5) → 居中 50% 高 × 50% 宽。
FRONT_RECT_FRACTION = tuple(float(value) for value in _STRESS["front_central_rect_hw_fraction"])
BLUR_KERNEL = int(_STRESS["blur_kernel"])
BLUR_SIGMA = float(_STRESS["blur_sigma"])
EXPOSURE_MULTIPLIER = float(_STRESS["exposure_multiplier"])
EXPOSURE_ADD = float(_STRESS["exposure_add"])

#: 协议固定值自检：随附 JSON 若被改成与 V3 方法卡不一致，导入即报错。
_EXPECTED_YAW = (-1.0, -0.5, 0.5, 1.0)


def _check_protocol() -> None:
    problems: list[str] = []
    if TTA_SCALES != (0.9, 0.95, 1.0, 1.05, 1.1):
        problems.append(f"tta10_scales={TTA_SCALES}")
    if TTA_FLIPS != (False, True):
        problems.append(f"tta10_flip={TTA_FLIPS}")
    if (EXPLORATION_TTA, FINAL_TTA) != (1, 10):
        problems.append(f"exploration_tta/final_tta={EXPLORATION_TTA}/{FINAL_TTA}")
    if (STRESS_ROLE, STRESS_TTA) != ("last", 1):
        problems.append(f"stress role/tta={STRESS_ROLE}/{STRESS_TTA}")
    if len(RING) != 6 or SINGLE_CAMERA_OUTAGES != 6:
        problems.append(f"single_camera_outages={SINGLE_CAMERA_OUTAGES} / RING={len(RING)}")
    if (CHUNK_FRAMES, CHUNK_DROP_CAMERAS) != (5, 2):
        problems.append(f"chunk/drop={CHUNK_FRAMES}/{CHUNK_DROP_CAMERAS}")
    if tuple(float(v) for v in YAW_DEGREES) != _EXPECTED_YAW:
        problems.append(f"yaw_degrees={YAW_DEGREES}")
    if FRONT_RECT_FRACTION != (0.5, 0.5):
        problems.append(f"front_central_rect_hw_fraction={FRONT_RECT_FRACTION}")
    if (BLUR_KERNEL, BLUR_SIGMA) != (11, 2.0):
        problems.append(f"blur={BLUR_KERNEL}/{BLUR_SIGMA}")
    if (EXPOSURE_MULTIPLIER, EXPOSURE_ADD) != (1.8, 0.1):
        problems.append(f"exposure={EXPOSURE_MULTIPLIER}/{EXPOSURE_ADD}")
    if problems:
        raise RuntimeError("v3_protocol.json 的 stress/eval 块与 V3 固定协议不一致：" + "；".join(problems))


_check_protocol()


# ---------------------------------------------------------------------------
# 1. TTA：tta=1 显式恒等 / tta=10 显式十组清单
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TTAGroup:
    """一组 TTA 的实际增强：名称、尺度、是否水平翻转、上游风格 transform 列表。"""

    index: int
    name: str
    scale: float
    flip: bool
    transforms: tuple[dict[str, Any], ...]
    identity: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"index": self.index, "name": self.name, "scale": self.scale, "flip": self.flip,
                "identity": self.identity, "transforms": [dict(item) for item in self.transforms]}


@dataclass(frozen=True)
class TTAPlan:
    """显式 TTA 计划：``groups`` 是实际执行的完整清单，不是可由配置继承的占位。"""

    tta: int
    groups: tuple[TTAGroup, ...]
    scales: tuple[float, ...]
    flips: tuple[bool, ...]
    source: str

    @property
    def count(self) -> int:
        return len(self.groups)

    @property
    def explicit_identity(self) -> bool:
        """tta=1 时唯一一组必须是显式恒等（scale=1, flip=False, transforms=()）。"""
        if self.tta != 1 or len(self.groups) != 1:
            return False
        group = self.groups[0]
        return bool(group.identity and not group.transforms and group.scale == 1.0 and not group.flip)

    @property
    def identity_index(self) -> int | None:
        """恒等几何组的序号（tta=1 → 0；tta=10 → scale=1.0 原向那组，index=2）。"""
        found = [group.index for group in self.groups if group.identity]
        if self.tta == 10:
            return found[0] if len(found) == 1 else None
        return found[0] if found else None

    def pipelines(self) -> list[list[dict[str, Any]]]:
        """旧 ``record.tta_pipelines`` 同形：每组一个 transform 列表（恒等组为 ``[]``）。"""
        return [[dict(item) for item in group.transforms] for group in self.groups]

    def as_dict(self) -> dict[str, Any]:
        return {"tta": self.tta, "test_aug_count": self.count,
                "explicit_identity": self.explicit_identity,
                "identity_index": self.identity_index,
                "scales": list(self.scales), "flips": list(self.flips),
                "source": self.source, "groups": [group.as_dict() for group in self.groups],
                "pipelines": self.pipelines()}


def tta_plan(tta: int, protocol: Mapping[str, Any] | None = None) -> TTAPlan:
    """返回 TTA 的显式执行清单。

    ``tta=1``：唯一一组 ``identity``（``scale=1.0, flip=False, transforms=()``），
    即显式 ``[[]]`` 恒等增强；``tta=10``：五尺度 × 原向/翻转共 10 组（先五组原向，
    再五组翻转），每组带 ``RandomScale``（固定 ``[s,s]``）与可选的 ``RandomFlip(p=1)``。
    其他取值（含 0、5、100）一律 ``ValueError``，不静默回退到默认十组。
    """
    if isinstance(tta, bool) or not isinstance(tta, (int, np.integer)):
        raise ValueError(f"--tta 必须是整数 1 或 10，实际 {tta!r}")
    tta = int(tta)
    protocol = _PROTOCOL if protocol is None else protocol
    eval_block = protocol["eval"]
    scales = tuple(float(value) for value in eval_block["tta10_scales"])
    flips = tuple(bool(value) for value in eval_block["tta10_flip"])
    if tta == 1:
        group = TTAGroup(index=0, name="identity", scale=1.0, flip=False,
                         transforms=(), identity=True)
        plan = TTAPlan(tta=1, groups=(group,), scales=(1.0,), flips=(False,),
                       source="explicit identity: single group with empty transform list ([[]])")
        if not plan.explicit_identity:  # pragma: no cover - 常量自检
            raise RuntimeError("tta=1 显式恒等构造失败")
        return plan
    if tta == 10:
        if len(scales) != 5 or len(set(scales)) != 5:
            raise ValueError(f"tta10_scales 必须是 5 个不同尺度，实际 {scales}")
        if flips != (False, True):
            raise ValueError(f"tta10_flip 必须是 [false, true]，实际 {list(flips)}")
        groups: list[TTAGroup] = []
        for flip in flips:
            for scale in scales:
                transforms: list[dict[str, Any]] = [
                    {"type": "RandomScale", "scale": [float(scale), float(scale)]}]
                if flip:
                    transforms.append({"type": "RandomFlip", "p": 1})
                identity = (not flip) and math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-12)
                name = f"scale{float(scale):g}_{'flip' if flip else 'orig'}"
                groups.append(TTAGroup(index=len(groups), name=name, scale=float(scale),
                                       flip=bool(flip), transforms=tuple(transforms),
                                       identity=identity))
        plan = TTAPlan(tta=10, groups=tuple(groups), scales=scales, flips=flips,
                       source="explicit ten groups: five scales × original/flip (original first)")
        combos = {(round(group.scale, 9), group.flip) for group in plan.groups}
        if plan.count != 10 or len(combos) != 10:
            raise RuntimeError(f"tta=10 清单不是十组唯一组合：count={plan.count}, combos={len(combos)}")
        if plan.identity_index is None or plan.groups[plan.identity_index].scale != 1.0:
            raise RuntimeError("tta=10 缺少唯一恒等几何组")
        return plan
    raise ValueError(f"--tta 只支持 1（显式恒等）或 10（五尺度×原/翻），实际 {tta}")


def tta_pipelines(tta: int, protocol: Mapping[str, Any] | None = None) -> list[list[dict[str, Any]]]:
    """旧 ``record.tta_pipelines`` 同形的便利入口：返回显式清单的 transform 列表。"""
    return tta_plan(tta, protocol).pipelines()


# ---------------------------------------------------------------------------
# 2. 压力条件清单、相机掩码、临时掉线
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StressCondition:
    """一个固定压力条件；``family`` 决定用哪个扰动入口。"""

    name: str
    family: str
    description: str
    params: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        out = {"name": self.name, "family": self.family, "description": self.description}
        out.update(dict(self.params))
        return out


def yaw_condition_name(degrees: float) -> str:
    """偏航条件名：−1→``yaw_m1``，−0.5→``yaw_m0.5``，+0.5→``yaw_p0.5``，+1→``yaw_p1``。"""
    value = float(degrees)
    if value == 0.0:
        return "yaw_0"
    return f"yaw_{'p' if value > 0 else 'm'}{abs(value):g}"


def stress_conditions() -> tuple[StressCondition, ...]:
    """13 个固定压力条件：6 单路掉线 + 1 连续5帧随机2路 + 4 偏航 + 1 前视模糊 + 1 前视过曝。"""
    half_h, half_w = FRONT_RECT_FRACTION
    items: list[StressCondition] = []
    for name in RING:
        items.append(StressCondition(
            name=f"outage_{name}", family="single_outage",
            description=f"固定少一路：仅 {name} 掉线",
            params={"dropped_camera": name, "dropped": (name,)}))
    items.append(StressCondition(
        name="chunk5_drop2", family="chunk_dropout",
        description=("每场景按时间每连续 5 帧为一段，段内按种子 24549500、场景、段号确定六路随机顺序，"
                     "去掉前两路；尾段不跨场景"),
        params={"seed": STRESS_SEED, "chunk_frames": CHUNK_FRAMES,
                "drop_cameras": CHUNK_DROP_CAMERAS, "camera_names": RING}))
    for degrees in YAW_DEGREES:
        items.append(StressCondition(
            name=yaw_condition_name(degrees), family="yaw",
            description=(f"相机到自车位姿绕自车竖直轴（z，向上）左乘偏航 {float(degrees):+g}°，"
                         "保持相机中心；图像/点/标签不动，只重投影"),
            params={"yaw_deg": float(degrees), "ego_vertical_axis": "z",
                    "rotation": "R' = Rz(yaw) @ R_c2e", "translation": "t' = t_c2e"}))
    items.append(StressCondition(
        name="front_blur", family="front_blur",
        description=(f"前视中心半宽半高矩形（高 {half_h:g}×宽 {half_w:g}）高斯模糊："
                     f"{BLUR_KERNEL}×{BLUR_KERNEL}、σ={BLUR_SIGMA:g}、反射边界，"
                     "取整幅模糊图的中心区域替换；输入为归一化前 [0,1] RGB"),
        params={"view": FRONT_VIEW, "half_h": half_h, "half_w": half_w,
                "kernel_size": BLUR_KERNEL, "sigma": BLUR_SIGMA,
                "padding": "reflect", "input": "[0,1] RGB before normalization"}))
    items.append(StressCondition(
        name="front_exposure", family="front_exposure",
        description=(f"前视中心半宽半高矩形过曝：clip({EXPOSURE_MULTIPLIER:g}x+{EXPOSURE_ADD:g},0,1)，"
                     "只改中心区域；输入为归一化前 [0,1] RGB；与模糊不叠加"),
        params={"view": FRONT_VIEW, "half_h": half_h, "half_w": half_w,
                "multiplier": EXPOSURE_MULTIPLIER, "add": EXPOSURE_ADD,
                "input": "[0,1] RGB before normalization"}))
    return tuple(items)


STRESS_FAMILIES = ("single_outage", "chunk_dropout", "yaw", "front_blur", "front_exposure")
STRESS_CONDITIONS = stress_conditions()
STRESS_BY_NAME = {condition.name: condition for condition in STRESS_CONDITIONS}
_REUSED = {name: StressCondition(name=name, family="reused", description=f"可复用已验证结果：{name}",
                                 params={}) for name in REUSED_CONDITIONS}


def _resolve_condition(condition: Any) -> StressCondition:
    """把条件名 / 条件字典 / StressCondition 解析成清单里的对象。"""
    if isinstance(condition, StressCondition):
        return condition
    if isinstance(condition, Mapping):
        name = condition.get("name")
        if not isinstance(name, str):
            raise ValueError("条件字典缺少字符串 name")
        return _resolve_condition(name)
    if not isinstance(condition, str):
        raise ValueError(f"条件必须是名称、字典或 StressCondition，实际 {type(condition).__name__}")
    if condition in STRESS_BY_NAME:
        return STRESS_BY_NAME[condition]
    if condition in _REUSED:
        return _REUSED[condition]
    raise ValueError(f"未知压力条件 {condition!r}（可选 {[c.name for c in STRESS_CONDITIONS]} "
                     f"或复用 {list(REUSED_CONDITIONS)}）")


def camera_keep_mask(dropped: Sequence[str] = (), camera_names: Sequence[str] = RING) -> np.ndarray:
    """返回长度为相机数的 bool 保留掩码；掉线相机名不在名单内即报错。"""
    names = tuple(camera_names)
    unknown = set(dropped) - set(names)
    if unknown:
        raise ValueError(f"掉线相机 {sorted(unknown)} 不在相机列 {names}")
    dropped_set = set(dropped)
    return np.array([name not in dropped_set for name in names], dtype=bool)


# ---- 连续 5 帧随机 2 路 -----------------------------------------------------
@dataclass(frozen=True)
class ChunkDropAssignment:
    """某一帧在 ``chunk5_drop2`` 下的掉线安排。"""

    index: int                 # 输入帧序号（与传入顺序对齐）
    scene: str                 # 场景 token
    chunk: int                 # 场景内段号（从 0 起；尾段不跨场景）
    position: int              # 段内位置（按时间排序后 0..段长-1）
    frames_in_chunk: int       # 本段实际帧数（尾段可 <5）
    order: tuple[str, ...]     # 本段六路随机顺序
    dropped: tuple[str, ...]   # 去掉的前两路
    keep_mask: tuple[bool, ...]  # 与相机列序对齐的保留掩码

    def as_dict(self) -> dict[str, Any]:
        return {"index": self.index, "scene": self.scene, "chunk": self.chunk,
                "position": self.position, "frames_in_chunk": self.frames_in_chunk,
                "order": list(self.order), "dropped": list(self.dropped),
                "keep_mask": list(self.keep_mask)}


def _chunk_seed_sequence(seed: int, scene_token: str, chunk_index: int, cameras: int) -> np.random.SeedSequence:
    """段随机流：``sha256("v3-chunk-drop|{seed}|{scene}|{chunk}|{n_cameras}")`` 前 8 字节 + 段号。

    显式写进文档与测试，保证跨进程/跨调用可复算；随机排列由 PCG64 生成。
    """
    text = f"v3-chunk-drop|{int(seed)}|{str(scene_token)}|{int(chunk_index)}|{int(cameras)}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.random.SeedSequence([int(seed), int.from_bytes(digest[:8], "big"),
                                   int(chunk_index), int(cameras)])


def chunk_camera_order(seed: int, scene_token: str, chunk_index: int,
                       camera_names: Sequence[str] = RING) -> tuple[str, ...]:
    """某场景某段的六路随机顺序：只由 (seed, scene_token, chunk_index, 相机数) 决定。"""
    names = tuple(camera_names)
    if not names:
        raise ValueError("相机列不能为空")
    if int(chunk_index) < 0:
        raise ValueError(f"段号必须 >=0：{chunk_index}")
    sequence = _chunk_seed_sequence(seed, scene_token, chunk_index, len(names))
    generator = np.random.Generator(np.random.PCG64(sequence))
    permutation = generator.permutation(len(names))
    return tuple(names[int(i)] for i in permutation)


def chunked_camera_dropout(scene_tokens: Sequence[Any], timestamps: Sequence[float], *,
                           seed: int = STRESS_SEED, chunk_frames: int = CHUNK_FRAMES,
                           drop_cameras: int = CHUNK_DROP_CAMERAS,
                           camera_names: Sequence[str] = RING) -> list[ChunkDropAssignment]:
    """连续 5 帧随机 2 路掉线安排（返回与输入帧顺序对齐的列表）。

    规则：同一场景内按 ``(timestamp, 输入序号)`` 升序排列（时间应唯一；相同时间仅以输入
    序号稳定打破平局）；每连续 ``chunk_frames`` 帧为一段，尾段保留但不跨场景；段号在
    场景内从 0 起；每段随机顺序见 :func:`chunk_camera_order`，去掉前 ``drop_cameras`` 路。
    不同场景/不同段互不影响；打乱全局帧输入顺序不改变每帧的段归属与掉线相机。
    """
    frames = len(scene_tokens)
    if len(timestamps) != frames:
        raise ValueError(f"scene_tokens 长度 {frames} 与 timestamps 长度 {len(timestamps)} 不一致")
    names = tuple(camera_names)
    if len(set(names)) != len(names) or not names:
        raise ValueError(f"相机列非法：{names}")
    chunk_frames = int(chunk_frames)
    drop_cameras = int(drop_cameras)
    if chunk_frames < 1:
        raise ValueError(f"chunk_frames 必须 >=1：{chunk_frames}")
    if not 1 <= drop_cameras <= len(names):
        raise ValueError(f"drop_cameras 必须在 1..{len(names)}：{drop_cameras}")
    scene_strings = [str(token) for token in scene_tokens]
    times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if times.shape != (frames,):
        raise ValueError("timestamps 必须是一维数值序列")
    if not np.all(np.isfinite(times)):
        raise ValueError("timestamps 必须是有限数值")
    groups: dict[str, list[int]] = {}
    for index, scene in enumerate(scene_strings):
        groups.setdefault(scene, []).append(index)
    assignments: list[ChunkDropAssignment | None] = [None] * frames
    for scene, members in groups.items():
        ordered = sorted(members, key=lambda i: (float(times[i]), int(i)))
        for chunk_index, start in enumerate(range(0, len(ordered), chunk_frames)):
            chunk_members = ordered[start:start + chunk_frames]
            order = chunk_camera_order(seed, scene, chunk_index, names)
            dropped = order[:drop_cameras]
            dropped_set = set(dropped)
            keep = tuple(name not in dropped_set for name in names)
            for position, frame_index in enumerate(chunk_members):
                assignments[frame_index] = ChunkDropAssignment(
                    index=int(frame_index), scene=scene, chunk=int(chunk_index),
                    position=int(position), frames_in_chunk=len(chunk_members),
                    order=order, dropped=dropped, keep_mask=keep)
    if any(item is None for item in assignments):  # pragma: no cover - 逻辑自检
        raise RuntimeError("存在未覆盖的帧")
    return [item for item in assignments if item is not None]


def chunk_dropout_keep_matrix(assignments: Sequence[ChunkDropAssignment],
                              camera_names: Sequence[str] = RING) -> np.ndarray:
    """把逐帧安排堆成 [F,V] bool 保留掩码（列序与 ``camera_names`` 对齐）。"""
    names = tuple(camera_names)
    if not assignments:
        return np.zeros((0, len(names)), dtype=bool)
    rows = []
    for assignment in assignments:
        if len(assignment.keep_mask) != len(names):
            raise ValueError("安排与 camera_names 相机数不一致")
        rows.append(assignment.keep_mask)
    return np.asarray(rows, dtype=bool)


def apply_camera_condition(image_mask: Any, condition: Any, *,
                           scene_tokens: Sequence[Any] | None = None,
                           timestamps: Sequence[float] | None = None,
                           camera_names: Sequence[str] = RING,
                           seed: int | None = None) -> np.ndarray:
    """把相机条件作用到掩码副本上：只把掉线/未保留相机的列置假，不改其他输入。

    支持：``clean``（原样副本）、``only_front``、``none``、六个 ``outage_<CAM>``、
    ``chunk5_drop2``（需 ``scene_tokens``/``timestamps``，``seed`` 缺省取协议 24549500）。
    偏航/模糊/过曝不是相机开关，分别用 :func:`project_ego_points` /
    :func:`apply_front_stress`。
    """
    resolved = _resolve_condition(condition)
    names = tuple(camera_names)
    mask = np.asarray(image_mask)
    if mask.ndim < 1 or int(mask.shape[-1]) != len(names):
        raise ValueError(f"image_mask 最后一维应为 {len(names)} 路相机，实际形状 {mask.shape}")
    out = mask.astype(bool, copy=True)
    if resolved.family == "reused":
        if resolved.name == "clean":
            return out
        if resolved.name == "only_front":
            if FRONT_VIEW not in names:
                raise ValueError(f"only_front 需要相机列含前视 {FRONT_VIEW}，实际 {names}")
            keep = np.array([name == FRONT_VIEW for name in names], dtype=bool)
            return out & keep
        if resolved.name == "none":
            return np.zeros_like(out)
        raise AssertionError(resolved.name)  # pragma: no cover
    if resolved.family == "single_outage":
        dropped = resolved.params["dropped"]
        keep = camera_keep_mask(dropped, names)
        return out & keep
    if resolved.family == "chunk_dropout":
        if scene_tokens is None or timestamps is None:
            raise ValueError("chunk5_drop2 需要 scene_tokens 与 timestamps（按场景时间排序分段）")
        if out.ndim != 2:
            raise ValueError(f"chunk5_drop2 需要 [F,V] 掩码，实际 {out.shape}")
        frames = int(out.shape[0])
        if len(scene_tokens) != frames or len(timestamps) != frames:
            raise ValueError("scene_tokens/timestamps 长度必须等于掩码帧数")
        chunk_seed = int(resolved.params["seed"]) if seed is None else int(seed)
        plan = chunked_camera_dropout(scene_tokens, timestamps, seed=chunk_seed,
                                      chunk_frames=int(resolved.params["chunk_frames"]),
                                      drop_cameras=int(resolved.params["drop_cameras"]),
                                      camera_names=names)
        return out & chunk_dropout_keep_matrix(plan, names)
    raise ValueError(f"apply_camera_condition 不处理 {resolved.name!r}（family={resolved.family}）；"
                     "yaw/模糊/过曝请用各自入口")


# ---------------------------------------------------------------------------
# 3. 外参偏航：相机到自车位姿左乘绕自车竖直轴，保持相机中心，求逆再投影
# ---------------------------------------------------------------------------
EPS = 1e-8
#: 坐标约定（写进报告，避免与相机系 Ry / 旧 geometry_calibration 混用）。
YAW_COORDINATE_CONVENTION: dict[str, Any] = {
    "pose": "相机到自车 (R_c2e, t_c2e)：x_ego = R_c2e @ x_cam + t_c2e",
    "ego_axes": {"x": "forward", "y": "left", "z": "up (vertical)"},
    "vertical_axis": "z",
    "rotation_matrix": "Rz(yaw)=[[cos,-sin,0],[sin,cos,0],[0,0,1]]",
    "perturbation": "R' = Rz(yaw) @ R_c2e（绕自车竖直轴左乘，只改朝向）；t' = t_c2e（保持相机中心）",
    "inverse_projection": "x_cam' = R'^T (x_ego - t')；uv = (K @ x_cam')[:2] / z_cam'",
    "angle_sign": "正偏航使相机朝自车 +y（左）转；固定场景点在图像中向 +u（右）移动，近似 Δu≈fx·tan(yaw)",
    "valid_rule": "z_cam > 1e-8 且 uv 有限且 0<=u<W、0<=v<H（半开区间：u=671.99 合法，u=672 非法）",
    "image": "不变（只重投影，不改像素）",
    "points": "不变（自车坐标不改）",
    "labels": "不变",
    "note": "旧 alignment/geometry_calibration/projection.py 的 yaw 是相机系绕 y 轴扰动；本文件按 V3 协议先统一到相机到自车位姿后绕自车竖直轴左乘，两者不可混用。",
}


def ego_vertical_yaw_matrix(degrees: float) -> np.ndarray:
    """绕自车竖直轴（z，向上）的旋转矩阵 ``Rz``（行向量/列向量均按普通矩阵乘法左乘）。"""
    angle = math.radians(float(degrees))
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine, 0.0],
                     [sine, cosine, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _as_rotation(rotation: Any, name: str = "rotation") -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"{name} 必须是 (3,3)，实际 {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} 含非有限值")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3, rtol=0.0):
        raise ValueError(f"{name} 不是正交旋转（R^T R != I）")
    if float(np.linalg.det(matrix)) <= 0.0:
        raise ValueError(f"{name} 行列式应为 +1（右手旋转），实际 {np.linalg.det(matrix):.6f}")
    return matrix


def _as_translation(translation: Any, name: str = "translation") -> np.ndarray:
    vector = np.asarray(translation, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} 必须是 (3,)，实际 {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 含非有限值")
    return vector


def yaw_extrinsic(rotation: Any, translation: Any, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """相机到自车位姿左乘自车竖直轴偏航，保持相机中心：返回 ``(R', t')``。

    ``R' = Rz(degrees) @ R``，``t' = t``。``degrees == 0`` 时直接返回原 ``R,t`` 的
    float64 拷贝（恒等，不引入任何浮点误差），保证 0° 逐位还原。输入 ``R`` 必须正交且
    行列式 +1；图像、点、标签不在此函数内出现。
    """
    matrix = _as_rotation(rotation)
    vector = _as_translation(translation)
    value = float(degrees)
    if not math.isfinite(value):
        raise ValueError(f"偏航角必须有限：{degrees}")
    if value == 0.0:
        return matrix.copy(), vector.copy()
    return ego_vertical_yaw_matrix(value) @ matrix, vector.copy()


def project_ego_points(points_ego: Any, rotation: Any, translation: Any, intrinsic: Any,
                       hw: Sequence[int] = (378, 672), yaw_deg: float = 0.0) -> dict[str, Any]:
    """自车坐标点按给定相机到自车位姿与外参偏航重投影。

    返回 ``{"uv": [N,2] float64, "depth": [N] float64, "valid": [N] bool, "rotation",
    "translation"}``；深度 <=1e-8 的行 UV 记 0 且无效（不计入 UV 位移统计）。
    """
    points = np.asarray(points_ego, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_ego 必须是 [N,3]，实际 {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError("points_ego 含非有限值")
    matrix = _as_rotation(rotation)
    vector = _as_translation(translation)
    kalib = np.asarray(intrinsic, dtype=np.float64)
    if kalib.shape != (3, 3) or not np.all(np.isfinite(kalib)):
        raise ValueError(f"intrinsic 必须是有限 (3,3)，实际 {kalib.shape}")
    height, width = int(hw[0]), int(hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"hw 非法：{hw}")
    rotated, shifted = yaw_extrinsic(matrix, vector, yaw_deg)
    camera = (points - shifted) @ rotated                     # 行向量：x_cam = R'^T (x_ego - t')
    uvw = camera @ kalib.T
    depth = uvw[:, 2].copy()
    uv = np.zeros((points.shape[0], 2), dtype=np.float64)
    positive = depth > EPS
    uv[positive] = uvw[positive, :2] / depth[positive, None]
    finite = np.isfinite(uv).all(axis=-1)
    valid = (positive & finite
             & (uv[:, 0] >= 0.0) & (uv[:, 0] < float(width))
             & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(height)))
    return {"uv": uv, "depth": depth, "valid": valid,
            "rotation": rotated, "translation": shifted}


def _displacement_summary(du: np.ndarray, dv: np.ndarray) -> tuple[dict[str, Any], float | None, float | None]:
    count = int(du.size)
    if count == 0:
        return ({"count": 0, "mean_px": None, "median_px": None, "p95_px": None,
                 "max_px": None, "min_px": None}, None, None)
    distance = np.sqrt(du * du + dv * dv)
    summary = {"count": count,
               "mean_px": float(distance.mean()),
               "median_px": float(np.median(distance)),
               "p95_px": float(np.percentile(distance, 95.0)),
               "max_px": float(distance.max()),
               "min_px": float(distance.min())}
    return summary, float(du.mean()), float(dv.mean())


def _pair_stats(clean: Mapping[str, Any], yaw: Mapping[str, Any],
                hw: Sequence[int]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """比较 clean 与偏航后投影，返回单相机统计与 both-valid 位移分量。"""
    height, width = int(hw[0]), int(hw[1])
    clean_valid = clean["valid"].astype(bool)
    yaw_valid = yaw["valid"].astype(bool)
    both = clean_valid & yaw_valid
    gained = (~clean_valid) & yaw_valid
    yaw_depth_ok = yaw["depth"] > EPS
    u = yaw["uv"][:, 0]
    v = yaw["uv"][:, 1]
    finite_u = np.isfinite(u)
    finite_v = np.isfinite(v)
    bad_u = (~finite_u) | (u < 0.0) | (u >= float(width))
    bad_v = (~finite_v) | (v < 0.0) | (v >= float(height))
    out_of_frame = clean_valid & yaw_depth_ok & (bad_u | bad_v)
    nonpositive_depth = clean_valid & (~yaw_valid) & (~yaw_depth_ok)
    lost = clean_valid & (~yaw_valid)
    du = yaw["uv"][both, 0] - clean["uv"][both, 0]
    dv = yaw["uv"][both, 1] - clean["uv"][both, 1]
    disp, du_mean, dv_mean = _displacement_summary(du, dv)
    breakdown = {
        "u_lt_0": int(np.sum(out_of_frame & finite_u & (u < 0.0))),
        "u_ge_w": int(np.sum(out_of_frame & finite_u & (u >= float(width)))),
        "v_lt_0": int(np.sum(out_of_frame & finite_v & (v < 0.0))),
        "v_ge_h": int(np.sum(out_of_frame & finite_v & (v >= float(height)))),
        "nonfinite_u": int(np.sum(out_of_frame & (~finite_u))),
        "nonfinite_v": int(np.sum(out_of_frame & (~finite_v))),
    }
    stats = {
        "clean_valid": int(clean_valid.sum()),
        "yaw_valid": int(yaw_valid.sum()),
        "valid_both": int(both.sum()),
        "lost": int(lost.sum()),
        "gained": int(gained.sum()),
        "out_of_frame": int(out_of_frame.sum()),
        "nonpositive_depth": int(nonpositive_depth.sum()),
        "boundary_breakdown": breakdown,
        "uv_displacement_px": disp,
        "du_mean_px": du_mean,
        "dv_mean_px": dv_mean,
    }
    return stats, du, dv


def _overall_stats(per_camera: Sequence[Mapping[str, Any]],
                   du_all: np.ndarray, dv_all: np.ndarray) -> dict[str, Any]:
    keys = ("clean_valid", "yaw_valid", "valid_both", "lost", "gained",
            "out_of_frame", "nonpositive_depth")
    overall: dict[str, Any] = {key: int(sum(int(stats[key]) for stats in per_camera)) for key in keys}
    breakdown_keys = ("u_lt_0", "u_ge_w", "v_lt_0", "v_ge_h", "nonfinite_u", "nonfinite_v")
    overall["boundary_breakdown"] = {
        key: int(sum(int(stats["boundary_breakdown"][key]) for stats in per_camera))
        for key in breakdown_keys}
    disp, du_mean, dv_mean = _displacement_summary(du_all, dv_all)
    overall["uv_displacement_px"] = disp
    overall["du_mean_px"] = du_mean
    overall["dv_mean_px"] = dv_mean
    return overall


def yaw_projection_report(points_ego: Any, rotations: Any, translations: Any, intrinsics: Any,
                          hw: Sequence[int] = (378, 672), *,
                          degrees: Sequence[float] = YAW_DEGREES,
                          camera_names: Sequence[str] = RING) -> dict[str, Any]:
    """偏航外参重投影报告（只吃几何/内参，不含标签或真值）。

    ``points_ego`` [N,3] 自车坐标；``rotations`` [V,3,3] 与 ``translations`` [V,3] 是
    相机到自车位姿（按 ``camera_names`` 列序）；``intrinsics`` [V,3,3] 为网络输入
    378×672 下的内参。返回逐偏航角 × 逐相机及合计的统计：clean/yaw 有效数、双方有效数、
    丢失/新增、出界（边界越界与各边界分解）、非正深度、实际 UV 位移（mean/median/P95/
    max/min 以及 du、dv 均值）与坐标约定；另含独立 0° 还原校验 ``zero_restore``。
    计数单位是「相机-点票」；位移统计只在 clean 与 yaw 都有效的票上计算。
    """
    points = np.asarray(points_ego, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_ego 必须是 [N,3]，实际 {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError("points_ego 含非有限值")
    names = tuple(camera_names)
    views = len(names)
    rotation_stack = np.asarray(rotations, dtype=np.float64)
    translation_stack = np.asarray(translations, dtype=np.float64)
    intrinsic_stack = np.asarray(intrinsics, dtype=np.float64)
    if rotation_stack.shape != (views, 3, 3):
        raise ValueError(f"rotations 必须是 [{views},3,3]，实际 {rotation_stack.shape}")
    if translation_stack.shape != (views, 3):
        raise ValueError(f"translations 必须是 [{views},3]，实际 {translation_stack.shape}")
    if intrinsic_stack.shape != (views, 3, 3):
        raise ValueError(f"intrinsics 必须是 [{views},3,3]，实际 {intrinsic_stack.shape}")
    for index in range(views):
        _as_rotation(rotation_stack[index], f"rotations[{index}]")
        _as_translation(translation_stack[index], f"translations[{index}]")
    if not np.all(np.isfinite(intrinsic_stack)):
        raise ValueError("intrinsics 含非有限值")
    height, width = int(hw[0]), int(hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"hw 非法：{hw}")
    degree_list = [float(value) for value in degrees]
    if any(not math.isfinite(value) for value in degree_list):
        raise ValueError(f"degrees 含非有限值：{degrees}")

    clean = [project_ego_points(points, rotation_stack[v], translation_stack[v],
                                intrinsic_stack[v], (height, width), 0.0)
             for v in range(views)]
    # 独立 0° 还原：经 yaw_extrinsic(0°) 再投影，要求 UV/有效性/深度逐位等于 clean。
    zero_ok = True
    zero_max_uv_diff = 0.0
    zero_valid_equal = True
    for v in range(views):
        zero = project_ego_points(points, rotation_stack[v], translation_stack[v],
                                  intrinsic_stack[v], (height, width), 0.0)
        uv_equal = bool(np.array_equal(zero["uv"], clean[v]["uv"]))
        valid_equal = bool(np.array_equal(zero["valid"], clean[v]["valid"]))
        depth_equal = bool(np.array_equal(zero["depth"], clean[v]["depth"]))
        difference = float(np.max(np.abs(zero["uv"] - clean[v]["uv"]))) if points.shape[0] else 0.0
        zero_max_uv_diff = max(zero_max_uv_diff, difference)
        zero_valid_equal = zero_valid_equal and valid_equal
        zero_ok = zero_ok and uv_equal and valid_equal and depth_equal
        pose_equal = (np.array_equal(zero["rotation"], _as_rotation(rotation_stack[v]))
                      and np.array_equal(zero["translation"], _as_translation(translation_stack[v])))
        zero_ok = zero_ok and pose_equal

    conditions: dict[str, Any] = {}
    for degrees_value in degree_list:
        per_camera: dict[str, Any] = {}
        du_parts: list[np.ndarray] = []
        dv_parts: list[np.ndarray] = []
        for v, name in enumerate(names):
            yaw = project_ego_points(points, rotation_stack[v], translation_stack[v],
                                     intrinsic_stack[v], (height, width), degrees_value)
            stats, du, dv = _pair_stats(clean[v], yaw, (height, width))
            per_camera[name] = stats
            du_parts.append(du)
            dv_parts.append(dv)
        du_all = np.concatenate(du_parts) if du_parts else np.zeros(0, dtype=np.float64)
        dv_all = np.concatenate(dv_parts) if dv_parts else np.zeros(0, dtype=np.float64)
        key = yaw_condition_name(degrees_value)
        conditions[key] = {
            "name": key,
            "yaw_deg": degrees_value,
            "per_camera": per_camera,
            "overall": _overall_stats([per_camera[name] for name in names], du_all, dv_all),
        }
    return {
        "protocol": {"role": STRESS_ROLE, "tta": STRESS_TTA, "seed": STRESS_SEED,
                     "slot_pair": list(STRESS_SLOT_PAIR),
                     "note": "压力固定 s1/last/TTA=1；本报告只做外参偏航重投影，不改变图像/点/标签"},
        "coordinate_convention": dict(YAW_COORDINATE_CONVENTION),
        "hw": [height, width],
        "views": list(names),
        "points": int(points.shape[0]),
        "degrees": degree_list,
        "zero_restore": {"exact": bool(zero_ok), "valid_equal": bool(zero_valid_equal),
                         "max_abs_uv_diff": float(zero_max_uv_diff),
                         "note": "0° 时 R'=R、t'=t，重投影 UV/有效性/深度必须与 clean 逐位相同"},
        "conditions": conditions,
        "count_unit": "相机-点票（同一自车点可在多路相机计票）；UV 位移统计只用 clean 与 yaw 都有效的票",
    }


# ---------------------------------------------------------------------------
# 4. 前视中心局部模糊 / 过曝（输入为 resize 后、归一化前 [0,1] RGB）
# ---------------------------------------------------------------------------
def front_region_bounds(height: int, width: int, half_h: float = FRONT_RECT_FRACTION[0],
                        half_w: float = FRONT_RECT_FRACTION[1]) -> tuple[int, int, int, int]:
    """前视中心半宽半高矩形：返回 ``(top, bottom, left, right)``（半开区间）。

    区域高 ``floor(H*half_h)``、宽 ``floor(W*half_w)``，居中放置：378×672、0.5/0.5 →
    ``(94, 283, 168, 504)``（189×336 像素，恰为高、宽各 50%）。
    """
    height, width = int(height), int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"图像尺寸必须为正：{height}×{width}")
    for name, value in (("half_h", half_h), ("half_w", half_w)):
        value = float(value)
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"{name} 必须在 (0,1]：{half_h}/{half_w}")
    region_h = int(math.floor(height * float(half_h)))
    region_w = int(math.floor(width * float(half_w)))
    if region_h < 1 or region_w < 1:
        raise ValueError(f"中心区域尺寸非法：{region_h}×{region_w}")
    top = (height - region_h) // 2
    left = (width - region_w) // 2
    return int(top), int(top + region_h), int(left), int(left + region_w)


def gaussian_kernel_1d(size: int = BLUR_KERNEL, sigma: float = BLUR_SIGMA) -> torch.Tensor:
    """一维归一化高斯核（float32），用于可分离二维卷积。"""
    size = int(size)
    sigma = float(sigma)
    if size < 3 or size % 2 == 0:
        raise ValueError(f"高斯核长度必须是 >=3 的奇数：{size}")
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"σ 必须为正：{sigma}")
    offset = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    kernel = torch.exp(-(offset ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _check_unit_rgb(images: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(images) or images.dim() != 4:
        raise ValueError(f"{name} 必须是 [B,3,H,W] 的 [0,1] RGB 张量")
    if int(images.shape[1]) != 3:
        raise ValueError(f"{name} 必须是 3 通道 RGB，实际 {int(images.shape[1])} 通道")
    if int(images.shape[0]) < 1:
        raise ValueError(f"{name} batch 不能为空")
    if not torch.is_floating_point(images):
        raise ValueError(f"{name} 必须是浮点 [0,1] RGB（归一化前），实际 {images.dtype}")
    if not bool(torch.isfinite(images).all()):
        raise ValueError(f"{name} 含非有限值")
    low, high = float(images.min()), float(images.max())
    if low < -1e-6 or high > 1.0 + 1e-6:
        raise ValueError(f"{name} 应在归一化前 [0,1] 区间，实际范围 [{low:.6g}, {high:.6g}]；"
                         "不要传已归一化的图像")


def _check_blur_region(region_h: int, region_w: int, kernel_size: int) -> int:
    kernel_size = int(kernel_size)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"高斯核尺寸必须是 >=3 的奇数：{kernel_size}")
    pad = kernel_size // 2
    if region_h <= pad or region_w <= pad:
        raise ValueError(f"中心区域 {region_h}×{region_w} 不足以做 {kernel_size}×{kernel_size} "
                         f"反射高斯模糊（高、宽都需 > {pad}）")
    return pad


def front_central_gaussian_blur(images: torch.Tensor, *, kernel_size: int = BLUR_KERNEL,
                                sigma: float = BLUR_SIGMA,
                                half_h: float = FRONT_RECT_FRACTION[0],
                                half_w: float = FRONT_RECT_FRACTION[1]) -> torch.Tensor:
    """前视（单视图 batch）中心矩形局部高斯模糊：``[B,3,H,W]`` [0,1] RGB → 同形状。

    实现：对**整幅图**做可分离 ``kernel_size×kernel_size``、σ、反射边界（``F.pad(...,
    mode='reflect')``）的高斯卷积，再**只取模糊图的中心区域**替换原图；区域外逐位不变。
    输入/输出 dtype 相同（半精度输入内部按 float32 计算再回转）。
    """
    _check_unit_rgb(images, "front_central_gaussian_blur 输入")
    height, width = int(images.shape[-2]), int(images.shape[-1])
    top, bottom, left, right = front_region_bounds(height, width, half_h, half_w)
    pad = _check_blur_region(bottom - top, right - left, kernel_size)
    if height <= pad or width <= pad:
        raise ValueError(f"图像 {height}×{width} 太小，无法做 {kernel_size} 反射补边（需高、宽 > {pad}）")
    compute_dtype = torch.float64 if images.dtype == torch.float64 else torch.float32
    work = images.to(compute_dtype)
    kernel = gaussian_kernel_1d(kernel_size, sigma).to(device=work.device, dtype=compute_dtype)
    padded = F.pad(work, (pad, pad, pad, pad), mode="reflect")
    flat = padded.reshape(1, -1, int(padded.shape[-2]), int(padded.shape[-1]))  # [1,B*C,H+2p,W+2p]
    channels = int(flat.shape[1])
    horizontal = kernel.reshape(1, 1, 1, int(kernel_size)).expand(channels, 1, 1, int(kernel_size))
    vertical = kernel.reshape(1, 1, int(kernel_size), 1).expand(channels, 1, int(kernel_size), 1)
    blurred = F.conv2d(flat, horizontal, groups=channels)
    blurred = F.conv2d(blurred, vertical, groups=channels).reshape_as(work)
    output = images.clone()
    output[..., top:bottom, left:right] = blurred[..., top:bottom, left:right].to(images.dtype)
    return output


def front_central_overexposure(images: torch.Tensor, *,
                               multiplier: float = EXPOSURE_MULTIPLIER,
                               add: float = EXPOSURE_ADD,
                               half_h: float = FRONT_RECT_FRACTION[0],
                               half_w: float = FRONT_RECT_FRACTION[1]) -> torch.Tensor:
    """前视（单视图 batch）中心矩形过曝：区域内 ``clip(multiplier*x + add, 0, 1)``。

    输入 ``[B,3,H,W]`` 归一化前 [0,1] RGB；只改中心区域，区域外逐位不变；dtype 保持。
    """
    _check_unit_rgb(images, "front_central_overexposure 输入")
    multiplier, add = float(multiplier), float(add)
    if not math.isfinite(multiplier) or not math.isfinite(add):
        raise ValueError(f"过曝参数必须有限：{multiplier}/{add}")
    height, width = int(images.shape[-2]), int(images.shape[-1])
    top, bottom, left, right = front_region_bounds(height, width, half_h, half_w)
    compute_dtype = torch.float64 if images.dtype == torch.float64 else torch.float32
    region = images[..., top:bottom, left:right].to(compute_dtype)
    exposed = torch.clamp(region * multiplier + add, 0.0, 1.0)
    output = images.clone()
    output[..., top:bottom, left:right] = exposed.to(images.dtype)
    return output


def apply_front_stress(images: torch.Tensor, condition: Any = "clean", *,
                       view_index: int = FRONT_INDEX,
                       camera_names: Sequence[str] = RING) -> torch.Tensor:
    """把前视局部退化作用到图像：``clean`` / ``front_blur`` / ``front_exposure``（不叠加）。

    ``images`` 可為单视图 batch ``[B,3,H,W]``（直接视为前视）或六路容器
    ``[B,V,3,H,W]``（只改 ``view_index`` 指定的前视槽，默认 0=CAM_FRONT；其余视图逐位
    不变）。输入须为 resize 后、归一化前 [0,1] RGB。返回新张量；``clean`` 返回输入本身。
    """
    resolved = _resolve_condition(condition)
    if resolved.family == "reused":
        if resolved.name != "clean":
            raise ValueError(f"apply_front_stress 只处理 clean/front_blur/front_exposure，"
                             f"不是 {resolved.name!r}（相机条件用 apply_camera_condition）")
        return images
    if resolved.family not in ("front_blur", "front_exposure"):
        raise ValueError(f"apply_front_stress 不处理 {resolved.name!r}（family={resolved.family}）")
    if not torch.is_tensor(images) or images.dim() not in (4, 5):
        raise ValueError(f"images 必须是 [B,3,H,W] 或 [B,V,3,H,W]，实际 "
                         f"{tuple(images.shape) if torch.is_tensor(images) else type(images).__name__}")
    names = tuple(camera_names)
    if images.dim() == 4:
        if int(view_index) not in (0, FRONT_INDEX):
            raise ValueError(f"四维单视图输入没有相机槽，view_index 只能为 0/FRONT_INDEX，实际 {view_index}")
        selected = images
    else:
        views = int(images.shape[1])
        if views != len(names):
            raise ValueError(f"五维图像视图数 {views} != 相机数 {len(names)}")
        if int(view_index) < 0 or int(view_index) >= views:
            raise ValueError(f"view_index 越界：{view_index}（0..{views - 1}）")
        if names[int(view_index)] != FRONT_VIEW:
            raise ValueError(f"view_index={view_index} 对应 {names[int(view_index)]}，不是前视 {FRONT_VIEW}；"
                             "只允许退化前视槽")
        selected = images[:, int(view_index)]
    if resolved.family == "front_blur":
        degraded = front_central_gaussian_blur(
            selected, kernel_size=int(resolved.params["kernel_size"]),
            sigma=float(resolved.params["sigma"]),
            half_h=float(resolved.params["half_h"]), half_w=float(resolved.params["half_w"]))
    else:
        degraded = front_central_overexposure(
            selected, multiplier=float(resolved.params["multiplier"]),
            add=float(resolved.params["add"]),
            half_h=float(resolved.params["half_h"]), half_w=float(resolved.params["half_w"]))
    if images.dim() == 4:
        return degraded
    output = images.clone()
    output[:, int(view_index)] = degraded
    return output


def region_change_report(original: torch.Tensor, degraded: torch.Tensor, *,
                         half_h: float = FRONT_RECT_FRACTION[0],
                         half_w: float = FRONT_RECT_FRACTION[1]) -> dict[str, Any]:
    """比较原图与退化图，分别记录**区域内、区域外、全场**的变化量（用于压力报表）。

    输入形状须一致，可为 ``[B,3,H,W]`` 或含视图维 ``[B,V,3,H,W]``；区域取最后两维。
    返回每区 ``values``（元素数）、``changed_values``、``changed_fraction``、
    ``max_abs_change``、``mean_abs_change``（按未经归一化的 [0,1] 值）。
    """
    if not torch.is_tensor(original) or not torch.is_tensor(degraded):
        raise ValueError("original/degraded 必须是张量")
    if tuple(original.shape) != tuple(degraded.shape):
        raise ValueError(f"形状不一致：{tuple(original.shape)} vs {tuple(degraded.shape)}")
    if original.dim() < 2:
        raise ValueError(f"张量至少要有 H,W 两维，实际 {tuple(original.shape)}")
    height, width = int(original.shape[-2]), int(original.shape[-1])
    top, bottom, left, right = front_region_bounds(height, width, half_h, half_w)
    difference = (degraded.float() - original.float()).abs()
    inside = torch.zeros((height, width), dtype=torch.bool, device=difference.device)
    inside[top:bottom, left:right] = True
    outside = ~inside
    full = torch.ones((height, width), dtype=torch.bool, device=difference.device)

    def _stats(mask: torch.Tensor) -> dict[str, Any]:
        values = difference[..., mask]
        total = int(values.numel())
        changed = int((values > 0).sum())
        return {"values": total, "changed_values": changed,
                "changed_fraction": (float(changed) / float(total)) if total else None,
                "max_abs_change": float(values.max()) if total else None,
                "mean_abs_change": float(values.mean()) if total else None}

    return {
        "shape": list(original.shape),
        "region": {"top": top, "bottom": bottom, "left": left, "right": right,
                   "height": bottom - top, "width": right - left,
                   "half_h": float(half_h), "half_w": float(half_w)},
        "inside": _stats(inside),
        "outside": _stats(outside),
        "full": _stats(full),
        "note": "区域按 [0,1] 归一化前的像素值比较；区域内/区域外/全场分别统计",
    }


# ---------------------------------------------------------------------------
# 5. 实际计时入口（真实调用；CPU/CUDA 如实记录）
# ---------------------------------------------------------------------------
def _torch_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求 CUDA 同步计时，但当前环境 torch.cuda.is_available() 为 False")
        torch.cuda.synchronize(device)


def timed_benchmark(run_once: Callable[[], Any], *, warmup: int = 50, timed: int = 500,
                    device: str | torch.device | None = None) -> dict[str, Any]:
    """实际计时入口：真实执行 ``warmup`` 次预热后再执行 ``timed`` 次并逐次计时。

    - ``run_once`` 是无参 callable，每次调用完成一帧/一个条件的实际工作（读帧、预处理、
      视觉、点云、回填等由调用方封装；本函数不伪造工作）。
    - ``device`` 为 ``"cuda"`` / ``torch.device("cuda:N")`` 时在每个计时窗口边界调用
      ``torch.cuda.synchronize``，并在结果中记 ``cuda_synchronized=True``；CPU 或
      ``device=None`` 时不调用 CUDA，记 ``cuda_synchronized=False``。
    - 返回逐次毫秒样本与汇总：``mean/min/max/p50/p95``、``per_second``（timed 次/实测
      计时总和）、``wall_seconds``（含 warmup）、``timed_wall_seconds``、
      ``actual_calls``（= warmup+timed，证明真实调用次数）与 ``clock`` 名称。
    - 计时含每次调用的框架/同步开销，用于同一机器同一精度的相对比较；不外推 GPU 数值。
    """
    if not callable(run_once):
        raise TypeError(f"run_once 必须可调用，实际 {type(run_once).__name__}")
    if isinstance(warmup, bool) or isinstance(timed, bool):
        raise ValueError("warmup/timed 必须是整数")
    warmup, timed = int(warmup), int(timed)
    if warmup < 0:
        raise ValueError(f"warmup 必须 >=0：{warmup}")
    if timed < 1:
        raise ValueError(f"timed 必须 >=1：{timed}")
    target = torch.device("cpu") if device is None else torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 计时但当前环境无可用 CUDA")
    synchronized = target.type == "cuda"
    window_start = time.perf_counter()
    for _ in range(warmup):
        run_once()
    _torch_synchronize(target)
    timed_wall_start = time.perf_counter()
    samples_seconds: list[float] = []
    for _ in range(timed):
        _torch_synchronize(target)
        start = time.perf_counter()
        run_once()
        _torch_synchronize(target)
        samples_seconds.append(time.perf_counter() - start)
    timed_wall = time.perf_counter() - timed_wall_start
    wall = time.perf_counter() - window_start
    samples_ms = [float(value * 1000.0) for value in samples_seconds]
    array = np.asarray(samples_ms, dtype=np.float64)
    total_timed_seconds = float(array.sum() / 1000.0)
    return {
        "mode": "actual_execution",
        "clock": "time.perf_counter",
        "device": str(target),
        "cuda_synchronized": bool(synchronized),
        "warmup_calls": warmup,
        "timed_calls": timed,
        "actual_calls": warmup + timed,
        "wall_seconds": float(wall),
        "timed_wall_seconds": float(timed_wall),
        "timed_seconds_sum": total_timed_seconds,
        "mean_ms": float(array.mean()),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
        "p50_ms": float(np.percentile(array, 50.0)),
        "p95_ms": float(np.percentile(array, 95.0)),
        "per_second": (float(timed) / total_timed_seconds) if total_timed_seconds > 0 else None,
        "samples_ms": samples_ms,
        "note": "逐次计时含窗口边界 torch.cuda.synchronize（仅 CUDA 设备）开销；是实际调用计时，不是静态估计",
    }


def benchmark_stress(apply_condition: Callable[[StressCondition], Any], *,
                     conditions: Sequence[Any] | None = None,
                     warmup: int = 50, timed: int = 500,
                     device: str | torch.device | None = None) -> dict[str, Any]:
    """对压力条件逐个调用 ``apply_condition(condition)`` 做实际计时。

    ``apply_condition`` 是实际执行扰动的 callable（如把模糊/过曝作用到已读入的
    [0,1] 图像张量，或按偏航重投影一批点；也可封装整帧代价）。每个条件先 warmup
    次再 timed 次，结果按条件名/族列出逐次汇总；不预填任何 GPU/吞吐结论。
    """
    if not callable(apply_condition):
        raise TypeError(f"apply_condition 必须可调用，实际 {type(apply_condition).__name__}")
    selected = ([_resolve_condition(item) for item in conditions] if conditions is not None
                else list(STRESS_CONDITIONS))
    if not selected:
        raise ValueError("conditions 不能为空")
    results = []
    for condition in selected:
        measured = timed_benchmark(lambda item=condition: apply_condition(item),
                                   warmup=warmup, timed=timed, device=device)
        measured["condition"] = condition.name
        measured["family"] = condition.family
        results.append(measured)
    return {
        "protocol": {"warmup": int(warmup), "timed": int(timed),
                     "device": "cpu" if device is None else str(torch.device(device)),
                     "method": "实际调用 apply_condition(condition) 计时；未执行的内容不计入",
                     "role": STRESS_ROLE, "tta": STRESS_TTA, "seed": STRESS_SEED},
        "conditions": results,
    }


__all__ = [
    "PROTOCOL_PATH", "RING", "FRONT_VIEW", "FRONT_INDEX", "REUSED_CONDITIONS", "load_protocol",
    "TTA_COUNTS", "EXPLORATION_TTA", "FINAL_TTA", "TTA_SCALES", "TTA_FLIPS",
    "STRESS_SEED", "STRESS_ROLE", "STRESS_TTA", "STRESS_SLOT_PAIR", "SINGLE_CAMERA_OUTAGES",
    "CHUNK_FRAMES", "CHUNK_DROP_CAMERAS", "YAW_DEGREES", "FRONT_RECT_FRACTION",
    "BLUR_KERNEL", "BLUR_SIGMA", "EXPOSURE_MULTIPLIER", "EXPOSURE_ADD",
    "TTAGroup", "TTAPlan", "tta_plan", "tta_pipelines",
    "StressCondition", "STRESS_FAMILIES", "STRESS_CONDITIONS", "STRESS_BY_NAME",
    "yaw_condition_name", "stress_conditions", "camera_keep_mask",
    "ChunkDropAssignment", "chunk_camera_order", "chunked_camera_dropout",
    "chunk_dropout_keep_matrix", "apply_camera_condition",
    "EPS", "YAW_COORDINATE_CONVENTION", "ego_vertical_yaw_matrix", "yaw_extrinsic",
    "project_ego_points", "yaw_projection_report",
    "front_region_bounds", "gaussian_kernel_1d", "front_central_gaussian_blur",
    "front_central_overexposure", "apply_front_stress", "region_change_report",
    "timed_benchmark", "benchmark_stress",
]
