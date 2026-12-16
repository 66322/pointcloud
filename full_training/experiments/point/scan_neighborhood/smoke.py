"""扫描近邻（`scan_neighborhood`）纯 CPU 冒烟：邻接规则、零初始化、四格容量与安装。

**不读真实数据、不加载上游 pointcept、不训练、不产生科研结论。** 它证明：

1. 邻接规则的实现与逐点暴力参考**逐位一致**（欧氏/方向两种排序）；
2. 排除自身、同帧限制、1 m 距离上限、`0.30 + 0.02×中心量程` 量程差、8 点上限、角距排序、
   原点（传感器原点）点不参与；
3. 四格最后一层零初始化 ⇒ 输出特征与输入**完全相同**；无邻居的点在非零初始化后也保持不变；
4. 四格参数量相同、两支线性/非线性相互独立；前向公式与手写公式逐位一致（常规残差与分路）；
5. 局部邻居号 → 批内全局行号的拼接正确（Mix3D 前建图、collate 时加偏移）；
6. `install_scan` 在最小上游结构替身上把「scan → 原 SerializedPooling」包进首个池化位置，
   重复安装/缺 enc/通道不符/缺 PointModule 都会明确报错；
7. 本实验配置的协议段与 `_ptv3_base/paths.py` 常量一致，四格登记与方案表格一致；
8. 数据侧接线：`register_scan_keys` 只扩 keys，`ScanDataset` 返回邻居表并弹出原始字段。

用法（仓库根目录）：

    python experiments/point/scan_neighborhood/smoke.py
"""
from types import SimpleNamespace
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch import nn

import evaluate as evaluation
import model as scan
import paths as pathmod

CONFIG = HERE / "configs" / "scan_50ep.json"
PASSED = []


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


def expect_system_exit(name, function):
    """被检查的保护必须明确报错（入口契约用 SystemExit，数据契约用 ValueError）。"""
    try:
        function()
    except (SystemExit, ValueError, KeyError):
        return
    raise SystemExit(f"[自检失败] {name} 应报错退出但没有")


# ---------------------------------------------------------------- 纯暴力参考实现
def reference_neighbors(xyz, point_id, *, mode, radius_m=1.0, max_neighbors=8,
                        range_base_m=0.30, range_slope=0.02):
    """逐点暴力参考（只用于小规模核对；与 model.build_scan_neighbors 的规则逐字对应）。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    point_id = np.asarray(point_id, dtype=np.int64)
    ranges = np.linalg.norm(xyz, axis=1)
    unit = xyz / np.maximum(ranges, 1e-12)[:, None]
    result = np.full((len(xyz), max_neighbors), -1, dtype=np.int32)
    for center in range(len(xyz)):
        if ranges[center] <= 1e-6:
            continue
        candidates = []
        for other in range(len(xyz)):
            if other == center or ranges[other] <= 1e-6:
                continue
            distance = float(np.linalg.norm(xyz[other] - xyz[center]))
            if distance > radius_m:
                continue
            if abs(ranges[other] - ranges[center]) > range_base_m + range_slope * ranges[center]:
                continue
            if mode == "direction":
                angle = float(np.arccos(np.clip(unit[center] @ unit[other], -1.0, 1.0)))
                candidates.append((angle, distance, int(point_id[other]), other))
            else:
                candidates.append((distance, int(point_id[other]), other))
        candidates.sort()
        for slot, item in enumerate(candidates[:max_neighbors]):
            result[center, slot] = item[-1]
    return result


def random_cloud(seed=0, count=80):
    """小规模随机帧：一个近原点簇 + 一个 5 m 附近的簇，保证有 1 m 内候选。"""
    generator = np.random.default_rng(seed)
    near = generator.uniform(-0.8, 0.8, size=(count // 2, 3))
    far = generator.uniform(4.2, 5.8, size=(count - count // 2, 3))
    return np.concatenate((near, far), axis=0)


# ---------------------------------------------------------------- 上游结构替身
class FakePointModule(nn.Module):
    """模拟上游 `PointModule`（PointSequential 只对 PointModule 调 module(point)）。"""


class FakeBlock(FakePointModule):
    def __init__(self, channels=32):
        super().__init__()
        self.proj = nn.Linear(channels, channels)

    def forward(self, point):
        point["feat"] = self.proj(point["feat"])
        return point


class SerializedPooling(FakePointModule):
    """模拟上游 `SerializedPooling`（首个池化，32→64；按 stride 丢一半点）。"""

    def __init__(self, in_channels=32, out_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, point):
        point["feat"] = self.proj(point["feat"])[::2]
        return point


class FakeSequential(FakePointModule):
    """模拟上游 `PointSequential`：按注册顺序把 point 传下去。"""

    def __init__(self, *modules):
        super().__init__()
        for position, module in enumerate(modules):
            self.add_module(str(position), module)

    def forward(self, point):
        for module in self.children():
            point = module(point)
        return point


def fake_model(pooling_in=32):
    enc = FakeSequential(
        FakeSequential(FakeBlock(32), FakeBlock(32)),
        FakeSequential(SerializedPooling(pooling_in, 64), FakeBlock(64)),
    )

    class FakeBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = FakeBackbone()

        def forward(self, point):
            return self.backbone.enc(point)

    return FakeModel()


def fake_api(point_module=True):
    namespace = SimpleNamespace(SerializedPooling=SerializedPooling)
    if point_module:
        namespace.PointModule = FakePointModule
    return namespace


def fake_point(sample=64, channels=32, neighbors=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    feat = torch.randn(sample, channels, generator=generator)
    index = torch.full((sample, neighbors), -1, dtype=torch.long)
    for row in range(sample):
        pool = [value for value in range(sample) if value != row]
        chosen = torch.randperm(len(pool), generator=generator)[:min(neighbors, len(pool))]
        index[row] = torch.tensor([pool[value] for value in chosen.tolist()], dtype=torch.long)
    return {"feat": feat, "scan_neighbor": index}


def main():
    print(f"扫描近邻冒烟（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    torch.manual_seed(0)
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 冒烟不应导入上游 pointcept")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    rules = scan.neighbor_rules(config)

    # 1) 协议与四格登记
    values = pathmod.verify_protocol(config)
    ok("协议常量与 configs/scan_50ep.json 一致",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"lr={values['max_lr']}/{values['block_lr']} wd={values['weight_decay']} "
       f"frames={values['validation_frames']}")
    table = {"e0": ("euclid", "residual"), "e1": ("euclid", "split"),
             "s0": ("direction", "residual"), "s1": ("direction", "split")}
    actual = {method: (scan.method_spec(config, method)["adjacency"],
                       scan.method_spec(config, method)["merge"])
              for method in scan.METHODS}
    if actual != table:
        raise SystemExit(f"[自检失败] 四格登记与方案不一致：{actual}")
    broken = json.loads(json.dumps(config))
    broken["mechanism"]["methods"]["e1"]["merge"] = "residual"
    expect_system_exit("四格登记被改坏", lambda: scan.method_spec(broken, "e1"))
    ok("四格登记（邻接×合并）与方案表格一致", f"{actual}；改坏后拒绝运行")

    # 2) 邻接与暴力参考逐位一致（两种排序）
    cloud = random_cloud()
    point_id = np.arange(len(cloud))
    for mode in ("euclid", "direction"):
        built = scan.build_scan_neighbors(cloud, point_id, mode=mode, **rules)
        wanted = reference_neighbors(cloud, point_id, mode=mode, **rules)
        if not np.array_equal(built, wanted):
            rows = np.flatnonzero((built != wanted).any(1))[:5]
            raise SystemExit(f"[自检失败] {mode} 邻接与暴力参考不一致，行 {rows.tolist()}")
    ok("邻接实现与逐点暴力参考逐位一致", f"{len(cloud)} 点；euclid 与 direction 两种排序")

    # 3) 规则逐条：自身/距离/量程差/8 点上限/角距排序/原点
    xyz = np.array([[5.0, 0.0, 0.0], [5.3, 0.0, 0.0], [5.9, 0.0, 0.0], [6.2, 0.0, 0.0]])
    ids = np.arange(len(xyz))
    neighbor = scan.build_scan_neighbors(xyz, ids, mode="euclid", **rules)
    if any(int(neighbor[row, 0]) == row for row in range(len(xyz)) if neighbor[row, 0] >= 0):
        raise SystemExit("[自检失败] 邻接出现了自身")
    if 1 not in neighbor[0]:
        raise SystemExit(f"[自检失败] 0.3 m、量程差 0.3 的邻居应被保留：{neighbor[0]}")
    if 2 in neighbor[0]:
        raise SystemExit(f"[自检失败] 0.9 m、量程差 0.9 > 0.4 的邻居应被量程差剔除：{neighbor[0]}")
    neighbor = scan.build_scan_neighbors(xyz, ids, mode="euclid", radius_m=1.0,
                                         max_neighbors=8, range_base_m=10.0, range_slope=0.0)
    if 3 in neighbor[0]:
        raise SystemExit(f"[自检失败] 1.2 m 的邻居应被距离上限剔除：{neighbor[0]}")

    ring = np.array([[5.0, 0.1 * np.cos(2 * np.pi * i / 12), 0.1 * np.sin(2 * np.pi * i / 12)]
                     for i in range(1, 13)])
    capped = scan.build_scan_neighbors(np.concatenate(([[5.0, 0.0, 0.0]], ring)), None,
                                       mode="euclid", **rules)
    if int((capped[0] >= 0).sum()) != 8:
        raise SystemExit(f"[自检失败] 8 点上限未生效：{capped[0]}")
    if sorted(int(value) for value in capped[0]) != list(range(1, 9)):
        # 12 个候选到中心距离相同 ⇒ 按点号升序取前 8 个
        raise SystemExit(f"[自检失败] 等距候选的（距离，点号）排序不对：{capped[0]}")

    # 0.5 m 处的点更近但夹角更大；(10.3, 0.42) 更远 (0.516 m) 但夹角更小，量程差 0.304 仍在容差内
    angled = np.array([[10.0, 0.0, 0.0], [10.0, 0.5, 0.0], [10.3, 0.42, 0.0]])
    euclid = scan.build_scan_neighbors(angled, np.arange(3), mode="euclid", **rules)
    direction = scan.build_scan_neighbors(angled, np.arange(3), mode="direction", **rules)
    if int(euclid[0, 0]) != 1:
        raise SystemExit(f"[自检失败] 欧氏排序应选最近的 0.5 m 点：{euclid[0]}")
    if int(direction[0, 0]) != 2:
        raise SystemExit(f"[自检失败] 方向排序应选夹角更小的点：{direction[0]}")
    tied = np.array([[10.0, 0.0, 0.0], [10.0, 0.5, 0.0], [10.0, 0.5, 0.0]])
    tied_neighbor = scan.build_scan_neighbors(tied, np.array([0, 7, 5]), mode="euclid", **rules)
    if int(tied_neighbor[0, 0]) != 2:
        raise SystemExit(f"[自检失败] 角距/距离相同的候选应按点号升序：{tied_neighbor[0]}")

    origin = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    origin_neighbor = scan.build_scan_neighbors(origin, np.arange(2), mode="euclid", **rules)
    if (origin_neighbor[0] >= 0).any() or (origin_neighbor[:, 0] == 0).any():
        raise SystemExit(f"[自检失败] 传感器原点上的点不应参与邻接：{origin_neighbor}")
    ok("规则逐条", "排除自身；1 m 距离上限；量程差 0.30+0.02×中心量程；8 点上限；"
                "欧氏/方向/点号排序；原点不参与")

    # 4) 同帧限制：两帧各自建图 + collate 偏移后，邻居号不会跨到另一帧
    frame_a = np.array([[1.0, 0.0, 0.0], [1.05, 0.0, 0.0]])
    frame_b = np.array([[1.10, 0.0, 0.0], [1.15, 0.0, 0.0]])
    separate = [scan.build_scan_neighbors(frame, np.arange(len(frame)), mode="euclid", **rules)
                for frame in (frame_a, frame_b)]
    for position, block in enumerate(separate):
        if int(block.max()) >= len(frame_a):
            raise SystemExit(f"[自检失败] 帧 {position} 的邻居号越过本帧点数：{block.tolist()}")
    joint = scan.join_neighbors([torch.from_numpy(block) for block in separate], [2, 2])
    first_valid = joint[:2][joint[:2] >= 0]
    second_valid = joint[2:][joint[2:] >= 0]
    if (first_valid.numel() and int(first_valid.max()) >= 2) or (
            second_valid.numel() and int(second_valid.min()) < 2):
        raise SystemExit(f"[自检失败] 拼接后邻居号跨帧：{joint.tolist()}")
    if int(joint[0, 0]) != 1 or int(joint[2, 0]) != 3:
        raise SystemExit(f"[自检失败] 相邻两帧的局部邻居没有映射到各自帧内：{joint.tolist()}")
    ok("同帧限制", "两帧各自建图后邻居号只落在本帧；collate 偏移后仍不跨帧"
                "（训练期在 Mix3D 前按帧建图）")

    # 5) 零初始化 ⇒ 原特征；无邻居点非零初始化后也不变
    point = fake_point(sample=32, neighbors=8)
    for merge in ("residual", "split"):
        module = scan.ScanNeighborhood(32, merge=merge, max_neighbors=8)
        output = module(dict(point))["feat"]
        if not torch.equal(output, point["feat"]):
            raise SystemExit(f"[自检失败] 零初始化时 {merge} 输出应与输入完全相同")
    module = scan.ScanNeighborhood(32, merge="residual", max_neighbors=8)
    with torch.no_grad():
        module.out.weight.normal_()
    isolate = {"feat": point["feat"].clone(),
               "scan_neighbor": torch.full((32, 8), -1, dtype=torch.long)}
    if not torch.equal(module(dict(isolate))["feat"], isolate["feat"]):
        raise SystemExit("[自检失败] 无邻居的点应保留原特征（残差被屏蔽）")
    fallback = scan.ScanNeighborhood(32, merge="residual", max_neighbors=8)
    fallback._batch_neighbor = point["scan_neighbor"]
    if not torch.equal(fallback({"feat": point["feat"].clone()})["feat"], point["feat"]):
        raise SystemExit("[自检失败] Point 丢键时的兜底通路没有生效")
    expect_system_exit("缺邻居表且无兜底", lambda: scan.ScanNeighborhood(
        32, merge="residual", max_neighbors=8)({"feat": point["feat"].clone()}))
    ok("零初始化 = 原特征", "四格最后一层零初始化；无邻居点残差恰为 0")

    # 6) 组内共享投影 + 两支独立非线性；四格参数量相同；前向公式逐位一致
    modules = {method: scan.ScanNeighborhood(32, merge=scan.MERGE_OF[method], max_neighbors=8)
               for method in scan.METHODS}
    counts = {method: sum(parameter.numel() for parameter in module.parameters())
              for method, module in modules.items()}
    if len(set(counts.values())) != 1:
        raise SystemExit(f"[自检失败] 四格参数量不同：{counts}")
    module = modules["e0"]
    if sum(1 for item in module.modules() if isinstance(item, nn.Linear)) != 2:
        raise SystemExit("[自检失败] 共享投影后每格应只有 2 个线性层（投影 + 输出）")
    if not isinstance(module.proj, nn.Linear) or module.proj.in_features != 32:
        raise SystemExit("[自检失败] 组内共享投影不是 32→32 线性")
    if module.neighbor_act is module.center_act:
        raise SystemExit("[自检失败] 两支非线性是同一个实例（应各自独立）")
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_()
    feat = point["feat"].clone()
    neighbor = point["scan_neighbor"]
    valid = neighbor >= 0
    gathered = feat[neighbor.clamp_min(0)]
    counts_per_row = valid.sum(1, keepdim=True).to(feat.dtype)
    mean = (gathered * valid.to(feat.dtype).unsqueeze(-1)).sum(1) / counts_per_row.clamp_min(1.0)
    present = (counts_per_row > 0).to(feat.dtype)
    mean = feat * (1.0 - present) + mean * present
    weight, bias = module.proj.weight, module.proj.bias     # 同一实例同时作用于 u 与中心输入
    branch_u = torch.nn.functional.gelu(mean @ weight.T + bias)
    branch_c = torch.nn.functional.gelu(feat @ weight.T + bias)
    wanted = feat + torch.nn.functional.linear(torch.cat((branch_u, branch_c), dim=-1),
                                               module.out.weight, module.out.bias) * present
    if not torch.allclose(module(dict(point))["feat"], wanted, atol=1e-6):
        raise SystemExit("[自检失败] 常规残差前向与手写公式不一致")
    split = modules["e1"]
    with torch.no_grad():
        for parameter in split.parameters():
            parameter.normal_()
    wanted_split = feat + torch.nn.functional.linear(
        torch.cat((torch.nn.functional.gelu(mean @ split.proj.weight.T + split.proj.bias),
                   torch.nn.functional.gelu((feat - mean) @ split.proj.weight.T
                                            + split.proj.bias)), dim=-1),
        split.out.weight, split.out.bias) * present
    if not torch.allclose(split(dict(point))["feat"], wanted_split, atol=1e-6):
        raise SystemExit("[自检失败] 分路前向与手写公式不一致（应输入 h−u）")

    # 共享投影：只让邻居支参与输出 vs 只让中心支参与输出，梯度都应落在同一个参数对象上
    shared_parameters = [parameter for parameter in module.proj.parameters()]
    if len(shared_parameters) != 2:
        raise SystemExit("[自检失败] 共享投影应只有一个权重 + 一个偏置")
    with torch.no_grad():
        module.out.weight.zero_()
        module.out.bias.zero_()
        module.out.weight[:, :32] = torch.eye(32)            # 残差只来自邻居支
    module.zero_grad(set_to_none=True)
    module(dict(point))["feat"].sum().backward()
    neighbor_grad = module.proj.weight.grad.clone()
    with torch.no_grad():
        module.out.weight.zero_()
        module.out.weight[:, 32:] = torch.eye(32)            # 残差只来自中心支
    module.zero_grad(set_to_none=True)
    module(dict(point))["feat"].sum().backward()
    center_grad = module.proj.weight.grad.clone()
    if not float(neighbor_grad.abs().sum()) or not float(center_grad.abs().sum()):
        raise SystemExit("[自检失败] 共享投影没有同时接收两支梯度（共享关系失效）")
    ok("四格容量/共享投影/独立非线性/公式", f"参数量各 {counts['e0']}；同一格内 u 与 h(−u) 共用"
                                   "同一个 Linear 实例（两支梯度都落在它上面）；两支 GELU 是不同实例；"
                                   "常规用 h、分路用 h−u，逐位一致")

    # 7) 局部号 → 批内全局号（collate 加偏移）
    first = scan.build_scan_neighbors(frame_a, np.arange(2), mode="euclid", **rules)
    second = scan.build_scan_neighbors(frame_b, np.arange(2), mode="euclid", **rules)
    joined = scan.join_neighbors([torch.from_numpy(first), torch.from_numpy(second)], [2, 2])
    if joined.shape != (4, 8):
        raise SystemExit(f"[自检失败] 拼接后形状异常：{tuple(joined.shape)}")
    if joined[0, 0].item() != 1 or joined[2, 0].item() != 3:
        raise SystemExit(f"[自检失败] 批内全局偏移不对：{joined.tolist()}")
    expect_system_exit("邻居号越界", lambda: scan.join_neighbors(
        [torch.tensor([[5], [-1]])], [2]))

    def fake_collate(batch, mix_prob=0):
        return {"coord": torch.cat([item["coord"] for item in batch]),
                "offset": torch.tensor([sum(len(item["coord"]) for item in batch)])}

    items = [{"coord": torch.zeros(2, 3), "_ptv3_sample": (0, position),
              scan.NEIGHBOR_KEY: torch.from_numpy(block)}
             for position, block in enumerate(separate)]
    packed = scan.ScanCollator(fake_collate, 0.0, 0)(items).tensors()
    if packed[scan.NEIGHBOR_KEY].shape != (4, 8) or int(packed[scan.NEIGHBOR_KEY][2, 0]) != 3:
        raise SystemExit(f"[自检失败] ScanCollator 没有把邻居表加偏移后塞回批："
                         f"{packed[scan.NEIGHBOR_KEY].tolist()}")
    ok("局部邻居号 → 批内全局号", "第二帧 +2；越界邻居号报错；"
                            "ScanCollator 在上游 collate 后把全局邻居表塞回 payload")

    # 8) 邻接统计（跨类边、孤点率）
    pair_neighbor = np.array([[1, -1], [0, -1]], dtype=np.int32)
    stats = scan.neighbor_statistics(pair_neighbor, label=np.array([0, 1]))
    if (stats["edges"] != 2 or stats["labelled_edges"] != 2
            or stats["cross_class_edges"] != 2 or stats["isolated_point_pct"] != 0.0):
        raise SystemExit(f"[自检失败] 邻接统计不对：{stats}")
    isolated = scan.neighbor_statistics(np.array([[-1, -1]]), label=np.array([0]))
    if isolated["isolated_point_pct"] != 100.0 or isolated["cross_class_edge_pct"] is not None:
        raise SystemExit(f"[自检失败] 孤点统计不对：{isolated}")
    ok("邻接统计", "2 点互邻 ⇒ 跨类边 100%；无邻居 ⇒ 孤点率 100%")

    # 9) 安装到首个池化前（替身结构）
    api = fake_api()
    model = fake_model()
    baseline = fake_model()
    baseline.load_state_dict(model.state_dict())
    info = scan.install_scan(model, api, config, "s1")
    if info["insertion"]["module_path"] != "backbone.enc.1.0":
        raise SystemExit(f"[自检失败] 首个池化定位不对：{info['insertion']}")
    if info["insertion"]["in_channels"] != 32 or info["insertion"]["out_channels"] != 64:
        raise SystemExit(f"[自检失败] 池化通道登记不对：{info['insertion']}")
    if int(info["capacity"]["params"]) != counts["e0"]:
        raise SystemExit(f"[自检失败] 安装信息里的参数量 {info['capacity']['params']} "
                         f"与实测 {counts['e0']} 不一致")
    wrapper = model.backbone.enc.get_submodule("1").get_submodule("0")
    if not isinstance(wrapper, FakePointModule):
        raise SystemExit("[自检失败] 包装层不是上游 PointModule 子类")
    if not isinstance(wrapper.original_pooling, SerializedPooling):
        raise SystemExit("[自检失败] 原池化没有被保留")
    if wrapper.scan_neighborhood.merge != "split" or wrapper.scan_neighborhood.max_neighbors != 8:
        raise SystemExit("[自检失败] 安装的模块与 s1 不符")
    sample = fake_point(sample=16, neighbors=8)
    before = baseline(dict(sample))["feat"]
    after = model(dict(sample))["feat"]
    if not torch.equal(before, after):
        raise SystemExit("[自检失败] 零初始化安装后模型输出应与未安装完全相同")
    if wrapper.scan_neighborhood._batch_neighbor is None:
        raise SystemExit("[自检失败] 前向 pre-hook 没有记下批内邻居表（兜底通路未接上）")
    with torch.no_grad():
        wrapper.scan_neighborhood.out.weight.normal_()
    changed = model(dict(sample))["feat"]
    if torch.equal(changed, before):
        raise SystemExit("[自检失败] 非零初始化后输出应发生变化")
    expect_system_exit("重复安装", lambda: scan.install_scan(model, api, config, "e0"))
    no_enc = nn.Module()
    expect_system_exit("缺 backbone.enc", lambda: scan.install_scan(no_enc, api, config, "e0"))
    expect_system_exit("首个池化通道不符", lambda: scan.install_scan(
        fake_model(pooling_in=64), api, config, "e0"))
    expect_system_exit("缺 PointModule", lambda: scan.install_scan(
        fake_model(), fake_api(point_module=False), config, "e0"))
    ok("install_scan", f"包住 {info['insertion']['module_path']}；零初始化=未安装；"
                       "重复安装/缺 enc/通道不符/缺 PointModule 均报错")

    # 10) 数据侧接线：只扩 keys；ScanDataset 返回邻居表并弹出原始字段
    split = {"transform": [{"type": "RandomRotate"},
                           {"type": "GridSample", "keys": ("coord", "segment")},
                           {"type": "Collect", "keys": ("coord", "segment")}]}
    hits = scan.register_scan_keys(split)
    grid = split["transform"][1]["keys"]
    collect = split["transform"][2]["keys"]
    if (hits != {"GridSample": 1, "Voxelize": 0, "Collect": 1}
            or scan.RAW_XYZ_KEY not in grid or scan.RAW_XYZ_KEY not in collect):
        raise SystemExit(f"[自检失败] train keys 登记不对：{hits} {grid} {collect}")
    test_split = {"transform": [{"type": "CenterShift"}, {"type": "GridSample", "keys": ("coord",)}],
                  "test_mode": True,
                  "test_cfg": {"voxelize": {"type": "GridSample", "keys": ("coord",)},
                               "post_transform": [{"type": "ToTensor"}]}}
    test_hits = scan.register_scan_keys(test_split)
    if test_hits != {"GridSample": 2, "Voxelize": 0, "Collect": 0}:
        raise SystemExit(f"[自检失败] test keys 登记不对：{test_hits}")
    expect_system_exit("无 GridSample 的 split", lambda: scan.register_scan_keys(
        {"transform": [{"type": "RandomRotate"}]}))

    class FakeDataset:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            xyz = np.array([[5.0, 0.0, 0.0], [5.3, 0.0, 0.0]], dtype=np.float32)
            return {"coord": xyz, scan.RAW_XYZ_KEY: xyz, scan.RAW_INDEX_KEY: np.arange(2),
                    "segment": np.zeros(2, dtype=np.int64)}

    wrapped = scan.ScanDataset(FakeDataset(), mode="euclid", rules=rules)
    sample = wrapped[0]
    if (scan.RAW_XYZ_KEY in sample or scan.RAW_INDEX_KEY in sample
            or sample[scan.NEIGHBOR_KEY].shape != (2, 8)):
        raise SystemExit(f"[自检失败] ScanDataset 输出不对：{sorted(sample)}")
    if int(sample[scan.NEIGHBOR_KEY][0, 0]) != 1 or int(sample[scan.NEIGHBOR_KEY][0, 1]) != -1:
        raise SystemExit(f"[自检失败] ScanDataset 邻居表不对：{sample[scan.NEIGHBOR_KEY]}")
    ok("数据侧接线", "register_scan_keys 只扩 GridSample/Collect keys（train 1/1、test 2/0）；"
                    "ScanDataset 输出邻居表并弹出原始字段")

    # 11) 评测侧帧级回填与片段限制
    frame = {
        "segment": np.zeros(4, dtype=np.int64),
        "fragment_list": [
            {"index": np.array([0, 2]),
             scan.RAW_XYZ_KEY: np.array([[5.0, 0.0, 0.0], [5.3, 0.0, 0.0]], dtype=np.float32),
             scan.RAW_INDEX_KEY: np.array([10, 11])},
            {"index": np.array([1, 3]),
             scan.RAW_XYZ_KEY: np.array([[5.15, 0.0, 0.0], [5.45, 0.0, 0.0]], dtype=np.float32),
             scan.RAW_INDEX_KEY: np.array([12, 13])},
        ],
    }
    rep_xyz, rep_id, covered = evaluation.frame_representatives(
        frame["fragment_list"], len(frame["segment"]))
    if not covered.all() or rep_id.tolist() != [10, 12, 11, 13]:
        raise SystemExit(f"[自检失败] 帧级回填不对：{rep_id.tolist()}")
    frame_neighbor = scan.build_scan_neighbors(rep_xyz, rep_id, mode="euclid", **rules)
    local = evaluation.fragment_neighbors(frame_neighbor, frame["fragment_list"][0]["index"], 4)
    if local.shape != (2, 8) or (local >= 2).any():
        raise SystemExit(f"[自检失败] 片段限制后的邻居号越界：{local.tolist()}")
    if 1 not in local[0] or 0 not in local[1]:
        raise SystemExit(f"[自检失败] 片段内相邻的 0/2 号代表点应互邻：{local.tolist()}")
    incomplete = [{"index": np.array([0]),
                   scan.RAW_XYZ_KEY: np.array([[5.0, 0.0, 0.0]], dtype=np.float32),
                   scan.RAW_INDEX_KEY: np.array([10])}]
    expect_system_exit("代表点未被覆盖", lambda: evaluation.frame_representatives(incomplete, 4))
    ok("评测帧级回填/片段限制", "4 个代表点由两个片段回填；跨片段邻居被置 -1；缺口报错")

    # 12) treatment 名
    names = {method: scan.treatment_for(method) for method in scan.METHODS}
    if names["e0"] != "scan_neighborhood_e0" or len(set(names.values())) != 4:
        raise SystemExit(f"[自检失败] treatment 命名不对：{names}")
    ok("treatment 命名", f"{names['e0']} … {names['s1']}（评测按它核对权重来源）")

    # 13) 端到端（合成）：ScanDataset → ScanCollator → 已安装模型，核对批内全局邻居号的语义
    class FakeScanDataset:
        def __init__(self, frames):
            self.frames = frames

        def __len__(self):
            return len(self.frames)

        def __getitem__(self, index):
            xyz, point_id = self.frames[index]
            return {"coord": torch.from_numpy(xyz),
                    "segment": torch.zeros(len(xyz), dtype=torch.long),
                    scan.RAW_XYZ_KEY: torch.from_numpy(xyz),
                    scan.RAW_INDEX_KEY: torch.from_numpy(point_id)}

    frame_inputs = [(np.array([[5.0, 0, 0], [5.3, 0, 0]], np.float32), np.array([0, 1])),
                    (np.array([[6.0, 0, 0], [6.4, 0, 0]], np.float32), np.array([0, 1]))]
    wrapped = scan.ScanDataset(FakeScanDataset(frame_inputs), mode="direction", rules=rules)
    items = [dict(wrapped[0], _ptv3_sample=(0, 0)), dict(wrapped[1], _ptv3_sample=(0, 1))]
    packed = scan.ScanCollator(fake_collate, 0.0, 0)(items).tensors()
    packed["feat"] = torch.randn(4, 32)
    if packed[scan.NEIGHBOR_KEY][0, 0].item() != 1 or packed[scan.NEIGHBOR_KEY][2, 0].item() != 3:
        raise SystemExit(f"[自检失败] 端到端邻居号没有加批内偏移："
                         f"{packed[scan.NEIGHBOR_KEY].tolist()}")
    installed = fake_model()
    reference = fake_model()
    reference.load_state_dict(installed.state_dict())
    info_end = scan.install_scan(installed, fake_api(), config, "e0")
    if not torch.equal(installed(dict(packed))["feat"], reference(dict(packed))["feat"]):
        raise SystemExit("[自检失败] 端到端零初始化应与未安装模型完全相同")
    wrapper_end = installed.backbone.enc.get_submodule("1").get_submodule("0")
    neighborhood = wrapper_end.scan_neighborhood
    with torch.no_grad():
        neighborhood.out.weight.normal_()
        neighborhood.out.bias.zero_()
    feat = packed["feat"]
    neighbor = packed[scan.NEIGHBOR_KEY]
    with torch.no_grad():
        stage0 = installed.backbone.enc.get_submodule("0")
        h = feat
        for block in stage0.children():
            h = block({"feat": h})["feat"]
        valid = neighbor >= 0
        gathered = h[neighbor.clamp_min(0)]
        mean = (gathered * valid.to(h.dtype).unsqueeze(-1)).sum(1) / valid.sum(
            1, keepdim=True).clamp_min(1).to(h.dtype)
        u = h * (1.0 - valid.any(1, keepdim=True).to(h.dtype)) + mean * valid.any(
            1, keepdim=True).to(h.dtype)
        weight, bias = neighborhood.proj.weight, neighborhood.proj.bias
        delta = torch.nn.functional.linear(torch.cat((
            torch.nn.functional.gelu(u @ weight.T + bias),
            torch.nn.functional.gelu(h @ weight.T + bias)), dim=-1),
                                           neighborhood.out.weight, neighborhood.out.bias)
        post = installed.backbone.enc.get_submodule("1").get_submodule("1")
        pooled_baseline = post({"feat": wrapper_end.original_pooling.proj(h)[::2]})["feat"]
        pooled_expected = post({"feat": wrapper_end.original_pooling.proj(h + delta)[::2]})["feat"]
    got = installed(dict(packed))["feat"]
    if not torch.allclose(got, pooled_expected, atol=1e-6):
        raise SystemExit(f"[自检失败] 端到端前向与期望不一致；差 "
                         f"{(got - pooled_expected).abs().max().item():.2e}")
    if torch.allclose(got, pooled_baseline, atol=1e-6):
        raise SystemExit("[自检失败] 端到端非零初始化后输出没有变化")
    ok("端到端接线", "两帧样本 → ScanDataset 建图 → collate 加偏移 → 安装后的池化前前向；"
                    f"邻居号 [0,0]={int(neighbor[0, 0])}、[2,0]={int(neighbor[2, 0])}，"
                    "输出与手写期望逐位一致")

    print(f"冒烟通过：{len(PASSED)} 项（纯 CPU 合成点，不读真实数据、不训练、不产生科研结论）")


if __name__ == "__main__":
    main()
