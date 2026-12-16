"""U 组父-子解码的纯 CPU 结构自检（合成层级点云，不需要数据/GPU）。

只验证**结构与契约**，不代替真实训练或评测：

1. `install_parent_child_decoder` 只替换 4 级解码中的后两级，返回替换计数；
2. 末层零初始化 ⇒ 替换后整个模型输出与原模型**逐位相同**（残差恰为 0）；
3. 随机化新层后残差确实改变输出（说明残差不被门控或 mask 吞掉）；
4. 只有一个子点的父格残差**恰为 0**，多个子点的父格残差非 0；
5. 门控逐通道 sigmoid，取值严格落在 (0, 1)；
6. 参数量与解析式 `head_parameter_count` 一致；
7. 缺 `pooling_parent` / `pooling_inverse` 时报错并说明缺哪个字段（不猜字段）；
8. Mix3D：两帧共用同一父格编号时，按原帧再分组（组内均值/质心不跨帧）；
9. 每层记录（父格/子点/单子点比例/残差范数/门控均值）在区间内；
10. 协议 JSON 的 `u_method` 决定安装参数，带图像注入分支的上游变体被显式拒绝。

用法：

    python experiments/point/parent_child_decoder/smoke.py
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_ptv3_base"))
sys.path.insert(0, str(HERE))

import torch
from torch import nn

import model as modelmod


# ------------------------------------------------------------------ 上游契约替身
class Point(dict):
    """模拟上游 Point：同时支持 point.feat 与 point["feat"]。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class SerializedPooling(nn.Module):
    """按（帧, 体素格）最大池化，保存 pooling_parent / pooling_inverse（上游契约同形）。"""

    def __init__(self, channels, grid):
        super().__init__()
        self.grid = float(grid)
        self.reduce = "max"
        self.linear = nn.Linear(channels, channels)

    def forward(self, point):
        coord, feat = point["coord"], point["feat"]
        frames = modelmod.frame_index(point["offset"], len(coord))
        cell = torch.floor(coord / self.grid).long()
        codes, inverse = torch.unique(torch.cat((frames[:, None], cell), dim=1), dim=0,
                                      return_inverse=True)
        inverse = inverse.reshape(-1)
        size = len(codes)
        counts = torch.bincount(inverse, minlength=size).to(feat.dtype)
        pooled = feat.new_full((size, feat.shape[1]), -torch.inf)
        pooled.scatter_reduce_(0, inverse[:, None].expand_as(feat), self.linear(feat), reduce="amax")
        coarse_coord = coord.new_zeros(size, 3).index_add_(0, inverse, coord)
        coarse_coord = coarse_coord / counts[:, None]
        per_frame = torch.bincount(codes[:, 0], minlength=len(point["offset"]))
        return Point(coord=coarse_coord, feat=pooled, offset=torch.cumsum(per_frame, 0),
                     pooling_parent=point, pooling_inverse=inverse)


class SerializedUnpooling(nn.Module):
    """反池化契约同形：proj + proj_skip + 按 inverse 广播相加，返回细层点。"""

    def __init__(self, child_channels, out_channels):
        super().__init__()
        self.proj = nn.Linear(out_channels, out_channels)
        self.proj_skip = nn.Linear(child_channels, out_channels)
        self.traceable = False

    def forward(self, point):
        child = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse").long()
        # 与上游 `parent.replace(feat=...)` 同形：返回细层点本身，保留它自己的 pooling_parent
        # 与 pooling_inverse，下一级反池化才拿得到更细一层的父子索引。
        child["feat"] = self.proj_skip(child["feat"]) + self.proj(point["feat"])[inverse]
        return child


class FakeBackbone(nn.Module):
    def __init__(self, channels=8, grid=0.05):
        super().__init__()
        grids = [grid * 2 ** level for level in range(4)]
        self.enc = nn.ModuleList([SerializedPooling(channels, value) for value in grids])
        self.dec = nn.ModuleList([SerializedUnpooling(channels, channels) for _ in range(4)])


class FakeModel(nn.Module):
    def __init__(self, channels=8, classes=16, grid=0.05):
        super().__init__()
        self.backbone = FakeBackbone(channels, grid)
        self.seg_head = nn.Linear(channels, classes)

    def forward(self, data):
        point = Point(coord=data["coord"], feat=data["feat"], offset=data["offset"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        return {"seg_logits": self.seg_head(point["feat"])}


def synthetic_batch(points=48, channels=8, frames=2, extent=0.6):
    """两个原帧（Mix3D 形态）：offset 为累积边界，坐标落在 0–extent（米）内。"""
    generator = torch.Generator().manual_seed(7)
    coord = torch.rand(points, 3, generator=generator) * float(extent)
    feat = torch.randn(points, channels, generator=generator)
    sizes = [points // frames] * frames
    sizes[0] += points - sum(sizes)
    return {"coord": coord, "feat": feat, "offset": torch.tensor(sizes).cumsum(0),
            "segment": torch.randint(0, 16, (points,), generator=generator)}


def build_pair():
    """同一随机权重下的 (原模型, 未安装的副本)。"""
    torch.manual_seed(11)
    model = FakeModel()
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    clone = FakeModel()
    clone.load_state_dict(model.state_dict())
    return model, clone


def head_arguments():
    """一个 3 子点父格 + 一个单子点父格的合成层级数据。"""
    child_feat = torch.tensor([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0], [7.0, 6.0]])
    child_coord = torch.tensor([[0.01, 0.0, 0.0], [0.03, 0.0, 0.0],
                                [0.09, 0.0, 0.0], [0.25, 0.1, 0.0]])
    return child_feat, child_coord, torch.tensor([4]), torch.tensor([0, 0, 0, 1]), torch.zeros(4, 4)


def head_parameters_from_report(report):
    return sum(entry["head_parameters"] for entry in report["replaced"])


def main():
    torch.manual_seed(0)
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    batch = synthetic_batch()

    # 1. 安装：只替换后两级
    original, model = build_pair()
    api = modelmod.model_api(model)
    report = modelmod.install_parent_child_decoder(model, api)
    if report["count"] != 2 or report["unpools"] != 4:
        raise SystemExit(f"[smoke 失败] 替换计数不符：{report}")
    installed = [index for index in range(4)
                 if getattr(model.backbone.dec[index], "lab_child_unpool", None) is not None]
    if installed != [2, 3]:
        raise SystemExit(f"[smoke 失败] 应只替换后两级，实际 {installed}")
    grids = {entry["index"]: entry["child_grid"] for entry in report["replaced"]}
    if grids != {2: 0.10, 3: 0.05}:
        raise SystemExit(f"[smoke 失败] 两级细网格大小不符：{grids}")
    ok("安装只替换 20→10、10→5 两级",
       f"unpools={report['unpools']} 替换={report['count']} 细网格={grids} "
       f"新参数={report['new_parameters']}")

    # 2. 末层零初始化 ⇒ 与原模型逐位相同
    before = original(batch)["seg_logits"]
    after = model(batch)["seg_logits"]
    if not torch.equal(before, after):
        raise SystemExit(f"[smoke 失败] 零初始化后输出不再等同原模型："
                         f"max|Δ|={float((before - after).abs().max())}")
    ok("末层零初始化 ⇒ 替换后输出与原上采样路径逐位相同", "残差恰为 0（torch.equal 通过）")

    # 3. 随机化新层后残差确实改变输出
    for module in modelmod.decoder_modules(model):
        for parameter in module.head.parameters():
            nn.init.normal_(parameter, std=0.1)
    delta = float((model(batch)["seg_logits"] - before).abs().max())
    if not delta > 0:
        raise SystemExit("[smoke 失败] 随机化父-子解码层后输出没有变化（残差被吞掉）")
    ok("随机化新层后残差改变输出", f"max|Δlogits|={delta:.5f}")

    # 4/5. 单子点父格残差为 0；多子点父格非 0；门控范围（独立小 head，2 通道便于手算）
    torch.manual_seed(3)
    head = modelmod.ChildDetailHead(child_channels=2, out_channels=4, grid_size=0.05)
    for parameter in head.parameters():
        nn.init.normal_(parameter, std=0.1)
    child_feat, child_coord, child_offset, inverse, parent_feat = head_arguments()
    residual, gate = head(child_feat, child_coord, child_offset, inverse, parent_feat,
                          return_gate=True)
    if not torch.equal(residual[3], torch.zeros_like(residual[3])):
        raise SystemExit(f"[smoke 失败] 单子点父格残差不为 0：{residual[3].tolist()}")
    if not float(residual[:3].abs().max()) > 0:
        raise SystemExit("[smoke 失败] 多子点父格残差为 0（掩码把整层清零了）")
    if not (float(gate.min()) > 0.0 and float(gate.max()) < 1.0):
        raise SystemExit(f"[smoke 失败] 门控不在 (0,1)：min={float(gate.min())} "
                         f"max={float(gate.max())}")
    ok("单子点父格残差置零 + 多子点父格残差非 0",
       f"单点子点行 |r|={float(residual[3].norm()):.6f}")
    ok("门控逐通道 sigmoid 范围", f"gate∈[{float(gate.min()):.4f},{float(gate.max()):.4f}]")

    # 6. 参数量（解析式 / 实际 / install 报告三者一致）
    analytic = sum(modelmod.head_parameter_count(entry["child_channels"],
                                                 entry["out_channels"], hidden=32)
                   for entry in report["replaced"])
    actual = sum(parameter.numel()
                 for module in modelmod.decoder_modules(model)
                 for parameter in module.head.parameters())
    if not (analytic == actual == head_parameters_from_report(report)):
        raise SystemExit(f"[smoke 失败] 参数量不一致：解析 {analytic} 实际 {actual} "
                         f"报告 {head_parameters_from_report(report)}")
    probe = modelmod.head_parameter_count(head.child_channels, head.out_channels, hidden=32)
    if probe != sum(parameter.numel() for parameter in head.parameters()):
        raise SystemExit("[smoke 失败] 解析式与独立 head 的实际参数量不一致")
    ok("参数量与解析式一致", f"两级合计 {actual} 个（每层 child→out 各一处，hidden=32）")

    # 7. 缺字段时明确报错
    layer = model.backbone.dec[2]
    for missing in ("pooling_parent", "pooling_inverse"):
        payload = Point(feat=torch.zeros(4, 8))
        if missing == "pooling_inverse":
            payload["pooling_parent"] = Point(feat=torch.zeros(4, 8), coord=torch.zeros(4, 3),
                                              offset=torch.tensor([4]))
        try:
            layer(payload)
        except RuntimeError as error:
            if missing not in str(error):
                raise SystemExit(f"[smoke 失败] 报错未指明缺失字段 {missing}：{error}")
        else:
            raise SystemExit(f"[smoke 失败] 缺 {missing} 时没有报错")
    ok("缺父子字段时明确报错", "错误信息点名 pooling_parent / pooling_inverse，不做字段猜测")

    # 8. Mix3D：两帧共用同一父格编号时按原帧再分组
    child_feat = torch.tensor([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0], [5.0, 5.0]])
    child_coord = torch.tensor([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0],
                                [0.51, 0.0, 0.0], [0.52, 0.0, 0.0]])
    features, support, counts = modelmod.geometry_inputs(
        child_feat, child_coord, torch.tensor([2, 4]), torch.zeros(4, dtype=torch.long), 0.05)
    expected_log = float(torch.log(torch.tensor(2.0)))
    if len(counts) != 2 or int(counts.sum()) != 4:
        raise SystemExit(f"[smoke 失败] 跨帧分组错误：counts={counts.tolist()}")
    # 两帧内部特征完全相同、坐标相差 0.5 m：按帧分组时残差都是帧内小量（<=0.25），
    # 一旦跨帧混算就会变成 ~5（质心偏移）与 ~0.25（量程差）量级。
    for name, block, tol in (("组内均值", features[:, :2], 1e-6),
                             ("质心偏移", features[:, 2:5], 0.25),
                             ("量程差", features[:, 5], 0.02),
                             ("log(支持数)", features[:, 6] - expected_log, 1e-5)):
        if float(block.abs().max()) > tol:
            raise SystemExit(f"[smoke 失败] {name} 跨帧混算：{block}")
    ok("Mix3D 后按原帧再分组",
       "父格编号相同但分属两帧时不互当父子（组内均值恰为 0，几何量保持帧内小量）")

    # 9. 每层记录区间
    modelmod.collect_decoder_stats(model, reset=True)
    model(batch)
    stats = modelmod.collect_decoder_stats(model, reset=True)
    for entry in stats["levels"]:
        if entry["parents_mean"] <= 0 or entry["children_mean"] <= 0:
            raise SystemExit(f"[smoke 失败] 统计为空：{entry}")
        if not 0.0 <= entry["single_child_parent_ratio"] <= 1.0:
            raise SystemExit(f"[smoke 失败] 单子点父格比例越界：{entry}")
        if entry["residual_norm_mean"] is None or entry["residual_norm_mean"] < 0:
            raise SystemExit(f"[smoke 失败] 残差范数异常：{entry}")
        if not 0.0 < entry["gate_mean"] < 1.0:
            raise SystemExit(f"[smoke 失败] 门控均值异常：{entry}")
    ok("每层记录可用", "; ".join(
        f"{entry['name']} 父格/批={entry['parents_mean']:.1f} "
        f"单子点={entry['single_child_parent_ratio']:.2f} "
        f"门控={entry['gate_mean']:.3f}" for entry in stats["levels"]))

    # 10. 协议 JSON 决定安装参数；带图像注入分支的上游变体显式拒绝
    config = json.loads((HERE / "configs" / "decoder_50ep.json").read_text(encoding="utf-8"))
    settings = modelmod.settings_from_protocol(config)
    if settings != {"base_grid": 0.05, "hidden": 32, "levels": (2, 3)}:
        raise SystemExit(f"[smoke 失败] u_method 解析不符：{settings}")
    if config.get("treatment") != modelmod.TREATMENT:
        raise SystemExit("[smoke 失败] 协议 JSON 的 treatment 与 model.TREATMENT 不一致")
    mixed = FakeModel()
    mixed.backbone.dec[2].proj_image_feat = nn.Linear(8, 8)      # 带图像分支的变体
    try:
        modelmod.install_parent_child_decoder(mixed, modelmod.model_api(mixed))
    except SystemExit as error:
        if "proj_image_feat" not in str(error):
            raise SystemExit(f"[smoke 失败] 图像变体报错信息不明确：{error}")
    else:
        raise SystemExit("[smoke 失败] 带图像注入分支时应显式拒绝（本组只做纯点）")
    ok("协议 JSON 驱动安装参数 + 拒绝图像变体",
       f"base_grid={settings['base_grid']} hidden={settings['hidden']} levels={settings['levels']}")

    # 11. 反向：零初始化时 detail 末层有非零梯度；随机化后门控也拿到非零梯度
    torch.manual_seed(21)
    fresh = FakeModel()
    modelmod.install_parent_child_decoder(fresh, modelmod.model_api(fresh))
    # 密集合成批：父格里确有多个子点，否则残差被“单子点置零”整层屏蔽，梯度自然为 0
    dense = synthetic_batch(points=256, extent=0.12)
    loss = nn.functional.cross_entropy(fresh(dense)["seg_logits"], dense["segment"])
    loss.backward()
    heads = [module.head for module in modelmod.decoder_modules(fresh)]
    for head in heads:
        detail = [parameter.grad for parameter in head.detail.parameters()]
        if any(grad is None or not bool(torch.isfinite(grad).all()) for grad in detail):
            raise SystemExit("[smoke 失败] detail 梯度缺失或非有限")
    if not any(float(grad.abs().sum()) > 0 for grad in detail):
        raise SystemExit("[smoke 失败] 零初始化下 detail 末层梯度全为 0，训练不会启动")
    model.zero_grad(set_to_none=True)
    nn.functional.cross_entropy(model(dense)["seg_logits"], dense["segment"]).backward()
    gate_grad = sum(float(module.head.gate.weight.grad.abs().sum())
                    for module in modelmod.decoder_modules(model))
    trunk_grad = sum(float(module.head.trunk[0].weight.grad.abs().sum())
                     for module in modelmod.decoder_modules(model))
    if not (gate_grad > 0 and trunk_grad > 0):
        raise SystemExit(f"[smoke 失败] 随机化后门控/主干仍无梯度：gate={gate_grad} "
                         f"trunk={trunk_grad}")
    ok("反向梯度可用", f"零初始化下 detail 末层梯度非 0（trunk/门控等它起来后才动）；"
                       f"随机化后 gate={gate_grad:.4f} trunk={trunk_grad:.4f}")

    # 12. §3.3 评测诊断（只在评测器里用真值）：合成 4000 点核对守恒与 JSON 可写
    import numpy as np

    import evaluate as evaluation

    rng = np.random.default_rng(0)
    count = 4000
    label = rng.integers(0, 16, count).astype(np.int64)
    label[::17] = -1
    coord = rng.random((count, 3)) * 3.0
    predicted = label.copy()
    wrong = rng.random(count) < 0.3
    predicted[wrong] = rng.integers(0, 16, int(wrong.sum()))
    reference = label.copy()
    reference_wrong = rng.random(count) < 0.25
    reference[reference_wrong] = rng.integers(0, 16, int(reference_wrong.sum()))
    levels = {key: evaluation.new_u_level(*key) for key in evaluation.U_LEVELS}
    for key, level in levels.items():
        masks, counts = evaluation.u_masks(coord, label, *key)
        for field, value in counts.items():
            level["counts"][field] += int(value)
        level["frames"] += 1
        evaluation.accumulate_u(level, masks, predicted, label, reference)
    report = [evaluation.u_level_report(level, True) for level in levels.values()]
    json.dumps(report, ensure_ascii=False)                 # 必须可直接落盘
    for entry in report:
        if entry["single_child_parent_ratio"] is None or entry["parents"] <= 0:
            raise SystemExit(f"[smoke 失败] 父格统计为空：{entry['level']}")
        for name in evaluation.U_STRATA:
            value = entry["strata"][name]
            if value["scores"] is None:
                continue
            paired = value["paired"]
            if paired["reference_wrong"] != (value["support"] - paired["both_right"]
                                             - paired["worsened"]):
                raise SystemExit(f"[smoke 失败] 错转对/对转错不守恒：{entry['level']}/{name}")
            for focus in evaluation.FOCUS_CLASSES:
                if "iou_pct" not in value["focus_classes"][focus]:
                    raise SystemExit(f"[smoke 失败] 重点类缺 IoU：{focus}")
    empty, _ = evaluation.u_masks(np.zeros((0, 3)), np.zeros(0, dtype=np.int64), 0.05, 0.10)
    if empty:
        raise SystemExit("[smoke 失败] 空帧应返回空分层")
    ok("§3.3 评测诊断在合成数据上自洽",
       f"两级父格；分层 {len(evaluation.U_STRATA)} 个；错转对/对转错守恒；JSON 可写")

    print(f"自检通过：{len(passed)} 项（纯 CPU、合成层级点云；不代替真实训练/评测）")


if __name__ == "__main__":
    main()
