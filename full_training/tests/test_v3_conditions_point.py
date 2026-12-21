"""V3 点侧条件模块最小单元测试（纯 torch CPU，无数据/无服务器/无训练）。

运行（cwd=full_training）::

    python -B -m unittest discover -s tests -p test_v3_conditions_point.py -v

覆盖：默认全关、零增量等价（末层零初始化）、非空真实分支、真实换输入与梯度路径、
无真值推理、无支持连图零、新增参数可被 optimizer 枚举、未知深度保留单列、
F07a 均匀 k 与确定性、B3 温度权重与按块平均。
"""
import copy
import importlib.util
import math
import pathlib
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_MODULE_PATH = _ROOT / "experiments" / "v3" / "conditions" / "point_conditions.py"
_SPEC = importlib.util.spec_from_file_location("v3_point_conditions_under_test", _MODULE_PATH)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover
    raise RuntimeError(f"无法加载 {_MODULE_PATH}")
pc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pc
_SPEC.loader.exec_module(pc)


# ====================================================================== 配置与容器
class ConfigAndContainerTests(unittest.TestCase):
    def test_defaults_all_off_and_names(self):
        config = pc.PointConditionsConfig()
        self.assertEqual(config.enabled_names, [])
        for flag in pc.CONDITION_FLAGS:
            self.assertIs(getattr(config, flag), False)
        self.assertEqual(pc.CONDITION_FLAGS, ("f05a_z", "f05a_g", "p10c", "c0", "d2", "f07a", "b3"))

        mapped = pc.PointConditionsConfig.from_mapping({
            "F05a-Z": True, "f05a-g": True, "P10c": 1, "c0": True, "D2": True,
            "f07a": True, "B3": True, "unrelated_key": "ignored",
        })
        self.assertEqual(mapped.enabled_names, list(pc.CONDITION_FLAGS))
        # conditions 子字典优先；布尔 False 保持关闭
        nested = pc.PointConditionsConfig.from_mapping({"conditions": {"F05a-Z": True, "C0": False}, "p10c": True})
        self.assertTrue(nested.f05a_z)
        self.assertFalse(nested.p10c)
        self.assertFalse(nested.c0)

        names = pc.PointConditionsConfig.from_names(["F05a-Z", "F05a-G", "P10c", "C0", "D2", "F07a", "B3"])
        self.assertEqual(names.enabled_names, list(pc.CONDITION_FLAGS))
        with self.assertRaises(ValueError):
            pc.PointConditionsConfig.from_names(["F05a-Z", "not-a-condition"])
        with self.assertRaises(TypeError):
            pc.PointConditionsConfig(f05a_z=1)  # 只接受真正的 bool

    def test_default_container_has_no_parameters_and_identity(self):
        conds = pc.PointConditions()
        self.assertEqual(conds.enabled_names, [])
        self.assertEqual(list(conds.parameters()), [])
        self.assertEqual(conds.trainable_parameters(), [])
        self.assertEqual(list(conds.p10c_heads.keys()), [])
        self.assertIsNone(conds.c0_head)
        self.assertIsNone(conds.d2_gate)
        self.assertIsNone(conds.b3_head)

        feats = [torch.randn(2, 3, requires_grad=True) for _ in range(4)]
        cut = conds.cut_point_features(feats)
        self.assertEqual(len(cut), 4)
        for original, returned in zip(feats, cut):
            self.assertIs(returned, original)          # 关闭时原样返回（同一张量对象）

        legal = torch.tensor([[True, True], [True, False], [False, False]])
        depth = torch.tensor([[10.0, 10.0], [10.0, 0.0], [0.0, 0.0]])
        gap = torch.tensor([[0.1, 2.0], [0.1, 0.0], [0.0, 0.0]])
        supported = torch.tensor([[True, True], [True, False], [False, False]])
        decision = conds.depth_decision(legal, depth, gap, supported)
        self.assertFalse(decision.enabled)
        self.assertTrue(torch.equal(decision.write_views, legal))

        keep = conds.camera_keep(3, ["a", "b"], training=True)
        self.assertEqual(tuple(keep.shape), (2, 6))
        self.assertTrue(bool(keep.all()))

        with self.assertRaises(RuntimeError):
            conds.c0_recover(torch.randn(1, 4), torch.randn(1, 8), torch.randn(1, 3), torch.randn(1), torch.tensor([0]))

    def test_partial_container_registers_only_enabled_submodules(self):
        conds = pc.PointConditions({"p10c": True, "c0": False},
                                   parent_child={"only": dict(child_channels=4, out_channels=5, grid_width=0.1)})
        self.assertEqual(conds.enabled_names, ["p10c"])
        self.assertEqual(list(conds.p10c_heads.keys()), ["only"])
        self.assertIsNone(conds.c0_head)
        self.assertIsNone(conds.d2_gate)
        self.assertIsNone(conds.b3_head)
        names = [name for name, _ in conds.named_parameters()]
        self.assertTrue(names and all(name.startswith("p10c_heads.only.") for name in names))
        with self.assertRaises(ValueError):
            pc.PointConditions({"p10c": True})          # 缺规格
        with self.assertRaises(ValueError):
            pc.PointConditions({"c0": True})
        with self.assertRaises(ValueError):
            pc.PointConditions({"b3": True})
        # 只涉及无参数开关的容器不需要任何规格；默认仍不新增参数
        flags_only = pc.PointConditions({"f05a_z": True, "f05a_g": True, "f07a": True})
        self.assertEqual(list(flags_only.parameters()), [])
        self.assertTrue(flags_only.depth_filter.enabled)
        self.assertTrue(flags_only.camera_dropout.enabled)
        cut = flags_only.cut_point_features([torch.randn(2, 3, requires_grad=True)])
        self.assertFalse(cut[0].requires_grad)


# ====================================================================== F05a-Z
class DepthGapTests(unittest.TestCase):
    @staticmethod
    def _case():
        legal = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=torch.bool)
        depth = torch.tensor([[10.0, 20.0, 5.0], [10.0, 40.0, 0.0], [10.0, 0.0, 0.0],
                              [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        # 行 0: gap .30<=.40 保留, .55>.50 拒绝, .39>.35 拒绝
        # 行 1: gap .45>.40 拒绝, gap == tau(40)=.70 边界保留
        # 行 2: gap .50>.40 拒绝（全拒）
        # 行 3: v0 .10<=.40 保留; v1 无深度支持, gap=.80 也必须保留并单列 unknown
        # 行 4: 只有 unknown 视角（gap=NaN 不应导致拒绝/非有限）
        gap = torch.tensor([[0.30, 0.55, 0.39], [0.45, 0.70, 0.0], [0.50, 0.0, 0.0],
                            [0.10, 0.80, 0.0], [0.0, float("nan"), 0.0]])
        supported = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
        return legal, depth, gap, supported

    def test_disabled_is_identity_and_enabled_separates_unknown(self):
        legal, depth, gap, supported = self._case()
        off = pc.depth_gap_decision(legal, depth, gap, supported)          # 默认 enabled=False
        self.assertFalse(off.enabled)
        self.assertTrue(torch.equal(off.write_views, legal))
        self.assertEqual(off.stats["write_views"], int(legal.sum()))
        self.assertEqual(off.stats["rejected_applied_views"], 0)
        self.assertEqual(off.stats["rejected_legal_views"], 4)             # 诊断仍单列
        self.assertEqual(off.stats["unknown_legal_views"], 2)              # 行3v1, 行4v1
        self.assertTrue(torch.equal(pc.select_last_view(off.write_views),
                                    torch.tensor([2, 1, 0, 1, 1])))

        on = pc.DepthGapFilter(enabled=True).decision(legal, depth, gap, supported)
        self.assertTrue(on.enabled)
        expected_write = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=torch.bool)
        self.assertTrue(torch.equal(on.write_views, expected_write))
        # 同一张过滤后的视角表贯穿相机选择：被拒绝的最后视角不再被选中
        self.assertTrue(torch.equal(pc.select_last_view(on.write_views),
                                    torch.tensor([0, 1, -1, 1, 1])))
        # tau = 0.30 + 0.01 z（仅 supported 行有物理意义）
        expected_tau = 0.30 + 0.01 * torch.where(supported, depth, torch.zeros_like(depth))
        self.assertTrue(torch.allclose(on.tau, expected_tau))
        self.assertTrue(torch.allclose(on.tau[1, 1], torch.tensor(0.70)))
        # unknown 单列：保留、标 unknown、不进入 rejected
        self.assertTrue(bool(on.write_views[3, 1]) and bool(on.write_views[4, 1]))
        self.assertTrue(bool(on.unknown_views[3, 1]) and bool(on.unknown_views[4, 1]))
        self.assertFalse(bool(on.rejected_views[3, 1]) or bool(on.rejected_views[4, 1]))
        self.assertTrue(torch.equal(on.unknown_point_mask, torch.tensor([False, False, False, False, True])))
        self.assertTrue(torch.equal(on.rejected_point_mask, torch.tensor([True, True, True, False, False])))
        self.assertTrue(torch.equal(on.fully_rejected_point_mask, torch.tensor([False, False, True, False, False])))
        # 统计：未知/拒绝/写覆盖分列
        stats = on.stats
        self.assertEqual(stats["legal_views"], 9)
        self.assertEqual(stats["write_views"], 5)
        self.assertEqual(stats["supported_legal_views"], 7)
        self.assertEqual(stats["unknown_legal_views"], 2)
        self.assertEqual(stats["rejected_legal_views"], 4)
        self.assertEqual(stats["rejected_applied_views"], 4)
        self.assertEqual(stats["unknown_points"], 1)
        self.assertEqual(stats["has_unknown_points"], 2)
        self.assertEqual(stats["rejected_points"], 3)
        self.assertEqual(stats["fully_rejected_points"], 1)
        self.assertEqual(stats["write_points"], 4)

    def test_boundary_and_real_input_change(self):
        legal = torch.tensor([[True, True], [True, True], [True, True]])
        depth = torch.tensor([[20.0, 20.0], [20.0, 2.0], [2.0, 0.0]])
        supported = torch.tensor([[True, True], [True, True], [True, False]])
        gap = torch.tensor([[0.50, 0.5001], [0.50, 0.32], [10.0, 99.0]])   # tau(20)=.50, tau(2)=.32
        on = pc.depth_gap_decision(legal, depth, gap, supported, enabled=True)
        expected = torch.tensor([[True, False], [True, True], [False, True]])
        self.assertTrue(torch.equal(on.write_views, expected))
        # 真实换输入：把深度 20 改成 100（tau=1.3），原 .5001 的间隙变为可接受
        changed = depth.clone()
        changed[0, 1] = 100.0
        on2 = pc.depth_gap_decision(legal, changed, gap, supported, enabled=True)
        self.assertTrue(bool(on2.write_views[0, 1]))
        self.assertFalse(torch.equal(on.write_views, on2.write_views))
        # 显式 enabled=False 时即使超阈值也全保留
        off = pc.depth_gap_decision(legal, depth, gap, supported, enabled=False)
        self.assertTrue(torch.equal(off.write_views, legal))

    def test_invalid_inputs_raise(self):
        legal = torch.ones(2, 3, dtype=torch.bool)
        depth = torch.ones(2, 3)
        gap = torch.zeros(2, 3)
        supported = torch.ones(2, 3, dtype=torch.bool)
        with self.assertRaises(ValueError):
            pc.depth_gap_decision(legal, depth[:1], gap, supported)
        bad = depth.clone()
        bad[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            pc.depth_gap_decision(legal, bad, gap, supported)
        with self.assertRaises(ValueError):
            pc.depth_gap_decision(legal, depth, -torch.ones_like(gap), supported)
        with self.assertRaises(ValueError):
            pc.DepthGapFilter(enabled=True, slope=-0.1)

    def test_fallback_uses_same_filtered_views(self):
        origin_write = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
        rep_write = torch.tensor([[0, 1, 1], [0, 0, 1]], dtype=torch.bool)
        rep_index = torch.tensor([0, 1, 0])
        out = pc.resolve_origin_fallback(origin_write, rep_write, rep_index)
        # o0↔r0: 共同合格视角 v1；v2 自身不可写但代表点可写 → 按票借点头
        self.assertTrue(torch.equal(out.shared_views, torch.tensor([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)))
        self.assertTrue(torch.equal(out.borrow_views, torch.tensor([[0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)))
        self.assertTrue(torch.equal(out.effective_views, torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)))
        # o1↔r1: 无共同合格视角 → 禁止借代表点写入 v2
        self.assertFalse(bool(out.has_common[1]))
        self.assertFalse(bool(out.borrow_views[1].any()))
        self.assertFalse(bool(out.effective_views[1, 2]))
        # o2 无自身票且无共同视角：不借写
        self.assertEqual(out.stats["own_write_points"], 2)
        self.assertEqual(out.stats["shared_points"], 1)
        self.assertEqual(out.stats["borrow_views"], 1)
        self.assertEqual(out.stats["fallback_points"], 1)
        self.assertEqual(out.stats["blocked_points"], 1)
        self.assertEqual(out.stats["effective_write_points"], 2)

        # 同一张 Z 过滤表：原点 v1 被拒、代表点 v1 被拒时不得借写；unknown 保留视角算共同合格
        o_legal = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        o_depth = torch.tensor([[10.0, 10.0, 0.0]])
        o_sup = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        o_gap = torch.tensor([[0.10, 0.90, 0.0]])                 # v0 留, v1 拒
        r_legal = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
        r_depth = torch.tensor([[10.0, 10.0, 0.0], [10.0, 10.0, 0.0]])
        r_sup = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool)
        r_gap = torch.tensor([[0.10, 0.10, 0.0], [0.10, 5.0, 0.0]])
        od = pc.depth_gap_decision(o_legal, o_depth, o_gap, o_sup, enabled=True)
        rd_ok = pc.depth_gap_decision(r_legal, r_depth, r_gap, r_sup, enabled=True)
        # 代表点 r0 的 v1 未被拒 → 原点 v1 的非法票可由 r0 点头票替换
        ok = pc.resolve_origin_fallback(od.write_views, rd_ok.write_views, torch.tensor([0]))
        self.assertTrue(torch.equal(ok.effective_views, torch.tensor([[1, 1, 0]], dtype=torch.bool)))
        # 代表点 r1 的 v1 同样被 Z 拒绝 → 不能借写；unknown 的 v2 保留但 r1v2 非法
        rd_rep_rejected = pc.depth_gap_decision(r_legal, r_depth, torch.tensor([[0.10, 0.90, 0.0], [0.20, 0.90, 0.0]]),
                                                r_sup, enabled=True)
        self.assertTrue(torch.equal(rd_rep_rejected.write_views[0], torch.tensor([True, False, False])))
        self.assertTrue(torch.equal(rd_rep_rejected.write_views[1], torch.tensor([True, False, True])))  # v2 unknown 保留
        rep = pc.resolve_origin_fallback(od.write_views, rd_rep_rejected.write_views, torch.tensor([0]))
        self.assertTrue(torch.equal(rep.effective_views, torch.tensor([[1, 0, 0]], dtype=torch.bool)))
        self.assertEqual(rep.stats["borrow_views"], 0)
        # unknown 保留视角计入共同合格：原点 v0 已知通过、v2 unknown 保留、v1 拒；代表点同为 v0/v2 → 共同 2
        o_legal3 = torch.tensor([[1, 1, 1]], dtype=torch.bool)
        o_gap3 = torch.tensor([[0.10, 0.90, 9.0]])
        o_depth3 = torch.tensor([[10.0, 10.0, 0.0]])
        o_sup3 = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        od3 = pc.depth_gap_decision(o_legal3, o_depth3, o_gap3, o_sup3, enabled=True)
        self.assertTrue(torch.equal(od3.write_views, torch.tensor([[1, 0, 1]], dtype=torch.bool)))
        rd3 = pc.resolve_origin_fallback(od3.write_views, od3.write_views, torch.tensor([0]))
        self.assertEqual(rd3.stats["shared_views"], 2)
        self.assertEqual(rd3.stats["borrow_views"], 0)


# ====================================================================== F05a-G
class _ToyF05a(nn.Module):
    """最小 F05a 结构：共享点侧 trunk → 四级点特征；z 走 seg_head；Δ 走四级 point_proj。"""

    def __init__(self, gradient_cut=False, detach_correction=False, classes=5, width=4, hidden=6, levels=4):
        super().__init__()
        self.gradient_cut = gradient_cut
        self.detach_correction = detach_correction
        self.trunk = nn.Linear(3, 8)
        self.level_w = nn.Parameter(torch.randn(levels, 8, width) * 0.3)
        self.point_proj = nn.ModuleList([nn.Linear(width, 4) for _ in range(levels)])
        self.delta_hidden = nn.Linear(levels * 4, hidden)
        self.delta = nn.Linear(hidden, classes)
        self.gate = nn.Linear(hidden, 1)
        self.z_head = nn.Linear(width, classes)

    def forward(self, x, mask):
        h = torch.tanh(self.trunk(x))
        feats = [h @ self.level_w[i] for i in range(4)]
        parts = pc.point_level_projections(self.point_proj, feats, gradient_cut=self.gradient_cut)
        hidden = F.gelu(self.delta_hidden(torch.cat(parts, dim=-1)))
        delta = self.delta(hidden)
        gate = torch.sigmoid(self.gate(hidden))
        correction = delta * gate * mask.unsqueeze(-1)
        if self.detach_correction:
            correction = correction.detach()
        z = self.z_head(feats[-1])
        return z + correction, z


class GradientCutTests(unittest.TestCase):
    def test_cut_helper_forward_equal_and_gradient_paths(self):
        torch.manual_seed(101)
        base = _ToyF05a(gradient_cut=False)
        with torch.no_grad():                       # 让修正分支的贡献显著、非零
            base.delta.weight.mul_(2.0)
            base.delta.bias.normal_()
        enabled = copy.deepcopy(base)
        enabled.gradient_cut = True
        reference = copy.deepcopy(base)             # 数值相同前向，但修正量 detach：只保留 z 回传
        reference.detach_correction = True

        x_data = torch.randn(9, 3)
        mask = torch.tensor([True, True, False, True, True, True, False, True, True])
        target = torch.tensor([0, 1, 2, 3, 4, 1, 2, 3, 0])

        def run(model):
            x = x_data.clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            fused, z = model(x, mask)
            loss = F.cross_entropy(fused, target) + 0.5 * F.cross_entropy(z, target)
            loss.backward()
            return fused.detach(), z.detach(), loss.detach(), x.grad.detach().clone()

        fused_base, z_base, loss_base, grad_x_base = run(base)
        fused_g, z_g, loss_g, grad_x_g = run(enabled)
        fused_ref, z_ref, loss_ref, grad_x_ref = run(reference)

        # 前向逐位相同（仅 detach 进入 point_proj 的输入，不改数值）
        self.assertTrue(torch.equal(fused_base, fused_g))
        self.assertTrue(torch.equal(z_base, z_g))
        self.assertTrue(torch.equal(loss_base, loss_g))
        self.assertTrue(torch.allclose(loss_base, loss_ref))

        # 梯度确实不同：共享 trunk / 输入从修正分支得到的回传被切断
        self.assertFalse(torch.allclose(base.trunk.weight.grad, enabled.trunk.weight.grad))
        self.assertGreater(float((base.trunk.weight.grad - enabled.trunk.weight.grad).abs().max()), 1e-6)
        self.assertFalse(torch.allclose(grad_x_base, grad_x_g, atol=1e-7))
        self.assertGreater(float((grad_x_base - grad_x_g).abs().max()), 1e-6)
        self.assertGreater(float(grad_x_g.abs().sum()), 0.0)       # 经 z 的输入梯度仍保留

        # 开启 G 后共享点侧只保留经 z 的梯度：与“数值相同但修正量 detach”参考一致
        self.assertTrue(torch.allclose(enabled.trunk.weight.grad, reference.trunk.weight.grad, atol=1e-7, rtol=1e-5))
        self.assertTrue(torch.allclose(enabled.level_w.grad, reference.level_w.grad, atol=1e-7, rtol=1e-5))
        self.assertTrue(torch.allclose(grad_x_g, grad_x_ref, atol=1e-7, rtol=1e-5))
        self.assertGreater(float(enabled.trunk.weight.grad.abs().sum()), 0.0)

        # 修正头及其四级 point_proj 仍更新（梯度非零且与关闭 G 时相同，因为 detach 只改上游回传）
        for index in range(4):
            grad_base = base.point_proj[index].weight.grad
            grad_g = enabled.point_proj[index].weight.grad
            self.assertIsNotNone(grad_g)
            self.assertGreater(float(grad_g.abs().sum()), 0.0)
            self.assertTrue(torch.allclose(grad_base, grad_g, atol=1e-7, rtol=1e-5))
        for name in ("delta.weight", "delta.bias", "delta_hidden.weight", "gate.weight", "gate.bias"):
            g_base = dict(base.named_parameters())[name].grad
            g_g = dict(enabled.named_parameters())[name].grad
            self.assertGreater(float(g_g.abs().sum()), 0.0, msg=name)
            self.assertTrue(torch.allclose(g_base, g_g, atol=1e-7, rtol=1e-5), msg=name)
        # seg_head 的梯度两条路径下相同且非零（z 直通保留）
        self.assertGreater(float(enabled.z_head.weight.grad.abs().sum()), 0.0)
        self.assertTrue(torch.allclose(base.z_head.weight.grad, enabled.z_head.weight.grad, atol=1e-7, rtol=1e-5))

    def test_input_gradient_retained_via_z_and_different(self):
        torch.manual_seed(102)
        base = _ToyF05a(gradient_cut=False)
        with torch.no_grad():
            base.delta.weight.mul_(2.0)
            base.delta.bias.normal_()
        enabled = copy.deepcopy(base)
        enabled.gradient_cut = True
        mask = torch.ones(6, dtype=torch.bool)
        target = torch.tensor([0, 1, 2, 3, 4, 0])
        x_data = torch.randn(6, 3)

        def grads(model):
            x = x_data.clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            fused, z = model(x, mask)
            (F.cross_entropy(fused, target) + 0.5 * F.cross_entropy(z, target)).backward()
            return x.grad.detach().clone()

        grad_base, grad_g = grads(base), grads(enabled)
        self.assertGreater(float(grad_g.abs().sum()), 0.0)          # 经 z 的直通梯度仍在
        self.assertFalse(torch.allclose(grad_base, grad_g, atol=1e-7))
        self.assertGreater(float((grad_base - grad_g).abs().max()), 1e-6)

    def test_helper_direct(self):
        feats = [torch.randn(3, 4, requires_grad=True) for _ in range(4)]
        same = pc.cut_point_level_gradients(feats, enabled=False)
        cut = pc.cut_point_level_gradients(feats, enabled=True)
        for original, untouched, detached in zip(feats, same, cut):
            self.assertIs(untouched, original)
            self.assertIsNot(detached, original)
            self.assertIsNone(detached.grad_fn)
            self.assertTrue(torch.equal(detached, original))
        projections = [nn.Linear(4, 2) for _ in range(4)]
        parts_off = pc.point_level_projections(projections, feats, gradient_cut=False)
        parts_on = pc.point_level_projections(projections, feats, gradient_cut=True)
        for a, b in zip(parts_off, parts_on):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(a.requires_grad and b.requires_grad)
        with self.assertRaises(ValueError):
            pc.point_level_projections(projections[:3], feats)


# ====================================================================== P10c
def _p10c_case():
    torch.manual_seed(11)
    inverse = torch.tensor([0, 0, 1, 1, 2, 0, 0])
    offsets = torch.tensor([5, 7])          # 原帧 0: 行0..4；原帧 1: 行5..6（同父格号 0 不跨帧合并）
    frames = torch.tensor([0, 0, 0, 0, 0, 1, 1])
    feat = torch.randn(7, 5)
    coord = torch.randn(7, 3) * 0.05
    state = torch.randn(7, 6)
    return inverse, offsets, frames, feat, coord, state


class ParentChildTests(unittest.TestCase):
    def test_zero_init_equivalence_and_single_child(self):
        inverse, offsets, frames, feat, coord, state = _p10c_case()
        head = pc.ParentChildRecovery(5, 6, grid_width=0.10, state_channels=6, enabled=True)
        residual = head(feat, coord, offsets, inverse, state)
        self.assertEqual(tuple(residual.shape), (7, 6))
        self.assertEqual(residual.dtype, torch.float32)
        self.assertTrue(torch.equal(residual, torch.zeros_like(residual)))   # 末投影零初始化
        base = torch.randn(7, 6)
        self.assertTrue(torch.equal(pc.apply_parent_child(base, residual), base))
        parts = head(feat, coord, offsets, inverse, state, return_parts=True)
        self.assertTrue(torch.equal(parts["residual"], residual))
        self.assertEqual(parts["support"].tolist(), [2, 2, 2, 2, 1, 2, 2])
        self.assertEqual(parts["counts"].tolist(), [2, 2, 1, 2])
        self.assertTrue(torch.equal(parts["single"], torch.tensor([False, False, False, False, True, False, False])))
        gate = parts["gate"]
        self.assertEqual(tuple(gate.shape), (7, 1))
        self.assertTrue(bool(((gate > 0) & (gate < 1)).all()))
        self.assertTrue(torch.allclose(gate, torch.sigmoid(head.gate(state))))
        summary = head.summary()
        self.assertEqual(summary["forwards"], 2)
        self.assertAlmostEqual(summary["parents_mean"], 4.0)
        self.assertAlmostEqual(summary["single_child_parent_ratio"], 0.25)
        self.assertEqual(summary["residual_norm_mean"], 0.0)
        # 关闭时恒为零残差
        off = pc.ParentChildRecovery(5, 6, grid_width=0.10, state_channels=6, enabled=False)
        self.assertTrue(torch.equal(off(feat, coord, offsets, inverse, state), torch.zeros(7, 6)))

    def test_geometry_inputs_manual_and_frame_grouping(self):
        inverse, offsets, frames, feat, coord, state = _p10c_case()
        features, support, counts, group_index = pc.parent_child_geometry_inputs(
            feat, coord, inverse, 0.10, child_offset=offsets)
        self.assertEqual(tuple(features.shape), (7, 10))
        self.assertEqual(support.tolist(), [2, 2, 2, 2, 1, 2, 2])
        self.assertEqual(counts.tolist(), [2, 2, 1, 2])
        self.assertEqual(group_index.tolist(), [0, 0, 1, 1, 2, 3, 3])       # 行5,6 属帧1父格0 → 独立组3
        rows = torch.tensor([0, 1])
        cell_feat = feat[rows]
        cell_coord = coord[rows].float()
        centroid = cell_coord.mean(0)
        ranges = cell_coord.norm(dim=-1)
        self.assertTrue(torch.allclose(features[rows, :5], cell_feat - cell_feat.mean(0), atol=1e-6))
        self.assertTrue(torch.allclose(features[rows, 5:8], (cell_coord - centroid) / 0.10, atol=1e-6))
        self.assertTrue(torch.allclose(features[rows, 8:9], ((ranges - ranges.mean()) / 0.10).unsqueeze(-1), atol=1e-6))
        self.assertTrue(torch.allclose(features[rows, 9], torch.full((2,), math.log1p(2.0)), atol=1e-6))
        # 单子组（行4）：特征差/坐标/量程/支持列
        self.assertTrue(torch.allclose(features[4, :5], torch.zeros(5), atol=1e-6))
        self.assertTrue(torch.allclose(features[4, 5:9], torch.zeros(4), atol=1e-6))
        self.assertAlmostEqual(float(features[4, 9]), math.log1p(1.0), places=6)
        # 显式 frames 与 offsets 推导等价；缺两者报错
        features2, support2, counts2, index2 = pc.parent_child_geometry_inputs(
            feat, coord, inverse, 0.10, frames=frames)
        self.assertTrue(torch.equal(features, features2))
        self.assertTrue(torch.equal(group_index, index2))
        with self.assertRaises(ValueError):
            pc.parent_child_geometry_inputs(feat, coord, inverse, 0.10)
        with self.assertRaises(ValueError):
            pc.parent_child_geometry_inputs(feat, torch.zeros(5, 3), inverse, 0.10, child_offset=offsets)
        with self.assertRaises(ValueError):
            pc.parent_child_geometry_inputs(feat, coord, inverse, 0.0, child_offset=offsets)

    def test_nonempty_branch_input_sensitivity_and_gradients(self):
        inverse, offsets, frames, feat, coord, state = _p10c_case()
        head = pc.ParentChildRecovery(5, 6, grid_width=0.10, state_channels=6, enabled=True)
        with torch.no_grad():                       # 模拟训练一步后的非零末投影
            head.detail.weight.normal_(0.0, 1.0)
            head.detail.bias.normal_(0.0, 1.0)
        parts = head(feat, coord, offsets, inverse, state, return_parts=True)
        residual = parts["residual"]
        norms = residual.norm(dim=-1)
        self.assertEqual(float(norms[4]), 0.0)                       # 单子无增量
        self.assertTrue(bool((norms[[0, 1, 2, 3, 5, 6]] > 0).all()))
        base = torch.randn(7, 6)
        combined = head.apply(base, residual)
        self.assertTrue(torch.allclose(combined, base + residual))
        # 真实换输入：特征 / 坐标 / 门状态都改变输出。注意子特征差对“组内所有子点加同一常数”
        # 不变（C+5 的设计就是同父相对量），所以只扰动个别子点。
        with torch.no_grad():
            perturb = torch.zeros_like(feat)
            perturb[0] = 0.5
            perturb[2] = -0.3
            r_feat = head(feat + perturb, coord, offsets, inverse, state)
            r_coord = head(feat, coord + 0.02, offsets, inverse, state)
            r_state = head(feat, coord, offsets, inverse, state + 1.0)
            gate2 = torch.sigmoid(head.gate(state + 1.0))
        self.assertFalse(torch.allclose(r_feat, residual))
        self.assertFalse(torch.allclose(r_coord, residual))
        self.assertFalse(torch.allclose(r_state, residual))
        self.assertFalse(torch.allclose(gate2, parts["gate"]))
        # 梯度路径：特征/坐标/状态与头参数都接收梯度
        feat_g = feat.clone().requires_grad_(True)
        coord_g = coord.clone().requires_grad_(True)
        state_g = state.clone().requires_grad_(True)
        head.zero_grad(set_to_none=True)
        out = head(feat_g, coord_g, offsets, inverse, state_g)
        out.sum().backward()
        for name, tensor in (("feat", feat_g), ("coord", coord_g), ("state", state_g)):
            self.assertIsNotNone(tensor.grad, msg=name)
            self.assertGreater(float(tensor.grad.abs().sum()), 0.0, msg=name)
        for name in ("detail.weight", "detail.bias"):
            grad = dict(head.named_parameters())[name].grad
            self.assertGreater(float(grad.abs().sum()), 0.0, msg=name)
        self.assertGreater(float(head.trunk[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.gate.weight.grad.abs().sum()), 0.0)

    def test_explicit_frames_and_negative_frame_mask(self):
        inverse, offsets, frames, feat, coord, state = _p10c_case()
        head = pc.ParentChildRecovery(5, 6, grid_width=0.10, state_channels=6, enabled=True)
        with torch.no_grad():
            head.detail.weight.normal_()
            head.detail.bias.normal_()
        a = head(feat, coord, offsets, inverse, state)
        b = head(feat, coord, None, inverse, state, frames=frames)
        self.assertTrue(torch.equal(a, b))
        # 无法拆回原帧的混合格（帧号 -1）逐行独立成组 → 单子 → 无残差
        mixed = frames.clone()
        mixed[0] = -1
        mixed[1] = -1
        parts = head(feat, coord, None, inverse, state, frames=mixed, return_parts=True)
        self.assertEqual(float(parts["residual"][0].norm()), 0.0)
        self.assertEqual(float(parts["residual"][1].norm()), 0.0)
        self.assertGreater(float(parts["residual"][2].norm()), 0.0)

    def test_diagnostics_no_truth_and_supervised(self):
        inverse, offsets, frames, feat, coord, state = _p10c_case()
        head = pc.ParentChildRecovery(5, 6, grid_width=0.10, state_channels=6, enabled=True)
        with torch.no_grad():
            head.detail.weight.normal_()
            head.detail.bias.normal_()
        parts = head(feat, coord, offsets, inverse, state, return_parts=True)
        plain = pc.parent_child_group_diagnostics(parts)             # 推理不需要标签
        self.assertEqual(plain["groups"], 4)
        self.assertEqual(plain["multi_child_groups"], 3)
        self.assertEqual(plain["single_child_groups"], 1)
        self.assertEqual(plain["multi_child_rows"], 6)
        self.assertIsNotNone(plain["gate_mean"])
        self.assertIsNotNone(plain["residual_norm_mean"])
        self.assertIsNone(plain["mixed_parent_groups"])
        self.assertIsNone(plain["class_spacing"])
        self.assertIsNone(plain["mixed_recall"])

        labels = torch.tensor([0, 1, 2, 2, 3, 4, 4])
        diag = pc.parent_child_group_diagnostics(parts, labels=labels)
        self.assertEqual(diag["mixed_parent_groups"], 1)            # 行0,1: 0/1 异类
        self.assertEqual(diag["same_class_parent_groups"], 2)       # 行2,3: 2/2；行5,6: 4/4
        self.assertEqual(diag["mixed_parent_rows"], 2)
        self.assertEqual(diag["same_class_parent_rows"], 4)
        self.assertIsNotNone(diag["class_spacing"])
        self.assertGreaterEqual(diag["class_spacing"], 0.0)

        # 受控残差：只把行1从基准的类0改为类1 → 异类召回 1；同类正确点不受影响 → 保持 1
        crafted = dict(parts)
        crafted["residual"] = torch.zeros(7, 6)
        crafted["residual"][1, 1] = 5.0
        base = torch.zeros(7, 6)
        base[:, 0] = 3.0
        base[2, 2] = 5.0
        base[3, 2] = 5.0
        base[5, 4] = 5.0
        base[6, 4] = 5.0
        sup = pc.parent_child_group_diagnostics(crafted, labels=labels, base_logits=base, classes=6)
        self.assertAlmostEqual(sup["mixed_recall"], 1.0)
        self.assertAlmostEqual(sup["same_class_preserve"], 1.0)
        self.assertAlmostEqual(sup["class_spacing"], 2.5, places=6)


# ====================================================================== C0
def _c0_case():
    torch.manual_seed(21)
    rep_index = torch.tensor([0, 0, 1, 1, 1, 2])
    coord = torch.tensor([[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0], [0.2, 0.2, 0.0],
                          [0.21, 0.2, 0.0], [0.205, 0.22, 0.0], [0.5, 0.5, 0.5]])
    strength = torch.tensor([1.0, 3.0, 2.0, 4.0, 3.0, 7.0])
    rep_feature = torch.randn(3, 8)
    base = torch.randn(3, 4)
    return rep_index, coord, strength, rep_feature, base


class OriginRecoveryTests(unittest.TestCase):
    def test_extra_channels_manual_and_zero_control(self):
        rep_index, coord, strength, _, _ = _c0_case()
        extra = pc.origin_extra_channels(coord, strength, rep_index, rep_count=3, grid=0.05, mode="geom")
        self.assertEqual(tuple(extra.shape), (6, 4))
        for cell, rows in enumerate(([0, 1], [2, 3, 4], [5])):
            r = torch.tensor(rows)
            centroid = coord[r].mean(0)
            mean_strength = strength[r].mean()
            self.assertTrue(torch.allclose(extra[r, :3], (coord[r] - centroid) / 0.05, atol=1e-6), msg=f"cell {cell}")
            self.assertTrue(torch.allclose(extra[r, 3], strength[r] - mean_strength, atol=1e-6), msg=f"cell {cell}")
        # 单原点格：偏移/强度差均为 0
        self.assertTrue(torch.allclose(extra[5], torch.zeros(4), atol=1e-7))
        zero = pc.origin_extra_channels(coord, strength, rep_index, rep_count=3, grid=0.05, mode="zero")
        self.assertTrue(torch.equal(zero, torch.zeros(6, 4)))
        with self.assertRaises(ValueError):
            pc.origin_extra_channels(coord, strength, rep_index, mode="bad")
        with self.assertRaises(ValueError):
            pc.origin_extra_channels(coord, strength, rep_index, rep_count=2)

    def test_zero_init_equivalence_and_zero_control(self):
        rep_index, coord, strength, rep_feature, base = _c0_case()
        head = pc.OriginRecovery(rep_channels=8, classes=4, hidden=6, grid=0.05, enabled=True)
        # 零初始化：推理不需要标签，恢复结果逐位等于基座点头回填
        out = head.recover(base, rep_feature, coord, strength, rep_index)
        self.assertTrue(torch.equal(out["origin_logits"], base[rep_index]))
        self.assertTrue(torch.equal(out["residual"], torch.zeros(6, 4)))
        self.assertTrue(torch.allclose(out["extra"], pc.origin_extra_channels(coord, strength, rep_index, rep_count=3)))
        self.assertEqual(set(out.keys()), {"origin_logits", "base_logits", "residual", "extra"})
        # 默认关闭时同样零残差
        off = pc.OriginRecovery(rep_channels=8, classes=4, hidden=6, enabled=False)
        out_off = off.recover(base, rep_feature, coord, strength, rep_index)
        self.assertTrue(torch.equal(out_off["origin_logits"], base[rep_index]))
        self.assertFalse(off.enabled)

        # 训练一步后的非零末层：geom 分支非空，且真实换输入会变
        with torch.no_grad():
            head.projection.weight.normal_()
            head.projection.bias.normal_()
        geom = head.recover(base, rep_feature, coord, strength, rep_index)
        self.assertGreater(float(geom["residual"].norm()), 0.0)
        self.assertTrue(torch.allclose(geom["origin_logits"], base[rep_index] + geom["residual"]))
        changed_coord = coord.clone()
        changed_coord[0] += torch.tensor([0.02, 0.0, 0.0])
        geom_coord = head.recover(base, rep_feature, changed_coord, strength, rep_index)
        self.assertFalse(torch.allclose(geom_coord["residual"], geom["residual"]))
        changed_strength = strength.clone()
        changed_strength[0] += 2.0
        geom_strength = head.recover(base, rep_feature, coord, changed_strength, rep_index)
        self.assertFalse(torch.allclose(geom_strength["residual"], geom["residual"]))
        # 同一原点头/损失、附加四通道置零的匹配对照
        zero = head.recover(base, rep_feature, coord, strength, rep_index, mode="zero")
        self.assertTrue(torch.equal(zero["extra"], torch.zeros(6, 4)))
        self.assertTrue(torch.allclose(zero["residual"][[0, 1, 2, 3, 4]], torch.zeros(5, 4), atol=1e-6) is False)
        # 多原点格 geom 与 zero 不同；单原点格附加通道本就为 0，两者相同
        self.assertFalse(torch.allclose(zero["residual"][:5], geom["residual"][:5]))
        self.assertTrue(torch.allclose(zero["residual"][5], geom["residual"][5], atol=1e-7))
        # 置零对照对原点坐标/强度输入不敏感（不偷看格内几何）
        zero_changed = head.recover(base, rep_feature, changed_coord, changed_strength, rep_index, mode="zero")
        self.assertTrue(torch.allclose(zero_changed["residual"], zero["residual"], atol=1e-7))

    def test_gradients_flow_to_head_and_representative_features(self):
        rep_index, coord, strength, rep_feature, base = _c0_case()
        head = pc.OriginRecovery(rep_channels=8, classes=4, hidden=6, grid=0.05, enabled=True)
        with torch.no_grad():
            head.projection.weight.normal_()
            head.projection.bias.normal_()
        rep_g = rep_feature.clone().requires_grad_(True)
        coord_g = coord.clone().requires_grad_(True)
        strength_g = strength.clone().requires_grad_(True)
        head.zero_grad(set_to_none=True)
        out = head.recover(base, rep_g, coord_g, strength_g, rep_index)
        out["residual"].sum().backward()
        self.assertIsNotNone(rep_g.grad)
        self.assertGreater(float(rep_g.grad.abs().sum()), 0.0)
        self.assertIsNotNone(coord_g.grad)
        self.assertGreater(float(coord_g.grad.abs().sum()), 0.0)
        self.assertIsNotNone(strength_g.grad)
        self.assertGreater(float(strength_g.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.projection.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.projection.bias.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.trunk[0].weight.grad.abs().sum()), 0.0)

    def test_origin_cell_ce_per_cell_average_and_loss_weight(self):
        torch.manual_seed(22)
        logits = torch.randn(6, 4)
        label = torch.tensor([0, 1, 2, 2, 255, 3])       # 行4忽略（255）；格1只有行2,3参与
        rep_index = torch.tensor([0, 0, 1, 1, 1, 2])
        valid = torch.tensor([True, True, True, True, False, True])
        nll = F.cross_entropy(logits[valid], label[valid], reduction="none")
        cell0 = nll[0:2].mean()
        cell1 = nll[2:4].mean()                         # 行4被忽略，不进入格内分母
        cell2 = nll[4]
        expected = torch.stack((cell0, cell1, cell2)).mean()
        got = pc.origin_cell_ce(logits, label, rep_index, classes=4)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))
        # 与未加权原点均值不同（否则格内平均未生效）
        self.assertFalse(torch.allclose(got, nll.mean(), atol=1e-5))

        # 全忽略：返回连图零
        req = logits.clone().requires_grad_(True)
        ignored = torch.full((6,), -1, dtype=torch.long)
        zero = pc.origin_cell_ce(req, ignored, rep_index, classes=4)
        self.assertEqual(float(zero), 0.0)
        self.assertTrue(zero.requires_grad)
        zero.backward()
        self.assertIsNotNone(req.grad)
        self.assertEqual(float(req.grad.abs().sum()), 0.0)

        # 总损失 = 原损失 + 0.5 × 格平均原点 CE；权重可显式改但默认 0.5
        base_loss = torch.tensor(1.5)
        out = pc.origin_recovery_loss(base_loss, logits, label, rep_index, classes=4)
        self.assertTrue(torch.allclose(out["origin_ce"], expected, atol=1e-6))
        self.assertTrue(torch.allclose(out["weighted"], 0.5 * expected, atol=1e-6))
        self.assertTrue(torch.allclose(out["loss"], 1.5 + 0.5 * expected, atol=1e-6))
        out_q = pc.origin_recovery_loss(base_loss, logits, label, rep_index, classes=4, weight=0.25)
        self.assertTrue(torch.allclose(out_q["loss"], 1.5 + 0.25 * expected, atol=1e-6))
        with self.assertRaises(ValueError):
            pc.origin_recovery_loss(base_loss, logits, label, rep_index, weight=-0.1)
        with self.assertRaises(ValueError):
            pc.origin_cell_ce(logits, label, rep_index[:5], classes=4)


# ====================================================================== D2
class DualGateTests(unittest.TestCase):
    def test_reliability_features(self):
        gap = torch.tensor([0.5, 1.0, 0.2, 0.8], requires_grad=True)
        depth = torch.tensor([10.0, 20.0, 5.0, 0.0], requires_grad=True)
        supported = torch.tensor([True, True, True, False])
        edge = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
        luma = torch.tensor([0.5, 0.6, 0.7, 0.8], requires_grad=True)
        sat = torch.tensor([0.0, 0.1, 0.2, 0.3], requires_grad=True)
        out = pc.reliability_features(gap, depth, supported, edge, luma, sat)
        self.assertEqual(tuple(out.shape), (4, 4))
        self.assertFalse(out.requires_grad)                   # 统计量 detach
        self.assertTrue(torch.allclose(out[:, 0], torch.tensor([1.25, 2.0, 0.2 / 0.35, 0.0]), atol=1e-6))
        self.assertTrue(torch.allclose(out[:, 1], edge.detach()))
        self.assertTrue(torch.allclose(out[:, 2], luma.detach()))
        self.assertTrue(torch.allclose(out[:, 3], sat.detach()))
        with self.assertRaises(ValueError):
            pc.reliability_features(gap, depth[:3], supported, edge, luma, sat)

    def test_demand_features_detached_and_manual(self):
        logits = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 3.0, 2.0, 0.0]],
                              requires_grad=True)
        neighbors = torch.tensor([0.0, 3.0, 9.0])
        ranges = torch.tensor([5.0, 10.0, 20.0])
        out = pc.demand_features(logits, neighbors, ranges)
        p = F.softmax(logits.detach(), dim=-1)
        entropy = -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(4)
        top2 = p.topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        expected = torch.stack((entropy, margin, torch.log1p(neighbors), ranges), dim=-1)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))
        self.assertFalse(out.requires_grad)                   # 停止梯度
        self.assertFalse(out.requires_grad and out.grad_fn is not None)
        # 换点 logits 真实改变需求特征
        changed = pc.demand_features(logits.detach() * 3.0, neighbors, ranges)
        self.assertFalse(torch.allclose(out, changed))
        with self.assertRaises(ValueError):
            pc.demand_features(logits, neighbors[:2], ranges)
        with self.assertRaises(ValueError):
            pc.demand_features(logits[:, :1], neighbors, ranges)

    def test_gate_zero_init_and_no_depth_fallback(self):
        torch.manual_seed(31)
        gate = pc.ReliabilityDemandGate(hidden=4, enabled=True)
        reliability = torch.randn(6, 4)
        demand = torch.randn(6, 4)
        base_gate = torch.rand(6, 1)
        supported = torch.tensor([True, True, True, True, False, False])
        parts = gate(reliability, demand, base_gate, supported, return_parts=True)
        g = parts["gate"]
        self.assertEqual(tuple(g.shape), (6, 1))
        self.assertTrue(torch.equal(parts["gate"][:4], torch.full((4, 1), 0.5)))   # r=n=0.5 → min(1,0.5)
        self.assertTrue(torch.equal(g[4:], base_gate[4:]))                         # 无深度逐点回退原门
        self.assertTrue(torch.allclose(parts["raw"][:4], torch.full((4, 1), 0.5), atol=1e-7))
        self.assertAlmostEqual(parts["coverage"], 4.0 / 6.0)
        self.assertEqual(parts["fallback_count"], 2)
        self.assertEqual(parts["clamped_count"], 0)
        self.assertEqual(parts["clamp_rate"], 0.0)
        self.assertTrue(torch.equal(parts["fallback"], torch.tensor([False, False, False, False, True, True])))
        # 默认关闭：恒返回原门
        off = pc.ReliabilityDemandGate(hidden=4, enabled=False)
        self.assertTrue(torch.equal(off(reliability, demand, base_gate, supported), base_gate))
        with self.assertRaises(ValueError):
            off(reliability, demand, None, supported)
        with self.assertRaises(ValueError):
            gate(reliability, demand, None, supported)       # 有点无深度支持却缺原门

    def test_gate_formula_min_clamp_and_coverage(self):
        torch.manual_seed(32)
        gate = pc.ReliabilityDemandGate(hidden=4, enabled=True)
        reliability = torch.randn(6, 4)
        demand = torch.randn(6, 4)
        base_gate = torch.rand(6, 1) * 0.4 + 0.1
        supported = torch.tensor([True, True, True, True, False, False])
        with torch.no_grad():
            # 只留最后偏置：r=sigmoid(b_r), n=sigmoid(b_n)
            gate.reliability[-1].bias.fill_(1.2)
            gate.demand[-1].bias.fill_(0.8)
        r = torch.sigmoid(torch.tensor(1.2))
        n = torch.sigmoid(torch.tensor(0.8))
        raw = 2.0 * r * n
        self.assertGreater(float(raw), 1.0)
        parts = gate(reliability, demand, base_gate, supported, return_parts=True)
        self.assertTrue(torch.allclose(parts["raw"][:4], raw.expand(4, 1), atol=1e-6))
        self.assertTrue(torch.equal(parts["combined"], torch.ones(6, 1)))       # min(1, 2rn) 截断
        self.assertTrue(torch.equal(parts["gate"][:4], torch.ones(4, 1)))
        self.assertTrue(torch.equal(parts["gate"][4:], base_gate[4:]))
        self.assertEqual(parts["clamped_count"], 4)
        self.assertAlmostEqual(parts["clamp_rate"], 1.0)

        with torch.no_grad():
            gate.reliability[-1].bias.fill_(-1.0)
            gate.demand[-1].bias.fill_(0.0)
        r2 = torch.sigmoid(torch.tensor(-1.0))
        n2 = torch.sigmoid(torch.tensor(0.0))
        raw2 = 2.0 * r2 * n2
        self.assertLess(float(raw2), 1.0)
        parts2 = gate(reliability, demand, base_gate, supported, return_parts=True)
        self.assertTrue(torch.allclose(parts2["gate"][:4], raw2.expand(4, 1), atol=1e-6))
        self.assertTrue(torch.equal(parts2["gate"][4:], base_gate[4:]))
        self.assertEqual(parts2["clamped_count"], 0)
        self.assertEqual(parts2["clamp_rate"], 0.0)
        # 全部有深度支持时可以不给原门
        all_ok = gate(reliability, demand, None, torch.ones(6, dtype=torch.bool))
        self.assertTrue(torch.allclose(all_ok, raw2.expand(6, 1), atol=1e-6))

    def test_gate_input_dependence_and_gradients(self):
        torch.manual_seed(33)
        gate = pc.ReliabilityDemandGate(hidden=4, enabled=True)
        with torch.no_grad():
            gate.reliability[-1].weight.normal_(0.0, 0.3)
            gate.demand[-1].weight.normal_(0.0, 0.3)
        reliability = torch.randn(8, 4, requires_grad=True)
        demand = torch.randn(8, 4, requires_grad=True)
        base_gate = torch.rand(8, 1) * 0.2 + 0.4
        supported = torch.ones(8, dtype=torch.bool)
        gate.zero_grad(set_to_none=True)
        g = gate(reliability, demand, base_gate, supported)
        self.assertFalse(torch.allclose(g, torch.full_like(g, 0.5), atol=1e-4))  # 非零末层 → 非恒定门
        with torch.no_grad():
            g_rel = gate(reliability + 2.0, demand, base_gate, supported)
            g_dem = gate(reliability, demand - 2.0, base_gate, supported)
        self.assertFalse(torch.allclose(g_rel, g, atol=1e-5))
        self.assertFalse(torch.allclose(g_dem, g, atol=1e-5))
        g.sum().backward()
        for name, tensor in (("reliability", reliability), ("demand", demand)):
            self.assertIsNotNone(tensor.grad, msg=name)
            self.assertGreater(float(tensor.grad.abs().sum()), 0.0, msg=name)
        for name in ("reliability.0.weight", "reliability.2.weight", "demand.0.weight", "demand.2.weight"):
            param = dict(gate.named_parameters())[name]
            self.assertIsNotNone(param.grad, msg=name)
            self.assertGreater(float(param.grad.abs().sum()), 0.0, msg=name)

    def test_zero_increment_with_zero_init_delta(self):
        """D2 末层零初始化 + 宿主修正头末层零初始化：启用前后前向逐位相同。"""
        torch.manual_seed(34)
        gate_module = pc.ReliabilityDemandGate(hidden=4, enabled=True)
        reliability = torch.randn(6, 4)
        demand = torch.randn(6, 4)
        base_gate = torch.rand(6, 1) * 0.6 + 0.2          # 原标量门（任意初始化）
        supported = torch.tensor([True, True, True, False, False, False])
        d2_gate = gate_module(reliability, demand, base_gate, supported)
        self.assertTrue(torch.equal(d2_gate[:3], torch.full((3, 1), 0.5)))
        self.assertTrue(torch.equal(d2_gate[3:], base_gate[3:]))
        delta_layer = nn.Linear(5, 3)
        nn.init.zeros_(delta_layer.weight)
        nn.init.zeros_(delta_layer.bias)
        hidden = torch.randn(6, 5)
        z = torch.randn(6, 3)
        delta = delta_layer(hidden)
        mask = torch.tensor([[1.0], [0.0], [1.0], [1.0], [0.0], [1.0]])   # 有无图点混合
        fused_old = z + delta * base_gate * mask
        fused_d2 = z + delta * d2_gate * mask
        self.assertTrue(torch.equal(fused_old, z))
        self.assertTrue(torch.equal(fused_d2, z))
        self.assertTrue(torch.equal(fused_old, fused_d2))
        # 反向：delta 末层首步即有梯度，D2 门在 delta 仍为零时首步梯度为零但已连图
        (fused_d2.sum()).backward()
        self.assertGreater(float(delta_layer.weight.grad.abs().sum()), 0.0)
        for name, parameter in gate_module.named_parameters():
            self.assertIsNotNone(parameter.grad, msg=name)
            self.assertEqual(float(parameter.grad.abs().sum()), 0.0, msg=name)


# ====================================================================== F07a
class CameraDropoutTests(unittest.TestCase):
    def test_default_off_identity_and_front_allowed(self):
        policy = pc.CameraDropoutPolicy(enabled=False, seed=24549500, views=6)
        keys = list(range(10))
        train = policy.keep_mask(3, keys, training=True)
        evaluate = policy.keep_mask(3, keys, training=False)
        self.assertEqual(tuple(train.shape), (10, 6))
        self.assertTrue(bool(train.all()) and bool(evaluate.all()))
        front = torch.tensor([True, False, False, False, False, False])
        keep_front = policy.keep_mask(3, keys, training=True, allowed_views=front)
        self.assertTrue(torch.equal(keep_front, front.unsqueeze(0).expand(10, 6)))
        views = torch.randn(10, 6) > 0
        self.assertTrue(torch.equal(pc.apply_frame_keep(views, keep_front), views & front))
        # 关闭时即使有 allowed_views 也不随机掉线；sample() 仍可显式取采样结果
        self.assertTrue(bool(policy.keep_mask(3, keys, training=True, allowed_views=None).all()))
        sampled = policy.sample(3, keys)
        self.assertEqual(tuple(sampled.shape), (10, 6))

    def test_determinism_order_independence_and_seed_epoch(self):
        keys = [("scene", index % 5, index) for index in range(40)]
        first = pc.sample_camera_keep(7, 3, keys)
        second = pc.sample_camera_keep(7, 3, keys)
        self.assertTrue(torch.equal(first, second))             # 同种子/轮次/帧稳定
        permutation = [17, 0, 9, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 19,
                       20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
        reordered = pc.sample_camera_keep(7, 3, [keys[i] for i in permutation])
        self.assertTrue(torch.equal(first[permutation], reordered))   # 与批内其他帧/顺序无关
        extended = pc.sample_camera_keep(7, 3, keys + [("extra", 0)])
        self.assertTrue(torch.equal(extended[:40], first))
        self.assertFalse(torch.equal(first, pc.sample_camera_keep(7, 4, keys)))     # 轮次不同
        self.assertFalse(torch.equal(first, pc.sample_camera_keep(8, 3, keys)))     # 种子不同
        # 键类型/元组顺序稳定编码；同为 int 的键不因 Python hash 随机化漂移
        self.assertTrue(torch.equal(pc.sample_camera_keep(7, 3, [1, 2, 3]), pc.sample_camera_keep(7, 3, [1, 2, 3])))
        # 策略包装与自由函数同源
        policy = pc.CameraDropoutPolicy(enabled=True, seed=7, views=6)
        self.assertTrue(torch.equal(policy.keep_mask(3, keys, training=True), first))
        self.assertTrue(torch.equal(policy.sample(3, keys), first))

    def test_uniform_k_without_replacement(self):
        frames = 7000
        keep = pc.sample_camera_keep(24549500, 0, list(range(frames)))
        self.assertEqual(tuple(keep.shape), (frames, 6))
        self.assertEqual(keep.dtype, torch.bool)
        stats = pc.camera_keep_statistics(keep)
        self.assertEqual(stats["frames"], frames)
        self.assertEqual(stats["views"], 6)
        counts = stats["k_counts"]
        self.assertEqual(set(counts.keys()), set(range(7)))       # k 取值 0..6
        self.assertEqual(sum(counts.values()), frames)
        # 0..6 等概率：每档期望 1000，固定数据下 chi2=4.57，留宽松但有效的均匀性界限
        expected = frames / 7.0
        for value in range(7):
            self.assertGreater(counts[value], 0)
            self.assertLess(abs(counts[value] - expected), 0.15 * expected)
        chi2 = sum((counts[value] - expected) ** 2 / expected for value in range(7))
        self.assertLess(chi2, 22.0)
        self.assertAlmostEqual(stats["mean_kept"], 3.02, delta=0.1)
        self.assertEqual(stats["empty_frames"], counts[0])
        self.assertEqual(stats["full_frames"], counts[6])
        self.assertEqual(int(keep.sum(-1).max()), 6)
        self.assertGreater(int(stats["empty_frames"]), 0)         # 全空帧合法
        self.assertEqual(stats["kept_views"], int(keep.sum()))
        rows = keep.sum(-1)
        self.assertTrue(torch.equal(rows, rows.clamp(0, 6)))
        # 无放回：每行只是 0/1，k 等于行和
        self.assertEqual(int(keep.to(torch.int64).sum()), int(rows.sum()))
        frequency_sum = sum(value for value in stats["k_frequencies"].values() if value is not None)
        self.assertAlmostEqual(frequency_sum, 1.0, places=12)

    def test_front_intersection_keeps_front_with_half_probability(self):
        keys = list(range(7000))
        policy = pc.CameraDropoutPolicy(enabled=True, seed=24549500, views=6)
        allowed = torch.tensor([True, False, False, False, False, False])
        keep = policy.keep_mask(0, keys, training=True, allowed_views=allowed)
        self.assertEqual(int(keep[:, 1:].sum()), 0)
        rate = float(keep[:, 0].float().mean())
        self.assertGreater(rate, 0.48)
        self.assertLess(rate, 0.52)
        stats = pc.camera_keep_statistics(keep)
        self.assertEqual(stats["k_counts"][1], int(keep[:, 0].sum()))
        self.assertEqual(sum(value for key, value in stats["k_counts"].items() if key > 1), 0)
        # 显式 [F,V] allowed 也可用，且不会放开非前视
        per_frame_allowed = allowed.unsqueeze(0).expand(20, 6).clone()
        keep20 = policy.keep_mask(0, list(range(20)), training=True, allowed_views=per_frame_allowed)
        self.assertEqual(int(keep20[:, 1:].sum()), 0)

    def test_train_eval_consistency_and_apply_helpers(self):
        keys = [("frame", index) for index in range(20)]
        policy = pc.CameraDropoutPolicy(enabled=True, seed=11, views=6)
        train_keep = policy.keep_mask(5, keys, training=True)
        eval_keep = policy.keep_mask(5, keys, training=False)
        self.assertTrue(bool(eval_keep.all()))                   # 推理不随机掉线
        self.assertTrue(torch.equal(policy.sample(5, keys), train_keep))   # 训练掩码可在推理侧复现
        self.assertLess(int(train_keep.sum()), 20 * 6)           # 训练确实发生掉线
        self.assertEqual(train_keep.sum(-1).tolist(), policy.sample(5, keys).sum(-1).tolist())

        # 帧级与逐点级过滤使用同一 keep；第三维（如坐标/特征）保留
        frames = 3
        frame_views = torch.ones(frames, 6, dtype=torch.bool)
        keep = torch.tensor([[1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0]], dtype=torch.bool)
        self.assertTrue(torch.equal(policy.apply_frame(frame_views, keep), keep))
        point_views = torch.ones(7, 6, dtype=torch.bool)
        offsets = torch.tensor([3, 5, 7])                        # 行0..2 帧0; 行3..4 帧1; 行5..6 帧2
        filtered = policy.apply_points(point_views, keep, offsets=offsets)
        expected = keep[torch.tensor([0, 0, 0, 1, 1, 2, 2])]
        self.assertTrue(torch.equal(filtered, expected))
        self.assertTrue(torch.equal(pc.apply_point_keep(point_views, keep, frame_ids=torch.tensor([0, 0, 0, 1, 1, 2, 2])),
                                    expected))
        # 相机选择读取过滤后的同一张表：若无视角选中则 -1
        self.assertEqual(pc.select_last_view(filtered).tolist(), [2, 2, 2, -1, -1, 3, 3])
        # 第三维视图张量（例如 [N,V,2] 坐标/有效位）也按同一 keep 过滤
        point_tensor = torch.ones(7, 6, 2, dtype=torch.bool)
        filtered3 = pc.apply_point_keep(point_tensor, keep, offsets=offsets)
        self.assertEqual(tuple(filtered3.shape), (7, 6, 2))
        self.assertTrue(torch.equal(filtered3[..., 0], expected))
        self.assertTrue(torch.equal(filtered3[..., 1], expected))
        frame_tensor = torch.ones(3, 6, 2, dtype=torch.bool)
        filtered_frame = pc.apply_frame_keep(frame_tensor, keep)
        self.assertTrue(torch.equal(filtered_frame[..., 0], keep))
        self.assertTrue(torch.equal(filtered_frame[..., 1], keep))
        # 推理 keep 全开时逐点掩码保持恒等
        identity = policy.apply_points(point_tensor, eval_keep[:3], frame_ids=torch.tensor([0, 0, 0, 1, 1, 2, 2]))
        self.assertTrue(torch.equal(identity, point_tensor))
        # stats 小例
        small = pc.camera_keep_statistics(keep)
        self.assertEqual(small["k_counts"], {0: 1, 1: 0, 2: 2, 3: 0, 4: 0, 5: 0, 6: 0})
        self.assertEqual(small["empty_frames"], 1)
        self.assertEqual(small["kept_views"], 4)
        with self.assertRaises(ValueError):
            pc.apply_point_keep(point_views, keep, frame_ids=torch.tensor([0, 0, 0, 1, 1, 2, 3]))


# ====================================================================== B3
def _b3_graph_case():
    coord = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.9],
                          [0.0, 0.0, 2.5], [0.0, 0.1, 0.0], [0.0, 0.0, -2.0], [0.5, 0.0, 0.0],
                          [0.5, 0.0, 0.0]])
    cell = torch.tensor([10, 11, 12, 13, 14, 10, 15, 21, 22])
    frame = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0])
    camera = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1])
    block = torch.tensor([0, 0, 1, 1, 2, 0, 2, 3, 3])
    visible = torch.ones(9, dtype=torch.bool)
    return coord, cell, frame, camera, visible, block


class NeighborDistillationTests(unittest.TestCase):
    def test_graph_builder_rules(self):
        coord, cell, frame, camera, visible, block = _b3_graph_case()
        graph = pc.build_neighbor_graph(coord, cell, frame, camera, visible, block)
        self.assertEqual(graph.anchor_rows.tolist(), [0, 1, 2, 3, 5])
        self.assertEqual(graph.block.tolist(), [0, 0, 1, 1, 0])
        self.assertEqual(graph.stats["anchors"], 5)
        self.assertEqual(graph.stats["pairs"], 13)
        self.assertEqual(graph.stats["candidates"], 9)
        self.assertEqual(graph.stats["groups"], 3)               # (帧0,相机0), (帧0,相机1), (帧1,相机0)
        row0 = 0                                                # 锚点行0
        self.assertEqual(graph.neighbor_rows[row0, :4].tolist(), [1, 2, 3, 6])
        self.assertEqual(graph.valid[row0].tolist(), [True, True, True, True, False, False, False, False])
        # 行4 距 2.5 m 排除；行5 同格排除；行6 恰在 2.0 m 闭区间内；不同帧/不同相机的近点不成为邻点
        self.assertNotIn(4, graph.neighbor_rows[row0][graph.valid[row0]].tolist())
        self.assertNotIn(5, graph.neighbor_rows[row0][graph.valid[row0]].tolist())
        self.assertNotIn(7, graph.neighbor_rows[row0][graph.valid[row0]].tolist())
        self.assertNotIn(8, graph.neighbor_rows[row0][graph.valid[row0]].tolist())
        # 行4（仅 1 个不同格邻点）与行6（仅 1 个）不够 min=2，不作为锚点
        self.assertNotIn(4, graph.anchor_rows.tolist())
        self.assertNotIn(6, graph.anchor_rows.tolist())
        # 行1 最近的两个不同格：格10 的最近点是行0（1.0 m < 行5 的 1.005 m），再到行2
        row1 = int((graph.anchor_rows == 1).nonzero(as_tuple=False).reshape(-1)[0])
        self.assertEqual(graph.neighbor_rows[row1][graph.valid[row1]].tolist(), [0, 2])
        # 每格只取最近一点：锚点行2 的格10 最近点是行5（1.4 m），不是行0（1.5 m）
        row2 = int((graph.anchor_rows == 2).nonzero(as_tuple=False).reshape(-1)[0])
        self.assertEqual(graph.neighbor_rows[row2][graph.valid[row2]].tolist(), [5, 1])
        # 可见掩码为假/相机无效/帧无效的点不进入候选池
        masked = visible.clone()
        masked[1] = False
        g2 = pc.build_neighbor_graph(coord, cell, frame, camera, masked, block)
        row0b = int((g2.anchor_rows == 0).nonzero(as_tuple=False).reshape(-1)[0])
        self.assertNotIn(1, g2.neighbor_rows[row0b][g2.valid[row0b]].tolist())
        self.assertEqual(g2.neighbor_rows[row0b][g2.valid[row0b]].tolist(), [2, 3, 6])
        # 邻点不要求块号：块号缺失的可见点仍可作为邻点，只是自己不能作为锚点（无法按块回报）
        block_missing = block.clone()
        block_missing[2] = -1
        g3 = pc.build_neighbor_graph(coord, cell, frame, camera, visible, block_missing)
        row0c = int((g3.anchor_rows == 0).nonzero(as_tuple=False).reshape(-1)[0])
        self.assertEqual(g3.neighbor_rows[row0c][g3.valid[row0c]].tolist(), [1, 2, 3, 6])
        self.assertNotIn(2, g3.anchor_rows.tolist())
        self.assertEqual(g3.anchor_rows.tolist(), [0, 1, 3, 5])
        # 全部不可见 → 空图
        empty = pc.build_neighbor_graph(coord, cell, frame, camera, torch.zeros(9, dtype=torch.bool), block)
        self.assertEqual(empty.anchor_rows.numel(), 0)
        self.assertEqual(tuple(empty.neighbor_rows.shape), (0, 8))
        with self.assertRaises(ValueError):
            pc.build_neighbor_graph(coord, cell, frame, camera, visible, block, max_neighbors=0)
        with self.assertRaises(ValueError):
            pc.build_neighbor_graph(coord, cell, frame, camera, visible, block, min_neighbors=9, max_neighbors=8)

    def test_max_eight_neighbors_and_uniqueness(self):
        # 锚点行0 + 10 个不同格的近邻（0.1..1.0 m）+ 1 个更近但不可见的点
        rows = 12
        coord = torch.zeros(rows, 3)
        for index in range(1, 11):
            coord[index, 0] = 0.1 * index
        coord[11, 0] = 0.05
        cell = torch.arange(rows, dtype=torch.long)
        cell[11] = 99
        frame = torch.zeros(rows, dtype=torch.long)
        camera = torch.zeros(rows, dtype=torch.long)
        visible = torch.ones(rows, dtype=torch.bool)
        visible[11] = False
        block = torch.zeros(rows, dtype=torch.long)
        graph = pc.build_neighbor_graph(coord, cell, frame, camera, visible, block)
        anchor_index = int((graph.anchor_rows == 0).nonzero(as_tuple=False).reshape(-1)[0])
        chosen = graph.neighbor_rows[anchor_index][graph.valid[anchor_index]].tolist()
        self.assertEqual(chosen, [1, 2, 3, 4, 5, 6, 7, 8])       # 最近 8 个不同格；行9/10 超上限，行11 不可见
        self.assertEqual(graph.valid[anchor_index].sum().item(), 8)
        self.assertEqual(len(set(chosen)), len(chosen))
        # 至多 8：所有锚点有效邻点数 ≤ 8
        self.assertLessEqual(int(graph.valid.sum(-1).max()), 8)

    @staticmethod
    def _manual_graph():
        anchor_rows = torch.tensor([0, 1, 2, 3])
        neighbor_rows = torch.tensor([[4, 5, 6], [4, 5, 7], [4, 6, 7], [5, 6, 7]])
        valid = torch.tensor([[True, True, True], [True, True, False],
                              [True, True, False], [True, True, True]])
        block = torch.tensor([0, 1, 1, 1])                       # 块0 1 个锚点；块1 3 个锚点 → 按块等权
        return pc.NeighborGraph(anchor_rows, neighbor_rows, valid, block), anchor_rows, neighbor_rows, valid

    @staticmethod
    def _manual_kl(layer, student, teacher, anchor_rows, neighbor_rows, valid, temperature=0.1):
        proj = layer.projection(student.float())
        s_norm = F.normalize(proj, dim=-1)
        t_norm = F.normalize(teacher.float(), dim=-1)
        s_cos = (s_norm[anchor_rows].unsqueeze(1) * s_norm[neighbor_rows]).sum(-1)
        t_cos = (t_norm[anchor_rows].unsqueeze(1) * t_norm[neighbor_rows]).sum(-1)
        log_p = F.log_softmax(s_cos.masked_fill(~valid, -1e9) / temperature, dim=-1)
        log_q = F.log_softmax(t_cos.masked_fill(~valid, -1e9) / temperature, dim=-1)
        per_anchor = (log_q.exp() * (log_q - log_p)).sum(-1)
        block0 = per_anchor[0]
        block1 = per_anchor[1:4].mean()
        return (block0 + block1) / 2.0

    def test_kl_manual_temperature_weight_and_block_average(self):
        torch.manual_seed(41)
        graph, anchor_rows, neighbor_rows, valid = self._manual_graph()
        student = torch.randn(8, 6)
        teacher = torch.randn(8, 5)
        layer = pc.NeighborDistributionDistillation(student_channels=6, projection_dim=4,
                                                    temperature=0.1, weight=0.1, enabled=True).train()
        self.assertEqual(layer.temperature, 0.1)
        self.assertEqual(layer.weight, 0.1)
        out = layer(student, teacher_features=teacher, graph=graph, return_parts=True)
        expected_kl = self._manual_kl(layer, student, teacher, anchor_rows, neighbor_rows, valid, 0.1)
        self.assertTrue(torch.allclose(out["kl"], expected_kl, atol=1e-6))
        self.assertTrue(torch.allclose(out["loss"], 0.1 * expected_kl, atol=1e-6))
        self.assertTrue(torch.allclose(out["weighted"], out["loss"], atol=1e-12))
        self.assertEqual(out["stats"]["anchors"], 4)
        self.assertEqual(out["stats"]["blocks"], 2)
        self.assertEqual(out["stats"]["pairs"], 10)
        self.assertAlmostEqual(out["stats"]["candidates_mean"], 10.0 / 4.0, places=6)
        self.assertEqual(out["stats"]["temperature"], 0.1)
        self.assertEqual(out["stats"]["weight"], 0.1)
        # 按原视觉块平均 ≠ 按锚点平均（块1 的 3 个锚点使简单均值不同）
        proj = layer.projection(student.float())
        s_norm = F.normalize(proj, dim=-1)
        t_norm = F.normalize(teacher.float(), dim=-1)
        s_cos = (s_norm[anchor_rows].unsqueeze(1) * s_norm[neighbor_rows]).sum(-1)
        t_cos = (t_norm[anchor_rows].unsqueeze(1) * t_norm[neighbor_rows]).sum(-1)
        lp = F.log_softmax(s_cos.masked_fill(~valid, -1e9) / 0.1, dim=-1)
        lq = F.log_softmax(t_cos.masked_fill(~valid, -1e9) / 0.1, dim=-1)
        per_anchor = (lq.exp() * (lq - lp)).sum(-1)
        self.assertFalse(torch.allclose(expected_kl, per_anchor.mean(), atol=1e-4))

        # 温度 0.1 真正进入 softmax：改成 0.5 后 KL 变化并与手算一致
        hot = pc.NeighborDistributionDistillation(student_channels=6, projection_dim=4,
                                                  temperature=0.5, weight=0.1, enabled=True).train()
        hot.load_state_dict(layer.state_dict())
        out_hot = hot(student, teacher_features=teacher, graph=graph, return_parts=True)
        expected_hot = self._manual_kl(hot, student, teacher, anchor_rows, neighbor_rows, valid, 0.5)
        self.assertTrue(torch.allclose(out_hot["kl"], expected_hot, atol=1e-6))
        self.assertFalse(torch.allclose(out_hot["kl"], out["kl"], atol=1e-4))
        # 权重 0.1：改变权重只缩放损失，不改变 KL
        hot.weight = 0.5
        out_w = hot(student, teacher_features=teacher, graph=graph, return_parts=True)
        self.assertTrue(torch.allclose(out_w["kl"], expected_hot, atol=1e-6))
        self.assertTrue(torch.allclose(out_w["loss"], 0.5 * expected_hot, atol=1e-6))
        self.assertFalse(torch.allclose(out_w["loss"], out_hot["loss"], atol=1e-4))
        with self.assertRaises(ValueError):
            pc.NeighborDistributionDistillation(6, temperature=0.0)
        with self.assertRaises(ValueError):
            pc.NeighborDistributionDistillation(6, weight=-0.1)

    def test_gradient_teacher_frozen_and_input_sensitivity(self):
        torch.manual_seed(42)
        coord, cell, frame, camera, visible, block = _b3_graph_case()
        graph = pc.build_neighbor_graph(coord, cell, frame, camera, visible, block)
        layer = pc.NeighborDistributionDistillation(student_channels=6, projection_dim=4, enabled=True).train()
        student = torch.randn(9, 6, requires_grad=True)
        teacher = torch.randn(9, 5, requires_grad=True)
        layer.zero_grad(set_to_none=True)
        out = layer(student, teacher_features=teacher, graph=graph, return_parts=True)
        loss = out["loss"]
        self.assertTrue(loss.requires_grad and loss.grad_fn is not None)
        self.assertGreater(float(out["kl"].detach()), 0.0)
        loss.backward()
        self.assertIsNone(teacher.grad)                           # 冻结教师：不回传
        self.assertIsNotNone(layer.projection.weight.grad)
        self.assertGreater(float(layer.projection.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(layer.projection.bias.grad.abs().sum()), 0.0)
        self.assertIsNotNone(student.grad)
        self.assertGreater(float(student.grad.abs().sum()), 0.0)
        # 真实换输入：换教师 / 换学生都会改变蒸馏损失
        with torch.no_grad():
            base = layer(student.detach(), teacher_features=teacher.detach(), graph=graph)
            changed_teacher = layer(student.detach(), teacher_features=teacher.detach() + 0.7, graph=graph)
            changed_student = layer((student.detach() + 0.7), teacher_features=teacher.detach(), graph=graph)
        self.assertFalse(torch.allclose(base, changed_teacher, atol=1e-6))
        self.assertFalse(torch.allclose(base, changed_student, atol=1e-6))

    def test_no_support_returns_connected_zero(self):
        layer = pc.NeighborDistributionDistillation(student_channels=6, projection_dim=4, enabled=True).train()
        student = torch.randn(5, 6, requires_grad=True)
        teacher = torch.randn(5, 7, requires_grad=True)
        empty_graph = pc.NeighborGraph(torch.zeros(0, dtype=torch.long),
                                       torch.zeros((0, 8), dtype=torch.long),
                                       torch.zeros((0, 8), dtype=torch.bool),
                                       torch.zeros(0, dtype=torch.long))
        layer.zero_grad(set_to_none=True)
        out = layer(student, teacher_features=teacher, graph=empty_graph, return_parts=True)
        self.assertEqual(float(out["loss"]), 0.0)
        self.assertEqual(float(out["kl"]), 0.0)
        self.assertTrue(out["loss"].requires_grad and out["loss"].grad_fn is not None)   # 连图零
        self.assertEqual(out["stats"]["reason"], "no_anchors")
        out["loss"].backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNotNone(layer.projection.weight.grad)
        self.assertEqual(float(layer.projection.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(layer.projection.bias.grad)
        self.assertEqual(float(layer.projection.bias.grad.abs().sum()), 0.0)

        # 有锚点但每锚点有效邻点仅 1 个（不足 min_neighbors=2）：同样无支持 → 连图零
        sparse_graph = pc.NeighborGraph(torch.tensor([0, 1]), torch.tensor([[2, 0], [3, 0]]),
                                        torch.tensor([[True, False], [True, False]]), torch.tensor([0, 1]))
        layer.zero_grad(set_to_none=True)
        student2 = torch.randn(4, 6, requires_grad=True)
        teacher2 = torch.randn(4, 5)
        out2 = layer(student2, teacher_features=teacher2, graph=sparse_graph, return_parts=True)
        self.assertEqual(float(out2["loss"]), 0.0)
        self.assertTrue(out2["loss"].requires_grad)
        self.assertEqual(out2["stats"]["reason"], "no_support")
        out2["loss"].backward()
        self.assertTrue(layer.projection.weight.grad is not None)
        self.assertEqual(float(layer.projection.weight.grad.abs().sum()), 0.0)

    def test_default_off_and_eval_removes_teacher_path(self):
        student = torch.randn(4, 6, requires_grad=True)
        disabled = pc.NeighborDistributionDistillation(6, enabled=False)
        off = disabled(student, teacher_features=None, graph=None)
        self.assertEqual(float(off), 0.0)
        self.assertTrue(off.requires_grad and off.grad_fn is not None)
        off_parts = disabled(student, teacher_features=None, graph=None, return_parts=True)
        self.assertEqual(off_parts["stats"]["reason"], "disabled")
        self.assertEqual(float(off_parts["loss"]), 0.0)

        enabled = pc.NeighborDistributionDistillation(6, projection_dim=4, enabled=True)
        graph, _, _, _ = self._manual_graph()
        enabled.train()
        enabled.eval()
        # 推理态不读取教师/图：即使传了非法对象也不报错、返回连图零
        out = enabled(student, teacher_features=object(), graph=object(), return_parts=True)
        self.assertEqual(float(out["loss"]), 0.0)
        self.assertTrue(out["loss"].requires_grad and out["loss"].grad_fn is not None)
        self.assertEqual(out["stats"]["reason"], "eval_no_teacher")
        teacher = torch.randn(8, 5, requires_grad=True)
        enabled.zero_grad(set_to_none=True)
        out2 = enabled(torch.randn(8, 6, requires_grad=True), teacher_features=teacher, graph=graph)
        self.assertEqual(float(out2.detach()), 0.0)
        out2.backward()
        self.assertIsNone(teacher.grad)
        # 回到训练态：教师路径恢复，非零分支生效
        enabled.train()
        loss = enabled(torch.randn(8, 6), teacher_features=teacher.detach(), graph=graph)
        self.assertGreater(float(loss.detach()), 0.0)
        with self.assertRaises(RuntimeError):
            enabled(torch.randn(8, 6), teacher_features=None, graph=graph)
        with self.assertRaises(RuntimeError):
            enabled(torch.randn(8, 6), teacher_features=teacher.detach(), graph=None)

    def test_graph_dict_input_matches_dataclass(self):
        torch.manual_seed(43)
        graph, anchor_rows, neighbor_rows, valid = self._manual_graph()
        layer = pc.NeighborDistributionDistillation(6, projection_dim=4, enabled=True).train()
        student = torch.randn(8, 6)
        teacher = torch.randn(8, 5)
        as_dict = {"anchor_rows": anchor_rows, "neighbor_rows": neighbor_rows, "valid": valid, "block": graph.block}
        out_obj = layer(student, teacher_features=teacher, graph=graph, return_parts=True)
        out_dict = layer(student, teacher_features=teacher, graph=as_dict, return_parts=True)
        self.assertTrue(torch.equal(out_obj["loss"], out_dict["loss"]))
        self.assertTrue(torch.equal(out_obj["kl"], out_dict["kl"]))
        self.assertTrue(torch.equal(out_obj["per_anchor_kl"], out_dict["per_anchor_kl"]))


# ====================================================================== 优化器与全组合
class OptimizerEnumerationTests(unittest.TestCase):
    def _full_conditions(self):
        torch.manual_seed(51)
        config = pc.PointConditionsConfig.from_names(["F05a-Z", "F05a-G", "P10c", "C0", "D2", "F07a", "B3"])
        conds = pc.PointConditions(
            config,
            parent_child={
                "20_10": dict(child_channels=5, out_channels=6, grid_width=0.10, state_channels=6),
                "10_5": dict(child_channels=5, out_channels=4, grid_width=0.05, state_channels=4, hidden=8),
            },
            origin=dict(rep_channels=8, classes=4, hidden=6, grid=0.05),
            dual_gate=dict(hidden=4),
            distillation=dict(student_channels=6, projection_dim=4),
            seed=7,
        )
        return conds

    def test_all_new_parameters_enumerated_and_updated_by_optimizer(self):
        torch.manual_seed(52)
        conds = self._full_conditions()
        self.assertEqual(conds.enabled_names, list(pc.CONDITION_FLAGS))
        params = list(conds.parameters())
        names = [name for name, _ in conds.named_parameters()]
        self.assertGreater(len(params), 0)
        self.assertEqual(len(conds.trainable_parameters()), len(params))
        expected_names = [
            "p10c_heads.20_10.detail.weight", "p10c_heads.20_10.detail.bias", "p10c_heads.20_10.gate.weight",
            "p10c_heads.10_5.detail.weight", "p10c_heads.10_5.gate.bias",
            "c0_head.projection.weight", "c0_head.projection.bias", "c0_head.trunk.0.weight",
            "d2_gate.reliability.2.weight", "d2_gate.reliability.2.bias",
            "d2_gate.demand.0.weight", "d2_gate.demand.2.weight",
            "b3_head.projection.weight", "b3_head.projection.bias",
        ]
        for name in expected_names:
            self.assertIn(name, names)
        optimizer = torch.optim.AdamW(conds.parameters(), lr=1e-2, weight_decay=0.0)
        optimizer_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        self.assertEqual(optimizer_ids, {id(parameter) for parameter in params})
        # 零初始化末层也有梯度（首步即可被 AdamW 更新）
        before = {name: parameter.detach().clone() for name, parameter in conds.named_parameters()}

        def dummy_loss():
            optimizer.zero_grad(set_to_none=True)
            # P10c 两级（同一批输入形状可复用；隐藏宽度不同各自适配）
            inverse = torch.tensor([0, 0, 1, 1, 2, 0, 0])
            offsets = torch.tensor([5, 7])
            feat = torch.randn(7, 5)
            coord = torch.randn(7, 3) * 0.05
            state6 = torch.randn(7, 6)
            state4 = torch.randn(7, 4)
            loss = conds.p10c_residual("20_10", feat, coord, offsets, inverse, state6).sum()
            loss = loss + conds.p10c_residual("10_5", feat, coord, offsets, inverse, state4).sum()
            # C0
            rep_index, o_coord, o_strength, rep_feature, base = _c0_case()
            rec = conds.c0_recover(base, rep_feature, o_coord, o_strength, rep_index)
            loss = loss + rec["residual"].sum()
            # D2
            rel = torch.randn(6, 4)
            dem = torch.randn(6, 4)
            base_gate = torch.rand(6, 1) * 0.2 + 0.4
            sup = torch.tensor([True, True, True, True, False, False])
            gate_parts = conds.d2_gate_fn(rel, dem, base_gate, sup, return_parts=True)
            loss = loss + gate_parts["gate"].sum()
            # B3
            coord, cell, frame, camera, visible, block = _b3_graph_case()
            graph = pc.build_neighbor_graph(coord, cell, frame, camera, visible, block)
            student = torch.randn(9, 6)
            teacher = torch.randn(9, 5)
            b3_parts = conds.b3_loss(student, teacher_features=teacher, graph=graph, return_parts=True)
            self.assertEqual(b3_parts["stats"]["reason"], "ok")
            loss = loss + b3_parts["loss"]
            return loss

        loss = dummy_loss()
        self.assertTrue(bool(torch.isfinite(loss.detach())))
        loss.backward()
        for name, parameter in conds.named_parameters():
            self.assertIsNotNone(parameter.grad, msg=f"{name} 没有进入反向图/优化器")
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), msg=name)
        # 首步非零梯度：P10c 末投影、C0 末投影、D2 两路末层、B3 投影
        for name in ("p10c_heads.20_10.detail.weight", "p10c_heads.10_5.detail.weight",
                     "c0_head.projection.weight", "c0_head.projection.bias",
                     "d2_gate.reliability.2.weight", "d2_gate.demand.2.weight",
                     "b3_head.projection.weight"):
            grad = dict(conds.named_parameters())[name].grad
            self.assertGreater(float(grad.abs().sum()), 0.0, msg=name)
        optimizer.step()
        changed_first = {name for name, parameter in conds.named_parameters()
                         if not torch.equal(parameter.detach(), before[name])}
        for name in ("p10c_heads.20_10.detail.weight", "p10c_heads.10_5.detail.weight",
                     "c0_head.projection.weight", "c0_head.projection.bias",
                     "d2_gate.reliability.2.weight", "d2_gate.demand.2.weight",
                     "b3_head.projection.weight", "b3_head.projection.bias"):
            self.assertIn(name, changed_first, msg=f"{name} 未被 optimizer 更新")
        # 第二步：零初始化末层已非零，上游门/前层也收到非零梯度并被更新
        before2 = {name: parameter.detach().clone() for name, parameter in conds.named_parameters()}
        loss2 = dummy_loss()
        loss2.backward()
        optimizer.step()
        changed_second = {name for name, parameter in conds.named_parameters()
                          if not torch.equal(parameter.detach(), before2[name])}
        for name in names:
            self.assertIn(name, changed_second, msg=f"{name} 第二步仍未被更新（可能未入优化器/无梯度）")

    def test_container_proxies_use_configured_flags(self):
        conds = self._full_conditions()
        self.assertTrue(conds.f05a_z and conds.f05a_g and conds.p10c and conds.c0 and conds.d2 and conds.f07a and conds.b3)
        feats = [torch.randn(3, 4, requires_grad=True) for _ in range(4)]
        cut = conds.cut_point_features(feats)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(feats, cut)))
        self.assertTrue(all(not tensor.requires_grad for tensor in cut))   # F05a-G 生效
        legal = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
        depth = torch.tensor([[10.0, 10.0], [10.0, 0.0]])
        gap = torch.tensor([[0.1, 0.9], [0.1, 0.0]])
        supported = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
        decision = conds.depth_decision(legal, depth, gap, supported)
        self.assertTrue(decision.enabled)
        self.assertFalse(bool(decision.write_views[0, 1]))
        keep = conds.camera_keep(0, list(range(5)), training=True)
        self.assertEqual(tuple(keep.shape), (5, 6))
        self.assertLess(int(keep.sum()), 30)
        self.assertTrue(bool(conds.camera_keep(0, list(range(5)), training=False).all()))   # 推理不掉线


if __name__ == "__main__":
    unittest.main(verbosity=2)
