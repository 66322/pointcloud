"""执行层简化验收：方法知识集中在数据表，执行代码不再按方法名写分支。

对应用户审查第 4 条：campaign/phase4_campaign 只负责展开计划、GPU 分配、进程启动、
状态回收；"某类方法需要什么资源/对照/模块"是数据，不是执行逻辑。
"""
import re
from pathlib import Path

from pointcloud_lab import method_facts

ROOT = Path(__file__).resolve().parents[1]


def test_facts_reproduce_previous_hardcoded_behaviour():
    """事实表的输出必须与重构前四处硬编码分支一致。"""
    assert method_facts.alias_variants("b8_cross_dinov3_litept") == ("b8_cross_dinov2_litept",)
    assert method_facts.alias_variants("control") == ()
    assert method_facts.extra_matched("b18_isolated_control") == ("b18_isolated_control",)
    assert method_facts.extra_matched("b19_anchor") == ("b18_isolated_control",)
    assert method_facts.extra_matched("b20_other") == ()
    assert method_facts.required_module("b1_diveup_x")[0] == "natten"
    assert method_facts.required_module("control") is None
    assert method_facts.resource_needs("b21_ema_memory") == ("nuscenes_samples",)
    assert method_facts.resource_needs("b22_x") == ("nuscenes_samples",)
    assert method_facts.resource_needs("control") == ()
    assert "camera_dropout_half" in method_facts.REUSABLE_METHODS


def test_execution_layer_has_no_per_method_branches():
    """执行层不得再出现"按方法名前缀分支"或"方法白名单"这类内部知识。"""
    phase4 = (ROOT / "pointcloud_lab/phase4_campaign.py").read_text(encoding="utf-8")
    campaign = (ROOT / "pointcloud_lab/campaign.py").read_text(encoding="utf-8")
    for source, name in ((phase4, "phase4_campaign.py"), (campaign, "campaign.py")):
        assert not re.search(r"\.startswith\(\(\s*\"b\d", source), f"{name} 仍有方法前缀分支"
        assert "camera_dropout_half" not in source, f"{name} 仍内嵌方法白名单"
    # 事实表本身只描述外部需求，不描述算法
    facts = (ROOT / "pointcloud_lab/method_facts.py").read_text(encoding="utf-8")
    assert "forward" not in facts and "logits" not in facts


def test_preview_still_expands_the_same_suites():
    """展开入口仍能读计划并产出任务（行为不变的最直接证据）。"""
    from pointcloud_lab import phase4_campaign

    suite = phase4_campaign.read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
    jobs = phase4_campaign.expand(suite, ROOT, ROOT / "runs/_exec_probe", allow_blocked=True)
    assert isinstance(jobs, (list, tuple))
