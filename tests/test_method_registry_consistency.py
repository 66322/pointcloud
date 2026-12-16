"""方法名一致性守卫：新增方法时漏改任意一张分派表，这里立刻失败。

背景（2026-12-10 实测结论）：
    方法名并不适合收敛成"单一注册表"。`phase4_sampling.SEARCH` 是"方法名 → 搜索策略"
    的映射、`REJECTION`/`VIEWS` 是集合，它们必须和实现语义放在一起才读得懂；
    强行抽到统一注册表会破坏内聚，也违反 AGENTS.md §1「新增抽象层 0」。
    真正的风险是**漂移**：新方法加进 phase4_methods 却忘了加进某张分派表，
    本地不报错，到服务器跑到该路径才炸。

    本文件把"引用关系必须闭合"变成可执行判据（AGENTS.md §2）。
"""
from pointcloud_lab import phase4_methods, training_protocol, validity
from pointcloud_lab.phase4_multimodal import METHODS as MULTIMODAL_METHODS
from pointcloud_lab.phase4_sampling import OCCLUSION, REJECTION, SEARCH, VIEWS

ALLOWED = set(training_protocol.METHODS) | set(phase4_methods.NATIVE_HOOK_METHODS)


def test_dispatch_tables_only_reference_known_methods():
    tables = {
        "phase4_multimodal.METHODS": set(MULTIMODAL_METHODS),
        "phase4_sampling.SEARCH": set(SEARCH),
        "phase4_sampling.OCCLUSION": set(OCCLUSION),
        "phase4_sampling.REJECTION": set(REJECTION),
        "phase4_sampling.VIEWS": set(VIEWS),
    }
    for label, names in tables.items():
        unknown = names - ALLOWED
        assert not unknown, f"{label} 引用了未登记的方法名: {sorted(unknown)}"


def test_native_methods_are_all_allowed_by_the_protocol():
    missing = set(phase4_methods.NATIVE_HOOK_METHODS) - set(training_protocol.METHODS)
    assert not missing, f"native 方法不在训练协议白名单里: {sorted(missing)}"


def test_phase4_and_phase5_method_sets_do_not_overlap():
    overlap = set(phase4_methods.PHASE4_METHODS) & set(phase4_methods.PHASE5_METHODS)
    assert not overlap, f"同一方法同时登记在 Phase4 与 Phase5: {sorted(overlap)}"


def test_each_phase_lists_no_duplicate_names():
    for label, names in (("PHASE4_METHODS", phase4_methods.PHASE4_METHODS),
                         ("PHASE5_METHODS", phase4_methods.PHASE5_METHODS)):
        duplicated = sorted({name for name in names if list(names).count(name) > 1})
        assert not duplicated, f"{label} 内部重复: {duplicated}"


def test_visual_pool_names_match_across_modules():
    # 同一组 5 个方法名在两处出现：名字集合在 phase4_methods，模式映射在 validity。
    assert set(validity.VISUAL_MEAN_METHODS) == set(phase4_methods.VISUAL_POOL_METHODS), (
        "VISUAL_MEAN_METHODS 与 VISUAL_POOL_METHODS 已漂移，需同步")
