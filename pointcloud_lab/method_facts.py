"""方法事实表：执行层需要的"这个方法要什么"的**数据**，不是框架。

执行层（``phase4_campaign.py``）不再按方法名前缀写分支；所有"某类方法需要额外资源 /
别名 / 额外对照"的事实集中在这里。新增实验时，如果它的方法需要额外资源或对照别名，
在本文件加一行即可，不需要改动执行逻辑。

每条事实都只描述**外部需求**，不描述方法内部算法；算法属于各实验目录。
"""
# (前缀, 替换前, 替换后)：搜索计划时把同一方法的另一种骨干命名也纳入匹配
CONTROL_ALIASES = (("b8_cross_", "dinov3", "dinov2"),)

# 前缀 -> 必须一并纳入的直接对照方法（候选与对照成对出现，避免只跑一半）
EXTRA_MATCHED = {
    "b18_": ("b18_isolated_control",),
    "b19_": ("b18_isolated_control",),
}

# 前缀 -> (Python 模块, 缺失原因)：运行前必须可导入的第三方扩展
REQUIRED_MODULES = {
    "b1_diveup_": ("natten", "需要与实际 PyTorch/CUDA 匹配的 NATTEN"),
}

# 前缀 -> 额外需要的路径资源（paths.local.json 里的键）
RESOURCE_NEEDS = {
    "b21_": ("nuscenes_samples",),
    "b22_": ("nuscenes_samples",),
}


# 实现自上一轮 campaign 起未发生变化、可以安全复用旧结果的对照/条件方法。
# 这是"历史事实"，不是执行规则；新增可复用方法时在这里加名字。
REUSABLE_METHODS = frozenset({
    "control", "mean", "bilinear", "camera_dropout", "whole_camera_dropout",
    "camera_dropout_half", "uniform_camera_dropout",
})


# 运行时不匹配（代码快照不同）也允许复用的历史方法：它们的实现自旧 campaign 起未变。
LEGACY_REUSABLE_METHODS = frozenset({
    "control", "mean", "bilinear", "camera_dropout", "whole_camera_dropout", "gate",
    "center_select", "local_attention", "camera_dropout_half", "uniform_camera_dropout",
})


def alias_variants(method):
    """同一方法的其它骨干命名（用于计划匹配），不改变实际执行的方法名。"""
    if not method:
        return ()
    return tuple(method.replace(before, after) for prefix, before, after in CONTROL_ALIASES
                 if method.startswith(prefix))


def extra_matched(method):
    """该方法必须一并纳入匹配的对照方法。"""
    if not method:
        return ()
    return tuple(name for prefix, names in EXTRA_MATCHED.items()
                 if method.startswith(prefix) for name in names)


def required_module(method):
    """(模块名, 缺失原因)；不需要额外模块时返回 None。"""
    for prefix, need in REQUIRED_MODULES.items():
        if method and method.startswith(prefix):
            return need
    return None


def resource_needs(method):
    """该方法额外需要的路径资源键。"""
    if not method:
        return ()
    return tuple(key for prefix, keys in RESOURCE_NEEDS.items()
                 if method.startswith(prefix) for key in keys)
