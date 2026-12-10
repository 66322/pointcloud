"""迁移期一致性守卫：B18 隔离注入复制品 vs 旧实现（迁移完成后本文件移除）。"""
from torch import nn

from experiments.robustness.quality_conflict_and_missing import isolated_injection as new
from pointcloud_lab import validity as live

TREATMENTS = (None, "point_gate", "missing_token")


class _Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.reduce = "max"

    def forward(self, point):  # pragma: no cover
        return point


class _Unpool(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(8, 8))
        self.traceable = False

    def forward(self, point):  # pragma: no cover
        return point


class _Api:
    SerializedPooling = _Pool
    SerializedUnpooling = _Unpool


class _Backbone(nn.Module):
    def __init__(self, stages=4):
        super().__init__()
        self.pools = nn.ModuleList([_Pool() for _ in range(stages)])
        self.dec = nn.Module()
        for i in range(stages):
            setattr(self.dec, f"stage{i}", _Unpool())


class _Model(nn.Module):
    def __init__(self, stages=4):
        super().__init__()
        self.backbone = _Backbone(stages)


def _observe(install, treatment):
    model = _Model()
    install(model, _Api(), treatment=treatment)
    pools = [(hasattr(p, "lab_original_forward"), type(p.forward).__name__) for p in model.backbone.pools]
    unpool_gate = [hasattr(u, "lab_point_gate") for u in model.backbone.dec.modules() if isinstance(u, _Unpool)]
    unpool_token = [hasattr(u, "lab_missing_token") for u in model.backbone.dec.modules() if isinstance(u, _Unpool)]
    return pools, unpool_gate, unpool_token


def test_isolated_injection_matches_for_every_treatment():
    for treatment in TREATMENTS:
        assert _observe(new.install_isolated_injection, treatment) == \
               _observe(live.install_isolated_injection, treatment), treatment


def test_stage_count_validation_matches():
    outcomes = []
    for module in (new, live):
        try:
            module.install_isolated_injection(_Model(stages=3), _Api(), treatment=None)
            outcomes.append("ok")
        except ValueError as error:
            outcomes.append(("error", str(error)))
    assert outcomes[0] == outcomes[1]
