"""计划展开的任务 ID 集合锁定（阶段五 B 方案的验收依据）。

背景：编排合并选 B —— 保留调度原语（GPU 锁/复用/续跑/进程收养），只去掉 deps 语义，
`phase4_campaign.expand()` / `proposal_queue.schedule()` / `campaign.make_jobs()` 都退化为
「计划 → 任务列表」。因此**计划展开出的任务 ID 集合与依赖边必须与重构前完全一致**。

`tests/golden/expansion_ids.json` 是重构前的基线（7 个计划 / 1080 个任务），
记录每个任务的 `[id, 依赖, kind]`。任何改动导致 ID 增删、改名或依赖变化，本测试立即失败。

**扁平形态**（`deps: []`）的判据也在本文件：phase5 套件的任务全部零依赖 ——
证明"新计划不需要 DAG 也能派发"。
"""
import json
from pathlib import Path

import pytest

from pointcloud_lab import campaign, phase4_campaign, proposal_queue

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests/golden/expansion_ids.json"
OUT = ROOT / "runs/_expansion_ids_probe"


def rows_of(jobs):
    pairs = jobs.items() if isinstance(jobs, dict) else ((job["id"], job) for job in jobs)
    return sorted([[str(key), sorted(map(str, job.get("dependencies") or ())), str(job.get("kind"))]
                   for key, job in pairs])


def expand_plan(name):
    """按计划名前缀分派到对应的展开入口。"""
    if name.startswith("suite:"):
        suite = json.loads((ROOT / f"configs/training/{name[6:]}.json").read_text(encoding="utf-8"))
        _, jobs, _ = phase4_campaign.expand(suite, ROOT, OUT)
        return rows_of(jobs)
    if name.startswith("proposal:"):
        plan = json.loads((ROOT / f"configs/training/{name[9:]}.json").read_text(encoding="utf-8"))
        _, jobs = proposal_queue.schedule(plan, OUT)
        return rows_of(jobs)
    if name.startswith("queue:"):
        plan = json.loads((ROOT / f"configs/training/{name[6:]}.json").read_text(encoding="utf-8"))
        return rows_of(campaign.make_jobs(campaign.validate_plan(plan), OUT))
    raise AssertionError(f"未知计划前缀: {name}")


@pytest.fixture(scope="module")
def baseline():
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def test_every_registered_plan_is_covered(baseline):
    assert len(baseline) == 7, sorted(baseline)
    assert sum(len(rows) for rows in baseline.values()) == 1080


@pytest.mark.parametrize("name", [
    "suite:phase4_b1_b25_suite",
    "suite:phase5_heterogeneous_suite",
    "proposal:proposal_mixed_14",
    "proposal:proposal_alignment_pilot",
    "proposal:proposal_camera_calibration_2ep",
    "queue:fusion_with_legacy_10ep",
    "queue:multi_route_queue",
])
def test_task_id_set_is_unchanged(name, baseline):
    current = expand_plan(name)
    expected = baseline[name]
    assert len(current) == len(expected), f"{name}: 任务数 {len(current)} != {len(expected)}"
    current_ids = {row[0] for row in current}
    expected_ids = {row[0] for row in expected}
    missing = sorted(expected_ids - current_ids)
    added = sorted(current_ids - expected_ids)
    assert not missing, f"{name}: 丢失任务 {missing[:10]}"
    assert not added, f"{name}: 新增任务 {added[:10]}"
    assert current == expected, f"{name}: 依赖边或 kind 变化"


def test_no_duplicate_task_ids(baseline):
    for name, rows in baseline.items():
        ids = [row[0] for row in rows]
        assert len(ids) == len(set(ids)), name


def test_flat_plan_needs_no_dependency_edges(baseline):
    """B 方案判据：扁平计划（phase5 套件）的全部任务依赖为空，可直接派发。"""
    rows = baseline["suite:phase5_heterogeneous_suite"]
    assert rows and all(not row[1] for row in rows), [row for row in rows if row[1]]
