"""GPU-0 queue tests. Set GPU0_OLD_CHECKOUT for the pinned-dispatcher integration test."""
from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import gpu0_preflight as pre
from scripts import gpu0_supplement as s


def task(tid, outputs=None, command="train"):
    return dict(id=tid, command=command, expected_outputs=outputs or [f"{{RUN_ROOT}}/{tid}/completion.json"],
                preflight_checks=[], depends_on=[])


def master():
    s6 = task(s.S6, ["s6/completion.json", "s6/eval/zero_cam/status.json", "s6/eval/only_front/status.json"],
              "train && train --eval-only --condition only_front && train --eval-only --condition zero_cam")
    tasks = [*(task(t) for t in sorted(s.FINISHED)), task(s.PREP), task("S3_02_test"), s6,
             task("S6_04_test", ["one", "ten"], "train 1 && train 10"),
             dict(task("S7"), conditional=True)]
    return dict(queue_id=s.QUEUE_ID, tasks=tasks)


def queue(tmp_path, ready=()):
    rows = {t["id"]: dict(status="pending") for t in master()["tasks"]}
    rows[s.S6]["status"] = "running"
    rows[s.PREP].update(status="skipped_preflight", reason="sam missing")
    rows["S3_02_test"].update(status="skipped_dependency", reason="no cache")
    return SimpleNamespace(state=dict(queue_id=s.QUEUE_ID, gpu_id=0, tasks=rows), run_root=tmp_path,
                           outputs_ready=lambda t: t["id"] in s.FINISHED or set(t["expected_outputs"]) <= set(ready))


def test_plan_deduplicates_and_does_not_edit_live_state(tmp_path):
    q = queue(tmp_path, ["one"])
    before = copy.deepcopy(q.state)
    plan = s.make_plan(master(), s.ROOT, "codex-sha", q)
    assert q.state == before
    assert not plan["issues"] and set(plan["reused"]) == s.FINISHED
    tasks = plan["tasks"]
    assert tasks[0]["id"] == s.S6 and "--resume" in tasks[0]["command"]
    assert tasks[-1]["command"] == "train 10"
    assert all(t["id"] != "S7" for t in tasks)
    assert [j["id"] for j in tasks[1:5]] == [f"E02P_{n}_50ep" for n in s.VARIANTS]
    for job in tasks[1:5]:
        assert job["source_commit"] == "codex-sha" and Path(job["cwd"]) == s.ROOT / "full_training"
        assert "--weight" not in job["command"] and "sam2_cache" not in job["preflight_checks"]
        assert Path(job["config"]).is_file()
    state = s.transition(q.state, plan, tmp_path / "plan.json")
    for tid in (s.PREP, "S3_02_test"):
        assert state["tasks"][tid]["status"] == "pending"
        assert state["tasks"][tid]["previous_skip"]["reason"]


@pytest.mark.parametrize("status", ["running", "completed"])
def test_only_missing_camera_eval_and_no_retraining(tmp_path, status):
    done = ["s6/completion.json", "s6/eval/only_front/status.json"]
    q = queue(tmp_path, done)
    q.state["tasks"][s.S6]["status"] = status
    plan = s.make_plan(master(), s.ROOT, "codex", q)
    assert not plan["issues"]
    assert plan["tasks"][0]["command"] == "train --eval-only --condition zero_cam"
    s.transition(q.state, plan, tmp_path / "plan.json")
    done.append("s6/eval/zero_cam/status.json")
    second = s.make_plan(master(), s.ROOT, "codex", q)
    assert s.S6 in second["reused"] and second["tasks"][0]["id"].startswith("E02P_ab1")


def test_reopen_official_only_unfinished_steps(tmp_path):
    q = queue(tmp_path, ["a", "train1", "eval1", "r/lin/metrics.csv"])
    data = master()
    data["tasks"] += [
        task("S2_03_test", ["a", "b"], "author && train"),
        task("S2_04_test", ["audit", "train1", "eval1", "train2", "eval2"],
             "train1 && train2 && eval1 && eval2 && audit"),
        task("S2_05_test", ["r/lin/metrics.csv", "r/ft/metrics.csv"], "for st in lin ft; do train; done"),
    ]
    for t in data["tasks"][-3:]:
        q.state["tasks"][t["id"]] = dict(status="skipped_failed", attempts=1, reason="exit 1")
    plan = s.make_plan(data, s.ROOT, "codex", q)
    assert [t["command"] for t in plan["tasks"][-3:]] == [
        "train", "train2 && eval2 && audit", "for st in ft; do train; done"]
    s.transition(q.state, plan, tmp_path / "plan.json")
    assert q.state["tasks"]["S2_05_test"]["status"] == "pending"
    assert q.state["tasks"]["S2_05_test"]["attempts"] == 1


def test_missing_state_or_inconsistent_completed_data(tmp_path):
    with pytest.raises(ValueError, match="原队列状态"):
        s.require_state(tmp_path, master())
    q = queue(tmp_path)
    q.state["tasks"][s.S6]["status"] = "completed"
    plan = s.make_plan(master(), s.ROOT, "codex", q)
    assert plan["issues"] and s.S6 not in [t["id"] for t in plan["tasks"]]


def test_cpu_checks_never_dispatch_or_write_state(tmp_path, monkeypatch):
    q = queue(tmp_path)
    q.paths, q.base_env, q.python_bin = {}, {"CUDA_VISIBLE_DEVICES": ""}, sys.executable
    q.check_task_preflight = Mock(return_value=(True, "passed"))
    plan = dict(tasks=s.plus_tasks(s.ROOT, "codex"), issues=[])
    before = copy.deepcopy(q.state)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    child = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(pre.subprocess, "run", child)
    assert pre.cpu_checks(q, plan) == 0
    assert before == q.state and not list(tmp_path.iterdir())
    assert child.call_count == 4
    for call in child.call_args_list:
        assert call.args[0][-1] == "--self-check" and call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_sam_wait_still_checks_dino(tmp_path, monkeypatch):
    q = queue(tmp_path)
    q.paths, q.base_env = {}, {"CUDA_VISIBLE_DEVICES": ""}
    q.check_task_preflight = Mock(return_value=(False, "dino missing"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(pre, "check_sam", lambda *_: None)
    t = dict(task("S3_02_test"), preflight_checks=["dino_cache", "sam2_cache"])
    assert pre.cpu_checks(q, dict(tasks=[task(s.PREP), t], issues=[])) == 1
    assert q.check_task_preflight.call_args.args[0]["preflight_checks"] == ["dino_cache"]


def test_gpu_probes_isolated_and_no_warmstart(tmp_path, monkeypatch):
    q = queue(tmp_path)
    folder = tmp_path / "probe"
    folder.mkdir()
    q.python_bin, q.paths_file = sys.executable, tmp_path / "paths.json"
    q.base_env, q.placeholders = {"CUDA_VISIBLE_DEVICES": "0"}, {"FULL_TRAINING": str(s.ROOT)}
    q._require_idle_gpu = Mock()
    jobs = s.plus_tasks(s.ROOT, "codex")
    def execute(args, **kwargs):
        assert "--weight" not in args
        out = Path(args[args.index("--out") + 1])
        assert out.parent == folder
        out.mkdir()
        if "--probe-batch" in args:
            (out / "status.json").write_text(json.dumps(dict(experiment_id=jobs[-1]["id"], status="probe_passed", updates=3)))
        else:
            assert args[args.index("--max-frames") + 1] == "1"
            (out / "probe").mkdir()
            (out / "probe/manifest.json").write_text(json.dumps(dict(num_frames=1, full_split=False, total_extracted_regions=2)))
    monkeypatch.setattr(s.subprocess, "run", execute)
    s.gpu_probes(q, dict(tasks=jobs + [task(s.PREP)]), folder)
    assert q._require_idle_gpu.call_count == 2
    assert list(tmp_path.iterdir()) == [folder]


def test_run_guard_must_pass_checks_and_probes_before_handoff(tmp_path, monkeypatch):
    class Base:
        def gpu_guard(self):
            return contextlib.nullcontext()
    q = s.controller_class(SimpleNamespace(GPU0SequentialQueue=Base))()
    q.original, q.run_root = dict(master(), old_checkout="old"), tmp_path
    q.base_env, q.paths_file, q.python_bin = {}, tmp_path / "configs/paths.local.json", sys.executable
    (tmp_path / "queue_state.json").write_text(json.dumps(queue(tmp_path).state))
    monkeypatch.setattr(s, "active_processes", lambda *_: [])
    monkeypatch.setattr(s, "git_sha", lambda *_: "sha")
    monkeypatch.setattr(s, "make_plan", lambda *_: dict(issues=[], tasks=[task(s.PREP)]))
    child = Mock(side_effect=subprocess.CalledProcessError(1, "check"))
    monkeypatch.setattr(s.subprocess, "run", child)
    probe = Mock(side_effect=RuntimeError("sam2 failed"))
    monkeypatch.setattr(s, "gpu_probes", probe)
    with pytest.raises(subprocess.CalledProcessError), q.gpu_guard():
        pytest.fail("should not dispatch")
    assert not probe.called and q.handoff is None
    child.side_effect = None
    with pytest.raises(RuntimeError, match="sam2 failed"), q.gpu_guard():
        pytest.fail("should not dispatch")
    assert q.handoff is None and child.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_checkpoint_inspection_rejects_missing_or_mismatched_ema(tmp_path):
    import torch
    import numpy as np

    cfg = dict(id="E6_1", protocol=dict(batch_size=12, epochs=50))
    (tmp_path / "model").mkdir()
    with pytest.raises(FileNotFoundError):
        pre.inspect_resume(tmp_path, cfg)
    (tmp_path / "telemetry").mkdir()
    for path in ("epochs.csv", "telemetry/val_slices_epochs.csv"):
        (tmp_path / path).write_text("epoch\n1\n")
    (tmp_path / "run_config.json").write_text(json.dumps(dict(config=cfg, scenes=["a"], train_frames=24)))
    np.savez(tmp_path / "scene_confusion.npz", epoch_001=np.zeros((1, 16, 16)))
    ckpt = dict(experiment_id=cfg["id"], epoch=1, state_dict={"a": 1})
    torch.save(ckpt, tmp_path / "model/model_best.pth")
    ckpt.update(config=cfg, total_steps=100, train_scenes=["a"], best_epoch=1, updates=2, optimizer={"a": 1},
                scheduler={"a": 1}, epoch_row=[1], slice_row=[1], ema={"teacher": {"a": 1}},
                rng=1, cuda_rng=1, python_rng=1, numpy_rng=1)
    torch.save(ckpt, tmp_path / "model/model_resume.pth")
    pre.inspect_resume(tmp_path, cfg)
    ckpt["ema"] = {}
    torch.save(ckpt, tmp_path / "model/model_resume.pth")
    with pytest.raises(ValueError):
        pre.inspect_resume(tmp_path, cfg)


@pytest.mark.skipif(not os.environ.get("GPU0_OLD_CHECKOUT"), reason="requires old 46c1370 worktree")
def test_cli_with_real_old_dispatcher(tmp_path):
    import numpy as np

    old = Path(os.environ["GPU0_OLD_CHECKOUT"])
    data = s.read(old / "configs/training/gemini_gpu0_master_queue_20261227.json")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/paths.local.json").write_text("{}")
    rows = {t["id"]: dict(status="pending") for t in data["tasks"]}
    rows[s.S6]["status"] = "running"
    for t in data["tasks"]:
        if t["id"] not in s.FINISHED | {s.S6}:
            continue
        args = t["command"].split()
        cfg = s.read(old / "full_training" / args[args.index("--config") + 1])
        out = tmp_path / Path(t["expected_outputs"][0]).parent.name
        (out / "model").mkdir(parents=True)
        (out / "model/model_best.pth").write_bytes(b"test")
        (out / "completion.json").write_text(json.dumps(dict(
            status="completed", config=cfg, experiment_id=cfg["id"], best_epoch=1, epochs_completed=50, total_updates=1)))
        for cond in (["clean", "only_front"] if t["id"] == s.S6 else ["clean"]):
            dest = out / "eval" / cond
            dest.mkdir(parents=True)
            metrics = dict(frames=6019, labelled_points=150248550, origin_miou=75)
            (dest / "status.json").write_text(json.dumps(dict(status="completed", origin_miou=75)))
            (dest / "summary.json").write_text(json.dumps(dict(experiment_id=cfg["id"], metrics=metrics, condition=cond, tta=1)))
            mat = np.zeros((150, 16, 16), dtype=np.int64)
            mat[0, 0, 0] = metrics["labelled_points"]
            np.savez(dest / "confusion_matrices.npz", scenes=np.arange(150), scene_confusion=mat, overall_confusion=mat.sum(0))
    state = tmp_path / "queue_state.json"
    initial = json.dumps(dict(queue_id=s.QUEUE_ID, gpu_id=0, tasks=rows))
    state.write_text(initial)
    cmd = [sys.executable, "-B", str(s.ROOT / "scripts/gpu0_supplement.py"), "plan", "--project",
           str(tmp_path), "--old", str(old), "--run-root", str(tmp_path)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                            env=dict(os.environ, PYTHONUTF8="1"))
    assert result.returncode == 0, result.stdout
    assert "共 19 个" in result.stdout and "仅补评测" in result.stdout
    assert state.read_text() == initial
