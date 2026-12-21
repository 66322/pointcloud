"""V3 权重/恢复/幂等收尾生命周期单元测试（纯 torch/CPU，不训练模型、不访问服务器）。

运行（cwd = full_training）::

    python -B -m unittest discover -s tests -p test_v3_checkpoint.py -v

覆盖：best 严格提高/同分取早、best 在 17/50、真实第 50 轮 last、last 不拷贝旧 best、
短跑无正式 last、49 中断续训、末轮写到一半/写到一半 best 的恢复、旧 best 缺失不替代、
resume 保留到两角色校验成功、CSV 不重复、resume 完整状态（optimizer/scheduler/scaler/
模型/RNG/epoch/next_batch/attempts/updates/best/统计进度）、DDP 剥壳、各 rank RNG、
评测权重校验与输出目录隔离。
"""
from __future__ import annotations

import copy
import csv
import functools
import io
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3 import checkpoint as ck  # noqa: E402
from experiments.v3 import protocol as proto_mod  # noqa: E402
from experiments.v3 import train_state as ts  # noqa: E402

DEFAULT_RUN = "v3_e01_unit"
C01_RUN = "v3_c01_unit"


# --------------------------------------------------------------------------- 测试夹具
@functools.lru_cache(maxsize=None)
def _fixture_config(slot: str, run_id: str) -> dict:
    """自包含的 V3 有效配置夹具（不依赖 configgen，避免其并发编辑影响本文件测试）。

    仍严格按 task-1 契约：canonical protocol_hash 写回 ``v3.protocol_hash``，并调用
    ``protocol.verify_config_protocol_hash`` / ``effective_identity`` 验证，确保与真实
    生成配置走同一身份/哈希路径。E01=探索 s1；C01=确认 s2（不同 seed/hash）。
    """
    if slot not in ("E01", "C01"):
        raise ValueError(slot)
    seed_name, seed = ("s1", 24549500) if slot == "E01" else ("s2", 24549501)
    role_policy = proto_mod.role_policy()
    config = {
        "schema": "three_branch_v3_effective_config_v1",
        "id": run_id,
        "protocol_source": "test_fixture_only",
        "validation_frames": 6019,
        "protocol": {
            "epochs": 50, "batch_size": 12, "gpus": 1, "global_batch_size": 12,
            "seed": seed, "initial_weight": "empty", "optimizer": "AdamW",
            "weight_decay": 0.005, "max_lr": 0.002, "block_lr": 0.0002,
            "mix_prob": 0.8, "sync_bn": False,
            "dino": {"name": "vit_large_patch14_dinov2", "frozen": True},
        },
        "eval": copy.deepcopy(role_policy),
        "v3": {
            "enabled": True,
            "schema": "three_branch_v3_effective_config_v1",
            "slot": slot,
            "static_id": slot,
            "run_id": run_id,
            "stage": "exploration" if slot == "E01" else "confirmation",
            "stage_index": 1 if slot == "E01" else 1,
            "seed": seed,
            "seed_name": seed_name,
            "model": "D0-V3",
            "group": "D0",
            "family": "ditr_base",
            "treatment": "d0_v3",
            "train_view": "six",
            "input_strategy": "six_view",
            "conditions": ["clean", "only_front", "none"],
            "plan_epochs": 50,
            "last_epoch": 50,
            "role_policy": copy.deepcopy(role_policy),
            "layout": {"world_size": 1, "per_gpu_batch": 12, "global_batch": 12,
                       "launcher": "torchrun"},
            "protocol_hash": None,
            "protocol_json_sha256": "0" * 64,
            "source_config": "tests/test_v3_checkpoint.py::fixture",
            "source_schema": "unit-test",
            "repository_commit": "unit-test-commit",
            "code_commit": None,
            "upstream_commit": None,
            "data_manifest_hash": None,
        },
    }
    config["v3"]["protocol_hash"] = proto_mod.protocol_hash(config)
    proto_mod.verify_config_protocol_hash(config)
    return config


def make_protocol(slot: str = "E01", run_id: str = DEFAULT_RUN) -> dict:
    return copy.deepcopy(_fixture_config(slot, run_id))


def metrics(metric: float, **extra) -> dict:
    return {"miou_pct": float(metric), "macc_pct": 80.0, "oa_pct": 90.0,
            "loss": 0.5, "frames": 6019, **extra}


def best_at_17(epoch: int) -> float:
    return 60.0 if epoch == 17 else 55.0


def increasing(epoch: int) -> float:
    return 50.0 + 0.1 * epoch


def tie_schedule(epoch: int) -> float:
    return {17: 70.0, 18: 70.0, 25: 70.5, 50: 70.5}.get(epoch, 60.0)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))

    def forward(self, x):
        return self.net(x)


class FakeDDP:
    """模拟 DDP：state_dict/load_state_dict 只应经 .module，直接调用即报错。"""

    def __init__(self, module: torch.nn.Module):
        self.module = module

    def state_dict(self):
        raise AssertionError("应使用 .module.state_dict()，不得直接调用 DDP 包装器")

    def load_state_dict(self, *args, **kwargs):
        raise AssertionError("应使用 .module.load_state_dict()")


class FakeScaler:
    """AMP GradScaler 的最小替身：有可保存/恢复的状态。"""

    def __init__(self, scale: float = 2.0):
        self.state = {"scale": torch.tensor(float(scale))}

    def state_dict(self) -> dict:
        return {key: value.clone() for key, value in self.state.items()}

    def load_state_dict(self, state: dict) -> None:
        self.state = {key: value.clone() for key, value in state.items()}


def _plain(value):
    """把 OrderedDict/映射/元组归一成普通 dict/list，避免 torch.save 的容器类型差异干扰比较。"""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def blob(obj) -> bytes:
    buffer = io.BytesIO()
    torch.save(_plain(obj), buffer)
    return buffer.getvalue()


def cloned_state_dict(module: torch.nn.Module) -> dict:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


class RunHarness:
    """CPU 小模型 + 真实 optimizer/scheduler + 每轮真实 commit_epoch。"""

    def __init__(self, output_dir, protocol, *, total_epochs: int = 50, ddp: bool = False,
                 seed: int = 1234, scene_style: str = "ditr"):
        self.output_dir = Path(output_dir)
        self.protocol = protocol
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.module = TinyModel()
        self.model = FakeDDP(self.module) if ddp else self.module
        self.optimizer = torch.optim.AdamW(self.module.parameters(), lr=1e-2)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.5)
        self.scaler = FakeScaler() if scene_style != "no_scaler" else None
        self.lifecycle = ts.CheckpointLifecycle(self.output_dir, protocol=protocol, total_epochs=total_epochs)
        self.attempts = 0
        self.updates = 0
        self.scene: dict[str, np.ndarray] = {}
        self.scene_style = "ditr" if scene_style == "no_scaler" else scene_style
        self.init = {"initialization": "random", "seed": seed}
        self.columns = ("epoch", "val_miou", "val_frames", "best_epoch", "best_miou",
                        "global_updates", "note")

    def start(self, **kwargs):
        outcome = self.lifecycle.resume_or_finalize(
            model=self.model, optimizer=self.optimizer, scheduler=self.scheduler,
            scaler=self.scaler, **kwargs)
        if outcome.action == "resume":
            self.attempts = outcome.state.attempts
            self.updates = outcome.state.updates
            if outcome.state.init is not None:
                # 恢复后沿用已提交的初始化元数据（真实训练器也可在恢复后省略 init）。
                self.init = copy.deepcopy(outcome.state.init)
        return outcome

    def scene_writer(self, epoch: int) -> None:
        if self.scene_style == "ditr":
            scene_path = self.output_dir / "scene_confusion.npz"
            if scene_path.is_file():
                # 模拟真实 DITR trainer 续训时先读回已提交的历史 epoch_XX_clean 再追加本轮。
                with np.load(scene_path, allow_pickle=False) as saved:
                    for key in saved.files:
                        if key.startswith("epoch_") and key not in self.scene:
                            self.scene[key] = saved[key]
            self.scene[f"epoch_{epoch:02d}_clean"] = np.full((2, 256), epoch, dtype=np.int64)
            # 键名/数组格式与 DITR 的 epoch_XX_clean 一致；单测用不压缩 npz 提速（np.load 均可读）。
            np.savez(scene_path,
                     class_names=np.array(["a", "b"]), scenes=np.array(["s0", "s1"]),
                     **self.scene)
            return
        if self.scene_style == "point":
            self.output_dir.mkdir(parents=True, exist_ok=True)
            archive = self.output_dir / "scenes"
            archive.mkdir(exist_ok=True)
            temporary = self.output_dir / "scene_confusion.tmp.npz"
            np.savez_compressed(
                temporary, scene_id=np.array(["s0", "s1"]),
                matrix=np.full((2, 16, 16), epoch, dtype=np.uint64),
                epoch=np.int64(epoch), frame_count=np.array([1, 1], dtype=np.int64),
                source=np.asarray("unit-test"))
            shutil.copyfile(temporary, archive / f"epoch_{epoch:03d}.npz")
            os.replace(temporary, self.output_dir / "scene_confusion.npz")
            return
        raise ValueError(self.scene_style)

    def optimizer_step(self) -> None:
        self.module.train()
        self.optimizer.zero_grad(set_to_none=True)
        x = torch.randn(4, 3)
        loss = (self.module(x) ** 2).mean()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()

    def step(self, epoch: int, *, metric: float, note: str | None = None, do_step: bool = True,
             attempts_delta: int = 2, updates_delta: int = 2, stats_extra: dict | None = None,
             commit: bool = True, row_overrides: dict | None = None, rng=None):
        if do_step:
            self.optimizer_step()
        self.attempts += attempts_delta
        self.updates += updates_delta
        if not commit:
            return None
        row = {"epoch": int(epoch), "val_miou": float(metric), "val_frames": 6019,
               "global_updates": self.updates,
               "note": f"run-{epoch}" if note is None else note}
        row.update(row_overrides or {})
        stats = {"epoch": int(epoch), "loss_sum": 0.5 * epoch, "samples": 12 * epoch,
                 "attempts": self.attempts, "updates": self.updates}
        stats.update(stats_extra or {})
        if rng is None:
            rng = ck.capture_rng_all(rank=0, world=1)
        return self.lifecycle.commit_epoch(
            epoch=int(epoch), model=self.model, optimizer=self.optimizer,
            scheduler=self.scheduler, scaler=self.scaler, validation=metrics(metric),
            init=self.init, attempts=self.attempts, updates=self.updates, stats=stats,
            rng=rng, row=row, columns=self.columns, scene_writer=self.scene_writer)

    def run(self, first: int, last: int, metric_fn) -> None:
        for epoch in range(first, last + 1):
            self.step(epoch, metric=metric_fn(epoch))


def completion_of(root: Path) -> dict:
    return json.loads((Path(root) / "completion.json").read_text(encoding="utf-8"))


class V3CheckpointTestBase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self._old_fsync = ck.FSYNC
        ck.FSYNC = False  # 单测关闭 fsync 提速；仍走“唯一临时文件 + os.replace”原子替换路径
        self.addCleanup(setattr, ck, "FSYNC", self._old_fsync)
        self.tmp = Path(tempfile.mkdtemp(prefix="v3ck_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.proto = make_protocol()

    def run_dir(self, name: str = "run") -> Path:
        return self.tmp / name

    def assert_state_equal(self, actual: dict, expected: dict, msg: str = "") -> None:
        self.assertEqual(set(actual), set(expected), msg)
        for key in expected:
            self.assertTrue(torch.equal(actual[key], expected[key]), f"{msg} 参数 {key} 不一致")

    def assert_no_tmp(self, directory: Path) -> None:
        leftovers = [path.name for path in directory.iterdir() if path.name.endswith(".tmp")]
        self.assertEqual(leftovers, [], f"原子写不应留下临时文件：{leftovers}")


# --------------------------------------------------------------------------- 身份/基础
class IdentityAndLowLevelTests(V3CheckpointTestBase):
    def test_protocol_identity_hash_and_enabled(self):
        proto = self.proto
        self.assertTrue(ck.is_v3_enabled(proto))
        self.assertTrue(proto_mod.is_v3_enabled(proto))
        ident = ck.identity_from_protocol(proto)
        self.assertEqual(ident["protocol_hash"], proto["v3"]["protocol_hash"])
        self.assertEqual(ident["run_id"], DEFAULT_RUN)
        self.assertEqual(ident["slot"], "E01")
        self.assertEqual(ident["seed"], 24549500)
        self.assertEqual(ident["model"], proto["v3"]["model"])
        self.assertEqual(ident["treatment"], proto["v3"]["treatment"])
        self.assertEqual(ident["train_view"], "six")
        self.assertEqual(ident["plan_epochs"], 50)
        self.assertEqual(ident["last_epoch"], 50)
        # 必须调用 task-1 的哈希，且本地兜底与之一致。
        self.assertEqual(ck.compute_protocol_hash(proto), proto_mod.protocol_hash(proto))
        self.assertEqual(ck._fallback_protocol_hash(proto), proto_mod.protocol_hash(proto))
        # 旧配置/未启用 V3 不走此生命周期。
        self.assertFalse(ck.is_v3_enabled({"id": "old", "protocol": {"seed": 24549500}}))
        with self.assertRaises(ck.CheckpointError):
            ck.identity_from_protocol({"id": "old", "protocol": {"seed": 24549500}})
        # 改科学字段并重算 hash 后，身份随之变化。
        changed = copy.deepcopy(proto)
        changed["protocol"]["max_lr"] = 0.123
        changed["v3"]["protocol_hash"] = proto_mod.protocol_hash(changed)
        proto_mod.verify_config_protocol_hash(changed)
        self.assertNotEqual(ck.identity_from_protocol(changed)["protocol_hash"], ident["protocol_hash"])

    def test_real_configgen_effective_config_identity_compatible(self):
        """与 task-1 真实生成配置联调：身份/哈希一致，并能走通短跑收尾与 best 评测。"""
        from experiments.v3 import configgen

        real = configgen.build_effective_config("E01", "v3_e01_real_cfg_unit")
        self.assertTrue(ck.is_v3_enabled(real))
        self.assertEqual(real["v3"]["protocol_hash"], proto_mod.protocol_hash(real))
        self.assertEqual(ck.compute_protocol_hash(real), real["v3"]["protocol_hash"])
        self.assertEqual(ck._fallback_protocol_hash(real), real["v3"]["protocol_hash"])
        ident = ck.identity_from_protocol(real)
        expected = proto_mod.effective_identity(real)
        for key in ("run_id", "slot", "stage", "seed", "seed_name", "model", "family",
                    "treatment", "train_view", "input_strategy", "protocol_hash",
                    "plan_epochs", "last_epoch", "layout"):
            self.assertEqual(ident[key], expected[key], key)
        self.assertEqual(ident["run_id"], "v3_e01_real_cfg_unit")
        self.assertEqual(ident["seed"], 24549500)
        self.assertEqual(ident["train_view"], "six")
        self.assertEqual(ident["plan_epochs"], 50)
        # 真实配置驱动 2 轮短跑：best 可评、无正式 last、保留 resume。
        root = self.run_dir("real_cfg_short")
        harness = RunHarness(root, real, total_epochs=2)
        self.assertEqual(harness.start().action, "fresh")
        harness.run(1, 2, increasing)
        result = harness.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.status, "completed_short_run")
        self.assertTrue(result.kept_resume)
        self.assertFalse((root / "model" / "model_last.pth").exists())
        meta = ck.validate_weight_for_eval(root / "model" / "model_best.pth", "best", real, tta=1)
        self.assertEqual((meta["role"], meta["epoch"], meta["seed"], meta["train_view"]),
                         ("best", 2, 24549500, "six"))
        self.assertEqual(meta["protocol_hash"], real["v3"]["protocol_hash"])
        # 评测入口一次读盘/哈希同时取 payload 与回执元数据，结果与分开调用一致。
        payload, report = ck.load_weight_for_eval_with_report(
            root / "model" / "model_best.pth", "best", real, tta=1)
        self.assertEqual(report, meta)
        self.assertEqual(payload["role"], "best")
        self.assertIn("state_dict", payload)

    def test_rank0_only_helpers_and_non_rank0_noop(self):
        root = self.run_dir("rank0")
        torch.manual_seed(0)
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        scaler = FakeScaler()
        init = {"initialization": "random"}
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        resume_path = root / "model" / "model_resume.pth"
        # 非 rank0 的低层写函数全部 no-op，不创建任何文件/目录。
        self.assertFalse(ck.save_best(best_path, model, protocol=self.proto, epoch=1,
                                      validation=metrics(55.0), init=init, rank=1))
        self.assertFalse(ck.save_last(last_path, model, protocol=self.proto, epoch=50,
                                      validation=metrics(55.0), init=init, rank=1))
        self.assertFalse(ck.save_resume(
            resume_path, model, optimizer, scheduler, scaler, protocol=self.proto, epoch=0,
            next_batch=1, attempts=1, updates=1, best={"epoch": None, "validation": None},
            init=init, rng=ck.capture_rng(rank=0), rank=1))
        self.assertFalse(best_path.exists())
        self.assertFalse(last_path.exists())
        self.assertFalse(resume_path.exists())
        # 非 rank0 的 lifecycle：finalize 不写；commit_epoch 只同步内存 state，不触发 scene_writer/IO。
        non_rank0 = ts.CheckpointLifecycle(root, protocol=self.proto, rank=1, world=2, total_epochs=50)
        result = non_rank0.finalize()
        self.assertFalse(result.ok)
        self.assertEqual(result.status, "not_rank0")
        state = non_rank0.commit_epoch(
            epoch=1, validation=metrics(55.0), init=init, attempts=2, updates=2,
            row={"epoch": 1, "val_miou": 55.0, "best_epoch": None, "best_miou": None},
            columns=("epoch", "val_miou", "best_epoch", "best_miou"),
            scene_writer=lambda epoch: (_ for _ in ()).throw(AssertionError("非 rank0 不应调用 scene_writer")))
        self.assertEqual(state.epoch, 1)
        self.assertEqual(state.best["epoch"], 1)
        self.assertFalse(root.exists())
        # rank0 才真正落盘；低层 save_best 仍可独立使用。
        self.assertTrue(ck.save_best(best_path, model, protocol=self.proto, epoch=1,
                                     validation=metrics(55.0), init=init, rank=0))
        payload = ck.read_checkpoint(best_path)
        self.assertEqual(payload["role"], "best")
        self.assertEqual(payload["epoch"], 1)
        self.assertEqual(payload["validation"]["miou_pct"], 55.0)
        self.assertNotIn("optimizer", payload)
        self.assertEqual(ck.load_checkpoint_metadata(best_path)["run_id"], DEFAULT_RUN)
        # last 的正式轮次硬约束（即使 rank0 也不能提前写）。
        for forged_epoch in (1, 17, 49):
            with self.assertRaises(ck.CheckpointError):
                ck.save_last(last_path, model, protocol=self.proto, epoch=forged_epoch,
                             validation=metrics(66.0), init=init, rank=0)
            self.assertFalse(last_path.exists())
        with self.assertRaises(ck.CheckpointError):
            ck.save_last(last_path, model, protocol=self.proto, epoch=50,
                         validation=metrics(55.0), init=init, rank=0, total_epochs=10)
        self.assertFalse(last_path.exists())
        self.assertTrue(ck.save_last(last_path, model, protocol=self.proto, epoch=50,
                                     validation=metrics(55.0), init=init, rank=0, total_epochs=50))
        last_meta = ck.weight_metadata(ck.read_checkpoint(last_path))
        self.assertEqual((last_meta["role"], last_meta["epoch"]), ("last", 50))
        self.assertEqual(set(ck.read_checkpoint(last_path)["state_dict"]), set(model.state_dict()))

    def test_atomic_write_failure_preserves_existing_file(self):
        root = self.run_dir("atomic")
        best_path = root / "model" / "model_best.pth"
        torch.manual_seed(0)
        model = TinyModel()
        init = {"initialization": "random"}
        ck.save_best(best_path, model, protocol=self.proto, epoch=1, validation=metrics(55.0), init=init)
        original_bytes = best_path.read_bytes()
        original_torch_save = torch.save

        def flaky_save(obj, handle, *args, **kwargs):
            handle.write(b"HALF-WRITTEN-WEIGHT-BYTES")
            handle.flush()
            raise OSError("simulated power loss during torch.save")

        with unittest.mock.patch.object(torch, "save", flaky_save):
            with self.assertRaises(OSError):
                ck.save_best(best_path, model, protocol=self.proto, epoch=2,
                             validation=metrics(99.0), init=init)
        self.assertEqual(best_path.read_bytes(), original_bytes)
        self.assert_no_tmp(best_path.parent)
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(best_path))["epoch"], 1)
        # 原子文本写同样不破坏旧文件。
        target = root / "note.txt"
        ck.atomic_write_text(target, "old\n")
        original_replace = os.replace

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        with unittest.mock.patch.object(ck.os, "replace", failing_replace):
            with self.assertRaises(OSError):
                ck.atomic_write_text(target, "new\n")
        self.assertEqual(target.read_text(encoding="utf-8"), "old\n")
        self.assert_no_tmp(root)
        self.assertIs(ck.os.replace, original_replace)


# --------------------------------------------------------------------------- 主流程
class FullLifecycleTests(V3CheckpointTestBase):
    def test_best_at_17_last_at_50_full_lifecycle_and_eval(self):
        root = self.run_dir("best17")
        harness = RunHarness(root, self.proto)
        outcome = harness.start()
        self.assertEqual((outcome.action, outcome.status), ("fresh", "fresh"))
        self.assertEqual(outcome.state.epoch, 0)
        harness.run(1, 16, best_at_17)
        # 第 1 轮首次验证即产生暂定 best（55.0）；等待第 17 轮严格提高到 60.0。
        self.assertEqual(harness.lifecycle.state.best["epoch"], 1)
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(root / "model" / "model_best.pth"))["epoch"], 1)
        # epoch 17：严格提高 -> best=17。
        harness.step(17, metric=best_at_17(17))
        snapshot17 = cloned_state_dict(harness.module)
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        resume_path = root / "model" / "model_resume.pth"
        self.assertTrue(best_path.is_file())
        self.assertFalse(last_path.exists())
        best_payload17 = ck.read_checkpoint(best_path)
        best_bytes17 = best_path.read_bytes()
        self.assertEqual((best_payload17["role"], best_payload17["epoch"]), ("best", 17))
        self.assertEqual(harness.lifecycle.state.best["epoch"], 17)
        # 后续未刷新 best 的轮次不重写 best 文件。
        harness.run(18, 49, best_at_17)
        self.assertEqual(best_path.read_bytes(), best_bytes17)
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(best_path))["epoch"], 17)
        self.assertFalse(last_path.exists())
        self.assertTrue(resume_path.is_file())
        # 第 50 轮：last 来自真实第 50 轮模型（非 17 轮 best 的拷贝）。
        harness.step(50, metric=best_at_17(50))
        snapshot50 = cloned_state_dict(harness.module)
        self.assertTrue(last_path.is_file())
        last_payload = ck.read_checkpoint(last_path)
        self.assertEqual((last_payload["role"], last_payload["epoch"]), ("last", 50))
        self.assertEqual(last_payload["validation"]["miou_pct"], 55.0)
        self.assertEqual(last_payload["state_dict"].keys(), snapshot50.keys())
        self.assert_state_equal(last_payload["state_dict"], snapshot50, "last 必须是真实第 50 轮")
        self.assert_state_equal(best_payload17["state_dict"], snapshot17, "best 必须是真实第 17 轮")
        self.assertFalse(all(torch.equal(snapshot17[key], snapshot50[key]) for key in snapshot17),
                         "第 50 轮参数应已不同于第 17 轮，才能区分 last 与 best")
        self.assertNotEqual(ck.state_dict_sha256(last_payload), ck.state_dict_sha256(best_payload17))
        # best 未被末轮覆盖；旧 bt 字节未变。
        self.assertEqual(best_path.read_bytes(), best_bytes17)
        self.assertEqual((ck.weight_metadata(ck.read_checkpoint(best_path))["epoch"],
                          ck.weight_metadata(ck.read_checkpoint(best_path))["role"]), (17, "best"))
        # 旧加载器兼容键 + V3 元数据。
        for payload, role, epoch, validation in (
                (best_payload17, "best", 17, 60.0), (last_payload, "last", 50, 55.0)):
            for legacy_key in ("state_dict", "lab", "epoch", "validation", "init"):
                self.assertIn(legacy_key, payload)
            self.assertNotIn("optimizer", payload)
            self.assertNotIn("scheduler", payload)
            self.assertEqual(payload["epoch"], epoch)
            self.assertEqual(payload["validation"]["miou_pct"], validation)
            self.assertEqual(payload["lab"]["run_id"], self.proto["id"])
            self.assertEqual(payload["lab"]["protocol"], self.proto)
            v3 = payload["v3"]
            self.assertEqual(v3["role"], role)
            self.assertEqual(v3["epoch"], epoch)
            self.assertEqual(v3["seed"], 24549500)
            self.assertEqual(v3["model"], self.proto["v3"]["model"])
            self.assertEqual(v3["treatment"], self.proto["v3"]["treatment"])
            self.assertEqual(v3["train_view"], "six")
            self.assertEqual(v3["protocol_hash"], self.proto["v3"]["protocol_hash"])
            self.assertEqual(v3["init"], {"initialization": "random", "seed": 1234})
            self.assertEqual(v3["validation"]["miou_pct"], validation)
            self.assertEqual(v3["weight_hash"], ck.state_dict_sha256(payload["state_dict"]))
            self.assertEqual(v3["identity"]["protocol_hash"], self.proto["v3"]["protocol_hash"])
        # resume 在 finalize 前存在且含完整恢复态。
        resume_payload = ck.read_checkpoint(resume_path)
        for key in ("state_dict", "optimizer", "scheduler", "scaler", "rng", "rng_by_rank",
                    "epoch", "next_batch", "attempts", "updates", "best", "stats", "records",
                    "init", "validation", "lab", "v3"):
            self.assertIn(key, resume_payload)
        self.assertEqual((resume_payload["epoch"], resume_payload["next_batch"]), (50, 0))
        self.assertEqual(resume_payload["best"]["epoch"], 17)
        self.assertEqual(resume_payload["stats"]["samples"], 600)
        self.assertEqual(resume_payload["v3"]["progress"]["updates"], 100)

        # ---- 幂等收尾：先核验两角色，再写完成清单，最后删唯一 resume。
        result = harness.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.status, "completed")
        self.assertFalse(result.kept_resume)
        self.assertTrue(result.resume_deleted)
        self.assertFalse(result.already_completed)
        self.assertFalse(resume_path.exists())
        self.assertTrue(best_path.is_file() and last_path.is_file())
        manifest = completion_of(root)
        self.assertEqual(manifest["status"], "completed")
        self.assertTrue(manifest["full_protocol"])
        self.assertEqual((manifest["best_epoch"], manifest["best_validation"]["miou_pct"]), (17, 60.0))
        self.assertEqual((manifest["last_epoch"], manifest["last_validation"]["miou_pct"]), (50, 55.0))
        self.assertEqual(manifest["roles"]["best"]["weight_hash"], ck.state_dict_sha256(best_payload17))
        self.assertEqual(manifest["roles"]["last"]["weight_hash"], ck.state_dict_sha256(last_payload))
        self.assertEqual(manifest["required_roles"], ["best", "last"])
        self.assertEqual(manifest["records"]["epochs"], list(range(1, 51)))
        self.assertTrue(manifest["resume_deleted"])
        self.assert_no_tmp(resume_path.parent)

        # 单轮记录恰 50 行且无重复；best 字段自动填充正确。
        header, rows = ts.read_epochs_csv(root / "epochs.csv")
        self.assertIn("epoch", header)
        epochs = [int(row["epoch"]) for row in rows]
        self.assertEqual(epochs, list(range(1, 51)))
        self.assertEqual(len(epochs), len(set(epochs)))
        by_epoch = {int(row["epoch"]): row for row in rows}
        self.assertEqual(by_epoch[17]["best_epoch"], "17")
        self.assertEqual(by_epoch[17]["note"], "run-17")
        self.assertEqual(by_epoch[50]["best_epoch"], "17")
        self.assertEqual(float(by_epoch[50]["best_miou"]), 60.0)
        self.assertEqual(by_epoch[18]["best_epoch"], "17")

        # 重复 finalize / 重复启动：幂等，不重写记录/完成清单，不重复写 CSV。
        csv_bytes = (root / "epochs.csv").read_bytes()
        completion_bytes = (root / "completion.json").read_bytes()
        second = harness.lifecycle.finalize()
        self.assertTrue(second.ok)
        self.assertTrue(second.already_completed)
        self.assertEqual(second.status, "completed")
        self.assertFalse(second.kept_resume)
        self.assertEqual((root / "epochs.csv").read_bytes(), csv_bytes)
        self.assertEqual((root / "completion.json").read_bytes(), completion_bytes)
        again = ts.CheckpointLifecycle(root, protocol=self.proto, total_epochs=50)
        outcome2 = again.resume_or_finalize()  # 已完成 run，无需 model/optimizer
        self.assertEqual((outcome2.action, outcome2.status), ("completed", "completed"))
        self.assertTrue(outcome2.ok)
        self.assertEqual(outcome2.state.epoch, 50)
        self.assertEqual(outcome2.state.best["epoch"], 17)
        self.assertEqual((root / "epochs.csv").read_bytes(), csv_bytes)
        self.assertEqual((root / "completion.json").read_bytes(), completion_bytes)

        # ---- 评测：best=17 与 last=50 各自可评；角色/epoch/TTA 严格校验。
        best_meta = ck.validate_weight_for_eval(best_path, "best", self.proto, expected_epoch=17, tta=1)
        last_meta = ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1)
        self.assertEqual((best_meta["role"], best_meta["epoch"], best_meta["tta"]), ("best", 17, 1))
        self.assertEqual((last_meta["role"], last_meta["epoch"], last_meta["tta"]), ("last", 50, 1))
        self.assertEqual(best_meta["seed"], 24549500)
        self.assertEqual(best_meta["model"], self.proto["v3"]["model"])
        self.assertEqual(best_meta["treatment"], self.proto["v3"]["treatment"])
        self.assertEqual(best_meta["train_view"], "six")
        self.assertEqual(best_meta["protocol_hash"], self.proto["v3"]["protocol_hash"])
        self.assertEqual(best_meta["run_id"], DEFAULT_RUN)
        self.assertEqual(best_meta["slot"], "E01")
        self.assertEqual(best_meta["validation"]["miou_pct"], 60.0)
        self.assertEqual(last_meta["validation"]["miou_pct"], 55.0)
        self.assertEqual(best_meta["weight_hash"], ck.state_dict_sha256(best_payload17))
        self.assertEqual(last_meta["weight_hash"], ck.state_dict_sha256(last_payload))
        self.assertEqual(best_meta["completion_status"], "completed")
        # expected_epoch 省略时从同 run completion.json 读取真实 best_epoch=17。
        self.assertEqual(ck.validate_weight_for_eval(best_path, "best", self.proto, tta=1)["epoch"], 17)
        loaded = ck.load_weight_for_eval(best_path, "best", self.proto, expected_epoch=17, tta=1)
        self.assert_state_equal(loaded["state_dict"], snapshot17, "评测加载 best 应是 17 轮参数")
        loaded_last = ck.load_weight_for_eval(last_path, "last", self.proto, tta=10)
        self.assert_state_equal(loaded_last["state_dict"], snapshot50, "评测加载 last 应是 50 轮参数")
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, expected_epoch=18, tta=1)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "last", self.proto, tta=1)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(last_path, "best", self.proto, tta=1)

    def test_best_at_50_both_roles_same_state_and_traceable(self):
        root = self.run_dir("best50")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 49, increasing)
        self.assertEqual(harness.lifecycle.state.best["epoch"], 49)
        harness.step(50, metric=increasing(50))
        snapshot50 = cloned_state_dict(harness.module)
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        best_payload = ck.read_checkpoint(best_path)
        last_payload = ck.read_checkpoint(last_path)
        self.assertEqual((best_payload["role"], best_payload["epoch"]), ("best", 50))
        self.assertEqual((last_payload["role"], last_payload["epoch"]), ("last", 50))
        self.assertEqual(best_payload["validation"], last_payload["validation"])
        self.assertEqual(ck.state_dict_sha256(best_payload), ck.state_dict_sha256(last_payload))
        self.assert_state_equal(best_payload["state_dict"], snapshot50)
        self.assert_state_equal(last_payload["state_dict"], snapshot50)
        result = harness.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.status, "completed")
        self.assertFalse((root / "model" / "model_resume.pth").exists())
        manifest = completion_of(root)
        self.assertEqual(manifest["best_epoch"], 50)
        self.assertEqual(manifest["last_epoch"], 50)
        self.assertEqual(manifest["roles"]["best"]["weight_hash"], manifest["roles"]["last"]["weight_hash"])
        # 同一权重状态可分别按 best / last 追溯评测；两个角色元数据不同但 weight_hash 相同。
        meta_best = ck.validate_weight_for_eval(best_path, "best", self.proto, tta=1, expected_epoch=50)
        meta_last = ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1, expected_epoch=50)
        self.assertEqual((meta_best["role"], meta_best["epoch"]), ("best", 50))
        self.assertEqual((meta_last["role"], meta_last["epoch"]), ("last", 50))
        self.assertEqual(meta_best["weight_hash"], meta_last["weight_hash"])
        self.assertEqual(meta_best["weight_hash"], ck.state_dict_sha256(snapshot50))
        self.assertTrue(ck.validate_weight_for_eval(last_path, "last", self.proto, tta=10)["tta"] == 10)

    def test_tie_keeps_earliest_best(self):
        root = self.run_dir("tie")
        harness = RunHarness(root, self.proto)
        harness.start()
        best_path = root / "model" / "model_best.pth"
        harness.run(1, 16, tie_schedule)
        self.assertEqual(harness.lifecycle.state.best["epoch"], 1)
        harness.step(17, metric=tie_schedule(17))
        snapshot17 = cloned_state_dict(harness.module)
        payload17 = ck.read_checkpoint(best_path)
        bytes17 = best_path.read_bytes()
        self.assertEqual((payload17["epoch"], payload17["validation"]["miou_pct"]), (17, 70.0))
        # 预览同分：仍返回较早的 17。
        preview = harness.lifecycle.preview_best(metrics(70.0), epoch=18)
        self.assertEqual((preview["epoch"], preview["validation"]["miou_pct"]), (17, 70.0))
        # epoch 18 同分 -> 不刷新、不重写 best 文件。
        harness.step(18, metric=tie_schedule(18))
        self.assertEqual(harness.lifecycle.state.best["epoch"], 17)
        self.assertEqual(best_path.read_bytes(), bytes17)
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(best_path))["epoch"], 17)
        harness.run(19, 24, tie_schedule)
        self.assertEqual(harness.lifecycle.state.best["epoch"], 17)
        self.assertEqual(best_path.read_bytes(), bytes17)
        # epoch 25 严格提高 -> 刷新 25。
        harness.step(25, metric=tie_schedule(25))
        snapshot25 = cloned_state_dict(harness.module)
        payload25 = ck.read_checkpoint(best_path)
        bytes25 = best_path.read_bytes()
        self.assertEqual((payload25["epoch"], payload25["validation"]["miou_pct"]), (25, 70.5))
        self.assert_state_equal(payload25["state_dict"], snapshot25)
        harness.run(26, 49, tie_schedule)
        self.assertEqual(best_path.read_bytes(), bytes25)
        # epoch 50 与 25 同分 70.5 -> best 仍 25；last 是真实第 50 轮。
        harness.step(50, metric=tie_schedule(50))
        snapshot50 = cloned_state_dict(harness.module)
        self.assertEqual(harness.lifecycle.state.best["epoch"], 25)
        self.assertEqual(best_path.read_bytes(), bytes25)
        best_payload = ck.read_checkpoint(best_path)
        last_payload = ck.read_checkpoint(root / "model" / "model_last.pth")
        self.assertEqual((best_payload["epoch"], best_payload["validation"]["miou_pct"]), (25, 70.5))
        self.assertEqual((last_payload["role"], last_payload["epoch"], last_payload["validation"]["miou_pct"]),
                         ("last", 50, 70.5))
        self.assert_state_equal(best_payload["state_dict"], snapshot25)
        self.assert_state_equal(last_payload["state_dict"], snapshot50)
        # 同分但权重不同：best 与 last 的 weight_hash 不同，不能复用同分轮的 best 充当 last。
        self.assertNotEqual(ck.state_dict_sha256(best_payload), ck.state_dict_sha256(last_payload))
        result = harness.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        manifest = completion_of(root)
        self.assertEqual((manifest["best_epoch"], manifest["last_epoch"]), (25, 50))
        self.assertEqual(len(ts.read_epochs_csv(root / "epochs.csv")[1]), 50)
        # 评测：best=25、last=50。
        self.assertEqual(ck.validate_weight_for_eval(root / "model" / "model_best.pth", "best", self.proto, tta=1)["epoch"], 25)
        self.assertEqual(ck.validate_weight_for_eval(root / "model" / "model_last.pth", "last", self.proto, tta=1)["epoch"], 50)
        # 细粒度 save_best：同分返回 False，只有严格提高才写盘（独立目录，避免扰动已收尾 run）。
        save_root = self.run_dir("tie_save_best")
        save_harness = RunHarness(save_root, self.proto, total_epochs=10)
        save_harness.start()
        self.assertTrue(save_harness.lifecycle.save_best(epoch=1, validation=metrics(70.0), model=save_harness.model, init=save_harness.init))
        save_bytes = (save_root / "model" / "model_best.pth").read_bytes()
        self.assertFalse(save_harness.lifecycle.save_best(epoch=2, validation=metrics(70.0), model=save_harness.model, init=save_harness.init))
        self.assertEqual((save_root / "model" / "model_best.pth").read_bytes(), save_bytes)
        self.assertEqual((save_harness.lifecycle.state.best["epoch"], save_harness.lifecycle.state.best["validation"]["miou_pct"]),
                         (1, 70.0))
        self.assertTrue(save_harness.lifecycle.save_best(epoch=2, validation=metrics(70.0001), model=save_harness.model, init=save_harness.init))
        self.assertEqual((save_harness.lifecycle.state.best["epoch"], save_harness.lifecycle.state.best["validation"]["miou_pct"]),
                         (2, 70.0001))
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(save_root / "model" / "model_best.pth"))["epoch"], 2)


# --------------------------------------------------------------------------- 短跑/续训/中断
class InterruptAndRecoveryTests(V3CheckpointTestBase):
    def test_short_run_no_formal_last_keeps_resume_then_full_resume(self):
        root = self.run_dir("short")
        short = RunHarness(root, self.proto, total_epochs=10)
        outcome = short.start()
        self.assertEqual(outcome.action, "fresh")
        short.run(1, 10, increasing)
        last_path = root / "model" / "model_last.pth"
        resume_path = root / "model" / "model_resume.pth"
        self.assertFalse(last_path.exists(), "短跑绝不能产生正式 model_last.pth")
        self.assertEqual(short.lifecycle.state.best["epoch"], 10)
        # 短跑中/末轮都不允许写 last。
        with self.assertRaises(ck.CheckpointError):
            short.lifecycle.save_last(epoch=10, validation=metrics(increasing(10)), model=short.model)
        self.assertFalse(last_path.exists())
        result = short.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.status, "completed_short_run")
        self.assertTrue(result.kept_resume, "短跑未产生两角色，必须保留唯一 resume")
        self.assertFalse(result.resume_deleted)
        self.assertTrue(resume_path.is_file())
        manifest = completion_of(root)
        self.assertEqual(manifest["status"], "completed_short_run")
        self.assertFalse(manifest["full_protocol"])
        self.assertEqual(manifest["best_epoch"], 10)
        self.assertIsNone(manifest["last_epoch"])
        self.assertIsNone(manifest["last_weight"])
        self.assertIsNone(manifest["last_weight_hash"])
        self.assertEqual(manifest["required_roles"], ["best"])
        self.assertTrue(manifest["resume_kept"])
        self.assertFalse(manifest["resume_deleted"])
        self.assertEqual(list(manifest["roles"]), ["best"])
        # 短跑收尾幂等：保留 resume，不写 last，不重复 CSV。
        csv_bytes = (root / "epochs.csv").read_bytes()
        again = short.lifecycle.finalize()
        self.assertTrue(again.ok)
        self.assertTrue(again.already_completed)
        self.assertEqual(again.status, "completed_short_run")
        self.assertTrue(again.kept_resume)
        self.assertTrue(resume_path.is_file())
        self.assertEqual((root / "epochs.csv").read_bytes(), csv_bytes)
        # 评测：短跑 best 可评（从 completion 读 epoch=10）；没有正式 last。
        best_meta = ck.validate_weight_for_eval(root / "model" / "model_best.pth", "best", self.proto, tta=1)
        self.assertEqual((best_meta["epoch"], best_meta["completion_status"]), (10, "completed_short_run"))
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1)
        # 用同一个 resume 继续到完整 50 轮：短跑完成清单不阻止续训；最终转正式 completed。
        longer = RunHarness(root, self.proto, total_epochs=50, seed=999)
        resumed = longer.start()
        self.assertEqual((resumed.action, resumed.status), ("resume", "resumed"))
        self.assertEqual(resumed.state.epoch, 10)
        self.assertEqual(resumed.state.best["epoch"], 10)
        self.assertEqual(resumed.state.attempts, short.attempts)
        self.assertEqual(resumed.state.updates, short.updates)
        longer.run(11, 50, lambda epoch: 60.0 if epoch == 17 else 55.0)
        # 延续时 best 从 10（短跑 51.0）→ 17（60.0）；last 仅第 50 轮。
        self.assertEqual(longer.lifecycle.state.best["epoch"], 17)
        self.assertTrue(last_path.is_file())
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(last_path))["epoch"], 50)
        final_result = longer.lifecycle.finalize()
        self.assertTrue(final_result.ok, final_result.problems)
        self.assertEqual(final_result.status, "completed")
        self.assertTrue(final_result.resume_deleted)
        self.assertFalse(resume_path.exists())
        final_manifest = completion_of(root)
        self.assertEqual(final_manifest["status"], "completed")
        self.assertTrue(final_manifest["full_protocol"])
        self.assertEqual((final_manifest["best_epoch"], final_manifest["last_epoch"]), (17, 50))
        rows = ts.read_epochs_csv(root / "epochs.csv")[1]
        self.assertEqual([int(row["epoch"]) for row in rows], list(range(1, 51)))
        self.assertEqual(len({int(row["epoch"]) for row in rows}), 50)

    def test_interrupted_at_49_then_resume_and_complete(self):
        root = self.run_dir("interrupt49")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 49, best_at_17)
        resume_path = root / "model" / "model_resume.pth"
        last_path = root / "model" / "model_last.pth"
        snapshot49 = cloned_state_dict(harness.module)
        model_blob49 = blob(snapshot49)
        optimizer_blob49 = blob(harness.optimizer.state_dict())
        scheduler_blob49 = blob(harness.scheduler.state_dict())
        scaler_blob49 = blob(harness.scaler.state_dict())
        saved_rng = ck.capture_rng_all(rank=0, world=1)
        # 重放断点后的随机流期望值（不调用 commit 的 RNG，直接取当前全局 RNG）。
        expected_draws = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        self.assertTrue(resume_path.is_file())
        self.assertFalse(last_path.exists())
        # 在 49 轮误调 finalize：不得误标完成/生成 last/删 resume。
        early = harness.lifecycle.finalize()
        self.assertFalse(early.ok)
        self.assertEqual(early.status, "repair_needed")
        self.assertTrue(early.kept_resume)
        self.assertTrue(resume_path.is_file())
        self.assertFalse(last_path.exists())
        self.assertTrue(any("total_epochs=50" in item for item in early.problems), early.problems)
        self.assertEqual(completion_of(root)["status"], "repair_needed")
        resume_bytes = resume_path.read_bytes()
        # 新进程/新组件恢复：只恢复到 49 轮，不执行第 50 轮的重复/跳过；不执行第 51 轮。
        restarted = RunHarness(root, self.proto, seed=999)
        resumed = restarted.start()
        self.assertEqual((resumed.action, resumed.status), ("resume", "resumed"))
        self.assertEqual(resumed.state.epoch, 49)
        self.assertEqual(resumed.state.next_batch, 0)
        self.assertEqual(resumed.state.best["epoch"], 17)
        self.assertEqual(resumed.state.attempts, harness.attempts)
        self.assertEqual(resumed.state.updates, harness.updates)
        self.assertEqual((restarted.attempts, restarted.updates), (harness.attempts, harness.updates))
        self.assertEqual(blob(restarted.module.state_dict()), model_blob49)
        self.assertEqual(blob(restarted.optimizer.state_dict()), optimizer_blob49)
        self.assertEqual(blob(restarted.scheduler.state_dict()), scheduler_blob49)
        self.assertEqual(blob(restarted.scaler.state_dict()), scaler_blob49)
        actual_draws = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        self.assertEqual(actual_draws, expected_draws, "恢复后 RNG 应逐位重放")
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        # 只再跑第 50 轮（真实最后更新）并收尾；不出现第 51 轮记录。
        restarted.step(50, metric=best_at_17(50))
        self.assertEqual(restarted.lifecycle.state.epoch, 50)
        self.assertEqual(restarted.lifecycle.state.best["epoch"], 17)
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(last_path))["epoch"], 50)
        final = restarted.lifecycle.finalize()
        self.assertTrue(final.ok, final.problems)
        self.assertEqual(final.status, "completed")
        self.assertFalse(resume_path.exists())
        manifest = completion_of(root)
        self.assertEqual((manifest["status"], manifest["best_epoch"], manifest["last_epoch"]),
                         ("completed", 17, 50))
        rows = ts.read_epochs_csv(root / "epochs.csv")[1]
        self.assertEqual([int(row["epoch"]) for row in rows], list(range(1, 51)))
        self.assertEqual(len({int(row["epoch"]) for row in rows}), 50)
        rows_by_epoch = {int(row["epoch"]): row for row in rows}
        self.assertEqual(rows_by_epoch[50]["best_epoch"], "17")
        self.assertEqual(ck.validate_weight_for_eval(root / "model" / "model_last.pth", "last", self.proto, tta=1)["epoch"], 50)
        self.assertEqual(ck.validate_weight_for_eval(root / "model" / "model_best.pth", "best", self.proto, tta=1)["epoch"], 17)

    def test_crash_halfway_through_last_write_recovers_from_resume_without_epoch_51(self):
        root = self.run_dir("crash_last")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 49, best_at_17)
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        resume_path = root / "model" / "model_resume.pth"
        best_bytes17 = best_path.read_bytes()
        original_torch_save = torch.save

        def flaky_save(obj, handle, *args, **kwargs):
            if "model_last.pth" in str(getattr(handle, "name", "")):
                handle.write(b"PARTIAL-LAST-WEIGHT-BYTES")
                handle.flush()
                raise OSError("simulated power loss while writing model_last.pth")
            return original_torch_save(obj, handle, *args, **kwargs)

        # 第 50 轮真实更新 + 真实验证后，resume(50) 已提交，写 last 到一半时“断电”。
        with unittest.mock.patch.object(torch, "save", flaky_save):
            with self.assertRaises(OSError):
                harness.step(50, metric=best_at_17(50))
        snapshot50 = cloned_state_dict(harness.module)
        self.assertFalse(last_path.exists(), "半写文件不得出现在正式路径")
        self.assert_no_tmp(resume_path.parent)
        self.assertTrue(resume_path.is_file())
        resume_payload = ck.read_checkpoint(resume_path)
        self.assertEqual((resume_payload["epoch"], resume_payload["next_batch"]), (50, 0))
        self.assertEqual(resume_payload["best"]["epoch"], 17)
        self.assertEqual(resume_payload["validation"]["miou_pct"], 55.0)
        self.assert_state_equal(resume_payload["state_dict"], snapshot50)
        self.assertEqual(best_path.read_bytes(), best_bytes17)
        self.assertFalse((root / "completion.json").exists())
        # 模拟断电残留的临时分片：finalize 不得把它当正式文件。
        stale = resume_path.parent / ".model_last.pth.deadbeef.tmp"
        stale.write_bytes(b"HALF-WRITTEN-GARBAGE")
        # 新进程启动：resume 已到第 50 轮 -> 直接用可核验末轮完整状态恢复收尾，不执行第 51 轮。
        restarted = RunHarness(root, self.proto, seed=777)
        outcome = restarted.start()
        self.assertEqual((outcome.action, outcome.status), ("completed", "completed"))
        self.assertTrue(outcome.ok)
        self.assertFalse(resume_path.exists())
        self.assertTrue(last_path.is_file())
        self.assertTrue(best_path.is_file())
        last_payload = ck.read_checkpoint(last_path)
        self.assertEqual((last_payload["role"], last_payload["epoch"], last_payload["validation"]["miou_pct"]),
                         ("last", 50, 55.0))
        self.assert_state_equal(last_payload["state_dict"], snapshot50, "重建的 last 必须是真实第 50 轮状态")
        self.assertEqual(last_payload["v3"]["weight_hash"], ck.state_dict_sha256(last_payload["state_dict"]))
        best_payload = ck.read_checkpoint(best_path)
        self.assertEqual((best_payload["role"], best_payload["epoch"]), ("best", 17))
        self.assertEqual(best_path.read_bytes(), best_bytes17, "旧 best 不得被末轮状态替换")
        manifest = completion_of(root)
        self.assertEqual((manifest["status"], manifest["best_epoch"], manifest["last_epoch"]), ("completed", 17, 50))
        self.assertEqual(manifest["roles"]["last"]["epoch"], 50)
        self.assertEqual(manifest["roles"]["last"]["weight_hash"], ck.state_dict_sha256(snapshot50))
        rows = ts.read_epochs_csv(root / "epochs.csv")[1]
        self.assertEqual([int(row["epoch"]) for row in rows], list(range(1, 51)))
        self.assertEqual(len({int(row["epoch"]) for row in rows}), 50)
        # 残留临时分片不被当作正式文件；再调 finalize 幂等完成。
        again = restarted.lifecycle.finalize()
        self.assertTrue(again.ok and again.already_completed)
        self.assertEqual(len(ts.read_epochs_csv(root / "epochs.csv")[1]), 50)
        self.assertTrue(stale.exists())  # 不擅删历史临时文件，但绝不读取为权重
        self.assertEqual(ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1, expected_epoch=50)["epoch"], 50)
        self.assertEqual(ck.validate_weight_for_eval(best_path, "best", self.proto, tta=1)["epoch"], 17)

    def test_crash_halfway_through_best_write_rebuilds_from_resume_at_restart(self):
        root = self.run_dir("crash_best")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 16, increasing)  # best=16=51.6，best 文件已存在
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        resume_path = root / "model" / "model_resume.pth"
        old_best = ck.read_checkpoint(best_path)
        self.assertEqual(old_best["epoch"], 16)
        original_torch_save = torch.save

        def flaky_save(obj, handle, *args, **kwargs):
            if "model_best.pth" in str(getattr(handle, "name", "")):
                handle.write(b"HALF-WRITTEN-BEST")
                handle.flush()
                raise OSError("simulated power loss while writing model_best.pth")
            return original_torch_save(obj, handle, *args, **kwargs)

        with unittest.mock.patch.object(torch, "save", flaky_save):
            with self.assertRaises(OSError):
                harness.step(17, metric=60.0)  # 严格提高，best=17；resume(17) 已先提交
        snapshot17 = cloned_state_dict(harness.module)
        # 写失败：旧 best（16）仍在，但 resume 已到 17 且 best 记录为 17。
        self.assertEqual(ck.read_checkpoint(best_path)["epoch"], 16)
        resume_payload = ck.read_checkpoint(resume_path)
        self.assertEqual((resume_payload["epoch"], resume_payload["best"]["epoch"]), (17, 17))
        self.assert_state_equal(resume_payload["state_dict"], snapshot17)
        self.assert_no_tmp(resume_path.parent)
        # 新进程恢复：resume 是第 17 轮完整边界，best 文件落后/缺失 -> 用 resume 的真实第 17 轮状态重建。
        restarted = RunHarness(root, self.proto, seed=888)
        resumed = restarted.start()
        self.assertEqual((resumed.action, resumed.status), ("resume", "resumed"))
        self.assertEqual(resumed.state.epoch, 17)
        self.assertEqual(resumed.state.best["epoch"], 17)
        rebuilt = ck.read_checkpoint(best_path)
        self.assertEqual((rebuilt["role"], rebuilt["epoch"], rebuilt["validation"]["miou_pct"]), ("best", 17, 60.0))
        self.assert_state_equal(rebuilt["state_dict"], snapshot17)
        self.assertEqual(blob(restarted.module.state_dict()), blob(snapshot17))
        # 继续 18..50（后续不再提高）：best 保持 17，last 为真实 50。
        restarted.run(18, 49, best_at_17)
        restarted.step(50, metric=best_at_17(50))
        self.assertEqual((restarted.lifecycle.state.best["epoch"], restarted.lifecycle.state.epoch), (17, 50))
        final = restarted.lifecycle.finalize()
        self.assertTrue(final.ok, final.problems)
        manifest = completion_of(root)
        self.assertEqual((manifest["status"], manifest["best_epoch"], manifest["last_epoch"]), ("completed", 17, 50))
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(best_path))["epoch"], 17)
        self.assertEqual(ck.weight_metadata(ck.read_checkpoint(last_path))["epoch"], 50)
        rows = ts.read_epochs_csv(root / "epochs.csv")[1]
        self.assertEqual([int(row["epoch"]) for row in rows], list(range(1, 51)))
        self.assertEqual(len({int(row["epoch"]) for row in rows}), 50)

    def test_missing_or_corrupt_old_best_never_substituted_by_last(self):
        cases = ("missing", "corrupt")
        for case in cases:
            with self.subTest(case=case):
                root = self.run_dir(f"oldbest_{case}")
                harness = RunHarness(root, self.proto)
                harness.start()
                harness.run(1, 50, best_at_17)
                best_path = root / "model" / "model_best.pth"
                last_path = root / "model" / "model_last.pth"
                resume_path = root / "model" / "model_resume.pth"
                last_bytes = last_path.read_bytes()
                last_payload = ck.read_checkpoint(last_path)
                resume_bytes = resume_path.read_bytes()
                if case == "missing":
                    best_path.unlink()
                else:
                    best_path.write_bytes(b"not-a-torch-checkpoint-partial")
                damaged_bytes = best_path.read_bytes() if best_path.exists() else None
                result = harness.lifecycle.finalize()
                self.assertFalse(result.ok, f"{case}: 旧 best 缺失/损坏不得标完成")
                self.assertEqual(result.status, "repair_needed")
                self.assertTrue(result.kept_resume)
                self.assertFalse(result.resume_deleted)
                self.assertTrue(any("model_best.pth" in item for item in result.problems), result.problems)
                # 唯一 resume、last 与旧 best 现场都不得被替换/删除。
                self.assertEqual(resume_path.read_bytes(), resume_bytes)
                self.assertEqual(last_path.read_bytes(), last_bytes)
                if case == "missing":
                    self.assertFalse(best_path.exists(), "缺失的旧 best 绝不能用末轮状态补写")
                else:
                    self.assertEqual(best_path.read_bytes(), damaged_bytes)
                self.assertEqual(ck.state_dict_sha256(ck.read_checkpoint(last_path)), ck.state_dict_sha256(last_payload))
                manifest = completion_of(root)
                self.assertEqual(manifest["status"], "repair_needed")
                self.assertEqual(manifest["best_epoch"], 17)
                self.assertTrue(manifest["resume_kept"])
                self.assertFalse(manifest["resume_deleted"])
                self.assertTrue(any("model_best.pth" in item for item in manifest["problems"]))
                # 再次启动仍是 repair_needed，不继续训练、不执行第 51 轮、不删 resume。
                again = ts.CheckpointLifecycle(root, protocol=self.proto, total_epochs=50)
                outcome = again.resume_or_finalize()
                self.assertEqual((outcome.action, outcome.status), ("repair_needed", "repair_needed"))
                self.assertTrue(resume_path.is_file())
                self.assertEqual(last_path.read_bytes(), last_bytes)
                self.assertEqual(completion_of(root)["status"], "repair_needed")
                # 收尾未通过时评测侧不得把 best/last 当正式权重使用。
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1)
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(best_path, "best", self.proto, tta=1)

    def test_missing_last_or_best50_rebuilt_from_resume(self):
        # (a) 旧 best=17 完好、last 缺失：仅重建 last，best 不变。
        root = self.run_dir("rebuild_last")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 50, best_at_17)
        snapshot50 = cloned_state_dict(harness.module)
        last_path = root / "model" / "model_last.pth"
        best_path = root / "model" / "model_best.pth"
        best_bytes = best_path.read_bytes()
        last_path.unlink()
        result = harness.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.resume_deleted)
        self.assertFalse((root / "model" / "model_resume.pth").exists())
        self.assertEqual(best_path.read_bytes(), best_bytes)
        rebuilt_last = ck.read_checkpoint(last_path)
        self.assertEqual((rebuilt_last["role"], rebuilt_last["epoch"], rebuilt_last["validation"]["miou_pct"]),
                         ("last", 50, 55.0))
        self.assert_state_equal(rebuilt_last["state_dict"], snapshot50)
        manifest = completion_of(root)
        self.assertEqual((manifest["best_epoch"], manifest["last_epoch"]), (17, 50))
        # (b) best=50 且 best/last 均缺失：resume 正是真实第 50 轮边界，可合法重建两者（不是拿他轮顶替）。
        root50 = self.run_dir("rebuild_best50")
        harness50 = RunHarness(root50, self.proto)
        harness50.start()
        harness50.run(1, 50, increasing)
        snapshot = cloned_state_dict(harness50.module)
        harness50.lifecycle.best_path.unlink()
        harness50.lifecycle.last_path.unlink()
        result50 = harness50.lifecycle.finalize()
        self.assertTrue(result50.ok, result50.problems)
        self.assertEqual(result50.status, "completed")
        self.assertTrue(result50.resume_deleted)
        rebuilt_best = ck.read_checkpoint(root50 / "model" / "model_best.pth")
        rebuilt_last = ck.read_checkpoint(root50 / "model" / "model_last.pth")
        self.assertEqual((rebuilt_best["role"], rebuilt_best["epoch"]), ("best", 50))
        self.assertEqual((rebuilt_last["role"], rebuilt_last["epoch"]), ("last", 50))
        self.assert_state_equal(rebuilt_best["state_dict"], snapshot)
        self.assert_state_equal(rebuilt_last["state_dict"], snapshot)
        self.assertEqual(ck.state_dict_sha256(rebuilt_best), ck.state_dict_sha256(rebuilt_last))
        manifest50 = completion_of(root50)
        self.assertEqual((manifest50["best_epoch"], manifest50["last_epoch"]), (50, 50))
        self.assertEqual(manifest50["roles"]["best"]["weight_hash"], manifest50["roles"]["last"]["weight_hash"])
        self.assertTrue((root50 / "epochs.csv").is_file())

    def test_retry_after_crash_before_resume_commit_no_duplicate_rows(self):
        root = self.run_dir("retry")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 2, increasing)
        root_csv = root / "epochs.csv"
        resume_path = root / "model" / "model_resume.pth"
        best_path = root / "model" / "model_best.pth"
        original_atomic = ck.atomic_torch_save
        calls = {"count": 0}

        def flaky_atomic(payload, path):
            if os.path.basename(str(path)) == ck.RESUME_FILENAME and calls["count"] == 0:
                calls["count"] += 1
                raise RuntimeError("simulated crash before resume commit point")
            return original_atomic(payload, path)

        with unittest.mock.patch.object(ck, "atomic_torch_save", flaky_atomic):
            with self.assertRaises(RuntimeError):
                harness.step(3, metric=increasing(3))
        # 崩溃时：CSV 第 3 行与场景第 3 轮已写（幂等重试需覆盖），但 resume 仍停在 epoch=2、best 文件仍为 2。
        rows_after_crash = ts.read_epochs_csv(root_csv)[1]
        self.assertEqual([int(row["epoch"]) for row in rows_after_crash], [1, 2, 3])
        self.assertEqual(rows_after_crash[2]["note"], "run-3")
        self.assertIn("epoch_03_clean", np.load(root / "scene_confusion.npz", allow_pickle=False).files)
        self.assertEqual(ck.read_checkpoint(resume_path)["epoch"], 2)
        self.assertEqual(ck.read_checkpoint(best_path)["epoch"], 2)
        self.assertEqual(harness.lifecycle.state.epoch, 2)
        self.assertFalse((root / "completion.json").exists())
        # 重试同一轮（不重复 optimizer step，模拟从第 2 轮 resume 后重跑第 3 轮）：替换同轮行，不追加。
        payload = ck.capture_rng_all(rank=0, world=1)
        metrics3 = metrics(increasing(3))
        harness.lifecycle.commit_epoch(
            epoch=3, model=harness.model, optimizer=harness.optimizer, scheduler=harness.scheduler,
            scaler=harness.scaler, validation=metrics3, init=harness.init,
            attempts=harness.attempts, updates=harness.updates,
            stats={"epoch": 3, "loss_sum": 1.7, "samples": 36, "retry": True}, rng=payload,
            row={"epoch": 3, "val_miou": increasing(3), "val_frames": 6019,
                 "global_updates": harness.updates, "note": "run-3-retry"},
            columns=harness.columns, scene_writer=harness.scene_writer)
        rows = ts.read_epochs_csv(root_csv)[1]
        self.assertEqual([int(row["epoch"]) for row in rows], [1, 2, 3])
        self.assertEqual(len(rows), len({int(row["epoch"]) for row in rows}))
        self.assertEqual(rows[2]["note"], "run-3-retry")
        self.assertEqual(rows[2]["best_epoch"], "3")
        self.assertEqual(float(rows[2]["best_miou"]), increasing(3))
        self.assertEqual(ck.read_checkpoint(resume_path)["epoch"], 3)
        self.assertEqual(ck.read_checkpoint(best_path)["epoch"], 3)
        self.assertEqual(harness.lifecycle.state.epoch, 3)
        self.assertEqual(harness.lifecycle.state.best["epoch"], 3)
        scene = np.load(root / "scene_confusion.npz", allow_pickle=False)
        self.assertEqual(sorted(key for key in scene.files if key.startswith("epoch_")),
                         ["epoch_01_clean", "epoch_02_clean", "epoch_03_clean"])
        scene.close()
        # 已提交 epoch 的幂等重放：相同 validation 再次 commit 不写任何文件。
        csv_bytes = root_csv.read_bytes()
        resume_bytes = resume_path.read_bytes()
        best_bytes = best_path.read_bytes()
        replayed = harness.lifecycle.commit_epoch(
            epoch=3, model=harness.model, optimizer=harness.optimizer, scheduler=harness.scheduler,
            scaler=harness.scaler, validation=metrics3, init=harness.init,
            attempts=harness.attempts, updates=harness.updates, rng=payload,
            row={"epoch": 3, "val_miou": -1.0, "val_frames": 1, "note": "should-not-write"},
            columns=harness.columns, scene_writer=lambda epoch: (_ for _ in ()).throw(AssertionError("重放不应重写场景")))
        self.assertEqual(replayed.epoch, 3)
        self.assertEqual(root_csv.read_bytes(), csv_bytes)
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        self.assertEqual(best_path.read_bytes(), best_bytes)
        with self.assertRaises(ck.CheckpointError):
            harness.lifecycle.commit_epoch(
                epoch=3, model=harness.model, optimizer=harness.optimizer, scheduler=harness.scheduler,
                scaler=harness.scaler, validation=metrics(999.0), init=harness.init,
                attempts=harness.attempts, updates=harness.updates, rng=payload)
        # 继续到 50 并收尾：每轮恰一行，无重复。
        harness.run(4, 50, increasing)
        self.assertEqual(harness.lifecycle.state.best["epoch"], 50)
        final = harness.lifecycle.finalize()
        self.assertTrue(final.ok, final.problems)
        rows = ts.read_epochs_csv(root_csv)[1]
        self.assertEqual([int(row["epoch"]) for row in rows], list(range(1, 51)))
        self.assertEqual(len({int(row["epoch"]) for row in rows}), 50)
        self.assertEqual({int(row["epoch"]): row for row in rows}[3]["note"], "run-3-retry")
        self.assertEqual({int(row["epoch"]): row for row in rows}[3]["best_epoch"], "3")
        manifest = completion_of(root)
        self.assertEqual((manifest["status"], manifest["best_epoch"], manifest["last_epoch"]), ("completed", 50, 50))
        self.assertFalse(resume_path.exists())


# --------------------------------------------------------------------------- 恢复状态
class ResumeStateTests(V3CheckpointTestBase):
    def test_mid_epoch_resume_restores_optimizer_scheduler_scaler_rng_stats(self):
        root = self.run_dir("mid_epoch")
        harness = RunHarness(root, self.proto)
        harness.start()
        # 前 4 批各 1 次尝试/1 次成功；第 5 批 2 次尝试/1 次成功（模拟 1 次 AMP 跳步，scheduler 只随 5 次成功更新）。
        for _ in range(4):
            harness.step(0, metric=50.0, commit=False, attempts_delta=1, updates_delta=1)
        harness.step(0, metric=50.0, commit=False, attempts_delta=2, updates_delta=1)
        harness.scaler.state["scale"] = torch.tensor(1.5)
        self.assertEqual((harness.attempts, harness.updates), (6, 5))
        model_snapshot = cloned_state_dict(harness.module)
        model_blob = blob(model_snapshot)
        optimizer_blob = blob(harness.optimizer.state_dict())
        scheduler_blob = blob(harness.scheduler.state_dict())
        scaler_blob = blob(harness.scaler.state_dict())
        stats = {"epoch": 0, "attempts": 6, "updates": 5, "amp_skipped": 1,
                 "loss_sum": 1.25, "loss_count": 5, "samples": 60,
                 "epoch_stats": {"losses": [0.25, 0.25, 0.25, 0.25, 0.25]}}
        rng = ck.capture_rng_all(rank=0, world=1)
        # 保存中段断点：epoch=0（当前 0 基轮），next_batch=5（已消费 5 批）；不推进 epoch、不写行/权重。
        saved_state = harness.lifecycle.save_resume(
            model=harness.model, optimizer=harness.optimizer, scheduler=harness.scheduler,
            scaler=harness.scaler, epoch=0, next_batch=5, attempts=harness.attempts,
            updates=harness.updates, stats=stats, rng=rng, init=harness.init)
        self.assertEqual((saved_state.epoch, saved_state.next_batch), (0, 5))
        expected_draws = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        resume_path = root / "model" / "model_resume.pth"
        self.assertTrue(resume_path.is_file())
        self.assertFalse((root / "model" / "model_best.pth").exists())
        self.assertFalse((root / "model" / "model_last.pth").exists())
        self.assertFalse((root / "epochs.csv").exists())
        payload = ck.read_checkpoint(resume_path)
        for key in ("state_dict", "optimizer", "scheduler", "scaler", "rng", "rng_by_rank",
                    "epoch", "next_batch", "attempts", "updates", "best", "stats", "records", "init"):
            self.assertIn(key, payload)
        self.assertEqual((payload["epoch"], payload["next_batch"], payload["attempts"], payload["updates"]),
                         (0, 5, 6, 5))
        self.assertEqual(payload["best"], {"epoch": None, "validation": None})
        self.assertEqual(payload["stats"], stats)
        self.assertEqual(payload["records"], {"epochs": [], "scene_epochs": []})
        self.assertEqual(payload["v3"]["progress"]["amp_skipped"], 1)
        self.assertEqual(payload["v3"]["progress"]["next_batch"], 5)
        self.assertEqual(payload["v3"]["progress"]["records"]["epochs"], [])
        self.assertEqual(payload["v3"]["role"], "resume")
        self.assertEqual(payload["v3"]["next_batch"], 5)
        self.assertEqual(set(payload["rng_by_rank"]), {"0"})
        self.assertEqual(blob(payload["scheduler"]), scheduler_blob)
        self.assertEqual(blob(payload["scaler"]), scaler_blob)
        # 中段 save_resume 不能冒进/回退已完成 epoch，也不能回退 next_batch。
        with self.assertRaises(ck.CheckpointError):
            harness.lifecycle.save_resume(model=harness.model, optimizer=harness.optimizer,
                                          scheduler=harness.scheduler, scaler=harness.scaler,
                                          epoch=1, next_batch=0, init=harness.init)
        with self.assertRaises(ck.CheckpointError):
            harness.lifecycle.save_resume(model=harness.model, optimizer=harness.optimizer,
                                          scheduler=harness.scheduler, scaler=harness.scaler,
                                          epoch=0, next_batch=4, init=harness.init)
        # 新进程/全新组件恢复：逐项核验 optimizer/scheduler/scaler/模型/RNG/进度。
        restarted = RunHarness(root, self.proto, seed=4242)
        outcome = restarted.start()
        self.assertEqual((outcome.action, outcome.status), ("resume", "resumed"))
        state = outcome.state
        self.assertEqual((state.epoch, state.next_batch, state.attempts, state.updates), (0, 5, 6, 5))
        self.assertEqual(state.best, {"epoch": None, "validation": None})
        self.assertEqual(state.stats, stats)
        self.assertEqual(state.init, harness.init)
        self.assertEqual(state.records, {"epochs": [], "scene_epochs": []})
        self.assertEqual((restarted.attempts, restarted.updates), (6, 5))
        self.assertEqual(blob(restarted.module.state_dict()), model_blob)
        self.assertEqual(blob(restarted.optimizer.state_dict()), optimizer_blob)
        self.assertEqual(blob(restarted.scheduler.state_dict()), scheduler_blob)
        self.assertEqual(blob(restarted.scaler.state_dict()), scaler_blob)
        actual_draws = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        self.assertEqual(actual_draws, expected_draws, "恢复后三套 RNG 应逐位重放")
        # scheduler 只随成功更新：6 次尝试、5 次成功 -> last_epoch=5（AMP 跳步未消耗调度）。
        self.assertEqual(payload["scheduler"]["last_epoch"], 5)
        self.assertEqual(restarted.scheduler.last_epoch, 5)
        # 继续消费余下批次并提交 epoch=1；commit 不改 scheduler/scaler 状态。
        for _ in range(5):
            restarted.step(1, metric=55.0, commit=False, attempts_delta=1, updates_delta=1)
        self.assertEqual((restarted.attempts, restarted.updates), (11, 10))
        self.assertEqual(restarted.scheduler.last_epoch, 10)
        sched_before_commit = blob(restarted.scheduler.state_dict())
        scaler_before_commit = blob(restarted.scaler.state_dict())
        restarted.lifecycle.commit_epoch(
            epoch=1, model=restarted.model, optimizer=restarted.optimizer,
            scheduler=restarted.scheduler, scaler=restarted.scaler, validation=metrics(55.0),
            init=restarted.init, attempts=11, updates=10,
            stats={"epoch": 1, "attempts": 11, "updates": 10, "amp_skipped": 1, "loss_sum": 2.5},
            rng=ck.capture_rng_all(rank=0, world=1),
            row={"epoch": 1, "val_miou": 55.0, "val_frames": 6019, "note": "after-mid-resume"},
            columns=restarted.columns, scene_writer=restarted.scene_writer)
        self.assertEqual(blob(restarted.scheduler.state_dict()), sched_before_commit)
        self.assertEqual(blob(restarted.scaler.state_dict()), scaler_before_commit)
        self.assertEqual((restarted.lifecycle.state.epoch, restarted.lifecycle.state.next_batch), (1, 0))
        self.assertEqual(restarted.lifecycle.state.best["epoch"], 1)
        self.assertEqual(restarted.lifecycle.state.stats["loss_sum"], 2.5)
        boundary = ck.read_checkpoint(resume_path)
        self.assertEqual((boundary["epoch"], boundary["next_batch"], boundary["attempts"], boundary["updates"]),
                         (1, 0, 11, 10))
        self.assertEqual(boundary["best"]["epoch"], 1)
        self.assertEqual(boundary["v3"]["progress"]["amp_skipped"], 1)
        rows = ts.read_epochs_csv(root / "epochs.csv")[1]
        self.assertEqual([int(row["epoch"]) for row in rows], [1])
        self.assertEqual(rows[0]["note"], "after-mid-resume")

    def test_resume_rejects_wrong_identity_protocol_scaler_and_total(self):
        root = self.run_dir("mismatch")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 12, increasing)
        resume_path = root / "model" / "model_resume.pth"
        resume_bytes = resume_path.read_bytes()
        self.assertFalse((root / "completion.json").exists())

        def fresh_components(protocol):
            other = RunHarness(root, protocol, seed=555)
            return other

        # 1) 不同 seed/协议（C01=s2）：身份/协议不匹配，拒绝续训。
        c01_proto = make_protocol("C01", C01_RUN)
        self.assertNotEqual(c01_proto["v3"]["protocol_hash"], self.proto["v3"]["protocol_hash"])
        bad = fresh_components(c01_proto)
        with self.assertRaises(ck.ResumeMismatchError):
            bad.start()
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        self.assertFalse((root / "completion.json").exists())
        # 2) 同 seed 但科学字段（max_lr）改动且重算合法 hash：完整协议不一致，拒绝续训。
        changed = copy.deepcopy(self.proto)
        changed["protocol"]["max_lr"] = 0.123
        changed["v3"]["protocol_hash"] = proto_mod.protocol_hash(changed)
        proto_mod.verify_config_protocol_hash(changed)
        bad2 = fresh_components(changed)
        with self.assertRaises(ck.ResumeMismatchError):
            bad2.start()
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        # 3) 同协议但训练总轮数不同（不静默改 OneCycle 计划）：拒绝。
        bad3 = RunHarness(root, self.proto, total_epochs=10, seed=556)
        with self.assertRaises(ck.ResumeMismatchError):
            bad3.start()
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        # 4) AMP/scaler 状态与当前协议不一致：拒绝。
        bad4 = RunHarness(root, self.proto, seed=557)
        bad4.scaler = None
        with self.assertRaises(ck.ResumeMismatchError):
            bad4.start()
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        # 5) 拒绝均不得破坏原 resume；正确协议的新进程仍可恢复。
        good = RunHarness(root, self.proto, seed=558)
        outcome = good.start()
        self.assertEqual((outcome.action, outcome.status), ("resume", "resumed"))
        self.assertEqual(outcome.state.epoch, 12)
        self.assertEqual(outcome.state.best["epoch"], 12)
        self.assertEqual(resume_path.read_bytes(), resume_bytes)
        self.assertEqual(blob(good.module.state_dict()), blob(harness.module.state_dict()))

    def test_ddp_unwrap_and_restore(self):
        root = self.run_dir("ddp")
        harness = RunHarness(root, self.proto, ddp=True)
        self.assertIsInstance(harness.model, FakeDDP)
        outcome = harness.start()
        self.assertEqual(outcome.action, "fresh")
        harness.run(1, 17, best_at_17)
        snapshot17 = cloned_state_dict(harness.module)
        best_payload = ck.read_checkpoint(root / "model" / "model_best.pth")
        self.assertTrue(all(not key.startswith("module.") for key in best_payload["state_dict"]))
        self.assert_state_equal(best_payload["state_dict"], snapshot17)
        # 41 中断后 DDP 包装器恢复：只经 .module.load_state_dict。
        restarted = RunHarness(root, self.proto, ddp=True, seed=321)
        self.assertIsInstance(restarted.model, FakeDDP)
        resumed = restarted.start()
        self.assertEqual((resumed.action, resumed.status), ("resume", "resumed"))
        self.assertEqual(resumed.state.epoch, 17)
        self.assert_state_equal(restarted.module.state_dict(), snapshot17)
        restarted.run(18, 49, best_at_17)
        # 旧 DDP 检查点可能带 module. 前缀：恢复时剥离（直接验证 _restore_payload 的兼容分支）。
        resume_payload = ck.read_checkpoint(root / "model" / "model_resume.pth")
        legacy_payload = copy.deepcopy(resume_payload)
        legacy_payload["state_dict"] = {f"module.{key}": value for key, value in resume_payload["state_dict"].items()}
        legacy_module = TinyModel()
        legacy_optimizer = torch.optim.AdamW(legacy_module.parameters(), lr=1e-2)
        legacy_scheduler = torch.optim.lr_scheduler.StepLR(legacy_optimizer, step_size=5, gamma=0.5)
        legacy_lifecycle = ts.CheckpointLifecycle(root, protocol=self.proto, total_epochs=50)
        legacy_lifecycle._restore_payload(
            legacy_payload, ts.TrainState(epoch=49, next_batch=0, attempts=resume_payload["attempts"],
                                          updates=resume_payload["updates"], best=resume_payload["best"],
                                          init=resume_payload["init"]),
            model=FakeDDP(legacy_module), optimizer=legacy_optimizer, scheduler=legacy_scheduler,
            scaler=FakeScaler())
        self.assert_state_equal(legacy_module.state_dict(), resume_payload["state_dict"])
        # 第 50 轮提交 -> last 为真实第 50 轮状态（快照在优化器更新之后取）。
        restarted.step(50, metric=best_at_17(50))
        snapshot50 = cloned_state_dict(restarted.module)
        last_payload = ck.read_checkpoint(root / "model" / "model_last.pth")
        self.assert_state_equal(last_payload["state_dict"], snapshot50)
        self.assertEqual(ck.weight_metadata(last_payload)["role"], "last")
        result = restarted.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(completion_of(root)["status"], "completed")
        self.assertEqual(ck.validate_weight_for_eval(root / "model" / "model_best.pth", "best", self.proto, tta=1)["epoch"], 17)
        self.assertEqual(ck.validate_weight_for_eval(root / "model" / "model_last.pth", "last", self.proto, tta=1)["epoch"], 50)
        self.assertFalse((root / "model" / "model_resume.pth").exists())  # 完整收尾后 resume 已删除

    def test_rng_by_rank_storage_and_per_rank_restore(self):
        root = self.run_dir("rng_ranks")
        proto = self.proto
        torch.manual_seed(10)
        random.seed(10)
        np.random.seed(10)
        base = TinyModel()
        initial = cloned_state_dict(base)
        model_a = TinyModel()
        model_a.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model_a.parameters(), lr=1e-2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        scaler = FakeScaler(2.0)
        # 两个 rank 各自不同的 RNG 状态。
        rng0 = ck.capture_rng(rank=0)
        expected0 = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        random.random()
        torch.rand(1)
        rng1 = ck.capture_rng(rank=1)
        expected1 = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        mapping = {"0": rng0, "1": rng1}
        lc0 = ts.CheckpointLifecycle(root, protocol=proto, rank=0, world=2, total_epochs=2)
        lc0.commit_epoch(
            epoch=1, model=model_a, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            validation=metrics(55.0), init={"initialization": "random"}, attempts=2, updates=2,
            rng=mapping)
        payload = ck.read_checkpoint(root / "model" / "model_resume.pth")
        self.assertEqual(payload["v3"]["progress"]["epoch"], 1)
        self.assertEqual(set(payload["rng_by_rank"]), {"0", "1"})
        self.assertEqual(blob(payload["rng_by_rank"]["0"]), blob(rng0))
        self.assertEqual(blob(payload["rng_by_rank"]["1"]), blob(rng1))
        self.assertEqual(blob(payload["rng"]), blob(rng0))  # 顶层 rng 保持旧加载器兼容（rank0 状态）
        self.assertEqual(payload["v3"]["rng_ranks"], ["0", "1"])
        # 各 rank 独立恢复自己的 RNG（这里直接验证恢复路径，不初始化真实分布式后端）。
        model_r0 = TinyModel()
        model_r0.load_state_dict(initial)
        opt_r0 = torch.optim.AdamW(model_r0.parameters(), lr=1e-2)
        sched_r0 = torch.optim.lr_scheduler.StepLR(opt_r0, step_size=5, gamma=0.5)
        lc_r0 = ts.CheckpointLifecycle(root, protocol=proto, rank=0, world=2, total_epochs=2)
        lc_r0._load_resume_payload(model=model_r0, optimizer=opt_r0, scheduler=sched_r0,
                                   scaler=FakeScaler(2.0), restore=True)
        actual0 = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        self.assertEqual(actual0, expected0, "rank0 应恢复 rank0 的 RNG")
        model_r1 = TinyModel()
        model_r1.load_state_dict(initial)
        opt_r1 = torch.optim.AdamW(model_r1.parameters(), lr=1e-2)
        sched_r1 = torch.optim.lr_scheduler.StepLR(opt_r1, step_size=5, gamma=0.5)
        lc_r1 = ts.CheckpointLifecycle(root, protocol=proto, rank=1, world=2, total_epochs=2)
        lc_r1._load_resume_payload(model=model_r1, optimizer=opt_r1, scheduler=sched_r1,
                                   scaler=FakeScaler(2.0), restore=True)
        actual1 = (torch.rand(3).tolist(), random.random(), float(np.random.rand(2).sum()))
        self.assertEqual(actual1, expected1, "rank1 应恢复 rank1 的 RNG，而不是复用 rank0")
        self.assertNotEqual(expected0, expected1)
        # 多卡缺少某个 rank 的 RNG：拒绝保存，且在写任何轮记录之前失败。
        root2 = self.run_dir("rng_missing")
        lc_missing = ts.CheckpointLifecycle(root2, protocol=proto, rank=0, world=2, total_epochs=2)
        with self.assertRaises(ck.CheckpointError):
            lc_missing.commit_epoch(
                epoch=1, model=model_a, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                validation=metrics(55.0), init={"initialization": "random"}, attempts=2, updates=2,
                rng={"0": rng0}, row={"epoch": 1, "val_miou": 55.0},
                columns=("epoch", "val_miou"))
        self.assertFalse((root2 / "epochs.csv").exists())
        self.assertFalse((root2 / "model" / "model_resume.pth").exists())
        self.assertFalse((root2 / "model" / "model_best.pth").exists())


# --------------------------------------------------------------------------- 评测校验/目录
class EvaluationValidationTests(V3CheckpointTestBase):
    def _finished_run(self, name: str = "evalrun"):
        root = self.run_dir(name)
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 50, best_at_17)
        snapshot17 = cloned_state_dict(harness.module)
        result = harness.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        return root, harness, snapshot17

    def test_eval_rejects_wrong_role_epoch_tta_identity_and_tampering(self):
        root, harness, snapshot17 = self._finished_run("eval_matrix")
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        base_identity = ck.identity_from_protocol(self.proto)
        # ---- 合法组合
        for role, path, expected_epoch, tta in (
                ("best", best_path, 17, 1), ("last", last_path, 50, 1), ("last", last_path, 50, 10)):
            meta = ck.validate_weight_for_eval(path, role, self.proto, expected_epoch=expected_epoch, tta=tta)
            self.assertEqual((meta["role"], meta["epoch"], meta["tta"]), (role, expected_epoch, tta))
            self.assertEqual(meta["protocol_hash"], self.proto["v3"]["protocol_hash"])
        # last 不传 expected_epoch 时必须等于正式第 50 轮。
        self.assertEqual(ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1)["epoch"], 50)
        # ---- 角色不匹配 / resume 不得评测
        for weight, role in ((best_path, "last"), (last_path, "best"), (best_path, "resume"),
                             (best_path, "BEST"), (best_path, ""), (best_path, None),
                             (best_path, "short_last")):
            with self.subTest(role=role):
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(weight, role, self.proto, tta=1)
        # 即使把 resume 文件改名/直接传入，schema/role 也不会被当成正式权重。
        fake_resume = root / "model" / "renamed_best.pth"
        torch.save(ck.read_checkpoint(best_path) | {"role": "resume", "schema": ck.SCHEMA_RESUME}, fake_resume)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(fake_resume, "best", self.proto, tta=1)
        # ---- epoch 严格匹配
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, expected_epoch=18, tta=1)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, expected_epoch=50, tta=1)
        for wrong_epoch in (17, 49, 51, 0):
            with self.assertRaises(ck.EvalWeightError):
                ck.validate_weight_for_eval(last_path, "last", self.proto, expected_epoch=wrong_epoch, tta=1)
        # ---- TTA 必须显式给出且符合角色策略（tta10 仅 last）
        for tta in (None, 2, 0, 5, 20, True, False, "1", 1.0):
            with self.subTest(tta=tta):
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(best_path, "best", self.proto, tta=tta)
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(last_path, "last", self.proto, tta=tta)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, expected_epoch=17, tta=10)
        # ---- 种子/协议/treatment/视野/模型/slot 不一致
        c01 = make_protocol("C01", C01_RUN)
        for role, path, epoch in (("best", best_path, 17), ("last", last_path, 50)):
            with self.assertRaises(ck.EvalWeightError):
                ck.validate_weight_for_eval(path, role, c01, expected_epoch=epoch, tta=1)
        for key, bad_value in (("seed", 24549501), ("treatment", "other_treatment"),
                               ("train_view", "only_front"), ("model", "F05a-V3"),
                               ("slot", "E02"), ("protocol_hash", "0" * 64),
                               ("run_id", "v3_other_run"), ("train_view", "none")):
            with self.subTest(identity_key=key, bad_value=bad_value):
                bad_identity = copy.deepcopy(base_identity)
                bad_identity[key] = bad_value
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(best_path, "best", identity=bad_identity,
                                                expected_epoch=17, tta=1)
                with self.assertRaises(ck.EvalWeightError):
                    ck.validate_weight_for_eval(last_path, "last", identity=bad_identity, tta=1)
        # 期望身份与协议冲突也拒绝。
        bad_identity = copy.deepcopy(base_identity)
        bad_identity["treatment"] = "other"
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, identity=bad_identity,
                                        expected_epoch=17, tta=1)
        # ---- 元数据/权重自洽性（传已加载 payload，不依赖 completion 文件）
        best_payload = ck.read_checkpoint(best_path)
        tampered = copy.deepcopy(best_payload)
        first_key = next(iter(tampered["state_dict"]))
        tampered["state_dict"][first_key] = tampered["state_dict"][first_key] + 1.0
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(tampered, "best", self.proto, expected_epoch=17, tta=1)
        nonfinite = copy.deepcopy(best_payload)
        nonfinite["validation"] = {"miou_pct": float("nan")}
        nonfinite["v3"]["validation"] = nonfinite["validation"]
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(nonfinite, "best", self.proto, expected_epoch=17, tta=1)
        missing_init = copy.deepcopy(best_payload)
        missing_init["init"] = None
        missing_init["v3"]["init"] = None
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(missing_init, "best", self.proto, expected_epoch=17, tta=1)
        no_hash = copy.deepcopy(best_payload)
        no_hash["weight_hash"] = None
        no_hash["v3"]["weight_hash"] = None
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(no_hash, "best", self.proto, expected_epoch=17, tta=1)
        # payload 字典（非路径）合法时也可评，返回 weight=None。
        meta = ck.validate_weight_for_eval(copy.deepcopy(best_payload), "best", self.proto,
                                           expected_epoch=17, tta=1)
        self.assertIsNone(meta["weight"])
        self.assertEqual((meta["role"], meta["epoch"], meta["weight_hash"]),
                         ("best", 17, ck.state_dict_sha256(best_payload)))
        # 不存在的权重路径。
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(root / "model" / "does_not_exist.pth", "best", self.proto, tta=1)

    def test_eval_rejects_repair_needed_and_tampered_file_after_completion(self):
        # 完整收尾后篡改 best 文件：weight_hash 与 completion 登记均能识别；finalize 重查转 repair_needed。
        root, harness, _ = self._finished_run("eval_tamper")
        best_path = root / "model" / "model_best.pth"
        last_path = root / "model" / "model_last.pth"
        payload = ck.read_checkpoint(best_path)
        key = next(iter(payload["state_dict"]))
        payload["state_dict"][key] = payload["state_dict"][key] + 2.0
        torch.save(payload, best_path)  # 非原子坏写：模拟权重被外部替换/损坏
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, expected_epoch=17, tta=1)
        # last 仍有效，但 completion 已被 finalize 重查为 repair_needed 后，两角色都不得再当正式权重。
        check = harness.lifecycle.finalize()
        self.assertFalse(check.ok)
        self.assertEqual(check.status, "repair_needed")
        self.assertEqual(completion_of(root)["status"], "repair_needed")
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(last_path, "last", self.proto, tta=1)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(best_path, "best", self.proto, tta=1)
        # 缺失旧 best（best=17，resume 在第 50 轮）：收尾 repair_needed，last 也不能被评测。
        root2 = self.run_dir("eval_repair")
        h2 = RunHarness(root2, self.proto)
        h2.start()
        h2.run(1, 50, best_at_17)
        (root2 / "model" / "model_best.pth").unlink()
        result = h2.lifecycle.finalize()
        self.assertFalse(result.ok)
        self.assertEqual(result.status, "repair_needed")
        last2 = root2 / "model" / "model_last.pth"
        self.assertTrue(last2.is_file())
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(last2, "last", self.proto, tta=1)
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(last2, "last", self.proto, tta=10)
        # 绕过 completion 校验也不能掩盖缺失：路径不存在直接失败。
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(root2 / "model" / "model_best.pth", "best", self.proto, tta=1)

    def test_evaluation_output_dir_layout_isolation_and_conflicts(self):
        run_dir = self.run_dir("eval_layout")
        run_id = "v3_e01_layout"
        ph = "a" * 64
        wh = "b" * 64
        path = ck.evaluation_output_dir(
            run_dir, run_id=run_id, role="last", tta=10, condition="clean", head="fused",
            epoch=50, protocol_hash=ph, weight_hash=wh)
        self.assertEqual(path, run_dir / "eval" / "last" / "tta10" / "clean" / "fused")
        self.assertTrue(path.is_dir())
        marker = path / ck.EVAL_IDENTITY_FILENAME
        self.assertTrue(marker.is_file())
        stored = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(stored["schema"], ck.SCHEMA_EVAL_OUTPUT)
        self.assertEqual(stored["identity"], {"schema": ck.SCHEMA_EVAL_OUTPUT, "run_id": run_id,
                                              "role": "last", "tta": 10, "condition": "clean",
                                              "head": "fused", "epoch": 50,
                                              "protocol_hash": ph, "weight_hash": wh})
        # 同身份幂等复用；不重写 marker。
        before = marker.read_bytes()
        again = ck.evaluation_output_dir(
            run_dir, run_id=run_id, role="last", tta=10, condition="clean", head="fused",
            epoch=50, protocol_hash=ph, weight_hash=wh)
        self.assertEqual(again, path)
        self.assertEqual(marker.read_bytes(), before)
        # 同一路径不同权重身份（epoch / hash）禁止覆盖。
        for change in ({"epoch": 49}, {"protocol_hash": "c" * 64}, {"weight_hash": "d" * 64}):
            kwargs = {"run_id": run_id, "role": "last", "tta": 10, "condition": "clean",
                      "head": "fused", "epoch": 50, "protocol_hash": ph, "weight_hash": wh}
            kwargs.update(change)
            with self.subTest(change=change):
                with self.assertRaises(ck.EvalOutputConflictError):
                    ck.evaluation_output_dir(run_dir, **kwargs)
        self.assertEqual(marker.read_bytes(), before)
        # 同一路径不同 run_id：completion 不存在时由已有 marker 拒绝。
        with self.assertRaises(ck.EvalOutputConflictError):
            ck.evaluation_output_dir(run_dir, run_id="v3_other_run", role="last", tta=10,
                                     condition="clean", head="fused", epoch=50,
                                     protocol_hash=ph, weight_hash=wh)
        # 省略 epoch/hash 的调用复用已登记身份，不降低既有约束。
        simple = ck.evaluation_output_dir(run_dir, run_id=run_id, role="last", tta=10,
                                          condition="clean", head="fused")
        self.assertEqual(simple, path)
        self.assertEqual(marker.read_bytes(), before)
        with self.assertRaises(ck.EvalOutputConflictError):
            ck.evaluation_output_dir(run_dir, run_id=run_id, role="last", tta=10,
                                     condition="clean", head="fused", epoch=48)
        # role × tta × condition × head 路径互不覆盖。
        variants = {
            "best/tta1/clean/fused": dict(role="best", tta=1, condition="clean", head="fused"),
            "best/tta1/only_front/fused": dict(role="best", tta=1, condition="only_front", head="fused"),
            "best/tta1/none/fused": dict(role="best", tta=1, condition="none", head="fused"),
            "last/tta1/clean/fused": dict(role="last", tta=1, condition="clean", head="fused"),
            "last/tta10/only_front/fused": dict(role="last", tta=10, condition="only_front", head="fused"),
            "last/tta10/none/fused": dict(role="last", tta=10, condition="none", head="fused"),
            "last/tta10/clean/point": dict(role="last", tta=10, condition="clean", head="point"),
        }
        seen = {path}
        for label, spec in variants.items():
            directory = ck.evaluation_output_dir(run_dir, run_id=run_id, **spec)
            expected = run_dir / "eval" / spec["role"] / f"tta{spec['tta']}" / spec["condition"] / spec["head"]
            self.assertEqual(directory, expected, label)
            self.assertTrue(directory.is_dir())
            self.assertTrue((directory / ck.EVAL_IDENTITY_FILENAME).is_file())
            self.assertNotIn(directory, seen, label)
            seen.add(directory)
        # root 已是 --out .../eval 时不再重复拼 eval。
        same = ck.evaluation_output_dir(run_dir / "eval", run_id=run_id, role="last", tta=10,
                                        condition="clean", head="fused", epoch=50,
                                        protocol_hash=ph, weight_hash=wh)
        self.assertEqual(same, path)
        # 已存在非空但没有身份标记的目录：拒绝覆盖。
        foreign_root = self.run_dir("eval_foreign")
        foreign = foreign_root / "eval" / "best" / "tta1" / "clean" / "fused"
        foreign.mkdir(parents=True)
        (foreign / "old_result.txt").write_text("legacy result", encoding="utf-8")
        with self.assertRaises(ck.EvalOutputConflictError):
            ck.evaluation_output_dir(foreign_root, run_id=run_id, role="best", tta=1,
                                     condition="clean", head="fused")
        self.assertEqual((foreign / "old_result.txt").read_text(encoding="utf-8"), "legacy result")
        # 非法段名 / 角色 / tta 防止路径穿越与伪角色。
        invalid = [
            dict(run_id="../evil", role="best", tta=1, condition="clean", head="fused"),
            dict(run_id="..", role="best", tta=1, condition="clean", head="fused"),
            dict(run_id=run_id, role="best", tta=1, condition="../clean", head="fused"),
            dict(run_id=run_id, role="best", tta=1, condition="clean", head="a/b"),
            dict(run_id=run_id, role="best", tta=1, condition="clean", head="a\\b"),
            dict(run_id=run_id, role="best", tta=1, condition="", head="fused"),
            dict(run_id=run_id, role="resume", tta=1, condition="clean", head="fused"),
            dict(run_id=run_id, role="last", tta=5, condition="clean", head="fused"),
            dict(run_id=run_id, role="last", tta=True, condition="clean", head="fused"),
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ck.CheckpointError):
                    ck.evaluation_output_dir(run_dir, **kwargs)
        self.assertFalse((self.tmp / "evil").exists())
        # run 目录存在 completion.json 时核对 run_id 冲突。
        finished_run, _, _ = self._finished_run("eval_layout_finished")
        with self.assertRaises(ck.EvalOutputConflictError):
            ck.evaluation_output_dir(finished_run, run_id="v3_not_this_run", role="last",
                                     tta=10, condition="clean", head="fused")
        good = ck.evaluation_output_dir(finished_run, run_id=DEFAULT_RUN, role="last", tta=10,
                                        condition="clean", head="fused", epoch=50,
                                        protocol_hash=self.proto["v3"]["protocol_hash"],
                                        weight_hash=ck.weight_metadata(ck.read_checkpoint(finished_run / "model" / "model_last.pth"))["weight_hash"])
        self.assertEqual(good, finished_run / "eval" / "last" / "tta10" / "clean" / "fused")
        # create=False 只计算路径，不创建/不写 marker。
        dry = ck.evaluation_output_dir(run_dir, run_id=run_id, role="best", tta=1,
                                       condition="clean", head="dry_head", create=False)
        self.assertEqual(dry, run_dir / "eval" / "best" / "tta1" / "clean" / "dry_head")
        self.assertFalse(dry.exists())


# --------------------------------------------------------------------------- 场景格式/收尾记录
class RecordFormatTests(V3CheckpointTestBase):
    def test_pure_point_scene_format_and_missing_archive_detected(self):
        root = self.run_dir("point_scene")
        short = RunHarness(root, self.proto, total_epochs=10, scene_style="point")
        short.start()
        short.run(1, 10, increasing)
        # P 风格：scene_confusion.npz 仅最新 epoch + scenes/epoch_EEE.npz 归档。
        latest = np.load(root / "scene_confusion.npz", allow_pickle=False)
        self.assertEqual(int(latest["epoch"]), 10)
        self.assertEqual(latest["matrix"].shape, (2, 16, 16))
        latest.close()
        for epoch in range(1, 11):
            self.assertTrue((root / "scenes" / f"epoch_{epoch:03d}.npz").is_file())
        result = short.lifecycle.finalize()
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.status, "completed_short_run")
        self.assertTrue(result.kept_resume)
        manifest = completion_of(root)
        self.assertEqual(manifest["records"]["epochs"], list(range(1, 11)))
        # 删掉历史一轮场景归档：再次 finalize 必须发现场景矩阵缺失并标 repair_needed，不删 resume。
        (root / "scenes" / "epoch_005.npz").unlink()
        broken = short.lifecycle.finalize()
        self.assertFalse(broken.ok)
        self.assertEqual(broken.status, "repair_needed")
        self.assertTrue(any("scene_confusion.npz" in item and "5" in item for item in broken.problems),
                        broken.problems)
        self.assertTrue((root / "model" / "model_resume.pth").is_file())
        self.assertEqual(completion_of(root)["status"], "repair_needed")
        with self.assertRaises(ck.EvalWeightError):
            ck.validate_weight_for_eval(root / "model" / "model_best.pth", "best", self.proto, tta=1)

    def test_epochs_csv_missing_or_duplicate_detected_at_finalize(self):
        root = self.run_dir("csv_broken")
        harness = RunHarness(root, self.proto)
        harness.start()
        harness.run(1, 50, best_at_17)
        csv_path = root / "epochs.csv"
        original = csv_path.read_bytes()
        # 追加重复的第 50 行 -> finalize 必须发现重复并 repair_needed，保留 resume。
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\r\n").writerow(["50", "55.0", "6019", "17", "60.0", "100", "dup"])
        result = harness.lifecycle.finalize()
        self.assertFalse(result.ok)
        self.assertEqual(result.status, "repair_needed")
        self.assertTrue(any("重复" in item for item in result.problems), result.problems)
        self.assertTrue((root / "model" / "model_resume.pth").is_file())
        self.assertEqual(completion_of(root)["status"], "repair_needed")
        # 恢复原 CSV 后再 finalize 可正常完成（幂等可重试）。
        csv_path.write_bytes(original)
        repaired = harness.lifecycle.finalize()
        self.assertTrue(repaired.ok, repaired.problems)
        self.assertEqual(repaired.status, "completed")
        self.assertFalse((root / "model" / "model_resume.pth").exists())
        self.assertEqual(len(ts.read_epochs_csv(csv_path)[1]), 50)

    def test_pure_point_style_short_run_after_crash_reuses_same_csv_row(self):
        # P 风格：中段 save_resume（首步） + 轮末 commit_epoch；CSV 行不被旧 append 重复。
        root = self.run_dir("p_style")
        harness = RunHarness(root, self.proto, total_epochs=50, scene_style="point")
        harness.start()
        # 第 1 轮中段：首步成功后保存 resume（epoch=0,next_batch=1）。
        harness.step(0, metric=0.0, commit=False, attempts_delta=1, updates_delta=1)
        first_step_rng = ck.capture_rng_all(rank=0, world=1)
        harness.lifecycle.save_resume(
            model=harness.model, optimizer=harness.optimizer, scheduler=harness.scheduler,
            scaler=harness.scaler, epoch=0, next_batch=1, attempts=harness.attempts,
            updates=harness.updates, stats={"epoch": 0, "loss_sum": 0.1, "samples": 12},
            rng=first_step_rng, init=harness.init)
        mid_payload = ck.read_checkpoint(root / "model" / "model_resume.pth")
        self.assertEqual((mid_payload["epoch"], mid_payload["next_batch"]), (0, 1))
        self.assertFalse((root / "epochs.csv").exists())
        # 继续完成第 1 轮余下批次与提交。
        harness.attempts = 1
        harness.updates = 1
        for _ in range(9):
            harness.optimizer_step()
            harness.attempts += 1
            harness.updates += 1
        harness.lifecycle.commit_epoch(
            epoch=1, model=harness.model, optimizer=harness.optimizer,
            scheduler=harness.scheduler, scaler=harness.scaler, validation=metrics(55.0),
            init=harness.init, attempts=harness.attempts, updates=harness.updates,
            stats={"epoch": 1, "loss_sum": 1.0, "samples": 120},
            rng=ck.capture_rng_all(rank=0, world=1),
            row={"epoch": 1, "val_miou": 55.0, "val_frames": 6019, "note": "point-epoch-1"},
            columns=harness.columns, scene_writer=harness.scene_writer)
        self.assertEqual((harness.lifecycle.state.epoch, harness.lifecycle.state.next_batch), (1, 0))
        boundary = ck.read_checkpoint(root / "model" / "model_resume.pth")
        self.assertEqual((boundary["epoch"], boundary["next_batch"]), (1, 0))
        rows = ts.read_epochs_csv(root / "epochs.csv")[1]
        self.assertEqual([int(row["epoch"]) for row in rows], [1])
        self.assertEqual(rows[0]["best_epoch"], "1")
        self.assertEqual(int(np.load(root / "scene_confusion.npz", allow_pickle=False)["epoch"]), 1)
        self.assertTrue((root / "scenes" / "epoch_001.npz").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
