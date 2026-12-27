"""Reproduce CPU-only observations against gemini b7a40e6. No real data or jobs."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from unittest.mock import patch
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "full_training"
NEXT = FT / "experiments/next_stage"
sys.path.insert(0, str(FT))
from experiments.next_stage.common.litept_backbone import BatchedPointROPEWindowBlock
from experiments.next_stage.gpu0_queue import GPU0SequentialQueue, DEFAULT_QUEUE_FILE
from experiments.next_stage.runtime.fast_data import FastNuScenesDataset, RING_CAMERAS, fast_mix3d_collate_fn
from experiments.next_stage.runtime.fast_eval import GPUBincountSliceEvaluator
from experiments.next_stage.stage1_analysis.e02_and_baseline_audit import inspect_existing_e02_or_summaries
from experiments.next_stage.stage4_point_teacher_distill.models import LitePTSAM2VINOPointTeacherModel

from experiments.next_stage.stage3_litept_region_ditr.models import mix3d_safe_scale_pool
from experiments.next_stage.stage5_6_expansions.models_stage6 import (
    E6_1_CameraFailureSelfDistillModel, FixedBudgetTopKSelectiveRefiner,
)


@torch.no_grad()
def frame_isolation_and_teacher():
    # Two original frames share a Mix3D parent. Only frame 0 has an observation.
    fid = torch.tensor([0, 1])
    parent = torch.tensor([0, 0])
    valid = torch.tensor([True, False])
    _, seen, _ = mix3d_safe_scale_pool(torch.ones(2,1), valid, parent, fid, 1)
    blind_shared = (~valid) & seen[parent] & (fid >= 0)
    print("S3 mixed parent, eligible for propagation", blind_shared.tolist())

    # Fixed gate values straddle both E6-1 thresholds. Observe the actual target.
    ref = E6_1_CameraFailureSelfDistillModel._update_and_query_ema_teacher
    holder = SimpleNamespace(_ema_holder={}, point_head=torch.nn.Linear(3,16), ema_momentum=0.996)
    gate = torch.tensor([0.,0.2,0.34,0.5,0.75,0.9])
    seen = torch.tensor([False,True,True,True,True,True])
    mask = ~seen | (gate < 0.35)
    pts = torch.ones(6,3)
    a = ref(holder,pts,torch.zeros(6,16),gate)
    holder._ema_holder = {}  # identical student and EMA initialization for the paired query
    b = ref(holder,pts,torch.eye(16)[:6],gate)
    print("E6-1 changed target rows overall / in distillation mask",
          int((a!=b).any(1).sum()), int((a[mask]!=b[mask]).any(1).sum()))

    # Under the registered default 20% budget, select two points in each frame.
    # Inspect the tensor before the zero-initialized output projection.
    mod = FixedBudgetTopKSelectiveRefiner().eval()
    xyz = torch.zeros(20,3)
    xyz[10:,0] = 4.0
    coarse = torch.zeros(20,16)
    coarse[:,0] = 10.
    coarse[[0,1,10,11],0] = 0.
    frame = torch.arange(20)//10
    fixed = (coarse,torch.zeros(20,72),torch.zeros(20,1024),torch.zeros(20,9))
    captured = []
    hook = mod.local_graph.register_forward_pre_hook(lambda model,args: captured.append(args[0][:2,-4:].clone()))
    mod(*fixed,xyz,frame)
    xyz[10:,0] += 1.
    mod(*fixed,xyz,frame)
    hook.remove()
    print("E6-3 moving only the other frame changes fixed-frame relative geometry",
          float((captured[0]-captured[1]).abs().max()))


def statuses(tmp):
    original = json.loads(DEFAULT_QUEUE_FILE.read_text(encoding="utf-8"))
    print("tasks / registered checks", len(original["tasks"]),
          sum(bool(t.get("self_check_command")) for t in original["tasks"]))
    e02 = tmp / "run"
    e02.mkdir()
    (e02 / "completion.json").write_text('{"status":"completed","completed_epochs":50}')
    status = e02 / "eval/best/tta1/clean/fused"
    status.mkdir(parents=True)
    (status / "status.json").write_text('{"status":"failed","error":"Tensor.astype"}')
    files = tmp / "paths.json"
    files.write_text(json.dumps({"data_root":str(tmp), "e02_run_dir":str(e02), "weight":str(files)}))
    task = original["tasks"][0]
    q = tmp / "one.json"
    q.write_text(json.dumps({**original, "tasks":[task]}))
    queue = GPU0SequentialQueue(q, run_root=tmp / "private", paths_file=files)
    with patch.object(queue, "_execute_shell", side_effect=AssertionError("No external commands")):
        queue.run_all()
    print("failed eval, reported task", queue.state["tasks"][task["id"]]["status"])
    print("empty baseline analysis", inspect_existing_e02_or_summaries({}, tmp / "baseline"))
    for mode in ("train_star", "eval_star"):
        result = subprocess.run([sys.executable, "-B", str(FT / "reproduction/R01_litept/collect.py"),
                                 "--stage", mode, "--self-check"], capture_output=True, text=True)
        print(mode, result.returncode, result.stderr.splitlines()[-1:])


def coverage(tmp):
    (tmp / "raw").mkdir()
    (tmp / "info").mkdir()
    pts = np.random.default_rng(5).uniform(-6,6,(256,5)).astype(np.float32)
    pts[:,2] += 12
    pts.tofile(tmp / "raw/points.bin")
    np.full(256, 17, np.uint8).tofile(tmp / "raw/labels.bin")
    cams = {c:dict(data_path="unused", camera_intrinsics=np.array([[16,0,70],[0,16,42],[0,0,1]]),
                   sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=np.zeros(3)) for c in RING_CAMERAS}
    rows = [dict(lidar_path="points.bin", gt_segment_path="labels.bin", lidar_token=str(i),
                 token=f"sample{i}", cams=cams) for i in range(2)]
    (tmp / "info/nuscenes_infos_10sweeps_val.pkl").write_bytes(pickle.dumps(rows))
    with patch("experiments.next_stage.runtime.fast_data._fast_imread_and_resize",
               return_value=(np.full((84,140,3),32,np.uint8), (84,140))):
        for with_images in (True,False):
            ds = FastNuScenesDataset(tmp, split="val", with_images=with_images, image_hw=(84,140))
            b = fast_mix3d_collate_fn([ds[0],ds[1]])
            ev = GPUBincountSliceEvaluator(len(ds.scene_tokens), torch.device("cpu"))
            ev.update(b, {"seg_logits":torch.zeros(len(b["segment"]),16)})
            report = ev.finalize()
            print("image / inferred scenes / visible / blind", with_images, ds.scene_tokens,
                  b["raw_clean_mask"].any(-1).sum().item(), report["slices"]["fov_blind6"]["labelled_points"])


@torch.no_grad()
def window_and_resume():
    torch.manual_seed(17)
    block = BatchedPointROPEWindowBlock(72, num_heads=4, window_size=64).eval()
    features = torch.randn(145, 72)
    grid = torch.zeros(145,3,dtype=torch.long)
    grid[:,0] = torch.arange(145)
    def forward(prefix):
        i = 17-prefix
        states = dict(feat=features[i:].clone(), coord=grid[i:]*0.05, grid_coord=grid[i:],
                      batch_ids=(torch.arange(128+prefix) >= prefix).long() if prefix else torch.zeros(128,dtype=torch.long))
        return block(states)["feat"][-128:]
    d = (forward(0)-forward(17)).abs()
    print("same 128 rows, preceding frame 0/17 rows, max abs / changed rows",
          float(d.max()), int((d.amax(1)>1e-5).sum()))
    s4 = NEXT / "stage4_point_teacher_distill/configs/s4_litept_sam2_vino_point_teacher_50ep.json"
    cfg = json.loads(s4.read_text(encoding="utf-8"))
    model = LitePTSAM2VINOPointTeacherModel(cfg, {}, self_check=True)
    keys = model.state_dict()
    missing = model.load_state_dict(keys, strict=True).missing_keys
    print("S4 omitted auxiliary keys", sum(k.startswith("_train_only_aux.") for k in missing),
          "examples", missing[:4])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        statuses(Path(temp))
        coverage(Path(temp))
        window_and_resume()
        frame_isolation_and_teacher()
