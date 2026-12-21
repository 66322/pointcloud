"""Run the two unconditional V3 stage-1 jobs serially on one selected physical GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import configgen


STAGE1 = (("E01", "E01_s1_d0_v3_r01"), ("E02", "E02_s1_f05a_v3_r01"))
DINO_REPO = "timm/vit_large_patch14_reg4_dinov2.lvd142m"


def read_json(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def plans(run_root, paths, gpu, code_commit=None):
    for slot, run_id in STAGE1:
        yield configgen.dry_run(
            slot, run_id, run_root=run_root, config_out_dir=run_root / "configs",
            paths=str(paths), gpu=gpu, eval_gpu=gpu, nproc=1,
            python_exe=sys.executable, code_commit=code_commit,
        )


def completed_training(plan):
    directory = Path(plan["run_dir"])
    completion = read_json(directory / "completion.json")
    if completion.get("status") != "completed":
        return None
    if (completion.get("run_id") != plan["run_id"]
            or completion.get("protocol_hash") != plan["protocol_hash"]
            or completion.get("full_protocol") is not True
            or completion.get("completed_epochs") != plan["effective_config"]["protocol"]["epochs"]):
        raise RuntimeError(f"Completion does not match the full training protocol: {directory}")
    for role in ("best", "last"):
        if not Path(plan["output_dirs"]["weights"][role]).is_file():
            raise RuntimeError(f"Completed training is missing {role} weights: {directory}")
        if not completion.get("roles", {}).get(role, {}).get("weight_hash"):
            raise RuntimeError(f"Completion is missing {role} weight identity: {directory}")
    return completion


def completed_evaluation(plan, evaluation, completion):
    output = Path(evaluation["output_dir"])
    heads = configgen.FAMILY_EVAL[plan["family"]]["heads"]
    for head in heads:
        directory = output.parent / head
        status = read_json(directory / "status.json")
        summary = read_json(directory / "summary.json")
        identity = summary.get("v3_weight") or {}
        if (status.get("status") != "completed" or status.get("head") != head
                or status.get("role") != evaluation["role"]
                or status.get("condition") != evaluation["condition"]
                or status.get("tta") != evaluation["tta"]
                or identity.get("run_id") != plan["run_id"]
                or identity.get("role") != evaluation["role"]
                or identity.get("tta") != evaluation["tta"]
                or identity.get("protocol_hash") != plan["protocol_hash"]
                or identity.get("weight_hash") != completion["roles"][evaluation["role"]]["weight_hash"]):
            return False
    return True


def run_command(command, env, cwd, gpu, gpu_idle):
    if env.get("CUDA_VISIBLE_DEVICES") != gpu:
        raise RuntimeError(f"Refusing command outside the selected GPU {gpu}")
    if not gpu_idle(gpu):
        raise RuntimeError(f"GPU {gpu} is occupied. Rerun the same queue when it is free.")
    print(f"[GPU {gpu}] {command}", flush=True)
    subprocess.run(command, cwd=cwd, env={**os.environ, **env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
                   check=True)


def prepare_dino_cache(paths):
    """Bind and check the author-weight cache before creating any training output."""
    home = Path(paths["hf_cache"])
    cache = home / "hub"
    os.environ.update(HF_HOME=str(home), HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1")
    from huggingface_hub import try_to_load_from_cache

    for filename in ("model.safetensors", "pytorch_model.bin"):
        weight = try_to_load_from_cache(DINO_REPO, filename, cache_dir=str(cache))
        if isinstance(weight, str) and Path(weight).is_file():
            print(f"[queue] DINOv2 pretrained cache: {weight}", flush=True)
            return
    raise RuntimeError(f"Missing DINOv2 pretrained weights in {cache}. "
                       "Populate the cache using the CPU timm command in "
                       "experiments/fusion/_ditr_base/README.md before launching the queue.")


def run_plan(plan, gpu, gpu_idle, atomic_json):
    directory = Path(plan["run_dir"])
    completion = completed_training(plan)
    if completion is None:
        command = list(plan["command"])
        if directory.exists():
            if not Path(plan["output_dirs"]["weights"]["resume"]).is_file():
                raise RuntimeError(f"Existing run has no resumable checkpoint. Inspect {directory}")
            command.append("--resume")
        run_command(command, plan["env"], plan["cwd"], gpu, gpu_idle)
        completion = completed_training(plan)
        if completion is None:
            raise RuntimeError(f"Training exited without verified full completion: {directory}")
    else:
        print(f"[skip] {plan['run_id']} full training already completed", flush=True)

    for evaluation in plan["eval_plans"]:
        if completed_evaluation(plan, evaluation, completion):
            print(f"[skip] {plan['run_id']} {evaluation['label']}", flush=True)
            continue
        run_command(evaluation["command"], evaluation["env"], plan["cwd"], gpu, gpu_idle)
        if not completed_evaluation(plan, evaluation, completion):
            raise RuntimeError(f"Evaluation exited without all expected receipts: {evaluation['output_dir']}")

    summary_path = directory / "summary.json"
    summary = read_json(summary_path)
    if summary:
        summary["eval_status"] = "completed"
        atomic_json(summary_path, summary)
    print(f"[done] {plan['run_id']} training and planned evaluations completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    args = parser.parse_args()
    paths = args.paths.resolve()
    run_root = args.run_root.resolve()
    try:
        code_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=configgen.ROOT, text=True).strip()
        if args.mode == "plan":
            for plan in plans(run_root, paths, args.gpu, code_commit):
                print(plan["shell"])
                for evaluation in plan["eval_plans"]:
                    print(evaluation["shell"])
            return 0

        if sys.platform != "linux":
            raise RuntimeError("The training queue runs on the Linux GPU server")
        selected = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selected is not None and selected != args.gpu:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES={selected!r} conflicts with --gpu {args.gpu}")
        # Share the existing project device lock and occupancy check with diagnostic queues.
        sys.path.insert(0, str(configgen.ROOT.parent))
        from pointcloud_lab.campaign import atomic_json, controller_lock, gpu_idle, project_gpu_lock
        from experiments.fusion._ditr_base import paths as ditr_paths

        resolved_paths = ditr_paths.load(paths)
        ditr_paths.samples_file(resolved_paths)
        prepare_dino_cache(resolved_paths)
        run_root.mkdir(parents=True, exist_ok=True)
        with controller_lock(run_root), project_gpu_lock(run_root, diagnostic_gpu=args.gpu):
            print(f"[queue] code={code_commit}, GPU={args.gpu}, root={run_root}", flush=True)
            for plan in plans(run_root, paths, args.gpu, code_commit):
                run_plan(plan, args.gpu, gpu_idle, atomic_json)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[queue stopped] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
