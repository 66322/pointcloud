import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pointcloud_lab.artifact_cleanup import automatic_policy, finalize_queue, validate_training_review
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.eval_conditions import condition_description
from pointcloud_lab.phase4_campaign import expand, reuse_prior, same_runtime_snapshot

ROOT = Path(__file__).resolve().parents[1]
SUITE = "configs/training/phase4_b1_b25_suite.json"


def finished_run(root):
    jobs = []
    for method in ("control", "probe", "shared", "failed_validation", "held"):
        train = "train_" + method
        for kind, identifier, deps in (("train", train, []), ("eval", "eval_" + method, [train])):
            here = root / "jobs" / identifier
            here.mkdir(parents=True)
            status = "failed" if kind == "eval" and method == "failed_validation" else "completed"
            job = dict(id=identifier, kind=kind, method=method, output=str(here), status=status,
                       dependencies=deps, proposal=False, phase="suite")
            if kind == "train":
                job.update(checkpoint_layout="split", protected_weight=method == "control",
                           discard_weight_reason="archived positional probe" if method == "probe" else None)
                (here / "model").mkdir()
                for filename in ("model_last.pth", "model_resume.pth"):
                    (here / "model" / filename).write_bytes(b"checkpoint")
            else:
                job.update(train_job=train, condition="clean", camera_count=6, shift_x=0.)
            jobs.append(job)
            write_json(here / "status.json", {"status": status})
            write_json(here / "summary.json", {"optimizer_updates": 3} if kind == "train"
                       else {"miou_pct": 1., "macc_pct": 2., "oa_pct": 3.})
    write_json(root / "queue.json", {"jobs": jobs})
    write_json(root / "status.json", {"status": "completed_with_failures"})
    write_json(root / "summary.json", {"results": []})
    return jobs


class RetentionAndLaunchTests(unittest.TestCase):
    def test_identical_training_code_can_reuse_across_controller_revisions(self):
        with tempfile.TemporaryDirectory() as temp:
            older, newer = [Path(temp) / folder for folder in ("older", "newer")]
            for root in (older, newer):
                code = root / "code"
                (code / "pointcloud_lab").mkdir(parents=True)
                (code / "configs/experiments").mkdir(parents=True)
                (code / "pointcloud_lab/train.py").write_text("same training", encoding="utf-8")
                (code / "pointcloud_lab/phase4_campaign.py").write_text(root.name, encoding="utf-8")
                write_json(code / "configs/experiments/default_assignment.json", {"assignment": "official"})
            self.assertTrue(same_runtime_snapshot(newer, older))
            (newer / "code/pointcloud_lab/train.py").write_text("changed training", encoding="utf-8")
            self.assertFalse(same_runtime_snapshot(newer, older))

    def test_training_evidence_and_future_and_sibling_references_gate_each_file(self):
        with tempfile.TemporaryDirectory() as temp:
            runs = Path(temp).resolve()
            root = runs / "screen"
            jobs = finished_run(root)
            review = {"schema": 1, "training": {
                "train_shared": {"weights": "D", "reason": "complete probe"},
                "train_held": {"weights": "D", "reason": "queued teacher", "future_dependencies": ["distillation"]}}}
            write_json(root / "retention_review.json", review)
            shared = root / "jobs/train_shared/model/model_last.pth"
            sibling = runs / "teacher_transfer"
            (sibling / "jobs/eval").mkdir(parents=True)
            write_json(sibling / "queue.json", {"jobs": [{"output": str(sibling / "jobs/eval")}]})
            write_json(sibling / "jobs/eval/provenance.json", {"paths": {"weight": str(shared)}})
            summary = finalize_queue(root, jobs, runs)
            self.assertEqual(summary["removed_checkpoint_files"], 4)
            self.assertGreater(summary["reclaimed_bytes"], 0)
            self.assertTrue(shared.exists())
            self.assertTrue((root / "jobs/train_control/model/model_last.pth").exists())
            self.assertTrue((root / "jobs/train_failed_validation/model/model_resume.pth").exists())
            self.assertTrue((root / "jobs/train_held/model/model_resume.pth").exists())
            evidence = root / "evidence"
            state = read_json(evidence / "weight_retention.json")
            self.assertEqual(state["train_probe"]["artifacts"]["weights"]["state"], "cleaned")
            self.assertEqual(state["train_shared"]["artifacts"]["weights"]["class"], "B")
            self.assertEqual(state["train_control"]["artifacts"]["weights"]["class"], "A")
            self.assertEqual(state["train_failed_validation"]["artifacts"]["resume"]["class"], "C")
            self.assertTrue((evidence / "jobs/eval_probe/summary.json").exists())
            self.assertEqual(finalize_queue(root, jobs, runs)["removed"], 0)
            invalid = {"schema": 1, "training": {"train_control": {"weights": "D", "reason": "probe"}}}
            with self.assertRaisesRegex(ValueError, "Protected baseline"):
                validate_training_review(invalid, jobs)

    def test_reuses_closed_success_without_weights_and_blocks_extra_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            prior = base / "old"
            jobs = finished_run(prior)
            new = base / "new"
            paths, tokens = {"weight": "official"}, ["a", "b"]
            protocol = {"id": "base", "seed": 20261101, "epochs": 2, "methods": ["control", "probe"]}
            for root in (prior, new):
                (root / "code").mkdir(parents=True)
                write_json(root / "code/snapshot.json", {"source_git": {"sha": "same", "dirty": ""}})
                write_json(root / "paths.json", paths)
                write_json(root / "tokens.json", tokens)
            weight = prior / "jobs/train_probe/model/model_last.pth"
            write_json(prior / "jobs/train_probe/experiment.json", {"method": "probe", "protocol": protocol})
            write_json(prior / "jobs/eval_probe/provenance.json", {
                "tokens": tokens, "paths": {"weight": str(weight)}, "evaluation_condition": condition_description()})
            write_json(new / "suite_protocol.json", protocol)
            finalize_queue(prior, jobs, base)
            # A controller may exit after unlinking and before saving its aggregate state.
            (prior / "artifact_state.json").unlink()
            train, evaluation = [dict(next(j for j in jobs if j["id"] == name), status="pending")
                                 for name in ("train_probe", "eval_probe")]
            more = dict(evaluation, id="extra", condition="camera_3", camera_count=3)
            matched = reuse_prior(new, prior, [train, evaluation, more], paths, tokens)
            self.assertEqual(matched, ["train_probe", "eval_probe"])
            self.assertFalse(train["weights_available"])
            self.assertEqual(more["status"], "blocked")
            self.assertFalse(weight.exists())

    def test_runbook_launch_line_reaches_real_parser_and_mixed_queue(self):
        shell = shutil.which("bash")
        if sys.platform == "win32":
            git_path = Path(subprocess.check_output(["git", "--exec-path"], text=True).strip())
            shell = str(git_path.parents[2] / "bin/bash.exe")
        if not shell or not Path(shell).is_file():
            self.skipTest("bash not available")
        book = (ROOT / "docs/PROPOSAL_RUNBOOK.md").read_text(encoding="utf-8")
        launch = next(line for line in book.replace("\\\n", " ").splitlines()
                      if line.startswith("bash scripts/start_campaign.sh phase4_occlusion_24ep_r01"))
        parsed = subprocess.run([shell, "-c", f'suite={SUITE}; run=sample_previous; {launch} --preview'],
                                cwd=ROOT, check=True, encoding="utf-8", capture_output=True)
        self.assertEqual(json.loads(parsed.stdout)["jobs"], {"train": 4, "eval": 33})
        suite = read_json(ROOT / SUITE)
        _, jobs, pending = expand(suite, ROOT, ROOT / "not_created", ["EXP-B-IMG", "EXP-L-RECOVERY", "EXP-D4"], {})
        self.assertIn("b1_anyup_official", pending["EXP-B-IMG"])
        self.assertEqual({job["kind"] for job in jobs}, {"train", "eval", "cpu_diag"})


if __name__ == "__main__":
    unittest.main()
