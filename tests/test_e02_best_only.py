"""CPU regression for E02's frozen evaluator. Requires git object 84390cb."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e02_best_only as ep


class TestRecovery(unittest.TestCase):
    def test_frozen_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = ep.prepare_source(ROOT, Path(tmp))
            before = subprocess.check_output(["git", "-C", str(ROOT), "show", ep.SOURCE + ":" + ep.ENTRY]).decode()
            after = src.read_text(encoding="utf-8")
            self.assertEqual([i for i,(a,b) in enumerate(zip(before.splitlines(),after.splitlines()),1)
                              if a != b], [654,655,656])
            self.assertEqual(len(before.splitlines()),len(after.splitlines()))
            scope = dict(__file__=str(src), __name__="cpu_fixture")
            # Use the frozen frame_outputs and the unmodified vote logic.
            with patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules):
                sys.modules.pop("record", None)
                exec(compile(after, str(src), "exec"),scope)
                sys.modules["pointcept.datasets.utils"] = SimpleNamespace(collate_fn=lambda xs: xs[0])
                def model(_):
                    point = torch.eye(16)[:3]
                    fused = point[[1,0,2]]
                    values = dict(seg_logits=fused, point_logits=point, correction_gate=torch.tensor([0.1,0.7]),
                                  correction_mask=torch.tensor([True,True,False]))
                    for name in scope["LEVEL_NAMES"]:
                        values["lab_layer_rows_"+name] = 3
                        values["lab_layer_valid_"+name] = 2
                    return values
                frame = dict(segment=np.array([1,1,2]), original_mask=np.array([True,True,False]),
                             fragment_list=[{"index":torch.arange(3)}])
                outputs = scope["frame_outputs"](model, frame, torch.device("cpu"), collect_stats=True)
                self.assertTrue(torch.equal(outputs["fused"].argmax(-1),torch.tensor([1,0,2])))
            def aggregate(text):
                block = textwrap.dedent("\n".join(text.splitlines()[653:657]))
                vals = dict(outputs=outputs, np=np, layer_rows=np.zeros(4,dtype=np.int64),
                            layer_valid=np.zeros(4,dtype=np.int64), gate_hist=np.zeros(10), gate_count=0)
                for _ in range(2):
                    exec(block, vals)
                return vals
            with self.assertRaisesRegex(AttributeError, "astype"):
                aggregate(before)
            fixed = aggregate(after)
            self.assertEqual(fixed["layer_rows"].tolist(), [6]*4)
            self.assertEqual(fixed["layer_valid"].tolist(), [4]*4)
            self.assertEqual(fixed["gate_count"], 4)
            self.assertIsInstance(fixed["gate_hist"],np.ndarray)
            self.assertEqual(fixed["gate_hist"].sum(),4)

    def test_read_only_check_and_separate_output(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            stage = root / "runs/v3_stage1_20261221_r02"
            run = stage / ep.RUN
            for d in (stage/"configs",run/"model",root/"configs",root/"hub"):
                d.mkdir(parents=True)
            body = dict(epochs=50, gpus=1, batch_size=12, global_batch_size=12, seed=24549500)
            v3 = dict(enabled=True, slot="E02", train_view="six", protocol_hash="ph", run_id=ep.RUN)
            cfg = dict(id=ep.RUN, v3=v3, protocol=body)
            (stage/"configs"/(ep.RUN+".json")).write_text(json.dumps(cfg))
            (root/"configs/paths.local.json").write_text(json.dumps({k:str(root) for k in
                  ("ditr_root","data_root","info","config","hf_cache")}))
            (run/"model/model_best.pth").write_bytes(b"not a checkpoint")
            best = dict(epoch=30, validation=dict(miou_pct=81), weight_hash="wh")
            c = dict(run_id=ep.RUN, status="completed", full_protocol=True, completed_epochs=50,
                     protocol_hash="ph", roles=dict(best=best), best_epoch=30)
            (run/"completion.json").write_text(json.dumps(c))
            with (run/"epochs.csv").open("w",newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["epoch","steps_per_rank","peak_bytes_rank0"])
                w.writerows([i,2344,34*2**30] for i in range(1,51))
            failed = run/"eval/best/tta1/clean/fused/status.json"
            failed.parent.mkdir(parents=True)
            failed.write_text('{"status":"failed"}')
            real = subprocess.check_output(["git","-C",str(ROOT),"show",ep.SOURCE+":"+ep.ENTRY])
            def output(cmd,**kw):
                if cmd[0]=="git":
                    return real
                self.assertEqual(cmd[0],"nvidia-smi")
                return ""
            saved = {p:p.read_bytes() for p in root.rglob("*") if p.is_file()}
            dest = root/"separate"
            argv = ["recovery","--repo",str(root),"--output",str(dest)]
            with patch.object(sys,"argv",argv), patch.object(subprocess,"check_output",side_effect=output), \
                 patch.object(subprocess,"run") as launch, patch.object(ep,"prepare_source",return_value=dest/ep.ENTRY):
                ep.main()
                launch.assert_not_called()
                self.assertFalse(dest.exists())
                with patch.object(ep,"verify_outputs") as verified:
                    argv.append("--eval")
                    ep.main()
                    self.assertEqual(launch.call_count,1)
                    cmd = launch.call_args.args[0]
                    self.assertTrue(cmd[3].endswith("evaluate.py"))
                    self.assertNotIn("--resume",cmd)
                    self.assertEqual(cmd[cmd.index("--out")+1],str(dest/"eval"))
                    self.assertEqual(cmd[-8:],["--condition","clean","--head","fused","--tta","1","--gpu","0"])
                    self.assertEqual(cmd[cmd.index("--weight-role")+1],"best")
                    verified.assert_called_once_with(dest/"eval/best/tta1/clean",c)
                    with self.assertRaisesRegex(ValueError,"已存在"):
                        ep.main()
                    self.assertEqual(launch.call_count,1)
            self.assertEqual(saved,{p:p.read_bytes() for p in saved})

    def test_receipt_identity(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            d = Path(tmp)
            best = dict(epoch=33, weight_hash="wh")
            c = dict(roles=dict(best=best),protocol_hash="ph")
            meta = dict(best, run_id=ep.RUN, role="best",tta=1,protocol_hash="ph")
            checks = dict(outside_changes_zero=True,closed_equals_point=True)
            scores = {h:dict(overall=dict(miou_pct=80.0,labelled_points=150248550)) for h in ep.HEADS}
            for head in ep.HEADS:
                dest=d/head
                dest.mkdir()
                st = dict(status="completed",role="best",head=head,condition="clean",tta=1)
                summary = dict(st, run_id=ep.RUN,v3_weight=meta,frames=6019,scenes=150,test_aug_count=1,
                               outputs=scores,gate=dict(count=3,histogram=[2,1]),
                               comparison=dict(hard_checks=checks,transitions=dict(labelled_points=150248550)))
                (dest/"status.json").write_text(json.dumps(st))
                (dest/"summary.json").write_text(json.dumps(summary))
            ep.verify_outputs(d,c)
            meta["weight_hash"]="wrong"
            (dest/"summary.json").write_text(json.dumps(summary))
            self.assertRaises(ValueError,ep.verify_outputs,d,c)


if __name__ == "__main__":
    unittest.main()
