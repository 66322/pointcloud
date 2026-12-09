from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pointcloud_lab import research_resources, review_chain, review_handoff
from pointcloud_lab.common import sha256, write_json


class ResearchAssetsTest(unittest.TestCase):
    def test_resume_verifies_before_publish_and_preserves_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "checkpoint.pth"
            part = target.with_suffix(".pth.part")
            part.write_bytes(b"pre")
            reference = target.with_suffix(".trusted")
            reference.write_bytes(b"pretrained")
            env = {"HTTPS_PROXY": "http://proxy.invalid:3128"}

            def resumed(args, *, env, check):
                self.assertIn("--continue-at", args)
                self.assertIn("--proto-redir", args)
                self.assertEqual(env["HTTPS_PROXY"], "http://proxy.invalid:3128")
                self.assertEqual(part.read_bytes(), b"pre")
                with part.open("ab") as stream:
                    stream.write(b"trained")

            with patch.object(research_resources.subprocess, "run", side_effect=resumed) as fetch:
                research_resources.fetch_weight(target, "https://models.invalid/checkpoint", 10, sha256(reference), env)
                research_resources.fetch_weight(target, "https://models.invalid/checkpoint", 10, sha256(reference), env)
                fetch.assert_called_once()
            self.assertEqual(target.read_bytes(), reference.read_bytes())
            self.assertFalse(part.exists())
            with self.assertRaisesRegex(ValueError, "Existing target"):
                research_resources.fetch_weight(target, "https://models.invalid/checkpoint", 9, sha256(reference), env)


class ResearchChainTest(unittest.TestCase):
    def test_exact_chain_continues_only_after_verified_release(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory).resolve()
            grants = project / "workspace/resources/research-plans"
            grants.mkdir(parents=True)
            stages = []
            for index in range(2):
                path = grants / f"wave-{index}.json"
                write_json(path, {"schema": review_handoff.SCHEMA, "source": "pinned",
                                  "out": str(project / "runs" / f"wave-{index}")})
                stages.append({"grant": str(path), "sha256": sha256(path), "checkout": str(project)})
            manifest = grants / "chain.json"
            write_json(manifest, {"schema": "review_chain_v1", "stages": stages})
            with (patch.object(review_handoff, "PROJECT", project),
                  patch.object(review_chain, "git_state", return_value={"sha": "pinned", "dirty": ""})):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    review_chain.load_chain(manifest, "invalid")
                verified = review_chain.load_chain(manifest, sha256(manifest))
            calls = []

            def finish(command, **_):
                position = len(calls)
                _, digest, _, output = verified[position]
                calls.append(command)
                if position:
                    self.assertTrue(review_chain.released(verified[0][3], verified[0][1]))
                output.mkdir(parents=True)
                queue = output / "queue.json"
                job_status = "completed" if position else "failed"
                write_json(queue, {"jobs": [{"id": "candidate", "status": job_status, "dependencies": []}]})
                write_json(output / "status.json", {"status": "completed" if position else "completed_with_failures"})
                write_json(output / "review_release.json",
                           {"grant_sha256": digest, "increment_queue_sha256": sha256(queue)})

            with patch.object(review_chain.subprocess, "run", side_effect=finish):
                review_chain.drive(verified, project / "status.json", project / "watchers", 5)
                review_chain.drive(verified, project / "status.json", project / "watchers", 5)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all("--auto-release" in cmd for cmd in calls))
            write_json(verified[0][3] / "queue.json", {"jobs": []})
            with self.assertRaisesRegex(ValueError, "terminal run"):
                review_chain.released(verified[0][3], verified[0][1])
