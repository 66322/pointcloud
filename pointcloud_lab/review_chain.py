"""Continue an ordered list of separately sealed review grants after verified release."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from . import campaign, continuous_campaign, review_handoff
from .common import git_state, read_json, sha256, timestamp


def load_chain(manifest, digest):
    payload, actual = review_handoff.payload(manifest)
    if actual != digest or payload.get("schema") != "review_chain_v1" or not payload.get("stages"):
        raise ValueError("Expected the reviewed chain manifest and its SHA-256")
    stages = []
    destinations = set()
    project = review_handoff.PROJECT
    for row in payload["stages"]:
        if set(row) != {"grant", "sha256", "checkout"}:
            raise ValueError("A chain stage must identify its grant, digest and fixed checkout")
        path = review_handoff.fixed_location(row["grant"], project / "workspace/resources/research-plans")
        grant, grant_digest = review_handoff.payload(path)
        if grant_digest != row["sha256"] or grant.get("schema") != review_handoff.SCHEMA:
            raise ValueError("Chain stage does not match its approved review grant")
        checkout = Path(row["checkout"]).resolve(strict=True)
        if not checkout.is_relative_to(project.parent.resolve()):
            raise ValueError("Expected an existing checkout within the authorized server project tree")
        if git_state(checkout) != {"sha": grant["source"], "dirty": ""}:
            raise ValueError("Chain stage checkout differs from its approved source")
        out = review_handoff.fixed_location(grant["out"], project / "runs")
        if out in destinations:
            raise ValueError("A chain cannot repeat a run directory")
        destinations.add(out)
        stages.append((path, grant_digest, checkout, out))
    return stages


def released(out, digest):
    release = campaign.optional_json(out / "review_release.json")
    if not release:
        return False
    if (release.get("grant_sha256") != digest
            or release.get("increment_queue_sha256") != sha256(out / "queue.json")
            or not continuous_campaign.terminal(out)):
        raise ValueError("Existing stage release does not match its terminal run")
    return True


def next_action(out):
    status = (campaign.optional_json(out / "status.json") or {}).get("status")
    if status in review_handoff.FINISHED:
        return "release"
    if status == "paused_shared_error":
        raise RuntimeError(f"Shared failure stopped {out.name}. Repair before an explicit resume.")
    if (out / "queue.json").is_file():
        return "resume"
    if out.exists():
        raise ValueError(f"Partial stage directory needs review: {out}")
    return "watch"


def drive(stages, state_path, wait_home, seconds):
    wait_home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for path, digest, checkout, out in stages:
        if released(out, digest):
            continue
        campaign.atomic_json(state_path, {"stage": out.name, "status": "waiting", "at": timestamp()})
        while True:
            if released(out, digest):
                break
            try:
                with campaign.controller_lock(wait_home, out.name + ".lock"):
                    action = next_action(out)
            except RuntimeError as error:
                if "already owns" not in str(error):
                    raise
                sleep(seconds)
                continue
            args = [sys.executable, "-B", "-u", "-m", "pointcloud_lab.review_handoff", action,
                    "--grant", str(path), "--authorize", digest, "--poll-seconds", str(seconds)]
            if action != "release":
                args.append("--auto-release")
            campaign.atomic_json(state_path, {"stage": out.name, "status": action, "at": timestamp()})
            subprocess.run(args, cwd=checkout, env=env, check=True)
            if not released(out, digest):
                raise RuntimeError(f"Stage {out.name} did not publish a verified terminal release")
            break
    campaign.atomic_json(state_path, {"status": "completed", "at": timestamp()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--authorize", required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--check", action="store_true", help="Validate the exact chain without launching any work")
    args = parser.parse_args()
    project = review_handoff.PROJECT
    manifest = review_handoff.fixed_location(args.manifest, project / "workspace/resources/research-plans")
    stages = load_chain(manifest, args.authorize)
    if args.check:
        print("\n".join(out.name for _, _, _, out in stages))
        return
    if sys.platform != "linux" or args.poll_seconds < 5:
        parser.error("Execution requires Linux and a polling interval of at least five seconds")
    wait_home = project / "workspace/tmp/review-handoff"
    wait_home.mkdir(parents=True, exist_ok=True)
    state_path = wait_home / ("chain-" + args.authorize + ".json")
    with campaign.controller_lock(wait_home, "chain.lock"):
        try:
            drive(stages, state_path, wait_home, args.poll_seconds)
        except BaseException as error:
            state = campaign.optional_json(state_path) or {}
            campaign.atomic_json(state_path, dict(state, status="stopped", error=str(error), at=timestamp()))
            raise


if __name__ == "__main__":
    main()
