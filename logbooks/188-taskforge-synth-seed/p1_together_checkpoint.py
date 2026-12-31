# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the Together protocol note and time the first agentic readback."""

import argparse
import json
import time
from datetime import datetime, timedelta, timezone

from p1_monitor import snapshot
from rigging.filesystem.storage_path import StoragePath

TOGETHER_URL = "https://api.together.ai/v1"
TOGETHER_MODEL = "zai-org/GLM-5.3-Flash"
CHECKPOINT_DELAY = timedelta(minutes=30)
REPORT_BRIEFLY_EVERY = 300


def immutable_receipt(path: StoragePath, receipt: dict) -> None:
    """Keep an existing receipt intact if the job is replayed."""
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError(f"An existing receipt differs at {path.name}")
        return
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=StoragePath)
    parser.add_argument("job")
    parser.add_argument("agentic_start", type=datetime.fromisoformat)
    args = parser.parse_args()

    recovered = json.loads((args.runs / "together-recovery.json").read_text())
    provider = {"base_url": TOGETHER_URL, "model": TOGETHER_MODEL}
    if (
        recovered["teacher_provider"] != provider
        or any(recovered["judge"][name] != value for name, value in provider.items())
        or recovered["teacher_routes"]
        or not recovered["checkpoint_resume"]
        or recovered["slots"]["agentic"] != 100
    ):
        raise ValueError("The recovery metadata does not match the Together protocol")

    target = args.agentic_start + CHECKPOINT_DELAY
    report_prefix = args.runs / "protocol"
    note = {
        "job": args.job,
        "packet_sha256": recovered["packet_sha256"],
        "runtime": recovered["runtime"],
        "routes": dict.fromkeys(("author", "solver", "adversary", "judge"), provider),
        "teacher_readiness": "Hosted request retries only. West alias and scheduler metrics gates are disabled.",
        "checkpoint_resume": True,
        "agentic_harness": recovered["agentic_harness"],
        "agentic_started_at": args.agentic_start.isoformat(),
        "checkpoint_due_at": target.isoformat(),
        "protocol": "USER-1220-together",
    }
    immutable_receipt(report_prefix / "together-1220.json", note)
    print("P1_TOGETHER_PROTOCOL_VERIFIED", json.dumps(note, sort_keys=True), flush=True)

    until = time.monotonic()
    while (remaining := (target - datetime.now(timezone.utc)).total_seconds()) > 0:
        if time.monotonic() >= until:
            now = snapshot(args.runs, "agentic", {}, runs=args.runs / "agentic", target=100)
            print("P1_TOGETHER_PROGRESS", json.dumps(now, sort_keys=True), flush=True)
            until = time.monotonic() + REPORT_BRIEFLY_EVERY
        time.sleep(min(60, remaining))

    checkpoint = report_prefix / "agentic-together-30m.json"
    if checkpoint.exists():
        result = json.loads(checkpoint.read_text())
    else:
        result = snapshot(args.runs, "agentic", {}, runs=args.runs / "agentic", target=100)
        result.update(
            job=args.job,
            observed_at=datetime.now(timezone.utc).isoformat(),
            checkpoint_due_at=target.isoformat(),
            packet_sha256=recovered["packet_sha256"],
            runtime=recovered["runtime"],
        )
        immutable_receipt(checkpoint, result)
    print("P1_TOGETHER_30M", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
