# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the P1 midpoint and terminal counts from published workpiece receipts."""

import argparse
import json
import time
from collections import Counter

from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import is_job_finished
from p1_screened_status import effective_slots, slot_status_paths
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from s3fs.utils import FileExpired

TARGETS = {"agentic": 100, "chat": 850}
RUNS = {"agentic": "agentic-v1", "chat": "chat-v1"}
TERMINAL = {"accepted", "held", "abandoned", "rejected"}


def snapshot(root, phase, previous, *, runs=None, target=None):
    if runs is None:
        runs = root / "p1" / RUNS[phase]
    fs, _ = filesystem_for(str(runs))
    fs.invalidate_cache()
    replacements = effective_slots(runs)
    for key in replacements:
        previous.pop(key, None)
    for key, path in slot_status_paths(runs, replacements):
        if key in previous and previous[key][0] != "held":
            continue
        try:
            status = json.loads(path.read_text())
            replacement = replacements.get(key)
            if replacement and status.get("terminal") == "held" and not status.get("source_finding"):
                workpiece = StoragePath(replacement["replacement_workpiece"])
                current = json.loads((workpiece.parent / "status.json").read_text())
                if current.get("terminal") != "held":
                    status = {}
        except (FileNotFoundError, FileExpired):
            # A concurrent checkpoint can atomically replace the object during this read.
            continue
        terminal = status.get("terminal")
        if terminal in TERMINAL:
            band = (status.get("difficulty") or {}).get("band", "UNMEASURED")
            previous[key] = terminal, band
        else:
            previous.pop(key, None)
    outcomes = Counter(outcome for outcome, _ in previous.values())
    bins = Counter(band for _, band in previous.values())
    accepted = Counter(band for outcome, band in previous.values() if outcome == "accepted")
    return {
        "phase": phase,
        "target": TARGETS[phase] if target is None else target,
        "terminal_seen": len(previous),
        "outcomes": dict(outcomes),
        "difficulty": dict(bins),
        "accepted_difficulty": dict(accepted),
    }


def monitor_wave(
    root: StoragePath,
    runs: StoragePath,
    name: JobName,
    target: int,
    *,
    phase: str = "chat",
    receipt_prefix: StoragePath | None = None,
):
    previous = {}
    output = receipt_prefix or runs / "pre-release/monitor"
    midpoint = output / "midpoint.json"
    client = iris_ctx().client
    while True:
        state = client.job_state(name)
        counts = snapshot(root, phase, previous, runs=runs, target=target)
        counts["job_state"] = state.value
        print("P1_WAVE_PROGRESS", json.dumps(counts, sort_keys=True), flush=True)
        if counts["terminal_seen"] >= (target + 1) // 2 and not midpoint.exists():
            midpoint.write_text(json.dumps(counts, sort_keys=True, indent=2))
            print("P1_WAVE_MIDPOINT", json.dumps(counts, sort_keys=True), flush=True)
        if is_job_finished(state):
            (output / "end.json").write_text(json.dumps(counts, sort_keys=True, indent=2))
            print("P1_WAVE_END", json.dumps(counts, sort_keys=True), flush=True)
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--wave-runs", type=StoragePath)
    parser.add_argument("--job-id", type=JobName.from_wire)
    parser.add_argument("--expected", type=int)
    parser.add_argument("--phase", choices=tuple(TARGETS), default="chat")
    parser.add_argument("--receipt-prefix", type=StoragePath)
    args = parser.parse_args()
    root = StoragePath(args.root)
    if any(value is not None for value in (args.wave_runs, args.job_id, args.expected)):
        if args.wave_runs is None or args.job_id is None or args.expected is None or args.expected < 1:
            parser.error("A repair wave needs its run directory, Iris job ID and expected slot count")
        monitor_wave(
            root,
            args.wave_runs,
            args.job_id,
            args.expected,
            phase=args.phase,
            receipt_prefix=args.receipt_prefix,
        )
        return
    previous = {phase: {} for phase in TARGETS}
    published = {
        (phase, stage)
        for phase in TARGETS
        for stage in ("midpoint", "end")
        if (root / "p1" / "monitor" / f"{phase}-{stage}.json").exists()
    }
    while len(published) != 2 * len(TARGETS):
        for phase, target in TARGETS.items():
            if (phase, "end") in published:
                continue
            counts = snapshot(root, phase, previous[phase])
            print("P1_WATCH_PROGRESS", json.dumps(counts, sort_keys=True), flush=True)
            for stage, threshold in (("midpoint", target // 2), ("end", target)):
                if counts["terminal_seen"] >= threshold and (phase, stage) not in published:
                    path = root / "p1" / "monitor" / f"{phase}-{stage}.json"
                    path.write_text(json.dumps(counts, sort_keys=True, indent=2))
                    print(f"P1_WATCH_{stage.upper()}", phase, json.dumps(counts, sort_keys=True), flush=True)
                    published.add((phase, stage))
        if len(published) < 2 * len(TARGETS):
            time.sleep(60)


if __name__ == "__main__":
    main()
