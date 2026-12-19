# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one immutable queue on a surviving host. Only an audited block advances the cursor."""

import argparse
import fcntl
import shutil
import sys
import time
from collections import Counter

from common import CODE, RESERVE, ROOT, read, save
from queue_plan import (
    DEADLINE,
    FIRST,
    LAST,
    PREP_BUDGET,
    QUEUE_SHA,
    RESERVE_BYTES,
    TOTAL,
    WORKERS,
    blocks,
    digest,
    length,
    limits,
)
from supervise import supervise

BUDGET = TOTAL - PREP_BUDGET
COUNTS = ("drawn", "attempted", "qualified", "failed", "deferred", "unresolved", "controls", "retries")
# Controller loss and confirmed cleanup warnings consume a finite restart allowance per block.
DELAYS = (30, 120, 180, 180, 180, 180)


def stop(root):
    if (root / "pause").exists():
        return "requested pause"
    if shutil.disk_usage(root).free < RESERVE_BYTES:
        return "disk limit"
    if time.time() + RESERVE + 5 > DEADLINE:
        return "time limit"
    return ""


def package(root, pos):
    receipt = read(root / "packages" / f"{pos}.json")
    path = root / "packages" / f"{pos}.zip"
    assert receipt["bundle"] == read(root / "packages/1.json")["bundle"]
    assert receipt["size"] == path.stat().st_size
    return receipt


def block_limits(root, pos, remaining):
    receipt = package(root, pos)
    return dict(
        sha=receipt["sha"],
        queue=QUEUE_SHA,
        start=pos,
        seconds=remaining,
        deadline=DEADLINE,
        control_seconds=900,
        workers=WORKERS,
    )


def admit(block):
    root = block.parent.parent
    limits(root)
    actual = read(block / "limits.json")
    assert actual == block_limits(root, int(block.name), actual["seconds"])
    assert 0 < actual["seconds"] <= BUDGET
    return actual


def stage_cost(root):
    attempts = [read(p) for p in (root / "staging").glob("prep-*.json")]
    assert attempts and all(r["deleted"] and r["seconds"] > 0 for r in attempts)
    total = sum(r["seconds"] for r in attempts)
    assert total <= PREP_BUDGET
    return total


def probe_cost(root):
    return sum(read(p)["seconds"] for p in (root / "cutoff-checks").glob("probe-*.json"))


def check_seal(block, pos, bounds):
    summary = read(block / "sealed.json")
    assert summary["limits"] == bounds and summary["drawn"] == length(pos)
    assert summary["pending"] == 0 and 0 <= summary["debit"] <= bounds["seconds"]
    assert digest(block / "outcomes.csv") == summary["outcomes_sha"]
    assert (block / "evidence.zip").stat().st_size == summary["archive_bytes"]
    return summary


def run(root, dispatch=supervise):
    limits(root)
    staging = stage_cost(root)
    # Keep the original control allowance unchanged. Probes use only spare setup time.
    assert staging + probe_cost(root) <= PREP_BUDGET
    inventory = read(root / "inventory.json")
    assert inventory["packaged"] + inventory["deferred"] == LAST - FIRST + 1
    assert inventory["staging_seconds"] == staging
    remaining = BUDGET
    totals = Counter()
    state = root / "status.json"

    def update(pos, reason):
        save(
            state,
            dict(
                at=time.time(),
                queue=QUEUE_SHA,
                staging_seconds=staging,
                next_position=pos,
                sealed_counts=dict(totals),
                sealed_control_debit=round(BUDGET - remaining, 3),
                stop=reason,
            ),
        )

    for pos in blocks():
        block = root / "blocks" / str(pos)
        bounds = block_limits(root, pos, remaining)
        block.mkdir(parents=True, exist_ok=True)
        if (block / "limits.json").exists():
            assert admit(block) == bounds
        else:
            assert not any(block.iterdir())
            save(block / "limits.json", bounds)
        if not (block / "sealed.json").exists():
            reason = stop(root)
            if remaining < RESERVE + 5:
                reason = "budget"
            update(pos, reason)
            if reason:
                return 2
            print("Starting block", pos, "remaining control hours", round(remaining / 3600, 2), flush=True)
            command = [sys.executable, "-B", str(CODE / "queue_controls.py"), "run"]
            code = dispatch(block, command, delays=DELAYS, admit=admit)
            if code:
                update(pos, "controller stopped, inspect block")
                return code
        stats = check_seal(block, pos, bounds)
        totals.update({k: stats[k] for k in COUNTS})
        remaining = round(remaining - stats["debit"], 3)
        assert remaining >= 0 and staging + BUDGET - remaining <= TOTAL
        print("Sealed through queue position", pos + length(pos) - 1, "totals", dict(totals), flush=True)
    assert totals["drawn"] == LAST - FIRST + 1
    update(LAST + 1, "finished")
    return 0


def status(root):
    state = read(root / "status.json")
    print("Sealed blocks", state["sealed_counts"], "stop", state["stop"] or "none")
    probes = probe_cost(root)
    if probes:
        print("Separate network checks included in ledger (seconds)", round(probes, 3))
    debit = state["sealed_control_debit"] + state["staging_seconds"] + probes
    done = state["sealed_counts"].get("drawn", 0)
    passed = state["sealed_counts"].get("qualified", 0)
    path = root / "blocks" / str(state["next_position"]) / "progress.json"
    if path.exists():
        current = read(path)
        print(
            "Current block",
            state["next_position"],
            {k: current[k] for k in ("finished", "qualified", "attempts", "workers", "stop")},
        )
        debit += (current["charged_hours"] + current["cleanup_buffer_hours"]) * 3600
        done += current["finished"] + len(read(path.with_name("holds.json")))
        passed += current["qualified"]
        print("Active reservations in hours", current["reserved_hours"])
    print("Processed including holds", done, "of", LAST - FIRST + 1, "qualified", passed)
    print("Cumulative ledger including cleanup margins (hours)", round(debit / 3600, 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("run", "status"))
    if cli.parse_args().action == "status":
        status(ROOT)
    else:
        with (ROOT / "job.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(run(ROOT))
