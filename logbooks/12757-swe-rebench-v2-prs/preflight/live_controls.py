# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Interrupt only our child controller, after a graded control and before the next sandbox opens."""

import argparse
import asyncio
import hashlib
import os
import signal
import time

import native
from batch import control, reconcile
from common import RESERVE, ROOT, read, save
from decision import NEXT, QUALIFIED, classify
from live_recovery import LABEL, PAIR_SHA, verify

ATTEMPTS = ROOT / "attempts"
INTERRUPTION = ROOT / "interruption.json"


def budget():
    # Both source rows were already local. No staging sandbox was used.
    return verify(ROOT), 0


def catalog():
    assert ROOT.name == "live-recovery-20261218"
    data = ROOT / "converted.json"
    assert hashlib.sha256(data.read_bytes()).hexdigest() == PAIR_SHA
    rows = {r["key"]: r for r in read(data)}
    assert [r["rank"] for r in rows.values()] == [3, 4]
    for row in rows.values():
        assert native.checked_task(row).labels["upstream_id"] == row["key"]
    return rows


class LivePair:
    capacity = staticmethod(native.capacity)
    absent = staticmethod(native.absent)
    catalog = staticmethod(catalog)

    @staticmethod
    async def live():
        return await native.live(LABEL)

    @staticmethod
    async def execute(row, kind, out, ref, rec):
        # One worker. The old sandbox has closed and the current reservation is durable.
        if not INTERRUPTION.exists():
            for file in ATTEMPTS.glob("*/*/receipt.json"):
                previous = read(file)
                if previous["closed"] and previous.get("reward") is not None:
                    assert previous["cutoff"] and read(out / "start.json") == rec
                    save(
                        INTERRUPTION,
                        dict(
                            at=time.time(),
                            completed=str(file.relative_to(ROOT)),
                            sha=hashlib.sha256(file.read_bytes()).hexdigest(),
                            interrupted=str(out.relative_to(ROOT)),
                        ),
                    )
                    print("Stopping controller before dispatch", kind, row["key"], flush=True)
                    os.kill(os.getpid(), signal.SIGKILL)
        print("Sending", kind, row["key"], "attempt", rec["number"], flush=True)
        result = await native.execute(row, kind, out, ref, rec, label=LABEL)
        print("Result", kind, row["key"], result["status"], result["seconds"], flush=True)
        return result


async def cleanup():
    assert await reconcile(LivePair)
    ids = {read(path)["sandbox"] for path in ATTEMPTS.glob("*/*/opened.json")}
    for sandbox in ids:
        assert await native.absent(sandbox)
    save(ROOT / "cleanup.json", dict(at=time.time(), confirmed_absent=len(ids), inventory_empty=True))
    print("Confirmed empty inventory and absent IDs", len(ids))


def audit():
    rows = catalog()
    limits = verify(ROOT)
    state = read(ROOT / "supervision.json")
    assert state["limits"] == limits and [s["exit_code"] for s in state["restarts"]] == [-signal.SIGKILL]
    resumes = [read(p) for p in sorted(ROOT.glob("resume-*.json"))]
    assert len(resumes) == 2 and all(r["limits"] == limits and r["inventory_empty"] for r in resumes)
    event = read(INTERRUPTION)
    completed = ROOT / event["completed"]
    assert hashlib.sha256(completed.read_bytes()).hexdigest() == event["sha"]
    interrupted = ROOT / event["interrupted"]
    lost = read(interrupted / "receipt.json")
    assert lost["reconciled"] and lost["status"] == "interrupted" and lost["seconds"] == RESERVE
    assert not (interrupted / "opened.json").exists() and not (interrupted / "grade.json").exists()
    recovered = read(interrupted.with_name(lost["control"] + "-2") / "receipt.json")
    assert recovered["key"] == lost["key"] and recovered["control"] == lost["control"]
    assert recovered["start"] > resumes[1]["at"] > event["at"]
    assert resumes[1]["status"]["attempts"] == 2
    assert resumes[1]["status"]["charged_hours"] == round((read(completed)["seconds"] + RESERVE + 10) / 3600, 5)
    charged = RESERVE + 5
    actual = 0
    results = {}
    ids = set()
    for start in ATTEMPTS.glob("*/*/start.json"):
        out = start.parent
        if out == interrupted:
            continue
        r = read(out / "receipt.json")
        key, kind = r["key"], r["control"]
        assert r["sandbox"] not in ids and (key, kind) not in results
        assert r["cutoff"] and r["closed"] and r["head"] == rows[key]["base"]
        assert r["spec_sha"] == rows[key]["spec_sha"] and r["reward"] in (0, 1)
        reference = out.parent / "reference-1"
        if reference == interrupted:
            reference = out.parent / "reference-2"
        assert classify(out, r, reference) == r["status"]
        ids.add(r["sandbox"])
        results[key, kind] = r["status"]
        actual += r["seconds"]
        charged += r["seconds"] + 5
    for key in rows:
        assert (results[key, "reference"] in NEXT) == ((key, "unchanged") in results)
    final = read(ROOT / "progress.json")
    assert len(ids) == read(ROOT / "cleanup.json")["confirmed_absent"]
    assert final["inventory_empty"] and not final["stop"] and not final["workers"] and final["finished"] == 2
    assert final["attempts"] == len(ids) + 1 and final["qualified"] == sum(s in QUALIFIED for s in results.values())
    assert final["charged_hours"] == round(charged / 3600, 5) and charged <= limits["seconds"]
    print("Verified", results, "actual seconds", round(actual, 3), "ledger seconds", round(charged, 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("check", "worker", "audit", "cleanup"))
    action = cli.parse_args().action
    if action == "worker":
        assert read(ROOT / "supervision.json")["limits"] == verify(ROOT)
        raise SystemExit(control(1, 0, LivePair, budget=budget))
    elif action == "check":
        print("Verified", len(catalog()), "tasks. Available slots", asyncio.run(native.capacity()))
        assert not asyncio.run(LivePair.live())
    else:
        asyncio.run(cleanup())
        if action == "audit":
            audit()
