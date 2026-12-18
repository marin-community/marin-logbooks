# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one fixed Rust repair panel, at most one fresh sandbox per control."""

import argparse
import asyncio
import hashlib
import json
import shlex
import time

import native
from common import CONTROL_SECONDS, ROOT, read, save
from decision import NEXT, QUALIFIED, classify
from rust_path import CARGO_PREFIX, CASES, RUN_LABEL
from schedule import FATAL

PANEL_SHA = "eb69935514b21037976630a4a0cf75b5cb1ba3f362b3d3d80c8d94fba0a7b313"
# Check the unmodified environment and the test shell separately, without running a build in either probe.
PROBE = (
    native.TOOL_CHECK
    + "\nsetpriv --reuid=10002 --regid=10002 --clear-groups env HOME=/home/taskcompendium-grade bash -lc "
    + shlex.quote(CARGO_PREFIX + "command -v cargo || echo missing-after-prefix")
)


def panel():
    data = (ROOT / "converted.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == PANEL_SHA
    rows = json.loads(data)
    assert [r["key"] for r in rows] == list(CASES.values())
    for row in rows:
        assert row["key"] == CASES[row["recipe"]] and row["group"] == "rust"
        native.checked_task(row)
    return rows


def directory(row, control):
    return ROOT / "attempts" / row["order_key"][:16] / (control + "-1")


async def attempt(row, control):
    out = directory(row, control)
    ref = directory(row, "reference") if control == "unchanged" else None
    out.mkdir(parents=True)
    rec = dict(
        key=row["key"],
        spec_sha=row["spec_sha"],
        control=control,
        number=1,
        start=time.time(),
        control_seconds=CONTROL_SECONDS,
        closed=False,
        cutoff=False,
    )
    save(out / "start.json", rec)
    print("start", control, row["key"])
    result = await native.execute(row, control, out, ref, rec, label=RUN_LABEL, tool_check=PROBE)
    print(
        "finish",
        control,
        row["key"],
        result["status"],
        result.get("reward"),
        result.get("command_exit"),
        result["seconds"],
    )
    return result


async def check_cleanup():
    for delay in (0, 5, 20, 45):
        await asyncio.sleep(delay)
        if not await native.live(RUN_LABEL):
            break
    else:
        raise RuntimeError("Run inventory is not empty")
    ids = {read(p)["sandbox"] for p in (ROOT / "attempts").glob("*/*/opened.json")}
    for sandbox in ids:
        if not await native.absent(sandbox):
            raise RuntimeError("Sandbox still visible by ID")
    save(ROOT / f"cleanup-{time.time_ns()}.json", dict(at=time.time(), inventory_empty=True, confirmed_absent=len(ids)))
    print("cleanup confirmed", len(ids), "sandbox IDs, empty run inventory")


async def launch(rows):
    if await native.live(RUN_LABEL):
        raise RuntimeError("Run already active")
    (ROOT / "attempts").mkdir()
    for kind in ("reference", "unchanged"):
        if not rows or (ROOT / "pause").exists():
            break
        try:
            results = await asyncio.gather(*(attempt(row, kind) for row in rows), return_exceptions=True)
        finally:
            await check_cleanup()
        for r in results:
            if isinstance(r, BaseException):
                raise RuntimeError(f"Control failed with {type(r).__name__}")
            if r["status"] in FATAL:
                raise RuntimeError(f"Stopped after {r['status']}")
        rows = [row for row, result in zip(rows, results, strict=True) if result["status"] in NEXT]


def audit(rows):
    records = []
    ids = set()
    for row in rows:
        ref = directory(row, "reference")
        for kind in ("reference", "unchanged"):
            folder = directory(row, kind)
            if kind == "unchanged" and read(ref / "receipt.json")["status"] not in NEXT:
                assert not folder.exists()
                continue
            rec = read(folder / "receipt.json")
            assert rec["key"] == row["key"] and rec["spec_sha"] == row["spec_sha"]
            if "reward" in rec:
                assert rec["cutoff"] and rec["closed"] and rec["head"] == row["base"]
                assert rec["sandbox"] not in ids
                ids.add(rec["sandbox"])
                assert classify(folder, rec, ref if kind == "unchanged" else None) == rec["status"]
            records.append(rec)
    print(
        "checked",
        len(records),
        "controls,",
        sum(r["status"] in QUALIFIED for r in records),
        "pairs qualified,",
        round(sum(r["seconds"] for r in records) / 3600, 3),
        "sandbox-hours",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("check", "launch", "cleanup", "audit"))
    action = cli.parse_args().action
    if action == "cleanup":
        asyncio.run(check_cleanup())
    else:
        rows = panel()
        if action == "launch":
            asyncio.run(launch(rows))
            audit(rows)
        elif action == "audit":
            audit(rows)
        else:
            print("verified five Rust specs", PANEL_SHA)
