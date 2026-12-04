# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run the staged expansion controls once per checkout and keep a cumulative budget."""
import asyncio
import fcntl
import hashlib
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from replay_exact_a import RESERVATION, execute

PANEL = Path("artifacts/issue-12757/atlas-sample")
ROOT = PANEL / "replay"
# The remainder of the additional 48 h is reserved for agent attempts.
FILTER_BUDGET = 32 * 3600
CONCURRENCY = 7  # one further slot is available for the concurrent solver smoke


def missing_setup(directory):
    p = directory / "results" / directory.name / "verifier" / "test_output.log"
    if not p.exists():
        return None
    with p.open("rb") as fp:
        head = fp.read(128000)
    for regex in (rb"([\w./+-]+): command not found", rb"No module named ['\x22]([\w.]+)['\x22]"):
        found = re.search(regex, head)
        if found:
            return found.group(1).decode("ascii", errors="replace")
    return None


def signature(records, item):
    runs = [records.get((item["instance_id"], a)) for a in ("nop", "oracle")]
    if all(runs) and runs[0][1] and runs[0][1] == runs[1][1]:
        return runs[0][1]
    return None


def audit_row(item):
    return int.from_bytes(hashlib.sha256(("defer-audit/" + item["instance_id"]).encode()).digest()[:4], "big") % 10 == 0


def scheduling_state(item, groups, recipes, records):
    key = item["instance_id"]
    base, recipe = item["runtime"], item["recipe_group"]
    for group, is_runtime in [(groups[base], True), (recipes[recipe], False)]:
        first = group[0]
        if first["instance_id"] == key:
            continue
        if not all((first["instance_id"], a) in records for a in ("oracle", "nop")):
            return "waiting"
        cause = signature(records, first)
        if not cause:
            continue
        if is_runtime and cause in {"cargo", "sbt", "go", "node", "julia", "dotnet", "php", "ruby", "Rscript"}:
            return "ready" if audit_row(item) else "deferred-runtime:" + cause
        if is_runtime or len(group) < 3 or group[1]["instance_id"] == key:
            continue
        second = group[1]
        if not all((second["instance_id"], a) in records for a in ("oracle", "nop")):
            return "waiting"
        if signature(records, second) == cause and not audit_row(item):
            return "deferred-recipe:" + cause
    return "ready"


def candidates():
    items = json.loads((PANEL / "manifest.json").read_bytes())["sample"]
    packaged = json.loads((PANEL / "packaging.json").read_bytes())
    out = []
    for r in packaged:
        if r["state"] != "packaged":
            continue
        item = items[r["index"]].copy()
        assert item["instance_id"] == r["instance_id"]
        row = json.loads((PANEL / "rows" / (item["instance_id"] + ".json")).read_bytes())
        # The preflight PR exercises the same declared command family under its shared base.
        cmd = row["install_config"]["test_cmd"].strip().split()[:1]
        item.update(
            index=r["index"],
            runtime=(item["base_image_name"], item["log_parser"], tuple(cmd)),
            recipe_group=(item["repo"], r["recipe"], tuple(cmd)),
        )
        out.append(item)
    return out


async def dispatch():
    records = {}
    active = {}
    used = sum(
        json.loads(f.read_bytes())["reserved_elapsed_seconds"]
        for f in (PANEL / "lighthouse-deadline").glob("p*/record.json")
    )
    used += sum(json.loads(f.read_bytes())["elapsed_seconds"] for f in PANEL.glob("staging-sandbox*.json"))
    for p in ROOT.glob("p*"):
        if not (p / "record.json").exists():
            raise RuntimeError(f"Unreconciled attempt: {p}")
        r = json.loads((p / "record.json").read_bytes())
        used += r["reserved_elapsed_seconds"]
        records[r["instance_id"], r["agent"]] = (r, missing_setup(p))
    rows = candidates()
    groups = defaultdict(list)
    recipes = defaultdict(list)
    for item in rows:
        groups[item["runtime"]].append(item)
        recipes[item["recipe_group"]].append(item)
    held = {}
    error = None
    while True:
        queue = []
        waiting = []
        held = {}
        for item in rows:
            key = item["instance_id"]
            if all((key, a) in records for a in ("oracle", "nop")):
                continue
            state = scheduling_state(item, groups, recipes, records)
            if state.startswith("deferred"):
                held[key] = state
            if state == "waiting":
                waiting.append(key)
            if state != "ready":
                continue
            for a in ("nop", "oracle"):
                if (key, a) not in records and (key, a) not in active.values():
                    queue.append((item, a))
        while (
            not error and queue and len(active) < CONCURRENCY and used + (len(active) + 1) * RESERVATION <= FILTER_BUDGET
        ):
            item, a = queue.pop(0)
            suffix = f"b{item['index']:03d}"
            task = asyncio.create_task(execute((item, "one", 1, a, suffix), root=ROOT, specs=PANEL / "specs"))
            active[task] = (item["instance_id"], a)
        status = dict(
            completed_controls=len(records),
            in_flight=len(active),
            queued_eligible=len(queue),
            charged_upper_hours=used / 3600,
            deferred=held,
            waiting=waiting,
        )
        receipt = ROOT / "status.json"
        receipt.with_suffix(".tmp").write_text(json.dumps(status, indent=2))
        receipt.with_suffix(".tmp").replace(receipt)
        if not active:
            if waiting and not queue and not error:
                raise RuntimeError(f"Scheduling dependencies blocked {len(waiting)} rows")
            break
        done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            key, a = active.pop(task)
            try:
                r = task.result()
            except Exception as exc:
                error = exc
                print(f"Dispatch halted for reconciliation: {exc}", flush=True)
                continue
            used += r["reserved_elapsed_seconds"]
            i = next(row["index"] for row in rows if row["instance_id"] == key)
            directory = ROOT / f"p12757b{i:03d}-{key.rsplit('-',1)[1]}-{a}-1"
            records[key, a] = (r, missing_setup(directory))
    if error:
        raise error
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("shellbox.backends.daytona.lifecycle")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(dispatch())
