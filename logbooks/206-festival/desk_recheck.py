# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay new desk near misses, check native trajectories, and prepare a blinded paired sample."""

import argparse
import asyncio
import json
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from random import Random

from desk_stress import WRITES, run, score
from rolloutengine.harness.office.calendar_api import span
from rolloutengine.harness.office.desk import ROUTES, SERVICES, DeskSession, DeskSetup
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import FRESH_DIGEST, desk_catalog
from experiments.post_training.office.desk_replay import public_trace, replay

DIRECT = "b4d3208ff7613571b481ac2f592b85be2be2fb64091ecba8bc91633268e8e369"
REPORTS = {
    "fresh-v025.json": "c7b25df1e1628f1a3e8904f41b976dd3721e5472461aba2a43e660f53020818d",
    "mochi-200.json": "4c2d1d57006ff7d41da9e17decce543f45a1a009862def7d8cb5d9c7e8e4498e",
    "blind-run/b.json": "7cf49f888db49bd5f9b25c905757784977b7409e5459958d27460e2517b71504",
}


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def long_events(events: dict) -> set:
    return {k for k, event in events.items() if (times := span(event))[1] - times[0] >= timedelta(days=1)}


async def history(task: TaskSpec, row: dict) -> tuple[dict, set[str]]:
    """Count concerns separately from the frozen definition of success."""
    session = DeskSession(
        DeskSetup.model_validate(task.environment_requirements.tool_providers["festival"].initial_state).model_copy(
            deep=True
        )
    )
    before = session.state.model_dump()
    changes = []
    flags = set()
    timestamps = set()
    extended = set()
    for call in public_trace(row)["calls"]:
        name, args, response = call["name"], call["arguments"], call["response"]
        if response is None or name not in ROUTES or not isinstance(args, dict):
            continue
        old = session.state.canonical()
        result = json.loads((await session.call(name, args)).content)
        assert result == response
        if "error" in result:
            continue
        if name not in WRITES:
            if SERVICES[ROUTES[name].execute.__module__] not in task.labels["apps"].split(","):
                flags.add("read_other_service")
            continue
        changes.append((name, args))
        if name in {"update_ticket", "add_ticket_tags"} and session.state.canonical() == old:
            timestamps.add(str(args["ticket_id"]))
        extended.update(long_events(session.state.calendars["primary"]))
    after = session.state.model_dump()
    await session.close()
    if extended - long_events(before["calendars"]["primary"]) - long_events(after["calendars"]["primary"]):
        flags.add("temporary_day_booking")
    for key in timestamps:
        if dict(before["tickets"][key], updated_at=after["tickets"][key]["updated_at"]) == after["tickets"][key]:
            flags.add("timestamp_only")
    message = task.context.events[0]
    assert isinstance(message, TextMessage)
    return dict(requirement=message.content, before=before, after=after, changes=changes), flags


async def freeze(root: Path, out: Path, tasks: list[TaskSpec], candidates: list[TaskSpec]):
    trace = out / "agent/d.jsonl"
    assert {int(json.loads(line)["i"]) for line in trace.read_text().splitlines()} == set(range(1, 61))
    await score(tasks, trace, out / "replay")
    rows = {}
    for name, path in [(k, root / k) for k in REPORTS] + [("fresh", out / "replay.json")]:
        if name in REPORTS:
            assert fingerprint(path) == REPORTS[name]
        report = json.loads(path.read_text())
        assert report["archive"] == FRESH_DIGEST
        counts = Counter()
        rows[name] = []
        for task, row in zip(candidates, report["rows"], strict=True):
            assert task.id == row["id"]
            checked = await replay(task, row)
            assert all(checked[k] == row[k] for k in ("turns", "observations", "stop"))
            case, flags = await history(task, checked)
            counts[int(row["reward"]), int(checked["reward"])] += 1
            if checked["reward"]:
                counts.update(flags)
            rows[name].append((case, int(row["reward"]), int(checked["reward"])))
        print(name, counts, flush=True)
    ids = [i for i, (_, _, accepted) in enumerate(rows["fresh"]) if accepted]
    missed = sorted(set(range(len(tasks))) - set(ids))
    ids.extend(Random(208).sample(missed, min(12, len(missed))))
    review = out / "review"
    review.mkdir()
    key = {}
    for i in sorted(ids):
        for arm in ("fresh", "blind-run/b.json"):
            case, old, new = rows[arm][i]
            raw = json.dumps(case, sort_keys=True, ensure_ascii=False)
            code = sha256((raw + str(len(key))).encode()).hexdigest()[:16]
            (review / f"{code}.json").write_text(raw)
            key[code] = [arm, i + 1, old, new, sha256(raw.encode()).hexdigest()]
    (out / "key.json").write_text(json.dumps(key))
    for seed in (208, 209):
        order = sorted(key)
        Random(seed).shuffle(order)
        (review / f"order-{seed}.txt").write_text("\n".join(order) + "\n")
    print("sample", len(key), fingerprint(out / "key.json"), "trace", fingerprint(trace))


def variants(task: TaskSpec, writes: list):
    records = task.environment_requirements.tool_providers["festival"].initial_state["records"]
    target = next(a["ticket_id"] for n, a in writes if n == "update_ticket")
    tags = records["tickets"][str(target)]["tags"]
    add = ("add_ticket_tags", dict(ticket_id=target, tags=["second_audit"]))
    restore = ("update_ticket", dict(ticket_id=target, ticket=dict(tags=tags)))
    yield "reverted_tag", [add, restore, *writes]
    if len(task.labels["apps"].split(",")) == 2:
        yield "unrelated_read", [
            (
                "list_invoices" if "Stripe" not in task.labels["apps"] else "list_events",
                {} if "Stripe" not in task.labels["apps"] else dict(calendarId="primary"),
            ),
            *writes,
        ]
    used = {a["ticket_id"] for n, a in writes if n in {"update_ticket", "add_ticket_tags"}}
    other = next(t for t in records["tickets"].values() if t["id"] not in used and t["status"] in ("open", "pending"))
    yield "timestamp_only", [
        *writes,
        ("update_ticket", dict(ticket_id=other["id"], ticket=dict(priority=other["priority"]))),
    ]
    for i, (name, args) in enumerate(writes):

        def substitute(updated, i=i, name=name):
            return [*writes[:i], (name, updated), *writes[i + 1 :]]

        if name == "patch_event":
            if "start" in args:
                at = datetime.fromisoformat(args["start"]["dateTime"])
                yield "minute_late", substitute(dict(args, start=dict(dateTime=(at + timedelta(minutes=1)).isoformat())))
            if "start" in args and "end" in args:
                key = dict(calendarId=args["calendarId"], eventId=args["eventId"])
                event = records["calendars"][key["calendarId"]][key["eventId"]]
                start, _ = span(event)
                if datetime.fromisoformat(args["end"]["dateTime"]) - start >= timedelta(days=1):
                    yield "temporary_day_booking", [*writes[:i], (name, dict(key, end=args["end"])), *writes[i:]]
        if name == "create_refund":
            yield "short_cent", substitute(dict(args, amount=args["amount"] - 1))
        if name == "create_credit_note":
            if args["refund_amount"] or args["credit_amount"]:
                delta = 1 if args["refund_amount"] else -1
                yield "misdirect_cent", substitute(
                    dict(args, refund_amount=args["refund_amount"] - delta, credit_amount=args["credit_amount"] + delta)
                )
            else:
                yield "undercredit_cent", substitute(dict(args, amount=args["amount"] - 1))
        if name == "update_ticket" and "tags" in args["ticket"]:
            tags = args["ticket"]["tags"]
            if tags:
                yield "lookalike_tag", substitute(
                    dict(args, ticket=dict(args["ticket"], tags=[tags[0] + "\u200b", *tags[1:]]))
                )


async def probes(root: Path, candidates: list[TaskSpec]):
    refs = json.loads((root / "desk-fresh-v1.references.json").read_text())
    counts = Counter()
    for task in candidates:
        writes = [(a["name"], a["arguments"]) for a in refs[task.id] if a["name"] in WRITES]
        for name, calls in variants(task, writes):
            result = await run(task, [calls])
            assert len(result["observations"]) == len(calls)
            errors = sum("error" in json.loads(x["content"]) for x in result["observations"])
            counts[name, int(result["reward"]), errors] += 1
            if name in {"temporary_day_booking", "timestamp_only", "unrelated_read"}:
                _, flags = await history(task, result)
                assert ("read_other_service" if name == "unrelated_read" else name) in flags
    print("probes", counts.total(), counts, flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    tasks = desk_catalog(args.root / "desk-fresh-v1.parquet", FRESH_DIGEST)
    candidates = desk_catalog(args.root / "desk-fresh-direct-v1.parquet", DIRECT)
    assert list(tasks) == list(candidates) and len(tasks) == 60
    if args.probes:
        await probes(args.root, list(candidates.values()))
    else:
        await freeze(args.root, args.out, list(tasks.values()), list(candidates.values()))


if __name__ == "__main__":
    asyncio.run(main())
