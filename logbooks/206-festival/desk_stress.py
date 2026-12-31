# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay private desk calls and test final-state rewards against corruptions and temporary edits."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.harness.office.desk import INTERFACE, DeskProvider, DeskSession, DeskSetup
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import FRESH_DIGEST, desk_catalog
from experiments.post_training.festival.corpus import state_task
from experiments.post_training.festival.validate import call
from experiments.post_training.office.desk_eval import attempt
from experiments.post_training.office.desk_replay import replay

type Batch = list[tuple[str, dict]]
WRITES = {"patch_event", "create_refund", "create_credit_note", "update_ticket", "add_ticket_tags"}


async def run(task: TaskSpec, batches: list[Batch]) -> dict:
    steps = iter(enumerate(batches))

    async def policy(request: ModelRequest) -> ModelTurn:
        n, batch = next(steps, (0, []))
        message: dict = {"role": "assistant", "content": ""}
        if batch:
            message["tool_calls"] = [dict(call(name, **args), id=f"{n}-{j}") for j, (name, args) in enumerate(batch)]
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(0, 0))

    return await attempt(task, policy)


def effects(state: dict) -> dict:
    """Track reversible ticket and calendar fields, excluding derived server timestamps."""
    fields = {}
    for key, ticket in state["tickets"].items():
        for name, value in ticket.items():
            fields["ticket", key, name] = value
    for calendar, events in state["calendars"].items():
        for key, event in events.items():
            for name, value in event.items():
                fields[calendar, key, name] = value
    return fields


async def replay_effects(task: TaskSpec, batches: list[Batch]) -> tuple[dict, set]:
    """Find successful changes to fields whose values later returned to their original state."""
    session = DeskSession(
        DeskSetup.model_validate(task.environment_requirements.tool_providers["festival"].initial_state).model_copy(
            deep=True
        )
    )
    before = session.state.model_dump()
    initial = previous = effects(session.state.canonical())
    touched = set()
    for batch in batches:
        for name, args in batch:
            await session.call(name, args)
            if name in WRITES:
                current = effects(session.state.canonical())
                touched.update(k for k in current if previous[k] != current[k])
                previous = current
    after = session.state.model_dump()
    await session.close()
    event = task.context.events[0]
    assert isinstance(event, TextMessage)
    return dict(requirement=event.content, before=before, after=after), {k for k in touched if previous[k] == initial[k]}


async def score(tasks: list[TaskSpec], trace: Path, destination: Path):
    """Check every reply against the engine before recording any verdict."""
    by_task = defaultdict(list)
    replies = defaultdict(list)
    for row in map(json.loads, trace.read_text().splitlines()):
        key = int(row["i"])
        by_task[key].append([(name, args) for name, args in row["calls"]])
        replies[key].extend(row["replies"])
    destination.mkdir()
    rows = []
    for i, task in enumerate(tasks, 1):
        batches = by_task[i]
        row = await run(task, batches)
        assert [json.loads(o["content"]) for o in row["observations"]] == replies[i], i
        case, undone = await replay_effects(task, batches)
        raw = json.dumps(case, sort_keys=True, ensure_ascii=False)
        key = sha256(raw.encode()).hexdigest()[:16]
        (destination / f"{key}.json").write_text(raw)
        rows.append(dict(case=key, undone=sorted(undone), **row))
    report = destination.with_suffix(".json")
    report.write_text(json.dumps(dict(archive=FRESH_DIGEST, trace=sha256(trace.read_bytes()).hexdigest(), rows=rows)))
    print(
        trace.name,
        len(rows),
        sum(r["reward"] for r in rows),
        "passes",
        sum(bool(r["undone"]) for r in rows),
        "temporary edits",
        sha256(report.read_bytes()).hexdigest(),
    )


def probes(task: TaskSpec, writes: Batch):
    """Produce single-action omissions, misallocations, and reversible collateral changes."""
    yield "all", writes, True
    yield "nothing", [], False
    for j, (name, args) in enumerate(writes):
        yield "missing", writes[:j] + writes[j + 1 :], False
        if name == "create_credit_note":
            yield "preview", [*writes[:j], ("preview_credit_note", args), *writes[j + 1 :]], False
        if name in {"create_credit_note", "create_refund"}:
            yield "wrong_reason", [*writes[:j], (name, dict(args, reason="fraudulent")), *writes[j + 1 :]], False
            yield "repeat_payment", [*writes, (name, args)], False
    original = DeskSetup.model_validate(
        task.environment_requirements.tool_providers["festival"].initial_state
    ).records.model_dump()
    used = {args["ticket_id"] for name, args in writes if name == "update_ticket"}
    other = next(t for t in original["tickets"].values() if t["id"] not in used and t["status"] in ("open", "pending"))
    close = ("update_ticket", dict(ticket_id=other["id"], ticket=dict(status="solved")))
    restore = ("update_ticket", dict(ticket_id=other["id"], ticket=dict(status=other["status"])))
    yield "extra_ticket", [*writes, close], False
    yield "restored_ticket", [close, restore, *writes], True
    calendar = original["calendars"]["primary"]
    unused = next(e for k, e in calendar.items() if all(args.get("eventId") != k for _, args in writes))
    key = dict(calendarId="primary", eventId=unused["id"])
    drop = ("patch_event", dict(key, attendees=[]))
    invite = ("patch_event", dict(key, attendees=unused["attendees"]))
    yield "extra_event", [*writes, drop], False
    yield "restored_event", [drop, invite, *writes], True


def direct(task: TaskSpec) -> TaskSpec:
    """Require a matching final state with no reversal or revision of a successful field change."""
    event = task.context.events[0]
    assert isinstance(event, TextMessage)
    source = task.environment_requirements.tool_providers["festival"]
    setup = DeskSetup.model_validate(source.initial_state).model_copy(update={"change_policy": "direct"})
    updated = state_task(
        task.id,
        event.content,
        INTERFACE,
        DeskProvider(),
        setup.model_dump(mode="json"),
        {"records": task.grader.parameters["expected"], "revised": False},
        task.labels,
        dataset="desk",
        version="desk-fresh-direct-v1",
    )
    assert updated.context == task.context and updated.interaction_tools == task.interaction_tools
    return updated


async def rescore(tasks: list[TaskSpec], path: Path):
    """Check the candidate against frozen calls without changing any tool responses."""
    counts = Counter()
    changed = []
    report = json.loads(path.read_text())
    assert report["archive"] == FRESH_DIGEST
    for n, (task, row) in enumerate(zip(tasks, report["rows"], strict=True), 1):
        assert row["id"] == task.id and row["digest"] == canonical_sha256(task.model_dump(mode="json"))
        other = await replay(direct(task), row)
        for k in ("id", "turns", "observations", "stop"):
            assert other[k] == row[k], (n, k)
        counts[int(row["reward"]), int(other["reward"])] += 1
        if row["reward"] != other["reward"]:
            changed.append(n)
    print(path.name, counts, changed)


async def stress(tasks: list[TaskSpec], references: Path):
    refs = json.loads(references.read_text())
    counts = Counter()
    for task in tasks:
        writes = [(a["name"], a["arguments"]) for a in refs[task.id] if a["name"] in WRITES]
        candidate = direct(task)
        for kind, actions, expected in probes(task, writes):
            batches = [actions] if actions else []
            result = await run(task, batches)
            responses = [json.loads(o["content"]) for o in result["observations"]]
            rejected = any("error" in obs for obs in responses)
            if kind == "repeat_payment" and rejected:
                expected = True
            passed = result["reward"] == 1
            assert passed == expected, (kind, task.id)
            _, undone = await replay_effects(task, batches)
            assert bool(undone) == kind.startswith("restored_")
            safer = await run(candidate, batches)
            assert safer["observations"] == result["observations"]
            assert safer["reward"] == float(expected and not undone), (kind, task.id)
            counts[kind, passed, rejected] += 1
    print(counts.total(), counts)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--trace", type=Path, nargs=2, metavar=("JSONL", "OUT"))
    parser.add_argument("--export", type=Path)
    parser.add_argument("--rescore", type=Path, nargs="+")
    args = parser.parse_args()
    tasks = list(desk_catalog(args.archive, FRESH_DIGEST).values())
    if args.export:
        table = pa.table({"task_spec": [direct(task).model_dump_json() for task in tasks]})
        with args.export.open("xb") as output:
            pq.write_table(table, output, compression="zstd")
        assert pq.read_table(args.export).equals(table)
        print(sha256(args.export.read_bytes()).hexdigest())
    if args.rescore:
        for path in args.rescore:
            await rescore(tasks, path)
    if args.references:
        await stress(tasks, args.references)
    if args.trace:
        await score(tasks, *args.trace)


if __name__ == "__main__":
    asyncio.run(main())
