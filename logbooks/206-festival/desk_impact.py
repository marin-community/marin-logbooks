# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure visible side effects of accepted desk writes in paired simulated sessions."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from desk_recheck import DIRECT, variants
from desk_stress import WRITES
from rolloutengine.harness.office.calendar_api import span
from rolloutengine.harness.office.desk import DeskSession, DeskSetup

from experiments.post_training.festival.browser import desk_catalog


async def measure(root: Path):
    refs = json.loads((root / "desk-fresh-v1.references.json").read_text())
    counts = Counter()
    for task in desk_catalog(root / "desk-fresh-direct-v1.parquet", DIRECT).values():
        writes = [(a["name"], a["arguments"]) for a in refs[task.id] if a["name"] in WRITES]
        for kind, calls in variants(task, writes):
            if kind not in {"timestamp_only", "temporary_day_booking"}:
                continue
            setup = DeskSetup.model_validate(task.environment_requirements.tool_providers["festival"].initial_state)
            control = DeskSession(setup.model_copy(deep=True))
            probe = DeskSession(setup.model_copy(deep=True))
            for name, args in writes:
                control.transact(name, args)
            if kind == "timestamp_only":
                for name, args in calls:
                    probe.transact(name, args)
                assert probe.snapshot() == control.snapshot()
                target = calls[-1][1]["ticket_id"]
                ticket = setup.records.tickets[str(target)]
                body = dict(
                    ticket_id=target,
                    ticket=dict(
                        safe_update=True,
                        updated_stamp=ticket["updated_at"],
                        priority="urgent" if ticket["priority"] != "urgent" else "normal",
                    ),
                )
                first = json.loads((await control.call("update_ticket", body)).content)
                second = json.loads((await probe.call("update_ticket", body)).content)
                assert "ticket" in first
                counts["conflict" if second.get("status") == 409 else "other"] += 1
            else:
                for name, args in calls:
                    probe.transact(name, args)
                    if name != "patch_event" or "start" in args or "end" not in args:
                        continue
                    key = args["eventId"]
                    old = setup.records.calendars["primary"][key]
                    final = control.state.calendars["primary"][key]
                    new = probe.state.calendars["primary"][key]
                    left, right = span(old)[1], span(final)[0]
                    assert span(new) == (span(old)[0], span(final)[1]) and left < right
                    guest = next(g["email"] for g in old["attendees"] if g["email"] in setup.records.calendars)
                    query = dict(timeMin=left.isoformat(), timeMax=right.isoformat(), items=[dict(id=guest)])
                    initial = DeskSession(setup.model_copy(deep=True))
                    periods = [
                        s.transact("query_free_busy", query)["calendars"][guest]["busy"]
                        for s in (initial, probe, control)
                    ]
                    assert periods[0] == periods[2]
                    counts["temporary_busy" if periods[0] != periods[1] else "unchanged"] += 1
                    print("hours", (span(new)[1] - span(new)[0]).total_seconds() / 3600)
                assert probe.snapshot() == control.snapshot()
    print(counts)


if __name__ == "__main__":
    asyncio.run(measure(Path(sys.argv[1])))
