# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use the later packages while the original immutable batch finishes its work."""

import asyncio
import json
import logging
from collections import defaultdict

from replay_atlas_sample import (
    CONCURRENCY,
    FILTER_BUDGET,
    PANEL,
    RESERVATION,
    ROOT,
    candidates,
    execute,
    missing_setup,
    scheduling_state,
)

LEGACY_LIMIT = 32 * 3600


async def main():
    rows = candidates()
    first = set(json.loads((PANEL / "first-dispatch-inputs.json").read_bytes()))
    assert len(first) == 156 and len(rows) == 241
    groups, recipes = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row["runtime"]].append(row)
        recipes[row["recipe_group"]].append(row)
    legacy_spent = sum(
        json.loads(f.read_bytes())["reserved_elapsed_seconds"]
        for f in (PANEL / "lighthouse-deadline").glob("*/record.json")
    )
    other_spent = sum(json.loads(f.read_bytes())["elapsed_seconds"] for f in PANEL.glob("staging-sandbox*.json"))
    records, active, seen = {}, {}, set()
    errors = []
    while True:
        for f in ROOT.glob("p*/record.json"):
            if f in seen:
                continue
            r = json.loads(f.read_bytes())
            key = (r["instance_id"], r["agent"])
            assert key not in records
            records[key] = (r, missing_setup(f.parent))
            if key[0] in first:
                legacy_spent += r["reserved_elapsed_seconds"]
            else:
                other_spent += r["reserved_elapsed_seconds"]
            seen.add(f)
        # The original process can only decrease its concurrency as it spends.
        legacy_slots = min(7, max(0, int((LEGACY_LIMIT - legacy_spent) // RESERVATION)))
        capacity = min(CONCURRENCY - legacy_slots, int((FILTER_BUDGET - LEGACY_LIMIT - other_spent) // RESERVATION))
        for row in rows:
            if errors or len(active) >= capacity:
                break
            key = row["instance_id"]
            if key in first or scheduling_state(row, groups, recipes, records) != "ready":
                continue
            for agent in ("nop", "oracle"):
                trial = (key, agent)
                if trial in records or trial in active.values() or len(active) >= capacity:
                    continue
                suffix = f"b{row['index']:03d}"
                task = asyncio.create_task(execute((row, "one", 1, agent, suffix), root=ROOT, specs=PANEL / "specs"))
                active[task] = trial
        print(f"Legacy slots {legacy_slots}, additional in flight {len(active)}, completed {len(records)}", flush=True)
        if not active:
            break
        done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            active.pop(task)
            try:
                task.result()
            except Exception as exc:
                errors.append(exc)
                print(f"Draining outstanding controls after {exc!r}", flush=True)
    if errors:
        raise errors[0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    lifecycle = logging.getLogger("shellbox.backends.daytona.lifecycle")
    lifecycle.setLevel(logging.INFO)
    lifecycle.propagate = False
    asyncio.run(main())
