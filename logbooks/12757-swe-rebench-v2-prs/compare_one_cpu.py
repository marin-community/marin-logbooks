# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare matched one- and two-core control results using exact provider usage periods."""

import json
from datetime import datetime
from math import fsum

from fetch_exact_a import PANEL
from summarize_exact_a import lifecycle


def control(path, cpus):
    row = json.loads((path / "record.json").read_bytes())
    assert row["profile"] == ("one" if cpus == 1 else "small")
    elapsed, names = lifecycle(path)
    assert len(names) == 1
    periods = json.loads((path / "provider-usage.json").read_bytes())
    assert periods and all((p["cpu"], p["ramGB"], p["diskGB"]) == (cpus, 4, 10) for p in periods)
    billable = fsum(
        (datetime.fromisoformat(p["endAt"]) - datetime.fromisoformat(p["startAt"])).total_seconds() for p in periods
    )
    return {
        **row,
        "sandbox_seconds": elapsed,
        "billable_seconds": billable,
        "usd": fsum(p["price"] for p in periods),
    }


def summarize():
    manifest = json.loads((PANEL / "manifest.json").read_bytes())
    paired = {k: {} for k in manifest["audit_and_resource_subset"]}
    totals = {}
    for cpus, short in [(1, "on"), (2, "sm")]:
        runs = [control(p, cpus) for p in sorted((PANEL / "replay").glob("p12757a???" + short + "-*"))]
        assert len(runs) == 20
        for r in runs:
            pair = paired[r["instance_id"]].setdefault(cpus, {})
            assert r["agent"] not in pair
            pair[r["agent"]] = r
        for sizes in paired.values():
            assert sizes[cpus].keys() == {"nop", "oracle"}
        accepted = [key for key, sizes in paired.items() if all(r["passed"] for r in sizes[cpus].values())]
        cost = fsum(r["usd"] for r in runs)
        totals[cpus] = {
            "graded": sum(r["graded"] for r in runs),
            "closed": len(runs),
            "accepted": accepted,
            "sandbox_minutes": fsum(r["sandbox_seconds"] for r in runs) / 60,
            "billable_minutes": fsum(r["billable_seconds"] for r in runs) / 60,
            "usd": cost,
            "usd_per_completed_pair": cost / len(paired),
            "usd_per_qualifying_pair": cost / len(accepted) if accepted else None,
        }
    changed_rewards = [
        (key, agent)
        for key, sizes in paired.items()
        for agent in ("nop", "oracle")
        if sizes[1][agent]["reward"] != sizes[2][agent]["reward"]
    ]
    result = {"totals": totals, "changed_rewards": changed_rewards, "pairs": paired}
    destination = PANEL / "one-cpu-comparison.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(totals, indent=2), flush=True)
    print("Changed rewards:", changed_rewards)


if __name__ == "__main__":
    summarize()
