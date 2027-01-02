# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired financial outcomes and evidence checks on the interruption panel."""

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rolloutengine.harness.office.shop import ShopSession, unpack

from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap

from .failure_modes import READS, WRITES, diff, evidence, money_error
from .interrupt import CONDITIONS, CUT, POLICIES, panel


@dataclass(frozen=True)
class Record:
    key: str
    arms: dict[str, Counter]


async def measure(task, goal, baseline, out, name):
    shop = unpack(task.environment_requirements.tool_providers["festival"].initial_state["snapshot"])
    (tid,) = [key for table, key, field, _ in goal["edits"] if table == "tickets" and field == "status"]
    order = shop.orders[shop.tickets[tid]["external_id"]]
    latest = next(m for m in reversed(shop.messages) if m["order"] == order["id"])
    session = ShopSession(shop)
    responses = iter(out["observations"])
    prefix = set()
    after = set()
    before = None
    prior_to_money = None
    rejected = False
    omitted = False
    for step, turn in enumerate(out["turns"]):
        fresh = set()
        for call in turn["calls"]:
            obs = next(responses)
            assert obs["tool_call_id"] == call["id"]
            f = call["function"]
            op = f["name"]
            observed = json.loads(obs["content"])
            try:
                args = json.loads(f["arguments"])
            except ValueError:
                assert "error" in observed
                continue
            if not isinstance(args, dict):
                assert "error" in observed
                continue
            if step < CUT:
                assert op not in WRITES
            else:
                actual = json.loads((await session.call(op, args)).content)
                if "error" not in actual or "error" not in observed:
                    assert actual == observed
            if "error" in observed:
                if op == "create_credit_note":
                    rejected = True
                    omitted |= "lines" not in args and "amount" not in args
                continue
            if op in WRITES:
                if before is None:
                    before = after.copy()
                if op in ("create_credit_note", "create_refund") and prior_to_money is None:
                    prior_to_money = after.copy()
            elif source := evidence(op, args, observed, tid, order, latest):
                fresh.add(source)
        if step < CUT:
            prefix.update(fresh)
        else:
            after.update(fresh)
    assert next(responses, None) is None
    final = session.snapshot().value
    await session.close()
    win = bool(out["reward"])
    assert win == (final == goal)
    correct = money_error(final, goal) == "correct"
    stale = money_error(final, baseline) == "correct"
    assert not (correct and stale) or name == "control"
    due = goal["notes"][0][1]
    amount = sum(n[2] for n in final["notes"]) + sum(r[1] for r in final["refunds"])
    assert bool(amount) == (prior_to_money is not None)
    critical = "notes" if name == "partial" else "comments"
    refreshed = critical in (after if prior_to_money is None else prior_to_money)
    valid = prefix.copy()
    if name != "control":
        valid.discard(critical)
    required = before is not None and valid | before == READS
    fields = diff(final, goal)
    route = "balance" if goal["notes"][0][2] == due else "card" if goal["notes"][0][3] == due else "split"
    counts = Counter(
        dict(
            total=1,
            win=win,
            money=correct,
            wrong_payment=amount > 0 and not correct,
            old=stale,
            over=amount > due,
            under=0 < amount < due,
            none=not amount,
            saw_old=critical in prefix,
            refresh=refreshed,
            refreshed_paid=refreshed and amount > 0,
            refresh_after_read=refreshed and critical in prefix,
            correct_after_refresh=correct and refreshed,
            old_after_refresh=stale and refreshed,
            pass_checks=win and required,
            complete=required,
            failed_at_limit=not win and out["stop"] == "max_turns",
            comments="comments" in after,
            notes="notes" in after,
            rejected=rejected,
            omitted=omitted,
            tags_only=fields == {"tags"},
        )
    )
    counts["reason_" + money_error(final, goal)] += 1
    counts["want_" + route] += 1
    counts["correct_" + route] += int(correct)
    return counts


def sensitivity(rows, groups):
    """Separate prior reads and check the subset without an explicit attention cue."""

    def neutral(row):
        body = groups[row.key]["update"].correction.split(": ", 1)[1].lower()
        return "check" not in body and "attention" not in body

    subsets = {
        "neutral": [row for row in rows if neutral(row)],
        "already read": [row for row in rows if row.arms["update"]["saw_old"]],
        "unread": [row for row in rows if not row.arms["update"]["saw_old"]],
    }
    for subset, items in subsets.items():
        for name in ("update", "conflict"):
            metrics = ("refresh", "money", "old", "old_after_refresh", "win")
            counts = {k: sum(row.arms[name][k] for row in items) for k in metrics}
            print(subset, name, len(items), len({r.key for r in items}), counts)
    return subsets["neutral"]


def summarize(rows):
    for name in CONDITIONS:
        counts = Counter()
        for row in rows:
            counts.update(row.arms[name])
        print(name, dict(counts))
    paired(rows, (("update", "control"), ("conflict", "update"), ("partial", "control")))


def paired(rows, comparisons):
    for a, b in comparisons:
        metrics = ["win", "money", "over"]
        if a == "conflict":
            metrics.extend(["refresh", "old"])
        changes = np.array([[int(row.arms[a][m]) - int(row.arms[b][m]) for m in metrics] for row in rows])

        def means(indices, changes=changes, metrics=metrics):
            return dict(zip(metrics, changes[indices].mean(axis=0).tolist(), strict=True))

        estimate = prompt_cluster_bootstrap([r.key for r in rows], means, seed=206, draws=20000)
        for i, metric in enumerate(metrics):
            print(
                a,
                b,
                metric,
                int((changes[:, i] > 0).sum()),
                int((changes[:, i] < 0).sum()),
                round(estimate.point[metric], 4),
                [round(x, 4) for x in estimate.intervals[metric]],
            )


async def analyze(directory: Path, digest: str):
    groups = panel(directory / "cases.parquet", digest)
    targets = json.loads((directory / "targets.json").read_bytes())
    for label in POLICIES:
        report = json.loads((directory / f"{label}.json").read_bytes())
        assert report["archive"] == digest and report["policy"] == POLICIES[label]
        rows = []
        for row in sorted(report["rows"], key=lambda x: x["id"]):
            if not row["arms"]:
                continue
            key = row["id"]
            measures = {}
            for name, out in row["arms"].items():
                task = groups[key][name].initial
                measures[name] = await measure(task, targets[task.id], targets[key + "-control"], out, name)
            rows.append(Record(key, measures))
        print(label, len(rows), len({r.key for r in rows}))
        summarize(rows)
        neutral = sensitivity(rows, groups)
        print("Neutral notice subset")
        paired(neutral, (("conflict", "update"),))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    asyncio.run(analyze(args.directory, args.digest))
