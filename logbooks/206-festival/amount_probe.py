# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe the first incomplete credit-note request without altering later model behavior."""

import argparse
import asyncio
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from rolloutengine.harness.office.shop import ShopSession, unpack

from experiments.post_training.festival.browser import desk_catalog

from .api_transfer import POLICIES
from .failure_modes import money_error
from .resume import case_for


def paid(state):
    return sum(n[2] for n in state["notes"]) + sum(r[1] for r in state["refunds"])


async def probe(session, args, goal, stats):
    """Evaluate one inferred amount on an isolated branch, immediately before the recorded rejection."""
    total = args.get("credit_amount", 0) + args.get("refund_amount", 0)
    stats["missing"] += 1
    if not isinstance(total, int) or total <= 0:
        stats["no_positive_total"] += 1
        return
    original = session.snapshot().value
    branch = ShopSession(session.store)
    reply = json.loads((await branch.call("create_credit_note", dict(args, amount=total))).content)
    if "error" in reply:
        stats["still_rejected"] += 1
    else:
        delta = branch.snapshot().value
        combined = {k: original[k] + delta[k] for k in ("notes", "refunds")}
        exact = money_error(combined, goal) == "correct"
        stats["accepted"] += 1
        stats["correct"] += int(exact)
        stats["unneeded"] += int(not goal["notes"])
        stats["over"] += int(paid(combined) > paid(goal) and bool(goal["notes"]))
        stats["already_paid"] += int(bool(paid(original)))
    await branch.close()
    assert session.snapshot().value == original


def amount_pattern(order, ticket, state, goal):
    if not goal["notes"] or money_error(state, goal) != "over":
        return None
    amount = state["notes"][0][1]
    if amount == int(Decimal(order["total"]) * 100):
        return "full_invoice"
    item = ticket["custom_fields"]["product_id"]
    line = next(row for row in order["line_items"] if row["product_id"] == item)
    line_total = int(Decimal(line["total"]) * 100)
    if amount == line_total // line["quantity"]:
        return "one_unit"
    if amount == line_total:
        return "line_total"
    return "other"


def price_match_basis(order, ticket, state, goal, shop, counts):
    """Count observed overpayments compatible with applying the adjustment to the whole line."""
    if ticket["custom_fields"]["category"] != "price_match" or not goal["notes"]:
        return
    item = ticket["custom_fields"]["product_id"]
    line = next(row for row in order["line_items"] if row["product_id"] == item)
    current = int(Decimal(shop.products[str(item)]["price"]) * 100)
    prior = sum(n["amount"] for n in shop.credit_notes if n["invoice"] == order["invoice"])
    qty = line["quantity"]
    net = int(Decimal(line["total"]) * 100)
    gross = int(Decimal(line["subtotal"]) * 100)
    assert net // qty - current - prior == goal["notes"][0][1]
    counts["payable"] += 1
    if money_error(state, goal) != "over":
        return
    actual = state["notes"][0][1]
    counts["over"] += 1
    counts["all_units"] += int(qty > 1 and actual in {net - current * qty - prior, gross - current * qty - prior})
    counts["gross_only"] += int(actual == gross - current * qty - prior and gross != net)


async def analyze(task, out, goal, stats):
    base = unpack(task.environment_requirements.tool_providers["festival"].initial_state["snapshot"])
    ticket = base.tickets[case_for(task).intended]
    order = base.orders[ticket["external_id"]]
    session = ShopSession(base)
    first = True
    written = False
    for i, turn in enumerate(out["turns"]):
        for call in turn["calls"]:
            f = call["function"]
            try:
                args = json.loads(f["arguments"])
            except ValueError:
                continue
            if not isinstance(args, dict):
                continue
            if f["name"] == "create_credit_note" and first and "amount" not in args and "lines" not in args:
                await probe(session, args, goal, stats["probe"])
                first = False
            await session.call(f["name"], args)
        current = session.snapshot().value
        if not written and any(current.values()):
            written = True
            stats["first_write"][i + 1] += 1
    await session.close()
    assert (current == goal) == bool(out["reward"])
    cap = out["stop"] == "max_turns"
    if not out["reward"]:
        stats["failures"].update(
            dict(
                cap=cap,
                no_write=not written,
                cap_without_write=cap and not written,
                cap_correct_money=cap and money_error(current, goal) == "correct",
            )
        )
    price_match_basis(order, ticket, current, goal, base, stats["basis"])
    if pattern := amount_pattern(order, ticket, current, goal):
        stats["overpayment"][pattern] += 1
    if task.labels["family"] == "price_match":
        stats["price_match"][money_error(current, goal)] += 1


async def main(directory, digest, targets):
    tasks = desk_catalog(directory / "shop2.parquet", digest)
    goals = json.loads(targets.read_bytes())
    for label in POLICIES:
        report = json.loads((directory / f"{label}.json").read_bytes())
        assert report["policy"] == POLICIES[label] and report["archive"] == digest
        stats = {k: Counter() for k in ("probe", "first_write", "failures", "overpayment", "price_match", "basis")}
        for row in report["rows"]:
            await analyze(tasks[row["id"]], row["arms"]["resume"], goals[row["id"]], stats)
        for group, counts in stats.items():
            print(label, group, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("targets", type=Path)
    asyncio.run(main(**vars(parser.parse_args())))
