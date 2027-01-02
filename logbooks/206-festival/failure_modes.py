# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct payment, ticket, and inventory errors and inspect evidence before first writes."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from pathlib import Path

from rolloutengine.harness.office.shop import MUTATIONS, ShopSession, unpack

from experiments.post_training.festival.browser import desk_catalog

from .resume import ARMS, case_for

READS = {"ticket", "order", "policy", "slack", "comments", "notes"}
WRITES = set(MUTATIONS) | {"create_credit_note", "create_refund", "reactions_add"}


def money_error(got, want):
    if got["notes"] == want["notes"] and got["refunds"] == want["refunds"]:
        return "correct"
    if not want["notes"]:
        return "unneeded"
    if not got["notes"]:
        return "standalone" if got["refunds"] else "missing"
    if len(got["notes"]) > 1:
        return "multiple"
    invoice, amount, credit, card, reason = got["notes"][0]
    target = want["notes"][0]
    if invoice != target[0]:
        return "invoice"
    if amount != target[1]:
        return "over" if amount > target[1] else "under"
    if [credit, card] != target[2:4]:
        return "destination"
    return "reason" if reason and got["refunds"] == want["refunds"] else "extra refund"


def evidence(name, args, result, tid, order, latest):
    oid = order["id"]
    if name == "files_get" and result["current"]:
        return "policy"
    if name == "show_ticket" and str(result["ticket"]["id"]) == tid:
        return "ticket"
    if name == "search_tickets" and any(str(t["id"]) == tid for t in result["results"]):
        return "ticket"
    if name == "get_order" and result["id"] == oid:
        return "order"
    if name == "list_orders" and any(o["id"] == oid for o in result["orders"]):
        return "order"
    if name == "list_ticket_comments" and str(args["ticket_id"]) == tid:
        return "comments"
    if name == "list_credit_notes" and args.get("invoice") in (None, order["invoice"]):
        return "notes"
    if name == "search_messages" and latest in result["messages"]["matches"]:
        return "slack"
    if name == "conversations_history" and latest in result["messages"]:
        return "slack"
    return None


def diff(got, want):
    fields = set()
    for edit in got["edits"] + want["edits"]:
        if edit not in got["edits"] or edit not in want["edits"]:
            fields.add(edit[2] if edit[0] == "tickets" else edit[0])
    if got["reactions"]:
        fields.add("reaction")
    if money_error(got, want) != "correct":
        fields.add("money")
    return fields


async def inspect(task, want, out, stats):
    base = unpack(task.environment_requirements.tool_providers["festival"].initial_state["snapshot"])
    tid = case_for(task).intended
    ticket = base.tickets[tid]
    order = base.orders[ticket["external_id"]]
    latest = next(m for m in reversed(base.messages) if m["order"] == order["id"])
    session = ShopSession(base)
    reads = set()
    errors = Counter()
    first = None
    rejected = False
    standalone_after = False
    before = None
    proposed = []
    invalid_total = False
    prior = False
    spent = 0
    duplicates = 0
    seen = set()
    for turn in out["turns"]:
        fresh = set()
        for call in turn["calls"]:
            f = call["function"]
            name = f["name"]
            try:
                args = json.loads(f["arguments"])
            except ValueError:
                errors["parse"] += 1
                continue
            if not isinstance(args, dict):
                errors["shape"] += 1
                continue
            result = json.loads((await session.call(name, args)).content)
            if "error" in result:
                errors[result["error"]] += 1
                if name == "create_credit_note":
                    rejected = True
                    if "amount" not in args and "lines" not in args:
                        invalid_total = True
                        value = args.get("credit_amount", 0) + args.get("refund_amount", 0)
                        if want["notes"]:
                            n = want["notes"][0]
                            if (
                                value == n[1]
                                and args.get("invoice") == n[0]
                                and args.get("credit_amount", 0) == n[2]
                                and args.get("refund_amount", 0) == n[3]
                            ):
                                proposed.append(1)
                continue
            if name in WRITES:
                if first is None:
                    first = reads.copy()
                if name == "create_refund" and rejected:
                    standalone_after = True
                if name == "create_credit_note":
                    spent += result["amount"]
            else:
                token = (name, json.dumps(args, sort_keys=True))
                duplicates += token in seen
                seen.add(token)
                if source := evidence(name, args, result, tid, order, latest):
                    fresh.add(source)
        reads.update(fresh)
        if first is not None and before is None:
            before = reads.copy()
        got = session.snapshot().value
        prior |= got == want
    await session.close()
    win = int(out["reward"])
    assert (got == want) == bool(win)
    mismatch = diff(got, want)
    assert bool(mismatch) != bool(win)
    reason = money_error(got, want)
    disposition = next(set(v) - set(ticket["tags"]) for _, _, k, v in want["edits"] if k == "tags").pop()
    at_cap = out["stop"] == "max_turns"
    facts = dict(
        n=1,
        wins=win,
        fail_cap=at_cap and not win,
        never_wrote=first is None,
        undid=prior and not win,
        rejected=rejected,
        standalone_after=standalone_after,
        errors=bool(errors),
        repeated=duplicates > 0,
        lost_reads=first is not None and first != READS,
        complete=first == READS,
        pass_missing=bool(win) and first != READS,
        pass_complete=bool(win) and first == READS,
    )
    stats["all"].update(facts)
    stats["api_episodes"].update(errors.keys())
    stats["money"][reason] += 1
    stats["family"][task.labels["family"], win] += 1
    stats["result"][disposition, win] += 1
    stats["money_by_result"][disposition, reason] += 1
    if invalid_total:
        stats["no_amount"].update(
            dict(
                n=1,
                wins=win,
                correct_proposal=bool(proposed),
                wrong_money=reason != "correct",
                unneeded=not want["notes"],
                missing=reason == "missing",
                missing_and_correct=reason == "missing" and bool(proposed),
            )
        )
    if disposition == "approval":
        stats["approval"].update(
            dict(
                n=1,
                already_paid=reason == "unneeded",
                current_policy="policy" in (first or set()),
                policy_paid=reason == "unneeded" and "policy" in first,
            )
        )
    if reason == "over":
        prior_amount = sum(n["amount"] for n in base.credit_notes if n["invoice"] == order["invoice"])
        stats["over"].update(
            dict(n=1, prior_ignored=prior_amount > 0 and got["notes"][0][1] == want["notes"][0][1] + prior_amount)
        )
    if win:
        stats["process"].update(dict(strict=first == READS, inclusive=before == READS, ever=reads == READS))
        stats["missing_on_pass"].update(READS - first)
    if not win:
        stats["failure"].update(facts)
        stats["mismatches"].update(mismatch)
        stats["only"]["+".join(sorted(mismatch))] += 1
        stats["cap" if at_cap else "stop"].update(mismatch)
        stats["groups"][
            "+".join(
                k
                for k, s in (
                    ("money", {"money"}),
                    ("ticket", {"tags", "status", "assignee_id", "priority"}),
                    ("other", {"orders", "products", "reaction"}),
                )
                if s & mismatch
            )
        ] += 1
        if mismatch == {"tags"}:
            tags = session.store.tickets[tid]["tags"]
            if disposition in tags and set(ticket["tags"]) <= set(tags):
                stats["extra_only"]["n"] += 1
            stats["tags_only"][
                ("missing" if disposition not in tags else "has_target", set(ticket["tags"]) <= set(tags))
            ] += 1
    for source in READS:
        stats["reads"][source, int(source in (first or set())), win] += 1
    stats["joint"][first == READS, reason == "correct", win] += 1
    stats["note"][rejected, bool(spent), reason] += 1


async def main(directory, digest, targets, label):
    tasks = desk_catalog(directory / "shop2.parquet", digest)
    rows = json.loads((directory / f"{label}.json").read_bytes())["rows"]
    expected = json.loads(targets.read_bytes())
    for arm in ARMS:
        stats = defaultdict(Counter)
        for row in rows:
            await inspect(tasks[row["id"]], expected[row["id"]], row["arms"][arm], stats)
        for kind, counts in stats.items():
            print(label, arm, kind, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("targets", type=Path)
    parser.add_argument("label")
    asyncio.run(main(**vars(parser.parse_args())))
