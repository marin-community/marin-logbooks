# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate the fixed sample with complete-pair, release and elapsed-time denominators."""

import json
from collections import Counter
from datetime import datetime
from statistics import mean, median

from fetch_exact_a import PANEL


def lifecycle(directory):
    lines = (directory / "lifecycle.log").read_text().splitlines()
    intervals = {}
    for line in lines:
        stamp, body = line.split(" {", 1)
        event = json.loads("{" + body)
        name = event["requested_name"]
        times = intervals.setdefault(name, {})
        times[event["event"]] = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S,%f")
    total = 0
    for times in intervals.values():
        end = times.get("deleted") or times.get("absent")
        if end is None:
            return None
        total += (end - times["create_requested"]).total_seconds()
    return (total, set(intervals)) if intervals else None


def control_diagnosis(r):
    if r["exception"]:
        return r["exception"]
    if r["command_exit"] == 127:
        return "command_not_found"
    if r["command_exit"] == 124:
        return "command_timed_out"
    if not r["reported"]:
        return "source_report_missing"
    if r["passed"]:
        return "pass"
    if r["agent"] == "oracle" and r["command_exit"] != 0:
        return "reference_command_nonzero_or_missing"
    if r["agent"] == "nop" and r["reward"] == 1:
        return "unchanged_checkout_earns_reward"
    if r["p2p"][0] != r["p2p"][1]:
        return "preservation_test_unconfirmed"
    if r["agent"] == "nop" and r["named_failures"] == 0:
        return "no_exact_named_failure_observed"
    return "reference_fix_does_not_satisfy_grader"


def compute():
    manifest = json.loads((PANEL / "manifest.json").read_bytes())
    packages = json.loads((PANEL / "packaging.json").read_bytes())
    grouped = {}
    results = []
    sandbox_names = set()
    for f in sorted((PANEL / "replay").glob("*/record.json")):
        r = json.loads(f.read_bytes())
        measured = lifecycle(f.parent)
        assert measured is not None, f
        seconds, names = measured
        assert names.isdisjoint(sandbox_names), f
        sandbox_names.update(names)
        r["sandbox_seconds"] = seconds
        r["diagnosis"] = control_diagnosis(r)
        key = (r["instance_id"], r["profile"], r["repeat"])
        pair = grouped.setdefault(key, {})
        assert r["agent"] not in pair, f
        pair[r["agent"]] = r
        results.append(r)
    panels = {}
    for label, profile, repeat in [("baseline", "standard", 1), ("repeat", "standard", 2), ("smaller", "small", 1)]:
        rows = []
        for item in manifest["sample"]:
            key = item["instance_id"]
            if label != "baseline" and key not in manifest["audit_and_resource_subset"]:
                continue
            pair = grouped.get((key, profile, repeat), {})
            entry = {"instance_id": key, "repo": item["repo"], "log_parser": item["log_parser"]}
            package = next(r for r in packages if r["profile"] == profile and r["instance_id"] == key)
            if package["state"] == "held":
                entry["disposition"] = package["reason"]
            else:
                entry["disposition"] = "pending"
            if pair.keys() == {"nop", "oracle"}:
                nop, oracle = pair["nop"], pair["oracle"]
                entry.update(
                    complete=True,
                    disposition="accepted" if nop["passed"] and oracle["passed"] else "held_after_execution",
                    diagnoses=[nop["diagnosis"], oracle["diagnosis"]],
                    both_graded=nop["graded"] and oracle["graded"],
                    binary=nop["reward"] == 0
                    and oracle["reward"] == 1
                    and not (nop["exception"] or oracle["exception"]),
                    named=nop["passed"]
                    and oracle["reported"]
                    and oracle["reward"] == 1
                    and not oracle["exception"]
                    and oracle["f2p"][1] > 0
                    and oracle["f2p"][0] == oracle["f2p"][1]
                    and oracle["p2p"][0] == oracle["p2p"][1],
                    accepted=nop["passed"] and oracle["passed"],
                    seconds=nop["sandbox_seconds"] + oracle["sandbox_seconds"],
                )
            rows.append(entry)
        finished = [r for r in rows if r.get("complete")]
        controls = [r for r in results if r["profile"] == profile and r["repeat"] == repeat]
        seconds = sum(r["sandbox_seconds"] for r in controls)
        accepted = sum(r["accepted"] for r in finished)
        panels[label] = dict(
            denominator=len(rows),
            complete_pairs=len(finished),
            both_graded=sum(r["both_graded"] for r in finished),
            expected_binary_rewards=sum(r["binary"] for r in finished),
            named_controls_pass=sum(r["named"] for r in finished),
            clean_reference_and_named=accepted,
            all_control_seconds=seconds,
            seconds_per_accepted=seconds / accepted if accepted else None,
            physical_vcpu_hours=seconds / 3600 * (2 if profile == "small" else 4),
            memory_gib_hours=seconds / 3600 * (4 if profile == "small" else 8),
            mean_pair_seconds=mean(r["seconds"] for r in finished) if finished else None,
            median_pair_seconds=median(r["seconds"] for r in finished) if finished else None,
            rows=rows,
        )
    matched = {}
    for label in ("repeat", "smaller"):
        paired = []
        for a in panels[label]["rows"]:
            b = next(r for r in panels["baseline"]["rows"] if r["instance_id"] == a["instance_id"])
            if a.get("complete") and b.get("complete"):
                paired.append((a, b))
        matched[label] = dict(
            complete=len(paired),
            both_accept=sum(a["accepted"] and b["accepted"] for a, b in paired),
            baseline_only=sum(b["accepted"] and not a["accepted"] for a, b in paired),
            alternative_only=sum(a["accepted"] and not b["accepted"] for a, b in paired),
            neither=sum(not a["accepted"] and not b["accepted"] for a, b in paired),
            baseline_seconds=sum(b["seconds"] for a, b in paired),
            alternative_seconds=sum(a["seconds"] for a, b in paired),
        )
    receipts = [
        *(PANEL / "replay").glob("*/provider-usage.json"),
        *(PANEL / "interrupted").glob("*/*/provider-usage.json"),
    ]
    billed_seconds = sum(
        (datetime.fromisoformat(period["endAt"]) - datetime.fromisoformat(period["startAt"])).total_seconds()
        for receipt in receipts
        for period in json.loads(receipt.read_bytes())
    )
    additional_seconds = sum(
        json.loads(f.read_bytes())["reserved_elapsed_seconds"]
        for f in (PANEL / "replay").glob("*/record.json")
        if not (f.parent / "provider-usage.json").exists()
    )
    return dict(
        interrupted_attempts=len(list((PANEL / "interrupted").glob("*/*/provider-reconciliation.json"))),
        attempts_with_provider_usage=len(receipts),
        provider_reconciled_hours=billed_seconds / 3600,
        trials=len(results),
        confirmed_teardowns=len(sandbox_names),
        matched=matched,
        graded=sum(r["graded"] for r in results),
        sandbox_hours=sum(r["sandbox_seconds"] for r in results) / 3600,
        conservative_budget_hours=(billed_seconds + additional_seconds) / 3600,
        standard_packaging=dict(Counter(r["state"] for r in packages if r["profile"] == "standard")),
        panels=panels,
        controls=results,
    )


if __name__ == "__main__":
    data = compute()
    temp = PANEL / "summary.tmp"
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(PANEL / "summary.json")
    print(json.dumps({k: v for k, v in data.items() if k not in {"panels", "controls"}}))
    for name, panel in data["panels"].items():
        print(name, {k: v for k, v in panel.items() if k != "rows"})
