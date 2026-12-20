# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify immutable evidence and summarize this fixed draw only. No remote calls."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean, median, quantiles, stdev

from common import BUDGET, CONCURRENCY, ROOT, manifest, read, save
from decision import NEXT, QUALIFIED, UNCERTAIN, classify, failures
from schedule import TOOL_ERROR, effective_receipt, hours_for_display, milliseconds

UNRESOLVED = UNCERTAIN | {
    "setup_failed",
    "setup_interrupted",
    "patch_failed",
    "error",
    "no_test_evidence",
    "controller_error",
    "cleanup_uncertain",
    "isolation_error",
    "quarantined_isolation_error",
    "unverified_checkout",
    "image_unavailable",
}
BLOCKED = re.compile(
    r"network is unreachable|temporary failure in name resolution|could not resolve host|"
    r"no such host|network is blocked|unexpected (?:network|request)|fetch failed|"
    r"getaddrinfo (?:EAI_AGAIN|ENOTFOUND)|could not resolve hostname|"
    r"no matching package named.+found|offline mode|failed to download|"
    r"cannot assign requested address|ENETUNREACH|network access disabled|"
    r"connection refused|failed to connect to|offline and the artifact|"
    r"cannot access .* in offline|failed to look up address",
    re.I,
)


def runtime(r):
    if r["base_image_name"] == "c" and "cpp" in r["log_parser"]:
        return "C/C++"
    base = re.split("[_:-]", r["base_image_name"])[0]
    return {"c": "C/C++", "r": "R", "node": "Node", "php": "PHP", "ocaml": "OCaml"}.get(base, base.title())


def hint(out, rec):
    status = rec["status"]
    log = out / "test_output.log"
    text = log.read_text(errors="replace") if log.is_file() else rec.get("detail", "")
    missing = TOOL_ERROR.search(text)
    if missing:
        return "missing " + missing.group(1)
    if "Mix requires the Hex package manager" in text:
        return "Mix cannot find Hex"
    if status == "no_test_evidence" and "permission denied" in text.lower():
        return "permission denied"
    if status == "no_test_evidence" and "[build failed]" in text:
        return "build failed before tests"
    if status == "incomplete" and rec.get("command_exit") == 137:
        return "exit 137"
    if status in ("reference_named_failure", "base_not_discriminating", "reference_command_failure"):
        raw = read(out / "test_results.json")
        data = read(out / "report.json")
        names = set(data["fail_to_pass"]) | set(data["pass_to_pass"])
        if status == "reference_named_failure" and names & failures(raw):
            return "named failure parsed"
        if status == "reference_command_failure" and not failures(raw):
            return "nonzero without parsed failure"
        if status == "base_not_discriminating" and "error collecting" in text.lower():
            return "collection error"
    if BLOCKED.search(text):
        return "possible network or dependency failure"
    if status == "reference_named_failure":
        return "required pass absent"
    if status == "setup_failed" and "timed out" in rec.get("markers", []):
        return "setup timeout"
    if status == "base_not_discriminating" and rec.get("reward") == 1:
        return "base earns credit"
    return ""


def records(plan):
    ids = {r["key"]: r for r in read(ROOT / "converted.json")}
    held = {r["key"]: r["reason"] for r in read(ROOT / "holds.json")}
    progress = read(ROOT / "progress.json")
    held.update(progress.get("held_keys", {}))
    assert set(ids) | set(held) == {r["instance_id"] for r in plan["sample"]}
    results = []
    receipts = []
    for r in plan["sample"]:
        key = r["instance_id"]
        path = ROOT / "attempts" / r["order_key"][:16]
        details = dict(
            key=key,
            repo=r["repo"],
            arm=r["arm"],
            rank=r.get("rank"),
            runtime=runtime(r),
            base=r["base_image_name"],
            parser=r["log_parser"],
            reason=held.get(key, "pending"),
            hint="",
            attempts=0,
            retries=0,
            seconds=0,
            ref_reward=None,
            ref_exit=None,
            ref_setup=None,
            ref_elapsed=None,
            ref_tests=None,
            required_f2p=None,
            required_p2p=None,
            base_reward=None,
            base_exit=None,
            base_failed=None,
            base_setup=None,
            base_elapsed=None,
            graded=0,
        )
        ref = None
        for control, prefix in [("reference", "ref"), ("unchanged", "base")]:
            previous = None
            for f in sorted(path.glob(control + "-*/receipt.json")):
                out = f.parent
                start = read(out / "start.json")
                a = effective_receipt(f)
                assert a["key"] == key and a["spec_sha"] == ids[key]["spec_sha"] and a["control"] == control
                assert a["start"] == start["start"] and a["seconds"] >= 0 and a["finished"] >= a["start"]
                if previous:
                    assert "reward" not in previous and previous["number"] + 1 == a["number"] <= 3
                    details["retries"] += 1
                if a.get("reward") is not None:
                    details["graded"] += 1
                    assert a["head"] == r["base_commit"] and a["cutoff"] and a["ancestry_size"] > 0
                    if a["status"] not in UNRESOLVED and not a.get("reconciled"):
                        assert a["closed"] and classify(out, dict(a), ref) == a["status"]
                if control == "reference":
                    ref = out
                    details["ref_tests"] = sum(a.get("counts", {}).values())
                    details["required_f2p"] = ids[key]["f2p_count"]
                    details["required_p2p"] = ids[key]["p2p_count"]
                else:
                    assert ref and read(ref / "receipt.json")["status"] in NEXT
                    assert read(ref / "receipt.json").get("sandbox") != a.get("sandbox")
                    details["base_failed"] = a.get("named_failed")
                details["attempts"] += 1
                details["seconds"] += a["seconds"]
                details[prefix + "_setup"] = a.get("setup_elapsed")
                details[prefix + "_elapsed"] = a["seconds"]
                details[prefix + "_reward"] = a.get("reward")
                details[prefix + "_exit"] = a.get("command_exit")
                details["reason"] = a["status"]
                details["hint"] = hint(out, a)
                previous = a
                receipts.append(a)
        reason = details["reason"]
        if key in held:
            assert not details["attempts"]
            result = "unresolved" if reason == "quarantined_image" else "deferred"
        elif reason in NEXT or reason == "pending":
            result = "pending"
        elif reason in QUALIFIED:
            assert details["base_reward"] == 0 and details["ref_reward"] == 1 and details["base_failed"]
            result = "qualified"
        elif reason in UNRESOLVED:
            result = "unresolved"
        else:
            result = "failed"
        details.update(result=result, seconds=round(details["seconds"], 3))
        results.append(details)
    observed = [r["sandbox"] for r in receipts if r.get("sandbox")]
    assert len(set(observed)) == len(observed)
    return results, receipts, plan, progress


def summarize(rows):
    counts = Counter(r["result"] for r in rows)
    hours = sum(x["seconds"] for x in rows) / 3600
    n = counts["qualified"]
    summary = dict(
        drawn=len(rows),
        repos=len({x["repo"].casefold() for x in rows}),
        attempted=sum(r["attempts"] > 0 for r in rows),
        qualified=n,
        clean=sum(r["reason"] == "qualified_clean" for r in rows),
        failed=counts["failed"],
        deferred=counts["deferred"],
        unresolved=counts["unresolved"],
        pending=counts["pending"],
        controls=sum(r["attempts"] for r in rows),
        retries=sum(r["retries"] for r in rows),
        hours=round(hours, 4),
        hours_per_draw=round(hours / len(rows), 4) if rows and not counts["pending"] else None,
        hours_per_qualified=round(hours / n, 4) if n and not counts["pending"] else None,
    )
    assert sum(summary[k] for k in ["qualified", "failed", "deferred", "unresolved", "pending"]) == len(rows)
    return summary


def by_group(rows, plan):
    combos = defaultdict(list)
    for r in rows:
        combos[r["base"], r["parser"]].append(r)
    data = []
    for recipe in plan["groups"]:
        bunch = combos[recipe["base"], recipe["parser"]]
        assert bunch
        data.append(
            dict(
                runtime=bunch[0]["runtime"],
                base=recipe["base"],
                parser=recipe["parser"],
                population=recipe["count"],
                **summarize(bunch),
                outcomes=json.dumps(dict(Counter(r["reason"] for r in bunch)), sort_keys=True),
            )
        )
    assert sum(r["population"] for r in data) == 68608 and len(data) == 59
    return data


def timing(values):
    if len(values) < 2:
        return None
    return dict(
        median=round(median(values), 1),
        p90=round(quantiles(values, n=10, method="inclusive")[8], 1),
        max=round(max(values), 1),
    )


def forecast(rows):
    # Sample all screened PRs in rank order. Treat unresolved rows as zero current yield.
    assert len(rows) == 100 and all(r["result"] != "pending" for r in rows)
    sample = [r["seconds"] for r in rows]
    n = len(sample)
    z = 1.96
    rate = summarize(rows)["qualified"] / n
    mid = (rate + z * z / (2 * n)) / (1 + z * z / n)
    err = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    bound = z * stdev(sample) / math.sqrt(n)
    scale = 68608 / 3600
    return dict(
        observed_pct=round(rate * 100, 1),
        yield_pct_95=[round(100 * q, 1) for q in (mid - err, mid + err)],
        minutes_per_pr=round(mean(sample) / 60, 2),
        total_hours=round(mean(sample) * scale),
        hours_approx_95=[round(t * scale) for t in (max(0, mean(sample) - bound), mean(sample) + bound)],
        days_at_24=round(mean(sample) * scale / 24 / 24, 1),
        expected_qualifying=round(rate * 68608),
    )


def time_limit_sensitivity(rows, minutes):
    """Estimate a shorter control deadline retrospectively, skipping base runs after reference timeouts."""
    limit = minutes * 60
    observed = sum(r["seconds"] for r in rows)
    estimate = 0
    lost = affected = 0
    for r in rows:
        ref = r["ref_elapsed"] or 0
        base = r["base_elapsed"] or 0
        # Keep any previous transient attempts fully charged.
        estimate += r["seconds"] - ref - base
        estimate += min(ref, limit)
        if ref <= limit:
            estimate += min(base, limit)
        if max(ref, base) > limit:
            affected += 1
            lost += r["result"] == "qualified"
    return dict(
        minutes=minutes,
        affected=affected,
        lost=lost,
        saved_hours=round((observed - estimate) / 3600, 3),
        saved_pct=round(100 * (observed - estimate) / observed, 1),
    )


def write_table(name, rows):
    destination = ROOT / name
    tmp = destination.with_suffix(".part")
    with tmp.open("w") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    tmp.replace(destination)


def summarize_run(rows, receipts, plan, progress):
    stages = [read(p) for p in ROOT.glob("stage-*.json")]
    cost = sum(a["seconds"] for a in receipts)
    debit_ms = sum(milliseconds(a["seconds"]) for a in stages) + sum(milliseconds(a["seconds"] + 5) for a in receipts)
    buffer_ms = sum(milliseconds(a.get("cleanup_buffer", 0)) for a in receipts)
    changes = [(r["start"], 1) for r in receipts] + [(r["finished"], -1) for r in receipts]
    high = active = 0
    for _, v in sorted(changes):
        active += v
        high = max(active, high)
    assert high <= CONCURRENCY and debit_ms + buffer_ms <= milliseconds(BUDGET)
    full = all(r["result"] != "pending" for r in rows)
    if full:
        assert all(r["deleted"] for r in stages) and progress["inventory_empty"] and progress["workers"] == 0
        assert progress["attempts"] == len(receipts) and hours_for_display(debit_ms) == progress["charged_hours"]
        assert hours_for_display(buffer_ms) == progress.get("cleanup_buffer_hours", 0)
        assert progress["qualified"] == summarize(rows)["qualified"]
        assert not list(f for f in ROOT.glob("attempts/*/*/start.json") if not f.with_name("receipt.json").is_file())
    sample = [r for r in rows if r["arm"] == "random"]
    extras = [r for r in rows if r["arm"] == "coverage"]
    assert [r["rank"] for r in sample] == list(range(351, 451)) and len(extras) == 113
    current = {"qualified", "failed", "unresolved", "deferred"}
    prefix = 0
    while prefix < len(sample) and sample[prefix]["result"] in current:
        prefix += 1
    accepted = [r for r in rows if r["result"] == "qualified"]
    by_arm = {}
    for label, group in [("random", sample), ("coverage", extras), ("total", rows)]:
        s = summarize(group)
        s["reasons"] = dict(Counter(r["reason"] for r in group))
        s["exit_nonzero_with_credit"] = sum(r["ref_reward"] == 1 and r["ref_exit"] not in (None, 0) for r in group)
        s["exit_without_parsed_failure"] = sum(r["hint"] == "nonzero without parsed failure" for r in group)
        if not s["pending"] and s["hours"]:
            s["deadlines"] = [time_limit_sensitivity(group, minutes) for minutes in (5, 10, 15, 20)]
        by_arm[label] = s
    by_runtime = {k: summarize([r for r in rows if r["runtime"] == k]) for k in sorted({r["runtime"] for r in rows})}
    files = [p for p in (ROOT / "attempts").glob("*/*/*") if p.is_file()]
    times = [a for a in receipts if a.get("setup_elapsed") and a.get("reward") is not None]
    return dict(
        arms=by_arm,
        by_runtime=by_runtime,
        setup_seconds=timing([a["setup_elapsed"] for a in times]),
        after_setup_seconds=timing([a["seconds"] - a["setup_elapsed"] for a in times]),
        control_seconds=timing([a["seconds"] for a in receipts]),
        control_peak=high,
        cutoff_with_grades=len(times),
        graded=sum(a.get("reward") is not None for a in receipts),
        stage_seconds=sum(r["seconds"] for r in stages),
        control_hours=round(cost / 3600, 4),
        debited_hours=hours_for_display(debit_ms),
        cleanup_buffer_hours=hours_for_display(buffer_ms),
        attempt_bytes=sum(p.stat().st_size for p in files),
        full=full,
        random_prefix=prefix,
        forecast=forecast(sample) if prefix == 100 else None,
        all_named_failures_observed=sum(r["base_failed"] == r["required_f2p"] for r in accepted),
        named_preservation=sum(r["required_p2p"] > 0 for r in accepted),
        reconciled=bool(progress.get("inventory_empty")),
        sessions=len(list(ROOT.glob("session-*.json"))),
        input_sha256=hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
        revision=plan["revision"],
    )


def main():
    rows, receipts, plan, progress = records(manifest())
    stats = summarize_run(rows, receipts, plan, progress)
    write_table("outcomes.csv", rows)
    write_table("by-recipe.csv", by_group(rows, plan))
    save(ROOT / "assessment.json", stats)
    print("complete", stats["full"], "random prefix", stats["random_prefix"], "debited hours", stats["debited_hours"])
    print(stats["arms"]["total"])
    if stats["forecast"]:
        print(stats["forecast"])


if __name__ == "__main__":
    main()
