# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze a metadata queue for the first offline screen. Never submit work or admit tasks."""

import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import decision
from common import CONTROL_SECONDS, ROOT, manifest, read, save
from draw import SEED, group, rank
from freeze_atlas_sample import candidates
from inventory import SUPPLEMENT
from schedule import effective_receipt

PANEL = ROOT.parent / "shared-runner-dec16"
VALIDATION = PANEL / "validation-20261217"
PILOTS = (ROOT.parent / "exact-a-pilot", ROOT.parent / "atlas-sample")
FOCUS_SHA = "a2fe0d54a5ac00d0130dad3bb4c2fb56ffad1ae3703004aa664dfbbe901eb873"
FIELDS = ("instance_id", "repo", "base_commit", "base_image_name", "log_parser", "shard", "row", "split_row")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def table(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def check_attempt(source, spec, directory, status):
    key = spec["key"]
    path = source / "converted" / f"{key}.json"
    assert digest(path) == spec["spec_sha"]
    task = read(path)
    assert task["labels"]["upstream_id"] == key and task["id"] == spec["task_id"]
    env = task["environment_requirements"]
    assert env["offline_after_setup"] and env["network"] == "allow"
    assert (env["cpus"], env["memory_mb"], env["storage_mb"]) == (1, 4096, 10240)
    # Restate the verdict from the original named tests. Keep ungraded attempts unresolved.
    suffix = "-1" if source == ROOT else ""
    ref = directory / ("reference" + suffix)
    sandboxes = set()
    times = []
    for control in ("reference", "unchanged"):
        out = directory / (control + suffix)
        receipt = effective_receipt(out / "receipt.json")
        assert receipt["key"] == key and receipt["control"] == control and receipt["spec_sha"] == spec["spec_sha"]
        times.append(receipt["seconds"])
        verdict = receipt["status"]
        if receipt.get("reward") is None:
            assert verdict in {"timeout", "error"}, (key, verdict)
        else:
            assert receipt["closed"] and receipt["cutoff"] and receipt["sandbox"] not in sandboxes, key
            sandboxes.add(receipt["sandbox"])
            head = receipt["head"] if source == ROOT else receipt["git"]["head"]
            assert head == spec["base"]
            observed = decision.classify(out, receipt, ref)
            assert observed == verdict, (key, observed, verdict)
        if verdict not in decision.NEXT:
            break
    assert verdict == status, (key, verdict, status)
    return times


def evidence(working, known):
    panel = {r["key"]: r for r in read(PANEL / "converted.json")}
    fresh = {r["key"]: r for r in read(ROOT / "converted.json")}
    content = {r["upstream_key"]: r for r in table(VALIDATION / "content-screen.csv")}
    records = {}
    observations = []
    stats = Counter()

    def record(source, spec, directory, status, arm, screen=""):
        key = spec["key"]
        item, decision.ROOT = known[key]
        assert key not in records and spec["base"] == item["base_commit"] and group(item) in working
        times = check_attempt(source, spec, directory, status)
        stats["controls"] += len(times)
        stats["qualified"] += status in decision.QUALIFIED
        stats["qualified_within_limit"] += status in decision.QUALIFIED and max(times) <= CONTROL_SECONDS
        stats["content_holds"] += screen == "content_hold"
        stats[arm] += 1
        records[key] = (arm, status, screen, spec["spec_sha"])
        return times

    for r in table(VALIDATION / "comparison.csv"):
        key = r["key"]
        assert r["spec_sha"] == panel[key]["spec_sha"] and r["task_id"] == content[key]["converted_task_id"]
        assert r["status"] == content[key]["control_status"]
        record(PANEL, panel[key], VALIDATION / r["evidence"], r["status"], "panel", content[key]["current_screen"])
    for r in table(ROOT / "outcomes.csv"):
        key = r["key"]
        if group(known[key][0]) not in working:
            continue
        spec = fresh[key]
        assert spec["order_key"] == rank(known[key][0]) and r["retries"] == "0"
        directory = ROOT / "attempts" / spec["order_key"][:16]
        times = record(ROOT, spec, directory, r["reason"], r["arm"])
        assert len(times) == int(r["attempts"]) and abs(sum(times) - float(r["seconds"])) < 0.01
        if r["arm"] == "random":
            # A reference timeout skips the unchanged checkout.
            observations.append(
                CONTROL_SECONDS if times[0] > CONTROL_SECONDS else sum(min(t, CONTROL_SECONDS) for t in times)
            )
    decision.ROOT = ROOT
    assert len(records) == 206 and len(observations) == 81
    stats["random_capped_seconds"] = round(sum(observations), 3)
    return records, stats


def history(working):
    known = {}
    holds = {}
    for path, profile in zip(PILOTS, ("standard", "one"), strict=True):
        for row in read(path / "manifest.json")["sample"]:
            known[row["instance_id"]] = (row, path)
        for r in read(path / "packaging.json"):
            if r["profile"] == profile and r["state"] == "held":
                holds[r["instance_id"]] = r["reason"]
    sample = manifest()["sample"]
    first = list(known) + [r["instance_id"] for r in sample if r["arm"] == "random"]
    for r in sample:
        assert r["order_key"] == rank(r)
        known[r["instance_id"]] = (r, ROOT)
    assert len(first) == 450 and len(known) == 563
    previous, stats = evidence(working, known)
    assert not holds.keys() & previous.keys()
    return known, first, holds, previous, stats


def ordered(directory):
    # Maintain a disk-backed index during ingestion so enumeration never sorts the full draw in memory.
    with closing(sqlite3.connect(directory / "draw.sqlite")) as db:
        db.execute("CREATE TABLE draw (k TEXT PRIMARY KEY, metadata TEXT) WITHOUT ROWID")
        db.executemany("INSERT INTO draw VALUES (?, ?)", ((rank(r), json.dumps(r)) for r in candidates()))
        db.commit()
        for k, metadata in db.execute("SELECT k, metadata FROM draw ORDER BY k"):
            yield k, json.loads(metadata)


def freeze(focus, out):
    assert digest(focus) == FOCUS_SHA
    groups = {(r["base"], r["parser"]): r for r in table(focus)}
    working = {g for g, r in groups.items() if r["decision"] == "working"}
    known, first, holds, previous, stats = history(working)
    print("Verified historical records", dict(stats), flush=True)
    counts, sizes = Counter(), Counter()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        tmp = Path(directory)
        with (tmp / "queue.csv").open("w", newline="") as pending, (tmp / "held.csv").open("w", newline="") as held:
            queue = csv.writer(pending)
            ledger = csv.writer(held)
            cols = ("global_rank", "order_key", *FIELDS)
            queue.writerow(("queue_position", *cols))
            ledger.writerow((*cols, "reason", "origin", "outcome", "prior_screen", "spec_sha"))
            for position, (k, item) in enumerate(ordered(tmp), 1):
                key = item["instance_id"]
                if position <= len(first):
                    assert key == first[position - 1]
                if key in known:
                    saved, _ = known.pop(key)
                    assert all(saved[f] == item[f] for f in item)
                pair = group(item)
                sizes[pair] += 1
                entry = (position, k, *(item[f] for f in FIELDS))
                reason = groups[pair]["decision"]
                prior = ("", "", "", "")
                if pair in working:
                    if key in previous:
                        reason = "prior_offline"
                        prior = previous.pop(key)
                    elif key in holds:
                        reason = "packaging_hold"
                        prior = ("packaging", holds[key], "", "")
                    else:
                        reason = "pending"
                counts[reason] += 1
                if reason == "pending":
                    queue.writerow((counts[reason], *entry))
                else:
                    ledger.writerow((*entry, reason, *prior))
        assert not known and not previous
        assert sizes == {g: int(r["eligible"]) for g, r in groups.items()}
        assert sum(counts.values()) == 68608 and counts["packaging_hold"] == 8
        hours = stats["random_capped_seconds"] * counts["pending"] / stats["random"] / 3600
        summary = dict(
            seed=SEED,
            revision=SUPPLEMENT,
            focus_sha256=FOCUS_SHA,
            decisions=counts,
            selected=sum(sizes[g] for g in working),
            previous=stats,
            limit=CONTROL_SECONDS,
            estimated_control_hours=round(hours, 2),
            files={name: digest(tmp / name) for name in ("queue.csv", "held.csv")},
        )
        save(tmp / "summary.json", summary)
        files = ("queue.csv", "held.csv", "summary.json")
        for name in files:
            if (out / name).exists() and digest(tmp / name) != digest(out / name):
                raise ValueError(f"Refusing to replace changed {name}")
        for name in files:
            if not (out / name).exists():
                (tmp / name).replace(out / name)
    print(json.dumps(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("focus", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    freeze(args.focus, args.out)
