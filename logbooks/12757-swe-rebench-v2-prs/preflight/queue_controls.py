# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stream one prepared block through the shared Data runner. Audit all controls before sealing it."""

import argparse
import hashlib
import json
import os
import resource
import time
import zipfile
from collections import Counter

import native
from assess import records, summarize, write_table
from batch import control
from common import ROOT, read, save
from queue_plan import (
    LABEL,
    RECEIPT_SHA,
    RECOVERY_BLOCK,
    REMAINING_IMAGES,
    blocks,
    check_probes,
    digest,
    hold_image,
    length,
    limits,
)
from queue_plan import rows as queue_rows
from queue_run import admit, package, stage_cost, stop
from schedule import hours_for_display, milliseconds


def storage_limit():
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 380 * 1024:
        return "controller memory limit"
    return stop(ROOT.parent.parent)


def package_contents(archive, plan):
    assert json.loads(archive.read("manifest.json")) == plan
    sample = plan["sample"]
    rows = json.loads(archive.read("converted.json"))
    holds = json.loads(archive.read("holds.json"))
    by_key = {r["key"]: r for r in rows}
    held = {r["key"] for r in holds}
    assert len(sample) == len(rows) + len(holds)
    assert [r["instance_id"] for r in sample if r["instance_id"] not in held] == list(by_key)
    assert len({r["order_key"][:16] for r in sample}) == len(sample)
    assert {r["instance_id"] for r in sample} == by_key.keys() | held
    for item in sample:
        key = item["instance_id"]
        if key in held:
            continue
        row = by_key[key]
        assert row["base"] == item["base_commit"] and row["order_key"] == item["order_key"]
        assert row["repo"] == item["repo"] and row["parser"] == item["log_parser"]
        assert row["recipe"] == item["base_image_name"] and row["rank"] == item["rank"]
        assert archive.getinfo(f"converted/{key}.json").file_size > 0
        assert archive.getinfo(f"rows/{key}.json").file_size > 0
    return by_key, holds


def inventory(root):
    limits(root)
    source = queue_rows(root)
    # The first two entries validate packaging only. Their controls are already recorded.
    assert read(root / "plans/1.json")["sample"] == [next(source), next(source)]
    totals = Counter()
    reasons = Counter()
    largest = 0
    for pos in blocks():
        receipt = package(root, pos)
        plan = read(root / "plans" / f"{pos}.json")
        assert plan["sample"] == [next(source) for _ in range(length(pos))]
        with zipfile.ZipFile(root / "packages" / f"{pos}.zip") as archive:
            by_key, holds = package_contents(archive, plan)
            assert len(by_key) == receipt["converted"]
            for member in archive.infolist():
                if member.filename.startswith("converted/"):
                    largest = max(largest, member.file_size)
            totals.update(packaged=len(by_key), deferred=len(holds), package_bytes=receipt["size"])
            reasons.update(h["reason"] for h in holds)
    assert next(source, None) is None
    summary = dict(totals, largest_spec_bytes=largest, reasons=reasons, staging_seconds=stage_cost(root))
    save(root / "inventory.json", summary)
    print(summary)


class Provider:
    capacity = staticmethod(native.capacity)
    absent = staticmethod(native.absent)

    def __init__(self, archive, plan):
        self.archive = archive
        self.plan = plan

    @staticmethod
    async def live():
        return await native.live(LABEL)

    def catalog(self):
        by_key, holds = package_contents(self.archive, self.plan)
        if int(ROOT.name) >= RECOVERY_BLOCK:
            proof = read(ROOT.parent.parent / "cutoff-checks/recovery.json")
            check_probes(proof)
            assert proof["receipt_sha"] == RECEIPT_SHA
            hold_image(by_key, holds)
        (ROOT / "rows").mkdir(exist_ok=True)
        for key in by_key:
            save(ROOT / "rows" / f"{key}.json", json.loads(self.archive.read(f"rows/{key}.json")))
        save(ROOT / "converted.json", list(by_key.values()))
        save(ROOT / "holds.json", holds)
        return by_key

    def load(self, row):
        encoded = self.archive.read(f"converted/{row['key']}.json")
        task = native.decode_task(row, encoded)
        assert task.labels["upstream_id"] == row["key"]
        return task

    async def execute(self, *args):
        assert args[0]["image"] in REMAINING_IMAGES
        return await native.execute(*args, label=LABEL, load_task=self.load)


def retain_evidence():
    # Include every attempt, even if interrupted before a reward. Only remove scratch copies
    # after reopening the durable archive and matching the digest of every member.
    final = ROOT / "evidence.zip"
    part = final.with_suffix(".part")
    expected = {}
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in (ROOT / "attempts").glob("*/*/*"):
            if not path.is_file():
                continue
            name = str(path.relative_to(ROOT))
            data = path.read_bytes()
            expected[name] = hashlib.sha256(data).digest()
            archive.writestr(name, data)
            if len(expected) % 100 == 0:
                time.sleep(0.05)
    with part.open("rb") as handle, zipfile.ZipFile(handle) as archive:
        os.fsync(handle.fileno())
        assert set(archive.namelist()) == expected.keys()
        for name, checksum in expected.items():
            assert hashlib.sha256(archive.read(name)).digest() == checksum
    part.replace(final)
    return final, expected


def seal(plan, bounds):
    rows, receipts, _, progress = records(plan)
    stats = summarize(rows)
    assert not stats["pending"] and not progress["stop"] and not progress["workers"] and progress["inventory_empty"]
    assert len(receipts) == progress["attempts"] and len(receipts) == len(list(ROOT.glob("attempts/*/*/start.json")))
    assert stats["qualified"] == progress["qualified"]
    total_ms = sum(milliseconds(r["seconds"] + 5) for r in receipts)
    cleanup_ms = sum(milliseconds(r.get("cleanup_buffer", 0)) for r in receipts)
    assert hours_for_display(total_ms) == progress["charged_hours"]
    assert hours_for_display(cleanup_ms) == progress["cleanup_buffer_hours"]
    assert total_ms + cleanup_ms <= milliseconds(bounds["seconds"])
    debit = (total_ms + cleanup_ms) / 1000
    for row, output in zip(plan["sample"], rows, strict=True):
        assert output["key"] == row["instance_id"]
        output["queue_position"] = row["queue_position"]
    write_table("outcomes.csv", rows)
    archive, members = retain_evidence()
    save(
        ROOT / "sealed.json",
        dict(
            stats,
            limits=bounds,
            debit=debit,
            outcomes_sha=digest(ROOT / "outcomes.csv"),
            archive_bytes=archive.stat().st_size,
            archive_sha=digest(archive),
        ),
    )
    for name in members:
        (ROOT / name).unlink()
    for pattern in ("*/*", "*"):
        for folder in (ROOT / "attempts").glob(pattern):
            folder.rmdir()
    (ROOT / "attempts").rmdir()


def main(action):
    if action == "inventory":
        inventory(ROOT)
        return 0
    if (ROOT / "sealed.json").exists():
        raise ValueError("Already finished")
    run = ROOT.parent.parent
    pos = int(ROOT.name)
    if action == "check" and (ROOT / "limits.json").exists():
        raise ValueError("Inspect a copy outside the live block directory")
    path = run / "packages" / f"{pos}.zip"
    assert digest(path) == package(run, pos)["sha"]
    plan = read(run / "plans" / f"{pos}.json")
    assert [r["queue_position"] for r in plan["sample"]] == list(range(pos, pos + length(pos)))
    with zipfile.ZipFile(path) as archive:
        provider = Provider(archive, plan)
        if action == "check":
            rows = provider.catalog()
            for row in rows.values():
                provider.load(row)
            print("Matched", len(rows), "native tasks to the pinned queue")
            return 0
        bounds = admit(ROOT)
        result = control(bounds["workers"], 0, provider, budget=lambda: (bounds, 0), stop_reason=storage_limit)
    if result == 0:
        seal(plan, bounds)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("check", "run", "inventory"))
    raise SystemExit(main(cli.parse_args().action))
