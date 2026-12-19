# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the four remaining images and record the two reviewed holds on this queue."""

import argparse
import asyncio
import base64
import fcntl
import json
import time
import zipfile

import native
from common import CONTROL_SECONDS, RESERVE, ROOT, read, save
from queue_plan import (
    CHECKOUT_RECEIPT_SHA,
    FAILED_KEY,
    HELD_IMAGE,
    LABEL,
    PREP_BUDGET,
    RECEIPT_SHA,
    RECOVERY_BLOCK,
    REMAINING_IMAGES,
    blocks,
    check_probes,
    digest,
    hold_image,
    limits,
)
from queue_run import admit, probe_cost, stage_cost, stop
from schedule import Schedule
from shellbox.backends.daytona.machine import (
    EGRESS_PROBE_TARGETS,
    DaytonaImageBuild,
    DaytonaMachineFactory,
    egress_probe,
)
from shellbox.machine import MachineOperationFailed
from taskcompendium.pipeline.controls import control_machine_spec

BLOCK = ROOT / "blocks" / str(RECOVERY_BLOCK)
ATTEMPT = BLOCK / "attempts/1e41e2f707aac2bb/reference-1"
CHECKOUT = BLOCK / "attempts/1e536cd055596f3c/reference-1"
CHECKS = ROOT / "cutoff-checks"


def image_holds():
    held = {}
    packaged = 0
    for pos in blocks():
        with zipfile.ZipFile(ROOT / "packages" / f"{pos}.zip") as archive:
            rows = json.loads(archive.read("converted.json"))
        packaged += len(rows)
        for row in rows:
            if row["image"] == HELD_IMAGE:
                assert pos >= RECOVERY_BLOCK
                held[row["key"]] = dict(block=pos, recipe=row["recipe"], result="unresolved")
            else:
                assert row["image"] in REMAINING_IMAGES
    assert packaged == read(ROOT / "inventory.json")["packaged"]
    assert len(held) == 25 and FAILED_KEY in held
    return held


def replay():
    limits(ROOT)
    assert read(ROOT / "status.json")["next_position"] == int(BLOCK.name)
    progress = read(BLOCK / "progress.json")
    assert progress["inventory_empty"] and not progress["workers"] and progress["stop"] == "isolation_error"
    assert digest(ATTEMPT / "receipt.json") == RECEIPT_SHA
    receipt = read(ATTEMPT / "receipt.json")
    rows = {row["key"]: row for row in read(BLOCK / "converted.json")}
    assert receipt["key"] == FAILED_KEY and rows[FAILED_KEY]["image"] == HELD_IMAGE
    hold_image(rows, [])
    # Do not let recovery synthesize receipts for interrupted work in this checkpoint.
    starts = list((BLOCK / "attempts").glob("*/*/start.json"))
    assert len(starts) == progress["attempts"] and all(p.with_name("receipt.json").is_file() for p in starts)
    schedule = Schedule(BLOCK, rows, admit(BLOCK), 0)
    schedule.recover()
    replayed = schedule.status()
    for key in ("attempts", "finished", "charged_hours", "cleanup_buffer_hours", "qualified"):
        assert replayed[key] == progress[key]
    assert all(rows[key]["image"] in REMAINING_IMAGES for key, _, _ in schedule.pending(time.time()))
    return rows, schedule


async def hold_checkout():
    # Only acknowledge this saved reference attempt. Do not create a sandbox or retry the task.
    rows, schedule = replay()
    path = CHECKOUT / "receipt.json"
    assert digest(path) == CHECKOUT_RECEIPT_SHA
    failure = read(path)
    key = failure["key"]
    assert key == "mila-udem__fuel-156" and rows[key]["image"] in REMAINING_IMAGES
    assert failure["phase"] == "checkout" and failure["cutoff"] and "reward" not in failure
    assert schedule.done[FAILED_KEY] == "quarantined_isolation_error"
    assert schedule.done[key] == schedule.stop == "isolation_error"
    assert schedule.status()["outcomes"]["isolation_error"] == 1
    check_probes(read(CHECKS / "recovery.json"))
    assert await native.absent(failure["sandbox"]) and not await native.live(LABEL)
    proof = dict(receipt_sha=CHECKOUT_RECEIPT_SHA, at=time.time(), absent=failure["sandbox"], inventory_empty=True)
    save(CHECKOUT / "quarantine.json", proof)
    _, recovered = replay()
    assert not recovered.stop and recovered.done[key] == "unverified_checkout"
    assert recovered.done == {**schedule.done, key: "unverified_checkout"}
    assert key not in {task for task, _, _ in recovered.pending(time.time())}
    print("Replayed", len(recovered.results), "controls. Confirmed deletion, empty inventory and one checkout hold.")


def inspect():
    rows, schedule = replay()
    assert sum(r["status"] in {"isolation_error", "quarantined_isolation_error"} for r in schedule.results) == 1
    assert FAILED_KEY not in {key for key, _, _ in schedule.pending(time.time())}
    if (ATTEMPT / "quarantine.json").exists():
        assert not schedule.stop and schedule.done[FAILED_KEY] == "quarantined_isolation_error"
    else:
        assert schedule.stop == "isolation_error"
    print("Replayed", len(schedule.results), "controls.", FAILED_KEY, schedule.done[FAILED_KEY], flush=True)
    specs = {}
    package = ROOT / "packages" / f"{RECOVERY_BLOCK}.zip"
    assert digest(package) == read(BLOCK / "limits.json")["sha"]
    with zipfile.ZipFile(package) as archive:
        for image in sorted(REMAINING_IMAGES):
            row = next(row for row in rows.values() if row["image"] == image)
            task = native.decode_task(row, archive.read(f"converted/{row['key']}.json"))
            spec = control_machine_spec(task.environment_requirements, 4096)
            dockerfile = next(item for item in spec.source.files if item.path == "Dockerfile")
            assert spec.offline_after_setup
            assert base64.b64decode(dockerfile.source.content_base64).decode().splitlines()[0] == "FROM " + image
            specs[image] = spec
    return specs


async def confirm_cleanup(path, result):
    # Close may return before Daytona removes the sandbox from the inventory.
    for delay in (0, 5, 20, 45):
        await asyncio.sleep(delay)
        if await native.absent(result["sandbox"]) and not await native.live(LABEL):
            if not result["deleted"]:
                result.update(deleted=True, seconds=round(time.time() - result["start"] + 5, 3))
                save(path, result)
            print(path.stem, result["before"], result["after"], "deleted", result["seconds"], flush=True)
            return result
    raise RuntimeError("Cannot verify cutoff probe deletion and empty run inventory")


async def probe(spec, image, number):
    assert not stop(ROOT) and not (BLOCK / "pause").exists()
    path = CHECKS / f"probe-{number}.json"
    if path.exists():
        saved = read(path)
        assert saved["image"] == image and "before" in saved and "after" in saved
        return await confirm_cleanup(path, saved)
    assert await native.capacity() >= 1
    factory = DaytonaMachineFactory(
        native.connection().client_factory(),
        ttl_minutes=30,
        auto_stop_interval=30,
        create_timeout=600,
        labels={"marin-task": LABEL, "preflight-id": f"cutoff-{number}"},
        image_build=DaytonaImageBuild.DECLARATIVE,
    )
    result = dict(start=time.time(), seconds=RESERVE + 5, deleted=False, image=image)
    save(path, result)
    script = egress_probe(EGRESS_PROBE_TARGETS)
    async with asyncio.timeout(CONTROL_SECONDS):
        machine = await factory.create(spec)
        try:
            result["sandbox"] = machine.sandbox.id
            save(path, result)
            # Use the same root TCP probe on both sides of Shellbox's own mandatory cutoff check.
            before = await native.cmd(machine, script, "root")
            result["before"] = before.stdout.decode().strip()
            save(path, result)
            if before.exit_code != 0:
                result["before"] = "NO_PROBE"
            try:
                await machine.block_network()
            except MachineOperationFailed as error:
                result["after"] = "OPEN" if str(error).endswith("'OPEN'") else "NO_PROBE"
            else:
                after = await native.cmd(machine, script, "root")
                result["after"] = after.stdout.decode().strip() if after.exit_code == 0 else "NO_PROBE"
            save(path, result)
        finally:
            await machine.close()
    return await confirm_cleanup(path, result)


async def verify(specs):
    assert set(specs) == REMAINING_IMAGES
    remaining = sum(not (CHECKS / f"probe-{i}.json").exists() for i in range(2, 2 + len(specs)))
    assert stage_cost(ROOT) + probe_cost(ROOT) + remaining * (RESERVE + 5) <= PREP_BUDGET
    prior = read(CHECKS / "confirmation-1.json")
    assert prior["path_sha256"] == digest(CHECKS / "probe-1.json") and prior["after"] == "OPEN"
    assert prior["absent"] == read(CHECKS / "probe-1.json")["sandbox"]
    assert await native.absent(prior["absent"]) and not await native.live(LABEL)
    assert not (CHECKS / "recovery.json").exists() and not (ATTEMPT / "quarantine.json").exists()
    save(CHECKS / "holds.json", image_holds())
    probes = [await probe(spec, image, i) for i, (image, spec) in enumerate(specs.items(), 2)]
    assert not await native.live(LABEL)
    assert digest(ATTEMPT / "receipt.json") == RECEIPT_SHA
    proof = dict(receipt_sha=RECEIPT_SHA, at=time.time(), inventory_empty=True, probes=probes, held_image=HELD_IMAGE)
    check_probes(proof)
    save(ATTEMPT / "quarantine.json", proof)
    inspect()
    save(CHECKS / "recovery.json", proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "verify", "hold-checkout"))
    action = parser.parse_args().action
    with (ROOT / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "hold-checkout":
            asyncio.run(hold_checkout())
        else:
            requests = inspect()
            if action == "verify":
                asyncio.run(verify(requests))
