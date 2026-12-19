# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the December 19 cutoff failure once on three new Data sandboxes, without running a task."""

import argparse
import asyncio
import base64
import fcntl
import time
import zipfile

import native
from common import CONTROL_SECONDS, RESERVE, ROOT, read, save
from queue_plan import LABEL, PREP_BUDGET, digest, limits
from queue_run import admit, stage_cost, stop
from schedule import Schedule
from shellbox.backends.daytona.machine import (
    EGRESS_PROBE_TARGETS,
    PROBE_CLOSED,
    PROBE_OPEN,
    DaytonaImageBuild,
    DaytonaMachineFactory,
    egress_probe,
)
from taskcompendium.pipeline.controls import control_machine_spec

BLOCK = ROOT / "blocks/5792"
ATTEMPT = BLOCK / "attempts/1e41e2f707aac2bb/reference-1"
RECEIPT_SHA = "85896dd7cdca5e7a376a3d2b913489739c178ee159a946e19ee72fdd03bc0fd1"
CHECKS = ROOT / "cutoff-checks"
COUNT = 3


def inspect():
    limits(ROOT)
    assert read(ROOT / "status.json")["next_position"] == int(BLOCK.name)
    progress = read(BLOCK / "progress.json")
    assert progress["inventory_empty"] and not progress["workers"] and progress["stop"] == "isolation_error"
    assert digest(ATTEMPT / "receipt.json") == RECEIPT_SHA
    receipt = read(ATTEMPT / "receipt.json")
    rows = {row["key"]: row for row in read(BLOCK / "converted.json")}
    row = rows[receipt["key"]]
    assert row["spec_sha"] == receipt["spec_sha"]
    with zipfile.ZipFile(ROOT / "packages/5792.zip") as archive:
        task = native.decode_task(row, archive.read(f"converted/{row['key']}.json"))
    spec = control_machine_spec(task.environment_requirements, 4096)
    dockerfile = next(item for item in spec.source.files if item.path == "Dockerfile")
    assert spec.offline_after_setup
    assert base64.b64decode(dockerfile.source.content_base64).decode().splitlines()[0] == "FROM " + row["image"]
    # Do not let recovery synthesize receipts for interrupted work in this checkpoint.
    starts = list((BLOCK / "attempts").glob("*/*/start.json"))
    assert len(starts) == progress["attempts"] and all(p.with_name("receipt.json").is_file() for p in starts)
    schedule = Schedule(BLOCK, rows, admit(BLOCK), 0)
    schedule.recover()
    replay = schedule.status()
    for key in ("attempts", "finished", "charged_hours", "cleanup_buffer_hours", "qualified"):
        assert replay[key] == progress[key]
    assert sum(r["status"] in {"isolation_error", "quarantined_isolation_error"} for r in schedule.results) == 1
    assert receipt["key"] not in {key for key, _, _ in schedule.pending(time.time())}
    if (ATTEMPT / "quarantine.json").exists():
        assert not schedule.stop and schedule.done[receipt["key"]] == "quarantined_isolation_error"
    else:
        assert schedule.stop == "isolation_error"
    print("Replayed", replay["attempts"], "controls.", receipt["key"], schedule.done[receipt["key"]], flush=True)
    return spec, row["image"]


async def probe(spec, image, number):
    assert not stop(ROOT) and not (BLOCK / "pause").exists()
    assert await native.capacity() >= 1
    factory = DaytonaMachineFactory(
        native.connection().client_factory(),
        ttl_minutes=30,
        auto_stop_interval=30,
        create_timeout=600,
        labels={"marin-task": LABEL, "preflight-id": f"cutoff-{number}"},
        image_build=DaytonaImageBuild.DECLARATIVE,
    )
    path = CHECKS / f"probe-{number}.json"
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
            assert before.exit_code == 0 and result["before"] == PROBE_OPEN
            await machine.block_network()
            after = await native.cmd(machine, script, "root")
            result["after"] = after.stdout.decode().strip()
            save(path, result)
            assert after.exit_code == 0 and result["after"] == PROBE_CLOSED
        finally:
            await machine.close()
    assert await native.absent(result["sandbox"]) and not await native.live(LABEL)
    result.update(deleted=True, seconds=round(time.time() - result["start"] + 5, 3))
    save(path, result)
    print("Probe", number, result["before"], result["after"], "deleted", result["seconds"], flush=True)
    return result


async def verify(spec, image):
    assert stage_cost(ROOT) + COUNT * (RESERVE + 5) <= PREP_BUDGET
    assert not await native.live(LABEL)
    CHECKS.mkdir()
    probes = [await probe(spec, image, number) for number in range(1, COUNT + 1)]
    assert len({p["sandbox"] for p in probes}) == COUNT and not await native.live(LABEL)
    assert digest(ATTEMPT / "receipt.json") == RECEIPT_SHA
    save(ATTEMPT / "quarantine.json", dict(receipt_sha=RECEIPT_SHA, at=time.time(), inventory_empty=True, probes=probes))
    inspect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "verify"))
    with (ROOT / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request, base_image = inspect()
        if parser.parse_args().action == "verify":
            asyncio.run(verify(request, base_image))
