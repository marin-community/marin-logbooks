# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare disjoint blocks on Daytona Data. Guest machines have no controller credentials."""

import argparse
import asyncio
import fcntl
import hashlib
import io
import json
import re
import shutil
import time
import zipfile

import native
from common import ROOT, read, save
from daytona import CreateSandboxFromImageParams, Resources
from queue_plan import DEADLINE, FIRST, LABEL, PREP_BUDGET, RESERVE_BYTES, blocks, digest, limits

STAGE = ROOT / "staging"
PACKAGES = ROOT / "packages"
STAGE_LABEL = LABEL + "-prep"
BUNDLE = ROOT / "prep.tar.gz"
VERIFY = ROOT.parent / "live-recovery-20261218"
RESERVATION = 75 * 60
PARALLEL = 12
SETUP = (
    "mkdir /tmp/prepare && cd /tmp/prepare && tar xzf /tmp/prep.tar.gz && "
    "python -m pip install --disable-pip-version-check --no-cache-dir -q -r book/preflight/prep-requirements.txt"
)
BUILD = (
    "cd /tmp/prepare && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "
    "HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -u book/preflight/prep_guest.py"
)


def retained(start):
    return PACKAGES / f"{start}.json"


def check_pair(path):
    with zipfile.ZipFile(path) as archive:
        pilot = read(VERIFY / "converted.json")
        rows = json.loads(archive.read("converted.json"))
        assert len(rows) == len(pilot) == 2
        for old, new in zip(pilot, rows, strict=True):
            spec = archive.read(f"converted/{old['key']}.json")
            assert old["spec_sha"] == new["spec_sha"] == hashlib.sha256(spec).hexdigest()


def warm_inputs(plans):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for portion in plans:
            for item in portion["sample"]:
                name = item["instance_id"] + ".json"
                source = "exact-a-pilot" if item["rank"] <= 100 else "atlas-sample"
                archive.write(ROOT.parent / source / "rows" / name, name)
    return buffer.getvalue()


async def execute(box, script, timeout):
    result = await box.process.exec(script, timeout=timeout)
    if result.exit_code:
        # No user code is executed. Only emit dependency names and guest stack locations.
        for line in result.result.splitlines()[-36:]:
            if line.strip().startswith(
                (
                    "ERROR:",
                    "ModuleNotFoundError:",
                    "ImportError:",
                    "File ",
                    "AssertionError",
                    "ValueError:",
                    "KeyError:",
                    "RuntimeError:",
                )
            ):
                print(re.sub(r"https?://\S+|[A-Za-z0-9_=-]{48,}", "<omitted>", line)[:200])
        raise RuntimeError(f"Guest failed with exit {result.exit_code}")


async def receive(box, block, expected, bundle):
    path = PACKAGES / f"{block}.zip"
    if path.exists() or retained(block).exists():
        raise ValueError("Block already staged")
    if expected["size"] > 128 * 1024**2 or shutil.disk_usage(ROOT).free < RESERVE_BYTES + 1024**3:
        raise RuntimeError("Package size or free space limit")
    partial = path.with_suffix(".part")
    await box.fs.download_file(f"/tmp/prepare/{path.name}", str(partial), 180)
    assert partial.stat().st_size == expected["size"] and digest(partial) == expected["sha"]
    with zipfile.ZipFile(partial) as archive:
        assert json.loads(archive.read("manifest.json")) == read(ROOT / "plans" / f"{block}.json")
        assert len(json.loads(archive.read("converted.json"))) == expected["converted"]
    if block == 1:
        check_pair(partial)
    partial.replace(path)
    save(retained(block), dict(expected, bundle=bundle))
    print("Saved block", block, expected["converted"], "converted,", expected["size"], "bytes", flush=True)


async def prepare(parts, index, bundle, downloads):
    if (ROOT / "pause").exists() or time.time() + RESERVATION > DEADLINE:
        raise RuntimeError("Stopped before staging")
    receipt = STAGE / f"prep-{index:04d}.json"
    job = dict(start=time.time(), seconds=RESERVATION, deleted=False, parts=parts, bundle=bundle)
    assert not receipt.exists()
    save(receipt, job)
    async with native.connection().client_factory()() as client:
        box = await client.create(
            CreateSandboxFromImageParams(
                name=f"{STAGE_LABEL}-{index:04d}",
                labels={"marin-task": STAGE_LABEL},
                image="python:3.12-slim",
                resources=Resources(cpu=1, memory=4, disk=10),
                ephemeral=True,
                ttl_minutes=70,
            ),
            timeout=120,
        )
        try:
            job["sandbox"] = box.id
            save(receipt, job)
            print("Preparing blocks", parts, flush=True)
            plans = [read(ROOT / "plans" / f"{n}.json") for n in parts]
            await box.fs.upload_file(BUNDLE.read_bytes(), "/tmp/prep.tar.gz")
            await execute(box, SETUP, 330)
            await box.fs.upload_file(json.dumps(plans).encode(), "/tmp/prepare/assignment.json")
            if parts[0] == 1:
                await box.fs.upload_file(warm_inputs(plans), "/tmp/early.zip")
                await execute(box, "cd /tmp/prepare && python -m zipfile -e /tmp/early.zip source/rows", 60)
            await execute(box, BUILD, 3200)
            result = json.loads(await box.fs.download_file("/tmp/prepare/index.json"))
            assert set(result) == set(map(str, parts))
            for n in parts:
                async with downloads:
                    await receive(box, n, result[str(n)], bundle)
            job["complete"] = True
        finally:
            await client.delete(box, timeout=110, wait=True)
            if not await native.absent(box.id):
                raise RuntimeError("Unconfirmed staging cleanup")
            job.update(deleted=True, seconds=round(time.time() - job["start"] + 5, 3))
            save(receipt, job)
            print("Deleted staging guest", index, "seconds with margin", job["seconds"], flush=True)


async def run(mode):
    limits(ROOT, initialize=True)
    STAGE.mkdir(exist_ok=True)
    PACKAGES.mkdir(exist_ok=True)
    if await native.live(STAGE_LABEL):
        raise RuntimeError("Staging guests still visible")
    history = [read(p) for p in STAGE.glob("prep-*.json")]
    assert all(r["deleted"] for r in history)
    bundle = digest(BUNDLE)
    if mode == "verify":
        assert not retained(1).exists()
        pieces = [[1, FIRST]]
    else:
        check_pair(PACKAGES / "1.zip")
        assert read(retained(1))["bundle"] == bundle
        todo = [n for n in blocks() if not retained(n).exists()]
        if not todo:
            print("All blocks ready")
            return
        # Adjacent slices. Earliest block comes back promptly, then work down the original queue.
        width = (len(todo) + PARALLEL - 1) // PARALLEL
        pieces = [todo[i : i + width] for i in range(0, len(todo), width)]
    if sum(r["seconds"] for r in history) + len(pieces) * RESERVATION > PREP_BUDGET:
        raise RuntimeError("Staging allowance exhausted")
    if await native.capacity() < len(pieces):
        raise RuntimeError("Insufficient Data slots")
    downloads = asyncio.Lock()
    results = await asyncio.gather(
        *(prepare(group, len(history) + i, bundle, downloads) for i, group in enumerate(pieces, 1)),
        return_exceptions=True,
    )
    for delay in (0, 5, 20, 45):
        await asyncio.sleep(delay)
        if not await native.live(STAGE_LABEL):
            break
    else:
        raise RuntimeError("Staging label still visible after deletion checks")
    failures = [type(r).__name__ for r in results if isinstance(r, BaseException)]
    if failures:
        raise RuntimeError(f"Staging failures {failures}")
    print("Staging inventory empty", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("verify", "bulk"))
    args = cli.parse_args()
    with (ROOT / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.action))
