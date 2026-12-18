# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read selected rows from public Parquet in one disposable Data sandbox."""

import asyncio
import fcntl
import hashlib
import json
import time
import zipfile

from common import CODE, LABEL, MISSING, ROOT, manifest, read, save, stage_limits
from daytona import CreateSandboxFromImageParams, DaytonaNotFoundError, Resources
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import Account, DaytonaConnection
from shellbox.backends.daytona.usage import SandboxProfile, account_usage, usage_report
from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS


async def stage():
    lock = (ROOT / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = manifest()
    plan["sample"] = [
        x
        for x in plan["sample"]
        if x["log_parser"] not in MISSING and not (ROOT / "rows" / (x["instance_id"] + ".json")).exists()
    ]
    if not plan["sample"]:
        return
    earlier = list(ROOT.glob("stage-*.json"))
    bounds = stage_limits()
    if (
        len(earlier) >= 3
        or (ROOT / "attempts").exists()
        or time.time() + 1800 > bounds["deadline"]
        or any(not read(x).get("deleted") for x in earlier)
    ):
        raise RuntimeError("Inspect previous receipts or deadline")
    conn = DaytonaConnection(require_secret("DAYTONA_DATA_API_KEY"))
    region = usage_report(await account_usage(conn, ACCOUNT_LIMITS[Account.DATA]), SandboxProfile(1, 4, 10))["regions"][
        "us"
    ]
    print("Data inventory allows", region["max_concurrency"]["limit"], "additional workers")
    if region["max_concurrency"]["limit"] < 1:
        raise RuntimeError("insufficient capacity")
    async with conn.client_factory()() as client:
        index = len(earlier) + 1
        receipt = ROOT / f"stage-{index}.json"
        name = LABEL + "-staging-" + str(index)
        start = time.time()
        state = dict(name=name, start=start, seconds=1800, deleted=False, requested=len(plan["sample"]))
        save(receipt, state)
        box = await client.create(
            CreateSandboxFromImageParams(
                name=name,
                labels={"marin-task": LABEL},
                image="python:3.12-slim",
                resources=Resources(cpu=1, memory=4, disk=10),
                ephemeral=True,
                ttl_minutes=25,
            ),
            timeout=120,
        )
        state["sandbox"] = box.id
        try:
            save(receipt, state)
            for fname in ["fetch_exact_a.py", "inventory.py"]:
                await box.fs.upload_file((CODE.parent / fname).read_bytes(), "/tmp/" + fname)
            result = await box.process.exec(
                "mkdir /tmp/draw && python -m pip -q install pyarrow==19.0.1 huggingface-hub==0.36.0", timeout=155
            )
            if result.exit_code:
                raise RuntimeError("reader setup failed")
            await box.fs.upload_file(json.dumps(plan).encode(), "/tmp/draw/manifest.json")
            script = """cd /tmp && python -c '
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from fetch_exact_a import fetch
fetch(Path("/tmp/draw"))
with ZipFile("/tmp/rows.zip", "w", ZIP_DEFLATED) as archive:
    for path in Path("/tmp/draw/rows").glob("*.json"):
        archive.write(path, path.name)
'"""
            result = await box.process.exec(script, timeout=930)
            if result.exit_code:
                raise RuntimeError("reader failed: " + result.result.splitlines()[-1].split(":")[0][:70])
            path = ROOT / "remaining.zip"
            await box.fs.download_file("/tmp/rows.zip", str(path), 155)
            sizes = {}
            with zipfile.ZipFile(path) as archive:
                assert set(archive.namelist()) == {x["instance_id"] + ".json" for x in plan["sample"]}
                for item in plan["sample"]:
                    name = item["instance_id"] + ".json"
                    size = archive.getinfo(name).file_size
                    if size > 50_000_000:
                        sizes[name] = size
                        continue
                    out = ROOT / "rows" / name
                    assert out.parent == ROOT / "rows" and not out.exists()
                    data = archive.read(name)
                    if size < 2_000_000:
                        row = json.loads(data)
                        assert all(row[k] == item[k] for k in ("repo", "instance_id", "base_commit"))
                        assert all(row["install_config"][k] == item[k] for k in ("base_image_name", "log_parser"))
                        assert row["meta"]["llm_metadata"]["code"] == "A"
                    tmp = out.with_suffix(".part")
                    tmp.write_bytes(data)
                    assert hashlib.sha256(data).digest() == hashlib.sha256(tmp.read_bytes()).digest()
                    tmp.replace(out)
            state.update(oversize=sizes, saved=len(plan["sample"]) - len(sizes))
            if not sizes:
                path.unlink()
        finally:
            await client.delete(box, timeout=100, wait=True)
            try:
                await client.get(box.id)
            except DaytonaNotFoundError:
                state["deleted"] = True
            else:
                raise RuntimeError("unconfirmed cleanup")
            state["seconds"] = round(time.time() - start + 5, 3)
            save(receipt, state)
            print("staged", state.get("saved", 0), "cleanup confirmed, seconds incl. margin", state["seconds"])


if __name__ == "__main__":
    asyncio.run(stage())
