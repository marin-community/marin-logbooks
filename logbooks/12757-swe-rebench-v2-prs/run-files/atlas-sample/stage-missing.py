# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import time
import zipfile
from pathlib import Path

from daytona import CreateSandboxFromImageParams, DaytonaNotFoundError, Resources
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL, DaytonaConnection

p = Path("artifacts/issue-12757/atlas-sample")
src = Path("logbooks/12757-swe-rebench-v2-prs")


async def main():
    manifest = json.loads((p / "manifest.json").read_bytes())
    manifest["sample"] = [r for r in manifest["sample"] if not (p / "rows" / (r["instance_id"] + ".json")).exists()]
    if not manifest["sample"]:
        return
    rec = p / "staging-sandbox.json"
    if rec.exists():
        raise RuntimeError("Inspect previous staging receipt before allocating")
    started = time.time()
    async with DaytonaConnection(
        os.environ["DAYTONA_DATA_API_KEY"], DEFAULT_DAYTONA_API_URL, "us"
    ).client_factory()() as client:
        box = await client.create(
            CreateSandboxFromImageParams(
                name="p12757-atlas-row-reader-v2",
                image="python:3.12-slim",
                resources=Resources(cpu=1, memory=4, disk=10),
                ephemeral=True,
                ttl_minutes=25,
            ),
            timeout=120,
        )
        state = {"sandbox_id": box.id, "start": started, "ttl_minutes": 25, "rows": len(manifest["sample"])}
        rec.write_text(json.dumps(state))
        try:
            for name in ["fetch_exact_a.py", "inventory.py"]:
                await box.fs.upload_file((src / name).read_bytes(), "/tmp/" + name)
            result = await box.process.exec(
                "mkdir -p /tmp/draw && python -m pip -q install pyarrow==19.0.1 huggingface-hub==0.36.0", timeout=150
            )
            if result.exit_code:
                raise RuntimeError(result.result[-1000:])
            await box.fs.upload_file(json.dumps(manifest).encode(), "/tmp/draw/manifest.json")
            cmd = (
                "cd /tmp && python -c 'from pathlib import Path; from fetch_exact_a import fetch; "
                "fetch(Path(\"/tmp/draw\"))' && python -c 'from zipfile import ZipFile,ZIP_DEFLATED; "
                'from pathlib import Path; z=ZipFile("/tmp/rows.zip","w",ZIP_DEFLATED); '
                '[z.write(p,p.name) for p in Path("/tmp/draw/rows").glob("*.json")]; z.close()\''
            )
            result = await box.process.exec(cmd, timeout=1100)
            if result.exit_code:
                raise RuntimeError(result.result[-1600:])
            dest = p / "remaining-rows.zip"
            await box.fs.download_file("/tmp/rows.zip", str(dest), 180)
            with zipfile.ZipFile(dest) as archive:
                assert set(archive.namelist()) == {r["instance_id"] + ".json" for r in manifest["sample"]}
                for item in manifest["sample"]:
                    name = item["instance_id"] + ".json"
                    if archive.getinfo(name).file_size > 50_000_000:
                        raise ValueError("oversize row")
                    data = archive.read(name)
                    r = json.loads(data)
                    assert all(r[k] == item[k] for k in ("instance_id", "repo", "base_commit"))
                    assert r["meta"]["llm_metadata"]["code"] == "A"
                    target = p / "rows" / name
                    if target.exists():
                        assert json.loads(target.read_bytes()) == r
                    else:
                        target.with_suffix(".tmp").write_bytes(data)
                        target.with_suffix(".tmp").replace(target)
                state["saved"] = len(archive.namelist())
            dest.unlink()
        finally:
            await client.delete(box, timeout=90, wait=True)
            try:
                await client.get(box.id)
            except DaytonaNotFoundError:
                state["confirmed_absent"] = True
            else:
                raise RuntimeError("unconfirmed cleanup")
            state["elapsed_seconds"] = time.time() - started
            rec.write_text(json.dumps(state, indent=2))
            print(
                state.get("saved", 0),
                "rows saved;",
                round(state["elapsed_seconds"]),
                "seconds; teardown confirmed",
                flush=True,
            )


asyncio.run(main())
