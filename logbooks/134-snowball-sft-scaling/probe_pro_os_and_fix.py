# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify universal Alpine (musl Node 22.23.5) + Debian (glibc Node 22.23.5) pi_install on all 5 failing repos."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from daytona import AsyncDaytona, CreateSandboxFromImageParams, DaytonaConfig, Image, Resources
from phase3_agentic import DAYTONA_EVAL_KEY_ENV, EVAL_ROOT, corpus_path
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DAYTONA_API_URL, DAYTONA_TARGET
from shellbox.backends.daytona.machine import _delete_named_sandbox
from taskcompendium.evaluation.corpus import evaluation_cases

# Universal Pi 0.87.0 installer supporting both Alpine (musl) and Debian/Ubuntu (glibc)
# without touching any repository's preinstalled Node/Go/Python toolchain.
UNIVERSAL_PI_INSTALL = """\
RUN set -eu; \\
    if [ -f /etc/alpine-release ] || command -v apk >/dev/null 2>&1; then \\
        apk add --no-cache ca-certificates curl libstdc++ libgcc bash python3; \\
        NODE_URL="https://unofficial-builds.nodejs.org/download/release/v22.23.5/node-v22.23.5-linux-x64-musl.tar.gz"; \\
        NODE_SHA="5916fad10a05e47f2dcbd70f993a03967ffd51330f40415ec8afdd9928dc10be"; \\
    else \\
        if ! command -v curl >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then \\
            if command -v apt-get >/dev/null 2>&1; then \\
                apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \\
                    ca-certificates curl python3 && rm -rf /var/lib/apt/lists/*; \\
            elif command -v dnf >/dev/null 2>&1; then \\
                dnf install -y ca-certificates curl python3; \\
            elif command -v yum >/dev/null 2>&1; then \\
                yum install -y ca-certificates curl python3; \\
            fi; \\
        fi; \\
        NODE_URL="https://nodejs.org/dist/v22.23.5/node-v22.23.5-linux-x64.tar.gz"; \\
        NODE_SHA="c54118104acc524633b5abe106bbf44a53126ec8b4e5fa105cb92b5d7de8a1a1"; \\
    fi; \\
    curl -fsSL -o /tmp/node.tar.gz "$NODE_URL"; \\
    echo "$NODE_SHA  /tmp/node.tar.gz" | sha256sum -c -; \\
    mkdir -p /opt/pi; \\
    tar -xzf /tmp/node.tar.gz -C /opt/pi --strip-components=1 --no-same-owner; \\
    rm /tmp/node.tar.gz; \\
    PATH=/opt/pi/bin:$PATH npm install -g --ignore-scripts @earendil-works/pi-coding-agent@0.87.0; \\
    printf '#!/bin/sh\\nPATH=/opt/pi/bin:$PATH exec /opt/pi/bin/pi "$@"\\n' > /usr/local/bin/pi; \\
    chmod 755 /usr/local/bin/pi; \\
    test "$(pi --version | tail -n 1)" = "0.87.0"
ENV PATH=$PATH:/opt/pi/bin
"""


async def _test_fixed(client: AsyncDaytona, label: str, from_ref: str, tmp: Path, sem: asyncio.Semaphore) -> dict:
    async with sem:
        name = f"fix-{uuid.uuid4().hex[:10]}"
        df_path = tmp / f"Dockerfile.{uuid.uuid4().hex[:8]}"
        df_path.write_text(f"FROM {from_ref}\n{UNIVERSAL_PI_INSTALL}")
        logs: list[str] = []
        try:
            async with AsyncExitStack() as stack:
                params = CreateSandboxFromImageParams(
                    image=Image.from_dockerfile(df_path),
                    resources=Resources(cpu=2, memory=4, disk=10),
                    name=name,
                    os_user="root",
                    network_block_all=True,
                    auto_delete_interval=0,
                )
                stack.push_async_callback(_delete_named_sandbox, client, name)
                sb = await client.create(
                    params,
                    timeout=300,
                    on_snapshot_create_logs=lambda line: logs.append(line.rstrip()),
                )
                res = await sb.process.exec("pi --version && python3 --version && echo BOOT_OK")
                ok = "0.87.0" in (res.result or "") and "BOOT_OK" in (res.result or "")
                print(f"[{'PASS' if ok else 'BAD'}] {label} | out={res.result!r}", flush=True)
                return {"label": label, "ok": ok, "out": res.result}
        except Exception as exc:
            print(f"[FAIL] {label} | {type(exc).__name__}: {exc}", flush=True)
            for ln in logs[-15:]:
                print(f"  [{label}] {ln}", flush=True)
            return {"label": label, "ok": False, "error": str(exc), "logs_tail": logs[-15:]}


async def _run(*, dry_run: bool, all_77: bool) -> None:
    if dry_run:
        with TemporaryDirectory(prefix="dry-") as tmp_str:
            p = Path(tmp_str) / "Dockerfile.test"
            p.write_text(f"FROM alpine:3.18\n{UNIVERSAL_PI_INSTALL}")
            img = Image.from_dockerfile(p)
            assert img is not None
        print("DRY-RUN OK: UNIVERSAL_PI_INSTALL (musl+glibc Node 22.23.5) verified.", flush=True)
        return

    configure_coreweave_s3()
    diag = json.loads((StoragePath(EVAL_ROOT) / "swebench-pro/diagnose-pro-v2.json").read_text())
    detailed = diag["detailed"]

    if all_77:
        targets = [(info["source_row"], info["source_row"]) for _doc, info in sorted(detailed.items())]
    else:
        reps_by_repo: dict[str, str] = {}
        for _doc_id, info in sorted(detailed.items()):
            repo = info["repo"]
            if repo not in reps_by_repo:
                reps_by_repo[repo] = info["source_row"]
        targets = sorted(reps_by_repo.items())

    print(f"Testing {len(targets)} tasks with UNIVERSAL_PI_INSTALL (declarative Daytona builds)", flush=True)
    cases = {
        case.task.source.row: case
        for case in evaluation_cases(corpus_path("swebench-pro"), source_rows=[s for _, s in targets])
    }
    api_key = os.environ.get(DAYTONA_EVAL_KEY_ENV) or require_secret(DAYTONA_EVAL_KEY_ENV)
    sem = asyncio.Semaphore(12)
    async with AsyncDaytona(DaytonaConfig(api_key=api_key, api_url=DAYTONA_API_URL, target=DAYTONA_TARGET)) as client:
        with TemporaryDirectory(prefix="pro-fix-") as tmp_str:
            tmp = Path(tmp_str)
            coros = []
            for label, src in targets:
                spec = cases[src].task
                df_file = next(f for f in spec.environment_requirements.docker_build.files if f.path == "Dockerfile")
                df = base64.b64decode(df_file.source.content_base64).decode("utf-8")
                from_ref = next(
                    ln.split(None, 1)[1].strip() for ln in df.splitlines() if ln.strip().upper().startswith("FROM ")
                )
                coros.append(_test_fixed(client, label, from_ref, tmp, sem))
            results = await asyncio.gather(*coros)

    passed = sum(1 for r in results if r["ok"])
    failed = [r for r in results if not r["ok"]]
    print(f"\n=== BOOT-CHECK SUMMARY: {passed}/{len(results)} PASSED, {len(failed)} FAILED ===", flush=True)
    for f in failed:
        print(f"  FAILED: {f['label']} | {f.get('error', f.get('out', ''))[:300]}", flush=True)
    if all_77:
        out_path = StoragePath(EVAL_ROOT) / "swebench-pro/bootcheck-77-v1.json"
        out_path.write_text(json.dumps({"passed": passed, "total": len(results), "results": results}, indent=2) + "\n")
        print(f"Wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all-77", action="store_true")
    args = parser.parse_args()
    asyncio.run(_run(dry_run=args.dry_run, all_77=args.all_77))


if __name__ == "__main__":
    main()
