#!/usr/bin/env python3
"""Prove the Shellbox LOCAL image-guest path works inside an Iris CPU job.

Installs bubblewrap, umoci and skopeo, prepares one digest-pinned image, starts a local machine
and runs commands in it. Everything else in this analysis depends on this working.
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from pathlib import Path

from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.image import PreparedImage, RegistryImage, prepare_image
from shellbox.machine import Command, MachineSpec, NetworkPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("local_probe")

CACHE = Path("/tmp/shellbox-images")
IMAGE = "python:3.12-slim"


def sh(cmd: str, timeout: int = 900) -> tuple[int, str]:
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return res.returncode, (res.stdout + res.stderr)[-2000:]


def install() -> tuple[bool, str]:
    code, out = sh(
        "apt-get update -qq && apt-get install -y -qq bubblewrap umoci skopeo ca-certificates", 1800
    )
    checks = {}
    for tool in ("bwrap", "umoci", "skopeo"):
        c, o = sh(f"command -v {tool}")
        checks[tool] = (c == 0, o.strip())
    log.info("install exit=%s tools=%s", code, checks)
    return all(ok for ok, _ in checks.values()), json.dumps(checks)


def pinned_image() -> str:
    """Resolve the tag to a digest, because the local factory only accepts digest-pinned images."""
    digest = ""
    for _ in range(3):
        code, out = sh(
            f"skopeo inspect --format '{{{{.Digest}}}}' --override-os linux --override-arch amd64 "
            f"docker://docker.io/library/{IMAGE}"
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("sha256:")]
        if lines:
            digest = lines[-1]
            break
    if not digest:
        raise RuntimeError(f"could not resolve a digest: {out[-400:]}")
    ref = f"docker.io/library/{IMAGE}@{digest}"
    log.info("resolved %s -> %s", IMAGE, ref)
    return ref


async def main() -> None:
    ok, tools = install()
    if not ok:
        print(json.dumps({"local_ok": False, "reason": "host tools missing", "tools": tools}))
        return
    ref = pinned_image()
    image = prepare_image(RegistryImage(ref), CACHE)
    log.info("prepared image at %s", image.layout)
    factory = LocalMachineFactory(image_cache=CACHE)
    results = {}
    for policy in (NetworkPolicy.DENY, NetworkPolicy.ALLOW):
        try:
            machine = await factory.create(MachineSpec(source=image, network=policy))
        except Exception as exc:  # noqa: BLE001 - recorded per policy
            results[str(policy)] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
            continue
        try:
            probe = await machine.run(
                Command(("/bin/sh", "-c", "id; python3 -c 'print(6*7)'; ls /proc/self/ >/dev/null && echo proc-ok; df -h / | tail -1"))
            )
            results[str(policy)] = {
                "exit": probe.exit_code,
                "out": probe.stdout.decode(errors="replace")[:600],
                "err": probe.stderr.decode(errors="replace")[-300:],
            }
        finally:
            await machine.close()
    print(json.dumps({"local_ok": any("exit" in v and v.get("exit") == 0 for v in results.values()), "runs": results}, indent=2))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
