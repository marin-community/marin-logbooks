# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Start both documented P1 phases against the final V11 launch pin."""

import argparse
import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from p1_decon import read, write
from p1_driver import AGENTIC, CHAT, COUNT
from p1_final_packet import FINAL_RUNTIME
from p1_grader_probes import packet_judge_pin
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath

PHASES = {"agentic": AGENTIC, "chat": CHAT}


async def launch(root: StoragePath, output: StoragePath, routes: tuple[str, str]) -> None:
    """Run the standard fresh P1 driver for agentic and chat cohorts."""
    audit = root / "p1/human-audit"
    packet = audit / "review-bundle-v11.json"
    seal = read(audit / "review-bundle-v11-receipt.json")
    if (
        sha256(packet.read_bytes()).hexdigest() != FINAL_PACKET_SHA
        or seal["sha256"] != FINAL_PACKET_SHA
        or seal["runtime"] != FINAL_RUNTIME
        or set(seal["families"]) != set(AGENTIC + CHAT)
    ):
        raise ValueError("The final packet, runtime or P1 family roster differs from the launch pin")

    receipt = {
        "packet_sha256": FINAL_PACKET_SHA,
        "runtime": FINAL_RUNTIME,
        "judge": packet_judge_pin(),
        "teacher_routes": list(routes),
        "slots": {phase: len(families) * COUNT for phase, families in PHASES.items()},
        "receipt_reuse": 0,
    }
    if (output / "launch.json").exists():
        raise ValueError("Use a fresh output prefix for a fresh P1 run")
    write(output / "launch.json", receipt)
    print("P1_FRESH_START", FINAL_PACKET_SHA, FINAL_RUNTIME, receipt["slots"], flush=True)
    launcher = Path(__file__).with_name("p1_driver.py")
    jobs = {}
    for phase in PHASES:
        jobs[phase] = await asyncio.create_subprocess_exec(
            sys.executable,
            str(launcher),
            "--root",
            str(root),
            "--output",
            str(output / phase),
            "--phase",
            phase,
            "--wave",
            "v11-fresh",
            "--chat-concurrency",
            "4",
            "--packet-judge",
            "--shared-teacher-routes",
            *routes,
        )
    codes = await asyncio.gather(*(job.wait() for job in jobs.values()))
    outcomes = dict(zip(jobs, codes, strict=True))
    write(output / "launcher-outcomes.json", outcomes)
    if any(codes):
        raise RuntimeError(f"P1 launcher processes exited with {outcomes}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("deepseek_route")
    parser.add_argument("mistral_route")
    args = parser.parse_args()
    asyncio.run(launch(args.root, args.output, (args.deepseek_route, args.mistral_route)))


if __name__ == "__main__":
    main()
