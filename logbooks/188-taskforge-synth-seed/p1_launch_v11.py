# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Start both documented P1 phases against the final V11 launch pin."""

import argparse
import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from p1_decon import read, write
from p1_difficulty_readmission import run as readmit_difficulty
from p1_driver import AGENTIC, CHAT, COUNT
from p1_final_packet import FINAL_RUNTIME
from p1_grader_probes import PACKET_JUDGE_MODEL, PACKET_JUDGE_URL, packet_judge_pin
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath

PHASES = {"agentic": AGENTIC, "chat": CHAT}


async def launch(
    root: StoragePath,
    output: StoragePath,
    routes: tuple[str, str] | None,
    *,
    resume: bool,
    infra_runtime: str | None,
    workspace_validity_recovery: bool = False,
    resume_phase: str | None = None,
    share_phase_permits: bool = False,
) -> None:
    """Run the standard fresh P1 driver for agentic and chat cohorts."""
    if resume_phase is not None and not workspace_validity_recovery:
        raise ValueError("Single-phase launch requires workspace validity recovery")
    if share_phase_permits and (not resume or routes is not None):
        raise ValueError("Shared phase permits require a Together checkpoint resume")
    phases = (resume_phase,) if resume_phase is not None else tuple(PHASES)
    suffix = f"-{resume_phase}" if resume_phase is not None else ""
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
        "teacher_routes": list(routes) if routes is not None else [],
        "slots": {phase: len(families) * COUNT for phase, families in PHASES.items()},
        "receipt_reuse": 0,
    }
    phase_caps = {"agentic": 12, "chat": 24}
    if share_phase_permits:
        receipt["shared_phase_slots"] = {phase: phase_caps[phase] for phase in phases}
    original = output / "launch.json"
    if resume:
        previous = read(original)
        for field in ("packet_sha256", "runtime", "judge", "slots"):
            if previous[field] != receipt[field]:
                raise ValueError(f"Cannot resume P1 with a changed {field}")
        receipt.pop("receipt_reuse")
        recovery = output / "provider-recovery.json"
        if routes is None:
            receipt["teacher_provider"] = {"base_url": PACKET_JUDGE_URL, "model": PACKET_JUDGE_MODEL}
            receipt["agentic_harness"] = "tools"
            if recovery.exists():
                previous = read(recovery)
            recovery = output / "together-recovery.json"
        if infra_runtime is not None:
            receipt["runtime_in_use"] = infra_runtime
            receipt["difficulty_use"] = "measurement"
            receipt["band_hardening"] = False
            receipt["shellbox_submit"] = "Inactive parent jobs and attempts are classified as cancellation"
            recovery = output / "together-measurement-recovery.json"
            if workspace_validity_recovery:
                receipt["workspace_authoring"] = "Build and check staged inputs and the private oracle together"
                receipt["resumed_phases"] = phases
                if "agentic" in phases:
                    receipt["agentic_adversary_execution"] = "rollout"
                recovery = output / f"together-workspace-validity-recovery{suffix}.json"
        write(recovery, {**receipt, "checkpoint_resume": True, "previous_teacher_routes": previous["teacher_routes"]})
        print("P1_RECOVERY_START", FINAL_PACKET_SHA, FINAL_RUNTIME, receipt["slots"], flush=True)
    else:
        if original.exists():
            raise ValueError("Use a fresh output prefix for a fresh P1 run")
        write(original, receipt)
        print("P1_FRESH_START", FINAL_PACKET_SHA, FINAL_RUNTIME, receipt["slots"], flush=True)
    if infra_runtime is not None and not workspace_validity_recovery:
        await readmit_difficulty(root / "p1", apply=True, legacy=False)
    launcher = Path(__file__).with_name("p1_driver.py")
    jobs = {}
    for phase in phases:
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
            *(("--shared-teacher-routes", *routes) if routes is not None else ("--together-teachers",)),
            *(("--resume-held",) if resume else ()),
            *(("--shared-phase-slots", str(phase_caps[phase])) if share_phase_permits else ()),
        )
    codes = await asyncio.gather(*(job.wait() for job in jobs.values()))
    outcomes = dict(zip(jobs, codes, strict=True))
    write(output / f"launcher-outcomes{suffix}.json", outcomes)
    if any(codes):
        raise RuntimeError(f"P1 launcher processes exited with {outcomes}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("deepseek_route", nargs="?")
    parser.add_argument("mistral_route", nargs="?")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workspace-validity-recovery", action="store_true")
    parser.add_argument("--phase", choices=tuple(PHASES), help="Resume a single pilot phase in a separate Iris root")
    parser.add_argument("--together", action="store_true")
    parser.add_argument("--share-phase-permits", action="store_true")
    parser.add_argument("--infra-runtime", help="Exact runtime commit with the Shellbox lifecycle fix")
    args = parser.parse_args()
    if args.infra_runtime and not (args.resume and args.together):
        parser.error("The infrastructure fix records a Together checkpoint resumption")
    if args.workspace_validity_recovery and not args.infra_runtime:
        parser.error("Workspace validity recovery needs the tested runtime commit")
    if args.phase and not args.workspace_validity_recovery:
        parser.error("Single-phase launch requires workspace validity recovery")
    if args.together:
        if args.deepseek_route or args.mistral_route:
            parser.error("Together mode does not use relay aliases")
        routes = None
    else:
        if not args.deepseek_route or not args.mistral_route:
            parser.error("Specify both teacher aliases or select Together")
        routes = (args.deepseek_route, args.mistral_route)
    asyncio.run(
        launch(
            args.root,
            args.output,
            routes,
            resume=args.resume,
            infra_runtime=args.infra_runtime,
            workspace_validity_recovery=args.workspace_validity_recovery,
            resume_phase=args.phase,
            share_phase_permits=args.share_phase_permits,
        )
    )


if __name__ == "__main__":
    main()
