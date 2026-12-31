# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from hashlib import sha256

import pytest
from rigging.filesystem.storage_path import StoragePath

import p1_launch_v11 as launcher
from p1_decon import read, write


@pytest.mark.asyncio
async def test_phase_recovery_keeps_disjoint_checkpoints_and_receipts(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    output = root / "p1/fresh-v11"
    audit = root / "p1/human-audit"
    packet = b"reviewed fixture"
    digest = sha256(packet).hexdigest()
    monkeypatch.setattr(launcher, "FINAL_PACKET_SHA", digest)
    judge = {"model": "fixture"}
    monkeypatch.setattr(launcher, "packet_judge_pin", lambda: judge)
    (audit / "review-bundle-v11.json").write_bytes(packet)
    write(
        audit / "review-bundle-v11-receipt.json",
        {"sha256": digest, "runtime": launcher.FINAL_RUNTIME, "families": launcher.AGENTIC + launcher.CHAT},
    )
    original = {
        "packet_sha256": digest,
        "runtime": launcher.FINAL_RUNTIME,
        "judge": judge,
        "teacher_routes": [],
        "slots": {"agentic": 100, "chat": 850},
    }
    write(output / "launch.json", original)
    launched = {}

    class Driver:
        async def wait(self):
            return 0

    async def start(*command):
        phase = command[command.index("--phase") + 1]
        assert phase not in launched
        assert "--resume-held" in command and "--together-teachers" in command
        launched[phase] = command[command.index("--output") + 1]
        return Driver()

    monkeypatch.setattr(launcher.asyncio, "create_subprocess_exec", start)
    await asyncio.gather(
        *(
            launcher.launch(
                root,
                output,
                None,
                resume=True,
                infra_runtime="tested-runtime",
                workspace_validity_recovery=True,
                resume_phase=phase,
            )
            for phase in ("agentic", "chat")
        )
    )
    assert launched == {phase: str(output / phase) for phase in ("agentic", "chat")}
    assert read(output / "launch.json") == original
    for phase in launched:
        receipt = read(output / f"together-workspace-validity-recovery-{phase}.json")
        assert receipt["resumed_phases"] == [phase]
        assert receipt["difficulty_use"] == "measurement"
        assert read(output / f"launcher-outcomes-{phase}.json") == {phase: 0}
    agentic_receipt = read(output / "together-workspace-validity-recovery-agentic.json")
    assert agentic_receipt["agentic_adversary_execution"] == "rollout"
