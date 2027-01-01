# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the P1 driver boundary for shared workpiece and sandbox permits."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import p0_driver
import pytest
from iris.cluster.types import JobName
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver_pool import WorkpiecePool
from taskforge.resources.machine_pool import MachinePoolStatistics


@pytest.mark.asyncio
async def test_shared_phase_keeps_cohort_inputs_and_validation_policy(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    output = root / "phase"
    work = tmp_path / "driver"
    work.mkdir()
    groups = {
        ("longbench-v2", "deepseek", None): ["seed/longbench-v2/1.proposal.json"],
        ("multichallenge", "mistral", None): ["seed/multichallenge/2.proposal.json"],
    }
    pools = []
    examined = {}

    @asynccontextmanager
    async def phase_pool(policy, slots, capacity, *, report_statistics):
        assert (slots, capacity) == (2, 12)
        async with WorkpiecePool(slots).running() as workpieces:
            yield SimpleNamespace(workpieces=workpieces)
        report_statistics(MachinePoolStatistics(3, 1, 0, 3))

    async def run_pool(args, *, shared, source):
        pools.append(shared)
        paths = [row["proposal"] for row in json.loads(StoragePath(args.inputs).read_text())["sample"]]
        policy = json.loads(StoragePath(args.policy).read_text())
        assert policy["band.use"] == "measurement"
        assert policy["quality.enforce"] is True
        assert policy["judge.hosted_base_url"] == p0_driver.PACKET_JUDGE_URL
        assert args.resume_held

        async def execute(path):
            examined[path] = policy["quality.profile"]

        await shared.workpieces.run(iter(paths), execute)

    async def sample_sandboxes(output, stop, resume, cohort_name):
        await stop.wait()

    monkeypatch.setattr(p0_driver, "require_secret", lambda name: "test-binding")
    monkeypatch.setattr(p0_driver, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(p0_driver, "sample_sandboxes", sample_sandboxes)
    monkeypatch.setattr(p0_driver, "shared_driver_pool", phase_pool)
    monkeypatch.setattr(p0_driver, "run_pool", run_pool)
    monkeypatch.setattr(
        p0_driver,
        "get_job_info",
        lambda: SimpleNamespace(job_id=JobName.from_wire("/pilot/phase"), attempt_id=0),
    )
    # Production sets the same numbered indices before resuming either phase.
    for index, ((family, role, _), proposals) in enumerate(groups.items(), 1):
        name = f"v11-fresh-{family}-{role}-{index:02d}"
        (root / "p1/driver-inputs/chat" / name / "sample.json").write_text(
            json.dumps({"sample": [{"rank": rank, "proposal": path}
                                   for rank, path in enumerate(proposals, 1)]})
        )

    await p0_driver.drive(
        root, output, groups, work, "chat", False, True, None, False,
        stage="p1", wave="v11-fresh", chat_concurrency=4, quality_checks=True,
        preserve_driver_index=True, packet_judge=True, together_teachers=True, shared_phase_slots=2,
    )

    assert pools[0] is pools[1]
    assert examined == {
        "seed/longbench-v2/1.proposal.json": "longbench",
        "seed/multichallenge/2.proposal.json": "multichallenge",
    }
    receipt = json.loads((output / "shared-pools/phase-0.json").read_text())
    assert (receipt["workpiece_capacity"], receipt["machine_capacity"], receipt["created"]) == (2, 12, 3)
