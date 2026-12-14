# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export one completed pooled Phase 3 dose using Marin's canonical CPU exporter."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import draccus
from fray.current_client import current_client
from fray.types import Entrypoint, JobRequest, ResourceConfig, create_environment
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.ops.export_cpu import CpuExportConfig, export
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

EXPERIMENT = "s3://marin-rno2a/marin/experiments/sftscale134"
BASE_GENERATION = f"{EXPERIMENT}/inputs-v1/base/generation_config.json"
CHECKPOINT_STEPS = {"31623": 159, "max": 459}
EOS_IDS = [128001, 128009]
EXPORTER_REVISION = "966b1baaf33c1ecd8c19e0949b9f318162c669d4"


def read_json(path: str) -> dict[str, Any]:
    return json.loads(StoragePath(path).read_text())


def export_dose(dose: str) -> None:
    """Export the verified permanent training endpoint and record its identity."""
    configure_coreweave_s3()
    step = CHECKPOINT_STEPS[dose]
    run = f"{EXPERIMENT}/phase3-v1/runs/pooled/n{dose}"
    checkpoint = f"{run}/checkpoints/step-{step}"
    selected = read_json(f"{run}/selected.json")
    metadata = read_json(f"{checkpoint}/metadata.json")
    checksum = digest(metadata)
    if (
        selected["checkpoint"] != checkpoint
        or selected["digest"] != checksum
        or metadata["step"] != step
        or metadata.get("is_temporary") is not False
    ):
        raise ValueError(f"Unverified permanent checkpoint: {checkpoint}")
    generation = read_json(BASE_GENERATION)
    if generation.get("eos_token_id") != EOS_IDS:
        raise ValueError(f"Unexpected October base EOS in {BASE_GENERATION}")
    model = read_json(f"{run}/consumed.json")["config"]["model"]
    export_root = f"{EXPERIMENT}/phase3-v1/exports/pooled/n{dose}"
    destination = f"{export_root}/hf"
    config = draccus.decode(
        CpuExportConfig,
        {
            "checkpoint": checkpoint,
            "metadata_digest": checksum,
            "model": model,
            "destination": destination,
            "source_revision": EXPORTER_REVISION,
            "generation_config": generation,
        },
    )
    export(config, accept_completed=True)
    served = read_json(f"{destination}/generation_config.json")
    if served != generation:
        raise ValueError(f"Export generation config differs from the pinned October base: {destination}")
    manifest = read_json(f"{destination}/export-manifest.json")
    if manifest["request"]["config"]["source_revision"] != EXPORTER_REVISION:
        raise ValueError(f"Export manifest does not pin the expected exporter revision: {destination}")
    receipt = {
        "checkpoint": checkpoint,
        "checkpoint_metadata_digest": checksum,
        "export": destination,
        "export_id": manifest["export_id"],
        "exporter_revision": EXPORTER_REVISION,
        "eos_token_id": served["eos_token_id"],
    }
    payload = json.dumps(receipt, indent=2) + "\n"
    (StoragePath(export_root) / "receipt-v2.json").write_text(payload)
    print(json.dumps(receipt), flush=True)


def dispatch(dose: str) -> None:
    """Reserve the CPU worker after the corresponding training root has succeeded."""
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    training = JobName.from_wire(f"/{context.job_id.user}/sftscale134-phase3-train-pooled-n{dose}-v4")
    print(f"Waiting for {training}", flush=True)
    context.client.job(training).wait(timeout=math.inf, raise_on_failure=True)
    entry = str(Path(__file__).resolve().relative_to(Path.cwd().resolve()))
    request = JobRequest(
        name="export-cpu",
        entrypoint=Entrypoint.from_binary("python", [entry, dose, "--worker"]),
        resources=ResourceConfig(cpu=32, ram="512GB", disk="32GB"),
        environment=create_environment(
            extras=["cpu"], env_vars={"JAX_PLATFORMS": "cpu", "TMPDIR": "/cache", "PYTHONPATH": "."}
        ),
        max_task_failures=0,
    )
    current_client().submit(request).wait(raise_on_failure=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dose", choices=CHECKPOINT_STEPS)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        export_dose(args.dose)
    else:
        dispatch(args.dose)
