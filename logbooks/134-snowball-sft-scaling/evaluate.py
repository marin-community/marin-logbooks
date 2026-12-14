# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Execute the shared eval graph inside a pre-registered Iris coordinator."""

import argparse
import json
import socket
import subprocess
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import yaml
from eos_probe import check_eos_metadata, stage_export, verify_eos
from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.driver_config import harbor_runtime_command
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.runner import EndpointRoute
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DAYTONA_API_URL

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

ROOT = Path(__file__).parent
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals"
EOS_RECORDS = f"{RECORDS}-eos-v1"
EOS_TB_TASKS = ("largest-eigenval", "regex-chess")


def eos_tb_policy(directory: Path) -> Path:
    tb = yaml.safe_load((ROOT / "harbor/tb2.yaml").read_text())
    tb["datasets"][0]["task_names"] = list(EOS_TB_TASKS)
    selection = directory / "tb2-eos.yaml"
    selection.write_text(yaml.safe_dump(tb, sort_keys=False))
    return selection


def phase1_spec(traces: int, *, repaired_tb: Path | None = None) -> LaunchSpec:
    repaired = repaired_tb is not None
    model = load_model_config(ROOT / f"model-n{traces}.yaml")
    return LaunchSpec(
        model=stage_export(model) if repaired else model,
        evals=tuple(
            HarborDefinition(
                name=name,
                config_path=repaired_tb if name == "tb2" and repaired_tb is not None else ROOT / f"harbor/{name}.yaml",
            )
            for name in ("swe100", "tb2", "bfcl", "aime")
        ),
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=EOS_RECORDS if repaired else RECORDS,
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("batch" if repaired else "interactive"),
        max_concurrent=1,
        instances=1,
        seed=134,
        run_id=f"sftscale134-n{traces}-{'eos-v1' if repaired else 'v1'}",
        description="Snowball within-size SFT scaling; frozen Terminus-2 and three trials per task",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
    )


def evaluate(traces: int, *, repaired_tb: Path | None = None) -> None:
    configure_coreweave_s3()
    spec = phase1_spec(traces, repaired_tb=repaired_tb)
    records = EOS_RECORDS if repaired_tb is not None else RECORDS
    if repaired_tb is not None:
        check_eos_metadata(spec.model)
        subprocess.run(harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check-subset", repaired_tb), check=True)
    else:
        subprocess.run(harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check"), check=True)
    # Terminus-2 makes model requests from the Iris coordinator.
    batch = prepare_evaluation_batch(spec)
    batch = replace(
        batch,
        evaluations=tuple(replace(evaluation, endpoint_route=EndpointRoute.DIRECT) for evaluation in batch.evaluations),
    )
    for name in batch.secret_env:
        require_secret(name)
    socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)
    probe = (
        partial(verify_eos, spec.model, StoragePath(records) / f"probes/n{traces}.json")
        if repaired_tb is not None
        else None
    )
    run_evaluation_group(batch, candidate_preflight=probe)
    receipt = {
        "traces": traces,
        "group_id": batch.group_id,
        "records": {e.identity.eval_ref.name: f"{records}/{e.identity.run_id}/record.json" for e in batch.evaluations},
    }
    (StoragePath(records) / f"receipts/n{traces}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=int, choices=(0, 1000, 3162, 10000, 31623, 94334), required=True)
    parser.add_argument("--eos-repaired", action="store_true")
    args = parser.parse_args()
    if args.eos_repaired:
        if args.traces == 0:
            parser.error("Use the existing first-pass n0 seal")
        with TemporaryDirectory(prefix="sftscale134-tb2-") as directory:
            evaluate(args.traces, repaired_tb=eos_tb_policy(Path(directory)))
    else:
        evaluate(args.traces)
