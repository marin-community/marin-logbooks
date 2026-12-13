# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Execute the shared eval graph inside a pre-registered Iris coordinator."""

import argparse
import json
import socket
import subprocess
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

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


def evaluate(traces: int) -> None:
    configure_coreweave_s3()
    subprocess.run(harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check"), check=True)
    spec = LaunchSpec(
        model=load_model_config(ROOT / f"model-n{traces}.yaml"),
        evals=tuple(
            HarborDefinition(name=name, config_path=ROOT / f"harbor/{name}.yaml")
            for name in ("swe100", "tb2", "bfcl", "aime")
        ),
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=RECORDS,
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("interactive"),
        max_concurrent=1,
        instances=1,
        seed=134,
        run_id=f"sftscale134-n{traces}-v1",
        description="Snowball within-size SFT scaling; frozen Terminus-2 and three trials per task",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
    )
    # Terminus-2 makes model requests from the Iris coordinator.
    batch = prepare_evaluation_batch(spec)
    batch = replace(
        batch,
        evaluations=tuple(replace(evaluation, endpoint_route=EndpointRoute.DIRECT) for evaluation in batch.evaluations),
    )
    for name in batch.secret_env:
        require_secret(name)
    socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)
    run_evaluation_group(batch)
    receipt = {
        "traces": traces,
        "group_id": batch.group_id,
        "records": {e.identity.eval_ref.name: f"{RECORDS}/{e.identity.run_id}/record.json" for e in batch.evaluations},
    }
    (StoragePath(RECORDS) / f"receipts/n{traces}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=int, choices=(0, 1000, 3162, 10000, 31623, 94334), required=True)
    evaluate(parser.parse_args().traces)
