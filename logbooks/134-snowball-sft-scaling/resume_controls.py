# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the unstarted Phase 1 controls against the original evaluation identities."""

import argparse
import socket
import subprocess
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from eos_probe import check_eos_metadata
from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.driver_config import harbor_runtime_command, harbor_runtime_descriptor
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.runner import EndpointRoute
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DAYTONA_API_URL

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

ROOT = Path("logbooks/134-snowball-sft-scaling")
RUNTIME = "harbor @ vendor/harbor#tree=c609798c9a"
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals"


def resume_controls(traces: int) -> None:
    configure_coreweave_s3()
    if harbor_runtime_descriptor() != RUNTIME:
        raise ValueError("Run the controls from the frozen v7 workspace")
    model = load_model_config(ROOT / f"model-n{traces}.yaml")
    check_eos_metadata(model)
    subprocess.run(harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check"), check=True)
    batch = prepare_evaluation_batch(
        LaunchSpec(
            model=model,
            evals=tuple(
                HarborDefinition(name=name, config_path=ROOT / f"harbor/{name}.yaml") for name in ("bfcl", "aime")
            ),
            platform=Platform.GPU,
            accelerator="H100x8",
            limit=None,
            records_prefix=RECORDS,
            submission_cluster="cw-rno2a",
            federated_cluster="cw-rno2a",
            priority_band=priority_band_value("batch"),
            max_concurrent=1,
            instances=1,
            seed=134,
            run_id=f"sftscale134-n{traces}-v1",
            description="Run the frozen BFCL and AIME controls after the initial S3 grant expired",
            tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
        )
    )
    batch = replace(
        batch,
        group_id=f"{batch.group_id}-controls",
        evaluations=tuple(replace(evaluation, endpoint_route=EndpointRoute.DIRECT) for evaluation in batch.evaluations),
    )
    print({evaluation.identity.eval_ref.name: evaluation.identity.output_dir for evaluation in batch.evaluations})
    for name in batch.secret_env:
        require_secret(name)
    socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)
    run_evaluation_group(batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=int, choices=(1000, 3162, 10000, 31623, 94334), required=True)
    resume_controls(parser.parse_args().traces)
