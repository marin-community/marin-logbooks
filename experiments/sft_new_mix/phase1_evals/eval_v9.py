# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run one frozen Phase 1 benchmark (swe100, tb2, bfcl, aime) on phase1-n10000-repro-v9."""

import argparse
import json
import os
import socket
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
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
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-v1"
EVAL_NAMES = ("swe100", "tb2", "bfcl", "aime")


def build_spec(eval_name: str) -> LaunchSpec:
    model = load_model_config(ROOT / "model-n10000-repro-v9.yaml")
    return LaunchSpec(
        model=model,
        evals=(HarborDefinition(name=eval_name, config_path=ROOT / f"harbor/{eval_name}.yaml"),),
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
        run_id=f"sftscale134-repro-v9-{eval_name}-v1",
        description=f"Snowball #134 phase1-n10000-repro-v9 frozen Phase 1 {eval_name} (3 trials/task)",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
        secret_refs=("secret/tasks/users/me/evals",),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", choices=EVAL_NAMES, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    spec = build_spec(args.eval)
    if args.dry_run:
        print(json.dumps({"eval": args.eval, "model": spec.model.location, "run_id": spec.run_id, "records": RECORDS}))
        return

    configure_coreweave_s3()
    if not os.environ.get("DAYTONA_EVAL_API_KEY") and os.environ.get("DAYTONA_API_KEY"):
        os.environ["DAYTONA_EVAL_API_KEY"] = os.environ["DAYTONA_API_KEY"]
    if not os.environ.get("DAYTONA_API_KEY") and os.environ.get("DAYTONA_EVAL_API_KEY"):
        os.environ["DAYTONA_API_KEY"] = os.environ["DAYTONA_EVAL_API_KEY"]

    # Verify export metadata (EOS ids include 128001 and 128009) before serving.
    export_dir = StoragePath(spec.model.location)
    gen_cfg = json.loads((export_dir / "generation_config.json").read_text())
    eos = gen_cfg.get("eos_token_id")
    if not isinstance(eos, list) or not {128001, 128009}.issubset(set(eos)):
        raise ValueError(f"Expected eos_token_id containing 128001 and 128009 in {export_dir}/generation_config.json, got {eos!r}")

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
        "eval": args.eval,
        "group_id": batch.group_id,
        "records": {e.identity.eval_ref.name: f"{RECORDS}/{e.identity.run_id}/record.json" for e in batch.evaluations},
    }
    (StoragePath(RECORDS) / f"receipts/{args.eval}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
