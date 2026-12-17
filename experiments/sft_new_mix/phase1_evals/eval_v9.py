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
REP2_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-rep2-v1"
CONTROL_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-control-v1"
SCHEMA2_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-schema2-v1"
BLEND25_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-blend25-v1"
BF16_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-bf16-v1"
LR435_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-lr435-v1"
EVAL_NAMES = ("swe100", "tb2", "bfcl", "aime")

_VARIANTS = {
    "v9": ("model-n10000-repro-v9.yaml", RECORDS, "sftscale134-repro-v9", "phase1-n10000-repro-v9"),
    "v9-rep2": ("model-n10000-repro-v9.yaml", REP2_RECORDS, "sftscale134-repro-v9-rep2", "phase1-n10000-repro-v9 rep2"),
    "control-orig": (
        "model-n10000-orig-control.yaml",
        CONTROL_RECORDS,
        "sftscale134-control-n10000",
        "original n10000 control",
    ),
    "v9-schema2": (
        "model-n10000-repro-v9-schema2.yaml",
        SCHEMA2_RECORDS,
        "sftscale134-repro-v9-schema2",
        "phase1-n10000-repro-v9 schema-v2 BF16",
    ),
    "v9-blend25": (
        "model-n10000-repro-v9-blend25.yaml",
        BLEND25_RECORDS,
        "sftscale134-repro-v9-blend25",
        "phase1-n10000-repro-v9 blend 25% base",
    ),
    "repro-bf16": (
        "model-n10000-repro-bf16.yaml",
        BF16_RECORDS,
        "sftscale134-repro-bf16",
        "phase1-n10000-repro-bf16",
    ),
    "repro-lr435": (
        "model-n10000-repro-lr435.yaml",
        LR435_RECORDS,
        "sftscale134-repro-lr435",
        "phase1-n10000-repro-lr435",
    ),
}


def build_spec(eval_name: str, *, variant: str = "v9") -> LaunchSpec:
    model_yaml, records, run_prefix, label = _VARIANTS[variant]
    run_id = f"{run_prefix}-{eval_name}-v1"
    model = load_model_config(ROOT / model_yaml)
    return LaunchSpec(
        model=model,
        evals=(HarborDefinition(name=eval_name, config_path=ROOT / f"harbor/{eval_name}.yaml"),),
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=records,
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("batch"),
        max_concurrent=1,
        instances=1,
        seed=134,
        run_id=run_id,
        description=f"Snowball #134 {label} frozen Phase 1 {eval_name} (3 trials/task)",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
        secret_refs=("secret/tasks/users/me/evals",),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", choices=EVAL_NAMES, required=True)
    parser.add_argument("--variant", choices=tuple(_VARIANTS), default="v9")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    spec = build_spec(args.eval, variant=args.variant)
    records = _VARIANTS[args.variant][1]
    if args.dry_run:
        print(json.dumps({"eval": args.eval, "model": spec.model.location, "run_id": spec.run_id, "records": records}))
        return

    configure_coreweave_s3()
    # OpenBao mounts DAYTONA_EVAL_API_KEY under /run/rigging/secrets/; Harbor expects DAYTONA_API_KEY.
    os.environ["DAYTONA_API_KEY"] = require_secret("DAYTONA_EVAL_API_KEY")

    # Verify export metadata matches original Phase 1 exports exactly ([128001, 128009]).
    # Levanter's HF exporter merges tokenizer EOS 128008 -> normalize [128001, 128008, 128009] to [128001, 128009].
    export_dir = StoragePath(spec.model.location)
    gen_path = export_dir / "generation_config.json"
    gen_cfg = json.loads(gen_path.read_text())
    eos = gen_cfg.get("eos_token_id")
    if eos == [128001, 128008, 128009]:
        gen_cfg["eos_token_id"] = [128001, 128009]
        gen_path.write_text(json.dumps(gen_cfg, indent=2) + "\n")
        eos = gen_cfg["eos_token_id"]
    if eos != [128001, 128009]:
        raise ValueError(f"Expected eos_token_id=[128001, 128009] in {gen_path}, got {eos!r}")

    batch = prepare_evaluation_batch(spec)
    batch = replace(
        batch,
        evaluations=tuple(replace(evaluation, endpoint_route=EndpointRoute.DIRECT) for evaluation in batch.evaluations),
    )
    socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)
    run_evaluation_group(batch)

    receipt = {
        "eval": args.eval,
        "group_id": batch.group_id,
        "records": {e.identity.eval_ref.name: f"{records}/{e.identity.run_id}/record.json" for e in batch.evaluations},
    }
    (StoragePath(records) / f"receipts/{args.eval}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
