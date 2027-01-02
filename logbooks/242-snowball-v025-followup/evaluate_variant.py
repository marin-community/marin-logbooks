# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the December policy for a measured Snowball intervention."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from artifact_sources import BUCKET, EVAL_ROOT, RUN_MANIFEST
from evalrecords.records import read_record
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.policy.commands import cli

VARIANTS = ("static-brake", "snappy")
RL_CHECKPOINTS = ("rl-best", "rl-final")
EAST_BUCKET = "s3://marin-us-east-08a"
PUBLIC_REGIONS = {
    "cw-rno2a": BUCKET,
    "cw-us-east-02a": "s3://marin-us-east-02a",
}


def matched_model(variant: str, checkpoint: str) -> dict:
    """Resolve the December baseline's serving pins for a new checkpoint."""
    runs = json.loads(RUN_MANIFEST.read_text())
    control = read_record(f"{EVAL_ROOT}/{runs['gpqa-diamond']}/record.json").model
    original = control.source_config or control.config
    if original is None:
        raise ValueError("The baseline record must pin the model serving configuration")
    model = original.model_dump(mode="json", exclude_none=True)
    model.update(name=f"snowball-v025-{variant}", location=checkpoint)
    if variant in RL_CHECKPOINTS:
        # Keep the baseline's serving ranks on the East 08A accelerator fleet.
        resources = model["resource_hint"]
        resources["gpu"] = {"GB200": resources["gpu"]["H100"]}
    model.pop("identity", None)
    model.pop("revision", None)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=(*VARIANTS, *RL_CHECKPOINTS))
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluations")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--secret-ref", action="append", default=[])
    parser.add_argument("--public-region", choices=PUBLIC_REGIONS)
    args = parser.parse_args()
    checkpoint = args.weights.rstrip("/")
    rl_model = args.variant in RL_CHECKPOINTS
    if rl_model:
        if args.public_region is not None:
            parser.error("RL checkpoints use the restricted East 08A region")
        bucket, cluster = EAST_BUCKET, "cw-us-east-08a"
    else:
        cluster = args.public_region or "cw-rno2a"
        bucket = PUBLIC_REGIONS[cluster]
    if "IRIS_OUTPUT_DIR" not in os.environ or not checkpoint.startswith(f"{bucket}/marin/"):
        parser.error(f"Use an Iris evaluation worker and checkpoint in {cluster}")
    if ("/private/" in checkpoint) != rl_model:
        parser.error("Use restricted storage for RL exports and public regional storage for intervention weights")
    if not (StoragePath(checkpoint) / "model.safetensors.index.json").exists():
        raise FileNotFoundError("The intervention weights must finish exporting before evaluation")
    if cluster == "cw-us-east-02a" and not (StoragePath(checkpoint) / ".verified-copy-manifest.json").exists():
        raise FileNotFoundError("The regional checkpoint copy must finish verification before evaluation")
    with TemporaryDirectory(prefix="snowball-variant-eval-") as temporary:
        file = Path(temporary) / "model.yaml"
        file.write_text(yaml.safe_dump(matched_model(args.variant, checkpoint), sort_keys=False))
        load_model_config(file)
        options = [
            "launch",
            "--policy",
            "marin-2026-12-10",
            "--priority",
            "batch",
            "--federated-cluster",
            cluster,
            "--worker-cluster",
            cluster,
            "--model-config",
            str(file),
            "--secret-ref",
            "secret/tasks/users/me/evals",
            "--tracking-gh-issue",
            "marin-community/marin-logbooks#242",
        ]
        if args.dry_run:
            options.append("--dry-run")
        if args.evaluations is not None:
            options.extend(("--evaluations", args.evaluations))
        if args.limit is not None:
            options.extend(("--limit", str(args.limit)))
        for secret in args.secret_ref:
            options.extend(("--secret-ref", secret))
        cli.main(args=options)


if __name__ == "__main__":
    main()
