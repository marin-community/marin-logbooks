# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch curated Lean evaluations for the Lean-on-Snowball experiment on cw-rno2a."""

import argparse
import logging
from pathlib import Path

from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

DEFAULT_RECORDS_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/evals"


def build_spec(
    *,
    model_config: Path,
    evaluation_config: Path,
    eval_names: tuple[str, ...],
    run_id: str,
    records_prefix: str = DEFAULT_RECORDS_PREFIX,
    max_concurrent: int = 2,
    description: str | None = None,
) -> LaunchSpec:
    all_evals = {entry.label: entry for entry in load_evaluations(evaluation_config)}
    missing = [name for name in eval_names if name not in all_evals]
    if missing:
        raise ValueError(f"Unknown eval keys {missing}; available: {sorted(all_evals)}")
    selected = tuple(all_evals[name] for name in eval_names)
    model = load_model_config(model_config)
    return LaunchSpec(
        model=model,
        evals=selected,
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=records_prefix,
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("batch"),
        max_concurrent=max_concurrent,
        instances=1,
        seed=0,
        run_id=run_id,
        description=description or f"Lean-on-Snowball evaluation: {run_id}",
        tags=JobTags(category="evaluation"),
        secret_refs=("secret/tasks/users/me/evals",),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--evals", required=True, help="Comma-separated evaluation labels from --evaluation-config.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--description", default=None)
    args = parser.parse_args()

    configure_coreweave_s3()
    eval_names = tuple(name.strip() for name in args.evals.split(",") if name.strip())
    spec = build_spec(
        model_config=args.model_config,
        evaluation_config=args.evaluation_config,
        eval_names=eval_names,
        run_id=args.run_id,
        records_prefix=args.records_prefix,
        max_concurrent=args.max_concurrent,
        description=args.description,
    )
    batch = prepare_evaluation_batch(spec)
    run_evaluation_group(batch)


if __name__ == "__main__":
    main()
