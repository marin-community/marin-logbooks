# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch curated Lean evaluations for the Lean-on-Snowball experiment on cw-rno2a."""

import argparse
import json
import logging
from pathlib import Path

from evalrecords.records import EvaluationSelection
from fray.current_client import current_client
from fray.types import JobTags, ResourceConfig
from huggingface_hub import hf_hub_download
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from marin.execution.step_runner import StepRunner
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import EvaluationCorpus
from zephyr.context import ZephyrContext

from experiments.evaluation.benchmarks.lean import PROOFNET_LEFT_OUT
from experiments.evaluation.curated import corpus_steps, load_evaluations, resolve_selection
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.datasets.lean.proofs import PROOFNET_VERIFIED_REVISION

DEFAULT_RECORDS_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/evals"


def _source_rows_for_selection(selection: EvaluationSelection) -> list[str]:
    benchmark = selection.benchmark
    if benchmark in ("minif2f", "minif2f-compiler"):
        return [f"Test.lean:{i}" for i in range(244)]
    if benchmark in ("putnambench", "putnambench-compiler"):
        return [f"PutnamBench.tar.gz:{i}" for i in range(672)]
    if benchmark in ("proofnet-verified", "proofnet-verified-compiler"):
        path = hf_hub_download(
            repo_id="marcusm117/ProofNet-Verified",
            revision=PROOFNET_VERIFIED_REVISION,
            filename="proofnet-verified.jsonl",
            repo_type="dataset",
        )
        rows: list[str] = []
        with Path(path).open() as handle:
            for line_idx, line in enumerate(handle):
                if not line.strip():
                    continue
                if json.loads(line).get("index") in PROOFNET_LEFT_OUT:
                    continue
                rows.append(f"proofnet-verified.jsonl:{line_idx}")
        if len(rows) != 365:
            raise ValueError(f"Expected 365 kept ProofNet-Verified rows, got {len(rows)}")
        return rows
    if benchmark == "goedel-train-r2-compiler":
        resolved = resolve_selection(selection, None)
        runtime = CampaignRuntime()
        steps = corpus_steps(resolved, runtime)
        missing_steps = [
            step.lower() for step in steps if not (StoragePath(step.lower().output_path) / "manifest.json").exists()
        ]
        if missing_steps:
            with (
                ZephyrContext(
                    client=current_client(),
                    max_workers=4,
                    resources=ResourceConfig(cpu=2, ram="8g"),
                    coordinator_resources=ResourceConfig(cpu=2, ram="8g"),
                    max_concurrent_pipelines=2,
                    name="goedel-r2-corpus",
                ) as context,
                runtime.activate(context),
            ):
                StepRunner().run(tuple(missing_steps), max_concurrent=1)
        rows = []
        for step in steps:
            corpus = EvaluationCorpus(step.lower().output_path)
            rows.extend(row.source_row for row in corpus.rows())
        if not rows:
            raise ValueError("Expected non-empty published Goedel-Prover-V3 corpus")
        return rows
    raise ValueError(f"Sharding is not defined for benchmark {benchmark!r}")


def _shard_selections(
    selections: tuple[EvaluationSelection, ...], shards_per_benchmark: int
) -> tuple[EvaluationSelection, ...]:
    if shards_per_benchmark <= 1:
        return selections
    expanded: list[EvaluationSelection] = []
    for selection in selections:
        all_rows = _source_rows_for_selection(selection)
        for shard_idx in range(shards_per_benchmark):
            shard_rows = tuple(row for idx, row in enumerate(all_rows) if idx % shards_per_benchmark == shard_idx)
            expanded.append(
                selection.model_copy(
                    update={
                        "label": f"{selection.label}-s{shard_idx}",
                        "run": selection.run.model_copy(update={"source_rows": shard_rows}),
                    }
                )
            )
    return tuple(expanded)


def build_spec(
    *,
    model_config: Path,
    evaluation_config: Path,
    eval_names: tuple[str, ...],
    run_id: str,
    records_prefix: str = DEFAULT_RECORDS_PREFIX,
    max_concurrent: int = 2,
    shards_per_benchmark: int = 1,
    instances: int = 1,
    description: str | None = None,
) -> LaunchSpec:
    all_evals = {entry.label: entry for entry in load_evaluations(evaluation_config)}
    missing = [name for name in eval_names if name not in all_evals]
    if missing:
        raise ValueError(f"Unknown eval keys {missing}; available: {sorted(all_evals)}")
    selected = _shard_selections(tuple(all_evals[name] for name in eval_names), shards_per_benchmark)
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
        max_concurrent=max(max_concurrent, len(selected)),
        instances=instances,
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
    parser.add_argument("--shards-per-benchmark", type=int, default=1)
    parser.add_argument("--instances", type=int, default=1, help="Number of H100x8 inference worker replicas.")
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
        shards_per_benchmark=args.shards_per_benchmark,
        instances=args.instances,
        description=args.description,
    )
    batch = prepare_evaluation_batch(spec)
    run_evaluation_group(batch)


if __name__ == "__main__":
    main()
