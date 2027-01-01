# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the archived Item 3 faithful-copy and progress probe with a held-out seed."""

import argparse
import asyncio
import gzip
import importlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from artifact_sources import ARCHIVED_SCRIPTS, BUCKET, SNAPPY, TOKENIZER, fetch_audit_sources
from evaluate_variant import VARIANTS, matched_model
from iris.cluster.client.job_info import get_job_info
from iris.rpc import job_pb2
from marin.evaluation.eval_env import EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.storage_path import StoragePath

SEED = 20270102
SOURCES = {
    SNAPPY: {
        **ARCHIVED_SCRIPTS[SNAPPY],
        "item3_copy_suite": "1c3c238537dc1bff09cfd43f5609e7d3b5294614f77dced2778797d25abd9da4",
        "run_copy_suite": "fb64fca9a6a951a53924d8909295ac9bef168c6fb55001949cca91b2da97f2fc",
        "compare_copy_suite": "676eec207800664093bfd6cff92a55f07cf7d476821461d406cb8a658b27e70e",
    }
}


def run(variant: str, checkpoint: str, output: StoragePath, directory: Path) -> None:
    """Serve the matched Snowball variant and reuse the frozen Item 3 scorer."""
    runner = importlib.import_module("run_copy_suite")
    runner.MOCHI_SFT2_HF_S3 = TOKENIZER
    model_file = directory / "model.yaml"
    model_file.write_text(yaml.safe_dump(matched_model(variant, checkpoint), sort_keys=False))
    model = load_model_config(model_file)
    config = inference_config_for_model(
        model,
        AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=4),
        api_model=model.name,
        env_vars=env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS),
        priority=job_pb2.PRIORITY_BAND_BATCH,
        instances=1,
        request_timeout_seconds=3600,
    )
    stem = f"{variant}_seed{SEED}"
    summary = output / f"{stem}.json"
    spec = runner.CopySuiteSpec(variant, model.name, checkpoint, str(summary), str(model_file), seed=SEED)
    with remote_inference(config) as session:
        # Reuse the exact prompt builder and deterministic copy/progress scorer.
        result = asyncio.run(runner._execute_copy_suite(spec, session.model.endpoint.base_url))
    if result["summary"]["api_errors"]:
        raise RuntimeError(f"Copy suite had {result['summary']['api_errors']} absent responses")
    (output / f"{stem}_rows.jsonl.gz").write_bytes(
        gzip.compress("\n".join(json.dumps(row) for row in result["rows"]).encode())
    )
    summary.write_text(json.dumps(result["summary"], indent=2))
    print("SNOWBALL_COPY_PROBE", variant, json.dumps(result["summary"]["overall"], sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("baseline", *VARIANTS, "compare"))
    parser.add_argument("--weights", default=TOKENIZER)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if get_job_info() is None or any(
        not path.startswith(f"{BUCKET}/marin/") or "/private/" in path for path in (args.weights, args.output)
    ):
        parser.error("Run the public copy suite in Reno")
    with TemporaryDirectory(prefix="snowball-copy-") as temporary:
        directory = Path(temporary)
        fetch_audit_sources(directory, SOURCES)
        sys.path.insert(0, temporary)
        output = StoragePath(args.output)
        if args.variant == "compare":
            comparison = importlib.import_module("compare_copy_suite")
            sys.argv = [
                sys.argv[0],
                "--prefix",
                str(output),
                "--out-s3",
                str(output / "paired-copy-probe.json"),
                "--seed",
                str(SEED),
                "--baseline-arm",
                "baseline",
            ]
            raise SystemExit(comparison.main())
        run(args.variant, args.weights, output, directory)


if __name__ == "__main__":
    main()
