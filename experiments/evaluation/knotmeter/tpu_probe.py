# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run compiled vLLM and the frozen AgentX profiler on one TPU worker."""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType
from marin.inference.serve import local_inference

from experiments.evaluation.knotmeter.artifacts import (
    CLIENT_RESOURCE_SAMPLES_RELATIVE_PATH,
    PROFILE_EXPORT_RELATIVE_PATH,
    read_record,
    retain_profile_results,
)
from experiments.evaluation.knotmeter.processes import run_logged
from experiments.evaluation.knotmeter.recipe import SERIES_PATH, benchmark_command, load_series, workload_environment
from experiments.evaluation.knotmeter.workload import check_native_cache, restore_workload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--weights", required=True, help="Same-region mirror of the pinned checkpoint")
    parser.add_argument("--chips", type=int, choices=(4, 8), required=True)
    parser.add_argument("--concurrency", type=int, default=128)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    logging.basicConfig(level=logging.INFO)
    series = load_series()
    output = Path(os.environ["IRIS_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    receipt = read_record(args.workload)
    tensor_parallel = 4
    expert_parallel = args.chips // tensor_parallel
    model = ServedModelConfig(
        weights=args.weights,
        api_model=series["model"],
        tokenizer=series["tokenizer"],
        tokenizer_revision=series["tokenizer_revision"],
        tensor_parallel_size=tensor_parallel,
        dtype="bfloat16",
        max_model_len=series["max_context"],
    )
    extra_args = ("--enable-prefix-caching", "--gpu-memory-utilization", "0.9")
    if expert_parallel > 1:
        sharding = {"sharding": {"sharding_strategy": {"expert_parallelism": expert_parallel}}}
        extra_args += ("--enable-expert-parallel", "--additional-config", json.dumps(sharding))
    engine = VllmEngineConfig(
        launcher=VllmLauncherType.TPU,
        startup_timeout_seconds=3600,
        max_num_batched_tokens=8192,
        max_num_seqs=args.concurrency,
        extra_args=extra_args,
    )
    with tempfile.TemporaryDirectory(prefix="agentx-compiled-") as directory:
        bundle = Path(directory) / "bundle"
        restore_workload(receipt, bundle, series=series)
        check_native_cache(bundle, SERIES_PATH, output / "workload-check.log")
        with local_inference(model, engine, num_chips=args.chips) as session:
            url = session.model.endpoint.base_url.removesuffix("/v1")
            command = benchmark_command(series, args.concurrency, url, output / "aiperf_artifacts")
            command.extend(("--export-level", "raw"))
            evidence = {
                "backend": session.backend_name,
                "series": series,
                "weights": args.weights,
                "workload_sha256": receipt["archive_sha256"],
                "chips": args.chips,
                "tensor_parallel": tensor_parallel,
                "expert_parallel": expert_parallel,
                "concurrency": args.concurrency,
                "max_num_batched_tokens": engine.max_num_batched_tokens,
                "max_num_seqs": engine.max_num_seqs,
                "command": command,
            }
            (output / "probe.json").write_text(json.dumps(evidence, indent=2))
            run_logged(
                command,
                workload_environment(bundle, series),
                output / "agentx.log",
                timeout=series["warmup_grace_period"] + series["duration"] + 600,
                sample=output / CLIENT_RESOURCE_SAMPLES_RELATIVE_PATH,
            )
            profile = json.loads((output / PROFILE_EXPORT_RELATIVE_PATH).read_text())
            if profile.get("was_cancelled") or profile.get("request_count", {}).get("avg", 0) == 0:
                raise RuntimeError("AgentX reported no completed timed requests")
            session.check_alive()
    retain_profile_results(output, str(output / "results.finestore"))


if __name__ == "__main__":
    main()
