# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve DeepSeek V4.1 Flash from the repo model catalog for the trace-repair pipeline.

Launch as an Iris root job on the serving cluster. The job builds the serving configuration from
``experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml`` (which stages the
weights to local disk) and holds the brokered endpoint open until it is cancelled. The endpoint
record, including a capability URL, is written to object storage so pipeline jobs can read it.
"""

import argparse
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path

from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

MODEL_YAML = Path("experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml")
SERVING_CLUSTER = "cw-rno2a"
CAPABILITY_ORIGIN = os.environ.get("TRACE_REPAIR_CAPABILITY_ORIGIN")
SERVING_PREFIX = os.environ.get("TRACE_REPAIR_OUTPUT_ROOT", "trace-repair-data/output") + "/serving"
READY_TIMEOUT_SECONDS = 4 * 60 * 60


def endpoint_record(
    base_url: str, model: str, endpoint_name: str, tensor_parallel_size: int, instances: int
) -> dict[str, object]:
    return {
        "base_url": base_url,
        "model": model,
        "endpoint_name": endpoint_name,
        "tensor_parallel_size": tensor_parallel_size,
        "instances": instances,
        "cluster": SERVING_CLUSTER,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[serve-root] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=int, default=2)
    parser.add_argument("--name", default="endpoint")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    args = parser.parse_args()
    configure_coreweave_s3()
    model = load_model_config(MODEL_YAML)
    accelerator = AcceleratorChoice(
        platform=Platform.GPU,
        gpu_type="H100",
        gpu_count=8,
        target_cluster=SERVING_CLUSTER,
    )
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_band_value(args.priority),
        instances=args.instances,
        capability_origin=CAPABILITY_ORIGIN,
    )
    inference = replace(
        inference,
        iris=replace(inference.iris, endpoint_ready_timeout_seconds=READY_TIMEOUT_SECONDS),
    )
    with remote_inference(inference) as session:
        endpoint = session.model.endpoint
        record = endpoint_record(
            base_url=endpoint.base_url,
            model=endpoint.model,
            endpoint_name=session.endpoint_name,
            tensor_parallel_size=session.tensor_parallel_size,
            instances=args.instances,
        )
        StoragePath(f"{SERVING_PREFIX}/{args.name}.json").write_text(json.dumps(record, indent=2) + "\n")
        logger.info("endpoint ready: model=%s tasks=%d", endpoint.model, session.tensor_parallel_size)
        while True:
            session.check_alive()
            time.sleep(60)


if __name__ == "__main__":
    main()
