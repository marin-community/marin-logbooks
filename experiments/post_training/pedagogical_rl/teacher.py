# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample lessons from a catalog model on a separate serving job. The inputs have the same schema as step0's."""

import argparse
import contextlib
import json
import logging
from functools import partial

import fsspec
from iris.rpc import job_pb2
from marin.evaluation.eval_env import EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import Platform
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.config import RemoteInferenceConfig
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.models import models
from experiments.post_training.pedagogical_rl.step0 import Store, generate, resolve_requests, run_all

logger = logging.getLogger(__name__)


def teacher_inference(name: str) -> RemoteInferenceConfig:
    model = models()[name]
    return inference_config_for_model(
        model,
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, None),
        env_vars=env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS),
        priority=job_pb2.PRIORITY_BAND_INHERIT,
    )


@contextlib.contextmanager
def teacher_server(name: str):
    with remote_inference(teacher_inference(name)) as session:
        endpoint = session.model.endpoint
        logger.info("teacher ready: %s", session.effective_serving)
        yield endpoint.base_url, endpoint.model, session.check_alive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Name in the evaluation model catalog.")
    parser.add_argument("--inputs", required=True, help="Path or S3 URI, optionally gzipped.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--server-url", help="Use a running server instead of starting one.")
    parser.add_argument("--workers", type=int, default=512)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    if args.output.startswith("s3://"):
        configure_coreweave_s3()
    with fsspec.open(args.inputs, "rt", compression="infer") as f:
        requests_ = resolve_requests(json.load(f))
    store = Store(args.output)
    local = contextlib.nullcontext((args.server_url, args.model, lambda: None))
    with local if args.server_url else teacher_server(args.model) as (url, api_model, check_alive):
        # A short reply first, so a broken request path fails before the long phase.
        generate(url, {**requests_[0], "max_tokens": 8}, model=api_model)
        run_all(store, "generations", partial(generate, model=api_model), url, requests_, args.workers, check_alive)
    logger.info("TEACHER COMPLETE")


if __name__ == "__main__":
    main()
