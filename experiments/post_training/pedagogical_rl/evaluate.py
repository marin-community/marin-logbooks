# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample one Snowball checkpoint on the held-out tasks. Grading happens afterwards, outside the job."""

import argparse
import contextlib
import json
import logging

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.step0 import (
    MODEL_URI,
    Store,
    generate,
    resolve_requests,
    run_all,
    snowball_server,
)

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=MODEL_URI, help="Hugging Face export to test.")
    parser.add_argument("--inputs", required=True, help="Path or S3 URI, optionally gzipped.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--server-url", help="Use a running server instead of starting vLLM.")
    parser.add_argument("--workers", type=int, default=1024)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    if args.output.startswith("s3://"):
        configure_coreweave_s3()
    with fsspec.open(args.inputs, "rt", compression="infer") as f:
        requests_ = resolve_requests(json.load(f))
    store = Store(args.output)
    local = contextlib.nullcontext((args.server_url, lambda: None))
    with local if args.server_url else snowball_server(args.weights) as (url, check_alive):
        run_all(store, "generations", generate, url, requests_, args.workers, check_alive)
    logger.info("EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
