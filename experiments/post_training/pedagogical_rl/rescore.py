# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score prepared token sequences under a frozen Snowball. Items are JSON lines with prompt and reply token IDs."""

import argparse
import contextlib
import gzip
import json
import logging

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.step0 import Store, run_all, score, snowball_server

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--server-url", help="Use a running server instead of starting vLLM.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    if args.output.startswith("s3://"):
        configure_coreweave_s3()
    with fsspec.open(args.items, "rb") as f:
        items = [json.loads(line) for line in gzip.decompress(f.read()).splitlines()]
    server = contextlib.nullcontext((args.server_url, lambda: None)) if args.server_url else snowball_server()
    with server as (url, check_alive):
        run_all(Store(args.output), "scores", score, url, items, 32, check_alive)
    logger.info("RESCORE COMPLETE")


if __name__ == "__main__":
    main()
