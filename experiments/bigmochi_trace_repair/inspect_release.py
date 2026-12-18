# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inspect a published TaskCompendium release on the Hugging Face Hub."""

import argparse
import logging

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, list_repo_files

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[release] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--row", type=int, default=0)
    args = parser.parse_args()
    api = HfApi()
    files = list_repo_files(args.repo, repo_type="dataset", revision=args.revision, token=None)
    logger.info("files=%d %s", len(files), files[:20])
    parquet = [name for name in files if name.endswith(".parquet")]
    logger.info("parquet=%s", parquet)
    for name in parquet[:2]:
        path = hf_hub_download(args.repo, name, repo_type="dataset", revision=args.revision)
        table = pq.read_table(path)
        logger.info("table %s rows=%d columns=%s", name, table.num_rows, table.column_names)
        row = table.slice(args.row, 1).to_pylist()[0]
        for key, value in row.items():
            text = str(value)
            logger.info("  %s = %s", key, text[:300])
    del api


if __name__ == "__main__":
    main()
