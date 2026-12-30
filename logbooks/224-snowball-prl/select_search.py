# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Pick a saved student RL checkpoint by recall in its preceding training block."""

import argparse
import ast
import logging
import re
from pathlib import Path
from statistics import fmean

LOG = logging.getLogger(__name__)
BATCH = re.compile(r"step=(\d+) grad_norm=\S+ updates=\d+ eligible=\d+ (\{[^}]+\})")


def selection(log: str, steps: int = 500, interval: int = 25) -> int:
    """Use all on-policy draws, with ties resolved in favor of the earlier checkpoint."""
    values = {}
    for key, raw in BATCH.findall(log):
        metrics = ast.literal_eval(raw)
        step = int(key)
        if metrics["count"] != 32 or step in values or not 0 <= metrics["recall"] <= 1:
            raise ValueError("Invalid or duplicate training batch")
        values[step] = metrics["recall"]
    if values.keys() != set(range(1, steps + 1)) or steps % interval:
        raise ValueError("Expected the whole training horizon")
    means = {
        end: fmean(values[i] for i in range(end - interval + 1, end + 1)) for end in range(interval, steps + 1, interval)
    }
    LOG.info("Block recalls %s", means)
    return max(means, key=means.__getitem__)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    LOG.info("Selected step %d", selection(args.log.read_text()))
