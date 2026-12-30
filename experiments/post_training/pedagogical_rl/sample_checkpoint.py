# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Decode a trained teacher or direct student with the original control serving configuration."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
import yaml
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.launch import run_skyrl
from experiments.post_training.pedagogical_rl.probe import run
from experiments.post_training.pedagogical_rl.recipe import Run
from experiments.post_training.pedagogical_rl.regression import DATA_REVISION
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    with fsspec.open(f"{args.input}/recipe.yaml", "rt") as fp:
        config = Run(**yaml.safe_load(fp))
    if (config.model, config.model_revision, config.data_revision) != (MODEL, MODEL_REVISION, DATA_REVISION):
        raise ValueError("Model or regression version mismatch")
    with TemporaryDirectory() as directory:
        checkpoint = f"{args.input}/step-{args.step}"
        run_skyrl(Path(directory), "restore", checkpoint, directory, str(config.rank))
        mode = "trained" if config.method == "teacher" else "direct"
        run(args.output, mode, config.seed, config.thinking_budget, weights=str(Path(directory) / "merged"))


if __name__ == "__main__":
    main()
