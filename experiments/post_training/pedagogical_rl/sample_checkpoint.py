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

from experiments.post_training.pedagogical_rl import coding, products, programs, reactions, screen
from experiments.post_training.pedagogical_rl.contest import TRAIN_REVISION
from experiments.post_training.pedagogical_rl.launch import run_skyrl
from experiments.post_training.pedagogical_rl.probe import run
from experiments.post_training.pedagogical_rl.recipe import Run
from experiments.post_training.pedagogical_rl.regression import DATA_REVISION
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--teacher-draws", type=int, choices=(1, 16), default=1)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    with fsspec.open(f"{args.input}/recipe.yaml", "rt") as fp:
        config = Run(**yaml.safe_load(fp))
    revision = TRAIN_REVISION if config.screen else DATA_REVISION
    if config.screen and config.data_revision == programs.APPS_REVISION:
        revision = programs.APPS_REVISION
    if config.method == "direct" and config.data_revision == reactions.REVISION:
        revision = reactions.REVISION
    if (config.model, config.model_revision, config.data_revision) != (MODEL, MODEL_REVISION, revision):
        raise ValueError("Model or dataset revision mismatch")
    with TemporaryDirectory() as directory:
        checkpoint = f"{args.input}/step-{args.step}"
        run_skyrl(Path(directory), "restore", checkpoint, directory, str(config.rank))
        if revision == reactions.REVISION:
            for split in ("validation", "test"):
                products.evaluate(f"{args.output}/{split}", split, config.seed, weights=str(Path(directory) / "merged"))
            return
        if config.screen:
            split = "teacher" if config.method == "teacher" else "test"
            if revision == programs.APPS_REVISION:
                seed = config.seed if split == "teacher" else 52401
                coding.run(config.screen, args.output, split, seed, weights=str(Path(directory) / "merged"))
                return
            screen.run(
                args.output,
                split,
                config.seed,
                weights=str(Path(directory) / "merged"),
                screen=config.screen,
                teacher_draws=args.teacher_draws,
            )
            return
        mode = "trained" if config.method == "teacher" else config.method
        run(args.output, mode, config.seed, config.thinking_budget, weights=str(Path(directory) / "merged"))


if __name__ == "__main__":
    main()
