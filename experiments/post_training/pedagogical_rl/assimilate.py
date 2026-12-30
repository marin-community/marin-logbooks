# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fit a fresh Snowball student and evaluate the merged model on the same GPU host."""

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl import coding, products, screen
from experiments.post_training.pedagogical_rl.launch import run_skyrl
from experiments.post_training.pedagogical_rl.probe import run


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--objective", choices=("sft", "gated"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(args.output)
    if fs.exists(path):
        raise FileExistsError(args.output)
    with fsspec.open(f"{args.input}/complete.json", "rt") as fp:
        source = json.load(fp)
    with TemporaryDirectory() as directory:
        run_skyrl(
            Path(directory),
            "student",
            "--input",
            args.input,
            "--output",
            args.output,
            "--seed",
            str(args.seed),
            "--directory",
            directory,
            "--objective",
            args.objective,
            products="steps" in source,
        )
        weights = str(Path(directory) / "merged")
        if "steps" in source:
            for split in ("validation", "test"):
                products.evaluate(f"{args.output}/{split}", split, args.seed, weights=weights)
        elif source.get("mode") == "teacher":
            coding.run(source["pool"], f"{args.output}/eval", "test", 52401, weights=weights)
        elif source.get("split") == "teacher":
            screen.run(f"{args.output}/eval", "test", args.seed, weights=weights)
        else:
            run(f"{args.output}/eval", "student", args.seed, 2048, weights=weights)


if __name__ == "__main__":
    main()
