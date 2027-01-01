# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build one checkpoint from the three Variety seeds with Marin's static merger."""

import logging
from argparse import ArgumentParser

import torch
from marin.merging.arithmetic import MergeMethod, MergeParameters
from marin.merging.checkpoint import METADATA_NAMES, CheckpointReader, CheckpointSource, merge_checkpoint
from rigging.filesystem.storage_path import prefix_join

from experiments.post_training.instructions233.collect import MODELS

PARENTS = ("variety", "variety2", "variety3")


def source(root: str, model: str) -> CheckpointSource:
    name, revision = MODELS[model].split("@")
    version, step = revision.split("-step-")
    relative = f"{name.removeprefix('ih233-')}/{version}/hf/step-{step}"
    return CheckpointSource(prefix_join(root, relative), revision)


def metadata(parent: CheckpointSource) -> dict[str, bytes]:
    reader = CheckpointReader(parent)
    result = {}
    for name in METADATA_NAMES:
        path = prefix_join(reader.path, name)
        if reader.fs.exists(path):
            result[name] = reader.fs.cat_file(path)
    if not {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"} <= result.keys():
        raise ValueError("Missing model or tokenizer information")
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    torch.set_num_threads(16)
    anchor, *donors = [source(args.root, model) for model in PARENTS]
    reference = metadata(anchor)
    if any(metadata(parent) != reference for parent in donors):
        raise ValueError("Parent model or tokenizer settings disagree")
    recipe = MergeParameters(MergeMethod.AVERAGE, (1 / 3, 1 / 3), density=1, scale=1, seed=23372)
    manifest = merge_checkpoint(
        anchor,
        donors,
        prefix_join(args.root, "average/2027.01.01.72"),
        recipe,
        code_revision=args.revision,
        preserve_rows={},
        tensor_coefficients={},
        row_overrides={},
    )
    print(manifest["tensor_count"], manifest["total_size"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
