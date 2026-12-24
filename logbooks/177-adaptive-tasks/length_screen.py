# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the arithmetic pilot's post-template length screen without loading model weights."""

import ast
import sys
from importlib.metadata import version
from pathlib import Path

from checks import SEPARATE_SEED, TRAIN_SEED, VALID_SEED, medium
from transformers import AutoTokenizer

POOL = Path("experiments/post_training/curriculum_rl/pool.py")


def main(directory: Path) -> None:
    """Read the production prompt constants, then replay the exact template call offline."""
    assert version("transformers") == "5.12.1"
    assert version("tokenizers") == "0.22.2"
    settings = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(POOL.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"SYSTEM_PROMPT", "ANSWER_LINE_INSTRUCTION", "MAX_PROMPT_TOKENS"}
    }
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    train = medium(TRAIN_SEED, 1200)
    lengths = []
    for question, _ in train:
        prompt = [
            {"role": "system", "content": settings["SYSTEM_PROMPT"]},
            {"role": "user", "content": question + settings["ANSWER_LINE_INSTRUCTION"]},
        ]
        encoded = tokenizer.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False
        )
        lengths.append(len(encoded["input_ids"]))
    limit = settings["MAX_PROMPT_TOKENS"]
    kept = {pair for pair, length in zip(train, lengths, strict=True) if length <= limit}
    print("min, max, limit, unique kept", min(lengths), max(lengths), limit, len(kept))
    for seed in (VALID_SEED, SEPARATE_SEED):
        print("seed, exact pairs still present", seed, sum(pair in kept for pair in medium(seed, 128)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
