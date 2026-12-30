# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the actual supervised spans and inference prefix before training."""

from transformers import AutoTokenizer

from experiments.post_training.instructions233 import collect, practice, train


def main() -> None:
    name, revision = collect.MODELS["snowball"].split("@")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    targets = []
    for arm in practice.Arm:
        rows = practice.examples(train.SEED, train.BATCH * train.STEPS // 2, arm)
        assert len({str(row[:-1]) for row in rows}) == len(rows)
        lengths = []
        supervised = []
        for row in rows:
            encoded = tokenizer.apply_chat_template(
                row, chat_template=train.TEMPLATE, return_dict=True, return_assistant_tokens_mask=True
            )
            ids = encoded["input_ids"]
            mask = encoded["assistant_masks"]
            prefix = tokenizer.apply_chat_template(
                row[:-1], enable_thinking=True, add_generation_prompt=True, return_dict=True
            )["input_ids"]
            assert ids[: len(prefix)] == prefix and all(mask[len(prefix) :])
            assert len(ids) < train.LENGTH
            lengths.append(len(ids))
            supervised.append([token for token, active in zip(ids, mask, strict=True) if active])
        print(arm, len(rows), max(lengths), sum(lengths), sum(map(len, supervised)))
        targets.append(supervised)
    assert targets[0] == targets[1]


if __name__ == "__main__":
    main()
