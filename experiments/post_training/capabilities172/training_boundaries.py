# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-render the three training masks and count competing supervised box transitions."""

import json
from collections import Counter
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer

from . import compact_sft, practice_report, release_distill
from .integrity import digest
from .release_distill import Arm


@click.command()
@click.argument("root", type=click.Path(path_type=Path))
@click.argument("tokenizer", type=click.Path(path_type=Path))
def main(root: Path, tokenizer: Path):
    if digest((tokenizer / "tokenizer.json").read_bytes()) != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = load_tokenizer(str(tokenizer))
    for recipe in (Arm.BOX_PERIOD, Arm.MASK_MARKERS, Arm.MASK_CLOSE):
        directory = root / recipe.value
        raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
        sha = digest(raw)
        rows = list(map(json.loads, raw.splitlines()))
        stats = compact_sft.render_stats(
            release_distill.preset(sha, recipe).recipe,
            rows,
            ".",
            str(tokenizer),
            tok,
            sha,
            recipe.value,
            excluded_markers=release_distill.EXCLUDED_MARKERS.get(recipe, ()),
        )
        expected = json.loads((directory / "render.json").read_bytes())
        if any(expected[k] != v for k, v in stats.items()):
            raise ValueError("Training render differs")
        counts = Counter()
        for row in rows:
            reply = row["messages"][-1]
            answer = reply["content"]
            if row["chat_template_kwargs"]["enable_thinking"]:
                counts["thinking"] += 1
                counts["duplicated_box_period"] += int(
                    answer.startswith(r"\boxed{") and reply["reasoning_content"].endswith("\n" + answer + ".")
                )
            else:
                counts["direct"] += 1
                counts["direct_newline_box"] += int("\n" + r"\boxed{" in answer)
        print(recipe, stats, dict(counts))


if __name__ == "__main__":
    main()
