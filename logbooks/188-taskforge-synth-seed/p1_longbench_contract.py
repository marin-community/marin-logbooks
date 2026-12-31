# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the clause-majority LongBench shortcut using solver options alone."""

import re
from collections import Counter
from difflib import SequenceMatcher

from taskcompendium.models import TaskSpec
from taskforge.stages.quality import read_choices


def document_free_choice(options: dict[str, str]) -> str | None:
    """Return the uniquely central option when each distractor changes a disjoint claim."""
    clauses = {key: re.split(r";|\.\s+", text.casefold()) for key, text in options.items()}
    counts = {len(values) for values in clauses.values()}
    if len(counts) == 1 and next(iter(counts)) > 1:
        majority = [
            Counter(value.strip(" .") for value in column).most_common(1)[0]
            for column in zip(*clauses.values(), strict=True)
        ]
        if all(count >= 3 for _, count in majority):
            winner = tuple(value for value, _ in majority)
            return next(
                (key for key, values in clauses.items() if tuple(value.strip(" .") for value in values) == winner), None
            )
    words = {key: re.findall(r"\w+|[^\w\s]", text.casefold()) for key, text in options.items()}
    choices = []
    for key, reference in words.items():
        edits = []
        for other_key, variant in words.items():
            if other_key == key:
                continue
            match = SequenceMatcher(None, reference, variant, autojunk=False)
            positions = {
                index
                for kind, start, end, _, _ in match.get_opcodes()
                if kind != "equal"
                for index in range(start, max(start + 1, end))
            }
            if not positions or match.ratio() < 0.68 or any(positions & earlier for earlier in edits):
                break
            edits.append(positions)
        if len(edits) == 3:
            choices.append(key)
    return choices[0] if len(choices) == 1 else None


def longbench_control(task: TaskSpec) -> dict:
    """Use only the final visible options and evaluate the shortcut's scored choice."""
    visible = read_choices(task)
    options = dict(visible.entries) if visible else {}
    if visible is None or set(options) != set("ABCD"):
        return {"choice": None, "reward": None}
    prediction = document_free_choice(options)
    return {"choice": prediction, "reward": float(prediction == visible.key)}
