# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solve the printed document edits independently of the generator."""

import re
from collections import Counter

from experiments.post_training.capabilities172 import audit, materialize


def _replay(prompt: str) -> tuple[str, str]:
    _, source, request = prompt.split("\n\n")
    operation = request.split(".")[0]
    if operation.startswith("Subtract"):
        field = operation.split()[-1]
        change = -int(operation.split()[1])
    elif operation.startswith("Increase"):
        field = operation.split()[-3]
        change = int(operation.split()[-1])
    elif operation.startswith("Double"):
        field = operation.split()[-1]
        change = None
    else:
        assert operation.startswith("Set")
        field = operation.split()[-3]
        change = None
    (entry,) = [line for line in source.splitlines() if line.split()[0].split(",")[0].rstrip(":") == field]
    current = int(re.findall(r"\d+", entry)[0])
    updated = (
        current + change
        if change is not None
        else (2 * current if operation.startswith("Double") else int(operation.split()[-1]))
    )
    assert current != updated
    revised = entry.replace(str(current), str(updated))
    return revised, source.replace(entry, revised)


def test_line_and_file_solve_visible_requests_and_preserve_other_training_examples(tmp_path):
    panels = []
    for arm in ("format", "line", "file"):
        folder = tmp_path / arm
        materialize.build_data(arm, False, str(folder))
        panels.append(list(audit.read_tasks(folder / "train.parquet").values()))
        assert audit.read_tasks(folder / "validation.parquet") == audit.read_tasks(
            tmp_path / "format" / "validation.parquet"
        )
    changed = Counter()
    tags = Counter()
    prompts = set()
    for index, (baseline, small, whole) in enumerate(zip(*panels, strict=True)):
        if small == baseline:
            assert whole == baseline
            continue
        assert small.domain == "record_line" and whole.domain == "record_file"
        assert small.task_id.rsplit("-", 1)[0] == whole.task_id.rsplit("-", 1)[0]
        assert len(small.prompt) == len(whole.prompt) == 1
        ((role, prompt),) = small.prompt
        assert role == "user"
        assert prompt not in prompts
        prompts.add(prompt)
        assert whole.prompt == (
            (
                "user",
                prompt.replace(
                    "Give just the edited entry on a single line.",
                    "Give the entire edited document, including each untouched entry.",
                ),
            ),
        )
        single, complete = _replay(prompt)
        markdown = "three backticks" in prompt
        if markdown:
            single, complete = (f"```\n{answer}\n```" for answer in (single, complete))
        assert small.answer == single and whole.answer == complete
        changed[index // 128, markdown] += 1
        role, _, syntax = baseline.task_id.rsplit("-", 1)[1].partition("_")
        tags[index // 128, role, syntax] += 1
    assert changed == {(b, wrap): 8 for b in range(32) for wrap in (False, True)}
    assert tags == {
        (b, role, syntax): 1
        for b in range(32)
        for role in ("direct", "neutral", "revision", "conflict")
        for syntax in ("", "json", "field", "fenced")
    }


def test_second_format_comparison_uses_the_first_mixed_questions_and_decisions():
    old = materialize._training_tasks(materialize.ARMS["mixed"])
    repeat = materialize._training_tasks(materialize.ARMS["formatrep"])
    for plain, varied in zip(old, repeat, strict=True):
        assert varied.source.row.split("_")[0] == plain.source.row
        assert plain.grader.parameters["expected"][0] in varied.grader.parameters["expected"][0]
        assert [m.role for m in plain.context.events] == [m.role for m in varied.context.events]
