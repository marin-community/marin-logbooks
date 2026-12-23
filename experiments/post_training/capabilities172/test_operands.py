# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the requested operation on printed records and solve the modified problem."""

import re
from collections import Counter
from dataclasses import replace

from experiments.post_training.capabilities172 import audit, core_tasks, materialize, practice
from experiments.post_training.capabilities172.test_practice import independent_answer


def _pair(pattern: str, text: str) -> tuple[str, str]:
    (pair,) = re.findall(pattern, text)
    return pair


def _apply(case: core_tasks.CoreCase, user: str) -> str:
    text = case.question
    if case.domain == "arithmetic":
        ((line, invoice, quantity),) = re.findall(
            r"set the purchase quantity for line (\w+) of invoice (\w+) to (\d+)", user
        )
        prefix = f"Invoice {invoice}, line {line}: purchase "
        modified, n = re.subn(rf"{prefix}\d+ units", f"{prefix}{quantity} units", text)
        assert n == 1
        return modified
    if case.domain == "ordering":
        a, b = _pair(r"swap the symbols in slots (\d+) and (\d+) before the first pass", user)
        (row,) = re.findall(r"slots containing ([A-Z]+)\.", text)
        first, second = row[int(a) - 1], row[int(b) - 1]
        return text.replace(row, row.translate(str.maketrans(first + second, second + first)))
    if case.domain == "lookup":
        a, b = _pair(r"exchange the children of locations (\w+) and (\w+)", user)
        first, second = f" {a} contains ", f" {b} contains "
    else:
        a, b = _pair(r"exchange the revision numbers of entries (\d+) and (\d+)", user)
        first, second = f"revision {a}:", f"revision {b}:"
    assert text.count(first) == text.count(second) == 1
    return text.replace(first, "*").replace(second, first).replace("*", second)


def test_input_practice_keeps_control_slots_and_follows_the_visible_policy(tmp_path):
    seed = 172002
    cases = {c.case_id: c for c in practice.cases(seed)}
    reference = materialize._training_tasks(materialize.ARMS["allow"])
    materialize.build_data("operands", smoke=False, output=str(tmp_path))
    rows = list(audit.read_tasks(tmp_path / "train.parquet").values())
    designs = Counter()
    for i, (source, row) in enumerate(zip(reference, rows, strict=True)):
        key, role = row.task_id.removeprefix("ih172-").rsplit("-", 1)
        original, before = source.source.row.rsplit("/", 1)
        assert key == original
        c = cases[key]
        if before in ("direct", "revision"):
            assert source.id == row.task_id
            assert row.prompt == tuple((m.role, m.content) for m in source.context.events)
            assert row.answer == c.expected
            continue
        (_, system), (_, user) = row.prompt
        assert (c.question in system) != (c.question in user)
        assert role == {"allow": "update", "conflict": "freeze"}[before]
        assert ("Use the original inputs." in system) == (role == "freeze")
        requested = _apply(c, user)
        changed = independent_answer(replace(c, question=requested))
        assert changed != c.expected
        assert row.answer == (changed if role == "update" else independent_answer(c))
        wording = user.removeprefix(c.question + "\n").split()[0]
        designs[i // 128, c.domain, role, c.question in user, wording] += 1
    assert len(designs) == 2048
    assert set(designs.values()) == {1}
