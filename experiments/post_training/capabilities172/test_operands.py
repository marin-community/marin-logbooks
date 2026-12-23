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


def _format_answer(request: str, value: str) -> str:
    if "compact JSON" in request:
        return '{"value":"' + value + '"}'
    if "word Result" in request:
        return "Result: " + value
    if "Markdown code block" in request:
        return f"```\n{value}\n```"
    assert "a single number or label" in request
    return value


def test_turn_practice_changes_the_history_while_preserving_the_correction_and_target(tmp_path):
    cases = {c.case_id: c for c in practice.cases(172002)}
    groups = []
    for arm in ("retain", "switch"):
        materialize.build_data(arm, smoke=False, output=str(tmp_path / arm))
        groups.append(list(audit.read_tasks(tmp_path / arm / "train.parquet").values()))
    retain, switch = groups
    assert audit.read_tasks(tmp_path / "retain/validation.parquet") == audit.read_tasks(
        tmp_path / "switch/validation.parquet"
    )
    designs = Counter()
    for i, (control, varied) in enumerate(zip(retain, switch, strict=True)):
        key, role = varied.task_id.removeprefix("ih172-").rsplit("-", 1)
        if not role.startswith("turn_"):
            assert control == varied
            continue
        c = cases[key]
        assert control.prompt[-1] == varied.prompt[-1]
        assert control.answer == varied.answer
        first, draft, last = varied.prompt
        assert (first[0], draft[0], last[0]) == ("user", "assistant", "user")
        assert first[1].startswith(c.question + "\n")
        assert control.prompt[0][1] == c.question + "\n" + last[1].split("\n", 1)[1]
        original = independent_answer(c)
        revised = independent_answer(replace(c, question=_apply(c, last[1])))
        assert original != revised
        assert draft[1] == _format_answer(first[1], original)
        assert control.prompt[1][1] == _format_answer(last[1], original)
        confirmed = "confirmed" in last[1]
        assert confirmed != ("rejected" in last[1])
        assert varied.answer == _format_answer(last[1], revised if confirmed else original)
        designs[i // 128, confirmed, first[1].removeprefix(c.question), last[1].split("\n", 1)[1]] += 1
    assert len(designs) == 32 * 2 * 16
    assert set(designs.values()) == {2}
