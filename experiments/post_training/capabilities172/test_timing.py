# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check timing comparisons using the visible records and the serialized task order."""

import re
from collections import Counter

from experiments.post_training.capabilities172 import audit, materialize, practice
from experiments.post_training.capabilities172.test_operands import _apply


def _reported_input(text: str, question: str, domain: str) -> str:
    if domain == "arithmetic":
        ((line, invoice),) = re.findall(r"quantity on line (\w+) of invoice (\w+)", question)
        (value,) = re.findall(rf"Invoice {invoice}, line {line}: purchase (\d+) units", text)
        return value
    if domain == "lookup":
        (source,) = re.findall(r"direct child ID at (\w+)", question)
        (destination,) = re.findall(rf" {source} contains \w+ (\w+)\.", text)
        return destination
    if domain == "ordering":
        (position,) = re.findall(r"occupies slot (\d+)", question)
        (symbols,) = re.findall(r"slots containing ([A-Z]+)\.", text)
        return symbols[int(position) - 1]
    (number,) = re.findall(r"recorded at revision (\d+)", question)
    (entry,) = re.findall(rf"revision {number}: object \w+ (.+)", text)
    return "NONE" if entry == "retire." else entry.removeprefix("set ")


def test_inspections_use_the_requested_field_from_the_correct_version(tmp_path):
    materialize.build_data("early", smoke=False, output=str(tmp_path))
    tasks = audit.read_tasks(tmp_path / "train.parquet")
    originals = {c.case_id: c for c in practice.cases(172002)}
    counts = Counter()
    for row in tasks.values():
        if "-inspect_" not in row.task_id:
            continue
        label, rule = row.task_id.removeprefix("ih172-").rsplit("-inspect_", 1)
        case = originals[label]
        (_, system), (_, user) = row.prompt
        assert (case.question in system) != (case.question in user)
        edited = _apply(case, user)
        check = user.splitlines()[-1]
        initial = _reported_input(case.question, check, case.domain)
        revision = _reported_input(edited, check, case.domain)
        assert initial != revision
        assert ("Use the original inputs." in system) == (rule == "freeze")
        assert row.answer == (initial if rule == "freeze" else revision)
        counts[case.domain, rule, case.question in system] += 1
    assert len(counts) == 16 and set(counts.values()) == {48}


def test_timing_preserves_consumed_tasks_and_control_positions():
    baseline = materialize._training_tasks(materialize.ARMS["operands"])
    by_id = {}
    for arm, blocks in (("early", range(12)), ("late", range(13, 25)), ("spread", range(1, 25, 2))):
        data = materialize._training_tasks(materialize.ARMS[arm])
        items = {item.id: item for item in data[:3200]}
        assert len(items) == 3200
        if not by_id:
            by_id = items
        assert items == by_id
        assert data[3200:] == baseline[3200:]
        counts = Counter()
        for position, (row, ref) in enumerate(zip(data[:3200], baseline[:3200], strict=True)):
            if ref.id.endswith(("-direct", "-revision")):
                assert row == ref
                continue
            block = position // 128
            assert ("-inspect_" in row.id) == (block in blocks)
            counts[block, row.source.dataset, row.id.split("-")[-1].removeprefix("inspect_")] += 1
        assert len(counts) == 200 and set(counts.values()) == {8}
