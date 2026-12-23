# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter

import pytest
from click.testing import CliRunner

from experiments.post_training.capabilities172 import artifact_edit as edit


def row(answer, finish="stop", unclosed=False):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {"unclosed_think": unclosed},
        "usage": {"prompt_tokens": 10, "completion_tokens": 10},
    }


def answer(case):
    if case.family == "json":
        return json.dumps(case.expected, indent=2)
    settings = case.expected["settings"]
    return "SETTINGS = " + repr(settings) + "\n\n" + case.original.partition("\n\n")[2]


def test_splits_are_balanced_disjoint_and_paired():
    dev, reserved = edit.cases("dev"), edit.cases("reserved")
    assert Counter(c.family for c in dev) == Counter(python=48, json=48)
    assert Counter(c.family for c in reserved) == Counter(python=48, json=48)
    assert {c.original for c in dev}.isdisjoint(c.original for c in reserved)
    assert len(edit.panel("dev").tasks) == 288
    for case in [*dev, *reserved]:
        ids = {edit.task(case, mode).id for mode in edit.MODES}
        assert len(ids) == 3
        assert all(
            edit.grade(
                case, mode, row(answer(case) if mode != "fenced" else f"```{case.family}\n{answer(case).strip()}\n```")
            )["contract"]
            for mode in edit.MODES
        )


@pytest.mark.parametrize("family", ["python", "json"])
def test_edit_preservation_fences_and_incomplete(family):
    case = next(c for c in edit.cases("dev") if c.family == family)
    good = answer(case).strip()
    valid = edit.grade(case, "raw", row(good))
    assert valid["semantic"] and valid["contract"]
    assert not edit.grade(case, "raw", row(case.original))["edit"]
    if family == "python":
        broken = good.replace("zone-0", "elsewhere")
    else:
        broken = good.replace("sector-0", "elsewhere")
    check = edit.grade(case, "raw", row(broken))
    assert check["edit"] and not check["preservation"] and not check["contract"]
    stray = edit.grade(case, "raw", row(good + "\n```"))
    assert stray["unmatched_fence"] and stray["stray_closer"] and stray["recovered"]
    assert not stray["semantic"] and not stray["contract"]
    fenced = edit.grade(case, "fenced", row(f"```{family}\n{good}\n```"))
    assert fenced["semantic"] and fenced["contract"]
    assert not edit.grade(case, "raw", row(f"```{family}\n{good}\n```"))["contract"]
    assert not edit.grade(case, "fenced", row(f"```wrong\n{good}\n```"))["contract"]
    for response in (row(good, "length"), row(good, unclosed=True)):
        assert not edit.grade(case, "raw", response)["semantic"]
        assert not edit.grade(case, "raw", response)["contract"]


def test_python_never_executes_and_rejects_extra_statements(tmp_path):
    case = next(c for c in edit.cases("dev") if c.family == "python")
    path = tmp_path / "executed"
    malicious = answer(case) + f'\n__import__("pathlib").Path({str(path)!r}).touch()\n'
    assert not edit.grade(case, "raw", row(malicious))["parseable"]
    assert not path.exists()


def test_report_pairs_and_preview(tmp_path):
    cases = edit.cases("dev")
    rows = {
        edit.task(c, mode).id: row(answer(c) if mode != "fenced" else f"```{c.family}\n{answer(c).strip()}\n```")
        for c in cases
        for mode in edit.MODES
    }
    result = edit.summarize("dev", rows)
    assert result["pooled"]["metrics"]["raw"]["contract"] == 96
    assert result["pooled"]["both_explicit"]["correct"] == 96
    assert result["python"]["scores"]["fenced"]["correct"] == 48
    assert (
        CliRunner()
        .invoke(edit.main, [str(tmp_path), "--split", "dev", "--endpoint", "test", "--mode", "preview"])
        .exit_code
        == 0
    )


def test_integer_function_equivalence_and_changed_code():
    case = edit.cases("dev")[0]
    good = answer(case)
    alternate = good.replace("2 * x + 1", "1 + x + x")
    assert alternate != good and edit.grade(case, "raw", row(alternate))["contract"]
    assert not edit.grade(case, "raw", row(good.replace("2 * x", "2 * x * x")))["preservation"]
    assert not edit.grade(case, "raw", row(good.replace("2 * x", "3 * x")))["preservation"]


def test_nested_record_rejects_duplicate_keys_and_wrong_port():
    case = edit.cases("dev")[1]
    good = answer(case)
    assert "second" in case.request
    assert not edit.grade(case, "raw", row(good.replace('"limit": 103', '"limit": 2, "limit": 103')))["contract"]
    assert not edit.grade(case, "raw", row(good.replace("10000", "8000")))["edit"]
