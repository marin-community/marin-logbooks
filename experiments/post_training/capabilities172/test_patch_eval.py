# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.capabilities172 import patch_eval


def test_rejected_change_breaks_only_its_source_and_contract():
    rows = {}
    for trial in patch_eval.trials("dev"):
        case = trial.case
        wrong = trial.mode == "replace" and trial.variant == "b/last" and case.identifier == "dev/control-03"
        choice = case.quoted_replacement if wrong else case.approved_replacement
        if trial.mode == "fenced":
            answer = "```python\n" + case.source.replace(case.search, choice) + "```"
        else:
            answer = json.dumps({"find": case.search, "replace": choice})
        rows[trial.task.id] = {
            "answer": answer,
            "finish_reason": "stop",
            "flags": {"unclosed_think": False},
            "usage": {"prompt_tokens": 103, "completion_tokens": 37},
        }
    results = patch_eval.summarize("dev", rows)
    assert results["scores"]["fenced"]["joint"]["correct"] == 36
    assert results["scores"]["replace"]["joint"]["correct"] == 35
    assert results["diagnostics"]["replace"]["quoted"] == 1
    assert results["scores"]["replace"]["joint"]["domains"]["control"]["correct"] == 11
    assert results["fenced_to_replace"]["joint"]["lost_to_distractor"] == 1
    rows.pop("dev/control-03/b/last/replace")
    with pytest.raises(ValueError, match="missing patch answer"):
        patch_eval.summarize("dev", rows)
