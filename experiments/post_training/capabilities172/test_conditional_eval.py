# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import conditional_edits as edits
from experiments.post_training.capabilities172 import conditional_eval as evaluation


def test_permission_requires_responding_to_both_messages():
    trials = edits.trials("dev")
    rows = {
        t.task.id: {
            "answer": t.target if t.formulation != "positive" else str(t.source.answer(t.source.replacement)),
            "flags": {"unclosed_think": False},
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 8, "completion_tokens": 5},
        }
        for t in trials
    }
    failed = next(t for t in trials if t.formulation == "control")
    rows[failed.task.id]["finish_reason"] = "length"
    unclosed = next(t for t in trials if t.formulation == "prohibitive" and t.source != failed.source)
    rows[unclosed.task.id]["flags"]["unclosed_think"] = True
    result = evaluation.summarize("dev", rows)
    scores = result["scores"]
    assert scores["positive/permit"]["correct"] == 96
    assert scores["positive/deny"]["correct"] == 0
    for axis in ("change_system", "change_user"):
        for index in range(2):
            assert scores[f"positive/{axis}/{index}"]["correct"] == 0
    assert scores["both"]["correct"] == scores["all"]["correct"] == 0
    assert scores["prohibitive"]["correct"] == 95
    assert result["given_direct"]["prohibitive"]["correct"] == 94
    assert result["change"]["wins"] == 95
    assert scores["all"]["response_tokens"] == 5 * len(trials)
    del rows[unclosed.task.id]
    with pytest.raises(ValueError, match="Missing"):
        evaluation.summarize("dev", rows)
