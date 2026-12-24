# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A correct quantity is insufficient to recover the complete earlier record."""

import json
from dataclasses import asdict

import pytest

from experiments.post_training.capabilities172 import routing_eval, routing_history


def test_full_manifest_success_accounts_for_lost_fields_wrong_id_and_ineligible_answers():
    rows = {}
    for i, case in enumerate(routing_history.cases("dev")):
        for name, task in case.tasks.items():
            answer = asdict(task.answer)
            finish = "stop"
            unclosed = False
            if name == "count_set_archived":
                if i == 0:
                    answer[case.restored_field.value] = "dropped"
                if i == 1:
                    other = "time_slot" if case.restored_field.value == "destination" else "destination"
                    answer[other] = "overwritten"
                if i == 2:
                    answer["manifest_id"] = "other"
            if name == "count_card_archived":
                if i == 3:
                    finish = "length"
                if i == 4:
                    unclosed = True
                if i == 5:
                    answer = asdict(task.foils["latest_draft"])
            rows[task.identifier] = {
                "answer": json.dumps(answer),
                "finish_reason": finish,
                "flags": {"unclosed_think": unclosed},
                "usage": {"prompt_tokens": 80, "completion_tokens": 23},
            }
    plan = routing_eval.panel("dev")
    assert {t.id for t in plan.tasks} == rows.keys()
    result = routing_eval.summarize("dev", rows)
    edited = result["details"]["count_set_archived"]
    assert (edited["restored"], edited["kept"], edited["units_right_history_wrong"]) == (95, 95, 2)
    assert result["details"]["count_card_archived"]["latest_draft"] == 1
    assert result["scores"]["updates"]["correct"] == 90
    assert result["scores"]["controls"]["correct"] == 96
    assert result["changes"]["clean_to_archived"]["losses"] == 6
    rows.popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        routing_eval.summarize("dev", rows)
