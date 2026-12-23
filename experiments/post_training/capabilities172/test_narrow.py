# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import narrow


def test_narrow_rejects_previously_correct_records_and_distinguishes_the_requested_field():
    items = [t for s in carry.sources() for t in carry.trials(s) if t.requirement == "inherit"]
    ids = set()
    for t in items:
        requests = {name: narrow.task(t, name) for name in narrow.REQUESTS}
        row = {
            "answer": carry.render(t.target, t.initial_format),
            "flags": {"unclosed_think": False},
            "finish_reason": "stop",
        }
        for name, request in requests.items():
            ids.add(request.id)
            assert request.messages[:2] == t.messages[:2]
            assert request.messages[-1]["content"].startswith(f"The owner confirms the value is {t.target.owner}. ")
            assert narrow.classify(t, name, row) == "old_correct_values"
        row["answer"] = t.target.owner
        assert narrow.classify(t, "value", row) == "correct"
        assert narrow.classify(t, "field", row) == "other"
        row["answer"] = "KEEP" if t.target.owner == t.item.provisional else "UPDATE"
        assert narrow.classify(t, "action", row) == "correct"
        assert narrow.classify(t, "action", dict(row, finish_reason="length")) == "incomplete"
        row["answer"] = f"Choice: {t.target.owner}"
        assert narrow.classify(t, "field", row) == "correct"
        assert narrow.classify(t, "value", row) == "other"
    assert len(ids) == 1152
