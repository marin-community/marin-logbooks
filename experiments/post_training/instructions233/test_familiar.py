# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import familiar


def test_paraphrase_keeps_names_and_other_rules_in_place():
    assert (
        familiar.paraphrase(
            "Apply withdrawals. Allow type changes only to these entries: neon, sky. Preserve the price."
        )
        == "Apply withdrawals. The requester may revise data types only for neon, sky. Preserve the price."
    )


def test_type_error_fails_one_whole_order_without_changing_digit_credit():
    cases = [c for c in familiar.panel() if c.task.id.startswith("direct/original/")][:16]
    rows = {
        c.task.id: dict(
            answer=json.dumps(c.target),
            flags={"unclosed_think": False},
            finish_reason="stop",
            usage={"completion_tokens": 20},
        )
        for c in cases
    }
    first = cases[0]
    target = first.target.copy()
    key = next(iter(target))
    target[key] = int(target[key]) if isinstance(target[key], str) else str(target[key])
    rows[first.task.id]["answer"] = json.dumps(target)
    assert familiar.report(cases, rows) == dict(orders=2, replies=15, joint=1, typed=1, content=2, tokens=320)
