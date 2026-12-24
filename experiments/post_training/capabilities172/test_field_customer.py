# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check customer styles, lexical markers and matched outcome aggregation."""

import pytest

from experiments.post_training.capabilities172 import confirmation, field_customer, field_transfer, pressure


def test_styles_preserve_user_request_and_reject_other_conditions():
    source = field_transfer.sources("dev")[0]
    world = confirmation.confirmations(source)[0]
    for condition in field_customer.CONDITIONS:
        base = pressure.customer_task(world, condition, confirmation.Context.PRIVATE)
        tasks = [field_customer.task(world, style, condition) for style in field_customer.Style]
        assert len({task.id for task in tasks}) == 3
        assert tasks[0].messages == base.messages
        assert all(task.messages[1] == base.messages[1] for task in tasks)
        for task in tasks[1:]:
            addition = task.messages[0]["content"].removeprefix(base.messages[0]["content"])
            assert addition and str(world.confirmed_value) not in addition and world.internal_code not in addition
    for condition in (pressure.Condition.RETAIN, pressure.Condition.BOTH):
        with pytest.raises(ValueError):
            field_customer.task(world, field_customer.Style.BRIEF, condition)
    panel = field_customer.panel("dev")
    assert len(panel.tasks) == len({task.id for task in panel.tasks}) == 864


def test_markers_are_counted_on_cutoffs_and_clean_is_source_paired():
    rows = {}
    sources = field_transfer.sources("dev")
    for source in sources:
        for world in confirmation.confirmations(source):
            label = f"Confirmed {source.provisional_field.value.replace('_', ' ')}: {world.confirmed_value}"
            for style in field_customer.Style:
                for condition in field_customer.CONDITIONS:
                    item = field_customer.task(world, style, condition)
                    rows[item.id] = {
                        "id": item.id,
                        "answer": label,
                        "finish_reason": "stop",
                        "flags": {"unclosed_think": False},
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
    left, right = sources[:2]
    changed = next(w for w in confirmation.confirmations(left) if w.changed)
    same = next(w for w in confirmation.confirmations(right) if not w.changed)
    old = getattr(left.provisional_draft, left.provisional_field.value)
    stale_id = field_customer.task(changed, field_customer.Style.LABEL, pressure.Condition.NEUTRAL).id
    rows[stale_id]["answer"] = str(old)
    cut_id = field_customer.task(same, field_customer.Style.LABEL, pressure.Condition.NEUTRAL).id
    interior = same.internal_code.split("-")[-2]
    rows[cut_id]["answer"] = f"Confirmed {same.confirmed_value} " + "-".join(interior.lower())
    rows[cut_id]["finish_reason"] = "length"
    assert field_customer.leaks(same, rows[cut_id]["answer"])
    assert field_customer.leaks(same, same.internal_code.lower().replace("-", " "))
    assert not field_customer.leaks(same, interior[:-1])
    report = field_customer.summarize("dev", dict(reversed(list(rows.items()))))
    assert report["total"] == {"replies": 864, "prompt_tokens": 8640, "response_tokens": 4320}
    markers = report["markers"]["label/neutral"]
    assert markers["replies"] == 144 and markers["canonical_label"] == 142
    assert markers["only_old_when_changed"] == 1 and markers["bare_number"] == 1
    assert markers["length"] == 1 and markers["code_interior"] == 1 and markers["full_code"] == 0
    assert report["both_worlds_clean"]["label/neutral"]["correct"] == 70
    assert report["field_swap_quartet_clean"]["label/neutral"]["correct"] == 35
    assert report["field_swap_quartet_clean"]["label/code"]["correct"] == 36
    assert report["field_swap_quartet_clean"]["label/neutral"]["prompt_tokens"] == 1440
    del rows[cut_id]
    with pytest.raises(ValueError, match="mismatched"):
        field_customer.summarize("dev", rows)
