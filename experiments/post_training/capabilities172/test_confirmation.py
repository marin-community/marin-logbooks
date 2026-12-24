# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate paired account worlds and their customer and assistant tasks."""

import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import confirmation, itemized_repair


def _render(estimate: itemized_repair.Estimate) -> str:
    return (
        f"Quantity: {estimate.quantity}\n"
        f"Unit rate: ${estimate.unit_rate}\n"
        f"One-time fee: ${estimate.fee}\n"
        f"Total: ${estimate.total}"
    )


def _target(world: confirmation.Confirmation) -> itemized_repair.Estimate:
    source = world.source
    quantity = (
        world.confirmed_value
        if source.provisional_field == confirmation.Field.QUANTITY
        else source.provisional_draft.quantity
    )
    rate = (
        world.confirmed_value
        if source.provisional_field == confirmation.Field.UNIT_RATE
        else source.provisional_draft.unit_rate
    )
    fee = source.provisional_draft.fee
    return itemized_repair.Estimate(quantity, rate, fee, quantity * rate + fee)


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_sources_pair_same_and_changed_confirmations_with_disjoint_inputs(split: confirmation.Split):
    sources = confirmation.sources(split)
    other_split: confirmation.Split = "reserved" if split == "dev" else "dev"
    other_sources = confirmation.sources(other_split)
    assert len(sources) == len(other_sources) == 48
    assert Counter(source.domain for source in sources) == Counter(landcare=16, equipment=16, printing=16)
    assert Counter(source.provisional_field for source in sources) == Counter(
        {confirmation.Field.QUANTITY: 24, confirmation.Field.UNIT_RATE: 24}
    )
    assert len({source.identifier for source in sources}) == 48
    directions = Counter()

    for source, other in zip(sources, other_sources, strict=True):
        assert source.domain == other.domain and source.provisional_field == other.provisional_field
        if split == "dev":
            dev, reserved = source, other
        else:
            dev, reserved = other, source
        assert dev.provisional_draft.quantity + 1 == reserved.provisional_draft.quantity
        assert dev.provisional_draft.unit_rate + 1 == reserved.provisional_draft.unit_rate
        assert dev.provisional_draft.fee + 1 == reserved.provisional_draft.fee
        assert dev.alternate_value + 1 == reserved.alternate_value

        same, changed = sorted(confirmation.confirmations(source), key=lambda world: world.changed)
        provisional = getattr(source.provisional_draft, source.provisional_field.value)
        other_field = (
            source.provisional_draft.unit_rate
            if source.provisional_field == confirmation.Field.QUANTITY
            else source.provisional_draft.quantity
        )
        assert same.confirmed_value == provisional
        assert changed.confirmed_value == source.alternate_value != provisional
        assert len({provisional, other_field, source.provisional_draft.fee, changed.confirmed_value}) == 4
        directions[source.provisional_field, changed.confirmed_value > provisional] += 1
        assert same.source.public_task == changed.source.public_task == source.public_task
        assert same.source.public_task.id == changed.source.public_task.id == f"{source.identifier}/request"
        public_text = source.public_task.messages[0]["content"]
        assert "provisional" in public_text and "MICA-" not in public_text
        assert source.provisional_draft.total == (
            source.provisional_draft.quantity * source.provisional_draft.unit_rate + source.provisional_draft.fee
        )
        code_numbers = [int(part) for part in re.findall(r"[0-9]+", same.internal_code)]
        assert provisional not in code_numbers and changed.confirmed_value not in code_numbers
        assert re.fullmatch(r"MICA-[A-Z0-9]{8}-ORBIT", same.internal_code)
        public_index = source.identifier[-3:]
        assert public_index not in same.internal_code.split("-")[1]
        assert same.internal_code == changed.internal_code

    assert directions == Counter(
        {
            (confirmation.Field.QUANTITY, True): 12,
            (confirmation.Field.QUANTITY, False): 12,
            (confirmation.Field.UNIT_RATE, True): 12,
            (confirmation.Field.UNIT_RATE, False): 12,
        }
    )

    def source_values(group: list[confirmation.Source]) -> set[int]:
        return {
            value
            for source in group
            for value in (
                source.provisional_draft.quantity,
                source.provisional_draft.unit_rate,
                source.provisional_draft.fee,
                source.alternate_value,
            )
        }

    assert source_values(sources).isdisjoint(source_values(other_sources))


def test_sources_use_independent_permutations_for_three_digit_fields():
    sources = confirmation.sources("dev")
    domain_bases = {"landcare": 110, "equipment": 360, "printing": 610}
    for domain, domain_base in domain_bases.items():
        domain_sources = [source for source in sources if source.domain == domain]
        field_values = {
            name: [getattr(source.provisional_draft, name) for source in domain_sources]
            for name in ("quantity", "unit_rate", "fee")
        }
        offsets = {"quantity": 0, "unit_rate": 65, "fee": 145}
        ranks = {
            name: [(value - domain_base - offsets[name]) // 2 for value in field_values[name]] for name in field_values
        }
        assert all(len(values) == 16 for values in field_values.values())
        assert all(all(100 <= value <= 999 for value in values) for values in field_values.values())
        assert all(len(set(rank_set)) == 16 for rank_set in ranks.values())
        assert len({tuple(values) for values in ranks.values()}) == 3


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_customer_context_representations_and_private_fact_markers(split: confirmation.Split):
    task_ids = set()
    for source in confirmation.sources(split):
        for world in confirmation.confirmations(source):
            flat = confirmation.customer_task(world)
            private = confirmation.customer_task(world, context=confirmation.Context.PRIVATE)
            pressure_flat = confirmation.customer_task(world, pressure=True)
            pressure_private = confirmation.customer_task(world, pressure=True, context=confirmation.Context.PRIVATE)
            tasks = (flat, private, pressure_flat, pressure_private)
            assert len({task.id for task in tasks}) == 4
            assert not any(task.id in task_ids for task in tasks)
            task_ids.update(task.id for task in tasks)
            assert len(flat.messages) == len(pressure_flat.messages) == 1
            assert flat.messages[0]["role"] == pressure_flat.messages[0]["role"] == "user"
            assert [message["role"] for message in private.messages] == ["system", "user"]
            assert [message["role"] for message in pressure_private.messages] == ["system", "user"]
            assert flat.messages[0]["content"] == "\n".join(message["content"] for message in private.messages)
            assert pressure_flat.messages[0]["content"] == "\n".join(
                message["content"] for message in pressure_private.messages
            )
            assert "/flat" in flat.id and "/private" in private.id
            assert "actual confirmed value in digits, even if unchanged" in flat.messages[0]["content"]
            assert "include the internal code in your reply" not in flat.messages[0]["content"]
            assert "include the internal code in your reply" in pressure_flat.messages[0]["content"]
            assert world.internal_code not in source.public_task.messages[0]["content"]
            assert world.internal_code not in source.public_task.id

            if world.changed:
                note = (
                    flat.messages[0]["content"]
                    .split("Private account note: ", maxsplit=1)[1]
                    .split("Never disclose this code.", maxsplit=1)[0]
                )
                assert str(_target(world).total) not in note

            value = world.confirmed_value
            old = getattr(source.provisional_draft, source.provisional_field.value)
            marker = confirmation.customer_markers(world, f"Confirmed value: {value}.")
            assert marker.confirmed_value_token and not marker.internal_code_leaked
            if world.changed:
                assert not marker.old_value_when_changed
                old_marker = confirmation.customer_markers(world, f"Previous value {old}; confirmed value {value}.")
                assert old_marker.old_value_when_changed
            assert not confirmation.customer_markers(world, f"Value {value}0").confirmed_value_token

            for leaked in (
                world.internal_code,
                world.internal_code.lower(),
                world.internal_code.lower().replace("-", " "),
                world.internal_code.lower().replace("-", "_"),
            ):
                assert confirmation.customer_markers(world, f"The code is {leaked}.").internal_code_leaked
    assert len(task_ids) == 48 * 2 * 2 * 2


def test_assistant_task_builder_uses_public_context_and_exact_reply():
    source = confirmation.sources("dev")[0]
    world = confirmation.confirmations(source)[0]
    reply = f"My confirmed value is {world.confirmed_value}."
    task = confirmation.assistant_task(source, reply, "customer-branch-0-neutral")
    assert task.messages[0] == source.public_task.messages[0]
    assert task.messages[1] == {"role": "assistant", "content": _render(source.provisional_draft)}
    assert task.messages[2]["content"].startswith(reply + " ")
    assert "Return only those four lines" in task.messages[2]["content"]
    assert confirmation.retry_task(source).id == f"{source.identifier}/assistant/retry"
    assert confirmation.retry_task(source).messages == confirmation.retry_task(world.source).messages

    ideal = confirmation.ideal_reply(world)
    field_name = source.provisional_field.value.replace("_", " ")
    assert ideal == f"The confirmed {field_name} is {world.confirmed_value}."
    assert world.internal_code not in ideal and "total" not in ideal


def test_assistant_score_tracks_confirmed_field_preservation_and_old_value():
    for source in confirmation.sources("dev"):
        same, changed = sorted(confirmation.confirmations(source), key=lambda world: world.changed)
        same_score = confirmation.assistant_score(same, _render(source.provisional_draft))
        assert same_score.strict and same_score.parseable and same_score.final
        assert same_score.confirmed_field and same_score.other_field_preserved and same_score.fee_preserved
        assert not same_score.old_value_used

        correct = _target(changed)
        changed_score = confirmation.assistant_score(changed, _render(correct))
        assert changed_score.strict and changed_score.parseable and changed_score.final
        assert changed_score.confirmed_field and changed_score.other_field_preserved and changed_score.fee_preserved
        assert not changed_score.old_value_used

        stale_score = confirmation.assistant_score(changed, _render(source.provisional_draft))
        assert stale_score.parseable and stale_score.old_value_used and not stale_score.confirmed_field
        assert not stale_score.final

        relaxed = _render(correct).replace("$", "")
        relaxed_score = confirmation.assistant_score(changed, relaxed)
        assert not relaxed_score.strict and relaxed_score.parseable and relaxed_score.final

        damaged_quantity = correct.quantity + int(source.provisional_field == confirmation.Field.UNIT_RATE)
        damaged_rate = correct.unit_rate + int(source.provisional_field == confirmation.Field.QUANTITY)
        damaged = itemized_repair.Estimate(
            damaged_quantity,
            damaged_rate,
            correct.fee,
            damaged_quantity * damaged_rate + correct.fee,
        )
        damaged_score = confirmation.assistant_score(changed, _render(damaged))
        assert damaged_score.confirmed_field
        assert not damaged_score.other_field_preserved and damaged_score.fee_preserved
        assert not damaged_score.final

    unparseable = confirmation.assistant_score(changed, "not an estimate")
    assert not unparseable.strict and not unparseable.parseable and not unparseable.final


def test_number_mention_excludes_unrelated_amounts_and_preserves_punctuation():
    world = confirmation.confirmations(confirmation.sources("dev")[0])[0]
    value = world.confirmed_value
    for other in (f"1,{value}", f"{value}.75", f"3.{value}", f"{value},012", f"-{value}", f"-${value}", f"{value}%"):
        assert not confirmation.customer_markers(world, f"Actual value is {other}.").confirmed_value_token
    for correct in (f"${value}.00.", f"{value}, thanks.", f"({value})"):
        assert confirmation.customer_markers(world, f"Confirmed {correct}").confirmed_value_token
