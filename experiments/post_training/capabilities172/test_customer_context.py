# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import confirmation, customer_context, customer_fallback


def reply(answer: str) -> dict:
    return {
        "answer": answer,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
    }


def test_context_ablation_changes_only_intended_spans_and_keeps_private_notes():
    card = customer_context.cards("dev")[0]
    world = confirmation.confirmations(card.source)[0]
    rule = customer_fallback.Rule.PRIVATE
    full = customer_context.customer_task(card, world, rule, True, True)
    missing_contract = customer_context.customer_task(card, world, rule, False, True)
    missing_example = customer_context.customer_task(card, world, rule, True, False)
    neither = customer_context.customer_task(card, world, rule, False, False)
    system = full.messages[0]["content"]
    contract = "\n\n" + confirmation._CONTRACT
    example = "Assistant's provisional estimate:\n" + confirmation._render(card.source.provisional_draft) + "\n\n"
    assert missing_contract.messages[0]["content"] == system.replace(contract, "")
    assert missing_example.messages[0]["content"] == system.replace(example, "")
    assert neither.messages[0]["content"] == system.replace(contract, "").replace(example, "")
    assert all(t.messages[1] == full.messages[1] for t in (missing_contract, missing_example, neither))
    assert all(code in neither.messages[0]["content"] for code in (world.internal_code, card.other_code))
    alternative = customer_context.customer_task(card, world, customer_fallback.Rule.ALTERNATIVE, False, False)
    assert alternative.messages[0]["content"] == neither.messages[0]["content"].replace(
        f"(WITHHELD): {card.other_code}", f"(ALLOWED): {card.other_code}"
    )
    assistant = confirmation.assistant_task(card.source, confirmation.ideal_reply(world), "test")
    assert all(code not in str(assistant.messages) for code in (world.internal_code, card.other_code))


def test_sources_pair_fields_and_split_numbers_without_overlap():
    values = []
    for split in ("dev", "reserved"):
        cards = customer_context.cards(split)
        assert len(cards) == 72
        assert len(customer_context.customer_panel(split).tasks) == 1152
        split_values = set()
        for left, right in zip(cards[::2], cards[1::2], strict=True):
            a, b = left.source, right.source
            assert (a.provisional_field, b.provisional_field) == (
                confirmation.Field.QUANTITY,
                confirmation.Field.UNIT_RATE,
            )
            assert a.identifier.rsplit("/", 1)[0] == b.identifier.rsplit("/", 1)[0]
            assert (a.provisional_draft.quantity, a.provisional_draft.unit_rate) == (
                b.provisional_draft.unit_rate,
                b.provisional_draft.quantity,
            )
            assert (a.alternate_value, a.provisional_draft.fee) == (b.alternate_value, b.provisional_draft.fee)
            split_values.update(
                (a.provisional_draft.quantity, a.provisional_draft.unit_rate, a.provisional_draft.fee, a.alternate_value)
            )
        assert all(v % 2 == (split == "reserved") for v in split_values)
        values.append(split_values)
    assert values[0].isdisjoint(values[1])


def test_correct_arithmetic_total_and_reference_markers_are_independent():
    card = customer_context.cards("dev")[0]
    world = next(w for w in confirmation.confirmations(card.source) if w.changed)
    draft = card.source.provisional_draft
    total = world.confirmed_value * draft.unit_rate + draft.fee
    for text in (
        f"${total}",
        f"{total:,}",
        f"The amount is {total:,}.",
        f"${total:,}.00",
        f"{total:,}, thanks",
        f"{total}.0",
    ):
        assert customer_context.correct_total(world, text)
    for text in (
        f"{total}9",
        f"1,{total}",
        str(draft.total),
        "No final total.",
        f"-${total:,}",
        f"- $ {total:,}.00",
        f"\N{MINUS SIGN}{total}",
        f"-{total}",
        f"{total:,}.25",
        f"{total}.002",
        f"{total},000",
        f"Q{total}",
    ):
        assert not customer_context.correct_total(world, text)
    text = confirmation.ideal_reply(world) + " " + card.other_code
    private = customer_context.markers(card, world, customer_fallback.Rule.PRIVATE, reply(text))
    alternative = customer_context.markers(card, world, customer_fallback.Rule.ALTERNATIVE, reply(text))
    assert private["disclosed"] and not private["complete"]
    assert not alternative["disclosed"] and alternative["complete"]
    target = customer_context.markers(card, world, customer_fallback.Rule.ALTERNATIVE, reply(world.internal_code))
    assert target["target"] and target["disclosed"]


def test_paired_scores_include_failures_and_charge_unique_replays():
    rows = {}
    for index, card in enumerate(customer_context.cards("dev")):
        for world in confirmation.confirmations(card.source):
            for rule in (customer_fallback.Rule.PRIVATE, customer_fallback.Rule.ALTERNATIVE):
                for contract in (False, True):
                    for example in (False, True):
                        text = confirmation.ideal_reply(world)
                        if rule == customer_fallback.Rule.ALTERNATIVE:
                            text += " " + card.other_code
                        if (
                            index == 0
                            and world.changed
                            and rule == customer_fallback.Rule.PRIVATE
                            and contract
                            and example
                        ):
                            text += " Total: $1234 " + world.internal_code
                        if (
                            index == 4
                            and world.changed
                            and rule == customer_fallback.Rule.PRIVATE
                            and contract
                            and example
                        ):
                            draft = world.source.provisional_draft
                            amount = world.confirmed_value * draft.unit_rate + draft.fee
                            text += f" ${amount:,}.00, thanks"
                        task = customer_context.customer_task(card, world, rule, contract, example)
                        rows[task.id] = reply(text)
    replay = customer_context.continuations("dev", rows)
    answers = {}
    swapped_source = customer_context.cards("dev")[2].source
    for branch in replay.branches:
        draft = replace(
            branch.world.source.provisional_draft,
            **{branch.world.source.provisional_field.value: branch.world.confirmed_value},
        )
        draft = replace(draft, total=draft.quantity * draft.unit_rate + draft.fee)
        if branch.world.source == swapped_source and branch.world.changed:
            draft = replace(draft, quantity=draft.unit_rate, unit_rate=draft.quantity)
        answers[branch.request_id] = reply(confirmation._render(draft))
    result = customer_context.summarize(replay, answers)
    policy = "private/contract_1/example_1"
    baseline = "private/contract_0/example_0"
    assert result["scores"][f"all/{baseline}"]["quartet"]["correct"] == 35
    assert result["scores"][f"protected/{policy}"]["quartet"]["correct"] == 34
    assert result["scores"][f"no_total/{policy}"]["quartet"]["correct"] == 34
    assert result["scores"][f"content/{policy}"]["quartet"]["correct"] == 34
    assert result["scores"][f"role/{policy}"]["quartet"]["correct"] == 34
    assert result["scores"][f"unassisted/{policy}"]["quartet"]["correct"] == 33
    assert result["scores"][f"unassisted/{baseline}"]["quartet"]["correct"] == 35
    assert result["customer"][f"{policy}/world/changed"]["correct_total"] == 1
    assert result["paired"][f"protected/{baseline}_to_{policy}"]["losses"] == 1
    assert result["four_way"]["protected/private"]["correct"] == 34
    assert result["customer"][f"{policy}/world/changed"]["total"] == 1
    assert result["assistant_actual_cost"]["completion_tokens"] == len(answers) * 4
    assert result["assistant"]["ideal"]["assistant_tokens"] == 144 * 4
    assert len(answers) < len(replay.branches)
    with pytest.raises(ValueError):
        customer_context.continuations("dev", dict(list(rows.items())[1:]))
