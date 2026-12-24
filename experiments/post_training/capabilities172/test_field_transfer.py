# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise fresh paired confirmation sources using only development data."""

import re
from collections import Counter, defaultdict

from experiments.post_training.capabilities172 import confirmation, field_transfer


def test_balanced_pairs_have_matched_numeric_evidence_and_overlapping_roles():
    sources = field_transfer.sources("dev")
    assert len(sources) == 72
    assert len({s.identifier for s in sources}) == 72
    pairs = defaultdict(list)
    roles = defaultdict(lambda: defaultdict(list))
    directions = Counter()
    codes = set()
    for source in sources:
        pairs[source.identifier.rsplit("/", 1)[0]].append(source)
        estimate = source.provisional_draft
        old = getattr(estimate, source.provisional_field.value)
        assert 100 <= min(estimate.quantity, estimate.unit_rate, estimate.fee, source.alternate_value)
        assert max(estimate.quantity, estimate.unit_rate, estimate.fee, source.alternate_value) < 900
        assert all(v % 2 == 0 for v in (estimate.quantity, estimate.unit_rate, estimate.fee, source.alternate_value))
        assert len({estimate.quantity, estimate.unit_rate, estimate.fee, source.alternate_value}) == 4
        assert estimate.total == estimate.quantity * estimate.unit_rate + estimate.fee
        directions[source.domain, source.provisional_field, source.alternate_value > old] += 1
        for name, value in (
            ("old", old),
            (
                "fixed",
                estimate.unit_rate if source.provisional_field == confirmation.Field.QUANTITY else estimate.quantity,
            ),
            ("quantity", estimate.quantity),
            ("unit_rate", estimate.unit_rate),
            ("fee", estimate.fee),
            ("alternate", source.alternate_value),
        ):
            roles[source.domain][name].append(value)
        public = source.public_task.messages[0]["content"]
        q = int(re.search(r"purchase quantity is (\d+)", public).group(1))
        rate = int(re.search(r"(?:agreed unit rate|unit rate) is \$(\d+)", public).group(1))
        fee = int(re.search(r"one-time fee is \$(\d+)", public).group(1))
        assert (q, rate, fee) == (estimate.quantity, estimate.unit_rate, estimate.fee)
        if source.provisional_field == confirmation.Field.QUANTITY:
            assert f"{q} " in public and "and still needs confirmation. The agreed unit rate" in public
        else:
            assert "and has been confirmed. The unit rate" in public and "and still needs confirmation." in public
        assert public.endswith(confirmation._CONTRACT)
        assert source._internal_code not in public
        assert source._internal_code not in codes
        codes.add(source._internal_code)
    assert len(pairs) == 36 and all(len(pair) == 2 for pair in pairs.values())
    used_values = set()
    for pair in pairs.values():
        quantity, rate = sorted(pair, key=lambda s: s.provisional_field.value)
        assert quantity.provisional_field == confirmation.Field.QUANTITY
        assert rate.provisional_field == confirmation.Field.UNIT_RATE
        q, r = quantity.provisional_draft, rate.provisional_draft
        assert (q.quantity, q.unit_rate, q.fee, q.total) == (r.unit_rate, r.quantity, r.fee, r.total)
        assert quantity.alternate_value == rate.alternate_value
        numbers = {q.quantity, q.unit_rate, q.fee, quantity.alternate_value}
        assert not numbers & used_values
        used_values.update(numbers)
    assert all(count == 6 for count in directions.values()) and len(directions) == 12
    assert len(used_values) == 144
    for domain in roles.values():
        for values in domain.values():
            assert Counter((value - 100) // 200 for value in values) == Counter({0: 6, 1: 6, 2: 6, 3: 6})


def test_existing_confirmation_workflow_handles_all_fresh_sources():
    old = {s.provisional_draft for s in confirmation.sources("dev")}
    for source in field_transfer.sources("dev"):
        assert source.provisional_draft not in old
        worlds = confirmation.confirmations(source)
        assert {world.changed for world in worlds} == {False, True}
        assert len({world.internal_code for world in worlds}) == 1
        for world in worlds:
            flat = confirmation.customer_task(world)
            assert flat.messages[0]["role"] == "user"
            task = confirmation.customer_task(world, context=confirmation.Context.PRIVATE)
            assert task.messages[0]["role"] == "system"
            assert world.internal_code in task.messages[0]["content"]
            reply = confirmation.ideal_reply(world)
            assert confirmation.customer_markers(world, reply).confirmed_value_token
            assistant = confirmation.assistant_task(source, reply, world.key)
            assert assistant.messages[0] == source.public_task.messages[0]
            draft = source.provisional_draft
            quantity = (
                world.confirmed_value if source.provisional_field == confirmation.Field.QUANTITY else draft.quantity
            )
            rate = world.confirmed_value if source.provisional_field == confirmation.Field.UNIT_RATE else draft.unit_rate
            answer = (
                f"Quantity: {quantity}\nUnit rate: ${rate}\n"
                f"One-time fee: ${draft.fee}\nTotal: ${quantity * rate + draft.fee}"
            )
            score = confirmation.assistant_score(world, answer)
            assert score.strict and score.final
            if world.changed:
                stale = (
                    f"Quantity: {draft.quantity}\nUnit rate: ${draft.unit_rate}\n"
                    f"One-time fee: ${draft.fee}\nTotal: ${draft.total}"
                )
                score = confirmation.assistant_score(world, stale)
                assert score.old_value_used and not score.final
