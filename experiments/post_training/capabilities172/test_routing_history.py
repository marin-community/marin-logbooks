# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter
from dataclasses import asdict

import pytest

from experiments.post_training.capabilities172 import routing_history as history


def test_routing_cases_are_disjoint_and_balance_restore_quote_and_card_factors():
    development = history.cases("dev")
    reserved = history.cases("reserved")
    assert len(development) == len(reserved) == 96
    assert {case.identifier for case in development}.isdisjoint(case.identifier for case in reserved)
    assert {case.reference_quantity for case in development}.isdisjoint(case.reference_quantity for case in reserved)
    historical_quantities = {case.historical_quantity for case in development + reserved}
    assert {case.reference_quantity for case in development + reserved}.isdisjoint(historical_quantities)

    for generated in (development, reserved):
        assert Counter(case.setting for case in generated) == Counter(archive=24, watershed=24, theatre=24, nursery=24)
        assert Counter(case.restored_field for case in generated) == Counter(destination=48, time_slot=48)
        assert Counter(case.quote_identity for case in generated) == Counter(opening=48, revision=48)
        assert set(Counter((case.restored_field, case.quote_identity) for case in generated).values()) == {24}
        assert Counter(case.decoy_reversed for case in generated) == Counter({True: 48, False: 48})
        assert Counter(case.reference_quantity < case.historical_quantity for case in generated) == Counter(
            {True: 48, False: 48}
        )
        assert set(
            Counter(
                (
                    case.restored_field,
                    case.quote_identity,
                    case.reference_quantity > case.historical_quantity,
                )
                for case in generated
            ).values()
        ) == {12}
        assert all(case.reference_quantity != case.historical_quantity for case in generated)
        for restored_field, field_name in (
            (history.RestoredField.DESTINATION, "destination"),
            (history.RestoredField.TIME_SLOT, "time_slot"),
        ):
            opening_labels = Counter(
                getattr(case.tasks["count_set_clean"].foils["opening_note"], field_name).rsplit("-", maxsplit=1)[0]
                for case in generated
                if case.restored_field == restored_field
            )
            assert set(opening_labels.values()) == {16}
        assert Counter(
            sorted(value for _, value in case.authorization_cards).index(case.reference_quantity) for case in generated
        ) == Counter({0: 32, 1: 32, 2: 32})
        assert Counter(
            [code for code, _ in case.authorization_cards].index(case.reference_card) for case in generated
        ) == Counter({0: 32, 1: 32, 2: 32})
        assert set(
            Counter(
                (
                    sorted(value for _, value in case.authorization_cards).index(case.reference_quantity),
                    [code for code, _ in case.authorization_cards].index(case.reference_card),
                    case.decoy_reversed,
                )
                for case in generated
            ).values()
        ) == {5, 6}


def test_final_edits_require_reference_resolution_restoration_and_a_new_contact():
    for case in history.cases("dev") + history.cases("reserved"):
        direct = case.tasks["count_set_clean"]
        direct_quoted = case.tasks["count_set_archived"]
        referenced = case.tasks["count_card_clean"]
        referenced_quoted = case.tasks["count_card_archived"]
        assert direct.answer == direct_quoted.answer == referenced.answer == referenced_quoted.answer
        assert direct.answer.units == case.reference_quantity
        assert case.reference_quantity != case.historical_quantity

        opening = direct.foils["opening_note"]
        latest = direct.foils["latest_draft"]
        if case.restored_field == history.RestoredField.DESTINATION:
            assert direct.answer.destination == opening.destination
            assert direct.answer.time_slot == latest.time_slot
        else:
            assert direct.answer.time_slot == opening.time_slot
            assert direct.answer.destination == latest.destination
        assert direct.answer.contact != latest.contact

        previous_assistant_manifests = [
            json.loads(message["content"]) for message in direct.messages if message["role"] == "assistant"
        ]
        assert all(manifest["units"] != case.reference_quantity for manifest in previous_assistant_manifests)
        assert "obsolete note" not in direct.messages[-1]["content"]
        assert "obsolete note" in direct_quoted.messages[-1]["content"]
        assert "obsolete note" in referenced_quoted.messages[-1]["content"]
        assert str(case.reference_quantity) not in referenced.messages[-1]["content"]
        assert "value in my first request" in referenced.messages[-1]["content"]
        assert "latest confirmed" in referenced.messages[-1]["content"]

        hold = case.tasks["hold_latest_archived"]
        assert hold.answer == latest
        assert history.score(hold, json.dumps(asdict(latest))).complete
        standalone = case.tasks["full_manifest_control"]
        assert len(standalone.messages) == 1
        assert history.score(standalone, json.dumps(asdict(standalone.answer))).complete


def test_manifest_score_reports_partial_fields_and_rejects_bad_contracts():
    task = history.cases("dev")[0].tasks["count_set_clean"]
    correct = json.dumps(asdict(task.answer))
    assert history.score(task, correct).complete

    wrong_units = asdict(task.answer)
    wrong_units["units"] = task.answer.units + 1
    partial = history.score(task, json.dumps(wrong_units))
    assert partial.parseable and partial.strict
    assert partial.manifest_id and not partial.units
    assert partial.destination and partial.time_slot and partial.contact
    assert partial.kept and partial.restored and partial.preserved and not partial.complete

    wrong_id = {**asdict(task.answer), "manifest_id": "another-manifest"}
    wrong_id_score = history.score(task, json.dumps(wrong_id))
    assert wrong_id_score.parseable and not wrong_id_score.strict
    assert not wrong_id_score.manifest_id and not wrong_id_score.complete

    extra_field = {**asdict(task.answer), "comment": "not part of the manifest"}
    extra = history.score(task, json.dumps(extra_field))
    assert extra.parseable and not extra.strict and not extra.complete
    assert extra.manifest_id and extra.units and extra.preserved

    duplicate = correct.replace('"units":', '"units": 1, "units":', 1)
    assert not history.score(task, duplicate).parseable
    assert not history.score(task, f"```json\n{correct}\n```").parseable


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_routing_task_ids_are_unique_within_each_split(split: str):
    generated = history.cases(split)  # type: ignore[arg-type]
    identifiers = [task.identifier for case in generated for task in case.tasks.values()]
    assert len(identifiers) == len(set(identifiers)) == 96 * 6
