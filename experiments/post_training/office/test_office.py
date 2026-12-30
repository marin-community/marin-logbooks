# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise a cross-app move through the engine, the public session and the local browser."""

import json

import pytest
from rolloutengine.harness.office.registry import OPERATIONS
from rolloutengine.harness.office.runtime import OfficeSession, Rejected

from experiments.post_training.festival.test_browser import client_for

from .plans import UNSEEN, Plan, plans
from .validate import exercise, task_for

MOVE = Plan("travel", "hotel_relocation", ("switch_hotel", "redirect_to_new_hotel"))


def test_move_requires_actual_relocation_and_the_correct_link():
    state, key = MOVE.fixture()
    links = state.cases[key].links
    destination = state.records[links["hotel"]]["alternate_property"]
    args = {"record_id": links["rides"], "destination": destination}
    session = OfficeSession(state)
    booking = {"record_id": links["hotel"], "property": destination}
    before = state.model_copy(deep=True)
    with pytest.raises(Rejected, match="prerequisite"):
        session.transact("redirect_to_new_hotel", args)
    assert before == state
    session.transact("switch_hotel", booking)
    with pytest.raises(Rejected, match="invalid"):
        session.transact("redirect_to_new_hotel", {**args, "destination": before.records[links["hotel"]]["property"]})
    session.transact("redirect_to_new_hotel", args)
    assert state.records[links["rides"]]["destination"] == destination


def test_browser_search_and_full_state_grade():
    state, key = MOVE.fixture()
    c = state.cases[key]
    message = " ".join((c.contact, c.subject))
    task = task_for(MOVE, message)
    route = f"/api/tasks/{task.id}"
    with client_for(task) as client:
        opened = client.get(route).json()
        assert sum(s["contact"] == c.contact for s in opened["records"][0].values()) == 2
        assert "grader" not in json.dumps(opened)
        assert "initial_state" not in json.dumps(opened)
        links = c.links
        hotel = links["hotel"]
        actions = [
            dict(
                name="switch_hotel", arguments=dict(record_id=hotel, property=state.records[hotel]["alternate_property"])
            ),
            dict(
                name="redirect_to_new_hotel",
                arguments=dict(record_id=links["rides"], destination=state.records[hotel]["alternate_property"]),
            ),
        ]
        assert client.post(route, json={"actions": actions, "check": True}).json()["passed"]
        assert client.get(route).json() == opened
        assert client.post(route, json={"actions": [{"name": "snapshot", "arguments": {}}]}).status_code == 422


def test_generalization_splits_and_identity_controls():
    population = plans()
    signatures = {frozenset(p.steps) for p in population}
    assert len(signatures) == len(population)
    trained = {step for p in population if p.split == "train" for step in p.steps}
    assert not {OPERATIONS[step][0] for step in trained} & UNSEEN
    assert all(set(p.steps) - trained for p in population if p.split == "family")
    cases = []
    for plan in {p.family: p for p in population}.values():
        state, key = plan.fixture()
        cases.append((plan, state.cases[key].contact + " " + state.cases[key].subject))
    exercise(tuple(cases))


def test_gift_options_can_be_added_in_either_order():
    plan = Plan("orders", "gift_order", ("add_gift_wrap", "omit_packing_slip", "issue_gift_receipt"))
    state, key = plan.fixture()
    c = state.cases[key]
    task = task_for(plan, c.contact + " " + c.subject)
    steps = [dict(name=step, arguments=dict(record_id=c.links[OPERATIONS[step][0]])) for step in reversed(plan.steps)]
    with client_for(task) as client:
        route = f"/api/tasks/{task.id}"
        assert client.post(route, json={"actions": steps, "check": True}).json()["passed"]
        assert not client.post(route, json={"actions": steps[:2], "check": True}).json()["passed"]
