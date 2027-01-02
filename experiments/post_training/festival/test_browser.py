# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the local browser without a private archive or model endpoint."""

from fastapi.testclient import TestClient
from rolloutengine.test_support import arithmetic_task
from taskcompendium.models import TaskSpec, TextMessage

from .browser import Action, Catalog, browser
from .corpus import transfer_task, workflows
from .transfer import cases

ORIGIN = "http://127.0.0.1:8765"


def client_for(task: TaskSpec) -> TestClient:
    app = browser(Catalog({task.id: task.model_dump_json()}, [], {}, {}))
    return TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN})


def test_transfer_attempt_is_isolated_and_only_reports_a_grade_on_request():
    prefix = arithmetic_task().context.events[0]
    assert isinstance(prefix, TextMessage)
    task = transfer_task(next(cases()), prefix.content)
    route = f"/api/tasks/{task.id}"
    with client_for(task) as client:
        opened = client.get(route).json()
        assert opened.keys() == {"instruction", "tools", "reads", "records", "limit"}
        assert opened["records"][0]["books"]["Atlas"]["borrower"] == "Sol"
        actions = [
            {"name": "return_copy", "arguments": {"title": "Atlas"}},
            {"name": "lend", "arguments": {"title": "Atlas", "reader": "Ida"}},
        ]
        played = client.post(route, json={"actions": actions}).json()
        assert played["passed"] is None
        assert played["results"][1]["books"]["Atlas"]["waiting"] == ["Bo"]
        assert client.post(route, json={"actions": actions, "check": True}).json()["passed"]
        for partial in ([], actions[:1], actions[1:]):
            assert client.post(route, json={"actions": partial, "check": True}).json()["passed"] is False
        assert client.get(route).json()["records"] == opened["records"]


def test_resume_replays_the_inherited_return_even_after_reset():
    prefix = arithmetic_task().context.events[0]
    assert isinstance(prefix, TextMessage)
    task = transfer_task(next(cases()), prefix.content)
    route = f"/api/tasks/{task.id}"
    catalog = Catalog({task.id: task.model_dump_json()}, [], {}, {})
    returned = Action(name="return_copy", arguments={"title": "Atlas"})
    app = browser(catalog, inherited={task.id: [[returned]]})
    lend = {"name": "lend", "arguments": {"title": "Atlas", "reader": "Ida"}}
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as client:
        opened = client.get(route).json()
        assert opened["prior_turn_sizes"] == [1]
        for _ in range(2):
            assert not client.post(route, json={"actions": [], "check": True}).json()["passed"]
            played = client.post(route, json={"actions": [lend], "check": True}).json()
            assert played["passed"]
            assert len(played["results"]) == 1
            assert played["results"][0]["books"]["Atlas"]["waiting"] == ["Bo"]
        assert client.get(route).json()["records"] == opened["records"]
        assert client.post(route, json={"actions": [], "inherited": []}).status_code == 422


def test_inspection_uses_advertised_groups_and_rejects_private_access():
    prefix = arithmetic_task().context.events[0]
    assert isinstance(prefix, TextMessage)
    workflow = next(workflows())
    task = workflow.task(dict.fromkeys(("scope", workflow.rule_key, *workflow.signature), prefix.content))
    route = f"/api/tasks/{task.id}"
    with client_for(task) as client:
        assert client.get("/", headers={"sec-fetch-site": "cross-site"}).status_code == 200
        assert client.get(route, headers={"sec-fetch-site": "cross-site"}).status_code == 403
        response = client.get(route)
        assert "structured_exact" not in response.text
        assert "initial_state" not in response.text
        data = response.json()
        initial = workflow.initial()
        for call, record in zip(data["reads"], data["records"], strict=True):
            app = call["name"].removeprefix("inspect_")
            if app in initial.attendance:
                assert record == initial.attendance[app][call["arguments"]["group"]]
            else:
                assert record == initial.services[app]
        assert client.get(route, headers={"host": "outside.test"}).status_code == 400
        assert client.post(route, json={"actions": []}, headers={"origin": "https://outside.test"}).status_code == 403
        assert client.post(route, json={"actions": [{"name": "snapshot", "arguments": {}}]}).status_code == 422
        assert client.post(route, json={"actions": [], "grader": {}}).status_code == 422
        assert client.get("/festival-v3.zip").status_code == 404


def test_interruption_keeps_an_old_lookup_while_live_calls_read_the_updated_shop():
    prefix = arithmetic_task().context.events[0]
    assert isinstance(prefix, TextMessage)
    task = transfer_task(next(cases()), prefix.content)
    route = f"/api/tasks/{task.id}"
    with client_for(task) as client:
        lookup = client.get(route).json()["reads"][0]
        current = client.get(route).json()["records"][0]
    earlier = {"books": {}}
    app = browser(
        Catalog({task.id: task.model_dump_json()}, [], {}, {}),
        inherited={task.id: [[Action.model_validate(lookup)]]},
        prior_results={task.id: [earlier]},
    )
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as client:
        for _ in range(2):
            assert client.get(route).json()["records"] == [earlier]
            result = client.post(route, json={"actions": [lookup], "check": True}).json()
            assert result == {"results": [current], "passed": False}
            assert current["books"]["Atlas"]["borrower"] == "Sol"
