# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .transfer_state import MAX_TURNS, Episode, Service, Workspace, panel


def test_workspace_requires_complete_reads_and_exact_output():
    start = Episode(Workspace({"a": {"C": 6, "A": 3}, "b": {"B": 2, "A": 2}}, 5))
    path = '{"path":"a"}'
    report = json.dumps({"path": "report.txt", "text": "A=5\nC=6"})
    with pytest.raises(ValueError):
        start.step("cat", path)
    listed, _ = start.step("ls", "{}")
    partial, _ = listed.step("cat", path)
    repeated, _ = partial.step("cat", path)
    with pytest.raises(ValueError):
        repeated.step("write", report)
    ready, _ = partial.step("cat", '{"path":"b"}')
    with pytest.raises(ValueError):
        ready.step("write", '{"path":"a","text":"overwrite"}')
    assert not ready.state.success("2")
    wrong, _ = ready.step("write", json.dumps({"path": "report.txt", "text": "C=6\nA=5"}))
    assert not wrong.state.success("2")
    with pytest.raises(ValueError):
        wrong.step("write", report)
    saved, _ = ready.step("write", report)
    assert saved.state.success("2")
    assert not saved.state.success("3")


def test_service_revision_requires_new_consent():
    start = Episode(Service({"S": (2, 50), "M": (4, 70), "L": (5, 80)}, 2, 2))
    small = '{"code":"S"}'
    medium = '{"code":"M"}'
    with pytest.raises(ValueError):
        start.step("propose", small)
    listed, _ = start.step("rooms", "{}")
    with pytest.raises(ValueError):
        listed.step("book", small)
    changed, reply = listed.step("propose", small)
    assert "4 people" in reply
    for action, args in [("book", small), ("book", medium), ("propose", small), ("propose", '{"code":"L"}')]:
        with pytest.raises(ValueError):
            changed.step(action, args)
    approved, _ = changed.step("propose", medium)
    assert not approved.state.success("M")
    with pytest.raises(ValueError):
        approved.step("book", small)
    booked, _ = approved.step("book", medium)
    assert booked.state.success("M")
    assert not booked.state.success("S")
    with pytest.raises(ValueError):
        booked.step("book", medium)


@pytest.mark.parametrize("bad", ['{"code":"S","code":"S"}', '{"code":"S","x":1}', '{"code":true}', "null", "[]", "{"])
def test_schema_rejects_malformed_calls(bad):
    listed, _ = Episode(Service({"S": (3, 10)}, 3, 0)).step("rooms", "{}")
    with pytest.raises(ValueError):
        listed.step("propose", bad)


def test_repeated_listing_spends_budget():
    episode = panel()[0]
    with pytest.raises(ValueError):
        episode.step("shell", "{}")
    for _ in range(MAX_TURNS - 1):
        episode, _ = episode.step("ls", "{}")
    with pytest.raises(ValueError):
        episode.step("ls", "{}")


def test_panel_solvable_from_tool_replies():
    cases = panel()
    assert cases == panel()
    assert len({json.dumps(e.initial()) for e in cases}) == 32
    revisions = 0
    for case in cases:
        if isinstance(case.state, Workspace):
            current, listing = case.step("ls", "{}")
            snapshots = []
            for path in json.loads(listing):
                current, content = current.step("cat", json.dumps({"path": path}))
                snapshots.append(json.loads(content))
            left, right = snapshots
            totals = {k: left.get(k, 0) + right.get(k, 0) for k in left.keys() | right.keys()}
            lines = [f"{k}={totals[k]}" for k in sorted(totals) if totals[k] >= case.state.threshold]
            done, _ = current.step("write", json.dumps({"path": "report.txt", "text": "\n".join(lines)}))
            assert done.state.success(str(len(lines)))
        else:
            current, listing = case.step("rooms", "{}")
            offers = json.loads(listing)
            count = case.state.party
            for attempt in range(2):
                code = next(
                    k for k in sorted(offers, key=lambda k: offers[k]["price"]) if offers[k]["capacity"] >= count
                )
                args = json.dumps({"code": code})
                current, reply = current.step("propose", args)
                if reply.startswith("I approve"):
                    break
                assert attempt == 0
                count = int(reply.split()[-2])
                revisions += 1
            done, _ = current.step("book", args)
            assert done.state.success(code)
    assert revisions == 8
