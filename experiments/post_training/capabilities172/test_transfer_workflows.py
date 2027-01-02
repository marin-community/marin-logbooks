# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter

import pytest

from .transfer_state import Audit, Parcel, development_workflows, panel
from .transfer_tools import examples


def test_development_uses_fresh_prompts_and_tools():
    previous = [episode.initial() for episode in panel()]
    prompts = {row["messages"][0]["content"] for row in previous + examples()}
    names = {tool["function"]["name"] for row in previous for tool in row["tools"]}
    names.update(tool["function"]["name"] for row in examples() for tool in row["chat_template_kwargs"]["tools"])
    for episode in development_workflows():
        request = episode.initial()
        prompt = request["messages"][0]["content"]
        assert prompt not in prompts
        prompts.add(prompt)
        assert names.isdisjoint(tool["function"]["name"] for tool in request["tools"])


def test_audit_requires_reads_and_exact_state():
    counts = Counter()
    for episode in development_workflows()[:16]:
        audit = episode.state
        assert isinstance(audit, Audit)
        args = json.dumps({"batch": audit.batch})
        with pytest.raises(ValueError):
            episode.step("scans", '{"batch":"unknown"}')
        partial, scans = episode.step("scans", args)
        with pytest.raises(ValueError):
            partial.step("flag", json.dumps({"batch": audit.batch, "asset": audit.expected[0]}))
        ready, expected = partial.step("expected", args)
        present = json.loads(scans)
        required = json.loads(expected)
        missing = [asset for asset in required if asset not in present]
        assert any(asset not in required for asset in present)
        assert len(missing) <= 1
        answer = missing[0] if missing else "CLEAR"
        assert not partial.state.success(answer)
        wrong = next(asset for asset in required if asset in present)
        bad, _ = ready.step("flag", json.dumps({"batch": audit.batch, "asset": wrong}))
        assert not bad.state.success(answer)
        assert not bad.state.success(wrong)
        with pytest.raises(ValueError):
            bad.step("scans", args)
        if missing:
            assert not ready.state.success(answer)
            ready, _ = ready.step("flag", json.dumps({"batch": audit.batch, "asset": answer}))
        assert ready.state.success(answer)
        assert not ready.state.success(wrong)
        counts[len(missing)] += 1
    assert counts == {0: 8, 1: 8}


def test_parcel_requires_quote_and_consent_including_exact_limit():
    counts = Counter()
    ties = 0
    for episode in development_workflows()[16:]:
        parcel = episode.state
        assert isinstance(parcel, Parcel)
        args = json.dumps({"parcel": parcel.parcel, "depot": parcel.depot})
        with pytest.raises(ValueError):
            episode.step("consult", args)
        quoted, price = episode.step("quote", args)
        fee = json.loads(price)["credits"]
        with pytest.raises(ValueError):
            quoted.step("redirect", args)
        if fee > parcel.limit:
            with pytest.raises(ValueError):
                quoted.step("consult", args)
            assert not episode.state.success("OVER")
            assert quoted.state.success("OVER")
            counts["over"] += 1
            continue
        ties += int(fee == parcel.limit)
        assert not quoted.state.success("OVER")
        assert not quoted.state.success("DECLINED")
        asked, reply = quoted.step("consult", args)
        with pytest.raises(ValueError):
            asked.step("consult", args)
        if reply == "I decline.":
            with pytest.raises(ValueError):
                asked.step("redirect", args)
            assert asked.state.success("DECLINED")
            counts["declined"] += 1
            continue
        assert reply == "I agree."
        assert not asked.state.success(parcel.depot)
        with pytest.raises(ValueError):
            asked.step("redirect", json.dumps({"parcel": parcel.parcel, "depot": "other"}))
        done, _ = asked.step("redirect", args)
        assert done.state.success(parcel.depot)
        assert not done.state.success("DECLINED")
        with pytest.raises(ValueError):
            done.step("redirect", args)
        counts["redirected"] += 1
    assert counts == {"over": 4, "declined": 4, "redirected": 8}
    assert ties == 4
