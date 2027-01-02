# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .release_meter import END_THINK, START_THINK, count_output
from .release_practice import request_hash
from .transfer_replay import Capture, Case, compare, fraction_probe
from .transfer_turn import End


@pytest.mark.parametrize("drift", ["request", "model", "claim", "missing", "reuse"])
def test_replay_requires_matching_claim_and_response(tmp_path, drift):
    identity = {"model": "test", "index": 3, "request": request_hash({"seed": 10})}
    (tmp_path / "state").mkdir()
    if drift != "missing":
        claim = {**identity, "index": 4} if drift == "claim" else identity
        (tmp_path / "state/3.claim").write_text(json.dumps(claim))
    response = {"model": "other" if drift == "model" else "test"}
    (tmp_path / "state/3.json").write_text(json.dumps({**identity, "response": response}))
    capture = Capture(tmp_path, "test", {str(p.relative_to(tmp_path)) for p in tmp_path.glob("state/*")})
    if drift == "reuse":
        assert capture.response("state", 3, {"seed": 10}) == response
    with pytest.raises(ValueError):
        capture.response("state", 3, {"seed": 11 if drift == "request" else 10})


def test_paired_costs_include_failed_attempts_and_keep_shared_successes_separate():
    call = count_output([START_THINK, 8, END_THINK, 6], "tool_calls")
    success = Case((call, count_output([7, 8], "stop")), end=End.SUCCESS)
    invalid = Case((call, count_output([END_THINK], "stop")), end=End.BOUNDARY)
    timeout = Case((count_output([9], "length"),), end=End.LIMIT)
    report = compare([success, success, invalid], [success, timeout, success])
    assert report["gained"] == report["lost"] == 1
    assert report["release"]["generated"] == 17
    assert report["release"]["reasoning"] is None
    assert report["candidate"]["requests"] == 5
    assert report["candidate"]["last_turn_generated"] == 5
    assert report["candidate"]["cutoffs"] == 1
    assert report["joint_release"]["generated"] == report["joint_candidate"]["generated"] == 6
    assert report["joint_release"]["reasoning"] == 1


@pytest.mark.parametrize(
    "visible,expected",
    [
        (r"\boxed{\frac{4}{6}}.", "terminal_magnitude"),
        (r"\frac{2}{3} then \frac{1}{4}", "earlier_magnitude"),
        (r"\frac{2}{0}", "no_match"),
        (r"\frac{2}{3} + 1", "earlier_magnitude"),
        (r"\frac{3}{2}", "no_match"),
    ],
)
def test_fraction_probe_separates_earlier_and_terminal_magnitudes(visible, expected):
    assert fraction_probe(visible, "2/3") == expected
