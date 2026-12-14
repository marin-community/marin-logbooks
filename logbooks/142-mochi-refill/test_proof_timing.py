# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

from .proof_timing import matched, summarize, timing


def test_response_timing_follows_last_finish():
    group = SimpleNamespace(issued=9, commit=33, timing=[(15, 30, 1), (21, 25, 0)] + [(11, 13, 0)] * 6)
    row = timing(group, 5)
    assert row["issued"] == 4
    assert row["last_start"] == 16 and row["first_start"] == 6
    assert row["queued_to_last_start"] == 12 and row["start_spread"] == 10
    assert row["critical_start"] == 10 and row["critical_duration"] == 15
    assert row["critical_start"] + row["critical_duration"] + row["after_last_finish"] == row["commit"] == 28


def test_only_shared_rows_contribute_to_paired_deltas():
    rows = {"secret1": dict(commit=4), "secret2": dict(commit=5)}
    other = {"secret1": dict(commit=7), "secret9": dict(commit=6)}
    values = matched(rows, other)
    assert values["shared"] == values["a_committed_earlier"] == 1
    assert values["median_delta"] == dict(commit=-3)
    assert not values["same_last_to_commit"]
    assert matched(rows, {}) == {"shared": 0}
    report = summarize(rows)
    assert report["summary"]["commit"]["median"] == 4.5
    assert report["last_to_commit"] == dict(commit=5)
    assert "secret" not in json.dumps([report, values])
