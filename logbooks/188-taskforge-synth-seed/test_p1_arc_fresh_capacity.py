# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256

import pytest
from p1_arc_certified_refill import earlier_attempts
from p1_arc_fresh_capacity import certify
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath


def test_fresh_screen_declines_held_out_grids_even_when_the_answer_is_reproducible():
    examples = [
        (((0, 0, 1), (1, 1, 0)), ((1, 1, 0), (0, 0, 1))),
        (((0, 1, 1), (0, 1, 0)), ((1, 0, 0), (1, 0, 1))),
        (((0, 0, 0), (0, 1, 0)), ((1, 1, 1), (1, 0, 1))),
    ]
    puzzle = ((1, 0, 0), (0, 0, 0))
    answer = ((0, 1, 1), (1, 1, 1))
    witnesses, decline = certify(examples, puzzle, answer, set())
    assert witnesses and decline is None
    for held_out_grid in (examples[0][0], examples[1][1], puzzle, answer):
        assert certify(examples, puzzle, answer, {held_out_grid}) == ([], "grid_holdout_overlap")


def test_fresh_screen_declines_ambiguous_and_repeated_inputs():
    examples = [
        (((0, 1), (1, 0)), ((0, 1), (1, 0))),
        (((1, 0), (0, 1)), ((1, 0), (0, 1))),
    ]
    puzzle = ((1, 0), (0, 0))
    assert certify(examples, puzzle, puzzle, set()) == ([], "no_unique_witness")
    assert certify([*examples, examples[0]], puzzle, puzzle, set()) == ([], "reused_input")


def test_scale_history_excludes_attempted_seed_and_rejects_another_manifest(tmp_path):
    run = StoragePath(str(tmp_path))
    source = run / "seed.json"
    payload = json.dumps({"seed_id": "tried-grid", "seed_qualification": {"sha256": "qualified"}}).encode()
    source.write_bytes(payload)
    (run / "receipt.json").write_text(json.dumps({
        "family": "arc-agi-2",
        "runtime": "pinned",
        "packet_sha256": FINAL_PACKET_SHA,
        "items": [{"seed_evidence": str(source), "seed_sha256": sha256(payload).hexdigest(), "digest": None}],
    }))

    assert earlier_attempts([run], "pinned", "qualified") == {"tried-grid"}
    with pytest.raises(ValueError, match="differs from the certified source"):
        earlier_attempts([run], "pinned", "other")
