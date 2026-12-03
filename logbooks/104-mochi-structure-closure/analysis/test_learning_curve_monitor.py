# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Protect monitor identity, profile pairing and unchanged native grades."""

import pytest
from learning_curve_monitor import monitor_slice, token_hash


def test_monitor_full_dump_and_standalone_order_have_identical_native_results():
    cases = [{"task_id": key, "prompt_token_sha256": token_hash(tokens)} for key, tokens in (("a", [1, 2]), ("b", [3]))]
    manifest = {"seeds": [42, 43, 44], "cases": cases}
    for seed in manifest["seeds"]:
        rows = [
            {
                "task_id": "a",
                "prompt_token_ids": [1, 2],
                "verification": {"score": 1},
                "env_metrics": {"syntax_complete": 1},
            },
            {
                "task_id": "b",
                "prompt_token_ids": [3],
                "verification": {"score": 0},
                "env_metrics": {"syntax_complete": 0},
            },
        ]
        full = [rows[1], {"task_id": "other"}, rows[0]]
        standalone = [rows[0], rows[1]]
        assert monitor_slice(full, manifest, seed=seed, recorded_seed=seed) == standalone
        assert monitor_slice(standalone, manifest, seed=seed, recorded_seed=seed) == standalone
    with pytest.raises(ValueError, match="profile seed"):
        monitor_slice(rows, manifest, seed=42, recorded_seed=43)
    with pytest.raises(ValueError, match="prompt tokens"):
        monitor_slice([rows[0], {**rows[1], "prompt_token_ids": [9]}], manifest, seed=42, recorded_seed=42)
