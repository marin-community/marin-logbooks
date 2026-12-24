# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise outcome advantage with mixed, constant and length-rewarded groups."""

import json

import pytest

from experiments.post_training.capabilities172 import advantage_lengths as diagnostic


def group(batch, uid, outcomes):
    rows = []
    for index, (reward, finish, tokens) in enumerate(outcomes):
        visible = "answer" if reward else "wrong"
        rows.append(
            {
                "phase": "train",
                "batch": batch,
                "native_uid": uid,
                "policy_step": batch,
                "group_id": uid,
                "repetition_index": index,
                "task_id": f"task-{uid}",
                "native_reward": float(reward),
                "finish": finish,
                "response_tokens": tokens,
                "visible": visible,
                "expected": "answer",
                "exact_trimmed_visible": bool(reward),
                "exact_and_normal_stop": bool(reward and finish == "stop"),
            }
        )
    return rows


def test_mixed_groups_and_weighted_token_thirds_are_counted():
    rows = [
        *group(1, "a", [(1, "stop", 3), (0, "length", 6), (0, "length", 9), (0, "length", 12)]),
        *group(1, "b", [(1, "stop", 2), (1, "stop", 3), (0, "stop", 5), (0, "length", 7)]),
        *group(2, "c", [(1, "length", 11), (0, "stop", 7), (0, "length", 13), (0, "length", 17)]),
        *group(2, "d", [(1, "stop", 4)] * 4),
    ]
    result = diagnostic.summarize(rows)
    assert result["all"] == {
        "groups": 4,
        "mixed": 3,
        "mixed_only_length_failures": 1,
        "mixed_stopped_only": 1,
        "positive_stop": 7,
        "positive_length": 1,
        "negative_length": 6,
        "negative_stop": 2,
        "positive_stop_vs_length_pairs": 5,
        "positive_vs_length_pairs": 7,
        "positive_stop_vs_stopped_loss_pairs": 2,
        "positive_weighted_tokens_thirds": 52,
        "positive_length_weighted_tokens_thirds": 33,
        "negative_length_weighted_tokens_thirds": 71,
        "negative_stop_weighted_tokens_thirds": 17,
    }
    assert result["updates"][1]["mixed"] == 2
    assert result["updates"][2]["positive_length_weighted_tokens_thirds"] == 33


def test_duplicate_repetitions_and_inconsistent_rewards_cannot_silently_change_the_signal():
    rows = group(1, "a", [(1, "stop", 3), (0, "length", 6), (0, "length", 9), (0, "length", 12)])
    duplicate = [*rows[:-1], rows[0]]
    with pytest.raises(ValueError, match="unique repetitions"):
        diagnostic.summarize(duplicate)
    rows[1]["native_reward"] = 1.0
    with pytest.raises(ValueError, match="reward and visible-answer"):
        diagnostic.summarize(rows)


def test_cli_accepts_independent_decision_files(tmp_path, capsys, monkeypatch):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    for path, uid in ((first, "a"), (second, "b")):
        rows = group(1, uid, [(1, "stop", 3), (0, "length", 6), (0, "length", 9), (0, "length", 12)])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr("sys.argv", ["advantage_lengths", str(first), str(second)])
    diagnostic.main()
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["path"] for r in output] == [str(first), str(second)]
    assert all(r["all"]["positive_stop_vs_length_pairs"] == 3 for r in output)
