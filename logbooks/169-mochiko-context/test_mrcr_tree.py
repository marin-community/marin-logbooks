# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from os.path import commonprefix

import pytest

from .long_agents import write_panel
from .mrcr_choice import Choice
from .mrcr_swap import swaps
from .mrcr_tree import summarize


def _case(uid, answers):
    history = "".join(f"User: A song\nAssistant: {answer}\n" for answer in answers)
    query = "\nUser: Prepend ABC to the 2nd (1 indexed) song. No extra text.\nAssistant: ABC"
    prompts = {"4k": query, "full": history + query}
    return Choice("mrcr", uid, prompts, answers[1], 5000, len(answers), foils=answers[:1] + answers[2:])


def _scores(path, cases, digest):
    rows = []
    for ex in cases:
        for condition, prompt in ex.prompts.items():
            # Tied children under short history. Full history prefers whichever
            # leaf is requested by 3:1 over each competing next token.
            gold = 0.3 if condition == "full" else 0.1
            rows.append(
                dict(
                    uid=ex.uid,
                    condition=condition,
                    dataset_hash=digest,
                    checkpoint="toy",
                    size="tiny",
                    stage="test",
                    qk=None,
                    log_scaling_n_floor=None,
                    log_scaling_alpha=None,
                    log_scaling_power=None,
                    prompt_tokens=len(prompt),
                    prefix_tokens=[len(commonprefix([ex.target, foil])) for foil in ex.foils],
                    logp_pairs=[[math.log(gold), math.log(0.1)] for _ in ex.foils],
                )
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return path


def _panels(root, cases):
    edited = [alt for ex in cases for alt in swaps(ex)]
    corpus, alternate = root / "official.gz", root / "edited.gz"
    original = _scores(root / "forward", cases, write_panel(corpus, cases))
    reverse = _scores(root / "reverse", edited, write_panel(alternate, edited))
    return str(corpus), str(alternate), (original, reverse)


def test_constrained_paths_deduplicate_children_and_weight_conversations_equally(tmp_path):
    cases = [
        _case("2-1-0", ["dog", "cat"]),
        _case("4-1-0", ["aaa", "aab", "ab", "b"]),
        _case("4-1-1", ["a", "b", "c", "d"]),
    ]
    corpus, alternate, pair = _panels(tmp_path, cases)
    overall, duplicate, _, _, four, _ = summarize(corpus, alternate, [pair, pair])
    # The unbalanced binary tree has leaf depths 3,3,2,1. The flat tree has
    # one four-way choice, so a 3:1 advantage gives a path probability of 1/2.
    binary_loss = math.log2(4 / 3)
    assert four["uniform_answers_ce_bits"] == 2
    assert four["uniform_children_ce_bits"]["value"] == pytest.approx((2.25 + 2) / 2)
    assert four["full_ce_bits"]["value"] == pytest.approx((2.25 * binary_loss + 1) / 2)
    assert four["full_ce_bits"]["low"] == pytest.approx(2.25 * binary_loss)
    assert four["full_ce_bits"]["high"] == pytest.approx(1)
    assert overall["full_ce_bits"]["value"] == pytest.approx((3.25 * binary_loss + 1) / 3)
    assert overall["short_ce_bits"]["value"] == pytest.approx((1 + 2.25 + 2) / 3)
    assert overall["full_accuracy"]["value"] == 1
    assert overall["short_accuracy"]["value"] == pytest.approx(1 / 3)
    assert duplicate["delta_full_ce_bits"]["low"] == duplicate["delta_full_ce_bits"]["high"] == 0


def test_inconsistent_reversed_evidence_cannot_be_normalized_as_a_tree(tmp_path):
    corpus, alternate, pair = _panels(tmp_path, [_case("4-1-0", ["aaa", "aab", "ab", "b"])])
    forward, reverse = pair
    rows = [json.loads(line) for line in reverse.read_text().splitlines()]
    for row in rows:
        if row["uid"].endswith("/ask-4"):
            # All three foils start with the same token 'a'.
            row["logp_pairs"][0][1] = math.log(0.2)
    reverse.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Repeated next token"):
        summarize(corpus, alternate, [pair])
    # Both 'aaa' and 'aab' share a token with 'ab'. They cannot diverge at zero.
    for path in (forward, reverse):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if path == forward or row["uid"].endswith("/ask-1"):
                row["prefix_tokens"][0] = 0
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Inconsistent answer prefixes"):
        summarize(corpus, alternate, [pair])
