# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import replace
from os.path import commonprefix

import pytest

from .long_agents import write_panel
from .mrcr_choice import Choice
from .mrcr_swap import summarize, swaps


def _example(uid, answers):
    history = "User: Examples mention the 2nd (1 indexed) song."
    history += "".join(f"\nUser: A song\nAssistant: {answer}\n" for answer in answers)
    query = "\nUser: Prepend ABC to the 2nd (1 indexed) song. No more text.\nAssistant: ABC"
    prompts = {"4k": query, "full": history + query}
    return Choice("mrcr", uid, prompts, answers[1], 5000, len(answers), foils=answers[:1] + answers[2:])


def test_only_final_ordinal_changes_and_each_reverse_pair_retains_the_original_answer():
    ex = _example("4-1-0", ["apple", "apricot", "art", "tea"])
    alternates = swaps(ex)
    assert [alt.target for alt in alternates] == ex.foils
    for alt, ordinal in zip(alternates, ("1st", "3rd", "4th"), strict=True):
        for c, text in ex.prompts.items():
            assert alt.prompts[c] == text.replace("ABC to the 2nd", f"ABC to the {ordinal}")
    assert alternates[0].foils == ["apricot", "art", "tea"]
    assert alternates[-1].foils == ["apple", "apricot", "art"]
    with pytest.raises(ValueError, match="answer order"):
        swaps(replace(ex, foils=ex.foils[::-1]))


def _score_file(path, cases, digest, *, swapped):
    # The recent control has a fixed 4:1 preference for the original answer. Only the
    # four-needle full prompt produces a 4:1 preference for whichever answer was requested.
    rows = []
    for ex in cases:
        for c in ("4k", "full"):
            pairs = []
            for _ in ex.foils:
                if not swapped or (c == "full" and ex.needles == 4):
                    probs = (0.8, 0.2)
                else:
                    probs = (0.2, 0.8)
                pairs.append(list(map(math.log, probs)))
            rows.append(
                dict(
                    uid=ex.uid,
                    condition=c,
                    dataset_hash=digest,
                    checkpoint="toy",
                    size="tiny",
                    stage="test",
                    qk=None,
                    log_scaling_n_floor=None,
                    log_scaling_alpha=None,
                    log_scaling_power=None,
                    prompt_tokens=len(ex.prompts[c]),
                    prefix_tokens=[len(commonprefix([ex.target, foil])) for foil in ex.foils],
                    logp_pairs=pairs,
                )
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return path


def test_counterbalancing_cancels_static_bias_and_weights_queries_equally(tmp_path):
    cases = [_example("2-1-0", ["note", "north"]), _example("4-1-0", ["apple", "apricot", "art", "tea"])]
    edited = [alt for ex in cases for alt in swaps(ex)]
    corpus, alternate = tmp_path / "official.gz", tmp_path / "edited.gz"
    original = _score_file(tmp_path / "forward", cases, write_panel(corpus, cases), swapped=False)
    reverse = _score_file(tmp_path / "reverse", edited, write_panel(alternate, edited), swapped=True)
    overall, two, four = summarize(str(corpus), str(alternate), [(original, reverse)])
    assert two["full_shift_bits"]["value"] == pytest.approx(0)
    assert two["full_accuracy"]["value"] == pytest.approx(0.5)
    assert two["full_both_correct"]["value"] == 0
    assert two["full_ce_bits"]["value"] == pytest.approx((math.log2(5) + math.log2(1.25)) / 2)
    assert four["full_shift_bits"]["value"] == pytest.approx(4)
    assert four["full_ce_bits"]["value"] == pytest.approx(math.log2(1.25))
    assert four["full_both_correct"]["value"] == 1
    assert overall["full_accuracy"]["value"] == pytest.approx(0.75)
    assert overall["full_minus_short_shift_bits"]["value"] == pytest.approx(2)
    wrong = [json.loads(line) for line in reverse.read_text().splitlines()]
    wrong[0]["prompt_tokens"] += 1
    reverse.write_text("".join(json.dumps(row) + "\n" for row in wrong))
    with pytest.raises(ValueError, match="prediction position"):
        summarize(str(corpus), str(alternate), [(original, reverse)])
