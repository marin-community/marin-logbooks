# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from experiments.reap.calibration import (
    END_OF_TURN,
    HELD_OUT,
    START_HEADER,
    TRAINED_SAMPLES,
    cut_prompt,
    sample_positions,
    source_quotas,
)
from experiments.reap.mix import MIX, SAMPLES_PER_PROMPT


def conversation(turns: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Turns of ``(role, words)``: a header, unique word tokens and an end marker. Assistant text is trained."""
    tokens, own = [128000], [False]
    for role, words in turns:
        body = list(range(len(tokens), len(tokens) + words))
        tokens += [START_HEADER, *body, END_OF_TURN]
        own += [False] + [role == "assistant"] * (words + 1)
    return np.array(tokens), np.append(np.array(own)[1:], False)


TURNS = [("system", 20), ("user", 20)] + [("assistant", 30), ("tool", 10)] * 10 + [("assistant", 30)]


@pytest.mark.parametrize("late", [False, True])
def test_a_long_conversation_is_cut_to_end_with_an_assistant_turn(late):
    tokens, trained = conversation(TURNS)
    cut, mask = cut_prompt(tokens, trained, 200, late=late)
    assert len(cut) == len(mask) <= 200
    assert cut[-1] == END_OF_TURN and mask[-2]
    assert cut[:45].tolist() == tokens[:45].tolist()
    assert (tokens[-2] in cut) == late


def test_the_mask_still_marks_the_same_trained_tokens_after_a_late_cut():
    tokens, trained = conversation(TURNS)
    cut, mask = cut_prompt(tokens, trained, 200, late=True)
    words = set(tokens[1:][trained[:-1]].tolist()) - {END_OF_TURN}
    assert set(cut[1:][mask[:-1]].tolist()) - {END_OF_TURN} == words & set(cut.tolist())


def test_a_short_conversation_is_kept_whole():
    tokens, trained = conversation(TURNS)
    assert cut_prompt(tokens, trained, len(tokens), late=True)[0] is tokens


def test_samples_prefer_trained_positions_and_fill_up_from_the_rest():
    rng = np.random.default_rng(0)
    trained = np.arange(1000) >= 500
    positions = sample_positions(trained, rng)
    assert len(set(positions.tolist())) == SAMPLES_PER_PROMPT and positions.min() > 0
    assert trained[positions].sum() == TRAINED_SAMPLES
    few = np.arange(1000) >= 990
    assert few[sample_positions(few, rng)].sum() == 10
    assert (sample_positions(np.arange(50) >= 1, rng) >= 0).sum() == 49


def test_quotas_add_up_and_stay_within_a_small_source():
    catalog = {
        name: {"ledger": {"shard_rows": {"a": rows}}}
        for name, rows in {
            "sft/source/open_swe_traces/x": 9000,
            "sft/source/open_swe_traces/y": 9000,
            "sft/source/nemotron_sft_v3/swe_v1/r": 9000,
            "sft/source/nemotron_sft_v3/swe_v2/o": 9000,
            "sft/source/calibforge-relay/t": 30,
            "sft/source/agenttrove": 9000,
            "sft/source/glm-5.2-kernelgym-rollouts": 9000,
        }.items()
    }
    quotas = source_quotas(catalog, MIX["swe_agentic"], 2458)
    assert sum(quotas.values()) == 2458
    assert quotas["sft/source/calibforge-relay/t"] == 20


def test_the_mix_has_8192_prompts():
    assert sum(category.prompts for category in MIX.values()) == 8192
    assert HELD_OUT < 8192
