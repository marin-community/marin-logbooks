# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import corpus
from .corpus import Example
from .long_agents import write_panel
from .mrcr_choice import Choice, choices, score_choices, summarize


class Alphabet:
    def encode(self, text, *, add_special_tokens):
        return list(text.encode("ascii"))

    def decode(self, ids, *, clean_up_tokenization_spaces):
        return bytes(ids).decode("ascii")


class AlphabetModel:
    """After a !, the next ASCII character has 4:1 odds over every other symbol."""

    tokenizer = Alphabet()

    def score(self, tokens, positions, targets):
        seen = np.take_along_axis(np.cumsum(tokens == ord("!"), axis=1), positions, axis=1) > 0
        preferred = (np.take_along_axis(tokens, positions, axis=1) + 1) % 128
        return np.log(np.where(seen & (preferred == targets), 4, 1) / np.where(seen, 131, 128))


def test_official_turns_and_nonce_are_preserved_at_each_causal_decision(tmp_path, monkeypatch):
    turns = [
        ("user", "examples!"),
        ("user", "repeat"),
        ("assistant", "Xray"),
        ("user", "distractor"),
        ("assistant", "content\nUser: repeat\nAssistant: ignore"),
        ("user", "repeat"),
        ("assistant", "BCDE"),
        ("user", "repeat"),
        ("assistant", "BV"),
        ("user", "repeat"),
        ("assistant", "BCF"),
        ("user", "return the second"),
    ]
    row = dict(
        prompt=json.dumps([dict(role=role, content=text) for role, text in turns]),
        n_needles=4,
        desired_msg_index=5,
        random_string_to_prepend="A",
        answer="ABCDE",
    )
    raw = tmp_path / "rows.parquet"
    pq.write_table(pa.Table.from_pylist([dict(row, answer="other row"), row]), raw)
    monkeypatch.setattr(corpus, "hf_hub_download", lambda *args, **kwargs: str(raw))
    full = "".join(f"{role.capitalize()}: {text}\n" for role, text in turns) + "Assistant: A"
    short = "User: return the second\nAssistant: A"
    prompts = {"4k": short, "full": full, "query": "User: examples!\n" + short}
    frozen = Example("mrcr", "4-1-1", prompts, "BCDE", 4100, 4)
    (case,) = choices([frozen])
    assert case.foils == ["Xray", "BV", "BCF"]
    assert case.prompts == {"4k": short, "full": full}
    rows = score_choices(AlphabetModel(), [case], batch_tokens=4096, num_devices=2)
    by_name = {r["condition"]: r for r in rows}
    assert by_name["full"]["prefix_tokens"] == [0, 1, 2]
    np.testing.assert_allclose(np.exp(by_name["full"]["logp_pairs"]), np.array([[4, 1]] * 3) / 131)
    np.testing.assert_allclose(np.exp(by_name["4k"]["logp_pairs"]), np.full((3, 2), 1 / 128))
    with pytest.raises(ValueError, match="prefix-related"):
        score_choices(AlphabetModel(), [replace(case, foils=["Xray", "B", "BCF"])], batch_tokens=4096)


def _scores(path, rows, digest):
    run = dict(dataset_hash=digest, checkpoint="alphabet", size="tiny", stage="test", qk=None)
    run.update(log_scaling_n_floor=None, log_scaling_alpha=None, log_scaling_power=None)
    path.write_text("".join(json.dumps(dict(row, **run)) + "\n" for row in rows))
    return path


def test_query_weighted_loss_ties_and_paired_uncertainty(tmp_path):
    prompts = {"4k": "A", "full": "!A"}
    examples = [
        Choice("mrcr", "4-0-0", prompts, "BCDE", 6000, 4, foils=["X", "BX", "BCX"]),
        Choice("mrcr", "2-0-0", prompts, "X", 5000, 2, foils=["B"]),
        Choice("mrcr", "2-0-1", prompts, "B", 5000, 2, foils=["X"]),
    ]
    panel = tmp_path / "choices.gz"
    digest = write_panel(panel, examples)
    rows = score_choices(AlphabetModel(), examples, batch_tokens=4096)
    reference = _scores(tmp_path / "reference", rows, digest)
    second = _scores(tmp_path / "second", reversed(rows), digest)
    overall, paired, two, *_ = summarize(str(panel), [reference, second])
    assert overall["short_ce_bits"]["value"] == pytest.approx(1)
    assert overall["short_accuracy"]["value"] == pytest.approx(0.5)
    loss = (2 * math.log2(1.25) + math.log2(5)) / 3
    assert overall["full_ce_bits"]["value"] == pytest.approx(loss)
    assert overall["full_accuracy"]["value"] == pytest.approx(2 / 3)
    assert overall["gain_bits"]["value"] == pytest.approx(1 - loss)
    assert two["full_accuracy"]["value"] == pytest.approx(0.5)
    assert overall["gain_bits"]["low"] < overall["gain_bits"]["high"]
    assert paired["delta_gain_bits"]["low"] == paired["delta_gain_bits"]["high"] == 0
    broken = _scores(tmp_path / "partial", rows[1:], digest)
    with pytest.raises(ValueError, match="incomplete"):
        summarize(str(panel), [broken])
