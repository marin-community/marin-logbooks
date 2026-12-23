# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import corpus
from .corpus import Example
from .long_agents import write_panel
from .mrcr import CONDITIONS, summarize, supplement


def test_oracle_keeps_every_repeated_pair_in_order_from_the_selected_official_row(tmp_path, monkeypatch):
    messages = [
        ("user", "examples"),
        ("user", "repeat me"),
        ("assistant", "first"),
        ("user", "other"),
        ("assistant", "unrelated\nUser: repeat me"),
        ("user", "repeat me"),
        ("assistant", "second"),
        ("user", "return the second"),
    ]
    row = dict(
        prompt=json.dumps([dict(role=role, content=content) for role, content in messages]),
        answer="ABCsecond",
        random_string_to_prepend="ABC",
        n_needles=2,
        desired_msg_index=5,
    )
    raw = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([dict(row, answer="wrong row"), row]), raw)
    monkeypatch.setattr(corpus, "hf_hub_download", lambda *args, **kwargs: str(raw))
    preamble = "User: examples\n"
    query = "User: return the second\nAssistant: ABC"
    first = "User: repeat me\nAssistant: first\n"
    second = "User: repeat me\nAssistant: second\n"
    distractor = "User: other\nAssistant: unrelated\nUser: repeat me\n"
    prompts = {"4k": query, "full": preamble + first + distractor + second + query, "query": preamble + query}
    frozen = Example("mrcr", "2-1-1", prompts, "second", 6000, 2)
    (out,) = supplement([frozen])
    assert out == replace(
        frozen,
        prompts={
            **prompts,
            "oracle": preamble + first + second + query,
            "remove_needle": preamble + distractor + query,
        },
    )
    with pytest.raises(ValueError, match="Target mismatch"):
        supplement([replace(frozen, uid="2-1-0")])
    with pytest.raises(ValueError, match="Frozen prompts"):
        supplement([replace(frozen, prompts={**prompts, "full": "changed" + prompts["full"]})])


def _scores(tmp_path, cases):
    panel = tmp_path / "panel.gz"
    rows, examples = [], []
    for index, (needles, distance, tokens, full, isolated, distracted) in enumerate(cases):
        uid = f"{needles}-0-{index}"
        example = Example("mrcr", uid, {k: k for k in CONDITIONS}, "a" * tokens, distance, needles)
        examples.append(example)
        bpt = {"4k": 4, "query": 6, "full": full, "oracle": 6 - isolated, "remove_needle": full + distracted}
        for name, bits in bpt.items():
            rows.append(
                dict(
                    source="mrcr",
                    uid=uid,
                    condition=name,
                    bits=bits * tokens,
                    n_bytes=tokens,
                    n_tokens=tokens,
                    target_hash=hashlib.sha256(example.target.encode()).hexdigest(),
                    prompt_hash=hashlib.sha256(name.encode()).hexdigest(),
                    distance=distance,
                    needles=needles,
                    greedy_exact=None,
                )
            )
    digest = write_panel(panel, examples)
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(dict(row, dataset_hash=digest)) + "\n" for row in rows))
    return panel, path


def test_pooled_perplexity_and_recovery_use_token_totals_with_stratified_intervals(tmp_path):
    # The two 2-needle cases straddle the first distance boundary. Every stratum is a singleton.
    panel, path = _scores(
        tmp_path,
        [
            (2, 32768, 1, 5, 3, 1.5),
            (2, 32769, 3, 1, 1, 1.5),
            (4, 32768, 2, 2, 1, 1),
            (8, 32768, 2, 2, 1, 1),
        ],
    )
    other = tmp_path / "more-tokens.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    other.write_text("".join(json.dumps(dict(r, n_tokens=2 * r["n_tokens"])) + "\n" for r in reversed(rows)))
    by_group = {(r.model, r.needles): r for r in summarize(panel, [path, other])}
    overall = by_group[str(path), None]
    assert overall.ppl["full"].value == pytest.approx(4)
    assert overall.ppl["remove_needle"].value == pytest.approx(2**3.25)
    assert overall.ppl["4k"].value == pytest.approx(16)
    assert overall.isolated_gain_nats.value == pytest.approx(1.25 * math.log(2))
    assert overall.recovery is not None
    assert overall.recovery.low == overall.recovery.high == 1
    assert overall.passes_prior_gate
    assert by_group[str(path), 2].distracted_gain_nats.value == pytest.approx(1.5 * math.log(2))
    assert by_group[str(other), None].ppl["full"].value == pytest.approx(2)
    assert by_group[str(other), None].recovery == overall.recovery


def test_paired_resampling_cancels_proportional_contrasts_without_clipping_recovery(tmp_path):
    panel, path = _scores(tmp_path, [(2, 8192, 1, 1, 1, 2), (2, 8192, 5, 1, 3, 6)])
    overall = summarize(panel, [path])[0]
    assert overall.isolated_gain_nats.low < overall.isolated_gain_nats.high
    assert overall.recovery is not None
    assert overall.recovery.low == overall.recovery.high == 2


def test_rare_zero_oracle_draws_invalidate_an_otherwise_positive_ratio(tmp_path):
    panel, path = _scores(tmp_path, [(2, 8192, 1, 1, i % 2, 1) for i in range(8)])
    overall = summarize(panel, [path])[0]
    assert overall.isolated_gain_nats.low > 0
    assert 0.99 < overall.positive_fraction < 1
    assert overall.zero_denominators > 0
    assert overall.recovery is None
