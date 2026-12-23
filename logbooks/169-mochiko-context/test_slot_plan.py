# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import hashlib
import io

import jax.numpy as jnp
import numpy as np
import pytest
from fray.cluster import ResourceConfig
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.trainer import TrainerConfig

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.train import GrugRunConfig, GrugTrainerConfig

from .intact import replace_slot
from .pool_audit import Anchors, Exposure
from .slot_plan import archive, named_rows, plan


def _row(value, *, split=False, length=128, anchor=None):
    tokens = jnp.full(length, value, dtype=jnp.int32)
    if anchor is not None:
        tokens = tokens.at[13 : 13 + len(anchor)].set(anchor)
    segments = jnp.arange(length) // (length // 2) if split else jnp.zeros_like(tokens)
    return GrugLmExample.causal(tokens, segment_ids=segments)


def _digest(row):
    return hashlib.sha256(np.asarray(row.tokens, dtype=np.int32).tobytes()).digest()


def test_archive_matches_only_unique_uncontaminated_fragmented_long_slots_to_the_same_cell():
    anchors = Anchors()
    span = np.arange(200, 264, dtype=np.int32)
    anchors.add("code", "one", span)
    a, b, duplicate = [_row(n, split=True, length=65536) for n in (1, 2, 3)]
    existing = _row(4, length=65536)
    originals = [
        ("a/long", a),
        ("b/long", b),
        ("b/long", duplicate),
        ("a/short", duplicate),
        ("b/long", existing),
        ("a/long", _row(5, split=True, length=65536, anchor=span)),
        ("b/short", _row(6, split=True, length=65536)),
        ("c/long", _row(7, split=True, length=65536)),
    ]
    first, second = [_row(n, length=65536) for n in (11, 12)]
    supply = [
        ("a/long", existing),
        ("a/long", _row(13, length=65536, anchor=span)),
        ("a/long", _row(14, split=True, length=65536)),
        ("a/short", _row(15, length=65536)),
        ("a/long", first),
        ("b/long", first),
        ("unneeded/long", second),
        ("b/long", second),
    ]
    hashes, tokens, report = plan([*originals, *supply], anchors, horizon=len(originals), max_pairs=4)
    with np.load(io.BytesIO(archive(hashes, tokens)), allow_pickle=False) as restored:
        assert set(restored.files) == {"hashes", "tokens"}
        assert restored["hashes"].shape == (2, 32) and restored["hashes"].dtype == np.uint8
        assert restored["tokens"].shape == (2, 65536) and restored["tokens"].dtype == np.int32
        pairs = dict(zip(map(bytes, restored["hashes"]), restored["tokens"], strict=True))
        np.testing.assert_array_equal(pairs[_digest(a)], first.tokens)
        np.testing.assert_array_equal(pairs[_digest(b)], second.tokens)
    assert report["replaced_share"] == 0.25
    assert report["overlap"] == {"code": 1}
    assert report["repeated_candidates"] == report["overlapping_candidates"] == 1
    assert report["supply"]["duplicates"] == 2
    assert report["supply"]["in_horizon"] == report["supply"]["overlap"] == 1
    assert report["selected_before"]["after_48k"] == 0
    # Grug masks one internal boundary and the final predictor in each original slot.
    assert report["selected_after"]["after_63k"] == pytest.approx(1023 / 65534)
    assert report["after"]["weight_after_48k"] - report["before"]["weight_after_48k"] == 2 * 16383


def test_projected_mass_uses_the_original_slots_loss_mask():
    original = _row(1, split=True, length=65536)
    original = dataclasses.replace(original, loss_weight=original.loss_weight.at[60000:].set(0.0))
    rows = [("a/long", original), ("a/long", _row(2, length=65536))]
    hashes, tokens, report = plan(rows, Anchors(), horizon=1, max_pairs=1)
    changed = replace_slot(original, table={bytes(hashes[0]): tokens[0]})
    actual = Exposure()
    actual.add(changed, Anchors())
    assert report["after"]["active_weight"] == actual.active_weight
    assert report["after"]["weight_after_48k"] == actual.after_48k
    assert report["after"]["weight_after_63k"] == actual.after_63k == 0


def test_capped_selection_and_natural_source_order_are_independent_of_which_cell_supplies_first():
    horizon = [(name, _row(i, split=True)) for i, name in enumerate(["a/long", "b/long"] * 8)]
    a = [("a/long", _row(i)) for i in range(21, 29)]
    b = [("b/long", _row(i)) for i in range(31, 39)]
    one = plan([*horizon, *a, *b], Anchors(), horizon=len(horizon), max_pairs=7)
    two = plan([*horizon, *b, *a], Anchors(), horizon=len(horizon), max_pairs=7)
    assert archive(*one[:2]) == archive(*two[:2])
    assert len(set(map(bytes, one[0]))) == 7
    assert one[2]["selected_cells"] == 2
    assert sum(one[2]["selected_by_quarter"]) == 7


@pytest.mark.parametrize("data_seed", [None, 65536])
def test_named_rows_match_actual_shuffled_cells_after_nonzero_phase_offset(data_seed):
    sources = {"a/long": 11, "b/short": 12, "plain": 13}
    data = LmDataConfig(
        components={
            name: DirectDatasetComponent(datasets={"train": ListAsyncDataset([_row(value)] * 16)})
            for name, value in sources.items()
        },
        mixture_start_step=19,
        mixture_block_size=8,
        shuffle=True,
    )
    config = GrugRunConfig(
        model=GrugModelConfig(vocab_size=64, max_seq_len=128, sliding_window=32),
        data=data,
        trainer=GrugTrainerConfig(trainer=TrainerConfig(train_batch_size=2, seed=23), data_seed=data_seed),
        resources=ResourceConfig.with_cpu(),
    )
    rows = list(named_rows(config, rows=19))
    assert len(rows) == 19
    assert {source for source, _ in rows} == set(sources)
    assert all(sources[source] == int(row.tokens[0]) for source, row in rows)
