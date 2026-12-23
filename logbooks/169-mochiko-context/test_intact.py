# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

import jax.numpy as jnp
import numpy as np
import pytest
from levanter.data.text.examples import GrugLmExample

from .intact import SEQUENCE, Archive, IntactRows, replace_slot


def _save(path, **arrays):
    np.savez_compressed(path, **arrays)
    return Archive(str(path), hashlib.sha256(path.read_bytes()).hexdigest())


def test_intact_replacements_join_the_same_slots_without_moving_other_sequences(tmp_path):
    first = np.full(SEQUENCE, 11, dtype=np.int32)
    second = np.full(SEQUENCE, 21, dtype=np.int32)
    first[300], second[280] = 9, 9
    hashes = np.stack([np.frombuffer(hashlib.sha256(ids).digest(), np.uint8) for ids in (second, first)])
    same = np.stack([np.full_like(first, i) for i in (37, 38)])
    natural = np.stack([np.full_like(first, i) for i in (81, 82, 83)])
    plan = _save(tmp_path / "plan.npz", tokens=same, hashes=hashes)
    source = _save(tmp_path / "natural.npz", tokens=natural)
    a, b = (GrugLmExample.causal(jnp.array(ids), eos_id=9, sliding_window=1024) for ids in (first, second))
    other = GrugLmExample.causal(jnp.array(first).at[0].set(87), eos_id=9)
    for arm, expected in [(IntactRows(plan), same), (IntactRows(plan, source), natural)]:
        table = arm.table(eos=9, vocabulary=100)
        replaced = [replace_slot(row, table=table) for row in (a, other, b, a)]
        assert replaced[1] is other
        for i, original, target in [(0, a, 1), (2, b, 0), (3, a, 1)]:
            result = replaced[i]
            np.testing.assert_array_equal(result.tokens, expected[target])
            np.testing.assert_array_equal(result.loss_weight, original.loss_weight)
            assert result.attn_mask.sliding_window == 1024
            assert result.attn_mask.segment_ids is not None
            for segment in result.attn_mask.segment_ids:
                np.testing.assert_array_equal(segment, np.zeros_like(first))

    np.savez_compressed(tmp_path / "natural.npz", tokens=natural[::-1])
    with pytest.raises(ValueError, match="Unexpected contents"):
        IntactRows(plan, source).table(eos=9, vocabulary=100)
