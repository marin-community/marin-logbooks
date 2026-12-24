# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare curriculum and metadata predictions against actual Levanter reads."""

from collections import Counter

import numpy as np
import pytest
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset

from .curriculum import Curriculum, Order, OrderedMixture
from .mix_audit import exposure


@pytest.fixture
def streams():
    # The short, long and tiny unsplit sources wrap at different, non-block-aligned offsets.
    lengths = {"A/short": 57, "A/long": 21, "B/short": 14, "B/long": 33, "C": 4}
    mix = MixtureDataset(
        datasets={name: ListAsyncDataset([(name, i) for i in range(length)]) for name, length in lengths.items()},
        weights={name: 1.0 for name in lengths},
        block_size=50,
        key=51,
        first_index=837,
    )
    return mix, np.array(list(lengths.values()))


def test_opposite_orders_preserve_every_cell_and_the_same_wrapped_rows_across_blocks(streams):
    mix, _ = streams
    indices = list(range(837, 837 + 240))
    original = mix.as_sync_dataset().get_batch(indices)
    quotas = []
    for order, sign in [(Order.LONG_FIRST, 1), (Order.SHORT_FIRST, -1)]:
        # Each half contains 100 examples. The interval cuts across both boundary blocks.
        spec = Curriculum(order, 2, 22)
        ordered = OrderedMixture(mix, spec, 10)
        rows = ordered.as_sync_dataset().get_batch(indices)
        assert rows[:20] == original[:20] and rows[220:] == original[220:]
        assert sorted(rows) == sorted(original)
        changed = Counter()
        for i, ((source, slot), (name, position)) in enumerate(zip(original, rows, strict=True)):
            assert source.partition("/")[0] == name.partition("/")[0]
            if source == name:
                assert slot == position
            else:
                assert name.endswith("/long") == ((i < 120) == (sign == 1))
                changed[name.partition("/")[0], i < 120] += 1
        assert changed.total() == 20
        quotas.append(changed)

        retry = OrderedMixture(mix, spec, 10).as_sync_dataset()
        assert retry.get_batch(indices[113:180][::-1]) == rows[113:180][::-1]
        swapped = next(i for i, row in enumerate(rows) if row != original[i])
        assert retry[indices[swapped]] == rows[swapped]
    assert quotas[0] == quotas[1]


@pytest.mark.parametrize("n", [9, 50, 79, 160, 300])
def test_metadata_counts_match_actual_repeated_slots_and_mixed_streams(streams, n):
    mix, lengths = streams
    observed = mix.as_sync_dataset().get_batch(list(range(837, 837 + n)))
    long_rows = [row for row in observed if row[0].endswith("/long")]
    tiny = sum(name == "C" for name, _ in observed)
    result = exposure(mix, lengths, np.array([0, 1, 0, 1, 0.25]), n)
    assert result.repeat_rows == n - len(set(observed))
    assert result.repeat_long_rows == len(long_rows) - len(set(long_rows))
    assert result.long_rows == len(long_rows)
    assert result.unsplit_rows == tiny
    assert result.estimated_long_share == (len(long_rows) + 0.25 * tiny) / n
