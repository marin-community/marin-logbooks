# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset
from levanter.data.text.examples import GrugLmExample

from .tail import audit_rows, reweight_example


@pytest.mark.parametrize("factor", [0.5, 3.0])
def test_weights_follow_visible_keys_and_preserve_document_totals(factor):
    # Two runs share segment ID 3. A short prefix and padding shift the long document's origin.
    segments = np.repeat([3, -1, 3, 4], [510, 40, 62_000, 2_986]).astype(np.int32)
    weights = np.linspace(0.2, 1.6, len(segments), dtype=np.float32)
    weights[20_000:21_000] = 0
    weights[50_000:51_000] = 0
    row = GrugLmExample.causal(
        jnp.arange(len(segments)), segment_ids=jnp.asarray(segments), loss_weight=jnp.asarray(weights)
    )
    result = reweight_example(row, factor=factor)
    assert result.tokens is row.tokens and result.attn_mask is row.attn_mask
    original = np.asarray(row.loss_weight)
    actual = np.asarray(result.loss_weight)
    expected = original.astype(np.float64)
    n = np.arange(len(segments)) - 550 + 1
    middle = (16_384 < n) & (n <= 49_152)
    tail = (49_152 < n) & (n < 62_000)
    mass = expected[middle | tail].sum()
    expected[tail] *= factor
    expected[middle | tail] *= mass / expected[middle | tail].sum()
    np.testing.assert_allclose(actual, expected, rtol=1e-7)
    np.testing.assert_array_equal(actual[~(middle | tail)], original[~(middle | tail)])
    assert actual[middle | tail].sum(dtype=np.float64) == pytest.approx(mass, rel=1e-7)


def test_eligibility_excludes_eos_transitions_and_unscored_targets():
    # CausalLmDataset creates segments from EOS after assigning prediction weights.
    # Only the 49,154-token document has a same-document prediction past 49,152.
    rows = []
    for length in [49_153, 49_154]:
        tokens = np.ones(65_536, dtype=np.int32)
        tokens[length - 1] = 99
        rows.append({"input_ids": tokens})
    dataset = CausalLmDataset(ListAsyncDataset(rows), Axis("position", 65_536), eos_id=99)
    short, long = dataset.as_sync_dataset().get_batch([0, 1])
    assert reweight_example(short, factor=3) is short
    masked = dataclasses.replace(long, loss_weight=long.loss_weight.at[49_152].set(0))
    assert reweight_example(masked, factor=3) is masked
    result = reweight_example(long, factor=3)
    weights = np.asarray(result.loss_weight)
    assert weights[49_152] == pytest.approx(3 * weights[49_151])
    assert weights[49_153] == long.loss_weight[49_153] == 1
    report = audit_rows([short, long, masked], factor=3)
    assert report.changed_rows == 1
    assert report.before.excluded == report.after.excluded == 3
    assert report.before.over_48k == 1
    assert report.after.over_48k == pytest.approx(weights[49_152])


def test_full_row_audit_counts_the_final_unscored_token_once():
    example = GrugLmExample.causal(jnp.arange(65_536))
    report = audit_rows([example], factor=3.0)
    assert report.before.through_16k == report.after.through_16k == 16_384
    assert report.before.over_16k_through_48k == 32_768
    assert report.before.over_48k == 16_383
    assert report.after.over_48k / 65_535 == pytest.approx(0.4499867)
    assert report.after.over_16k_through_48k + report.after.over_48k == pytest.approx(49_151)
