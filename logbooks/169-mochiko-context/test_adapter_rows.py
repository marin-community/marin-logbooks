# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp
import numpy as np
from levanter.data.text.examples import GrugLmExample

from .adapter_rows import intact_rows
from .pool_audit import Anchors


def test_intact_rows_reject_packing_duplicate_and_shifted_anchor():
    ids = jnp.arange(128)
    anchors = Anchors()
    anchors.add("code", "a", np.arange(17, 81))
    first = GrugLmExample.causal(ids + 200, loss_weight=jnp.arange(128, dtype=jnp.float32) / 128)
    last = GrugLmExample.causal(ids + 100)
    stream = [
        GrugLmExample.causal(ids + 300, segment_ids=ids // 64),
        first,
        GrugLmExample.causal(ids),
        first,
        last,
    ]
    tokens, weights, counts = intact_rows(iter(stream), anchors, 2)
    np.testing.assert_array_equal(tokens, [first.tokens, last.tokens])
    np.testing.assert_array_equal(weights, [first.loss_weight, last.loss_weight])
    assert counts == dict(selected=2, packed=1, duplicates=1, scanned=5, overlap=1)
