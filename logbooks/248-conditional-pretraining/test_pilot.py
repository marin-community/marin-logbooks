# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from levanter.grug.sharding import compact_grug_mesh
from pilot import Arm, Conditional, diagnostic_labels, prefix_mask

from experiments.grug.base.model import GrugModelConfig


def test_isolation_at_refresh_and_document_boundary():
    # [control, control, text, text] [control, text] | [control, text]
    doc = jnp.array([[0, 0, 0, 0, 0, 0, 1, 1]])
    segment = jnp.array([[0, 0, 0, 0, 1, 1, 0, 0]])
    roles = jnp.array([[True, True, False, False, True, False, True, False]])
    mask = prefix_mask(doc, segment, roles, Arm.ISOLATED)[0]
    allowed = [np.flatnonzero(row).tolist() for row in np.asarray(mask)]
    assert allowed == [[0, 1], [0, 1], [0, 1, 2], [0, 1, 2, 3], [4], [2, 3, 4, 5], [6], [6, 7]]
    normal = prefix_mask(doc, segment, roles, Arm.PREFIX)[0]
    assert np.flatnonzero(normal[4]).tolist() == [0, 1, 2, 3, 4]
    assert np.flatnonzero(normal[7]).tolist() == [6, 7]


@pytest.mark.parametrize("arm", list(Arm))
def test_predictions_at_segment_boundary(arm):
    with jax.set_mesh(compact_grug_mesh()):
        cfg = GrugModelConfig(
            vocab_size=64, hidden_dim=32, intermediate_dim=96, num_layers=2, num_heads=1, num_kv_heads=1
        )
        model = Conditional.init(cfg, arm, seed=248)
        tokens = jnp.arange(16).reshape(1, 2, 8)
        ids, _ = diagnostic_labels(tokens)
        logits, predicted = model(tokens, ids)
        # Keep controls fixed. A target token may only affect later logits.
        edited, _ = model(tokens.at[0, 1, 0].set(43), ids)
        np.testing.assert_array_equal(logits[0, 1, 0], edited[0, 1, 0])
        assert not np.allclose(logits[0, 1, 1], edited[0, 1, 1])
        earlier, _ = model(tokens.at[0, 0, -1].set(43), ids)
        assert not np.allclose(logits[0, 1, 0], earlier[0, 1, 0])
        refreshed, new_prediction = model(tokens, ids.at[0, 1, 0].set(42))
        np.testing.assert_array_equal(logits[0, 0], refreshed[0, 0])
        np.testing.assert_array_equal(predicted, new_prediction)
        assert not np.allclose(logits[0, 1, 0], refreshed[0, 1, 0])
