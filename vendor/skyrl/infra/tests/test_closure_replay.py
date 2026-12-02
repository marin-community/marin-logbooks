"""Verified suffix substitution must never replay routing from a different history."""

import numpy as np
import torch

from skyrl_train.closure_repair import ClosureTarget, ClosureTargetKind
from skyrl_train.closure_training import closure_replay_rows
from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
from skyrl_train.models.megatron_router_replay import dense_replay_targets


def test_short_and_long_repairs_preserve_only_unchanged_route_prefix():
    original = np.tile(np.array([[[1, 2], [3, 4]]], dtype=np.uint8), (5, 1, 1))
    rows = RoutedExpertRows((original, original.copy(), original.copy()), 5, 8)
    repairs = [ClosureTarget(ClosureTargetKind.MISSING_SUFFIX, 2, (90,)),
               ClosureTarget(ClosureTargetKind.MISSING_SUFFIX, 3, (90, 91, 92, 93)), None]
    mapped = closure_replay_rows(rows, repairs, [[1, 2, 90], [1, 2, 3, 90, 91, 92, 93], [1, 2, 3, 4, 5]])
    tensor = mapped.materialize(torch.device('cpu'))
    _, mask = dense_replay_targets(tensor, 3, 11, 7)
    assert mask.sum(1).tolist() == [2, 3, 5]
    np.testing.assert_array_equal(mapped.rows[0][:2], original[:2])
    np.testing.assert_array_equal(mapped.rows[1][:3], original[:3])
    np.testing.assert_array_equal(mapped.rows[2], original)
    assert not mapped.rows[0][2:].any() and not mapped.rows[1][3:].any()
    np.testing.assert_array_equal(rows.rows[0], original)
