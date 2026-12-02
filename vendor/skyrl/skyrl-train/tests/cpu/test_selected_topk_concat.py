"""Failed, fully excluded rows carry no fabricated selected-token evidence."""

import numpy as np
import pytest

from skyrl_train.trajectory_runners.trajectory_processing import concatenate_trajectory_batches


def batches():
    scored = {
        "prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]],
        "rewards": [1.0], "rollout_logprobs": [np.array([-0.2], dtype=np.float32)],
        "exclude_from_baseline": [False], "exception_types": [None],
        "student_topk_indices": [np.array([[2, 3]], dtype=np.int64)],
        "behavior_topk_logprobs": [np.array([[-0.2, -2.0]], dtype=np.float32)],
    }
    failed = {
        "prompt_token_ids": [[1]], "response_ids": [[4, 5]], "loss_masks": [[0, 0]],
        "rewards": [0.0], "exclude_from_baseline": [True], "exception_types": ["AgentTimeoutError"],
    }
    return scored, failed


@pytest.mark.parametrize("reverse", [False, True])
def test_timeout_rows_concatenate_without_creating_topk_evidence(reverse):
    scored, failed = batches()
    inputs = [failed, scored] if reverse else [scored, failed]
    combined = concatenate_trajectory_batches(inputs, require_rollout_logprobs=True)
    combined = concatenate_trajectory_batches([combined], require_rollout_logprobs=True)
    good, bad = (1, 0) if reverse else (0, 1)
    np.testing.assert_array_equal(combined["student_topk_indices"][good], scored["student_topk_indices"][0])
    np.testing.assert_array_equal(combined["behavior_topk_logprobs"][good], scored["behavior_topk_logprobs"][0])
    assert combined["student_topk_indices"][bad].tolist() == [[-1, -1], [-1, -1]]
    assert combined["behavior_topk_logprobs"][bad].tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert combined["loss_masks"][bad] == [0, 0]
    assert combined["exception_types"][bad] == "AgentTimeoutError"
    assert combined["exclude_from_baseline"][bad]


@pytest.mark.parametrize("defect", ["eligible", "partial"])
def test_missing_active_or_partial_topk_evidence_remains_an_error(defect):
    scored, failed = batches()
    failed["rollout_logprobs"] = [np.zeros(2, dtype=np.float32)]
    if defect == "eligible":
        failed.update(loss_masks=[[1, 1]], exclude_from_baseline=[False])
    else:
        failed["student_topk_indices"] = [np.full((2, 2), -1, dtype=np.int64)]
    with pytest.raises(ValueError, match="missing rollout scores"):
        concatenate_trajectory_batches([scored, failed], require_rollout_logprobs=True)
