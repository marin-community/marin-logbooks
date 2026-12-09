import pickle

import torch
from skyrl_train.trainer import without_score_centering_heads
from skyrl_train.training_batch import TrainingInputBatch


def _batch(with_heads: bool) -> TrainingInputBatch:
    fields = {
        "loss_mask": torch.tensor([[1, 1, 0]]),
        "action_log_probs": torch.tensor([[-0.5, -1.0, 0.0]]),
        "rollout_logprobs": torch.tensor([[-0.4, -1.1, 0.0]]),
    }
    if with_heads:
        fields["score_topk_indices"] = torch.zeros((1, 3, 4), dtype=torch.int32)
        fields["score_behavior_logprobs"] = torch.zeros((1, 3, 4))
        fields["score_old_logprobs"] = torch.zeros((1, 3, 4))
    batch = TrainingInputBatch(fields)
    batch.metadata = {"response_length": 3}
    return batch


def test_dump_drops_heads_and_keeps_control_fields_byte_for_byte():
    control = _batch(with_heads=False)
    dumped = without_score_centering_heads(_batch(with_heads=True))
    assert sorted(dumped) == sorted(control)
    assert dumped.metadata == control.metadata
    assert pickle.dumps(dumped) == pickle.dumps(control)


def test_dump_without_heads_is_unchanged():
    control = _batch(with_heads=False)
    assert without_score_centering_heads(control) is control
