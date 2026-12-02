# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Protect exact answer replay and full prediction-route alignment."""

import numpy as np
import torch

from experiments.post_training.structure_closure.serving_replay import FrozenAnswerProcessor, full_prediction_routes


def test_forcing_keeps_the_archived_ids_and_preserves_the_raw_distribution():
    answer = [2, 0, 3]
    processor = FrozenAnswerProcessor(answer)
    emitted = []
    retained_raw = []
    for original in (
        torch.tensor([4.0, 2.0, -1.0, 0.0]),
        torch.tensor([-2.0, 4.0, 1.0, 0.0]),
        torch.tensor([3.0, 2.0, 1.0, -4.0]),
    ):
        raw = original.log_softmax(-1)
        forced = processor(emitted, original.clone())
        selected = int(forced.argmax())
        emitted.append(selected)
        retained_raw.append(float(raw[selected]))
        assert forced.isfinite().sum() == 1
        torch.testing.assert_close(forced[selected], original[selected], rtol=0, atol=0)
        assert float(forced.log_softmax(-1)[selected]) == 0.0
    assert emitted == answer
    assert all(value < -1 for value in retained_raw)


def test_full_routes_cover_the_final_prompt_prediction_and_variable_answer_lengths():
    for prompt, response in ((3, 2), (2, 4)):
        rows = prompt + response - 1
        captured = np.stack([np.broadcast_to(np.arange(8) + index * 8, (48, 8)) for index in range(rows)])
        full = full_prediction_routes(captured, prompt, response)
        np.testing.assert_array_equal(full[:-1], captured)
        np.testing.assert_array_equal(full[prompt - 1 : -1], captured[-response:])
        np.testing.assert_array_equal(full[-1], captured[-1])
