# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import torch
from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.utils.advantage_estimators import compute_rloo_n_outcome_advantage

invariant = GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=8, minimum_group_size=2)
rewards = torch.tensor([[1.0]] + [[0.0]] * 7)
mask = torch.ones_like(rewards)
mask[-1, 0] = 0.0
advantages, _ = compute_rloo_n_outcome_advantage(
    token_level_rewards=rewards,
    response_mask=mask,
    index=np.zeros(8, dtype=int),
    exclude_from_baseline=np.array([False] * 7 + [True]),
    group_advantage_invariant=invariant,
)
np.testing.assert_allclose(advantages.flatten().tolist(), [1] + [-1 / 6] * 6 + [0], atol=1e-6)
print(json.dumps({"marin_rloo_n": advantages.flatten().tolist()}))
