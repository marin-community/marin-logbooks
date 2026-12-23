# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
from prime_rl.transports.batch.types import UNVERSIONED, MicroBatchPlan, SampleBody, SampleRef
from prime_rl.transports.payload import build_sample
from tests.unit.orchestrator.test_advantage import _grpo, _make_group

# Manually omit the eighth, infrastructure-failed response for the same eligible set.
advantages = _grpo(_make_group([1.0] + [0.0] * 6))
np.testing.assert_allclose(advantages, [6 / 7] + [-1 / 7] * 6, atol=1e-6)

# Prompt, two sampled tokens, tool observation, two sampled tokens.
mask = np.array([False, True, True, False, True, True])
body = SampleBody(
    token_ids=np.arange(6, dtype=np.int32).tobytes(),
    mask=mask.tobytes(),
    sampled=mask.tobytes(),
    logprobs=np.array([0.0, -0.2, -0.3, 0.0, -0.1, -0.2], np.float32).tobytes(),
    versions=np.array([UNVERSIONED, 7, 7, UNVERSIONED, 8, 8], np.int32).tobytes(),
    advantages=np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0], np.float32).tobytes(),
)
ref = SampleRef(
    url="local",
    id="fixture",
    num_tokens=6,
    env_name="fixture",
    trace_id="t",
    branch_index=0,
    temperature=1.0,
    policy_start=7,
)
sample = build_sample(body, ref, MicroBatchPlan(samples=[ref], trained_version=9, min_version=0))
np.testing.assert_array_equal(sample.mask, mask)
np.testing.assert_array_equal(sample.rl_weights, [0, 0, 1, 0, 0, 1])
np.testing.assert_array_equal(sample.staleness, [-1, 2, 2, -1, 1, 1])
print(
    json.dumps(
        {
            "prime_grpo_on_eligible": advantages,
            "mask": sample.mask.tolist(),
            "rl_weights": sample.rl_weights.tolist(),
            "age": sample.staleness.tolist(),
        }
    )
)
