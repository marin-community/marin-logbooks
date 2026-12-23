# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU smoke test of an advisory cap with synthetic observations. No backend or model."""
import json

from prime_rl.configs.components.orchestrator import ConcurrencyConfig
from prime_rl.orchestrator.concurrency import LOAD_WINDOW_POLLS, ConcurrencyController, EngineLoadSample
from prime_rl.orchestrator.trainer_capacity import TrainerCapacity

size = 8
active = 256
finished = 0
recommendations = []
capacity = TrainerCapacity()
controller = ConcurrencyController(
    ConcurrencyConfig(initial_inflight=active, min_inflight=size, max_inflight=active),
    fallback_cost=262144,
)
controller.bind(
    set_limit=recommendations.append,
    get_inflight=lambda: active,
    get_train_finished=lambda: finished,
    trainer=capacity,
)
sample = EngineLoadSample(engine_id="toy", role=None, kv_capacity_tokens=8_000_000, max_model_len=262144, waiting=64)
for _ in range(LOAD_WINDOW_POLLS):
    controller.observe([sample])
assert recommendations and size <= recommendations[-1] < active
soft_cap = recommendations[-1]
before_pause = recommendations.copy()
controller.pause()
for _ in range(LOAD_WINDOW_POLLS):
    controller.observe([sample])
controller.resume()
assert recommendations == before_pause
# Drain siblings individually. The last group stays reserved in Marin until it is complete.
for _ in range(50):
    controller.record_call(100, 1)
    active -= 1
    finished += 1
    controller.record_episode(256, 1)
capacity.shipped(8, requested_at=100.0, now=101.0)
controller.trainer_shipped()
print(
    json.dumps(
        {
            "synthetic": True,
            "initial": 256,
            "waiting": 64,
            "polls": LOAD_WINDOW_POLLS,
            "soft_cap": soft_cap,
            "active_after_drain": active,
            "can_reserve_next_eight": active + size <= soft_cap,
        }
    )
)
