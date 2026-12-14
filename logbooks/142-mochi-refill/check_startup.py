# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the existing vLLM pool startup wrapper in the SkyRL CPU environment, without spawning actors."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from ray.exceptions import ActorDiedError
from skyrl_train.inference_engines import ray_wrapped_inference_engine as engines


def exercise(create, timeout=1800):
    return engines.create_ray_wrapped_inference_engines_with_retry(
        create,
        model_path="fixture",
        engine_init_timeout_seconds=timeout,
        max_retries=2,
        backoff_base_seconds=0.001,
        backoff_cap_seconds=0.002,
    )


def test_actor_failure_then_success_with_one_time_budget():
    remaining = []

    def create(seconds):
        remaining.append(seconds)
        if len(remaining) < 3:
            raise ActorDiedError()
        return ["recovered"]

    times = iter([0, 0, 90, 210])
    with patch.object(engines, "time", SimpleNamespace(monotonic=lambda: next(times))):
        assert exercise(create) == ["recovered"]
    assert remaining == [1800, 1710, 1590]


@pytest.mark.parametrize("failure,limit", [(ActorDiedError, 3), (ValueError, 1), (TimeoutError, 1)])
def test_only_actor_failures_are_retried(failure, limit):
    calls = []

    def create(seconds):
        calls.append(seconds)
        raise failure()

    with pytest.raises(failure):
        exercise(create)
    assert len(calls) == limit


def test_exhausted_budget_skips_next_pool():
    calls = []

    def create(seconds):
        calls.append(seconds)
        raise ActorDiedError()

    times = iter([0, 0, 1801])
    with patch.object(engines, "time", SimpleNamespace(monotonic=lambda: next(times))):
        with pytest.raises(TimeoutError):
            exercise(create)
    assert calls == [1800]
