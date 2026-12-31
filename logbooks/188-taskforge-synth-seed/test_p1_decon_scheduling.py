# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from p1_decon import CONCURRENCY, comparison_models, score_l2_pairs


def test_a_slow_pair_does_not_block_later_comparisons() -> None:
    async def exercise() -> None:
        later_pair_started = asyncio.Event()
        completion_order = []
        inputs = [{"id": index} for index in range(CONCURRENCY + 2)]

        async def score(pair: dict) -> dict:
            if pair["id"] == 0:
                await later_pair_started.wait()
            if pair["id"] >= CONCURRENCY:
                later_pair_started.set()
            completion_order.append(pair["id"])
            return pair

        assert await score_l2_pairs(inputs, score) == inputs
        assert completion_order.index(CONCURRENCY) < completion_order.index(0)

    asyncio.run(exercise())


def test_hosted_screen_keeps_the_pair_and_uses_distinct_receipt_models() -> None:
    hosted = comparison_models(hosted=True)
    served = comparison_models(hosted=False)
    assert hosted == {"deepseek": "deepseek/deepseek-v4.1-flash-1214", "mistral": "mistralai/mistral-5-flash"}
    assert all(hosted[role] != served[role] for role in hosted)
