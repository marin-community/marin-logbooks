# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace

import pytest
from p1_decon import CONCURRENCY, check_pair, comparison_models, score_l2_pairs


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


def test_l2_quota_recovery_keeps_the_screen_and_records_the_new_mistral_model() -> None:
    default = comparison_models(hosted=True)
    alternative = "mistralai/mistral-medium-3-5"
    assert comparison_models(hosted=True, verification_model=alternative) == {**default, "mistral": alternative}

    with pytest.raises(ValueError, match="hosted Mistral"):
        comparison_models(hosted=False, verification_model=alternative)
    with pytest.raises(ValueError, match="hosted Mistral"):
        comparison_models(hosted=True, verification_model=default["deepseek"])


def test_l2_retries_an_unreadable_reply_but_respects_an_explicit_unsure() -> None:
    pair = {"uid": "example", "eval_text": "example question", "document_excerpt": "source text"}

    async def exercise(label, replies, attempts):
        class Client:
            def __init__(self):
                self.calls = []

            async def complete(self, messages, policy):
                self.calls.append((messages, policy))
                return SimpleNamespace(content=next(replies))

        client = Client()
        verdict = await check_pair(client, "Apply the rubric.", pair, hosted=True)
        assert verdict["label"] == label
        assert len(client.calls) == attempts
        if attempts > 1:
            first, retried = client.calls
            assert retried[0][1] == first[0][1]
            assert retried[1].max_tokens > first[1].max_tokens

    copy = json.dumps({"label": "COPY", "answer": "NO", "note": "Verbatim"})
    unsure = json.dumps({"label": "UNSURE", "answer": "NA", "note": "Excerpt ends mid-phrase"})
    asyncio.run(exercise("COPY", iter(("malformed", copy)), 2))
    asyncio.run(exercise("UNSURE", iter((unsure, copy)), 1))
