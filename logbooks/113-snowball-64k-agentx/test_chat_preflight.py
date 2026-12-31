# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from chat_preflight import validate_chat_stream

_CHUNK = 'data: {"choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}'
_FINISH = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}'
_DONE = "data: [DONE]"


def test_finished_choice_can_be_followed_by_usage():
    validate_chat_stream([": ping", "", _CHUNK, _FINISH, 'data: {"choices":[],"usage":{"completion_tokens":2}}', _DONE])


@pytest.mark.parametrize(
    "events",
    [
        [_CHUNK, _DONE],
        [_CHUNK, _FINISH],
        [_CHUNK, _FINISH, _CHUNK, _DONE],
        [_CHUNK, 'data: {"error":{"message":"cancelled"}}', _FINISH, _DONE],
        ['data: {"choices":[{"index":1,"finish_reason":"stop"}]}', _DONE],
    ],
)
def test_incomplete_or_ambiguous_stream_fails_before_replay(events):
    with pytest.raises(RuntimeError):
        validate_chat_stream(events)
