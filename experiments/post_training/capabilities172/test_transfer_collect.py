# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import requests
from rigging.filesystem.conditional_object import ConditionalWriteError
from rigging.filesystem.storage_path import StoragePath

from tests.evals.openai_stub import serve_deterministic_openai_stub

from .release_practice import request_once
from .transfer_collect import prepare


def test_failed_request_stays_claimed_without_blocking_other_family(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    root = StoragePath(str(tmp_path))
    options = {"messages": [{"role": "user", "content": "Test"}], "max_tokens": 8}
    with serve_deterministic_openai_stub() as stub:
        address = stub.base_url.removesuffix("/v1")
        with pytest.raises(requests.HTTPError):
            request_once(address, "unavailable", root / "state", 0, options)
        with pytest.raises(ConditionalWriteError):
            request_once(address, stub.model, root / "state", 0, options)
        reply = request_once(address, stub.model, root / "single", 0, options)
        with pytest.raises(ConditionalWriteError):
            request_once(address, stub.model, root / "single", 0, options)
        assert len(stub.requests_for("/v1/chat/completions")) == 2
    assert not (tmp_path / "state/0.json").exists()
    claim = json.loads((tmp_path / "single/0.claim").read_bytes())
    record = json.loads((tmp_path / "single/0.json").read_bytes())
    assert record == {**claim, "response": reply}


def test_rejects_modified_request_packet_before_loading_tokenizer(tmp_path):
    (tmp_path / "requests.json").write_bytes(b'{"options": []}')
    with pytest.raises(ValueError, match="Transfer input changed"):
        prepare(StoragePath(str(tmp_path)))
