# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Failover behaviour for rollout workers pinned to one replica endpoint."""

import asyncio
import socketserver
import threading

import pytest

from experiments.openenv_bringup import roller


class _Endpoint:
    """Local stand-in for a serving endpoint.

    A healthy endpoint answers ``/v1/models``; a wedged one accepts the
    connection and never answers, which is how a stalled engine behaves.
    """

    def __init__(self, mode: str):
        self.mode = mode
        self.release = threading.Event()
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), self._handler())
        self.server.daemon_threads = True
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _handler(self):
        endpoint = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                request_line = self.rfile.readline()
                while self.rfile.readline() not in (b"\r\n", b""):
                    pass
                if endpoint.mode == "healthy" and b"/v1/models" in request_line:
                    body = b'{"data":[{"id":"inkling-2-small"}]}'
                    self.wfile.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(body)).encode()
                        + b"\r\n\r\n"
                        + body
                    )
                    return
                endpoint.release.wait(5)

        return _Handler

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_first_answering_url_skips_wedged_and_dead_endpoints(monkeypatch):
    monkeypatch.setattr(roller, "HEALTH_PROBE_TIMEOUT_S", 0.3)
    wedged = _Endpoint("wedged")
    healthy = _Endpoint("healthy")
    try:
        chosen = await roller._first_answering_url([wedged.base_url, "http://127.0.0.1:1/v1", healthy.base_url])
        assert chosen == healthy.base_url
    finally:
        wedged.close()
        healthy.close()


@pytest.mark.anyio
async def test_failover_moves_to_the_replica_that_answers(monkeypatch):
    monkeypatch.setattr(roller, "HEALTH_PROBE_TIMEOUT_S", 0.3)
    wedged = _Endpoint("wedged")
    healthy = _Endpoint("healthy")
    chat = roller.ChatModel(
        base_url=wedged.base_url,
        model="inkling-2-small",
        fallback_base_urls=[wedged.base_url, healthy.base_url],
    )
    try:
        assert await chat._failover() is True
        assert chat.base_url == healthy.base_url
        assert chat.failovers == 1
    finally:
        wedged.close()
        healthy.close()


@pytest.mark.anyio
async def test_watch_cancels_a_request_when_the_endpoint_goes_silent(monkeypatch):
    monkeypatch.setattr(roller, "HEALTH_PROBE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(roller, "WEDGE_PROBE_INTERVAL_S", 0.05)
    monkeypatch.setattr(roller, "WEDGE_PROBE_FAILURES", 2)
    wedged = _Endpoint("wedged")
    chat = roller.ChatModel(base_url=wedged.base_url, model="inkling-2-small")
    request = asyncio.create_task(asyncio.sleep(60))
    try:
        await chat._watch(request)
        with pytest.raises(asyncio.CancelledError):
            await request
    finally:
        request.cancel()
        wedged.close()


@pytest.mark.anyio
async def test_watch_leaves_a_live_endpoint_alone(monkeypatch):
    monkeypatch.setattr(roller, "HEALTH_PROBE_TIMEOUT_S", 0.3)
    monkeypatch.setattr(roller, "WEDGE_PROBE_INTERVAL_S", 0.05)
    healthy = _Endpoint("healthy")
    chat = roller.ChatModel(base_url=healthy.base_url, model="inkling-2-small")
    request = asyncio.create_task(asyncio.sleep(0.5))
    try:
        await chat._watch(request)
        assert not request.cancelled()
        assert request.done()
    finally:
        healthy.close()
