# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare HTTP metadata serving after shared and isolated Harbor preflights."""

import argparse
import importlib.metadata
import json
import subprocess
from enum import StrEnum
from pathlib import Path

import h11
import httpx
import requests
import starlette
import uvicorn
from iris.cluster.client.job_info import get_job_info
from marin.evaluation.harbor.driver_config import harbor_runtime_command
from marin.inference.dashboard_server import bind_serving_socket, serve_app_background
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from experiments.evaluation import launch

ROOT = Path(__file__).parent
HTTP_MODULES = (h11, httpx, requests, starlette, uvicorn)
METADATA_PATH = "/v1/models"
REQUEST_TIMEOUT = 3


class RuntimeMode(StrEnum):
    SHARED = "shared"
    ISOLATED = "isolated"


async def models(_request):
    return JSONResponse({"data": [{"id": "metadata-probe"}]})


def probe(mode: RuntimeMode) -> None:
    before = {
        module.__name__: {"loaded": module.__version__, "installed": importlib.metadata.version(module.__name__)}
        for module in HTTP_MODULES
    }
    command = harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check")
    if mode is RuntimeMode.SHARED:
        command.remove("--isolated")
    subprocess.run(command, check=True)
    after = {
        module.__name__: {"loaded": module.__version__, "installed": importlib.metadata.version(module.__name__)}
        for module in HTTP_MODULES
    }
    info = get_job_info()
    assert info is not None
    app = Starlette(routes=[Route(METADATA_PATH, models)])
    responses = []
    with (
        bind_serving_socket(info.advertise_host, 0) as sock,
        serve_app_background(app, sock, name="metadata-probe") as server,
    ):
        assert server.is_alive()
        url = f"http://{info.advertise_host}:{sock.getsockname()[1]}{METADATA_PATH}"
        for client in (requests, httpx):
            response = client.get(url, timeout=REQUEST_TIMEOUT)
            responses.append({"client": client.__name__, "status": response.status_code, "body": response.text})
    print(
        json.dumps(
            {
                "runtime_mode": mode,
                "parent_module": launch.__name__,
                "before": before,
                "after": after,
                "responses": responses,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_mode", choices=list(RuntimeMode))
    probe(RuntimeMode(parser.parse_args().runtime_mode))
