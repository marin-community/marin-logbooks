# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local interactive browser of the transfer evaluation."""

import argparse
import json
from pathlib import Path

import uvicorn
from rolloutengine.harness.office.ecosystems import INTERFACE, TABLE
from starlette.responses import RedirectResponse
from taskcompendium.models import TextMessage

from experiments.post_training.festival.browser import Catalog, browser, desk_catalog


def create(root: Path, digest: str):
    tasks = desk_catalog(root / "held.parquet", digest)
    rows = {}
    entries = []
    search = {}
    scores = {}
    if (root / "verified_scores.json").exists():
        report = json.loads((root / "verified_scores.json").read_text())
        if report["archive"] != digest or report["scores"].keys() != tasks.keys():
            raise ValueError("Stale comparison")
        scores = report["scores"]
    for key, task in tasks.items():
        event = task.context.events[0]
        service = task.labels["service"]
        provider = task.environment_requirements.tool_providers["festival"]
        if provider.action_interface != INTERFACE or not isinstance(event, TextMessage) or service not in TABLE:
            raise ValueError("Expected a transfer task")
        rows[key] = task.model_dump_json()
        entries.append(dict(id=key, service=service, request=event.content))
        search[key] = event.content.lower()
    app = browser(Catalog(rows, entries, search, scores))

    @app.middleware("http")
    async def home(request, call_next):
        if request.url.path == "/":
            return RedirectResponse("/transfer.html")
        return await call_next(request)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--port", type=int, default=8768)
    options = parser.parse_args()
    uvicorn.run(
        create(options.root, options.digest), host="127.0.0.1", port=options.port, access_log=False, proxy_headers=False
    )
