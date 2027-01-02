# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Browse three fictional retailers using only the agent's public tools."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import uvicorn
from rolloutengine.harness.office.shop import INTERFACE
from starlette.responses import RedirectResponse

from experiments.post_training.festival.browser import Catalog, browser, desk_catalog


def create(root: Path, digest: str):
    index = root / "shops.json"
    if sha256(index.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected shop index")
    manifest = json.loads(index.read_bytes())
    entries = []
    rows = {}
    search = {}
    scores = {}
    for company, meta in enumerate(manifest):
        tasks = desk_catalog(root / f"shop{company}.parquet", meta["sha256"])
        if company == 2 and (root / "verified_scores.json").exists():
            results = json.loads((root / "verified_scores.json").read_bytes())
            if results["archive"] != meta["sha256"] or results["scores"].keys() != tasks.keys():
                raise ValueError("Stale shop results")
            scores = results["scores"]
        for key, task in tasks.items():
            if task.environment_requirements.tool_providers["festival"].action_interface != INTERFACE:
                raise ValueError("Wrong interface")
            request = task.context.events[0].content
            when = f"2026-{int(task.labels['month']):02}-26"
            rows[key] = task.model_dump_json()
            search[key] = request.lower()
            entries.append(dict(id=key, service=meta["name"], request=request, asof=when))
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
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    uvicorn.run(create(args.root, args.digest), host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False)
