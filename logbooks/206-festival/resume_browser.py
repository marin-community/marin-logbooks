# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Browse the first two tool turns and resume on an isolated local shop."""

import argparse
import json
from pathlib import Path

import uvicorn
from starlette.responses import RedirectResponse

from experiments.post_training.festival.browser import Action, Catalog, browser, desk_catalog

from .api_transfer import POLICIES
from .resume import CUT, DRAWS, case_for


def create(directory: Path, digest: str):
    tasks = desk_catalog(directory / "shop2.parquet", digest)
    serialized = {key: t.model_dump_json() for key, t in tasks.items()}
    rows = {}
    entries = []
    search = {}
    prefixes = {}
    for label, fingerprint in POLICIES.items():
        report = json.loads((directory / f"{label}.json").read_bytes())
        assert report["archive"] == digest and report["cut"] == CUT and report["policy"] == fingerprint
        pending = {(key, draw) for key in tasks for draw in range(DRAWS)}
        for row in report["rows"]:
            key = row["id"]
            draw = row["draw"]
            pending.remove((key, draw))
            turns = row["arms"]["resume"]["turns"]
            if len(turns) <= CUT:
                continue
            task = tasks[key]
            case = case_for(task)
            messages = [event.content for event in case.early.context.events]
            actions = [
                [
                    Action(name=call["function"]["name"], arguments=json.loads(call["function"]["arguments"]))
                    for call in turn["calls"]
                ]
                for turn in turns[:CUT]
            ]
            assert all(actions)
            uid = f"{key}-{label}-{draw}"
            request = " ".join(messages[1:])
            entries.append(
                dict(
                    id=uid,
                    request=request,
                    history=messages,
                    service="Step 32" if label == "step32" else "Release",
                    asof=f"2026-{int(task.labels['month']):02}-26 · Draw {draw + 1}",
                )
            )
            rows[uid] = serialized[key]
            prefixes[uid] = actions
            search[uid] = request.lower()
        assert not pending
    app = browser(Catalog(rows, entries, search, {}), inherited=prefixes)

    @app.middleware("http")
    async def home(request, call_next):
        if request.url.path == "/":
            return RedirectResponse("/transfer.html")
        return await call_next(request)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--port", type=int, default=8772)
    args = parser.parse_args()
    uvicorn.run(
        create(args.directory, args.digest), host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False
    )
