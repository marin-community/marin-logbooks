# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume a frozen Snowball conversation on the shop after a concurrent event."""

import argparse
import json
from pathlib import Path

import uvicorn
from starlette.responses import RedirectResponse

from experiments.post_training.festival.browser import Action, Catalog, browser

from .api_transfer import POLICIES
from .failure_modes import WRITES
from .interrupt import CONDITIONS, panel
from .resume import CUT, DRAWS

LABELS = {"control": "No change", "update": "New reply", "conflict": "Conflicting advice", "partial": "Partial payment"}


def create(directory: Path, digest: str):
    groups = panel(directory / "cases.parquet", digest)
    specs = {case.early.id: case.early.model_dump_json() for cases in groups.values() for case in cases.values()}
    catalog = Catalog({}, [], {}, {})
    inherited = {}
    previous = {}
    for label, fingerprint in POLICIES.items():
        report = json.loads((directory / f"{label}.json").read_bytes())
        assert report["archive"] == digest and report["cut"] == CUT and report["policy"] == fingerprint
        pending = {(key, draw) for key in groups for draw in range(DRAWS)}
        for row in report["rows"]:
            key, draw = row["id"], row["draw"]
            pending.remove((key, draw))
            if not row["arms"]:
                continue
            control = row["arms"]["control"]
            prefix = control["turns"][:CUT]
            actions = [
                [
                    Action(name=call["function"]["name"], arguments=json.loads(call["function"]["arguments"]))
                    for call in turn["calls"]
                ]
                for turn in prefix
            ]
            assert all(actions) and all(a.name not in WRITES for batch in actions for a in batch)
            n = sum(map(len, actions))
            observations = control["observations"][:n]
            for name in CONDITIONS:
                out = row["arms"][name]
                assert out["turns"][:CUT] == prefix and out["observations"][:n] == observations
                task = groups[key][name].early
                messages = [event.content for event in task.context.events]
                uid = f"{task.id}-{label}-{draw}"
                request = " ".join(messages[1:])
                checkpoint = "Step 32" if label == "step32" else "Release"
                catalog.entries.append(
                    dict(
                        id=uid,
                        request=request,
                        history=messages,
                        service=f"{checkpoint} · {LABELS[name]}",
                        asof=f"2026-{int(task.labels['month']):02}-26 · Draw {draw + 1}",
                    )
                )
                catalog.rows[uid] = specs[task.id]
                inherited[uid] = actions
                previous[uid] = [json.loads(ob["content"]) for ob in observations]
                catalog.search[uid] = request.lower()
        assert not pending
    app = browser(catalog, inherited=inherited, prior_results=previous)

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
    parser.add_argument("--port", type=int, default=8773)
    args = parser.parse_args()
    uvicorn.run(
        create(args.directory, args.digest), host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False
    )
