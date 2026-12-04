# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

from daytona import DaytonaNotFoundError
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL, DaytonaConnection


async def main():
    async with DaytonaConnection(
        os.environ["DAYTONA_DATA_API_KEY"], DEFAULT_DAYTONA_API_URL, "us"
    ).client_factory()() as client:
        for cfg in sorted(Path("artifacts/issue-12757/exact-a-pilot/replay").glob("*/trial.json")):
            if not json.loads(cfg.read_bytes())["environment"]["kwargs"].get("ttl_minutes"):
                continue
            events = [json.loads(l[l.index("{") :]) for l in (cfg.parent / "lifecycle.log").read_text().splitlines()]
            for e in events:
                if e["event"] != "created":
                    continue
                try:
                    s = await client.get(e["sandbox_id"])
                except DaytonaNotFoundError:
                    continue
                minutes = (
                    datetime.fromisoformat(s.auto_destroy_at) - datetime.fromisoformat(s.created_at)
                ).total_seconds() / 60
                assert 20.5 <= minutes <= 21.5, minutes
                print(cfg.parent.name, round(minutes, 2), "minutes")


asyncio.run(main())
