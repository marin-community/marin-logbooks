# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from daytona import DaytonaNotFoundError
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL, DaytonaConnection

p = Path("artifacts/issue-12757/exact-a-pilot")


async def main():
    client = DaytonaConnection(os.environ["DAYTONA_DATA_API_KEY"], DEFAULT_DAYTONA_API_URL, "us").client_factory()()
    for d in sorted((p / "replay").glob("p*")):
        if (d / "record.json").exists():
            continue
        events = [json.loads(l[l.index("{") :]) for l in (d / "lifecycle.log").read_text().splitlines()]
        [owned] = [e for e in events if e["event"] == "created"]
        sid = owned["sandbox_id"]
        result = {"trial": d.name, "id": sid, "checked": datetime.now(UTC).isoformat()}
        try:
            s = await client.get(sid)
        except DaytonaNotFoundError:
            result.update(already_absent=True)
        else:
            assert s.id == sid and s.name == owned["requested_name"]
            result.update(
                state=str(s.state),
                created_at=str(s.created_at),
                updated_at=str(s.updated_at),
                auto_stop=s.auto_stop_interval,
            )
            await client.delete(s, wait=True)
            try:
                await client.get(sid)
            except DaytonaNotFoundError:
                result.update(deleted=True)
            else:
                raise RuntimeError("Deletion unconfirmed")
        result["confirmed_absent_at"] = datetime.now(UTC).isoformat()
        (d / "provider-reconciliation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(d.name, result, flush=True)
    await client.close()


asyncio.run(main())
