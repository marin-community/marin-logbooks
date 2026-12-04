# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL

p = Path("artifacts/issue-12757/exact-a-pilot")
headers = {"Authorization": "Bearer " + os.environ["DAYTONA_DATA_API_KEY"]}


def get(url, params=None):
    r = requests.get(url, headers=headers, params=params, timeout=15, allow_redirects=False)
    print(urlsplit(url).hostname, r.status_code, flush=True)
    r.raise_for_status()
    return r.json()


org = get(DEFAULT_DAYTONA_API_URL + "/api-keys/current")["organizationId"]
base = get(DEFAULT_DAYTONA_API_URL + "/config")["analyticsApiUrl"].rstrip("/")
u = urlsplit(base)
assert u.scheme == "https" and u.hostname.endswith((".daytona.io", ".daytona.app", ".daytona.tools", ".daytona.xyz"))
assert sys.argv[1] in {"sm", "on"}
files = sorted(p.glob("replay/p12757a???" + sys.argv[1] + "-*/lifecycle.log"))
assert len(files) == 20 and all((f.parent / "record.json").is_file() for f in files)
for f in files:
    events = [json.loads(line[line.index("{") :]) for line in f.read_text().splitlines()]
    [sid] = [e["sandbox_id"] for e in events if e["event"] == "created"]
    periods = get(
        f"{base}/organization/{org}/sandbox/{sid}/usage",
        {"from": "2026-12-03T22:00:00Z", "to": datetime.now(UTC).isoformat()},
    )
    assert isinstance(periods, list)
    filtered = [
        {k: v for k, v in r.items() if k in ("startAt", "endAt", "cpu", "ramGB", "diskGB", "price")} for r in periods
    ]
    assert filtered and all(
        r.get("endAt") and r["cpu"] == (2 if sys.argv[1] == "sm" else 1) and r["ramGB"] == 4 and r["diskGB"] == 10
        for r in filtered
    ), f.parent.name
    (f.parent / "provider-usage.json").write_text(json.dumps(filtered, indent=2))
