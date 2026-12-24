# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read a small set of public W&B summary fields into local JSON pages."""

import argparse
import json
import time
from pathlib import Path

import requests

ENDPOINT = "https://api.wandb.ai/graphql"
PROJECTS = [
    "marin_moe",
    "marin",
    "Hyperball",
    "amuse",
    "belay-wn",
    "speedrun",
    "dial_moe",
    "delphi-midtraining",
    "SSO",
    "MuonHT",
    "Ramez",
    "Lr_datasize",
    "Switch-Optimizer",
    "BatchSize",
    "optimizer-scaling",
]
KEYS = [
    "_runtime",
    "_timestamp",
    "num_devices",
    "throughput/device_kind",
    "throughput/total_tokens",
    "_step",
    "throughput/total_gflops",
    "parameter_count",
]
FILTERS = {"created_at": {"$gte": "2026-01-01T00:00:00Z", "$lt": "2026-12-24T00:00:00Z"}}
QUERY = """query Runs($project: String!, $keys:[String!], $filters: JSONString,
                     $after: String, $page: Int!) {
  project(name: $project,entityName: "marin-community") {
    runCount(filters: $filters)
    runs(first: $page, after:$after, filters:$filters, order:"+created_at") {
      pageInfo {hasNextPage endCursor}
      edges {node {name displayName createdAt heartbeatAt state summaryMetrics(keys:$keys)}}
    }
  }
}"""


def fetch(
    session: requests.Session,
    project: str,
    cursor: str | None,
    page: int,
    *,
    filters: dict | None = None,
    descending: bool = False,
) -> dict:
    variables = dict(
        project=project, keys=KEYS, filters=json.dumps(FILTERS if filters is None else filters), after=cursor, page=page
    )
    query = QUERY.replace("+created_at", "-created_at") if descending else QUERY
    for attempt in range(5):
        response = session.post(ENDPOINT, json={"query": query, "variables": variables}, timeout=100)
        if response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(max(int(response.headers.get("Retry-After", 0)), 2**attempt))
            continue
        response.raise_for_status()
        obj = response.json()
        if obj.get("errors"):
            raise RuntimeError(obj["errors"])
        result = obj["data"]["project"]
        if result is None:
            raise RuntimeError(f"Project unavailable: {project}")
        return result
    raise RuntimeError(f"Server unavailable after retries for {project}")


def download(session: requests.Session, folder: Path, project: str, page: int) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    seen = set()
    cursor = None
    part = 0
    while True:
        cache = folder / f"{project}-{part:04d}.json"
        if cache.exists():
            result = json.loads(cache.read_text())
            if result["start"] != cursor:
                raise ValueError("Use an empty cache when changing pagination")
        else:
            result = fetch(session, project, cursor, page)
            result["start"] = cursor
            cache.write_text(json.dumps(result))
            time.sleep(0.45)
        runs = result["runs"]
        for row in runs["edges"]:
            seen.add(row["node"]["name"])
        info = runs["pageInfo"]
        print(project, part, len(seen), result["runCount"], flush=True)
        if not info["hasNextPage"]:
            break
        if cursor == info["endCursor"] or not runs["edges"]:
            raise ValueError("Cursor stalled")
        cursor = info["endCursor"]
        part += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--page", type=int, default=500)
    parser.add_argument("--projects", nargs="+", default=PROJECTS)
    args = parser.parse_args()
    with requests.Session() as session:
        for project in args.projects:
            download(session, args.folder, project, args.page)


if __name__ == "__main__":
    main()
