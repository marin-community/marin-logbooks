# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repeat only the dates where the advertised count differed from public edges."""

import argparse
import datetime as dt
import json
from pathlib import Path

import requests

import collect

DATES = ["02-24", "03-05", "03-10", "03-11", "04-18", "04-27", "04-30", "05-04", "05-13", "07-29"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    original = {}
    for path in args.folder.glob("marin-*.json"):
        for entry in json.loads(path.read_text())["runs"]["edges"]:
            node = entry["node"]
            original.setdefault(node["createdAt"][:10], set()).add(node["name"])
    with requests.Session() as session:
        for short in DATES:
            day = dt.date.fromisoformat("2026-" + short)
            tomorrow = day + dt.timedelta(days=1)
            dates = {"created_at": {"$gte": f"{day}T00:00:00Z", "$lt": f"{tomorrow}T00:00:00Z"}}
            seen = set()
            cursor = None
            while True:
                page = collect.fetch(session, "marin", cursor, 500, filters=dates, descending=True)
                seen.update(r["node"]["name"] for r in page["runs"]["edges"])
                info = page["runs"]["pageInfo"]
                if not info["hasNextPage"]:
                    break
                cursor = info["endCursor"]
            print(day, page["runCount"], len(seen), len(seen.symmetric_difference(original[str(day)])))


if __name__ == "__main__":
    main()
