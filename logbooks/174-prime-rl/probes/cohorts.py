# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute monthly aggregate counts from GitHub. No account identifiers are written."""

import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta

MONTHS = ("2026-09", "2026-10", "2026-11")
RESPONDERS = {"MEMBER", "OWNER", "COLLABORATOR"}
SEARCH = """
query($q: String!, $endCursor: String) {
  search(type: ISSUE, query: $q, first: 100, after: $endCursor) {
    issueCount pageInfo { endCursor hasNextPage }
    nodes { ... on PullRequest {
      number createdAt mergedAt isDraft isCrossRepository authorAssociation author { login }
    } }
  }
}"""
THREAD = """{
  number
  comments(first: 50) {totalCount nodes {author {login __typename} authorAssociation createdAt}}
  reviews(first: 50) {totalCount nodes {author {login __typename} authorAssociation createdAt}}
}"""


def github(query: str, **fields: str) -> dict:
    """Read one page using the local GitHub CLI's existing authentication."""
    command = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, value in fields.items():
        command.extend(["-f", f"{key}={value}"])
    result = json.loads(subprocess.check_output(command))
    if result.get("errors"):
        raise RuntimeError(result["errors"])
    return result["data"]


def requests_created(month: str) -> list[dict]:
    """Refuse truncated search results and duplicate entries."""
    rows = []
    params = {"q": f"repo:PrimeIntellect-ai/prime-rl is:pr created:{month}"}
    while True:
        page = github(SEARCH, **params)["search"]
        rows.extend(page["nodes"])
        if not page["pageInfo"]["hasNextPage"]:
            break
        params["endCursor"] = page["pageInfo"]["endCursor"]
    if len(rows) != page["issueCount"] or len({pr["number"] for pr in rows}) != len(rows):
        raise ValueError(f"Incomplete or duplicated search for {month}")
    return rows


def fork_threads(forks: list[int]) -> dict[int, dict]:
    """Read comments and submitted reviews on forks in small batches."""
    threads = {}
    for start in range(0, len(forks), 20):
        aliases = " ".join(f"p{n}:pullRequest(number:{n}){THREAD}" for n in forks[start : start + 20])
        data = github('query {repository(owner:"PrimeIntellect-ai",name:"prime-rl") {' + aliases + "}}")
        for thread in data["repository"].values():
            threads[thread["number"]] = thread
    if set(threads) != set(forks):
        raise ValueError("Incomplete set of fork histories")
    return threads


def reply_in_window(thread: dict, author: str, end: datetime) -> bool:
    """Count public feedback from another user with a repository role."""
    events = []
    for field in ("comments", "reviews"):
        page = thread[field]
        if page["totalCount"] != len(page["nodes"]):
            raise ValueError(f"Fetch additional {field} pages on PR {thread['number']}")
        events.extend(page["nodes"])
    return any(
        event["author"]
        and event["author"]["__typename"] == "User"
        and event["author"]["login"] != author
        and event["authorAssociation"] in RESPONDERS
        and datetime.fromisoformat(event["createdAt"]) <= end
        for event in events
    )


def summarize(rows: list[dict], threads: dict[int, dict]) -> None:
    """Write overlapping cohorts by month plus the aggregate concentration."""
    same = {pr["author"]["login"] for pr in rows if not pr["isCrossRepository"]}
    counts = Counter()
    authors = Counter()
    for pr in rows:
        created = datetime.fromisoformat(pr["createdAt"])
        end = created + timedelta(days=21)
        author = pr["author"]["login"]
        merged = pr["mergedAt"]
        if merged:
            authors[author] += 1
        in_window = bool(merged and datetime.fromisoformat(merged) <= end)
        groups = ["same"]
        reply = False
        if pr["isCrossRepository"]:
            groups = ["fork"]
            if pr["authorAssociation"] in {"NONE", "CONTRIBUTOR"}:
                groups.append("outside")
            if author not in same:
                groups.append("fork_only_author")
            reply = reply_in_window(threads[pr["number"]], author, end)
        for group in groups:
            counts[created.strftime("%Y-%m"), group, pr["isDraft"], in_window, bool(merged), reply] += 1
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["month", "cohort", "draft", "merged_21d", "merged_snapshot", "reply_21d", "count"])
    for key, count in sorted(counts.items()):
        month, group, draft, early, merged, reply = key
        writer.writerow([month, group, draft, early, merged, "" if group == "same" else reply, count])
    print(f"Top five authors: {sum(n for _, n in authors.most_common(5))}/{authors.total()} merges", file=sys.stderr)


if __name__ == "__main__":
    requests = [pr for month in MONTHS for pr in requests_created(month)]
    summarize(requests, fork_threads([pr["number"] for pr in requests if pr["isCrossRepository"]]))
