# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count time-ordered Slack and Jira notification links in UCSF IDL.

Usage: uv run python -m logbooks.206-festival.archive_links --pages 1
Optionally write restricted local review metadata with --review PATH. Keep this
file private. Document IDs enable reidentification through the public archive.
Content, issue identifiers and people stay in memory only. A later message
is a lead for manual review, never a task verdict.
"""

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime
from itertools import batched
from pathlib import Path

import requests

SOLR = "https://solr.idl.ucsf.edu/solr/ltdl3/query"
BUCKET = "https://ucsf-idl-dataset.s3.amazonaws.com"
EMAIL = "collectioncode:juul AND type:email AND title:jira"
CHAT = 'collectioncode:juul AND title:"Slack message"'
ISSUE = re.compile(r"\b[A-Z]{2,10}-\d{1,6}\b")
STAMP = re.compile(r"(20\d\d-\d\d-\d\d) \d+:\d+:\d+")
CLOSURE = re.compile(
    r"\b(?:closed|resolved|completed)\s+(?:this |the )?(?:issue|ticket|[A-Z]+-\d+)|"
    r"\bStatus\s*:\s*(?:Resolved|Closed|Done)\b|\bResolution:\s*(?:Done|Fixed)",
    re.I,
)
PAGE = 1000
MAX_BYTES = 2_000_000


@dataclass(frozen=True, order=True)
class Event:
    day: date
    doc: str


@dataclass(frozen=True, order=True)
class Lead:
    chat_id: str
    mail_id: str
    lag_days: int
    prior_mail: bool
    multiple_keys: bool
    resolution_marker: bool
    quoted: bool


def valid_id(value: str) -> str:
    if not re.fullmatch("[a-z]{4}[0-9]{4}", value):
        raise ValueError("Unexpected document id")
    return value


def metadata(query: str, limit: int):
    """Use the documented Solr index and fail rather than silently truncating results."""
    start = 0
    while start < limit:
        params = dict(q=query, wt="json", start=start, fl="id,title,datesent")
        try:
            response = requests.get(SOLR, params=params, timeout=60)
        except requests.RequestException:
            raise RuntimeError("Index request failed") from None
        if not response.ok:
            raise RuntimeError(f"Index HTTP status {response.status_code} at offset {start}")
        data = response.json()["response"]
        if data["start"] != start:
            raise ValueError("Unexpected page offset")
        yield from data["docs"]
        start += len(data["docs"])
        if start >= data["numFound"]:
            return
        if not data["docs"]:
            raise ValueError("Empty page")
        time.sleep(12)


def text_for(key: str) -> str:
    """Read one bounded OCR object into transient memory without a local cache."""
    url = f"{BUCKET}/{'/'.join(valid_id(key)[:4])}/{key}/{key}.ocr"
    with requests.get(url, stream=True, timeout=45) as result:
        if result.status_code == 404:
            return ""
        result.raise_for_status()
        data = result.raw.read(MAX_BYTES + 1, decode_content=True)
        if len(data) > MAX_BYTES:
            return ""
        return data.decode("utf-8", errors="replace")


def stream_ocr(pool: ThreadPoolExecutor, ids: list[str]):
    """Bound prefetched text to six documents even for large queries."""
    for group in batched(ids, 6):
        yield from pool.map(text_for, group)


def mentions(text: str, keys: set[str]):
    """Attach a nearby preceding OCR timestamp, without extrapolating across long gaps."""
    for match in ISSUE.finditer(text):
        if match[0] not in keys:
            continue
        dates = STAMP.findall(text[max(0, match.start() - 600) : match.start()])
        if not dates:
            continue
        try:
            day = date.fromisoformat(dates[-1])
        except ValueError:
            continue
        yield match[0], day


def review_candidates(chats, mail):
    """A strict later calendar day avoids ordering same-day email by guesswork."""
    for key, events in chats.items():
        earliest = min(events)
        prior = any(m.day < earliest.day for m in mail[key])
        for notification in sorted(mail[key]):
            if notification.day > earliest.day:
                yield notification.doc, key, earliest, notification.day, prior


def scan(pages: int):
    counts = Counter()
    mail = defaultdict(set)
    seen = set()
    for doc in metadata(EMAIL, pages * PAGE):
        uid = valid_id(doc["id"])
        if uid in seen:
            raise ValueError("Repeated email across pages")
        seen.add(uid)
        try:
            day = datetime.strptime(doc.get("datesent", "").split(";")[0], "%Y %B %d").date()
        except ValueError:
            continue
        for key in ISSUE.findall(doc.get("title", "")):
            mail[key].add(Event(day, uid))
    keys = {k for k, v in mail.items() if len({e.day for e in v}) > 1}
    counts.update(emails=len(seen), issue_keys=len(mail), multiple_dates=len(keys))
    chat_ids = set()
    for group in batched(sorted(keys), 80):
        time.sleep(12)
        query = CHAT + " AND (" + " OR ".join(f'"{key}"' for key in group) + ")"
        chat_ids.update(valid_id(doc["id"]) for doc in metadata(query, 100000))
    counts["chat_hits"] = len(chat_ids)
    chats = defaultdict(set)
    leads = []
    marked = set()
    single_keys = set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for uid, body in zip(sorted(chat_ids), stream_ocr(pool, sorted(chat_ids)), strict=True):
            if not body:
                counts["missing_or_large_chat"] += 1
            matches = set(mentions(body, keys))
            counts["exact_chat_docs"] += bool(matches)
            for key, day in matches:
                chats[key].add(Event(day, uid))
        counts.update(exact_keys=len(chats), key_days=sum(len({e.day for e in v}) for v in chats.values()))
        candidates = sorted(review_candidates(chats, mail))
        counts.update(
            later_keys=len({k for _, k, *_ in candidates}),
            bracketed_keys=len({k for _, k, _, _, p in candidates if p}),
            later_pairs=len(candidates),
        )
        for (uid, key, chat, sent, prior), body in zip(
            candidates, stream_ocr(pool, [c[0] for c in candidates]), strict=True
        ):
            present = set(ISSUE.findall(body))
            if key not in present:
                counts["missing_or_unmatched_mail"] += 1
                continue
            marker = bool(CLOSURE.search(body))
            multi = len(present) > 1
            quoted = bool(re.search(r"(?im)^\s*>|\bforwarded message\b|\boriginal message\b", body))
            if marker:
                marked.add(key)
                if not multi and not quoted:
                    counts["single_key_unquoted_marker"] += 1
                    single_keys.add(key)
            leads.append(Lead(chat.doc, uid, (sent - chat.day).days, prior, multi, marker, quoted))
    counts.update(marker_keys=len(marked), single_key_leads=len(single_keys), review_pairs=len(leads))
    return counts, sorted(set(leads))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=1, choices=range(1, 16))
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    counts, leads = scan(args.pages)
    if args.review:
        with os.fdopen(os.open(args.review, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            for row in leads:
                out.write(json.dumps(asdict(row)) + "\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
