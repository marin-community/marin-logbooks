# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source-tier rules for NuminaMath seeds used for IMO-level tasks."""

import re

INELIGIBLE = re.compile(r"\b(?:synthetic|textbook|cn[_ -]?k12|gsm(?:8k)?|amc(?:8|10|12)?)\b", re.I)
SHORTLIST = re.compile(r"\bshortlist\b", re.I)
NATIONAL = re.compile(r"\b(?:national|usamo|usajmo|bmo|cmo)\b", re.I)
OLYMPIAD = re.compile(r"\b(?:olympiads?|imo|apmo|egmo|rmo)\b", re.I)


def source_tier(source: str) -> str | None:
    tier = source.replace("_", " ").replace("-", " ")
    if INELIGIBLE.search(tier):
        return None
    if tier.casefold() == "olympiads ref" or SHORTLIST.search(tier):
        return "shortlist"
    if NATIONAL.search(tier):
        return "national"
    return "olympiad" if OLYMPIAD.search(tier) else None
