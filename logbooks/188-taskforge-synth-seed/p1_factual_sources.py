# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind generated factual questions to single-valued, independently reviewed facts."""

import re

NUMBERED_MINOR_PLANET = re.compile(r"^[1-9]\d*\s+\S")
IDENTIFIED_EDITION = re.compile(r"\b(?:first|original|[1-9]\d*(?:st|nd|rd|th)|(?:18|19|20)\d{2}) edition\b", re.I)
UNIQUE_RELATIONS = {
    "P19": "birthplace",
    "P569": "date of birth",
    "P570": "date of death",
    "P61": "discoverer of a numbered minor planet",
    "P575": "discovery date of a numbered minor planet",
    "P50": "author of an identified edition",
}


def single_valued_relation(seed: dict) -> str | None:
    """Require a relation whose scope could identify a unique answer in the world."""
    relation = seed.get("property")
    title = seed.get("title", "")
    if relation in {"P61", "P575"} and not NUMBERED_MINOR_PLANET.match(title):
        return None
    if relation == "P50" and not IDENTIFIED_EDITION.search(title):
        return None
    return UNIQUE_RELATIONS.get(relation)


def vetted_fact(seed: dict, withdrawn: set[tuple[str, str]]) -> dict[str, int | str] | None:
    """Check source identity before ever offering the fact to an author."""
    subject, prop = seed.get("subject"), seed.get("property")
    if (
        not subject
        or (subject, prop) in withdrawn
        or ("seed", seed.get("seed_id")) in withdrawn
        or (relation := single_valued_relation(seed)) is None
    ):
        return None
    return {**uniqueness_receipt(seed), "subject": subject, "property": prop, "world_relation": relation}


def uniqueness_receipt(seed: dict) -> dict[str, int]:
    """Require one same-label entity and one relation value in the pinned census."""
    receipt = {
        "same_label_candidates": seed.get("same_label_candidates"),
        "relation_candidates": seed.get("relation_candidates"),
    }
    if any(type(count) is not int or count != 1 for count in receipt.values()):
        raise ValueError("A SimpleQA question must have exactly one source candidate")
    return receipt
